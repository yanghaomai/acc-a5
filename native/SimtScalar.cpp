#include "SimtScalar.h"
#include "UBLayout.h"
#include <llvm/ADT/DenseMap.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace a5 {
namespace {
using namespace llvm;
using Bindings = DenseMap<const Value*,Value*>;

void check(bool valid, const char* reason) {
  if (!valid) throw std::invalid_argument(std::string("SIMT scalar lowering: ")+reason);
}

bool builtin(const Value* v, StringRef name) {
  auto* c = dyn_cast_or_null<CallInst>(v);
  return c && c->getCalledFunction() && c->getCalledFunction()->isDeclaration() &&
         c->getCalledFunction()->getName()==name && !c->hasOperandBundles() &&
         c->getFunctionType()==c->getCalledFunction()->getFunctionType();
}

uint64_t constant(const Value* v) {
  auto* n = dyn_cast<ConstantInt>(v);
  check(n && n->getBitWidth()<=64,"expected static integer");
  return n->getZExtValue();
}

uint64_t offset(Value* v) {
  if (isa<ConstantPointerNull>(v)) return 0;
  auto* c = dyn_cast<ConstantExpr>(v);
  check(c && c->getOpcode()==Instruction::IntToPtr,"dynamic UB address");
  return constant(c->getOperand(0));
}

// A write by any lane must be disjoint from every possible access by
// other lanes, even on mutually exclusive branches. GM is read-only.
struct Access {
  uint64_t begin, end;
  unsigned lane;
  bool write;
};

class Region {
  Function& host;
  unsigned width;
  bool vSync;
  std::vector<Access> accesses;
  unsigned budget = 4096;
  BasicBlock* exit = nullptr;

  void memory(Value* ptr, Type* type, unsigned lane, bool write) {
    check(type->isIntegerTy(8) || type->isIntegerTy(16) || type->isIntegerTy(32) ||
          type->isIntegerTy(64) || type->isFloatTy(),"unknown memory width");
    unsigned space = ptr->getType()->getPointerAddressSpace();
    if (space==1 && !write) return;
    check(space==6,"only UB writes and UB/GM reads are allowed");
    uint64_t pos = offset(ptr);
    unsigned bytes = type->isFloatTy() ? 4 : type->getIntegerBitWidth()/8;
    check(pos<=ubCapacity-bytes && pos%bytes==0,"misaligned or out-of-range UB access");
    for (auto a : accesses)
      check(a.lane==lane || !(a.write || write) || a.end<=pos || pos+bytes<=a.begin,
            "possible dependence between lanes");
    accesses.push_back({pos,pos+bytes,lane,write});
  }

  // Resolve PHIs on the actual edge. Each arm of a data-dependent branch
  // gets its own continuation, so masked loads remain control dependent.
  void expand(BasicBlock* src, const BasicBlock* pred, BasicBlock* dst,
              Bindings values, unsigned lane, unsigned depth) {
    check(depth<64,"excessive control flow");
    IRBuilder<> b(dst);
    auto get = [&](Value* v)->Value* {
      if (auto* k=values.lookup(v)) return k;
      check(isa<ConstantInt,ConstantFP,ConstantPointerNull,ConstantExpr>(v),"unknown lane value");
      return v;
    };
    SmallVector<std::pair<const PHINode*,Value*>,4> phis;
    for (auto& p : src->phis()) {
      check(pred && p.getBasicBlockIndex(pred)>=0,"invalid lane PHI");
      phis.emplace_back(&p,get(p.getIncomingValueForBlock(pred)));
    }
    for (auto pair : phis) values[pair.first]=pair.second;
    for (auto& inst : *src) {
      check(budget>0,"region expansion budget exceeded");
      --budget;
      if (isa<PHINode>(inst)) continue;
      if (auto* call=dyn_cast<CallInst>(&inst)) {
        bool tid=builtin(call,"llvm.hivm.get.TID.X");
        check((tid || builtin(call,"llvm.hivm.get.BLOCK.DIM.X")) &&
              call->arg_empty() && call->getType()->isIntegerTy(32),"unsupported intrinsic or collective");
        values[call]=b.getInt32(tid ? lane : width);
      } else if (auto* bin=dyn_cast<BinaryOperator>(&inst)) {
        check(bin->getType()->isIntegerTy() &&
              (bin->getOpcode()==Instruction::Add || bin->getOpcode()==Instruction::Sub ||
               bin->getOpcode()==Instruction::Mul || bin->getOpcode()==Instruction::And ||
               bin->getOpcode()==Instruction::Or || bin->getOpcode()==Instruction::Xor),
              "unsupported lane arithmetic");
        values[bin]=b.CreateBinOp(bin->getOpcode(),get(bin->getOperand(0)),get(bin->getOperand(1)));
      } else if (auto* cast=dyn_cast<CastInst>(&inst)) {
        check(isa<ZExtInst,SExtInst,TruncInst>(cast),"unsupported lane cast");
        values[cast]=b.CreateCast(cast->getOpcode(),get(cast->getOperand(0)),cast->getType());
      } else if (auto* cmp=dyn_cast<ICmpInst>(&inst)) {
        values[cmp]=b.CreateICmp(cmp->getPredicate(),get(cmp->getOperand(0)),get(cmp->getOperand(1)));
      } else if (auto* gep=dyn_cast<GetElementPtrInst>(&inst)) {
        auto* t=gep->getSourceElementType();
        check(gep->getNumIndices()==1,"unsupported address expression");
        auto* indexType=gep->getOperand(1)->getType();
        check((t->isIntegerTy() || t->isFloatingPointTy()) &&
              (indexType->isIntegerTy(64) ||
               (gep->getPointerAddressSpace()==6 && indexType->isIntegerTy())),
              "unsupported address expression");
        auto* base=get(gep->getPointerOperand());
        auto* idx=get(gep->getOperand(1));
        if (gep->getPointerAddressSpace()==6) {
          uint64_t start=offset(base);
          // GEP sign-extends narrow indices. Check the element displacement
          // before multiplying, including the INT64_MIN case.
          auto* index=dyn_cast<ConstantInt>(idx);
          check(index && index->getBitWidth()<=64,"expected static integer");
          int64_t n=index->getSExtValue();
          int64_t stride=host.getParent()->getDataLayout().getTypeAllocSize(t);
          check(start<ubCapacity && stride>0 && n>=-int64_t(start)/stride &&
                n<=int64_t(ubCapacity-1-start)/stride,"UB address overflow");
          values[gep]=ConstantExpr::getIntToPtr(b.getInt64(start+n*stride),gep->getType());
        } else {
          check(gep->getPointerAddressSpace()==1,"unsupported memory space");
          values[gep]=b.CreateGEP(t,base,idx);
        }
      } else if (auto* ld=dyn_cast<LoadInst>(&inst)) {
        check(ld->isSimple(),"volatile or atomic load");
        auto* ptr=get(ld->getPointerOperand());
        memory(ptr,ld->getType(),lane,false);
        values[ld]=b.CreateAlignedLoad(ld->getType(),ptr,ld->getAlign());
      } else if (auto* st=dyn_cast<StoreInst>(&inst)) {
        check(st->isSimple(),"volatile or atomic store");
        auto* ptr=get(st->getPointerOperand());
        memory(ptr,st->getValueOperand()->getType(),lane,true);
        b.CreateAlignedStore(get(st->getValueOperand()),ptr,st->getAlign());
      } else if (auto* br=dyn_cast<BranchInst>(&inst)) {
        Value* cond=br->isConditional() ? get(br->getCondition()) : b.getTrue();
        if (auto* c=dyn_cast<ConstantInt>(cond)) {
          expand(br->getSuccessor(c->isZero()),src,dst,std::move(values),lane,depth+1);
        } else {
          auto* yes=BasicBlock::Create(host.getContext(),"lane.true",&host,exit);
          auto* no=BasicBlock::Create(host.getContext(),"lane.false",&host,exit);
          b.CreateCondBr(cond,yes,no);
          expand(br->getSuccessor(0),src,yes,values,lane,depth+1);
          expand(br->getSuccessor(1),src,no,std::move(values),lane,depth+1);
        }
        return;
      } else if (isa<ReturnInst>(inst)) {
        b.CreateBr(exit);
        return;
      } else check(false,"unsupported lane operation");
    }
  }

public:
  Region(Function& f,unsigned x,bool sync=false):host(f),width(x),vSync(sync) {}

  int pickVSyncFlag() const {
    if (!vSync) return -1;
    bool used[8] = {};
    for (const auto& bb : host) {
      for (const auto& inst : bb) {
        auto* c = dyn_cast<CallInst>(&inst);
        if (!c || !c->getCalledFunction() || !c->getCalledFunction()->isDeclaration()) continue;
        auto name = c->getCalledFunction()->getName();
        bool imm = name == "llvm.hivm.SET.FLAG.IMM" || name == "llvm.hivm.WAIT.FLAG.IMM";
        bool reg = name == "llvm.hivm.SET.FLAG.REG" || name == "llvm.hivm.WAIT.FLAG.REG";
        if ((!imm && !reg) || c->arg_size() != 3) continue;
        auto* a = dyn_cast<ConstantInt>(c->getArgOperand(0));
        auto* b = dyn_cast<ConstantInt>(c->getArgOperand(1));
        if (!a || !b) return -1;
        int64_t pa = a->getSExtValue(), pb = b->getSExtValue();
        if (!((pa == 1 && pb == 0) || (pa == 0 && pb == 1))) continue;
        if (reg) return -1;
        auto* id = dyn_cast<ConstantInt>(c->getArgOperand(2));
        if (!id || id->getSExtValue() < 0 || id->getSExtValue() >= 8) return -1;
        used[id->getSExtValue()] = true;
      }
    }
    for (int i = 0; i < 8; ++i)
      if (!used[i]) return i;
    return -1;
  }

  void run(CallInst& launch,CallInst& info) {
    Function& body=*launch.getCalledFunction();
    Bindings values;
    for (auto& arg : body.args()) values[&arg]=launch.getArgOperand(arg.getArgNo());
    unsigned active=width;
    // Only omit lanes if the entry consists solely of TID, a strict
    // unsigned bounds test and an immediate return on the inactive edge.
    auto& first=body.front();
    auto* branch=dyn_cast<BranchInst>(first.getTerminator());
    auto* cmp=branch && branch->isConditional() ? dyn_cast<ICmpInst>(branch->getCondition()) : nullptr;
    if (first.size()==3 && cmp && cmp->getOperand(0)->getType()->isIntegerTy(32) &&
        cmp->getPredicate()==CmpInst::ICMP_ULT &&
        builtin(cmp->getOperand(0),"llvm.hivm.get.TID.X") && branch->getSuccessor(1)->size()==1 &&
        isa<ReturnInst>(branch->getSuccessor(1)->front())) {
      auto* n=cmp->getOperand(1);
      if (isa<Argument>(n)) n=values.lookup(n);
      if (auto* k=dyn_cast_or_null<ConstantInt>(n))
        active=std::min<uint64_t>(active,k->getZExtValue());
    }
    check(active && active<=32,"expected at most one active warp");
    auto* start=info.getParent();
    auto* rest=start->splitBasicBlock(&info,"simt.cont");
    start->getTerminator()->eraseFromParent();
    IRBuilder<> b(start);
    auto barrier=host.getParent()->getOrInsertFunction("llvm.hivm.BARRIER",b.getVoidTy(),b.getInt64Ty());
    int fid = pickVSyncFlag();
    auto setFlag = host.getParent()->getOrInsertFunction("llvm.hivm.SET.FLAG.IMM",b.getVoidTy(),b.getInt64Ty(),b.getInt64Ty(),b.getInt64Ty());
    auto waitFlag = host.getParent()->getOrInsertFunction("llvm.hivm.WAIT.FLAG.IMM",b.getVoidTy(),b.getInt64Ty(),b.getInt64Ty(),b.getInt64Ty());
    // The source program orders the region with other vector work.
    // Drain before reading vector results and before resuming vector work.
    if (fid >= 0) {
      b.CreateCall(setFlag,{b.getInt64(1),b.getInt64(0),b.getInt64(fid)});
      b.CreateCall(waitFlag,{b.getInt64(1),b.getInt64(0),b.getInt64(fid)});
    } else {
      b.CreateCall(barrier,{b.getInt64(6)});
    }
    BasicBlock* regionStart = start;
    std::vector<BasicBlock*> laneStarts;
    laneStarts.reserve(active);
    for (unsigned lane=0; lane<active; ++lane) {
      BasicBlock* laneEntry = BasicBlock::Create(host.getContext(),"lane.entry",&host,rest);
      if (lane == 0) {
        b.CreateBr(laneEntry);
      } else {
        IRBuilder<> eb(start);
        eb.CreateBr(laneEntry);
      }
      laneStarts.push_back(laneEntry);
      exit=BasicBlock::Create(host.getContext(),"lane.done",&host,rest);
      expand(&first,nullptr,laneEntry,values,lane,0);
      start=exit;
    }
    b.SetInsertPoint(start);
    if (fid >= 0) {
      b.CreateCall(setFlag,{b.getInt64(0),b.getInt64(1),b.getInt64(fid)});
      b.CreateCall(waitFlag,{b.getInt64(0),b.getInt64(1),b.getInt64(fid)});
    } else {
      b.CreateCall(barrier,{b.getInt64(6)});
    }
    b.CreateBr(rest);

    // When all lanes are active in a small masked indirect GM load, issue
    // every GM load before any UB store so memory latencies overlap.
    if (vSync && active >= 2 && active <= 8) {
      struct LaneInfo {
        LoadInst* maskLoad = nullptr;
        bool activeOnTrue = false;
        LoadInst* idxLoad = nullptr;
        CastInst* idxCast = nullptr;
        GetElementPtrInst* gmGep = nullptr;
        LoadInst* gmLoad = nullptr;
        StoreInst* ubStore = nullptr;
      };
      std::vector<LaneInfo> infos;
      bool ok = true;
      for (unsigned lane = 0; lane < active && ok; ++lane) {
        BasicBlock* bb = laneStarts[lane];
        auto* br = dyn_cast<BranchInst>(bb->getTerminator());
        if (!br || !br->isConditional()) { ok = false; break; }
        auto* cmp = dyn_cast<ICmpInst>(br->getCondition());
        if (!cmp || (cmp->getPredicate() != CmpInst::ICMP_EQ && cmp->getPredicate() != CmpInst::ICMP_NE)) {
          ok = false; break;
        }
        auto* z = dyn_cast<ConstantInt>(cmp->getOperand(1));
        auto* mld = dyn_cast<LoadInst>(cmp->getOperand(0));
        if (!z || !z->isZero() || !mld || mld->getParent() != bb || !mld->getType()->isIntegerTy(8) ||
            mld->getPointerAddressSpace() != 6 || bb->size() != 3) {
          ok = false; break;
        }
        bool actTrue = (cmp->getPredicate() == CmpInst::ICMP_NE);
        BasicBlock* arm = br->getSuccessor(actTrue ? 0 : 1);
        LaneInfo info;
        info.maskLoad = mld;
        info.activeOnTrue = actTrue;
        for (auto& inst : *arm) {
          if (auto* ld = dyn_cast<LoadInst>(&inst)) {
            if (ld->getPointerAddressSpace() == 6 && !info.idxLoad) info.idxLoad = ld;
            else if (ld->getPointerAddressSpace() == 1 && !info.gmLoad) info.gmLoad = ld;
            else { ok = false; break; }
          } else if (auto* ci = dyn_cast<CastInst>(&inst)) {
            if (!info.idxCast && info.idxLoad && ci->getOperand(0) == info.idxLoad) info.idxCast = ci;
            else { ok = false; break; }
          } else if (auto* gep = dyn_cast<GetElementPtrInst>(&inst)) {
            if (!info.gmGep && gep->getPointerAddressSpace() == 1) info.gmGep = gep;
            else { ok = false; break; }
          } else if (auto* st = dyn_cast<StoreInst>(&inst)) {
            if (!info.ubStore && st->getPointerAddressSpace() == 6 && st->getValueOperand() == info.gmLoad)
              info.ubStore = st;
            else { ok = false; break; }
          } else if (auto* ab = dyn_cast<BranchInst>(&inst)) {
            if (ab->isConditional()) { ok = false; break; }
          } else {
            ok = false; break;
          }
        }
        if (!ok || !info.idxLoad || !info.gmGep || !info.gmLoad || !info.ubStore ||
            info.gmLoad->getPointerOperand() != info.gmGep) {
          ok = false; break;
        }
        Value* idxVal = info.idxCast ? static_cast<Value*>(info.idxCast) : static_cast<Value*>(info.idxLoad);
        if (info.gmGep->getNumIndices() != 1 || info.gmGep->getOperand(1) != idxVal) {
          ok = false; break;
        }
        infos.push_back(info);
      }
      if (ok) {
        BasicBlock* slowEntry = laneStarts[0];
        BasicBlock* fastBB = BasicBlock::Create(host.getContext(), "simt.fast", &host, start);
        regionStart->getTerminator()->eraseFromParent();
        BasicBlock* cur = regionStart;
        for (unsigned lane = 0; lane < active; ++lane) {
          IRBuilder<> cb(cur);
          auto* m = cb.CreateAlignedLoad(infos[lane].maskLoad->getType(),
                                         infos[lane].maskLoad->getPointerOperand(),
                                         infos[lane].maskLoad->getAlign());
          auto* nz = cb.CreateICmpNE(m, cb.getInt8(0));
          BasicBlock* next = (lane + 1 == active) ? fastBB
                             : BasicBlock::Create(host.getContext(), "simt.chk", &host, slowEntry);
          cb.CreateCondBr(nz, next, slowEntry);
          cur = next;
        }
        IRBuilder<> fb(fastBB);
        std::vector<Value*> gmPtrs(active), gmVals(active);
        for (unsigned lane = 0; lane < active; ++lane) {
          auto& info = infos[lane];
          Value* idx = fb.CreateAlignedLoad(info.idxLoad->getType(),
                                            info.idxLoad->getPointerOperand(),
                                            info.idxLoad->getAlign());
          if (info.idxCast) idx = fb.CreateCast(info.idxCast->getOpcode(), idx, info.idxCast->getType());
          gmPtrs[lane] = fb.CreateGEP(info.gmGep->getSourceElementType(),
                                      info.gmGep->getPointerOperand(), idx);
        }
        for (unsigned lane = 0; lane < active; ++lane) {
          auto& info = infos[lane];
          gmVals[lane] = fb.CreateAlignedLoad(info.gmLoad->getType(), gmPtrs[lane], info.gmLoad->getAlign());
        }
        for (unsigned lane = 0; lane < active; ++lane) {
          auto& info = infos[lane];
          fb.CreateAlignedStore(gmVals[lane], info.ubStore->getPointerOperand(), info.ubStore->getAlign());
        }
        fb.CreateBr(start);
      }
    }
    launch.eraseFromParent();
    info.eraseFromParent();
  }
};
} // namespace

void lowerIndependentSimt(llvm::Module& module, bool vSync) {
  using namespace llvm;
  SmallVector<CallInst*,4> launches;
  for (auto& host:module) {
    if (!host.hasExternalLinkage() || !host.hasFnAttribute("vec-only-kernel")) continue;
    for (auto& bb:host) for (auto& inst:bb)
      if (auto* call=dyn_cast<CallInst>(&inst); call && call->getCallingConv()==998)
        launches.push_back(call);
  }
  for (auto* c:launches) {
    auto* f=c->getCalledFunction();
    auto* info=dyn_cast_or_null<CallInst>(c->getPrevNonDebugInstruction());
    if (!f || !f->hasInternalLinkage() || f->getCallingConv()!=998 ||
        !builtin(info,"llvm.hivm.store.vfsimt.info")) continue;
    check(!f->empty() && !f->isVarArg() && f->getReturnType()->isVoidTy() && !c->hasOperandBundles() &&
          c->getFunctionType()==f->getFunctionType() && info->arg_size()==1 &&
          info->getType()->isVoidTy() && info->getArgOperand(0)->getType()->isIntegerTy(64),
          "invalid launch signature");
    uint64_t shape=constant(info->getArgOperand(0));
    unsigned x=shape&0xffff;
    check((shape>>16)==0x10001 && x && x<=1024,"expected a 1D block");
    Region(*c->getFunction(),x,vSync).run(*c,*info);
  }
}
} // namespace a5
