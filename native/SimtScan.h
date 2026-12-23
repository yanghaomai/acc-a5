#pragma once

#include "UBLayout.h"
#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/Verifier.h>
#include <map>
#include <stdexcept>
#include <vector>

namespace a5 {
namespace simt_scan {
using namespace llvm;

inline void check(bool ok) {
  if (!ok) throw std::invalid_argument("unsupported SIMT launch or scan dataflow");
}

// Check the executable semantics of a static launch, independent of function
// names, register names and block layout. Integer values are concrete. FP32
// values are expression IDs: no association, commutation or zero folding.
// The two domains never overlap, including across i32 shuffle bitcasts.
class Proof {
  using Word=uint64_t;
  static constexpr Word symbol=1ULL<<32, negZero=symbol+1, input=symbol+2;
  unsigned n, warps;
  std::vector<Word> scratch, output;
  std::map<std::pair<Word,Word>,Word> sums;
  std::map<Value*,std::vector<Word>> values;
  std::map<BasicBlock*,std::vector<BasicBlock*>> incoming;
  bool synced=false;

  // Assign roles from proven reads/writes, never from formal positions.
  // Every role must have exactly one base. The caller checks that the three
  // actual UB spans are aligned, in bounds and mutually disjoint.
  Argument *source=nullptr, *dest=nullptr, *temp=nullptr;

  unsigned address(Value* ptr,unsigned lane,Argument*& role) {
    auto* gep=dyn_cast<GetElementPtrInst>(ptr);
    auto* base=dyn_cast<Argument>(gep ? gep->getPointerOperand() : ptr);
    check(base && base->getType()->getPointerAddressSpace()==6 && (!role || role==base));
    role=base;
    return gep ? integer(gep,lane) : 0;
  }

  Word add(Word x,Word y) {
    check(x>=symbol && y>=symbol);
    return sums.emplace(std::make_pair(x,y),input+n+sums.size()).first->second;
  }

  Word read(Value* v,unsigned lane) {
    if (auto* c=dyn_cast<ConstantInt>(v)) {
      check(c->getValue().getActiveBits()<=32);
      return c->getZExtValue();
    }
    if (auto* c=dyn_cast<ConstantFP>(v)) {
      check(c->getType()->isFloatTy() && c->isZero());
      return c->isNegative() ? negZero : symbol;
    }
    auto it=values.find(v);
    check(it!=values.end() && it->second[lane]!=UINT64_MAX);
    return it->second[lane];
  }

  uint32_t integer(Value* v,unsigned lane) {
    auto x=read(v,lane);
    check(x<symbol);
    return x;
  }

  Word evaluate(llvm::Instruction& i,unsigned l,BasicBlock* from) {
    auto arg=[&](unsigned k){return read(i.getOperand(k),l);};
    auto num=[&](unsigned k){return integer(i.getOperand(k),l);};
    if (auto* phi=dyn_cast<PHINode>(&i)) {
      check(from && phi->getBasicBlockIndex(from)>=0);
      return read(phi->getIncomingValueForBlock(from),l);
    }
    if (auto* call=dyn_cast<CallInst>(&i)) {
      auto* f=call->getCalledFunction();
      check(f && f->isDeclaration() && !call->hasOperandBundles() &&
            call->getType()->isIntegerTy(32) && call->getFunctionType()==f->getFunctionType());
      auto name=f->getName();
      if (!call->arg_size()) {
        if (name=="llvm.hivm.get.TID.X") return l%32;
        if (name=="llvm.hivm.get.TID.Y") return l/32;
        if (name=="llvm.hivm.get.BLOCK.DIM.Y") return warps;
      }
      check(name=="llvm.hivm.shfl.idx.i32" && call->arg_size()==2 &&
            call->getArgOperand(0)->getType()->isIntegerTy(32) &&
            call->getArgOperand(1)->getType()->isIntegerTy(32));
      unsigned idx=num(1);
      check((idx & ~31u)==(31u<<8));
      unsigned src=(l&~31u)+(idx&31);
      check(incoming.at(i.getParent())[src]!=nullptr);
      return read(call->getArgOperand(0),src);
    }
    if (isa<BitCastInst>(i)) {
      check((i.getType()->isFloatTy() && i.getOperand(0)->getType()->isIntegerTy(32)) ||
            (i.getType()->isIntegerTy(32) && i.getOperand(0)->getType()->isFloatTy()));
      check(arg(0)>=symbol);
      return arg(0);
    }
    if (isa<SelectInst>(i)) return arg(num(0) ? 1 : 2);
    if (isa<SExtInst>(i) || isa<ZExtInst>(i)) {
      check(i.getType()->isIntegerTy(64) && i.getOperand(0)->getType()->isIntegerTy(32));
      // Indices in this proof are nonnegative and fit one word.
      uint32_t index=num(0);
      if (isa<SExtInst>(i) || i.hasNonNeg()) check(index<=INT32_MAX);
      return index;
    }
    if (auto* gep=dyn_cast<GetElementPtrInst>(&i)) {
      auto* base=dyn_cast<Argument>(gep->getPointerOperand());
      check(base && gep->getNumIndices()==1 && gep->getPointerAddressSpace()==6);
      auto* element=gep->getSourceElementType();
      auto* index=gep->getOperand(1)->getType();
      check(index->isIntegerTy(64) || index->isIntegerTy(32));
      unsigned offset=num(1);
      if (element->isIntegerTy(8)) {
        check(offset%4==0);
        offset/=4;
      } else check(element->isFloatTy() || element->isIntegerTy(32));
      check(offset<n);
      return offset;
    }
    if (auto* load=dyn_cast<LoadInst>(&i)) {
      check(load->isSimple() && (i.getType()->isFloatTy() || i.getType()->isIntegerTy(32)) &&
            load->getAlign().value()<=4);
      unsigned addr=address(load->getPointerOperand(),l,synced ? temp : source);
      if (!synced) return input+addr;
      check(addr<warps && scratch[addr]);
      return scratch[addr];
    }
    if (auto* store=dyn_cast<StoreInst>(&i)) {
      check(store->isSimple() && store->getAlign().value()<=4 &&
            (i.getOperand(0)->getType()->isIntegerTy(32) || i.getOperand(0)->getType()->isFloatTy()));
      // Only FP32 data (possibly bitcast to i32) may be published. In
      // particular a literal integer zero must not look like an unwritten
      // lane and mask a conflicting second store.
      check(arg(0)>=symbol);
      unsigned addr=address(store->getPointerOperand(),l,synced ? dest : temp);
      auto& result=synced ? output : scratch;
      check(addr<result.size() && !result[addr]);
      result[addr]=arg(0);
      return 0;
    }
    if (auto* cmp=dyn_cast<ICmpInst>(&i)) {
      check(i.getOperand(0)->getType()->isIntegerTy(32));
      APInt x(32,num(0)),y(32,num(1));
      check(!cmp->hasSameSign() || x.isNegative()==y.isNegative());
      return ICmpInst::compare(x,y,cmp->getPredicate());
    }
    auto* bin=dyn_cast<BinaryOperator>(&i);
    check(bin!=nullptr);
    if (bin->getOpcode()==llvm::Instruction::FAdd) {
      check(i.getType()->isFloatTy() && !i.getFastMathFlags().any());
      return add(arg(0),arg(1));
    }
    check(i.getType()->isIntegerTy(32));
    uint32_t x=num(0),y=num(1);
    switch (bin->getOpcode()) {
      case llvm::Instruction::And:return x&y;
      case llvm::Instruction::Xor:return x^y;
      case llvm::Instruction::Or:
        check(!cast<PossiblyDisjointInst>(bin)->isDisjoint() || !(x&y));
        return x|y;
      case llvm::Instruction::URem:
        check(y!=0);
        return x%y;
      case llvm::Instruction::SRem:
        check(x<=INT32_MAX && y && y<=INT32_MAX);
        return x%y;
      case llvm::Instruction::Shl:
      case llvm::Instruction::Sub:
      case llvm::Instruction::Mul:
      case llvm::Instruction::Add: {
        bool shift=bin->getOpcode()==llvm::Instruction::Shl;
        check(!shift || y<32);
        bool ov=false;
        APInt a(32,x),b(32,y);
        auto compute=[&](bool sign) {
          switch (bin->getOpcode()) {
            case llvm::Instruction::Shl:return sign ? a.sshl_ov(b,ov) : a.ushl_ov(b,ov);
            case llvm::Instruction::Sub:return sign ? a.ssub_ov(b,ov) : a.usub_ov(b,ov);
            case llvm::Instruction::Mul:return sign ? a.smul_ov(b,ov) : a.umul_ov(b,ov);
            default:return sign ? a.sadd_ov(b,ov) : a.uadd_ov(b,ov);
          }
        };
        if (bin->hasNoSignedWrap()) {
          (void)compute(true);
          check(!ov);
        }
        auto result=compute(false);
        check(!ov || !bin->hasNoUnsignedWrap());
        return result.getZExtValue();
      }
      default: check(false);
    }
    return 0;
  }

public:
  explicit Proof(unsigned count):n(count),warps(n/32),scratch(warps),output(n) {}

  SmallVector<Value*> validate(CallInst& launch) {
    auto& f=*launch.getCalledFunction();
    check(f.getInstructionCount()<=1024);
    // Only concrete integer arguments may influence the proof. A dynamic
    // argument read on any executed path is rejected by read().
    for (auto& arg:f.args()) {
      // Lowering uses the original pointer value, so do not reinterpret
      // implicit argument copies or caller-managed argument storage.
      for (auto attr:{Attribute::ByVal,Attribute::InAlloca,Attribute::Preallocated,
                      Attribute::StructRet,Attribute::ByRef})
        check(!arg.hasAttribute(attr) && !launch.paramHasAttr(arg.getArgNo(),attr));
      if (auto* c=dyn_cast<ConstantInt>(launch.getArgOperand(arg.getArgNo())))
        if (c->getValue().getActiveBits()<=32) values[&arg].assign(n,c->getZExtValue());
    }
    incoming[&f.getEntryBlock()].assign(n,&f.getEntryBlock());
    SmallPtrSet<BasicBlock*,32> visited;
    unsigned returned=0;
    for (auto* block:ReversePostOrderTraversal<Function*>(&f)) {
      visited.insert(block);
      auto& pred=incoming[block];
      if (pred.empty()) continue;
      for (auto& i:*block) {
        if (auto* call=dyn_cast<CallInst>(&i); call && call->getCalledFunction() &&
            call->getCalledFunction()->getName()=="llvm.hivm.sync.workitems") {
          check(!synced && !call->arg_size() && call->getType()->isVoidTy() &&
                call->getCalledFunction()->isDeclaration() && !call->hasOperandBundles() &&
                llvm::all_of(pred,[](auto* p){return p!=nullptr;}));
          synced=true;
          continue;
        }
        check(!i.hasMetadata(LLVMContext::MD_range));
        auto& dst=values[&i];
        dst.assign(n,UINT64_MAX);
        for (unsigned l=0;l<n;++l) if (pred[l]) {
          if (auto* br=dyn_cast<BranchInst>(&i)) {
            auto* next=br->getSuccessor(br->isConditional() && !integer(br->getCondition(),l));
            check(!visited.contains(next));
            auto& edge=incoming[next];
            if (edge.empty()) edge.resize(n);
            check(!edge[l]);
            edge[l]=block;
          } else if (isa<ReturnInst>(i)) ++returned;
          else dst[l]=evaluate(i,l,pred[l]);
        }
      }
    }
    check(synced && returned==n);
    // Compare every observable write with the *ordered* two-level tree.
    std::vector<Word> expected(n);
    for (unsigned l=0;l<n;++l) expected[l]=input+l;
    auto stage=[&](std::vector<Word>& x,unsigned d) {
      auto old=x;
      for (unsigned l=0;l<x.size();++l)
        x[l]=add(old[l],(l&d) ? old[(l&~(2*d-1))+d-1] : negZero);
    };
    for (unsigned d=1;d<32;d*=2) stage(expected,d);
    for (unsigned y=0;y<warps;++y) check(scratch[y]==expected[32*y+31]);
    for (unsigned d=1;d<warps;d*=2) {
      for (unsigned y=0;y<warps;++y) if (y&d)
        for (unsigned x=0;x<32;++x) {
          auto& v=expected[32*y+x];
          v=add(v,scratch[(y&~(2*d-1))+d-1]);
        }
      stage(scratch,d);
    }
    check(expected==output && source && dest && temp);
    return {launch.getArgOperand(source->getArgNo()),launch.getArgOperand(dest->getArgNo()),
            launch.getArgOperand(temp->getArgNo())};
  }
};

// Two logical warps share one vector. All local permutations preserve bit
// five. Combine pairs of last lanes in a binary tree to form the scratch
// vector, then consume each carry level before advancing the totals.
inline Function* emitScan(Module& m,unsigned warps) {
  IRBuilder<> b(m.getContext());
  auto* ptr=b.getPtrTy(6);
  auto* fn=Function::Create(FunctionType::get(b.getVoidTy(),{ptr,ptr,ptr},false),
                            Function::InternalLinkage, "simd.scan",m);
  fn->setCallingConv(999);
  b.SetInsertPoint(BasicBlock::Create(m.getContext(),"entry",fn));
  auto* f=FixedVectorType::get(b.getFloatTy(),64);
  auto* i=FixedVectorType::get(b.getInt32Ty(),64);
  auto* p=FixedVectorType::get(b.getInt1Ty(),256);
  auto call=[&](StringRef op,Type* out,ArrayRef<Value*> args) {
    SmallVector<Type*> types;
    for (auto* v:args) types.push_back(v->getType());
    auto* sig=FunctionType::get(out,types,false);
    auto callee=m.getOrInsertFunction(("llvm.hivm."+op).str(),sig);
    auto* decl=dyn_cast<Function>(callee.getCallee());
    check(decl && decl->isDeclaration() && decl->getFunctionType()==sig);
    return b.CreateCall(callee,args);
  };
  auto* z=b.getInt32(0);
  auto* all=call("pge.b32",p,{z,z});
  auto* lane=call("vci.v64i32",i,{z,z});
  auto* minus=call("vbr.v64f32",f,{ConstantFP::getNegativeZero(b.getFloatTy())});
  auto splat=[&](unsigned x){return call("vbr.v64i32",i,{b.getInt32(x)});};
  auto bit=[&](Value* x,unsigned k){return call("vand.x.v64i32",i,{x,splat(k),all});};
  auto mask=[&](unsigned k){return call("vcmps.eq.s.z.v64i32",p,{bit(lane,k),b.getInt32(k),all});};
  auto select=[&](Value* test,Value* a,Value* c){return call("vsel.v64f32",f,{a,c,test});};
  auto permute=[&](Value* data,Value* idx){return call("vselr.v64f32",f,{data,idx});};
  auto plus=[&](Value* a,Value* c){return call("vadd.s.x.v64f32",f,{a,c,all});};
  auto stage=[&](MutableArrayRef<Value*> values,unsigned d) {
    auto* base=bit(lane,64-2*d);
    auto* idx=call("vadds.u.x.v64i32",i,{base,b.getInt32(d-1),all});
    auto* live=mask(d);
    for (auto& v:values) v=plus(v,select(live,permute(v,idx),minus));
  };
  auto addr=[&](unsigned arg,unsigned k) {
    auto* base=fn->getArg(arg);
    return k ? b.CreateGEP(b.getFloatTy(),base,b.getInt64(k*64)) : base;
  };
  auto store=[&](Value* data,Value* dst,Value* pred){
    call("vstsx1.v64f32",b.getVoidTy(),{data,dst,z,b.getInt32(2),z,pred});
  };
  SmallVector<Value*> data;
  for (unsigned k=0;k<warps/2;k++)
    data.push_back(call("vldsx1.v64f32",f,{addr(0,k),z,z,z}));
  for (unsigned d=1;d<32;d*=2) stage(data,d);
  auto* odd=call("vshls.u.x.v64i32",i,{lane,b.getInt16(5),all});
  auto* last=call("vadds.u.x.v64i32",i,{bit(odd,32),b.getInt32(31),all});
  SmallVector<Value*> stack;
  for (unsigned k=0;k<data.size();k++) {
    Value* pair=permute(data[k],last);
    for (unsigned d=1;k&d;d*=2) {
      pair=select(mask(2*d),pair,stack.back());
      stack.pop_back();
    }
    stack.push_back(pair);
  }
  Value* totals=stack.front();
  unsigned pattern=warps<=4 ? warps : Log2_32(warps)+2;
  store(totals,addr(2,0),call("pge.b32",p,{b.getInt32(pattern),z}));
  // The first carry goes only to the second warp of each pair. Preserve
  // the first half exactly (the original branch has no FP operation).
  for (unsigned d=1;d<warps;d*=2) {
    for (unsigned y=d;y<warps;y+=2*d) {
      auto* carry=permute(totals,splat(y-1));
      if (d==1) data[y/2]=select(mask(32),plus(data[y/2],carry),data[y/2]);
      else for (unsigned k=y/2;k<(y+d)/2;k++) data[k]=plus(data[k],carry);
    }
    if (2*d<warps) stage(MutableArrayRef<Value*>(&totals,1),d);
  }
  for (unsigned k=0;k<data.size();k++) store(data[k],addr(1,k),all);
  b.CreateRetVoid();
  return fn;
}

inline void lower(CallInst& call) {
  auto* f=call.getCalledFunction();
  check(f && f->getCallingConv()==998 && f->hasInternalLinkage() && !f->isVarArg() &&
        call.getFunctionType()==f->getFunctionType() && call.getType()->isVoidTy() &&
        !call.hasOperandBundles() && !call.isTailCall() &&
        call.getFunction()->hasFnAttribute("vec-only-kernel"));
  auto* config=dyn_cast_or_null<CallInst>(call.getPrevNonDebugInstruction());
  check(config && config->getCalledFunction() && config->getCalledFunction()->isDeclaration() &&
        config->getCalledFunction()->getName()=="llvm.hivm.store.vfsimt.info" &&
        config->getType()->isVoidTy() && config->arg_size()==1 && !config->hasOperandBundles());
  auto* launch=dyn_cast<ConstantInt>(config->getArgOperand(0));
  check(launch && launch->getBitWidth()==64);
  uint64_t shape=launch->getZExtValue();
  unsigned warps=(shape>>16)&65535, n=32*warps;
  check(shape==((1ULL<<32)|(uint64_t(warps)<<16)|32) &&
        n>=64 && n<=1024 && isPowerOf2_32(n));
  auto args=Proof(n).validate(call);
  std::vector<std::pair<unsigned,unsigned>> spans;
  for (unsigned j=0;j<args.size();++j) {
    auto* v=args[j];
    check(v->getType()->isPointerTy() && v->getType()->getPointerAddressSpace()==6);
    SmallVector<Value*> bases;
    if (auto* sel=dyn_cast<SelectInst>(v)) {
      bases.push_back(sel->getTrueValue());
      bases.push_back(sel->getFalseValue());
    } else bases.push_back(v);
    unsigned bytes=4*(j==2 ? warps : n);
    auto prev=spans.size();
    for (auto* base:bases) {
      uint64_t start=0;
      if (!isa<ConstantPointerNull>(base)) {
        auto* cast=dyn_cast<ConstantExpr>(base);
        check(cast && cast->getOpcode()==llvm::Instruction::IntToPtr);
        auto* offset=dyn_cast<ConstantInt>(cast->getOperand(0));
        check(offset && offset->getBitWidth()==64);
        start=offset->getZExtValue();
      }
      check(!(start%32) && start<=ubCapacity-bytes);
      for (unsigned k=0;k<prev;k++)
        check(start>=spans[k].second || start+bytes<=spans[k].first);
      spans.emplace_back(start,start+bytes);
    }
  }
  auto* vf=emitScan(*call.getModule(),warps);
  auto* vector=IRBuilder<>(&call).CreateCall(vf,args);
  vector->setCallingConv(999);
  call.eraseFromParent();
  config->eraseFromParent();
}

} // namespace simt_scan

inline void lowerSimtScans(llvm::Module& module) {
  llvm::SmallVector<llvm::CallInst*> calls;
  for (auto& f:module) {
    if (!f.hasExternalLinkage() || !f.hasFnAttribute("vec-only-kernel")) continue;
    for (auto& bb:f) for (auto& i:bb) {
      auto* call=llvm::dyn_cast<llvm::CallInst>(&i);
      if (!call || call->getCallingConv()!=998) continue;
      // A scan needs three disjoint UB bases. Leave unrelated launches to
      // the independent-lane fallback, including its shape diagnostics.
      if (llvm::count_if(call->args(),[](llvm::Value* v) {
            return v->getType()->isPointerTy() && v->getType()->getPointerAddressSpace()==6;
          })<3) continue;
      auto* config=llvm::dyn_cast_or_null<llvm::CallInst>(call->getPrevNonDebugInstruction());
      if (!config || config->arg_size()!=1) continue;
      auto* launch=llvm::dyn_cast<llvm::ConstantInt>(config->getArgOperand(0));
      if (launch && launch->getBitWidth()==64 && ((launch->getZExtValue()>>16)&65535)>1)
        calls.push_back(call);
    }
  }
  for (auto* call:calls) simt_scan::lower(*call);
  if (!calls.empty()) simt_scan::check(!llvm::verifyModule(module,&llvm::errs()));
}
} // namespace a5
