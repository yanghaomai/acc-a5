#pragma once

#include "Machine.h"
#include "UBAnalysis.h"
#include <algorithm>
#include <optional>

namespace a5::scalar_copy {

struct Run {
  const llvm::GetElementPtrInst *ub, *gm;
  const llvm::BasicBlock* latch;
  const llvm::BasicBlock* exit;
  unsigned rows, cols, ubPitch, gmPitch;
  bool toUB;
};

// Unlike a bound used for UB analysis this must be an *exact* nonzero
// trip count. Match a zero-seeded IV and an equality on its unit increment.
inline unsigned count(const llvm::PHINode* iv, const llvm::BranchInst* br) {
  using namespace llvm;
  if (!iv || !iv->getType()->isIntegerTy(64) || iv->getNumIncomingValues()!=2 ||
      !br || !br->isConditional()) return 0;
  auto* cmp=dyn_cast<ICmpInst>(br->getCondition());
  if (!cmp || cmp->getParent()!=br->getParent()) return 0;
  int back=iv->getBasicBlockIndex(br->getParent());
  if (back<0 || !ub_analysis::is(iv->getIncomingValue(1-back),0)) return 0;
  auto* inc=ub_analysis::op(iv->getIncomingValue(back),llvm::Instruction::Add);
  if (!ub_analysis::unitStep(inc,iv) || inc->getParent()!=br->getParent()) return 0;
  auto* n=dyn_cast_or_null<ConstantInt>(ub_analysis::equalityExitBound(*br,iv->getParent(),inc));
  if (!n || n->getZExtValue()>32) return 0;
  return n->getZExtValue();
}

// Match the complete scalar UB <-> GM loop, optionally with a fixed strided
// outer dimension. Only the induction, two address chains and the copy may
// occur in this region. No flags, additional effects or live-out definitions
// can be dropped. Keep the surrounding condition and synchronization intact.
inline std::optional<Run> match(const llvm::BasicBlock& block) {
  using namespace llvm;
  auto* head=&block;
  auto* inner=head;
  bool nested=block.size()==6;
  if (nested) {
    auto* jump=dyn_cast<BranchInst>(block.getTerminator());
    if (!jump || jump->isConditional() || jump->getSuccessor(0)!=block.getNextNode()) return {};
    inner=jump->getSuccessor(0);
  }
  bool toUB=inner->size()==8;
  if (!toUB && inner->size()!=9) return {};
  auto* iv=dyn_cast<PHINode>(&inner->front());
  auto* br=dyn_cast<BranchInst>(inner->getTerminator());
  unsigned cols=count(iv,br);
  // Limit inbound scalar expansion to rows shorter than one 32-byte
  // transfer block. Full blocks otherwise duplicate both the GM address
  // and the load/store sequence across every column.
  if (cols<2 || (toUB && 2*cols>=32)) return {};
  const GetElementPtrInst *ub=nullptr, *gm=nullptr;
  // The IV update and its comparison may be scheduled before the store.
  // The instruction counts above and the distinct SSA nodes checked below
  // must still account for the entire block.
  const llvm::Instruction* write=nullptr;
  for (auto& inst:*inner) if (isa<StoreInst,CallInst>(inst)) {
    if (write) return {};
    write=&inst;
  }
  if (!write) return {};
  if (toUB) {
    auto* st=dyn_cast<StoreInst>(write);
    if (!st || !st->isSimple() || st->getAlign().value()<2) return {};
    auto* ld=dyn_cast<LoadInst>(st->getValueOperand());
    if (!ld || ld->getParent()!=inner || !ld->isSimple() || !ld->getType()->isIntegerTy(16) ||
        ld->getAlign().value()<2) return {};
    gm=dyn_cast<GetElementPtrInst>(ld->getPointerOperand());
    ub=dyn_cast<GetElementPtrInst>(st->getPointerOperand());
  } else {
    auto* st=dyn_cast<CallInst>(write);
    if (!st || !st->getCalledFunction() || !st->getCalledFunction()->isDeclaration() ||
        st->getCalledFunction()->getName()!="llvm.hivm.ST.DEV.u16" || st->arg_size()!=3 ||
        st->hasOperandBundles() || st->getCalledFunction()->isVarArg() ||
        st->getFunctionType()!=st->getCalledFunction()->getFunctionType() || !st->getType()->isVoidTy() ||
        !st->getArgOperand(2)->getType()->isIntegerTy(64) || !ub_analysis::is(st->getArgOperand(2),0)) return {};
    auto* ext=dyn_cast<ZExtInst>(st->getArgOperand(0));
    if (!ext || ext->getParent()!=inner || !ext->getType()->isIntegerTy(64)) return {};
    auto* ld=dyn_cast<LoadInst>(ext->getOperand(0));
    if (!ld || ld->getParent()!=inner || !ld->isSimple() || !ld->getType()->isIntegerTy(16)) return {};
    ub=dyn_cast<GetElementPtrInst>(ld->getPointerOperand());
    gm=dyn_cast<GetElementPtrInst>(st->getArgOperand(1));
  }
  auto element=[&](const GetElementPtrInst* gep,unsigned space) {
    return gep && gep->getParent()==inner && gep->getPointerAddressSpace()==space &&
           gep->getNumIndices()==1 && gep->getOperand(1)==iv &&
           (gep->getSourceElementType()->isBFloatTy() || gep->getSourceElementType()->isHalfTy());
  };
  if (!element(ub,6) || !element(gm,1) || !proveUBIndex(*ub,2,2)) return {};
  auto* base=dyn_cast<GetElementPtrInst>(ub->getPointerOperand());
  if (!base || !proveUBIndex(*base,2,2*cols)) return {};
  Run r{ub,gm,inner,br->getSuccessor(br->getSuccessor(0)==inner),1,cols,0,0,toUB};
  if (nested) {
    auto* latch=r.exit;
    if (latch!=inner->getNextNode() || latch->getSinglePredecessor()!=inner || latch->size()!=3 ||
        iv->getBasicBlockIndex(head)<0) return {};
    auto* row=dyn_cast<PHINode>(&block.front());
    auto* exit=dyn_cast<BranchInst>(latch->getTerminator());
    auto rows=count(row,exit);
    if (!rows || rows*cols>32) return {};
    auto pitch=[&](const GetElementPtrInst* gep)->unsigned {
      if (!gep || gep->getParent()!=head || !gep->getSourceElementType()->isIntegerTy(8) ||
          gep->getNumIndices()!=1) return 0;
      auto* scale=dyn_cast<BinaryOperator>(gep->getOperand(1));
      if (!scale || scale->getParent()!=head) return 0;
      auto [idx,stride]=ub_analysis::scaledIndex(scale);
      if (idx!=row || stride<2*cols || stride>2048 || stride%2) return 0;
      return stride;
    };
    auto* gmBase=dyn_cast<GetElementPtrInst>(gm->getPointerOperand());
    auto s=pitch(base), d=pitch(gmBase);
    if (!s || !d || base->getOperand(1)==gmBase->getOperand(1) ||
        (rows-1)*std::max(s,d)+2*cols>2048) return {};
    auto* start=dyn_cast<GetElementPtrInst>(base->getPointerOperand());
    if (!start || !proveUBIndex(*start,2,(rows-1)*s+2*cols)) return {};
    r={base,gmBase,latch,exit->getSuccessor(exit->getSuccessor(0)==head),rows,cols,s,d,toUB};
  }
  auto inside=[&](const BasicBlock* b){return b==head || b==inner || b==r.latch;};
  if (inside(r.exit)) return {};
  for (auto* b=head; ; b=b->getNextNode()) {
    for (auto& inst:*b)
      for (auto* user:inst.users()) {
        auto* use=dyn_cast<llvm::Instruction>(user);
        if (!use || !inside(use->getParent())) return {};
      }
    if (b==r.latch) break;
  }
  return r;
}

inline void emit(MachineFunction& fn, const Run& r, Operand ub, Operand gm, unsigned& nextLabel) {
  // A complete contiguous group of four halfwords can be transferred as
  // one doubleword on aligned rows. Check both live base addresses: the
  // IR only proves halfword alignment and a caller may pass a slice.
  // Keep the halfword version for all other addresses. Neither version
  // touches row padding or changes the synchronization around the loop.
  bool widen=!r.toUB && r.cols%4==0 && r.rows*r.cols>=8 &&
             r.ubPitch%8==0 && r.gmPitch%8==0;
  unsigned done=0;
  if (widen) {
    auto narrow=nextLabel++;
    done=nextLabel++;
    auto bits=fn.temp(), mask=fn.temp(), low=fn.temp();
    fn.emit("OR",{bits,ub,gm});
    fn.emit("MOVI",{mask,7});
    fn.emit("AND",{low,bits,mask});
    fn.emit("CMPI",{low,0,1});
    fn.jump(narrow,true);
    for (unsigned i=0;i<r.rows;++i) for (unsigned j=0;j<r.cols;j+=4) {
      ++fn.group;
      auto word=fn.temp();
      fn.emit("LD_IO",{word,ub,i*r.ubPitch+2*j,3});
      fn.emit("ST_DEV",{word,gm,i*r.gmPitch+2*j,3});
    }
    fn.jump(done,false);
    fn.label(narrow);
  }
  // LD's third register is an address update, not a byte displacement.
  // Keep both the original pointer and the zero increment unchanged.
  auto zero=gm;
  if (r.toUB) {
    zero=fn.temp();
    fn.emit("MOVI",{zero,0});
  }
  for (unsigned i=0;i<r.rows;++i) for (unsigned j=0;j<r.cols;++j) {
    ++fn.group;
    auto word=fn.temp();
    auto local=i*r.ubPitch+2*j;
    auto offset=i*r.gmPitch+2*j;
    if (!r.toUB) {
      // ST_DEV encodes a signed byte displacement and leaves the GM
      // base intact. match() bounds the last halfword at byte 2046.
      fn.emit("LD_IO",{word,ub,local,1});
      fn.emit("ST_DEV",{word,gm,offset,1});
      continue;
    }
    auto addr=gm;
    if (offset) {
      addr=fn.temp();
      fn.emit("ADDI",{addr,gm,offset});
    }
    fn.emit("LD",{word,addr,zero,1});
    fn.emit("ST_IO",{word,ub,local,1});
  }
  if (widen) fn.label(done);
}

}  // namespace a5::scalar_copy
