#pragma once
#include <llvm/IR/Constants.h>
#include <llvm/Analysis/ConstantFolding.h>
#include <llvm/ADT/DenseMap.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <memory>
#include <stdexcept>

namespace a5 {
// Trace only provably constant VF control flow. Keep all vector operations
// in source order and leave the original function intact for other callers.
inline std::unique_ptr<llvm::Function> flattenVF(const llvm::Function& fn,
                                                 const llvm::CallInst* call = nullptr,
                                                 unsigned budget = 65536) {
  using namespace llvm;
  auto flat = std::unique_ptr<Function>(Function::Create(fn.getFunctionType(),Function::InternalLinkage));
  auto* out = BasicBlock::Create(fn.getContext(),"entry",flat.get());
  DenseMap<const Value*,Value*> map;
  for (const auto& arg : fn.args()) {
    unsigned idx = arg.getArgNo();
    if (call && idx < call->arg_size() && !arg.getType()->isPointerTy()) {
      if (auto* c = dyn_cast<Constant>(call->getArgOperand(idx))) {
        if (c->getType() == arg.getType()) {
          map[&arg] = c;
          continue;
        }
      }
    }
    map[&arg] = flat->getArg(idx);
  }
  auto resolve = [&](const Value* v) -> Value* {
    if (isa<Constant>(v)) return const_cast<Value*>(v);
    auto* r = map.lookup(v);
    if (!r) throw std::invalid_argument("unresolved VF operand");
    return r;
  };
  // CANN stores an i64 vector as two fixed word vectors in a private
  // aggregate. The trace is straight-line, so the last store to each
  // non-overlapping cell determines its value. Pointers never enter map:
  // any call, escape or nonmatching access fails operand resolution.
  using Cell = std::pair<const AllocaInst*,unsigned>;
  DenseMap<const Value*,Cell> cells;
  DenseMap<Cell,Value*> values;
  auto* wordVec = FixedVectorType::get(Type::getInt32Ty(fn.getContext()),64);
  const BasicBlock* from = nullptr;
  const BasicBlock* bb = &fn.front();
  // Count the entire trace, including loop tests and folded GEP indices.
  // A 24 x 2048 half tile can visit over 40K IR instructions even though
  // its final post-increment VF loop contains fewer than 100 operations.
  while (bb && bb->size() <= budget && !bb->empty()) {
    budget -= bb->size();
    SmallVector<std::pair<const PHINode*,Value*>,8> phis;
    for (const auto& phi : bb->phis()) {
      if (!from || phi.getBasicBlockIndex(from)<0) throw std::invalid_argument("invalid VF phi");
      phis.emplace_back(&phi,resolve(phi.getIncomingValueForBlock(from)));
    }
    for (auto [p,v] : phis) map[p]=v;
    for (const auto& i : *bb) {
      if (isa<PHINode>(i) || i.isTerminator()) continue;
      if (auto* call=dyn_cast<CallInst>(&i)) {
        if (!call->getCalledFunction() || call->cannotDuplicate() || call->hasOperandBundles())
          throw std::invalid_argument("unsupported VF loop call");
      }
      if (auto* a=dyn_cast<AllocaInst>(&i)) {
        auto* st=dyn_cast<StructType>(a->getAllocatedType());
        auto* n=dyn_cast<ConstantInt>(a->getArraySize());
        if (!st || st->isOpaque() || st->getNumElements()!=1 ||
            st->getElementType(0)!=ArrayType::get(wordVec,2) || !n || !n->isOne() ||
            fn.getParent()->getDataLayout().getTypeAllocSize(wordVec)!=256 ||
            a->getAddressSpace()!=0 || a->isUsedWithInAlloca() || a->isSwiftError())
          throw std::invalid_argument("invalid VF private aggregate");
        cells[a]={a,0};
        values.erase({a,0});
        values.erase({a,1});
        continue;
      }
      if (auto* g=dyn_cast<GetElementPtrInst>(&i); g && cells.count(g->getPointerOperand())) {
        auto [a,index]=cells.lookup(g->getPointerOperand());
        auto* n=g->getNumIndices()==1 ? dyn_cast<ConstantInt>(g->getOperand(1)) : nullptr;
        if (index || !g->getSourceElementType()->isIntegerTy(8) || !n ||
            !n->getType()->isIntegerTy(64) || n->getZExtValue()!=256)
          throw std::invalid_argument("invalid VF private offset");
        cells[g]={a,1};
        continue;
      }
      if (auto* st=dyn_cast<StoreInst>(&i); st && cells.count(st->getPointerOperand())) {
        if (!st->isSimple() || st->getValueOperand()->getType()!=wordVec)
          throw std::invalid_argument("invalid VF private store");
        values[cells.lookup(st->getPointerOperand())]=resolve(st->getValueOperand());
        continue;
      }
      if (auto* ld=dyn_cast<LoadInst>(&i); ld && cells.count(ld->getPointerOperand())) {
        auto* data=values.lookup(cells.lookup(ld->getPointerOperand()));
        if (!ld->isSimple() || ld->getType()!=wordVec || !data)
          throw std::invalid_argument("invalid VF private load");
        map[ld]=data;
        continue;
      }
      auto* copy=i.clone();
      copy->insertInto(out,out->end());
      for (unsigned j=0;j<i.getNumOperands();++j) copy->setOperand(j,resolve(i.getOperand(j)));
      if (i.getType()->isIntegerTy() && isa<BinaryOperator,CastInst,ICmpInst,SelectInst>(i)) {
        if (auto* c=ConstantFoldInstruction(copy,fn.getParent()->getDataLayout())) {
          map[&i]=c;
          copy->eraseFromParent();
          continue;
        }
      }
      map[&i]=copy;
    }
    if (isa<ReturnInst>(bb->getTerminator()) && fn.getReturnType()->isVoidTy()) {
      ReturnInst::Create(fn.getContext(),out);
      return flat;
    }
    auto* br=dyn_cast<BranchInst>(bb->getTerminator());
    if (!br) break;
    unsigned edge=0;
    if (br->isConditional()) {
      auto* cond=dyn_cast<ConstantInt>(resolve(br->getCondition()));
      if (!cond) break;
      edge=cond->isZero();
    }
    from=bb;
    bb=br->getSuccessor(edge);
  }
  throw std::invalid_argument("dynamic or excessive VF loop");
}
}
