#pragma once
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Function.h>
#include <llvm/ADT/DenseMap.h>
#include <algorithm>
#include <set>
#include <vector>
namespace a5 {
// For out-of-place FP streams stage several independent chains together.
// No alias is inferred from argument order or from observed addresses.
inline bool pipelinePlainVF(const llvm::Function &original, llvm::BasicBlock &trace) {
  using namespace llvm;
  std::set<unsigned> loads, stores;
  std::vector<std::vector<llvm::Instruction*>> chunks(1);
  // Cost heuristics, not legality checks. Four outputs expose independent
  // issue slots. On short chains the longer live ranges cost more than
  // the overlap saves. Limit the scheduling window and leave tails intact.
  constexpr unsigned outputsPerWindow=4, maxWindow=280, minDepth=16;
  unsigned written=0;
  unsigned depth=0;
  bool nonlinear=false;
  for (auto &i: trace) {
    if (isa<ReturnInst>(i)) continue;
    auto *c=dyn_cast<CallInst>(&i);
    if (c) {
      auto* callee=c->getCalledFunction();
      if (!callee || !callee->isDeclaration() || c->hasOperandBundles() ||
          c->getFunctionType()!=callee->getFunctionType() || c->isConvergent()) return false;
      auto name=callee->getName();
      nonlinear |= name=="llvm.hivm.vdiv.s.x.v64f32";
      bool read=name=="llvm.hivm.vldsx1.v128bf16" || name=="llvm.hivm.vldsx1.v128f16" ||
                name=="llvm.hivm.vldsx1.v64f32";
      bool write=name=="llvm.hivm.vstsx1.v64f32";
      if (read || write) {
        if (c->arg_size()!=(read ? 4u:6u)) return false;
        auto *post=dyn_cast<ConstantInt>(c->getArgOperand(read ? 3:4));
        if (!post || !post->isZero()) return false;
        Value* ptr=c->getArgOperand(read ? 0:1);
        while (auto *g=dyn_cast<GetElementPtrInst>(ptr)) ptr=g->getPointerOperand();
        auto *a=dyn_cast<Argument>(ptr);
        if (!a || !original.getArg(a->getArgNo())->hasNoAliasAttr()) return false;
        (read ? loads:stores).insert(a->getArgNo());
        if (write) ++written;
      } else if (name!="llvm.hivm.pge.b32" && name!="llvm.hivm.vcvtff.bf162f32.x" &&
                 name!="llvm.hivm.vcvtff.f322bf16.x" && name!="llvm.hivm.vadd.s.x.v64f32" &&
                 name!="llvm.hivm.vcvtff.f162f32.x" && name!="llvm.hivm.vcvtff.f322f16.x" &&
                 name!="llvm.hivm.vexp.x.v64f32" && name!="llvm.hivm.vexpdif.v64f32" &&
                 name!="llvm.hivm.vdiv.s.x.v64f32" && name!="llvm.hivm.vmuls.s.x.v64f32" &&
                 name!="llvm.hivm.vadds.s.x.v64f32" && name!="llvm.hivm.vmul.s.x.v128f16" &&
                 name!="llvm.hivm.vdups.z.v64f32" && name!="llvm.hivm.vbr.v64f32" &&
                 name!="llvm.hivm.vmins.s.x.v64f32" && name!="llvm.hivm.vmaxs.s.x.v64f32" &&
                 name!="llvm.hivm.vsub.s.x.v64f32" && name!="llvm.hivm.vmul.s.x.v64f32") return false;
    } else if (!isa<GetElementPtrInst,BitCastInst>(i)) return false;
    chunks.back().push_back(&i);
    if (chunks.back().size()>maxWindow) return false;
    if (written==outputsPerWindow) { written=0; chunks.emplace_back(); }
  }
  if (!nonlinear || chunks.size()<2 || loads.empty() || stores.empty()) return false;
  for (unsigned i:stores) if (loads.count(i)) return false;
  // Each operation depends only on SSA operands. Keep output stores
  // in their original order. Integer address formation is free inside VF.
  for (auto &chunk:chunks) {
    llvm::DenseMap<Value*,unsigned> level;
    unsigned lastStore=0;
    for (auto* i:chunk) {
      unsigned n=0;
      for (auto& op:i->operands()) n=std::max(n,level.lookup(op.get()));
      if (isa<CallInst>(i)) ++n;
      if (i->getType()->isVoidTy()) n=lastStore=std::max(n,lastStore);
      level[i]=n;
    }
    if (&chunk!=&chunks.back()) depth=std::max(depth,lastStore);
    if (&chunk==&chunks.back()) continue;
    std::stable_sort(chunk.begin(),chunk.end(),[&](auto* a,auto* b){return level[a]<level[b];});
  }
  if (depth<minDepth) return false;
  for (auto &chunk:chunks) {
    for (auto* i:chunk) i->moveBefore(trace,trace.getTerminator()->getIterator());
  }
  return true;
}
} // namespace a5
