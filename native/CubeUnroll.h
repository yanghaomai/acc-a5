#pragma once

#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/AssumptionCache.h>
#include <llvm/Analysis/ConstantFolding.h>
#include <llvm/Analysis/LoopInfo.h>
#include <llvm/Analysis/ScalarEvolution.h>
#include <llvm/Analysis/TargetLibraryInfo.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <llvm/Transforms/Utils/Local.h>
#include <llvm/Transforms/Utils/LoopUtils.h>
#include <llvm/Transforms/Utils/UnrollLoop.h>

namespace a5 {
namespace cube_unroll {

// After an even number of XOR toggles, the outer PHIs can form a closed
// cycle with one constant seed. A skipped tile must feed that same value.
inline llvm::ConstantInt* constantBank(llvm::PHINode* root) {
  using namespace llvm;
  if (!root->getType()->isIntegerTy(32)) return nullptr;
  SmallPtrSet<PHINode*, 8> seen;
  SmallVector<PHINode*, 8> work{root};
  ConstantInt* seed = nullptr;
  while (!work.empty()) {
    auto* phi = work.pop_back_val();
    if (!seen.insert(phi).second) continue;
    for (Value* v : phi->incoming_values()) {
      if (auto* next = dyn_cast<PHINode>(v)) work.push_back(next);
      else {
        auto* c = dyn_cast<ConstantInt>(v);
        if (!c || c->getZExtValue() > 1 || (seed && seed != c)) return nullptr;
        seed = c;
      }
    }
  }
  return seed;
}

inline void foldBanks(llvm::Function& fn) {
  using namespace llvm;
  const auto& dl = fn.getParent()->getDataLayout();
  for (auto& block : fn) {
    for (auto& phi : make_early_inc_range(block.phis())) {
      if (auto* seed = constantBank(&phi)) {
        phi.replaceAllUsesWith(seed);
        phi.eraseFromParent();
      }
    }
  }
  for (auto& block : fn) {
    for (auto& inst : make_early_inc_range(block)) {
      if (!isa<BinaryOperator, CastInst, ICmpInst, SelectInst>(inst)) continue;
      if (auto* c = ConstantFoldInstruction(&inst, dl)) {
        inst.replaceAllUsesWith(c);
        inst.eraseFromParent();
      }
    }
  }
}

// A static phase is a counted reduction with one latch and one exit. Do not
// specialize a data-dependent reduction or the enclosing grid traversal.
inline unsigned phaseCount(llvm::Loop& loop, llvm::ScalarEvolution& se) {
  using namespace llvm;
  auto* latch = loop.getLoopLatch();
  auto* exiting = loop.getExitingBlock();
  if (!loop.isInnermost() || !latch || !loop.isLoopSimplifyForm() ||
      !exiting || !loop.isSafeToClone()) return 0;
  auto* br = dyn_cast<BranchInst>(exiting->getTerminator());
  if (!br || !br->isConditional()) return 0;
  unsigned count;
  if (auto* done = dyn_cast<PHINode>(br->getCondition())) {
    // Some fixed loops carry a first-pass bit instead of an induction
    // counter. The only exit must continue on entry and exit on re-entry.
    if (done->getParent()!=loop.getHeader() || done->getNumIncomingValues()!=2)
      return 0;
    auto* initial = dyn_cast<ConstantInt>(done->getIncomingValueForBlock(loop.getLoopPreheader()));
    auto* repeat = dyn_cast<ConstantInt>(done->getIncomingValueForBlock(latch));
    if (!initial || !repeat || initial==repeat ||
        !loop.contains(br->getSuccessor(initial->isZero())) ||
        loop.contains(br->getSuccessor(repeat->isZero()))) return 0;
    count = 2;
  } else {
    if (exiting!=latch) return 0;
    if (br->getSuccessor(1) != loop.getHeader()) return 0;
    auto* eq = dyn_cast<ICmpInst>(br->getCondition());
    if (!eq || eq->getPredicate() != ICmpInst::ICMP_EQ) return 0;
    auto* cap = dyn_cast<ConstantInt>(eq->getOperand(1));
    auto* inc = dyn_cast<BinaryOperator>(eq->getOperand(0));
    if (!cap || !cap->getType()->isIntegerTy(32) || !inc || inc->getOpcode() != llvm::Instruction::Add ||
        inc->getOperand(1) != ConstantInt::get(cap->getType(), 1)) return 0;
    auto* iv = dyn_cast<PHINode>(inc->getOperand(0));
    if (!iv || iv->getParent() != loop.getHeader() ||
        iv->getIncomingValueForBlock(latch) != inc ||
        iv->getIncomingValueForBlock(loop.getLoopPreheader()) != ConstantInt::get(cap->getType(), 0)) return 0;
    count = cap->getZExtValue();
    if (count < 2 || count > 16 || se.getSmallConstantTripCount(&loop) != count) return 0;
  }
  bool mad = false, phase = false;
  unsigned size = 0;
  for (auto* bb : loop.blocks()) {
    if (bb->hasAddressTaken()) return 0;
    for (auto& inst : *bb) {
      if (++size * count > 4096) return 0;
      auto* call = dyn_cast<CallBase>(&inst);
      if (!call) continue;
      auto* callee = call->getCalledFunction();
      if (!callee || !callee->isDeclaration() || call->cannotDuplicate() || call->isConvergent() ||
          call->hasOperandBundles() || !isa<CallInst>(call)) return 0;
      auto name = callee->getName();
      if (name.starts_with("llvm.hivm.MAD.")) mad = true;
      else if (name.starts_with("llvm.hivm.WAIT.FLAG.") || name.starts_with("llvm.hivm.SET.FLAG.")) phase = true;
      else if (!name.starts_with("llvm.hivm.LOAD.L1.TO.L0") && name != "llvm.hivm.BARRIER") return 0;
    }
  }
  return mad && phase ? count : 0;
}

} // namespace cube_unroll

inline void unrollCubePhases(llvm::Function& fn) {
  using namespace llvm;
  if (fn.empty() || !fn.hasFnAttribute("cube-only-kernel")) return;
  TargetLibraryInfoImpl impl;
  TargetLibraryInfo tli(impl);
  AssumptionCache ac(fn);
  DominatorTree dt(fn);
  LoopInfo li(dt);
  ScalarEvolution se(fn, tli, ac, dt, li);
  SmallVector<std::pair<Loop*, unsigned>, 4> work;
  for (auto* loop : li.getLoopsInPreorder())
    if (auto count = cube_unroll::phaseCount(*loop, se)) work.emplace_back(loop, count);
  bool changed = false;
  for (auto [loop, count] : work) {
    // The bank toggle feeds a PHI in an enclosing loop. An explicit exit
    // PHI makes the final iteration's value the only escaping definition.
    formLCSSA(*loop, dt, &li, &se);
    UnrollLoopOptions opts{};
    opts.Count = count;
    opts.Force = true;
    opts.Runtime = false;
    auto result = UnrollLoop(loop, opts, &li, &se, &dt, &ac, nullptr, nullptr, true);
    changed |= result != LoopUnrollResult::Unmodified;
  }
  if (!changed) return;
  cube_unroll::foldBanks(fn);
  for (auto& block : fn) ConstantFoldTerminator(&block);
  removeUnreachableBlocks(fn);
  for (auto& block : make_early_inc_range(fn))
    if (&block != &fn.front()) MergeBlockIntoPredecessor(&block);
  // Merging the former latch can expose constant PHI inputs in exit blocks.
  cube_unroll::foldBanks(fn);
}
} // namespace a5
