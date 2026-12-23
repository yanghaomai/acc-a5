#pragma once

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/Constants.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/Support/KnownBits.h>
#include <llvm/Analysis/ConstantFolding.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <algorithm>
#include <cstdint>
#include <optional>

namespace a5 {
// Enumerate a small unsigned domain proven by a dominating CFG edge.
// Only deterministic integer expressions of the guarded SSA value and
// constants are eligible. No load, freeze, or arbitrary call is replayed.
template<class Measure>
std::optional<uint64_t> guardedMaximum(const llvm::Value* expression,
                                       const llvm::Instruction& use, Measure measure) {
  using namespace llvm;
  auto& fn = *const_cast<Function*>(use.getFunction());
  DominatorTree dom(fn);
  auto& dl = fn.getParent()->getDataLayout();
  auto dominates = [&](const BranchInst& br, unsigned side) {
    return br.getSuccessor(0)!=br.getSuccessor(1) &&
           dom.dominates(BasicBlockEdge(br.getParent(),br.getSuccessor(side)),use.getParent());
  };
  // A commutative test may carry its constant on either side.
  auto other=[](const llvm::Instruction& op,const Value* known) -> Value* {
    if (op.getOperand(0)==known) return op.getOperand(1);
    if (op.getOperand(1)==known) return op.getOperand(0);
    return nullptr;
  };
  for (auto& bb : fn) {
    auto* br = dyn_cast<BranchInst>(bb.getTerminator());
    if (!br || !br->isConditional()) continue;
    auto* cmp = dyn_cast<ICmpInst>(br->getCondition());
    if (!cmp || !cmp->getOperand(0)->getType()->isIntegerTy(64)) continue;
    unsigned pos = isa<ConstantInt>(cmp->getOperand(0)) ? 1 : 0;
    auto* root = cmp->getOperand(pos);
    auto* cap = dyn_cast<ConstantInt>(cmp->getOperand(1-pos));
    if (!cap || cap->getZExtValue()>4096) continue;
    auto pred = cmp->getPredicate();
    if (!dominates(*br,0)) {
      if (!dominates(*br,1)) continue;
      pred = cmp->getInversePredicate();
    }
    if (pos) pred=CmpInst::getSwappedPredicate(pred);
    if (pred!=CmpInst::ICMP_ULT && pred!=CmpInst::ICMP_ULE) continue;
    uint64_t end = cap->getZExtValue() + (pred==CmpInst::ICMP_ULE);
    if (!end) continue;

    // A dominating inequality of the original operands excludes zero
    // from their difference, including injective, matching extensions.
    uint64_t begin = 0, zeroMask = 0;
    if (auto* diff=dyn_cast<BinaryOperator>(root); diff && diff->getOpcode()==llvm::Instruction::Sub) {
      auto* lhs=diff->getOperand(0);
      auto* rhs=diff->getOperand(1);
      if (auto* l=dyn_cast<CastInst>(lhs); l && isa<SExtInst,ZExtInst>(l)) {
        auto* r=dyn_cast<CastInst>(rhs);
        if (r && r->getOpcode()==l->getOpcode() && r->getSrcTy()==l->getSrcTy()) {
          lhs=l->getOperand(0);
          rhs=r->getOperand(0);
        }
      }
      // If both operands of a subtraction are multiples of 2^k, the
      // difference is too. Match a dominating low-bit test on the dividend.
      unsigned zeros = computeKnownBits(rhs,dl).countMinTrailingZeros();
      for (auto* user : lhs->users()) {
        auto* bits=dyn_cast<BinaryOperator>(user);
        if (bits && bits->getOpcode()==llvm::Instruction::And) {
          auto* mask=dyn_cast_or_null<ConstantInt>(other(*bits,lhs));
          if (mask && mask->getValue().isMask() && mask->getValue().popcount()<=zeros) {
            for (auto* u:bits->users()) {
              auto* check=dyn_cast<ICmpInst>(u);
              if (!check || !check->isEquality()) continue;
              auto* zero=dyn_cast_or_null<ConstantInt>(other(*check,bits));
              if (!zero || !zero->isZero()) continue;
              for (auto* c:check->users()) {
                auto* test=dyn_cast<BranchInst>(c);
                if (test && test->isConditional() && test->getCondition()==check &&
                    dominates(*test,check->getPredicate()==CmpInst::ICMP_NE))
                  zeroMask |= mask->getZExtValue();
              }
            }
          }
        }
        auto* eq=dyn_cast<ICmpInst>(user);
        if (!eq || !eq->isEquality() || other(*eq,lhs)!=rhs) continue;
        for (auto* u : eq->users()) {
          auto* test=dyn_cast<BranchInst>(u);
          if (test && test->isConditional() && test->getCondition()==eq &&
              dominates(*test,eq->getPredicate()==CmpInst::ICMP_EQ)) begin=1;
        }
      }
    }
    if (begin>=end) continue;
    uint64_t high = 0;
    bool valid = true, evaluated = false;
    for (uint64_t n=begin; n<end; ++n) {
      if (n & zeroMask) continue;
      evaluated=true;
      DenseMap<const Value*, ConstantInt*> known;
      auto eval = [&](auto&& self, const Value* v, unsigned depth) -> ConstantInt* {
        if (auto* k=dyn_cast<ConstantInt>(v)) return const_cast<ConstantInt*>(k);
        if (v==root || (isa<BinaryOperator>(v) && isa<BinaryOperator>(root) &&
                       cast<llvm::Instruction>(v)->isIdenticalTo(cast<llvm::Instruction>(root))))
          return cast<ConstantInt>(ConstantInt::get(root->getType(),n));
        auto* inst = dyn_cast<llvm::Instruction>(const_cast<Value*>(v));
        if (!inst || !depth || !inst->getType()->isIntegerTy()) return nullptr;
        if (auto* cached=known.lookup(v)) return cached;
        SmallVector<Constant*,4> args;
        if (auto* call=dyn_cast<CallInst>(inst)) {
          if (!call->getCalledFunction()) return nullptr;
          auto id=call->getCalledFunction()->getIntrinsicID();
          if (id!=Intrinsic::smin && id!=Intrinsic::smax &&
              id!=Intrinsic::umin && id!=Intrinsic::umax) return nullptr;
        } else if (!isa<BinaryOperator,TruncInst,SExtInst,ZExtInst>(inst)) return nullptr;
        for (auto& input : inst->operands()) {
          if (auto* f=dyn_cast<Function>(input)) { args.push_back(f); continue; }
          auto* k=self(self,input.get(),depth-1);
          if (!k) return nullptr;
          args.push_back(k);
        }
        auto* folded=ConstantFoldInstOperands(inst,args,dl,nullptr,false);
        return known[v]=dyn_cast_or_null<ConstantInt>(folded);
      };
      auto* k=eval(eval,expression,24);
      if (!k || k->getBitWidth()>64) { valid=false; break; }
      auto extent=measure(k->getZExtValue());
      if (!extent) { valid=false; break; }
      high=std::max(high,*extent);
    }
    if (valid && evaluated) return high;
  }
  return {};
}
} // namespace a5
