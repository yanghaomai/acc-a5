#pragma once

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>

namespace a5 {

namespace pad_detail {

// DMA VFs return alignment state through private scratch pointers. Remove a
// store only after checking the corresponding argument at every call site.
inline void foldDiscardedResult(llvm::Function& entry, llvm::Argument& arg) {
  using namespace llvm;
  auto* vf = arg.getParent();
  unsigned index = arg.getArgNo();
  if (!arg.getType()->isPointerTy() || arg.getType()->getPointerAddressSpace() ||
      !arg.hasOneUse()) return;
  for (auto attr : vf->getAttributes().getParamAttrs(index))
    if (!attr.hasAttribute(Attribute::NoCapture) && !attr.hasAttribute(Attribute::WriteOnly) &&
        !attr.hasAttribute(Attribute::Captures)) return;
  auto* store = dyn_cast<StoreInst>(*arg.user_begin());
  if (!store || !store->isSimple() || store->getPointerOperand() != &arg ||
      store->hasMetadataOtherThanDebugLoc()) return;
  auto* value = store->getValueOperand();
  auto* ty = value->getType();
  bool tag = ty->isIntegerTy(8) && value == Constant::getNullValue(ty);
  if (!tag && ty != FixedVectorType::get(Type::getInt8Ty(entry.getContext()), 32)) return;
  unsigned bytes = tag ? 1 : 32;
  if (store->getAlign().value() != bytes) return;
  struct Site { CallInst *call, *start, *end; AllocaInst* slot; };
  SmallVector<Site, 4> sites;
  for (auto* user : vf->users()) {
    auto* call = dyn_cast<CallInst>(user);
    if (!call || call->getCalledFunction() != vf || call->getFunction() != &entry ||
        call->getCallingConv() != 999 || call->getFunctionType()!=vf->getFunctionType() ||
        call->hasOperandBundles() || call->isMustTailCall()) return;
    for (auto attr : call->getAttributes().getParamAttrs(index))
      if (!attr.hasAttribute(Attribute::NonNull)) return;
    auto* slot = dyn_cast<AllocaInst>(call->getArgOperand(index));
    if (!slot || !slot->isStaticAlloca() || slot->isArrayAllocation() ||
        slot->isUsedWithInAlloca() || slot->isSwiftError() ||
        slot->getAlign().value() != bytes || !slot->hasNUses(3)) return;
    auto* type = dyn_cast<StructType>(slot->getAllocatedType());
    if (!type || type->isOpaque() || type->isPacked() ||
        type->getNumElements() != 1 || type->getElementType(0) != ty) return;
    CallInst *start = nullptr, *end = nullptr;
    for (auto* use : slot->users()) {
      if (use == call) continue;
      auto* life = dyn_cast<CallInst>(use);
      if (!life || life->getParent() != call->getParent() || life->hasOperandBundles() ||
          life->arg_size() != 2 || life->getArgOperand(1) != slot) return;
      auto* size = dyn_cast<ConstantInt>(life->getArgOperand(0));
      if (!size || !(size->isMinusOne() || size->equalsInt(bytes))) return;
      if (life->getIntrinsicID() == Intrinsic::lifetime_start) start = life;
      if (life->getIntrinsicID() == Intrinsic::lifetime_end) end = life;
    }
    if (!start || !end || !start->comesBefore(call) || !call->comesBefore(end)) return;
    sites.push_back({call, start, end, slot});
  }
  if (sites.empty()) return;
  store->eraseFromParent();
  for (auto site : sites) {
    site.call->removeParamAttr(index, Attribute::NonNull);
    site.call->setArgOperand(index, ConstantPointerNull::get(site.slot->getType()));
    site.start->eraseFromParent();
    site.end->eraseFromParent();
    site.slot->eraseFromParent();
  }
}

} // namespace pad_detail

// CANN materializes a narrow pad zero through a register-sized load. This
// idiom is only valid for the target pad register, never a general i64 load.
inline void foldPadSlots(llvm::Function& fn) {
  using namespace llvm;
  if (fn.empty() || !fn.getParent() || !fn.getParent()->getDataLayout().isLittleEndian()) return;
  for (auto& vf : *fn.getParent()) {
    if (!vf.hasInternalLinkage() || vf.getCallingConv() != 999 || vf.isVarArg() ||
        !vf.getReturnType()->isVoidTy()) continue;
    for (auto& arg : vf.args()) pad_detail::foldDiscardedResult(fn, arg);
  }
  SmallVector<AllocaInst*, 4> candidates;
  for (auto& inst : fn.getEntryBlock()) {
    auto* slot = dyn_cast<AllocaInst>(&inst);
    if (!slot || !slot->isStaticAlloca() || slot->isArrayAllocation() ||
        slot->getAddressSpace() != 0 || slot->getAlign().value() != 8 ||
        slot->isUsedWithInAlloca() || slot->isSwiftError() || !slot->hasNUses(4)) continue;
    Type* ty = slot->getAllocatedType();
    if (ty->isFloatTy() || ty->isHalfTy() || ty->isBFloatTy() || ty->isIntegerTy(8) ||
        ty->isIntegerTy(16) || ty->isIntegerTy(32))
      candidates.push_back(slot);
  }

  for (auto* slot : candidates) {
    CallInst *start = nullptr, *end = nullptr;
    StoreInst* store = nullptr;
    LoadInst* load = nullptr;
    auto* ty = slot->getAllocatedType();
    for (auto* user : slot->users()) {
      if (auto* call = dyn_cast<CallInst>(user)) {
        if (call->hasOperandBundles() || call->arg_size() != 2 ||
            call->getArgOperand(1) != slot) continue;
        auto* size = dyn_cast<ConstantInt>(call->getArgOperand(0));
        if (!size || !(size->isMinusOne() || size->equalsInt(ty->getScalarSizeInBits()/8))) continue;
        if (call->getIntrinsicID() == Intrinsic::lifetime_start) start = call;
        if (call->getIntrinsicID() == Intrinsic::lifetime_end) end = call;
      } else if (auto* s = dyn_cast<StoreInst>(user)) store = s;
      else if (auto* l = dyn_cast<LoadInst>(user)) load = l;
    }
    if (!start || !end || !store || !load || !load->hasOneUse() ||
        !store->isSimple() || !load->isSimple() || store->getPointerOperand() != slot ||
        load->getPointerOperand() != slot || !load->getType()->isIntegerTy(64) ||
        load->getAlign().value() != 8 || store->getAlign().value() != 8 ||
        store->getValueOperand() != Constant::getNullValue(ty) ||
        load->hasMetadataOtherThanDebugLoc() || store->hasMetadataOtherThanDebugLoc()) continue;
    auto* set = dyn_cast<CallInst>(*load->user_begin());
    auto* callee = set ? set->getCalledFunction() : nullptr;
    if (!callee || !callee->isDeclaration() || callee->isVarArg() ||
        callee->getName() != "llvm.hivm.SET.MOV.PAD.VAL" ||
        !set->getType()->isVoidTy() || set->hasOperandBundles() ||
        set->arg_size() != 1 || set->getArgOperand(0) != load ||
        set->getParent() != load->getParent() || !load->comesBefore(set)) continue;

    // Every path into a block must agree on the slot's lifetime, including
    // backedges. A guarded read may be skipped, but start/store/end cannot.
    enum State { Outside, Live, Zero };
    DenseMap<BasicBlock*, State> incoming;
    SmallVector<BasicBlock*, 16> todo{&fn.getEntryBlock()};
    incoming[&fn.getEntryBlock()] = Outside;
    bool valid = true;
    while (!todo.empty() && valid) {
      auto* block = todo.pop_back_val();
      State state = incoming.lookup(block);
      for (auto& inst : *block) {
        if (&inst == start) {
          valid = state == Outside;
          state = Live;
        } else if (&inst == store) {
          valid = state == Live;
          state = Zero;
        } else if (&inst == load || &inst == set) {
          valid = state == Zero;
        } else if (&inst == end) {
          valid = state == Zero;
          state = Outside;
        }
        if (!valid) break;
      }
      if (succ_empty(block) && state != Outside) valid = false;
      for (auto* next : successors(block)) {
        auto result = incoming.try_emplace(next, state);
        if (result.second) todo.push_back(next);
        else if (result.first->second != state) valid = false;
      }
    }
    if (!valid || !incoming.count(load->getParent()) || !incoming.count(end->getParent())) continue;
    set->setArgOperand(0, ConstantInt::get(load->getType(), 0));
    load->eraseFromParent();
    store->eraseFromParent();
    start->eraseFromParent();
    end->eraseFromParent();
    slot->eraseFromParent();
  }
}

} // namespace a5
