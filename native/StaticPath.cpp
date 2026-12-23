#include "UBLayout.h"
#include "StaticPath.h"

#include <llvm/ADT/DenseMap.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>

#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace a5 {
namespace {
using namespace llvm;

constexpr uint64_t ubBytes = ubCapacity;

// Device UB pointers use absolute byte offsets, including address zero.
std::optional<uint64_t> address(Value* v) {
  if (!v || !v->getType()->isPointerTy() || v->getType()->getPointerAddressSpace()!=6)
    return {};
  if (isa<ConstantPointerNull>(v)) return 0;
  auto* c = dyn_cast<ConstantExpr>(v);
  if (!c || c->getOpcode()!=Instruction::IntToPtr) return {};
  auto* n = dyn_cast<ConstantInt>(c->getOperand(0));
  if (!n || n->getBitWidth()>64 || n->getZExtValue()>=ubBytes) return {};
  return n->getZExtValue();
}

class Path {
  IRBuilder<> builder;
  DenseMap<Value*,Value*> values;
  unsigned budget = 8192;

  Value* lookup(Value* v) const {
    if (isa<UndefValue>(v)) return nullptr;
    if (isa<Constant>(v) || isa<Argument>(v)) return v;
    return values.lookup(v);
  }

  Value* offset(GetElementPtrInst& gep) {
    if (gep.getNumIndices()!=1) return nullptr;
    auto base = address(lookup(gep.getPointerOperand()));
    auto* index = dyn_cast_or_null<ConstantInt>(lookup(gep.getOperand(1)));
    if (!base || !index || index->getBitWidth()>64 || index->isNegative()) return nullptr;
    auto* ty = gep.getSourceElementType();
    unsigned scale = ty->isIntegerTy(8) ? 1 : (ty->isFloatTy() || ty->isIntegerTy(32)) ? 4 : 0;
    if (!scale || index->getZExtValue() > (ubBytes-1-*base)/scale) return nullptr;
    return builder.CreateIntToPtr(builder.getInt64(*base + index->getZExtValue()*scale),
                                  gep.getType());
  }

  Value* arithmetic(Instruction& inst) {
    auto* a = dyn_cast_or_null<ConstantInt>(lookup(inst.getOperand(0)));
    auto* b = dyn_cast_or_null<ConstantInt>(lookup(inst.getOperand(1)));
    if (!a || !b || a->getBitWidth()>64) return nullptr;
    if (auto* cmp = dyn_cast<ICmpInst>(&inst)) {
      if (cmp->hasSameSign() && a->isNegative()!=b->isNegative()) return nullptr;
      return builder.CreateICmp(cmp->getPredicate(), a, b);
    }
    bool add = inst.getOpcode()==Instruction::Add;
    const auto &x = a->getValue(), &y = b->getValue();
    bool signedOverflow, unsignedOverflow;
    APInt result = add ? x.sadd_ov(y,signedOverflow) : x.ssub_ov(y,signedOverflow);
    if (inst.hasNoSignedWrap() && signedOverflow) return nullptr;
    if (inst.hasNoUnsignedWrap()) {
      if (add) (void)x.uadd_ov(y,unsignedOverflow);
      else (void)x.usub_ov(y,unsignedOverflow);
      if (unsignedOverflow) return nullptr;
    }
    return ConstantInt::get(inst.getContext(),result);
  }

  Value* emit(Instruction& inst) {
    if (auto* gep = dyn_cast<GetElementPtrInst>(&inst)) return offset(*gep);
    if (isa<ICmpInst>(inst) || inst.getOpcode()==Instruction::Add ||
        inst.getOpcode()==Instruction::Sub) return arithmetic(inst);
    if (auto* load = dyn_cast<LoadInst>(&inst)) {
      auto ptr = address(lookup(load->getPointerOperand()));
      if (!load->isSimple() || !load->getType()->isFloatTy() || !ptr ||
          *ptr%4 || *ptr%load->getAlign().value()) return nullptr;
    } else if (auto* store = dyn_cast<StoreInst>(&inst)) {
      auto ptr = address(lookup(store->getPointerOperand()));
      if (!store->isSimple() || !store->getValueOperand()->getType()->isFloatTy() ||
          !ptr || *ptr%4 || *ptr%store->getAlign().value()) return nullptr;
    } else if (auto* call = dyn_cast<CallInst>(&inst)) {
      auto* f = call->getCalledFunction();
      if (!f || !f->isDeclaration() || !f->getName().starts_with("llvm.hivm.") ||
          call->hasOperandBundles() || call->isTailCall() || call->cannotDuplicate())
        return nullptr;
    } else if (inst.getOpcode()!=Instruction::FAdd || !inst.getType()->isFloatTy()) {
      return nullptr;
    }
    // In particular, never fold or reassociate floating-point additions.
    std::vector<Value*> operands;
    for (Value* arg : inst.operands()) {
      auto* resolved = lookup(arg);
      if (!resolved) return nullptr;
      if (resolved->getType()->isPointerTy() && resolved->getType()->getPointerAddressSpace()==6 &&
          !address(resolved)) return nullptr;
      operands.push_back(resolved);
    }
    auto* clone = inst.clone();
    for (unsigned i = 0; i < operands.size(); ++i) clone->setOperand(i,operands[i]);
    return builder.Insert(clone);
  }

public:
  explicit Path(BasicBlock* out) : builder(out) {}

  bool trace(BasicBlock* block) {
    BasicBlock* prev = nullptr;
    while (block) {
      if (block->size()>budget || block->empty()) return false;
      budget -= block->size();
      // PHIs are parallel edge copies, including self-loop swaps.
      std::vector<std::pair<Value*,Value*>> incoming;
      for (auto& phi : block->phis()) {
        if (!prev || phi.getBasicBlockIndex(prev)<0) return false;
        auto* v = lookup(phi.getIncomingValueForBlock(prev));
        if (!v) return false;
        incoming.emplace_back(&phi,v);
      }
      for (auto [phi,v] : incoming) values[phi] = v;
      for (auto& inst : *block) {
        if (isa<PHINode>(inst) || inst.isTerminator()) continue;
        auto* value = emit(inst);
        if (!value) return false;
        values[&inst] = value;
      }
      auto* term = block->getTerminator();
      if (isa_and_nonnull<ReturnInst>(term)) {
        builder.CreateRetVoid();
        return true;
      }
      auto* br = dyn_cast_or_null<BranchInst>(term);
      if (!br) return false;
      unsigned edge = 0;
      if (br->isConditional()) {
        auto* cond = dyn_cast_or_null<ConstantInt>(lookup(br->getCondition()));
        if (!cond) return false;
        edge = cond->isZero();
      }
      prev = block;
      block = br->getSuccessor(edge);
    }
    return false;
  }
};
} // namespace

bool expandStaticPath(llvm::Function& entry) {
  if (entry.size()<2 || !entry.getReturnType()->isVoidTy()) return false;
  bool ubLoop = false;
  for (auto& block : entry) {
    if (block.hasAddressTaken()) return false;
    for (auto& phi : block.phis())
      if (phi.getType()->isPointerTy() && phi.getType()->getPointerAddressSpace()==6)
        ubLoop = true;
  }
  if (!ubLoop) return false;
  // Stage instructions off-function. Nothing in the existing CFG changes
  // until all edges, memory accesses and the terminating return are proven.
  std::unique_ptr<llvm::BasicBlock> staged(llvm::BasicBlock::Create(entry.getContext()));
  if (!Path(staged.get()).trace(&entry.front())) return false;
  for (auto& block : entry) block.dropAllReferences();
  while (!entry.empty()) entry.front().eraseFromParent();
  staged.release()->insertInto(&entry);
  return true;
}
} // namespace a5
