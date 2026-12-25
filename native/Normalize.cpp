#include "UBLayout.h"
#include "Normalize.h"


#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/AssumptionCache.h>
#include <llvm/Analysis/ConstantFolding.h>
#include <llvm/Analysis/LoopInfo.h>
#include <llvm/Analysis/ScalarEvolution.h>
#include <llvm/Analysis/TargetLibraryInfo.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <llvm/Transforms/Utils/Local.h>
#include <llvm/Transforms/Utils/LoopUtils.h>
#include <llvm/Transforms/Utils/UnrollLoop.h>

#include <cctype>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace a5 {
namespace {

using namespace llvm;

// Only bare LLVM tokens are rewritten. In particular, a matching spelling
// in a quoted target attribute, symbol, metadata string or comment is data.
bool word(char c) {
  return std::isalnum(static_cast<unsigned char>(c)) ||
         std::string_view("._-$@%!#").find(c) != std::string_view::npos;
}

std::vector<std::string_view> tokens(std::string_view src) {
  std::vector<std::string_view> out;
  for (size_t i = 0; i < src.size();) {
    size_t begin = i;
    char c = src[i++];
    if (std::isspace(static_cast<unsigned char>(c))) continue;
    if (c == ';') {
      while (i < src.size() && src[i] != '\n') ++i;
      continue;
    }
    if (c == '"') {
      while (i < src.size() && src[i++] != '"') {}
    } else if (word(c)) {
      while (i < src.size() && word(src[i])) ++i;
    }
    out.push_back(src.substr(begin, i-begin));
  }
  return out;
}

bool lifetime(CallInst* call, Intrinsic::ID id, AllocaInst* slot, unsigned size) {
  if (!call || call->getIntrinsicID() != id || call->hasOperandBundles() ||
      call->arg_size() != 2 || call->getArgOperand(1) != slot) return false;
  auto* bytes = dyn_cast<ConstantInt>(call->getArgOperand(0));
  return bytes && (bytes->isMinusOne() || bytes->equalsInt(size));
}

// The lowered padding wrapper stores a scalar but reads a whole register.
// Only the low bits consumed by the corresponding DMA are defined.
// This is a target idiom, not a generally valid wider load transformation.
void foldPadding(AllocaInst* slot) {
  auto* type = slot->getAllocatedType();
  const bool bf16 = type->isBFloatTy();
  if (!slot->isStaticAlloca() || slot->isArrayAllocation() ||
      (!type->isFloatTy() && !bf16) || slot->getAlign().value() != 8 ||
      slot->getAddressSpace() != 0 || !slot->hasNUses(4)) return;
  CallInst *begin = nullptr, *end = nullptr;
  LoadInst* load = nullptr;
  StoreInst* store = nullptr;
  for (auto* user : slot->users()) {
    if (auto* call = dyn_cast<CallInst>(user)) {
      if (lifetime(call, Intrinsic::lifetime_start, slot, bf16 ? 2 : 4)) begin = call;
      if (lifetime(call, Intrinsic::lifetime_end, slot, bf16 ? 2 : 4)) end = call;
    } else if (auto* s = dyn_cast<StoreInst>(user)) store = s;
    else if (auto* l = dyn_cast<LoadInst>(user)) load = l;
  }
  if (!begin || !end || !store || !load || !load->hasOneUse() ||
      !store->isSimple() || !load->isSimple() || store->getPointerOperand() != slot ||
      store->getAlign().value() != 8 || load->getAlign().value() != 8 ||
      !load->getType()->isIntegerTy(64)) return;
  auto* fp = dyn_cast<ConstantFP>(store->getValueOperand());
  auto* set = dyn_cast<CallInst>(*load->user_begin());
  if (!fp || fp->getType()!=type || !set || !set->getCalledFunction() ||
      !set->getCalledFunction()->isDeclaration() || set->hasOperandBundles() ||
      !set->getType()->isVoidTy() || set->getCalledFunction()->isVarArg() ||
      set->getCalledFunction()->getName() != "llvm.hivm.SET.MOV.PAD.VAL" ||
      set->arg_size() != 1 || set->getArgOperand(0) != load) return;

  if (bf16) {
    if (slot->isUsedWithInAlloca() || slot->isSwiftError() ||
        store->hasMetadataOtherThanDebugLoc() || load->hasMetadataOtherThanDebugLoc()) return;
    // Prove this value feeds a BF16 transfer before another instruction
    // with side effects can intervene. Preserve the payload bit-for-bit,
    // including negative infinity and NaNs.
    auto* next = set->getNextNode();
    while (next && !next->isTerminator() && !next->mayHaveSideEffects() && !isa<CallBase>(next))
      next = next->getNextNode();
    auto* dma = dyn_cast_or_null<CallInst>(next);
    if (!dma || !dma->getCalledFunction() || !dma->getCalledFunction()->isDeclaration() ||
        dma->getCalledFunction()->getName()!="llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.bf16.DV") return;
  }
  // Either a linear sequence, or a single guarded read with a direct join.
  // This also rules out a loop backedge entering the lifetime after the store.
  auto *start = store->getParent(), *read = load->getParent(), *join = end->getParent();
  if (begin->getParent() != start || !begin->comesBefore(store) ||
      set->getParent() != read || !load->comesBefore(set)) return;
  if (start == read && read == join) {
    if (!store->comesBefore(load) || !set->comesBefore(end)) return;
  } else {
    auto* br = dyn_cast<BranchInst>(start->getTerminator());
    if (!br || !br->isConditional() || start == join || read == join || start == read ||
        read->getSinglePredecessor() != start || read->getSingleSuccessor() != join ||
        !join->hasNPredecessors(2) ||
        !((br->getSuccessor(0) == read && br->getSuccessor(1) == join) ||
          (br->getSuccessor(1) == read && br->getSuccessor(0) == join))) return;
  }
  set->setArgOperand(0, ConstantInt::get(load->getType(), fp->getValueAPF().bitcastToAPInt().getZExtValue()));
  load->eraseFromParent();
  store->eraseFromParent();
  begin->eraseFromParent();
  end->eraseFromParent();
  slot->eraseFromParent();
}

}  // namespace

std::string normalizeIR(const std::string& text) {
  auto words = tokens(text);
  std::string result;
  result.reserve(text.size());
  size_t cursor = 0;
  for (size_t i = 0; i < words.size(); ++i) {
    auto t = words[i];
    auto next = i+1 < words.size() ? words[i+1] : std::string_view{};
    std::string_view replacement;
    if (t == "simt_entry" && next == "void") replacement = "cc 998";
    else if ((t == "ptc_simdvf" || t == "aarch64_sme_preservemost_from_x0") && next == "void") replacement = "cc 999";
    else if ((t == "ptc_kernel" || t == "cc73") && next == "void") replacement = "";
    else if (t == "nocreateundeforpoison" && next != ":") replacement = "\"nocreateundeforpoison\"";
    else if (t == "simd_vf_outlined" && next != ":") replacement = "\"simd_vf_outlined\"";
    else if ((t == "float8e4m3" || t == "float8e5m2" || t == "float8e8m0" ||
              t == "float4e2m1x2" || t == "float4e1m2x2") && next != ":") replacement = "i8";
    else if (t == "ptr" && i >= 2 && words[i-1] == "(" &&
             (words[i-2] == "@llvm.lifetime.start.p0" || words[i-2] == "@llvm.lifetime.end.p0")) {
      // LLVM 20 still requires the size argument. -1 denotes unknown size.
      replacement = i >= 4 && words[i-4] == "declare" ? "i64 immarg, ptr" : "i64 -1, ptr";
    } else continue;
    auto begin = static_cast<size_t>(t.data() - text.data());
    result.append(text, cursor, begin - cursor);
    result.append(replacement);
    cursor = begin + t.size();
  }
  result.append(text, cursor);
  return result;
}

namespace {
constexpr unsigned ubLimit = ubCapacity;

std::optional<unsigned> ubOffset(Value* ptr) {
  if (!ptr->getType()->isPointerTy() || ptr->getType()->getPointerAddressSpace()!=6)
    return {};
  if (isa<ConstantPointerNull>(ptr)) return 0;
  auto* expr = dyn_cast<ConstantExpr>(ptr);
  if (!expr || expr->getOpcode()!=Instruction::IntToPtr) return {};
  auto* addr = dyn_cast<ConstantInt>(expr->getOperand(0));
  if (!addr || addr->getBitWidth()>64 || addr->getZExtValue()>=ubLimit) return {};
  return unsigned(addr->getZExtValue());
}

std::optional<unsigned> initializer(StoreInst* store) {
  if (!store || !store->isSimple() || !store->getValueOperand()->getType()->isFloatTy() ||
      !isa<ConstantFP>(store->getValueOperand())) return {};
  auto dst = ubOffset(store->getPointerOperand());
  if (!dst || *dst%32 || *dst%store->getAlign().value()) return {};
  return dst;
}

// Only direct, single-block VFs with fully understood memory operations.
// Reserve the entire 32-byte UB block for scalar broadcasts and lane stores.
bool disjointVF(CallInst& call, unsigned dst) {
  auto* vf = call.getCalledFunction();
  if (!vf || !vf->hasInternalLinkage() || vf->size()!=1 || vf->isVarArg() ||
      vf->getCallingConv()!=999 || call.getCallingConv()!=999 || call.hasOperandBundles() ||
      !call.getType()->isVoidTy() || call.arg_size()!=vf->arg_size()) return false;
  for (auto& inst : vf->front()) {
    if (isa<ReturnInst>(inst) || isa<BitCastInst>(inst)) continue;
    auto* op = dyn_cast<CallInst>(&inst);
    auto* f = op ? op->getCalledFunction() : nullptr;
    if (!f || !f->isDeclaration() || op->hasOperandBundles() || f->isVarArg()) return false;
    StringRef name = f->getName();
    bool load = name=="llvm.hivm.vldsx1.v64f32";
    if (!load && name!="llvm.hivm.vstsx1.v64f32") {
      // No unmodelled memory, scalar operations, calls or synchronization.
      if (name!="llvm.hivm.pge.b32" && name!="llvm.hivm.vdups.z.v64f32" &&
          name!="llvm.hivm.vdups.z.v64i32" && name!="llvm.hivm.vand.x.v64i32" &&
          name!="llvm.hivm.vadds.s.x.v64i32" && name!="llvm.hivm.vmins.s.x.v64i32" &&
          name!="llvm.hivm.vmaxs.s.x.v64i32" && name!="llvm.hivm.vcmp.ne.s.z.v64i32" &&
          name!="llvm.hivm.vsel.v64f32" && name!="llvm.hivm.vcmax.s.x.v64f32" &&
          name!="llvm.hivm.vmax.s.x.v64f32" && name!="llvm.hivm.vexpdif.v64f32" &&
          name!="llvm.hivm.vcadd.s.x.v64f32.v64f32" && name!="llvm.hivm.vadd.s.x.v64f32" &&
          name!="llvm.hivm.vdiv.s.x.v64f32") return false;
      continue;
    }
    if (op->arg_size()!=(load ? 4u : 6u)) return false;
    unsigned p = load ? 0 : 1;
    auto* formal = dyn_cast<Argument>(op->getArgOperand(p));
    auto* off = dyn_cast<ConstantInt>(op->getArgOperand(p+1));
    auto* mode = dyn_cast<ConstantInt>(op->getArgOperand(p+2));
    auto* post = dyn_cast<ConstantInt>(op->getArgOperand(p+3));
    if (!formal || formal->getParent()!=vf || !off || !off->isZero() || !mode ||
        !post || !post->isZero()) return false;
    auto base = ubOffset(call.getArgOperand(formal->getArgNo()));
    if (!base || *base%32) return false;
    unsigned bytes = mode->equalsInt(load ? 3 : 5) ? 32 :
                     mode->equalsInt(load ? 0 : 2) ? 256 : 0;
    if (!bytes || *base+bytes>ubLimit || (*base<dst+32 && dst<*base+bytes)) return false;
  }
  return true;
}

bool flag(Instruction* inst, StringRef name, unsigned producer, unsigned id) {
  auto* call = dyn_cast_or_null<CallInst>(inst);
  auto* f = call ? call->getCalledFunction() : nullptr;
  if (!f || !f->isDeclaration() || f->getName()!=name || f->isVarArg() ||
      !call->getType()->isVoidTy() || call->hasOperandBundles() || call->arg_size()!=3)
    return false;
  for (unsigned i=0; i<3; ++i) {
    auto* value = dyn_cast<ConstantInt>(call->getArgOperand(i));
    if (!value || value->getBitWidth()!=64 ||
        !value->equalsInt(i==0 ? producer : i==1 ? 1u : id)) return false;
  }
  return true;
}

void tryMerge(StoreInst& later) {
  auto dst = initializer(&later);
  if (!dst) return;
  constexpr StringLiteral set = "llvm.hivm.SET.FLAG.IMM";
  constexpr StringLiteral wait = "llvm.hivm.WAIT.FLAG.IMM";
  auto* signal = later.getNextNode();
  if (!flag(signal,set,0,0) || !flag(signal->getNextNode(),wait,0,0)) return;
  auto* cursor = later.getPrevNode();
  if (!cursor || flag(cursor,wait,0,0)) return;
  while (!flag(cursor,wait,0,0)) {
    auto* vf = dyn_cast_or_null<CallInst>(cursor);
    if (!vf || !disjointVF(*vf,*dst)) return;
    cursor = vf->getPrevNode();
  }
  // The only intervening event permitted is an MTE2 -> V wait. It does
  // not order scalar stores, and remains in place before the first VF.
  cursor = cursor->getPrevNode();
  if (flag(cursor,wait,4,0)) cursor = cursor->getPrevNode();
  if (!flag(cursor,set,0,0)) return;
  auto prev = initializer(dyn_cast_or_null<StoreInst>(cursor->getPrevNode()));
  if (!prev || *prev==*dst) return;
  later.moveBefore(cursor->getIterator());
  signal->getNextNode()->eraseFromParent();
  signal->eraseFromParent();
}
} // namespace

void mergeUbInitializers(llvm::Function& fn) {
  std::vector<StoreInst*> stores;
  for (auto& block : fn)
    for (auto& inst : block)
      if (auto* store = dyn_cast<StoreInst>(&inst)) stores.push_back(store);
  for (auto* store : stores) tryMerge(*store);
}

// A mixed AIV zero-fill path counts reduction tiles only to test whether
// the count is zero. A signed no-wrap positive stride bounds the trip count
// by INT_MAX, so a zero-based i32 count cannot wrap back to zero.
bool simplifyEmptyTripTest(llvm::Function& fn) {
  using namespace llvm;
  auto* enter = dyn_cast<BranchInst>(fn.front().getTerminator());
  if (!enter || !enter->isUnconditional()) return false;
  auto* head = enter->getSuccessor(0);
  auto* edge = dyn_cast<BranchInst>(head->getTerminator());
  if (!edge || !edge->isConditional() || head->size()!=4) return false;
  auto* body = edge->getSuccessor(0);
  auto* exit = edge->getSuccessor(1);
  auto* back = dyn_cast<BranchInst>(body->getTerminator());
  if (head==body || head==exit || body==exit || body->size()!=3 ||
      body->getSinglePredecessor()!=head || exit->getSinglePredecessor()!=head ||
      !back || !back->isUnconditional() || back->getSuccessor(0)!=head) return false;
  auto* test = dyn_cast<ICmpInst>(edge->getCondition());
  auto* empty = dyn_cast<ICmpInst>(&exit->front());
  if (!test || test->getParent()!=head || !test->hasOneUse() || test->getPredicate()!=CmpInst::ICMP_SLT ||
      !empty || empty->getPredicate()!=CmpInst::ICMP_EQ) return false;
  auto* iv = dyn_cast<PHINode>(test->getOperand(0));
  auto* count = dyn_cast<PHINode>(empty->getOperand(0));
  auto* bound = test->getOperand(1);
  if (!iv || !count || iv==count || !isa<Argument>(bound)) return false;
  auto* zero = ConstantInt::get(Type::getInt32Ty(fn.getContext()),0);
  if (empty->getOperand(1)!=zero) return false;
  for (auto* phi : {iv,count}) {
    if (phi->getParent()!=head || phi->getNumIncomingValues()!=2 ||
        !phi->hasNUses(2) || phi->getIncomingValueForBlock(&fn.front())!=zero) return false;
    auto* inc = dyn_cast<BinaryOperator>(phi->getIncomingValueForBlock(body));
    if (!inc || inc->getParent()!=body || inc->getOpcode()!=Instruction::Add ||
        inc->getOperand(0)!=phi || !inc->hasOneUse()) return false;
    auto* step = dyn_cast<ConstantInt>(inc->getOperand(1));
    if (!step || step->getSExtValue()<=0 ||
        (phi==iv ? !inc->hasNoSignedWrap() : !step->isOne())) return false;
  }
  empty->setPredicate(CmpInst::ICMP_SLE);
  empty->setOperand(0,bound);
  enter->setSuccessor(0,exit);
  removeUnreachableBlocks(fn);
  return true;
}

namespace {

// ---------------------------------------------------------------------------
// Pass 1: Split Packed {u32, u32} -> i64 Loop-Carried PHIs
// ---------------------------------------------------------------------------
// Clang SROA frequently packs pairs of i32 values into a single i64 PHI using
// `or (shl (zext hi), 32), (zext lo)` or shifts `lshr phi, 32` on backedges.
// When every use of a `phi i64` only extracts the low 32 bits (`trunc`, `and`
// with mask <= 0xffffffff) or high 32 bits (`lshr _, 32`..63) or feeds another
// split `phi i64`, rewrite the PHI into two separate `phi i32` values.

bool isLow32OnlyValue(Value* v) {
  if (auto* c = dyn_cast<ConstantInt>(v))
    return (c->getZExtValue() >> 32) == 0;
  if (auto* z = dyn_cast<ZExtInst>(v))
    return z->getSrcTy()->isIntegerTy() && z->getSrcTy()->getIntegerBitWidth() <= 32;
  if (auto* op = dyn_cast<BinaryOperator>(v)) {
    if (op->getOpcode() == Instruction::And) {
      if (auto* c = dyn_cast<ConstantInt>(op->getOperand(1)))
        return (c->getZExtValue() >> 32) == 0;
      if (auto* c = dyn_cast<ConstantInt>(op->getOperand(0)))
        return (c->getZExtValue() >> 32) == 0;
    }
  }
  return false;
}

bool isHigh32OnlyValue(Value* v) {
  if (auto* c = dyn_cast<ConstantInt>(v))
    return (c->getZExtValue() & 0xffffffffULL) == 0;
  if (auto* op = dyn_cast<BinaryOperator>(v)) {
    if (op->getOpcode() == Instruction::Shl) {
      if (auto* c = dyn_cast<ConstantInt>(op->getOperand(1)))
        return c->equalsInt(32);
    }
  }
  return false;
}

bool isCleanlyDecomposableI64(Value* v, const SmallPtrSetImpl<PHINode*>& splitSet,
                              unsigned depth = 0) {
  if (depth > 4) return false;
  if (isa<ConstantInt>(v) || isa<UndefValue>(v) || isa<PoisonValue>(v)) return true;
  if (auto* phi = dyn_cast<PHINode>(v)) return splitSet.count(phi) != 0;
  if (isLow32OnlyValue(v) || isHigh32OnlyValue(v)) return true;
  if (auto* op = dyn_cast<BinaryOperator>(v)) {
    if (op->getOpcode() == Instruction::Or) {
      Value* a = op->getOperand(0);
      Value* b = op->getOperand(1);
      if ((isLow32OnlyValue(a) && isHigh32OnlyValue(b)) ||
          (isLow32OnlyValue(b) && isHigh32OnlyValue(a)))
        return true;
    }
    if (op->getOpcode() == Instruction::LShr) {
      if (auto* c = dyn_cast<ConstantInt>(op->getOperand(1)); c && c->equalsInt(32))
        return isCleanlyDecomposableI64(op->getOperand(0), splitSet, depth + 1);
    }
  }
  if (auto* sel = dyn_cast<SelectInst>(v)) {
    return isCleanlyDecomposableI64(sel->getTrueValue(), splitSet, depth + 1) &&
           isCleanlyDecomposableI64(sel->getFalseValue(), splitSet, depth + 1);
  }
  return false;
}

bool isExplicitlyPackedI64(Value* v) {
  if (auto* op = dyn_cast<BinaryOperator>(v)) {
    if (op->getOpcode() == Instruction::Or) {
      Value* a = op->getOperand(0);
      Value* b = op->getOperand(1);
      return (isLow32OnlyValue(a) && isHigh32OnlyValue(b)) ||
             (isLow32OnlyValue(b) && isHigh32OnlyValue(a));
    }
    if (op->getOpcode() == Instruction::LShr) {
      if (auto* c = dyn_cast<ConstantInt>(op->getOperand(1)); c && c->equalsInt(32))
        return true;
    }
    if (op->getOpcode() == Instruction::Shl) {
      if (auto* c = dyn_cast<ConstantInt>(op->getOperand(1)); c && c->equalsInt(32))
        return true;
    }
  }
  if (auto* sel = dyn_cast<SelectInst>(v))
    return isExplicitlyPackedI64(sel->getTrueValue()) || isExplicitlyPackedI64(sel->getFalseValue());
  return false;
}

std::pair<Value*, Value*> decomposeI64At(
    Value* v, BasicBlock::iterator insertPt,
    const std::unordered_map<PHINode*, std::pair<PHINode*, PHINode*>>& splitMap,
    LLVMContext& ctx) {
  Type* i32Ty = Type::getInt32Ty(ctx);
  Value* zero32 = ConstantInt::get(i32Ty, 0);
  if (auto* c = dyn_cast<ConstantInt>(v)) {
    uint64_t u = c->getZExtValue();
    return {ConstantInt::get(i32Ty, u & 0xffffffffULL),
            ConstantInt::get(i32Ty, (u >> 32) & 0xffffffffULL)};
  }
  if (isa<PoisonValue>(v)) return {PoisonValue::get(i32Ty), PoisonValue::get(i32Ty)};
  if (isa<UndefValue>(v)) return {UndefValue::get(i32Ty), UndefValue::get(i32Ty)};
  if (auto* phi = dyn_cast<PHINode>(v)) {
    if (auto it = splitMap.find(phi); it != splitMap.end()) return it->second;
  }
  if (auto* z = dyn_cast<ZExtInst>(v)) {
    unsigned srcBits = z->getSrcTy()->getIntegerBitWidth();
    if (srcBits == 32) return {z->getOperand(0), zero32};
    if (srcBits < 32) {
      auto* ext = CastInst::Create(Instruction::ZExt, z->getOperand(0), i32Ty, "", insertPt);
      return {ext, zero32};
    }
  }
  if (auto* op = dyn_cast<BinaryOperator>(v)) {
    if (op->getOpcode() == Instruction::Shl) {
      if (auto* c = dyn_cast<ConstantInt>(op->getOperand(1)); c && c->equalsInt(32)) {
        Value* src = op->getOperand(0);
        if (auto* z = dyn_cast<ZExtInst>(src); z && z->getSrcTy()->isIntegerTy(32))
          return {zero32, z->getOperand(0)};
        if (auto* z = dyn_cast<ZExtInst>(src); z && z->getSrcTy()->getIntegerBitWidth() < 32) {
          auto* ext = CastInst::Create(Instruction::ZExt, z->getOperand(0), i32Ty, "", insertPt);
          return {zero32, ext};
        }
        auto* hi = CastInst::Create(Instruction::Trunc, src, i32Ty, "", insertPt);
        return {zero32, hi};
      }
    }
    if (op->getOpcode() == Instruction::Or) {
      Value* a = op->getOperand(0);
      Value* b = op->getOperand(1);
      if (isLow32OnlyValue(a) && isHigh32OnlyValue(b)) {
        auto [loA, _h] = decomposeI64At(a, insertPt, splitMap, ctx);
        auto [_l, hiB] = decomposeI64At(b, insertPt, splitMap, ctx);
        return {loA, hiB};
      }
      if (isLow32OnlyValue(b) && isHigh32OnlyValue(a)) {
        auto [loB, _h] = decomposeI64At(b, insertPt, splitMap, ctx);
        auto [_l, hiA] = decomposeI64At(a, insertPt, splitMap, ctx);
        return {loB, hiA};
      }
    }
    if (op->getOpcode() == Instruction::And) {
      auto* c0 = dyn_cast<ConstantInt>(op->getOperand(0));
      auto* c1 = dyn_cast<ConstantInt>(op->getOperand(1));
      if (c1 && (c1->getZExtValue() >> 32) == 0) {
        auto* lo = CastInst::Create(Instruction::Trunc, op->getOperand(0), i32Ty, "", insertPt);
        if (c1->getZExtValue() == 0xffffffffULL) return {lo, zero32};
        auto* masked = BinaryOperator::Create(
            Instruction::And, lo, ConstantInt::get(i32Ty, c1->getZExtValue()), "", insertPt);
        return {masked, zero32};
      }
      if (c0 && (c0->getZExtValue() >> 32) == 0) {
        auto* lo = CastInst::Create(Instruction::Trunc, op->getOperand(1), i32Ty, "", insertPt);
        if (c0->getZExtValue() == 0xffffffffULL) return {lo, zero32};
        auto* masked = BinaryOperator::Create(
            Instruction::And, lo, ConstantInt::get(i32Ty, c0->getZExtValue()), "", insertPt);
        return {masked, zero32};
      }
    }
    if (op->getOpcode() == Instruction::LShr) {
      if (auto* c = dyn_cast<ConstantInt>(op->getOperand(1)); c && c->equalsInt(32)) {
        auto [_lo, hi] = decomposeI64At(op->getOperand(0), insertPt, splitMap, ctx);
        return {hi, zero32};
      }
    }
  }
  if (auto* sel = dyn_cast<SelectInst>(v)) {
    auto [loT, hiT] = decomposeI64At(sel->getTrueValue(), insertPt, splitMap, ctx);
    auto [loF, hiF] = decomposeI64At(sel->getFalseValue(), insertPt, splitMap, ctx);
    auto* loS = SelectInst::Create(sel->getCondition(), loT, loF, "", insertPt);
    auto* hiS = SelectInst::Create(sel->getCondition(), hiT, hiF, "", insertPt);
    return {loS, hiS};
  }
  // Fallback for an external i64 value entering a packed PHI (e.g. preheader load):
  auto* lo = CastInst::Create(Instruction::Trunc, v, i32Ty, "", insertPt);
  auto* shr = BinaryOperator::Create(Instruction::LShr, v,
                                     ConstantInt::get(Type::getInt64Ty(ctx), 32), "", insertPt);
  auto* hi = CastInst::Create(Instruction::Trunc, shr, i32Ty, "", insertPt);
  return {lo, hi};
}

void splitPackedI64Phis(Function& fn) {
  LLVMContext& ctx = fn.getContext();
  Type* i32Ty = Type::getInt32Ty(ctx);
  Type* i64Ty = Type::getInt64Ty(ctx);

  SmallPtrSet<PHINode*, 32> splitSet;
  SmallVector<PHINode*, 32> orderedPhis;
  for (auto& bb : fn) {
    for (auto& phi : bb.phis()) {
      if (phi.getType()->isIntegerTy(64) && !phi.use_empty()) {
        splitSet.insert(&phi);
        orderedPhis.push_back(&phi);
      }
    }
  }
  if (splitSet.empty()) return;

  // Check if a PHI has at least one direct high-32 use or packed incoming value.
  auto hasDirectSignal = [](PHINode* phi) -> bool {
    for (auto* u : phi->users()) {
      if (auto* op = dyn_cast<BinaryOperator>(u)) {
        if (op->getOpcode() == Instruction::LShr) {
          if (auto* c = dyn_cast<ConstantInt>(op->getOperand(1)); c && c->getZExtValue() >= 32)
            return true;
        }
      }
    }
    for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
      if (isExplicitlyPackedI64(phi->getIncomingValue(i))) return true;
    }
    return false;
  };

  // Fixpoint prune any PHI whose uses aren't strictly low-32 / high-32 extracts
  // or whose incoming values cannot be cleanly decomposed.
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<PHINode*, 16> toRemove;
    for (auto* phi : orderedPhis) {
      if (!splitSet.count(phi)) continue;
      bool ok = true;
      for (auto* u : phi->users()) {
        if (auto* tr = dyn_cast<TruncInst>(u)) {
          if (!tr->getType()->isIntegerTy() || tr->getType()->getIntegerBitWidth() > 32) {
            ok = false; break;
          }
        } else if (auto* op = dyn_cast<BinaryOperator>(u)) {
          if (op->getOpcode() == Instruction::And) {
            auto* c = dyn_cast<ConstantInt>(op->getOperand(op->getOperand(0) == phi ? 1 : 0));
            if (!c || (c->getZExtValue() >> 32) != 0) { ok = false; break; }
          } else if (op->getOpcode() == Instruction::LShr && op->getOperand(0) == phi) {
            auto* c = dyn_cast<ConstantInt>(op->getOperand(1));
            if (!c || c->getZExtValue() < 32 || c->getZExtValue() >= 64) { ok = false; break; }
            // If this lshr is used by another PHI, that PHI must also be in splitSet.
            if (c->equalsInt(32)) {
              for (auto* lu : op->users()) {
                if (auto* lphi = dyn_cast<PHINode>(lu); lphi && !splitSet.count(lphi)) {
                  // Still legal: we can replace lshr with zext i32 hi to i64.
                }
              }
            }
          } else {
            ok = false; break;
          }
        } else if (auto* uphi = dyn_cast<PHINode>(u)) {
          if (!splitSet.count(uphi)) { ok = false; break; }
        } else {
          ok = false; break;
        }
      }
      if (!ok) {
        toRemove.push_back(phi);
        continue;
      }
      bool sig = hasDirectSignal(phi);
      unsigned externalFallback = 0;
      for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
        Value* iv = phi->getIncomingValue(i);
        if (isCleanlyDecomposableI64(iv, splitSet)) continue;
        // Allow at most 1 non-decomposable external entry value (e.g. load i64
        // in a preheader) ONLY when the PHI has an explicit packed/lshr32 signal
        // and the incoming block is not the PHI's own block.
        if (sig && phi->getIncomingBlock(i) != phi->getParent() && ++externalFallback <= 1)
          continue;
        ok = false;
        break;
      }
      if (!ok) toRemove.push_back(phi);
    }
    for (auto* phi : toRemove) {
      splitSet.erase(phi);
      changed = true;
    }
  }
  if (splitSet.empty()) return;

  // Keep only PHIs that are connected to at least one direct packed/lshr32 signal.
  SmallPtrSet<PHINode*, 32> useful;
  SmallVector<PHINode*, 32> work;
  for (auto* phi : orderedPhis) {
    if (splitSet.count(phi) && hasDirectSignal(phi)) {
      useful.insert(phi);
      work.push_back(phi);
    }
  }
  while (!work.empty()) {
    PHINode* cur = work.pop_back_val();
    for (unsigned i = 0; i < cur->getNumIncomingValues(); ++i) {
      if (auto* p = dyn_cast<PHINode>(cur->getIncomingValue(i)); p && splitSet.count(p) && useful.insert(p).second)
        work.push_back(p);
    }
    for (auto* u : cur->users()) {
      if (auto* p = dyn_cast<PHINode>(u); p && splitSet.count(p) && useful.insert(p).second)
        work.push_back(p);
    }
  }
  if (useful.empty()) return;

  // Re-verify that no useful PHI depends on a non-useful PHI.
  SmallVector<PHINode*, 32> finalPhis;
  for (auto* phi : orderedPhis) {
    if (useful.count(phi)) finalPhis.push_back(phi);
  }

  std::unordered_map<PHINode*, std::pair<PHINode*, PHINode*>> splitMap;
  for (auto* phi : finalPhis) {
    auto* loPhi = PHINode::Create(i32Ty, phi->getNumIncomingValues(), "", phi->getIterator());
    auto* hiPhi = PHINode::Create(i32Ty, phi->getNumIncomingValues(), "", phi->getIterator());
    splitMap[phi] = {loPhi, hiPhi};
  }

  SmallVector<Instruction*, 32> maybeDead;
  for (auto* phi : finalPhis) {
    auto [loPhi, hiPhi] = splitMap[phi];
    for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
      Value* iv = phi->getIncomingValue(i);
      BasicBlock* ib = phi->getIncomingBlock(i);
      auto [loV, hiV] = decomposeI64At(iv, ib->getTerminator()->getIterator(), splitMap, ctx);
      loPhi->addIncoming(loV, ib);
      hiPhi->addIncoming(hiV, ib);
      if (auto* inst = dyn_cast<Instruction>(iv); inst && !isa<PHINode>(inst))
        maybeDead.push_back(inst);
    }
  }

  // Rewrite all non-PHI users of split PHIs.
  SmallVector<Instruction*, 32> deadUsers;
  for (auto* phi : finalPhis) {
    auto [loPhi, hiPhi] = splitMap[phi];
    SmallVector<User*, 8> users(phi->users().begin(), phi->users().end());
    for (auto* u : users) {
      if (isa<PHINode>(u)) continue;
      if (auto* tr = dyn_cast<TruncInst>(u)) {
        if (tr->getType()->isIntegerTy(32)) {
          tr->replaceAllUsesWith(loPhi);
        } else {
          auto* nt = CastInst::Create(Instruction::Trunc, loPhi, tr->getType(), "", tr->getIterator());
          tr->replaceAllUsesWith(nt);
        }
        deadUsers.push_back(tr);
      } else if (auto* op = dyn_cast<BinaryOperator>(u)) {
        if (op->getOpcode() == Instruction::And) {
          auto* c = cast<ConstantInt>(op->getOperand(op->getOperand(0) == phi ? 1 : 0));
          uint64_t mask = c->getZExtValue();
          Value* repl = nullptr;
          if (mask == 0xffffffffULL) {
            repl = CastInst::Create(Instruction::ZExt, loPhi, i64Ty, "", op->getIterator());
          } else {
            auto* m32 = BinaryOperator::Create(
                Instruction::And, loPhi, ConstantInt::get(i32Ty, mask), "", op->getIterator());
            repl = CastInst::Create(Instruction::ZExt, m32, i64Ty, "", op->getIterator());
          }
          op->replaceAllUsesWith(repl);
          deadUsers.push_back(op);
        } else if (op->getOpcode() == Instruction::LShr) {
          uint64_t sh = cast<ConstantInt>(op->getOperand(1))->getZExtValue();
          if (sh == 32) {
            SmallVector<User*, 8> lusers(op->users().begin(), op->users().end());
            bool allTrunc = !lusers.empty();
            for (auto* lu : lusers) {
              auto* ltr = dyn_cast<TruncInst>(lu);
              if (!ltr || !ltr->getType()->isIntegerTy() ||
                  ltr->getType()->getIntegerBitWidth() > 32) {
                allTrunc = false; break;
              }
            }
            if (allTrunc) {
              for (auto* lu : lusers) {
                auto* ltr = cast<TruncInst>(lu);
                if (ltr->getType()->isIntegerTy(32)) {
                  ltr->replaceAllUsesWith(hiPhi);
                } else {
                  auto* nt = CastInst::Create(Instruction::Trunc, hiPhi, ltr->getType(), "", ltr->getIterator());
                  ltr->replaceAllUsesWith(nt);
                }
                deadUsers.push_back(ltr);
              }
            } else {
              auto* z = CastInst::Create(Instruction::ZExt, hiPhi, i64Ty, "", op->getIterator());
              op->replaceAllUsesWith(z);
            }
            deadUsers.push_back(op);
          } else {
            auto* s32 = BinaryOperator::Create(
                Instruction::LShr, hiPhi, ConstantInt::get(i32Ty, sh - 32), "", op->getIterator());
            auto* z = CastInst::Create(Instruction::ZExt, s32, i64Ty, "", op->getIterator());
            op->replaceAllUsesWith(z);
            deadUsers.push_back(op);
          }
        }
      }
    }
  }

  for (auto* d : deadUsers) {
    if (d->use_empty()) d->eraseFromParent();
  }
  for (auto* phi : finalPhis) phi->dropAllReferences();
  for (auto* phi : finalPhis) phi->eraseFromParent();

  // Clean up dead packing instructions (`or`, `shl`, `zext`, `lshr`).
  for (unsigned round = 0; round < 3; ++round) {
    SmallVector<Instruction*, 32> nextDead;
    for (auto* inst : maybeDead) {
      if (!inst || !inst->getParent()) continue;
      if (inst->use_empty() && isInstructionTriviallyDead(inst)) {
        for (Value* op : inst->operands()) {
          if (auto* oi = dyn_cast<Instruction>(op); oi && !isa<PHINode>(oi))
            nextDead.push_back(oi);
        }
        inst->eraseFromParent();
      }
    }
    maybeDead = std::move(nextDead);
    if (maybeDead.empty()) break;
  }
}

// ---------------------------------------------------------------------------
// Pass 2: Small Fixed-Trip Cube K-Loop Unrolling (2 <= tc <= 16)
// ---------------------------------------------------------------------------
bool isCubeCoreOp(StringRef name) {
  return name.starts_with("llvm.hivm.MMAD.") ||
         name.starts_with("llvm.hivm.MAD.") ||
         name.starts_with("llvm.hivm.LOAD.L1.TO.L0") ||
         name.starts_with("llvm.hivm.MOV.OUT.TO.L1.") ||
         name.starts_with("llvm.hivm.FIX.L0C.TO.OUT.") ||
         name.starts_with("llvm.hivm.load_cbuf_to_") ||
         name.starts_with("llvm.hivm.copy_gm_to_cbuf") ||
         name.starts_with("llvm.hivm.fixpipe");
}

bool isCubeAllowedCall(const CallBase& call) {
  if (call.getCallingConv() == 999 || call.hasOperandBundles() ||
      call.cannotDuplicate() || call.isConvergent() || !isa<CallInst>(&call))
    return false;
  auto* callee = call.getCalledFunction();
  if (!callee || !callee->isDeclaration()) return false;
  StringRef name = callee->getName();
  if (isCubeCoreOp(name) ||
      name.starts_with("llvm.hivm.SET.FLAG.") ||
      name.starts_with("llvm.hivm.WAIT.FLAG.") ||
      name.starts_with("llvm.hivm.SET.INTRA.BLOCK.") ||
      name.starts_with("llvm.hivm.WAIT.INTRA.BLOCK.") ||
      name.starts_with("llvm.hivm.SET.LOOP3.PARA") ||
      name.starts_with("llvm.hivm.SET.MTE2.NZ.PARA") ||
      name == "llvm.hivm.BARRIER" ||
      name == "llvm.hivm.SET.CTRL" ||
      name == "llvm.hivm.GET.CTRL" ||
      name == "llvm.hivm.SBITSET0" ||
      name == "llvm.hivm.SBITSET1")
    return true;
  switch (callee->getIntrinsicID()) {
    case Intrinsic::dbg_value:
    case Intrinsic::dbg_declare:
    case Intrinsic::dbg_assign:
    case Intrinsic::assume:
    case Intrinsic::experimental_noalias_scope_decl:
    case Intrinsic::annotation:
    case Intrinsic::lifetime_start:
    case Intrinsic::lifetime_end:
    case Intrinsic::umin:
    case Intrinsic::umax:
    case Intrinsic::smin:
    case Intrinsic::smax:
    case Intrinsic::abs:
    case Intrinsic::ctlz:
    case Intrinsic::cttz:
    case Intrinsic::ctpop:
    case Intrinsic::fshl:
    case Intrinsic::fshr:
    case Intrinsic::bitreverse:
    case Intrinsic::bswap:
      return true;
    default:
      return false;
  }
}

void foldAndSimplifyAfterUnroll(Function& fn) {
  const DataLayout& dl = fn.getParent()->getDataLayout();
  for (unsigned round = 0; round < 8; ++round) {
    bool changed = false;
    // 1. Fold trivial PHIs.
    for (auto& bb : fn) {
      for (auto& phi : make_early_inc_range(bb.phis())) {
        if (phi.getNumIncomingValues() == 0) continue;
        Value* common = nullptr;
        bool same = true;
        for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
          Value* iv = phi.getIncomingValue(i);
          if (iv == &phi) continue;
          if (!common) common = iv;
          else if (common != iv) { same = false; break; }
        }
        if (same && common) {
          phi.replaceAllUsesWith(common);
          phi.eraseFromParent();
          changed = true;
        }
      }
    }
    // 2. Fold constants, annotations, selects, and trivial identities.
    for (auto& bb : fn) {
      for (auto& inst : make_early_inc_range(bb)) {
        if (auto* call = dyn_cast<CallInst>(&inst);
            call && call->getIntrinsicID() == Intrinsic::annotation) {
          if (auto* c = dyn_cast<ConstantInt>(call->getArgOperand(0))) {
            call->replaceAllUsesWith(c);
            call->eraseFromParent();
            changed = true;
            continue;
          }
        }
        if (auto* sel = dyn_cast<SelectInst>(&inst)) {
          if (auto* cond = dyn_cast<ConstantInt>(sel->getCondition())) {
            sel->replaceAllUsesWith(cond->isZero() ? sel->getFalseValue() : sel->getTrueValue());
            sel->eraseFromParent();
            changed = true;
            continue;
          }
          if (sel->getTrueValue() == sel->getFalseValue()) {
            sel->replaceAllUsesWith(sel->getTrueValue());
            sel->eraseFromParent();
            changed = true;
            continue;
          }
        }
        if (isa<BinaryOperator, CastInst, ICmpInst, SelectInst, GetElementPtrInst>(inst)) {
          if (Constant* c = ConstantFoldInstruction(&inst, dl)) {
            inst.replaceAllUsesWith(c);
            inst.eraseFromParent();
            changed = true;
            continue;
          }
        }
        if (auto* bin = dyn_cast<BinaryOperator>(&inst)) {
          Value* lhs = bin->getOperand(0);
          Value* rhs = bin->getOperand(1);
          auto* c0 = dyn_cast<ConstantInt>(lhs);
          auto* c1 = dyn_cast<ConstantInt>(rhs);
          Value* repl = nullptr;
          switch (bin->getOpcode()) {
            case Instruction::Add:
            case Instruction::Or:
            case Instruction::Xor:
              if (c1 && c1->isZero()) repl = lhs;
              else if (c0 && c0->isZero()) repl = rhs;
              break;
            case Instruction::Sub:
              if (c1 && c1->isZero()) repl = lhs;
              break;
            case Instruction::Mul:
              if (c1 && c1->isZero()) repl = c1;
              else if (c0 && c0->isZero()) repl = c0;
              else if (c1 && c1->isOne()) repl = lhs;
              else if (c0 && c0->isOne()) repl = rhs;
              break;
            case Instruction::And:
              if (c1 && c1->isZero()) repl = c1;
              else if (c0 && c0->isZero()) repl = c0;
              else if (c1 && c1->isAllOnesValue()) repl = lhs;
              else if (c0 && c0->isAllOnesValue()) repl = rhs;
              break;
            case Instruction::Shl:
            case Instruction::LShr:
            case Instruction::AShr:
              if (c1 && c1->isZero()) repl = lhs;
              break;
            default: break;
          }
          if (repl) {
            bin->replaceAllUsesWith(repl);
            bin->eraseFromParent();
            changed = true;
            continue;
          }
        }
      }
    }
    // 3. Fold constant branches, remove dead blocks, merge fallthrough blocks.
    for (auto& bb : fn) {
      if (ConstantFoldTerminator(&bb)) changed = true;
    }
    if (removeUnreachableBlocks(fn)) changed = true;
    for (auto& bb : make_early_inc_range(fn)) {
      if (&bb != &fn.front() && MergeBlockIntoPredecessor(&bb)) changed = true;
    }
    if (!changed) break;
  }
}

void unrollSmallCubeLoops(Function& fn) {
  if (fn.size() < 2) return;
  // Quick scan: skip functions with no Cube core ops.
  bool anyCube = false;
  for (auto& bb : fn) {
    for (auto& inst : bb) {
      if (auto* call = dyn_cast<CallInst>(&inst)) {
        if (auto* f = call->getCalledFunction(); f && f->isDeclaration() && isCubeCoreOp(f->getName())) {
          anyCube = true;
          break;
        }
      }
    }
    if (anyCube) break;
  }
  if (!anyCube) return;

  TargetLibraryInfoImpl tlii;
  TargetLibraryInfo tli(tlii);
  AssumptionCache ac(fn);
  DominatorTree dt(fn);
  LoopInfo li(dt);
  ScalarEvolution se(fn, tli, ac, dt, li);

  SmallVector<std::pair<Loop*, unsigned>, 16> work;
  for (auto* loop : li.getLoopsInPreorder()) {
    if (!loop->isInnermost()) continue;
    BasicBlock* latch = loop->getLoopLatch();
    BasicBlock* exiting = loop->getExitingBlock();
    if (!latch || !exiting || !loop->isLoopSimplifyForm() || !loop->isSafeToClone()) continue;
    unsigned tc = se.getSmallConstantTripCount(loop);
    if (tc < 2 || tc > 16) continue;

    bool hasCube = false;
    bool legal = true;
    unsigned bodyInsns = 0;
    for (auto* bb : loop->blocks()) {
      if (bb->hasAddressTaken()) { legal = false; break; }
      for (auto& inst : *bb) {
        if (isa<PHINode>(inst) || inst.isTerminator()) continue;
        if (isa<AllocaInst>(inst)) { legal = false; break; }
        if (auto* ld = dyn_cast<LoadInst>(&inst); ld && (ld->isVolatile() || ld->isAtomic())) {
          legal = false; break;
        }
        if (auto* st = dyn_cast<StoreInst>(&inst); st && (st->isVolatile() || st->isAtomic())) {
          legal = false; break;
        }
        if (auto* call = dyn_cast<CallBase>(&inst)) {
          if (!isCubeAllowedCall(*call)) { legal = false; break; }
          auto* f = call->getCalledFunction();
          if (isCubeCoreOp(f->getName())) hasCube = true;
          if (f->getIntrinsicID() == Intrinsic::dbg_value ||
              f->getIntrinsicID() == Intrinsic::dbg_declare ||
              f->getIntrinsicID() == Intrinsic::dbg_assign ||
              f->getIntrinsicID() == Intrinsic::lifetime_start ||
              f->getIntrinsicID() == Intrinsic::lifetime_end)
            continue;
        }
        ++bodyInsns;
      }
      if (!legal) break;
    }
    // Keep unrolled code compact to respect ICache.
    if (!legal || !hasCube || bodyInsns == 0 || bodyInsns > 96 || bodyInsns * tc > 480)
      continue;
    work.emplace_back(loop, tc);
  }
  if (work.empty()) return;

  bool changed = false;
  for (auto [loop, tc] : work) {
    formLCSSA(*loop, dt, &li, &se);
    UnrollLoopOptions opts{};
    opts.Count = tc;
    opts.Force = true;
    opts.Runtime = false;
    opts.AllowExpensiveTripCount = true;
    auto res = UnrollLoop(loop, opts, &li, &se, &dt, &ac, nullptr, nullptr, true);
    changed |= (res != LoopUnrollResult::Unmodified);
  }
  if (changed) foldAndSimplifyAfterUnroll(fn);
}

// ---------------------------------------------------------------------------
// Pass 3: Strength-Reduce Small Constant urem / srem
// ---------------------------------------------------------------------------
bool isProvablyNonNegative(Value* v, unsigned depth = 0) {
  if (depth > 4) return false;
  if (auto* c = dyn_cast<ConstantInt>(v)) return !c->isNegative();
  if (auto* z = dyn_cast<ZExtInst>(v)) return true;
  if (auto* op = dyn_cast<BinaryOperator>(v)) {
    unsigned width = v->getType()->getIntegerBitWidth();
    if (op->getOpcode() == Instruction::And) {
      for (int i = 0; i < 2; ++i) {
        if (auto* c = dyn_cast<ConstantInt>(op->getOperand(i)); c && !c->isNegative())
          return true;
      }
    } else if (op->getOpcode() == Instruction::LShr) {
      if (auto* c = dyn_cast<ConstantInt>(op->getOperand(1)); c && c->getZExtValue() >= 1 && c->getZExtValue() < width)
        return true;
    } else if (op->getOpcode() == Instruction::URem || op->getOpcode() == Instruction::UDiv) {
      return isProvablyNonNegative(op->getOperand(1), depth + 1);
    } else if (op->getOpcode() == Instruction::Add && (op->hasNoSignedWrap() || op->hasNoUnsignedWrap())) {
      return isProvablyNonNegative(op->getOperand(0), depth + 1) &&
             isProvablyNonNegative(op->getOperand(1), depth + 1);
    }
  }
  return false;
}

bool isProvablyU32Range(Value* v) {
  if (auto* c = dyn_cast<ConstantInt>(v))
    return c->getZExtValue() <= 0xffffffffULL;
  if (auto* z = dyn_cast<ZExtInst>(v))
    return z->getSrcTy()->isIntegerTy() && z->getSrcTy()->getIntegerBitWidth() <= 32;
  if (auto* op = dyn_cast<BinaryOperator>(v)) {
    if (op->getOpcode() == Instruction::And) {
      for (int i = 0; i < 2; ++i) {
        if (auto* c = dyn_cast<ConstantInt>(op->getOperand(i)); c && c->getZExtValue() <= 0xffffffffULL)
          return true;
      }
    } else if (op->getOpcode() == Instruction::LShr) {
      if (auto* c = dyn_cast<ConstantInt>(op->getOperand(1)); c && c->getZExtValue() >= 32)
        return true;
    }
  }
  return false;
}

bool isKnownLessThan(Value* v, uint64_t d, Instruction* selfRem) {
  if (auto* c = dyn_cast<ConstantInt>(v)) return c->getZExtValue() < d;
  if (auto* op = dyn_cast<BinaryOperator>(v)) {
    if (op->getOpcode() == Instruction::URem) {
      if (auto* rhs = dyn_cast<ConstantInt>(op->getOperand(1)); rhs && rhs->getZExtValue() <= d)
        return true;
    }
  }
  if (auto* phi = dyn_cast<PHINode>(v)) {
    if (phi->getNumIncomingValues() == 0) return false;
    for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
      Value* iv = phi->getIncomingValue(i);
      if (iv == selfRem) continue;
      if (auto* c = dyn_cast<ConstantInt>(iv); c && c->getZExtValue() < d) continue;
      if (auto* op = dyn_cast<BinaryOperator>(iv);
          op && op->getOpcode() == Instruction::URem) {
        if (auto* rhs = dyn_cast<ConstantInt>(op->getOperand(1)); rhs && rhs->getZExtValue() <= d)
          continue;
      }
      return false;
    }
    return true;
  }
  return false;
}

struct MagicDivInfo {
  uint64_t magic;
  unsigned shift;
  bool addX;  // true => q = (x + ((x * magic) >> 32)) >> (shift - 32)
};

std::optional<MagicDivInfo> computeMagicU(unsigned bits, uint64_t d) {
  if (d < 3 || (d & (d - 1)) == 0 || bits > 32) return {};
  unsigned __int128 xmax = (static_cast<unsigned __int128>(1) << bits) - 1;
  // First try single multiply: q = (x * magic) >> s with xmax * magic < 2^64.
  for (unsigned s = bits; s < 64; ++s) {
    unsigned __int128 pow2s = static_cast<unsigned __int128>(1) << s;
    unsigned __int128 magic = (pow2s + d - 1) / d;
    if (xmax * magic >= (static_cast<unsigned __int128>(1) << 64)) continue;
    unsigned __int128 e = magic * d - pow2s;
    bool ok = true;
    for (uint64_t r = 0; r < d && r <= xmax; ++r) {
      unsigned __int128 q = (xmax - r) / d;
      if (q * e + r * magic >= pow2s) { ok = false; break; }
    }
    if (ok) return MagicDivInfo{static_cast<uint64_t>(magic), s, false};
  }
  // Fallback for W=32 where ceil(2^s / d) lies in [2^32, 2^33 - 1] (e.g. d=7):
  // Let magic = ceil(2^s / d) - 2^32 < 2^32.
  // Then (x * (2^32 + magic)) >> s == (x + ((x * magic) >> 32)) >> (s - 32).
  if (bits == 32) {
    for (unsigned s = 33; s < 64; ++s) {
      unsigned __int128 pow2s = static_cast<unsigned __int128>(1) << s;
      unsigned __int128 fullMagic = (pow2s + d - 1) / d;
      unsigned __int128 pow32 = static_cast<unsigned __int128>(1) << 32;
      if (fullMagic < pow32 || fullMagic >= (pow32 << 1)) continue;
      unsigned __int128 e = fullMagic * d - pow2s;
      bool ok = true;
      for (uint64_t r = 0; r < d; ++r) {
        unsigned __int128 q = (xmax - r) / d;
        if (q * e + r * fullMagic >= pow2s) { ok = false; break; }
      }
      if (ok) return MagicDivInfo{static_cast<uint64_t>(fullMagic - pow32), s, true};
    }
  }
  return {};
}

// Fold dense identity/linear switches (common in AscendC ring-buffer event-ID
// dispatch: `switch (slot) { 0->0, 1->1, ..., 5->5, default: slot==6?6:7 }`,
// or uniform-intrinsic switches calling `SET.FLAG.REG(src, dst, id)` per case)
// into branchless `icmp ult + select` arithmetic.
void foldIdentitySwitches(Function& fn) {
  auto isPureSpeculatableBlock = [](BasicBlock* bb) -> bool {
    if (bb->empty()) return false;
    for (auto& I : *bb) {
      if (isa<PHINode>(&I)) return false;
      if (&I == bb->getTerminator()) continue;
      if (isa<CallBase>(&I) || I.mayReadOrWriteMemory() || !isSafeToSpeculativelyExecute(&I))
        return false;
    }
    return true;
  };

  std::vector<SwitchInst*> worklist;
  for (auto& bb : fn) {
    if (auto* sw = dyn_cast<SwitchInst>(bb.getTerminator()))
      if (sw->getNumCases() >= 3 && sw->getCondition()->getType()->isIntegerTy())
        worklist.push_back(sw);
  }

  for (SwitchInst* sw : worklist) {
    BasicBlock* srcBB = sw->getParent();
    if (!srcBB || srcBB->getTerminator() != sw) continue;
    Value* cond = sw->getCondition();
    auto* condTy = dyn_cast<IntegerType>(cond->getType());
    if (!condTy) continue;
    BasicBlock* defBB = sw->getDefaultDest();
    if (!defBB || defBB == srcBB) continue;

    // Pattern A: Cascading PHI-chain switch:
    //   defaultBB (single pred srcBB, pure ops, br B_1)
    //   -> B_1 (phi [defVal, defaultBB], [c_{k}, srcBB]; br B_2)
    //   -> ... -> B_m (finalBB, phi [prevPhi, B_{m-1}], [c_0, srcBB]; ...)
    bool foldedA = false;
    if (defBB->getSinglePredecessor() == srcBB && isPureSpeculatableBlock(defBB)) {
      if (auto* defBr = dyn_cast<BranchInst>(defBB->getTerminator());
          defBr && defBr->isUnconditional()) {
        BasicBlock* prev = defBB;
        BasicBlock* cur = defBr->getSuccessor(0);
        SmallVector<BasicBlock*, 16> chainBlocks;
        SmallPtrSet<BasicBlock*, 16> chainSet;
        std::unordered_map<BasicBlock*, int64_t> blockConstVal;
        PHINode* prevPhi = nullptr;
        Value* defVal = nullptr;
        PHINode* finalPhi = nullptr;
        BasicBlock* finalBB = nullptr;
        IntegerType* resTy = nullptr;
        bool chainOk = true;

        while (cur && cur != srcBB && cur != defBB && !chainSet.count(cur)) {
          unsigned nPreds = 0;
          bool hasPrev = false, hasSrc = false;
          for (BasicBlock* p : predecessors(cur)) {
            ++nPreds;
            if (p == prev) hasPrev = true;
            else if (p == srcBB) hasSrc = true;
          }
          if (nPreds != 2 || !hasPrev || !hasSrc) {
            chainOk = false;
            break;
          }
          PHINode* phi = nullptr;
          unsigned nPhis = 0;
          for (auto& p : cur->phis()) {
            phi = &p;
            ++nPhis;
          }
          if (nPhis != 1 || !phi->getType()->isIntegerTy()) {
            chainOk = false;
            break;
          }
          if (!resTy) resTy = cast<IntegerType>(phi->getType());
          else if (phi->getType() != resTy) {
            chainOk = false;
            break;
          }
          Value* fromPrev = phi->getIncomingValueForBlock(prev);
          auto* fromSrc = dyn_cast<ConstantInt>(phi->getIncomingValueForBlock(srcBB));
          if (!fromSrc) {
            chainOk = false;
            break;
          }
          if (!prevPhi) {
            defVal = fromPrev;
          } else {
            if (fromPrev != prevPhi || !prevPhi->hasOneUse()) {
              chainOk = false;
              break;
            }
          }
          chainBlocks.push_back(cur);
          chainSet.insert(cur);
          blockConstVal[cur] = fromSrc->getSExtValue();

          auto* br = dyn_cast<BranchInst>(cur->getTerminator());
          Instruction* firstNonPhi = &*cur->getFirstNonPHIIt();
          if (br && br->isUnconditional() && firstNonPhi == br) {
            prevPhi = phi;
            prev = cur;
            cur = br->getSuccessor(0);
          } else {
            finalPhi = phi;
            finalBB = cur;
            break;
          }
        }

        if (chainOk && finalBB && finalPhi && defVal && resTy &&
            resTy->getBitWidth() >= condTy->getBitWidth()) {
          const uint64_t numCases = sw->getNumCases();
          std::vector<std::optional<int64_t>> mapped(numCases);
          bool casesOk = true;
          for (auto& c : sw->cases()) {
            BasicBlock* dest = c.getCaseSuccessor();
            auto it = blockConstVal.find(dest);
            if (it == blockConstVal.end()) {
              casesOk = false;
              break;
            }
            uint64_t cv = c.getCaseValue()->getZExtValue();
            if (cv >= numCases || mapped[cv].has_value()) {
              casesOk = false;
              break;
            }
            mapped[cv] = it->second;
          }
          int64_t offset = 0;
          if (casesOk) {
            for (uint64_t i = 0; i < numCases; ++i) {
              if (!mapped[i].has_value()) {
                casesOk = false;
                break;
              }
              if (i == 0) offset = *mapped[0];
              else if (*mapped[i] != offset + static_cast<int64_t>(i)) {
                casesOk = false;
                break;
              }
            }
          }
          if (casesOk) {
            SmallVector<Instruction*, 8> toMove;
            for (auto& I : *defBB) {
              if (&I != defBB->getTerminator()) toMove.push_back(&I);
            }
            for (Instruction* I : toMove) I->moveBefore(sw->getIterator());

            Value* condExt = cond;
            if (resTy->getBitWidth() > condTy->getBitWidth())
              condExt = new ZExtInst(cond, resTy, "sw.zext", sw->getIterator());
            Value* linVal = condExt;
            if (offset != 0)
              linVal = BinaryOperator::CreateAdd(condExt, ConstantInt::get(resTy, offset),
                                                 "sw.add", sw->getIterator());

            Value* foldedVal = nullptr;
            if (auto* defSel = dyn_cast<SelectInst>(defVal)) {
              if (auto* defCmp = dyn_cast<ICmpInst>(defSel->getCondition());
                  defCmp && defCmp->getPredicate() == ICmpInst::ICMP_EQ) {
                Value* lhs = defCmp->getOperand(0);
                auto* rhsC = dyn_cast<ConstantInt>(defCmp->getOperand(1));
                auto* tC = dyn_cast<ConstantInt>(defSel->getTrueValue());
                bool sameCond = (lhs == cond) ||
                                (isa<ZExtInst>(lhs) && cast<ZExtInst>(lhs)->getOperand(0) == cond);
                if (sameCond && rhsC && tC &&
                    rhsC->getZExtValue() == numCases &&
                    tC->getSExtValue() == offset + static_cast<int64_t>(numCases)) {
                  auto* inRange = new ICmpInst(sw->getIterator(), ICmpInst::ICMP_ULT,
                                               cond, ConstantInt::get(condTy, numCases + 1),
                                               "sw.inrange");
                  foldedVal = SelectInst::Create(inRange, linVal, defSel->getFalseValue(),
                                                 "sw.fold", sw->getIterator());
                }
              }
            }
            if (!foldedVal) {
              auto* inRange = new ICmpInst(sw->getIterator(), ICmpInst::ICMP_ULT,
                                           cond, ConstantInt::get(condTy, numCases),
                                           "sw.inrange");
              foldedVal = SelectInst::Create(inRange, linVal, defVal,
                                             "sw.fold", sw->getIterator());
            }

            finalPhi->replaceAllUsesWith(foldedVal);
            finalPhi->eraseFromParent();
            BranchInst::Create(finalBB, sw->getIterator());
            sw->eraseFromParent();

            if (auto* defSel = dyn_cast<SelectInst>(defVal); defSel && defSel->use_empty()) {
              Value* c = defSel->getCondition();
              defSel->eraseFromParent();
              if (auto* ci = dyn_cast<Instruction>(c); ci && ci->use_empty())
                ci->eraseFromParent();
            }

            defBB->dropAllReferences();
            defBB->eraseFromParent();
            for (size_t i = 0; i + 1 < chainBlocks.size(); ++i) {
              chainBlocks[i]->dropAllReferences();
              chainBlocks[i]->eraseFromParent();
            }
            MergeBlockIntoPredecessor(finalBB);
            foldedA = true;
          }
        }
      }
    }
    if (foldedA) continue;

    // Pattern B: Uniform single-intrinsic switch (SET.FLAG.REG / WAIT.FLAG.REG).
    auto extractSingleFlagCall = [&](BasicBlock* bb, BasicBlock*& mergeOut) -> CallInst* {
      if (!bb || bb == srcBB || bb->getSinglePredecessor() != srcBB) return nullptr;
      if (!bb->phis().empty()) return nullptr;
      auto* br = dyn_cast<BranchInst>(bb->getTerminator());
      if (!br || !br->isUnconditional()) return nullptr;
      Instruction* first = &bb->front();
      if (first->getNextNode() != br) return nullptr;
      auto* call = dyn_cast<CallInst>(first);
      if (!call || !call->getType()->isVoidTy() || call->hasOperandBundles()) return nullptr;
      auto* callee = call->getCalledFunction();
      if (!callee || !callee->isDeclaration()) return nullptr;
      StringRef name = callee->getName();
      if (name != "llvm.hivm.SET.FLAG.REG" && name != "llvm.hivm.WAIT.FLAG.REG")
        return nullptr;
      if (call->arg_size() != 3 || !call->getArgOperand(2)->getType()->isIntegerTy(64))
        return nullptr;
      mergeOut = br->getSuccessor(0);
      return call;
    };

    BasicBlock* mergeBB = nullptr;
    CallInst* defCall = extractSingleFlagCall(defBB, mergeBB);
    if (!defCall || !mergeBB || !mergeBB->phis().empty()) continue;
    auto* defIdC = dyn_cast<ConstantInt>(defCall->getArgOperand(2));
    if (!defIdC) continue;

    const uint64_t numCases = sw->getNumCases();
    std::vector<std::optional<int64_t>> mapped(numCases);
    SmallVector<BasicBlock*, 16> caseBlocks;
    SmallPtrSet<BasicBlock*, 16> seenBlocks;
    seenBlocks.insert(defBB);
    bool unifOk = true;
    for (auto& c : sw->cases()) {
      BasicBlock* dest = c.getCaseSuccessor();
      if (!seenBlocks.insert(dest).second) {
        unifOk = false;
        break;
      }
      BasicBlock* cMerge = nullptr;
      CallInst* cCall = extractSingleFlagCall(dest, cMerge);
      if (!cCall || cMerge != mergeBB ||
          cCall->getCalledFunction() != defCall->getCalledFunction() ||
          cCall->getArgOperand(0) != defCall->getArgOperand(0) ||
          cCall->getArgOperand(1) != defCall->getArgOperand(1)) {
        unifOk = false;
        break;
      }
      auto* idC = dyn_cast<ConstantInt>(cCall->getArgOperand(2));
      uint64_t cv = c.getCaseValue()->getZExtValue();
      if (!idC || cv >= numCases || mapped[cv].has_value()) {
        unifOk = false;
        break;
      }
      mapped[cv] = idC->getSExtValue();
      caseBlocks.push_back(dest);
    }
    int64_t offset = 0;
    if (unifOk) {
      for (uint64_t i = 0; i < numCases; ++i) {
        if (!mapped[i].has_value()) {
          unifOk = false;
          break;
        }
        if (i == 0) offset = *mapped[0];
        else if (*mapped[i] != offset + static_cast<int64_t>(i)) {
          unifOk = false;
          break;
        }
      }
    }
    if (!unifOk) continue;

    auto* i64Ty = Type::getInt64Ty(fn.getContext());
    Value* condExt = cond;
    if (condTy->getBitWidth() < 64)
      condExt = new ZExtInst(cond, i64Ty, "sw.zext", sw->getIterator());
    Value* linVal = condExt;
    if (offset != 0)
      linVal = BinaryOperator::CreateAdd(condExt, ConstantInt::get(i64Ty, offset),
                                         "sw.add", sw->getIterator());
    auto* inRange = new ICmpInst(sw->getIterator(), ICmpInst::ICMP_ULT,
                                 cond, ConstantInt::get(condTy, numCases), "sw.inrange");
    Value* evId = SelectInst::Create(inRange, linVal, defIdC, "sw.evid", sw->getIterator());
    auto* newCall = cast<CallInst>(defCall->clone());
    newCall->setArgOperand(2, evId);
    newCall->insertBefore(sw->getIterator());
    BranchInst::Create(mergeBB, sw->getIterator());
    sw->eraseFromParent();
    defBB->dropAllReferences();
    defBB->eraseFromParent();
    for (BasicBlock* cb : caseBlocks) {
      cb->dropAllReferences();
      cb->eraseFromParent();
    }
    MergeBlockIntoPredecessor(mergeBB);
  }
}

void strengthReduceSmallRem(Function& fn) {
  LLVMContext& ctx = fn.getContext();
  Type* i64Ty = Type::getInt64Ty(ctx);
  SmallVector<BinaryOperator*, 16> cands;
  for (auto& bb : fn) {
    for (auto& inst : bb) {
      auto* bin = dyn_cast<BinaryOperator>(&inst);
      if (!bin) continue;
      if (bin->getOpcode() != Instruction::URem && bin->getOpcode() != Instruction::SRem)
        continue;
      auto* dC = dyn_cast<ConstantInt>(bin->getOperand(1));
      if (!dC || dC->isNegative()) continue;
      uint64_t d = dC->getZExtValue();
      if (d < 3 || d > 20 || (d & (d - 1)) == 0) continue;
      cands.push_back(bin);
    }
  }
  for (auto* rem : cands) {
    Type* ty = rem->getType();
    if (!ty->isIntegerTy()) continue;
    unsigned bits = ty->getIntegerBitWidth();
    if (bits != 8 && bits != 16 && bits != 32 && bits != 64) continue;
    Value* lhs = rem->getOperand(0);
    uint64_t d = cast<ConstantInt>(rem->getOperand(1))->getZExtValue();
    bool isSigned = rem->getOpcode() == Instruction::SRem;
    if (isSigned && !isProvablyNonNegative(lhs)) continue;
    if (bits == 64 && !isProvablyU32Range(lhs)) continue;

    auto* remBB = rem->getParent();
    // Preserve div/rem pairs on the same dividend in the same block for
    // backend divRem fusion (and avoid breaking range-bound analysis when
    // the remainder feeds smin/smax in simplifyCubeState).
    bool hasDivOnSameLhs = false;
    for (auto& sibling : *remBB) {
      if ((sibling.getOpcode() == Instruction::UDiv || sibling.getOpcode() == Instruction::SDiv) &&
          sibling.getOperand(0) == lhs) {
        hasDivOnSameLhs = true;
        break;
      }
    }
    if (hasDivOnSameLhs) continue;

    auto feedsMinMax = [](Value* root) -> bool {
      SmallVector<std::pair<Value*, unsigned>, 8> work{{root, 0}};
      SmallPtrSet<Value*, 16> seen;
      while (!work.empty()) {
        auto [cur, depth] = work.pop_back_val();
        if (depth > 3 || !seen.insert(cur).second) continue;
        for (auto* u : cur->users()) {
          if (auto* call = dyn_cast<CallInst>(u)) {
            auto id = call->getIntrinsicID();
            if (id == Intrinsic::smin || id == Intrinsic::smax ||
                id == Intrinsic::umin || id == Intrinsic::umax)
              return true;
          } else if (isa<CastInst>(u)) {
            work.push_back({u, depth + 1});
          } else if (auto* bop = dyn_cast<BinaryOperator>(u)) {
            if (bop->getOpcode() == Instruction::Shl || bop->getOpcode() == Instruction::Mul)
              work.push_back({u, depth + 1});
          }
        }
      }
      return false;
    };
    if (feedsMinMax(rem)) continue;

    auto pos = rem->getIterator();
    // Special case: (x + 1) % d where x is known < d -> select (x + 1 == d), 0, (x + 1).
    if (auto* add = dyn_cast<BinaryOperator>(lhs); add && add->getOpcode() == Instruction::Add) {
      Value* base = nullptr;
      if (auto* c1 = dyn_cast<ConstantInt>(add->getOperand(1)); c1 && c1->isOne())
        base = add->getOperand(0);
      else if (auto* c0 = dyn_cast<ConstantInt>(add->getOperand(0)); c0 && c0->isOne())
        base = add->getOperand(1);
      if (base && isKnownLessThan(base, d, rem)) {
        auto* cmp = new ICmpInst(pos, ICmpInst::ICMP_EQ, lhs, ConstantInt::get(ty, d));
        auto* sel = SelectInst::Create(cmp, ConstantInt::get(ty, 0), lhs, "", pos);
        rem->replaceAllUsesWith(sel);
        rem->eraseFromParent();
        continue;
      }
    }

    unsigned effBits = (bits == 64) ? 32 : bits;
    auto info = computeMagicU(effBits, d);
    if (!info) continue;

    Value* x64 = (bits == 64) ? lhs : CastInst::Create(Instruction::ZExt, lhs, i64Ty, "", pos);
    Value* q64 = nullptr;
    if (!info->addX) {
      auto* prod = BinaryOperator::Create(
          Instruction::Mul, x64, ConstantInt::get(i64Ty, info->magic), "", pos);
      prod->setHasNoUnsignedWrap(true);
      q64 = BinaryOperator::Create(
          Instruction::LShr, prod, ConstantInt::get(i64Ty, info->shift), "", pos);
    } else {
      auto* prod = BinaryOperator::Create(
          Instruction::Mul, x64, ConstantInt::get(i64Ty, info->magic), "", pos);
      prod->setHasNoUnsignedWrap(true);
      auto* t = BinaryOperator::Create(
          Instruction::LShr, prod, ConstantInt::get(i64Ty, 32), "", pos);
      auto* sum = BinaryOperator::Create(Instruction::Add, x64, t, "", pos);
      sum->setHasNoUnsignedWrap(true);
      q64 = BinaryOperator::Create(
          Instruction::LShr, sum, ConstantInt::get(i64Ty, info->shift - 32), "", pos);
    }
    Value* q = (bits == 64) ? q64 : CastInst::Create(Instruction::Trunc, q64, ty, "", pos);
    auto* qd = BinaryOperator::Create(Instruction::Mul, q, ConstantInt::get(ty, d), "", pos);
    auto* res = BinaryOperator::Create(Instruction::Sub, lhs, qd, "", pos);
    rem->replaceAllUsesWith(res);
    rem->eraseFromParent();
  }
}

}  // namespace

void simplifyFrame(llvm::Function& fn, bool unrollCubeLoops) {
  if (fn.empty() || !fn.getParent() || !fn.getParent()->getDataLayout().isLittleEndian()) return;
  // A raw BF16 scalar copy has no floating-point consumer. Keep the
  // original access widths, order, pointers and alignments, lowering the
  // pair through the supported i16 transport without FP conversion.
  for (auto& bb : fn) {
    for (auto& inst : make_early_inc_range(bb)) {
      auto* load = dyn_cast<LoadInst>(&inst);
      if (!load || !load->getType()->isBFloatTy() || !load->isSimple() ||
          !load->hasOneUse() || load->getPointerAddressSpace()!=1 ||
          load->getAlign().value()<2 || load->hasMetadataOtherThanDebugLoc()) continue;
      auto* store = dyn_cast_or_null<StoreInst>(load->getNextNode());
      if (!store || !store->isSimple() || store->getValueOperand()!=load ||
          store->getPointerAddressSpace()!=6 || store->getAlign().value()<2 ||
          store->hasMetadataOtherThanDebugLoc()) continue;
      auto* word = new LoadInst(Type::getInt16Ty(fn.getContext()),load->getPointerOperand(),
                                "bf16.bits",false,load->getAlign(),load->getIterator());
      store->setOperand(0,word);
      load->eraseFromParent();
    }
  }
  std::vector<llvm::AllocaInst*> slots;
  for (auto& inst : fn.getEntryBlock())
    if (auto* slot = llvm::dyn_cast<llvm::AllocaInst>(&inst)) slots.push_back(slot);
  for (auto* slot : slots) foldPadding(slot);
  splitPackedI64Phis(fn);

  // General-purpose small-trip-count loop unroller (2 <= tc <= 8, single-block
  // or simple-guard diamond body, body <= 40 non-phi insts, tc * body <= 240).
  // Allows scalar ops + MTE2/MTE3 copy intrinsics + DCCI; strictly forbids
  // VF calls and barrier/flag/sync intrinsics so giant outer loops stay rolled.
  auto isMteOrDcciCall = [](const llvm::CallBase& call) -> bool {
    if (call.getCallingConv() == 999 || call.hasOperandBundles()) return false;
    auto* callee = call.getCalledFunction();
    if (!callee || !callee->isDeclaration()) return false;
    llvm::StringRef name = callee->getName();
    return name.starts_with("llvm.hivm.MOV.UB.TO.OUT.") ||
           name.starts_with("llvm.hivm.MOV.OUT.TO.UB.") ||
           name.starts_with("llvm.hivm.copy_ub_to_gm") ||
           name.starts_with("llvm.hivm.copy_gm_to_ub") ||
           name.starts_with("llvm.hivm.DCCI.");
  };
  auto isUnrollableLoopInst = [&](const llvm::Instruction& inst) -> bool {
    if (llvm::isa<llvm::AllocaInst>(&inst)) return false;
    if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&inst))
      return !ld->isVolatile() && !ld->isAtomic();
    if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&inst))
      return !st->isVolatile() && !st->isAtomic();
    if (auto* call = llvm::dyn_cast<llvm::CallBase>(&inst)) {
      if (isMteOrDcciCall(*call)) return true;
      if (call->getCallingConv() == 999 || call->hasOperandBundles()) return false;
      auto* callee = call->getCalledFunction();
      if (!callee || !callee->isDeclaration()) return false;
      switch (callee->getIntrinsicID()) {
        case llvm::Intrinsic::dbg_value:
        case llvm::Intrinsic::dbg_declare:
        case llvm::Intrinsic::dbg_assign:
        case llvm::Intrinsic::assume:
        case llvm::Intrinsic::experimental_noalias_scope_decl:
        case llvm::Intrinsic::annotation:
        case llvm::Intrinsic::umin:
        case llvm::Intrinsic::umax:
        case llvm::Intrinsic::smin:
        case llvm::Intrinsic::smax:
        case llvm::Intrinsic::abs:
        case llvm::Intrinsic::ctlz:
        case llvm::Intrinsic::cttz:
        case llvm::Intrinsic::ctpop:
        case llvm::Intrinsic::fshl:
        case llvm::Intrinsic::fshr:
        case llvm::Intrinsic::bitreverse:
        case llvm::Intrinsic::bswap:
          return true;
        default:
          return false;
      }
    }
    return true;
  };
  auto tryFoldCloned = [](llvm::Instruction* dup) -> llvm::Value* {
    if (auto* bin = llvm::dyn_cast<llvm::BinaryOperator>(dup)) {
      auto* lhs = bin->getOperand(0);
      auto* rhs = bin->getOperand(1);
      auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(lhs);
      auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(rhs);
      if (c0 && c1) {
        const llvm::APInt& a = c0->getValue();
        const llvm::APInt& b = c1->getValue();
        switch (bin->getOpcode()) {
          case llvm::Instruction::Add: return llvm::ConstantInt::get(bin->getType(), a + b);
          case llvm::Instruction::Sub: return llvm::ConstantInt::get(bin->getType(), a - b);
          case llvm::Instruction::Mul: return llvm::ConstantInt::get(bin->getType(), a * b);
          case llvm::Instruction::And: return llvm::ConstantInt::get(bin->getType(), a & b);
          case llvm::Instruction::Or:  return llvm::ConstantInt::get(bin->getType(), a | b);
          case llvm::Instruction::Xor: return llvm::ConstantInt::get(bin->getType(), a ^ b);
          case llvm::Instruction::Shl:
            if (b.ult(a.getBitWidth())) return llvm::ConstantInt::get(bin->getType(), a.shl(b));
            break;
          case llvm::Instruction::LShr:
            if (b.ult(a.getBitWidth())) return llvm::ConstantInt::get(bin->getType(), a.lshr(b));
            break;
          case llvm::Instruction::AShr:
            if (b.ult(a.getBitWidth())) return llvm::ConstantInt::get(bin->getType(), a.ashr(b));
            break;
          default: break;
        }
      }
      if (bin->getOpcode() == llvm::Instruction::Add) {
        if (c1 && c1->isZero()) return lhs;
        if (c0 && c0->isZero()) return rhs;
      } else if (bin->getOpcode() == llvm::Instruction::Or) {
        if (c1 && c1->isZero()) return lhs;
        if (c0 && c0->isZero()) return rhs;
      } else if (bin->getOpcode() == llvm::Instruction::Mul) {
        if (c1 && c1->isZero()) return c1;
        if (c0 && c0->isZero()) return c0;
        if (c1 && c1->isOne()) return lhs;
        if (c0 && c0->isOne()) return rhs;
      } else if (bin->getOpcode() == llvm::Instruction::And) {
        if (c1 && c1->isZero()) return c1;
        if (c0 && c0->isZero()) return c0;
      }
    } else if (auto* cast = llvm::dyn_cast<llvm::CastInst>(dup)) {
      if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(cast->getOperand(0))) {
        if (cast->getType()->isIntegerTy()) {
          unsigned dstBits = cast->getType()->getIntegerBitWidth();
          if (cast->getOpcode() == llvm::Instruction::ZExt)
            return llvm::ConstantInt::get(cast->getType(), c0->getValue().zext(dstBits));
          if (cast->getOpcode() == llvm::Instruction::SExt)
            return llvm::ConstantInt::get(cast->getType(), c0->getValue().sext(dstBits));
          if (cast->getOpcode() == llvm::Instruction::Trunc)
            return llvm::ConstantInt::get(cast->getType(), c0->getValue().trunc(dstBits));
        }
      }
    }
    return nullptr;
  };
  for (int uiter = 0; uiter < 512; ++uiter) {
    llvm::BasicBlock* header = nullptr;
    llvm::BasicBlock* latch = nullptr;
    llvm::BasicBlock* exitBB = nullptr;
    llvm::SmallVector<llvm::BasicBlock*, 4> loopBlocks;
    llvm::SmallVector<llvm::BasicBlock*, 4> prePreds;
    llvm::PHINode* ivPhi = nullptr;
    llvm::Instruction* ivNext = nullptr;
    llvm::ICmpInst* cmpInst = nullptr;
    int64_t initVal = 0, stepVal = 0;
    unsigned tc = 0;

    for (auto& bb : fn) {
      auto* br = llvm::dyn_cast<llvm::BranchInst>(bb.getTerminator());
      if (!br || !br->isConditional()) continue;
      auto* cmp = llvm::dyn_cast<llvm::ICmpInst>(br->getCondition());
      if (!cmp || cmp->getParent() != &bb || !cmp->hasOneUse()) continue;

      for (int dir = 0; dir < 2 && !header; ++dir) {
        bool backOnTrue = (dir == 0);
        llvm::BasicBlock* candHeader = br->getSuccessor(backOnTrue ? 0 : 1);
        llvm::BasicBlock* candExit = br->getSuccessor(backOnTrue ? 1 : 0);
        if (candHeader == candExit || candHeader == &fn.getEntryBlock()) continue;

        llvm::SmallVector<llvm::BasicBlock*, 4> candBlocks;
        if (candHeader == &bb) {
          // Shape A: Single-block self-loop.
          candBlocks.push_back(candHeader);
        } else {
          // Shape B: Simple-guard half-diamond or full-diamond loop.
          auto* hBr = llvm::dyn_cast<llvm::BranchInst>(candHeader->getTerminator());
          if (!hBr || !hBr->isConditional()) continue;
          llvm::BasicBlock* s0 = hBr->getSuccessor(0);
          llvm::BasicBlock* s1 = hBr->getSuccessor(1);
          if (s0 == s1) continue;
          if (s0 == &bb || s1 == &bb) {
            // Half-diamond: header -> {body, latch}, body -> latch.
            llvm::BasicBlock* body = (s0 == &bb) ? s1 : s0;
            if (body == candHeader || body == &bb || body == candExit) continue;
            if (body->getSinglePredecessor() != candHeader) continue;
            auto* bBr = llvm::dyn_cast<llvm::BranchInst>(body->getTerminator());
            if (!bBr || bBr->isConditional() || bBr->getSuccessor(0) != &bb) continue;
            unsigned lPreds = 0;
            bool okLatch = true;
            for (auto* p : llvm::predecessors(&bb)) {
              ++lPreds;
              if (p != candHeader && p != body) okLatch = false;
            }
            if (!okLatch || lPreds != 2) continue;
            candBlocks = {candHeader, body, &bb};
          } else {
            // Full diamond: header -> {thenBB, elseBB}, both -> latch.
            if (s0 == candHeader || s1 == candHeader || s0 == candExit || s1 == candExit) continue;
            if (s0->getSinglePredecessor() != candHeader || s1->getSinglePredecessor() != candHeader) continue;
            auto* tBr = llvm::dyn_cast<llvm::BranchInst>(s0->getTerminator());
            auto* fBr = llvm::dyn_cast<llvm::BranchInst>(s1->getTerminator());
            if (!tBr || tBr->isConditional() || tBr->getSuccessor(0) != &bb) continue;
            if (!fBr || fBr->isConditional() || fBr->getSuccessor(0) != &bb) continue;
            unsigned lPreds = 0;
            bool okLatch = true;
            for (auto* p : llvm::predecessors(&bb)) {
              ++lPreds;
              if (p != s0 && p != s1) okLatch = false;
            }
            if (!okLatch || lPreds != 2) continue;
            candBlocks = {candHeader, s0, s1, &bb};
          }
        }

        // Check predecessors of candHeader: must have latch once, >= 1 external pred,
        // no duplicate predecessor edges, and no other internal loop block as pred.
        llvm::SmallPtrSet<llvm::BasicBlock*, 4> blockSet(candBlocks.begin(), candBlocks.end());
        llvm::SmallVector<llvm::BasicBlock*, 4> candPrePreds;
        llvm::SmallPtrSet<llvm::BasicBlock*, 8> seenPreds;
        unsigned latchPredCnt = 0;
        bool badPred = false;
        for (auto* p : llvm::predecessors(candHeader)) {
          if (!seenPreds.insert(p).second) { badPred = true; break; }
          if (p == &bb) {
            ++latchPredCnt;
          } else if (blockSet.count(p)) {
            badPred = true; break;
          } else {
            candPrePreds.push_back(p);
          }
        }
        if (badPred || latchPredCnt != 1 || candPrePreds.empty()) continue;

        // Check instruction legality and body size across all loop blocks.
        bool legal = true;
        bool hasMte = false;
        bool hasUbAccess = false;
        unsigned bodyCnt = 0;
        for (auto* lb : candBlocks) {
          for (auto& inst : *lb) {
            if (llvm::isa<llvm::PHINode>(inst) || inst.isTerminator() || &inst == cmp) continue;
            if (!isUnrollableLoopInst(inst)) { legal = false; break; }
            if (auto* call = llvm::dyn_cast<llvm::CallBase>(&inst); call && isMteOrDcciCall(*call))
              hasMte = true;
            if (auto* ld = llvm::dyn_cast<llvm::LoadInst>(&inst); ld && ld->getPointerAddressSpace() == 6)
              hasUbAccess = true;
            if (auto* st = llvm::dyn_cast<llvm::StoreInst>(&inst); st && st->getPointerAddressSpace() == 6)
              hasUbAccess = true;
            // Inner diamond branch blocks must not have uses escaping outside the loop.
            if (lb != candHeader && lb != &bb) {
              for (auto* u : inst.users()) {
                auto* ui = llvm::dyn_cast<llvm::Instruction>(u);
                if (!ui || !blockSet.count(ui->getParent())) { legal = false; break; }
              }
              if (!legal) break;
            }
            ++bodyCnt;
          }
          if (!legal) break;
        }
        if (!legal || bodyCnt == 0 || bodyCnt > 40) continue;

        // Preserve 2-D scalar UB copy inner loops (single-block pure scalar UB loop
        // whose preheader is an outer loop header with PHIs) for ScalarCopy.h.
        if (candBlocks.size() == 1 && !hasMte && hasUbAccess &&
            candPrePreds.size() == 1 && !candPrePreds[0]->phis().empty()) continue;

        // Match constant-trip-count induction variable in candHeader.
        for (auto& phi : candHeader->phis()) {
          if (!phi.getType()->isIntegerTy() || phi.getType()->getIntegerBitWidth() > 64) continue;
          llvm::ConstantInt* initC = nullptr;
          bool sameInit = true;
          for (auto* p : candPrePreds) {
            auto* c = llvm::dyn_cast<llvm::ConstantInt>(phi.getIncomingValueForBlock(p));
            if (!c || (initC && initC->getValue() != c->getValue())) { sameInit = false; break; }
            initC = c;
          }
          if (!sameInit || !initC) continue;
          auto* add = llvm::dyn_cast<llvm::BinaryOperator>(phi.getIncomingValueForBlock(&bb));
          if (!add || (add->getParent() != &bb && add->getParent() != candHeader) ||
              add->getOpcode() != llvm::Instruction::Add) continue;
          llvm::Value* a0 = add->getOperand(0);
          llvm::Value* a1 = add->getOperand(1);
          llvm::ConstantInt* stepC = nullptr;
          if (a0 == &phi) stepC = llvm::dyn_cast<llvm::ConstantInt>(a1);
          else if (a1 == &phi) stepC = llvm::dyn_cast<llvm::ConstantInt>(a0);
          if (!stepC || stepC->getSExtValue() <= 0) continue;
          llvm::Value* lhs = cmp->getOperand(0);
          llvm::Value* rhs = cmp->getOperand(1);
          auto pred = cmp->getPredicate();
          if (rhs == add) { std::swap(lhs, rhs); pred = llvm::ICmpInst::getSwappedPredicate(pred); }
          if (lhs != add) continue;
          auto* boundC = llvm::dyn_cast<llvm::ConstantInt>(rhs);
          if (!boundC) continue;
          bool okPred = (backOnTrue && (pred == llvm::ICmpInst::ICMP_ULT || pred == llvm::ICmpInst::ICMP_SLT || pred == llvm::ICmpInst::ICMP_NE)) ||
                        (!backOnTrue && (pred == llvm::ICmpInst::ICMP_EQ || pred == llvm::ICmpInst::ICMP_UGE || pred == llvm::ICmpInst::ICMP_SGE));
          if (!okPred) continue;
          int64_t iv0 = initC->getSExtValue();
          int64_t st = stepC->getSExtValue();
          int64_t bd = boundC->getSExtValue();
          if ((pred == llvm::ICmpInst::ICMP_ULT || pred == llvm::ICmpInst::ICMP_UGE) && (iv0 < 0 || bd < 0))
            continue;
          if (bd <= iv0) continue;
          if ((bd - iv0) % st != 0 && (pred == llvm::ICmpInst::ICMP_EQ || pred == llvm::ICmpInst::ICMP_NE)) continue;
          int64_t trips = (bd - iv0 + st - 1) / st;
          if (trips < 2 || trips > 8) continue;
          if (static_cast<unsigned>(trips) * bodyCnt > 240) continue;

          header = candHeader;
          latch = &bb;
          exitBB = candExit;
          loopBlocks = std::move(candBlocks);
          prePreds = std::move(candPrePreds);
          ivPhi = &phi;
          ivNext = add;
          cmpInst = cmp;
          initVal = iv0;
          stepVal = st;
          tc = static_cast<unsigned>(trips);
          break;
        }
      }
      if (header) break;
    }
    if (!header) break;

    // Unroll the matched loop into tc straight-line iterations inserted before header.
    llvm::LLVMContext& ctx = fn.getContext();
    std::unordered_map<llvm::PHINode*, llvm::Value*> curHeaderPhi;
    llvm::BasicBlock* firstHeaderBB = nullptr;
    llvm::BasicBlock* prevLatchBB = nullptr;
    llvm::SmallVector<llvm::BasicBlock*, 8> mergeableHeaders;
    std::unordered_map<llvm::Value*, llvm::Value*> lastValMap;

    for (unsigned iter = 0; iter < tc; ++iter) {
      std::unordered_map<llvm::BasicBlock*, llvm::BasicBlock*> bbMap;
      for (auto* origBB : loopBlocks)
        bbMap[origBB] = llvm::BasicBlock::Create(ctx, "", &fn, header);

      if (iter == 0) {
        firstHeaderBB = bbMap[header];
        for (auto& phi : header->phis()) {
          if (&phi == ivPhi) {
            curHeaderPhi[&phi] = llvm::ConstantInt::get(phi.getType(), initVal);
          } else if (prePreds.size() == 1) {
            curHeaderPhi[&phi] = phi.getIncomingValueForBlock(prePreds[0]);
          } else {
            auto* newPhi = llvm::PHINode::Create(phi.getType(), prePreds.size(), "", firstHeaderBB);
            for (auto* p : prePreds)
              newPhi->addIncoming(phi.getIncomingValueForBlock(p), p);
            curHeaderPhi[&phi] = newPhi;
          }
        }
      } else {
        llvm::BranchInst::Create(bbMap[header], prevLatchBB);
        mergeableHeaders.push_back(bbMap[header]);
      }

      std::unordered_map<llvm::Value*, llvm::Value*> valMap;
      for (auto& phi : header->phis()) {
        if (&phi == ivPhi)
          valMap[&phi] = llvm::ConstantInt::get(phi.getType(), initVal + static_cast<int64_t>(iter) * stepVal);
        else
          valMap[&phi] = curHeaderPhi[&phi];
      }

      auto remap = [&](llvm::Value* v) -> llvm::Value* {
        if (auto it = valMap.find(v); it != valMap.end()) return it->second;
        return v;
      };

      for (auto* origBB : loopBlocks) {
        llvm::BasicBlock* newBB = bbMap[origBB];
        if (origBB != header) {
          for (auto& phi : origBB->phis()) {
            auto* newPhi = llvm::PHINode::Create(phi.getType(), phi.getNumIncomingValues(), "", newBB);
            for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
              llvm::Value* iv = remap(phi.getIncomingValue(i));
              llvm::BasicBlock* ib = phi.getIncomingBlock(i);
              if (auto bit = bbMap.find(ib); bit != bbMap.end()) ib = bit->second;
              newPhi->addIncoming(iv, ib);
            }
            valMap[&phi] = newPhi;
          }
        }
        for (auto& inst : *origBB) {
          if (llvm::isa<llvm::PHINode>(inst) || inst.isTerminator() || &inst == cmpInst) continue;
          if (&inst == ivNext) {
            valMap[&inst] = llvm::ConstantInt::get(inst.getType(), initVal + static_cast<int64_t>(iter + 1) * stepVal);
            continue;
          }
          if (auto* call = llvm::dyn_cast<llvm::CallInst>(&inst);
              call && call->getIntrinsicID() == llvm::Intrinsic::annotation) {
            llvm::Value* arg0 = remap(call->getArgOperand(0));
            if (llvm::isa<llvm::ConstantInt>(arg0)) {
              valMap[&inst] = arg0;
              continue;
            }
          }
          auto* dup = inst.clone();
          for (unsigned oi = 0; oi < dup->getNumOperands(); ++oi)
            dup->setOperand(oi, remap(dup->getOperand(oi)));
          if (llvm::Value* folded = tryFoldCloned(dup)) {
            dup->deleteValue();
            valMap[&inst] = folded;
            continue;
          }
          dup->insertInto(newBB, newBB->end());
          valMap[&inst] = dup;
        }
        if (origBB != latch) {
          auto* origBr = llvm::cast<llvm::BranchInst>(origBB->getTerminator());
          if (origBr->isUnconditional()) {
            llvm::BranchInst::Create(bbMap[origBr->getSuccessor(0)], newBB);
          } else {
            llvm::BranchInst::Create(bbMap[origBr->getSuccessor(0)],
                                     bbMap[origBr->getSuccessor(1)],
                                     remap(origBr->getCondition()), newBB);
          }
        }
      }

      prevLatchBB = bbMap[latch];
      std::unordered_map<llvm::PHINode*, llvm::Value*> nextHeaderPhi;
      for (auto& phi : header->phis()) {
        llvm::Value* backV = phi.getIncomingValueForBlock(latch);
        nextHeaderPhi[&phi] = remap(backV);
      }
      curHeaderPhi = std::move(nextHeaderPhi);

      if (iter + 1 == tc) {
        llvm::BranchInst::Create(exitBB, prevLatchBB);
        lastValMap = std::move(valMap);
      }
    }

    // Rewire predecessors -> firstHeaderBB, exitBB PHIs -> prevLatchBB, and external uses.
    for (auto* p : prePreds)
      p->getTerminator()->replaceSuccessorWith(header, firstHeaderBB);
    for (auto& phi : exitBB->phis()) {
      for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
        if (phi.getIncomingBlock(i) == latch)
          phi.setIncomingBlock(i, prevLatchBB);
      }
    }
    for (auto* origBB : loopBlocks) {
      for (auto& inst : *origBB) {
        if (auto it = lastValMap.find(&inst); it != lastValMap.end())
          inst.replaceAllUsesWith(it->second);
      }
    }
    for (auto* origBB : loopBlocks) origBB->dropAllReferences();
    for (auto* origBB : loopBlocks) origBB->eraseFromParent();

    // Collapse trivial fallthrough edges created between iterations and at boundaries.
    for (auto* hBB : mergeableHeaders) llvm::MergeBlockIntoPredecessor(hBB);
    llvm::MergeBlockIntoPredecessor(firstHeaderBB);
    llvm::MergeBlockIntoPredecessor(exitBB);
  }
  if (unrollCubeLoops) unrollSmallCubeLoops(fn);
  strengthReduceSmallRem(fn);
  foldIdentitySwitches(fn);
}

// Conservative IR Loop Strength Reduction (LSR) for strided L1/L0/UB/GM
// induction pointers and scaled IV arithmetic inside single-latch innermost
// loops (gated behind --opt-lsr). Caps promoted PHIs at 4 per inner loop to
// avoid increasing register pressure or triggering scalar spilling.
void reduceLoopStrength(llvm::Function& fn) {
  if (fn.isDeclaration() || fn.size() < 2) return;
  DominatorTree dom(fn);
  LoopInfo LI(dom);
  const DataLayout& DL = fn.getParent()->getDataLayout();
  auto* i8Ty = Type::getInt8Ty(fn.getContext());
  auto* i64Ty = Type::getInt64Ty(fn.getContext());

  constexpr size_t maxLSRPerLoopCube = 4;
  constexpr size_t maxLSRPerLoopVec = 2;
  const bool isCubeKernel = fn.hasFnAttribute("cube-only-kernel");
  const size_t maxLSRPerLoop = isCubeKernel ? maxLSRPerLoopCube : maxLSRPerLoopVec;

  auto loops = LI.getLoopsInPreorder();
  for (Loop* L : loops) {
    if (!L->isInnermost()) continue;
    BasicBlock* header = L->getHeader();
    BasicBlock* latch = L->getLoopLatch();
    if (!header || !latch) continue;

    // Require a single outside predecessor (preheader) dominating the header.
    BasicBlock* preheader = L->getLoopPreheader();
    if (!preheader) {
      BasicBlock* outside = nullptr;
      unsigned outCount = 0;
      for (BasicBlock* pred : predecessors(header)) {
        if (!L->contains(pred)) {
          outside = pred;
          ++outCount;
        }
      }
      if (outCount != 1 || !outside || !dom.dominates(outside, header)) continue;
      preheader = outside;
    }

    // Collect simple integer induction variables in the loop header:
    //   iv = phi i64 [ init, preheader ], [ iv +/- const_step, latch ]
    std::unordered_map<PHINode*, std::pair<Value*, int64_t>> ivInfo;
    for (PHINode& phi : header->phis()) {
      if (!phi.getType()->isIntegerTy(64)) continue;
      if (phi.getNumIncomingValues() != 2) continue;
      int preIdx = phi.getBasicBlockIndex(preheader);
      int latchIdx = phi.getBasicBlockIndex(latch);
      if (preIdx < 0 || latchIdx < 0) continue;
      Value* init = phi.getIncomingValue(preIdx);
      auto* next = dyn_cast<BinaryOperator>(phi.getIncomingValue(latchIdx));
      if (!next) continue;
      int64_t step = 0;
      if (next->getOpcode() == Instruction::Add) {
        if (next->getOperand(0) == &phi) {
          if (auto* c = dyn_cast<ConstantInt>(next->getOperand(1)))
            step = c->getSExtValue();
        } else if (next->getOperand(1) == &phi) {
          if (auto* c = dyn_cast<ConstantInt>(next->getOperand(0)))
            step = c->getSExtValue();
        }
      } else if (next->getOpcode() == Instruction::Sub) {
        if (next->getOperand(0) == &phi) {
          if (auto* c = dyn_cast<ConstantInt>(next->getOperand(1))) {
            int64_t v = c->getSExtValue();
            if (v != INT64_MIN) step = -v;
          }
        }
      }
      if (step != 0) ivInfo[&phi] = {init, step};
    }
    if (ivInfo.empty()) continue;

    auto isLoopInvariant = [&](Value* v) -> bool {
      if (isa<Constant>(v) || isa<Argument>(v)) return true;
      if (auto* inst = dyn_cast<Instruction>(v)) {
        return !L->contains(inst->getParent()) &&
               dom.dominates(inst->getParent(), preheader);
      }
      return false;
    };

    auto matchScaledIV = [&](Value* v, PHINode*& outIV, int64_t& outScale) -> bool {
      if (auto* phi = dyn_cast<PHINode>(v)) {
        if (ivInfo.count(phi)) {
          outIV = phi;
          outScale = 1;
          return true;
        }
        return false;
      }
      auto* bin = dyn_cast<BinaryOperator>(v);
      if (!bin || !bin->getType()->isIntegerTy(64)) return false;
      if (bin->getOpcode() == Instruction::Shl) {
        auto* phi = dyn_cast<PHINode>(bin->getOperand(0));
        auto* c = dyn_cast<ConstantInt>(bin->getOperand(1));
        if (phi && c && ivInfo.count(phi)) {
          uint64_t sh = c->getZExtValue();
          if (sh > 0 && sh < 62) {
            outIV = phi;
            outScale = int64_t{1} << sh;
            return true;
          }
        }
      } else if (bin->getOpcode() == Instruction::Mul) {
        PHINode* phi = dyn_cast<PHINode>(bin->getOperand(0));
        ConstantInt* c = dyn_cast<ConstantInt>(bin->getOperand(1));
        if (!phi || !c) {
          phi = dyn_cast<PHINode>(bin->getOperand(1));
          c = dyn_cast<ConstantInt>(bin->getOperand(0));
        }
        if (phi && c && ivInfo.count(phi)) {
          int64_t mul = c->getSExtValue();
          if (mul != 0 && mul != 1 && mul != INT64_MIN) {
            outIV = phi;
            outScale = mul;
            return true;
          }
        }
      }
      return false;
    };

    auto safeMulI64 = [](int64_t a, int64_t b, int64_t& out) -> bool {
      __int128 prod = static_cast<__int128>(a) * static_cast<__int128>(b);
      if (prod < INT64_MIN || prod > INT64_MAX) return false;
      out = static_cast<int64_t>(prod);
      return true;
    };

    struct LsrGroup {
      bool isGep = false;
      Value* base = nullptr;
      PHINode* iv = nullptr;
      int64_t scaleBytes = 0;  // per-IV-unit multiplier (scale * elemSize)
      int64_t stride = 0;      // per-iteration increment (step * scaleBytes)
      Type* type = nullptr;
      SmallVector<Instruction*, 4> insts;
      SmallVector<Instruction*, 4> indexOps;
      int score = 0;
    };

    std::vector<LsrGroup> groups;
    auto findOrAddGroup = [&](bool isGep, Value* base, PHINode* iv,
                              int64_t scaleBytes, int64_t stride,
                              Type* ty) -> LsrGroup& {
      for (auto& g : groups) {
        if (g.isGep == isGep && g.base == base && g.iv == iv &&
            g.stride == stride && g.type == ty)
          return g;
      }
      groups.push_back(LsrGroup{isGep, base, iv, scaleBytes, stride, ty, {}, {}, 0});
      return groups.back();
    };

    SmallPtrSet<Instruction*, 16> matchedGepIdx;

    // Pass 1: Match strided GEPs: gep <elemTy>, <inv_base>, <scaled_iv>
    for (BasicBlock* bb : L->blocks()) {
      for (Instruction& inst : *bb) {
        auto* gep = dyn_cast<GetElementPtrInst>(&inst);
        if (!gep || gep->getNumIndices() != 1) continue;
        Value* base = gep->getPointerOperand();
        if (!isLoopInvariant(base)) continue;
        Value* idx = gep->getOperand(1);
        if (!idx->getType()->isIntegerTy(64)) continue;
        PHINode* iv = nullptr;
        int64_t scale = 0;
        if (!matchScaledIV(idx, iv, scale)) continue;
        unsigned as = gep->getType()->getPointerAddressSpace();
        if (as == 6) {
          // Never rewrite UB pointers fed directly to VF calls (CallingConv 999).
          bool feedsVF = false;
          for (User* u : gep->users()) {
            if (auto* c = dyn_cast<CallInst>(u)) {
              if (c->getCallingConv() == 999 ||
                  (c->getCalledFunction() && c->getCalledFunction()->getCallingConv() == 999)) {
                feedsVF = true;
                break;
              }
            }
          }
          if (feedsVF) continue;
        }
        int64_t elemSize = static_cast<int64_t>(DL.getTypeAllocSize(gep->getSourceElementType()));
        if (elemSize <= 0) continue;
        int64_t scaleBytes = 0;
        if (!safeMulI64(scale, elemSize, scaleBytes)) continue;
        if (scaleBytes == 1 && isa<ConstantPointerNull>(base)) continue;
        int64_t step = ivInfo.at(iv).second;
        int64_t stride = 0;
        if (!safeMulI64(step, scaleBytes, stride) || stride == 0) continue;
        auto& g = findOrAddGroup(true, base, iv, scaleBytes, stride, gep->getType());
        g.insts.push_back(gep);
        if (auto* idxInst = dyn_cast<Instruction>(idx)) {
          if (idxInst != iv) {
            g.indexOps.push_back(idxInst);
            matchedGepIdx.insert(idxInst);
          }
        }
      }
    }

    // Pass 2: Match strided integer adds: add i64 <inv_base>, <scaled_iv> (scale > 1)
    for (BasicBlock* bb : L->blocks()) {
      for (Instruction& inst : *bb) {
        auto* bin = dyn_cast<BinaryOperator>(&inst);
        if (!bin || bin->getOpcode() != Instruction::Add || !bin->getType()->isIntegerTy(64))
          continue;
        if (matchedGepIdx.count(bin)) continue;
        Value* base = nullptr;
        Value* scaled = nullptr;
        PHINode* iv = nullptr;
        int64_t scale = 0;
        if (isLoopInvariant(bin->getOperand(0)) &&
            matchScaledIV(bin->getOperand(1), iv, scale) && scale != 1) {
          base = bin->getOperand(0);
          scaled = bin->getOperand(1);
        } else if (isLoopInvariant(bin->getOperand(1)) &&
                   matchScaledIV(bin->getOperand(0), iv, scale) && scale != 1) {
          base = bin->getOperand(1);
          scaled = bin->getOperand(0);
        } else {
          continue;
        }
        int64_t step = ivInfo.at(iv).second;
        int64_t stride = 0;
        if (!safeMulI64(step, scale, stride) || stride == 0) continue;
        auto& g = findOrAddGroup(false, base, iv, scale, stride, bin->getType());
        g.insts.push_back(bin);
        if (auto* idxInst = dyn_cast<Instruction>(scaled)) {
          if (idxInst != iv) g.indexOps.push_back(idxInst);
        }
      }
    }

    if (groups.empty()) continue;

    // Score and select at most maxLSRPerLoop groups.
    for (auto& g : groups) {
      bool baseDeadInLoop = false;
      if (isa<Instruction>(g.base) || isa<Argument>(g.base)) {
        SmallPtrSet<Instruction*, 8> grpSet(g.insts.begin(), g.insts.end());
        baseDeadInLoop = true;
        for (User* u : g.base->users()) {
          if (auto* ui = dyn_cast<Instruction>(u)) {
            if (L->contains(ui->getParent()) && !grpSet.count(ui)) {
              baseDeadInLoop = false;
              break;
            }
          }
        }
      }
      int64_t absStride = g.stride == INT64_MIN ? INT64_MAX : std::abs(g.stride);
      bool fitsAddi = absStride <= 4095;
      bool nonNullBase = !isa<ConstantPointerNull>(g.base);
      int occ = static_cast<int>(std::min<size_t>(g.insts.size(), 4));
      // On AIV (vector) kernels, register pressure is often near the 28-reg
      // ceiling; only allow strictly register-pressure-neutral LSR
      // (baseDeadInLoop && fitsAddi) so we never trigger scalar spilling.
      if (!isCubeKernel && !(baseDeadInLoop && fitsAddi)) {
        g.score = -1;
      } else {
        g.score = (baseDeadInLoop ? 100 : 0) + (fitsAddi ? 40 : 0) +
                  (nonNullBase ? 20 : 0) + occ * 15;
      }
    }

    std::vector<size_t> order(groups.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return groups[a].score > groups[b].score;
    });

    size_t promoted = 0;
    for (size_t idx : order) {
      if (promoted >= maxLSRPerLoop) break;
      auto& g = groups[idx];
      if (g.score < 0) break;
      Value* initIV = ivInfo.at(g.iv).first;
      Instruction* preTerm = preheader->getTerminator();
      Instruction* latchTerm = latch->getTerminator();

      Value* initVal = nullptr;
      auto* initC = dyn_cast<ConstantInt>(initIV);
      if (initC && initC->isZero()) {
        initVal = g.base;
      } else {
        Value* initOff = nullptr;
        if (initC) {
          int64_t off = 0;
          if (!safeMulI64(initC->getSExtValue(), g.scaleBytes, off)) continue;
          initOff = ConstantInt::get(i64Ty, off);
        } else if (g.scaleBytes == 1) {
          initOff = initIV;
        } else if (g.scaleBytes > 0 && (g.scaleBytes & (g.scaleBytes - 1)) == 0) {
          unsigned sh = static_cast<unsigned>(__builtin_ctzll(static_cast<uint64_t>(g.scaleBytes)));
          initOff = BinaryOperator::CreateShl(initIV, ConstantInt::get(i64Ty, sh),
                                              "lsr.init.shl", preTerm->getIterator());
        } else {
          initOff = BinaryOperator::CreateMul(initIV, ConstantInt::get(i64Ty, g.scaleBytes),
                                              "lsr.init.mul", preTerm->getIterator());
        }
        if (g.isGep) {
          initVal = GetElementPtrInst::Create(i8Ty, g.base, {initOff}, "lsr.init",
                                              preTerm->getIterator());
        } else {
          initVal = BinaryOperator::CreateAdd(g.base, initOff, "lsr.init",
                                              preTerm->getIterator());
        }
      }

      auto* phi = PHINode::Create(g.type, 2, g.isGep ? "lsr.ptr" : "lsr.iv",
                                  header->begin());
      phi->addIncoming(initVal, preheader);

      Value* nextVal = nullptr;
      auto* stepConst = ConstantInt::get(i64Ty, g.stride);
      if (g.isGep) {
        nextVal = GetElementPtrInst::Create(i8Ty, phi, {stepConst}, "lsr.next",
                                            latchTerm->getIterator());
      } else {
        nextVal = BinaryOperator::CreateAdd(phi, stepConst, "lsr.next",
                                            latchTerm->getIterator());
      }
      phi->addIncoming(nextVal, latch);

      for (Instruction* oldInst : g.insts) {
        oldInst->replaceAllUsesWith(phi);
        oldInst->eraseFromParent();
      }
      SmallPtrSet<Instruction*, 8> erasedIdx;
      for (Instruction* idxOp : g.indexOps) {
        if (!erasedIdx.count(idxOp) && idxOp->use_empty()) {
          erasedIdx.insert(idxOp);
          idxOp->eraseFromParent();
        }
      }
      ++promoted;
    }
  }
}

}  // namespace a5
