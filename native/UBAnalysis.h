#pragma once

#include "UBLayout.h"
#include <array>
#include <llvm/IR/Constants.h>
#include <llvm/Support/MathExtras.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/Analysis/ConstantFolding.h>
#include <llvm/Transforms/Utils/Local.h>

namespace a5 {
namespace ub_analysis {
using namespace llvm;
constexpr uint64_t capacity = ubCapacity;

inline bool is(const Value* v, uint64_t n) {
  auto* c = dyn_cast<ConstantInt>(v);
  return c && c->getBitWidth() <= 64 && c->getZExtValue() == n;
}

inline const BinaryOperator* op(const Value* v, unsigned code) {
  auto* b = dyn_cast_or_null<BinaryOperator>(v);
  return b && b->getOpcode() == code && b->getType()->isIntegerTy(64) ? b : nullptr;
}

inline const Value* shifted(const Value* v, unsigned bits) {
  auto* s = op(v, llvm::Instruction::Shl);
  return s && is(s->getOperand(1), bits) ? s->getOperand(0) : nullptr;
}

// Recognize an unsigned byte or element stride without folding the
// multiplication itself. A single step beyond UB can never fit.
struct ScaledIndex {
  const Value* index = nullptr;
  uint64_t stride = 0;
};
inline ScaledIndex scaledIndex(const Value* offset) {
  auto* bin = dyn_cast_or_null<BinaryOperator>(offset);
  if (!bin || !bin->getType()->isIntegerTy(64)) return {};
  auto* n = dyn_cast<ConstantInt>(bin->getOperand(1));
  if (!n) return {};
  uint64_t stride = n->getZExtValue();
  if (bin->getOpcode()==llvm::Instruction::Shl && stride<64) stride=1ULL<<stride;
  else if (bin->getOpcode()!=llvm::Instruction::Mul) return {};
  return stride && stride<capacity ? ScaledIndex{bin->getOperand(0),stride} : ScaledIndex{};
}

inline uint64_t clampBound(const Value* count, const Value*& raw) {
  auto* min = dyn_cast_or_null<CallInst>(count);
  if (!min || min->getIntrinsicID() != Intrinsic::smin || !min->getType()->isIntegerTy(64)) return 0;
  auto* cap = dyn_cast<ConstantInt>(min->getArgOperand(1));
  auto* lower = min->getArgOperand(0);
  if (auto* z = dyn_cast<ZExtInst>(lower); z && z->getSrcTy()->isIntegerTy(32))
    lower = z->getOperand(0);
  auto* max = dyn_cast<CallInst>(lower);
  if (!cap || !cap->getZExtValue() || cap->getZExtValue() > capacity ||
      !max || max->getIntrinsicID() != Intrinsic::smax || !is(max->getArgOperand(1), 0)) return 0;
  raw = max->getArgOperand(0);
  return isa<UndefValue>(raw) ? 0 : cap->getZExtValue();
}

// smin(smax(n, 0), tile) is a positive trip count only on the live edge.
// A zero count would make a do/while with an equality exit wrap around.
inline uint64_t limit(const Value* count, const BasicBlock* block, const DominatorTree& dt) {
  const Value* n = nullptr;
  auto cap = clampBound(count, n);
  if (!cap) return 0;
  for (auto* node = dt.getNode(block); node && node->getIDom(); node = node->getIDom()) {
    auto* parent = node->getIDom()->getBlock();
    auto* br = dyn_cast<BranchInst>(parent->getTerminator());
    if (!br || !br->isConditional() || br->getSuccessor(0) == br->getSuccessor(1)) continue;
    auto test = [&](const Value* x) {
      auto* cmp = dyn_cast<ICmpInst>(x);
      return cmp && cmp->getPredicate() == ICmpInst::ICMP_SLT &&
             cmp->getOperand(0) == n && is(cmp->getOperand(1), 1);
    };
    auto* cond = br->getCondition();
    auto* either = dyn_cast<BinaryOperator>(cond);
    auto* choice = dyn_cast<SelectInst>(cond);
    // A false select(a, true, b) proves both comparisons false. This
    // inference does not require evaluating b when a is true.
    bool skipped = test(cond) ||
        (either && either->getOpcode() == llvm::Instruction::Or &&
         (test(either->getOperand(0)) || test(either->getOperand(1)))) ||
        (choice && is(choice->getTrueValue(), 1) &&
         (test(choice->getCondition()) || test(choice->getFalseValue())));
    if (skipped &&
        dt.dominates(BasicBlockEdge(parent, br->getSuccessor(1)), block))
      return cap;
  }
  return 0;
}

template<class Test>
inline bool guarded(const BasicBlock*,const DominatorTree&,Test);

// Cancel common terms of signed, non-wrapping sums. In particular the
// row bias can be added after shifting the lower endpoint by -width.
inline uint64_t signedWidth(const Value* high, const Value* low, unsigned depth=0) {
  if (depth>=8) return 0;
  auto* a = op(high,llvm::Instruction::Add);
  auto* b = op(low,llvm::Instruction::Add);
  if (a && !a->hasNoSignedWrap()) a=nullptr;
  if (b && !b->hasNoSignedWrap()) b=nullptr;
  for (unsigned i : {0u,1u}) {
    if (a && a->getOperand(i)==low)
      if (auto* c = dyn_cast<ConstantInt>(a->getOperand(1-i))) return c->getZExtValue();
    if (b && b->getOperand(i)==high)
      if (auto* c = dyn_cast<ConstantInt>(b->getOperand(1-i))) return -c->getZExtValue();
    if (a && b) for (unsigned j : {0u,1u})
      if (a->getOperand(i)==b->getOperand(j))
        return signedWidth(a->getOperand(1-i),b->getOperand(1-j),depth+1);
  }
  return 0;
}

// Exclusive upper bound on the nonnegative number of elements skipped
// inside a tile. A guard on unsigned x >= 2^63-K gives x+K (mod 2^64)
// in [INT64_MIN,K-1]. This also works for a frozen x without assuming
// anything about the value before freeze.
inline uint64_t prefixLimit(const Value* skip, const BasicBlock* use, const DominatorTree& dt) {
  auto* clip = dyn_cast_or_null<CallInst>(skip);
  if (!clip || clip->getIntrinsicID()!=Intrinsic::smax || !clip->getType()->isIntegerTy(64) ||
      !is(clip->getArgOperand(1),0)) return 0;
  auto* raw = clip->getArgOperand(0);
  if (auto* sum = op(raw,llvm::Instruction::Add)) {
    auto* k = dyn_cast<ConstantInt>(sum->getOperand(1));
    if (!k || !k->getZExtValue() || k->getZExtValue()>capacity) return 0;
    if (guarded(use,dt,[&](auto pred,auto* a,auto* b) {
          return pred==ICmpInst::ICMP_UGE && a==sum->getOperand(0) &&
                 is(b,(1ULL<<63)-k->getZExtValue());
        })) return k->getZExtValue();
  }
  // min(start+width, upper) - start <= width for defined signed
  // arithmetic. The outer maximum clips a negative difference to zero.
  auto* diff = op(raw,llvm::Instruction::Sub);
  if (!diff || !diff->hasNoSignedWrap()) return 0;
  auto* stop = dyn_cast<CallInst>(diff->getOperand(0));
  if (!stop || stop->getIntrinsicID()!=Intrinsic::smin) return 0;
  auto width = signedWidth(stop->getArgOperand(0),diff->getOperand(1));
  return width && width<capacity ? width+1 : 0;
}

// Count = stop - skip, with stop either fixed or signed-clipped to a
// constant. A post-tested equality loop needs a strictly positive count.
inline uint64_t columnLimit(const Value* count, const BasicBlock* use, const DominatorTree& dt,
                            const Value* expectedSkip=nullptr) {
  if (auto* clip=dyn_cast_or_null<CallInst>(count);
      clip && clip->getIntrinsicID()==Intrinsic::smax && is(clip->getArgOperand(1),0))
    count=clip->getArgOperand(0);
  auto* diff = op(count,llvm::Instruction::Sub);
  if (!diff || !diff->hasNoSignedWrap() ||
      (expectedSkip && expectedSkip!=diff->getOperand(1))) return 0;
  auto prefix = prefixLimit(diff->getOperand(1),use,dt);
  if (!prefix) return 0;
  auto* stop = diff->getOperand(0);
  auto* cap = dyn_cast<ConstantInt>(stop);
  if (auto* clip=dyn_cast<CallInst>(stop); clip && clip->getIntrinsicID()==Intrinsic::smin)
    cap=dyn_cast<ConstantInt>(clip->getArgOperand(1));
  if (!cap || !cap->getZExtValue() || cap->getZExtValue()>capacity) return 0;
  if (cap==stop && prefix<=cap->getZExtValue()) return cap->getZExtValue();
  return guarded(use,dt,[&](auto pred,auto* a,auto* b) {
    return pred==ICmpInst::ICMP_SGE && a==count && is(b,1);
  }) ? cap->getZExtValue() : 0;
}

// On a strict start < end edge, max(start,end)-start is in [1,cap].
// Both inputs have been consumed by the branch. Exclude a range promise
// on max itself, which could otherwise feed poison into the freeze.
inline uint64_t positiveSpan(const Value* v,const BasicBlock* use,const DominatorTree& dt) {
  if (!v->getType()->isIntegerTy(64)) return 0;
  if (auto* frozen=dyn_cast<FreezeInst>(v)) v=frozen->getOperand(0);
  auto* diff=op(v,llvm::Instruction::Sub);
  if (!diff) return 0;
  auto* start=dyn_cast<CallInst>(diff->getOperand(1));
  auto* stop=dyn_cast<CallInst>(diff->getOperand(0));
  if (!start || start->getIntrinsicID()!=Intrinsic::smax || !is(start->getArgOperand(1),0) ||
      !stop || stop->getIntrinsicID()!=Intrinsic::smax || stop->getArgOperand(0)!=start ||
      stop->hasOperandBundles() || stop->hasRetAttr(Attribute::Range) ||
      stop->hasMetadata(LLVMContext::MD_range)) return 0;
  auto* end=dyn_cast<CallInst>(stop->getArgOperand(1));
  if (!end || end->getIntrinsicID()!=Intrinsic::smin) return 0;
  auto* cap=dyn_cast<ConstantInt>(end->getArgOperand(1));
  if (!cap || cap->isZero() || cap->getZExtValue()>capacity) return 0;
  return guarded(use,dt,[&](auto pred,auto* a,auto* b) {
    return pred==ICmpInst::ICMP_SLT && a==start && b==end;
  }) ? cap->getZExtValue() : 0;
}

// A post-tested counter stops on equality, whichever side the increment
// appears on and whichever branch edge leads back to the header.
inline const Value* equalityExitBound(const BranchInst& br, const BasicBlock* header,
                                      const BinaryOperator* inc) {
  if (!br.isConditional() || br.getSuccessor(0)==br.getSuccessor(1)) return nullptr;
  auto* cmp=dyn_cast<ICmpInst>(br.getCondition());
  if (!cmp || !cmp->isEquality()) return nullptr;
  unsigned exit=cmp->getPredicate()==CmpInst::ICMP_NE;
  if (br.getSuccessor(1-exit)!=header) return nullptr;
  if (cmp->getOperand(0)==inc) return cmp->getOperand(1);
  if (cmp->getOperand(1)==inc) return cmp->getOperand(0);
  return nullptr;
}

inline bool unitStep(const BinaryOperator* inc,const PHINode* phi) {
  return inc && inc->getOpcode()==llvm::Instruction::Add &&
    ((inc->getOperand(0)==phi && is(inc->getOperand(1),1)) ||
     (inc->getOperand(1)==phi && is(inc->getOperand(0),1)));
}

// Check both the incoming value and the edge carrying it. The exit bound
// must be defined outside the loop and dominate its header.
inline uint64_t trips(const Value* iv, const DominatorTree& dt) {
  auto* phi = dyn_cast<PHINode>(iv);
  if (!phi || !iv->getType()->isIntegerTy(64) || phi->getNumIncomingValues() != 2) return 0;
  unsigned back = is(phi->getIncomingValue(0), 0) ? 1 : 0;
  auto* header = phi->getParent();
  auto* latch = phi->getIncomingBlock(back);
  auto* seed = phi->getIncomingBlock(1-back);
  auto* inc = op(phi->getIncomingValue(back), llvm::Instruction::Add);
  if (!is(phi->getIncomingValue(1-back), 0) || !unitStep(inc,phi) || !dt.dominates(header, latch) || dt.dominates(header, seed)) return 0;
  auto* br = dyn_cast<BranchInst>(latch->getTerminator());
  if (!br || !br->isConditional() || br->getSuccessor(0)==br->getSuccessor(1)) return 0;
  auto* eq = dyn_cast<ICmpInst>(br->getCondition());
  // Post-test "count > next" executes once even for an empty tile.
  // The positive cap bounds that first trip and every taken backedge.
  if (br->getSuccessor(0)==header && eq && eq->getPredicate()==ICmpInst::ICMP_SGT &&
      eq->getOperand(1)==inc) {
    const Value* raw = nullptr;
    return clampBound(eq->getOperand(0),raw);
  }
  auto* bound=equalityExitBound(*br,header,inc);
  if (!bound) return 0;
  if (auto* cap=dyn_cast<ConstantInt>(bound))
    return cap->getZExtValue() <= capacity ? cap->getZExtValue() : 0;
  auto* inst=dyn_cast<llvm::Instruction>(bound);
  if (!inst || inst->getParent()==header || !dt.dominates(inst->getParent(),header)) return 0;
  if (auto n=positiveSpan(inst,header,dt)) return n;
  if (auto n=columnLimit(inst,header,dt)) return n;
  auto* count = dyn_cast<CallInst>(bound);
  if (!count || count->getParent() == header || !dt.dominates(count->getParent(), header)) return 0;
  return limit(count, header, dt);
}

inline bool fits(const Value* base, uint64_t align, uint64_t bytes) {
  if (!base || !base->getType()->isPointerTy() || base->getType()->getPointerAddressSpace() != 6 ||
      !align || !bytes || bytes > capacity) return false;
  auto valid = [&](const Value* ptr) {
    if (isa<ConstantPointerNull>(ptr)) return true;
    auto* cast = dyn_cast<ConstantExpr>(ptr);
    if (!cast || cast->getOpcode() != llvm::Instruction::IntToPtr) return false;
    auto* offset = dyn_cast<ConstantInt>(cast->getOperand(0));
    return offset && offset->getBitWidth() <= 64 && !(offset->getZExtValue() % align) &&
           offset->getZExtValue() <= capacity - bytes;
  };
  if (auto* choice = dyn_cast<SelectInst>(base))
    return valid(choice->getTrueValue()) && valid(choice->getFalseValue());
  return valid(base);
}

// UB-to-UB descriptors encode count, burst length, then the two gaps in
// 32-byte blocks. Bound both endpoints with the larger gap. The last
// burst has no trailing gap. Zero and reserved count encodings are invalid.
inline uint64_t copyExtent(uint64_t desc) {
  uint64_t count = desc & 65535, length = (desc>>16) & 65535;
  uint64_t gap = std::max((desc>>32)&65535, desc>>48);
  if (!count || count>4095 || !length) return 0;
  uint64_t bytes = 32*(count*length+(count-1)*gap);
  return bytes<=capacity ? bytes : 0;
}

// A pre-tested loop can have zero trips. Only the dominated true edge
// licenses using the unsigned comparison as a bound on the index.
inline uint64_t indexLimit(const Value* index, const BasicBlock* use, const DominatorTree& dt) {
  if (!isa<PHINode>(index) || !index->getType()->isIntegerTy(64)) return 0;
  if (auto n = trips(index, dt)) return n;
  for (auto* user : index->users()) {
    auto* cmp = dyn_cast<ICmpInst>(user);
    if (!cmp || cmp->getPredicate() != ICmpInst::ICMP_ULT || cmp->getOperand(0) != index) continue;
    auto* br = dyn_cast<BranchInst>(cmp->getParent()->getTerminator());
    if (!br || !br->isConditional() || br->getCondition() != cmp ||
        br->getSuccessor(0) == br->getSuccessor(1) ||
        !dt.dominates(BasicBlockEdge(br->getParent(), br->getSuccessor(0)), use)) continue;
    const Value* raw = nullptr;
    if (auto n = clampBound(cmp->getOperand(1), raw)) return n;
  }
  return 0;
}

// Padded BF16 tiles begin at min(zext(skip), clamp(rows,0,N)).
// Count and offset share the same clipping point, so they sum to <= N.
inline uint64_t skipBound(const Value* skip, const Value*& rows) {
  auto* min = dyn_cast_or_null<CallInst>(skip);
  if (!min || min->getIntrinsicID()!=Intrinsic::smin || !min->getType()->isIntegerTy(64)) return 0;
  auto* z = dyn_cast<ZExtInst>(min->getArgOperand(0));
  if (!z || !z->getSrcTy()->isIntegerTy(32)) return 0;
  rows = min->getArgOperand(1);
  const Value* raw = nullptr;
  return clampBound(rows,raw);
}

inline uint64_t remainingRows(const Value* count, const Value* skip=nullptr) {
  auto* frozen = dyn_cast_or_null<FreezeInst>(count);
  auto* diff = frozen ? op(frozen->getOperand(0),llvm::Instruction::Sub) : nullptr;
  if (!diff || (skip && diff->getOperand(1)!=skip)) return 0;
  const Value* rows = nullptr;
  auto limit = skipBound(diff->getOperand(1),rows);
  return rows == diff->getOperand(0) ? limit : 0;
}

inline bool paddedRow(const GetElementPtrInst& gep, uint64_t align, uint64_t bytes) {
  auto* ptr = dyn_cast<ConstantExpr>(gep.getPointerOperand());
  if (!ptr || ptr->getOpcode()!=llvm::Instruction::IntToPtr || !align ||
      !bytes || bytes>capacity || !gep.getSourceElementType()->isIntegerTy(8) ||
      gep.getPointerAddressSpace()!=6 || gep.getNumIndices()!=1) return false;
  auto* base = dyn_cast<ConstantInt>(ptr->getOperand(0));
  const Value* rows = nullptr;
  auto [skip,stride] = scaledIndex(gep.getOperand(1));
  if (!stride || stride%align) return false;
  auto n = skipBound(skip,rows);
  return n && base && base->getBitWidth()==64 && !(base->getZExtValue()%align) &&
         n*stride<=capacity-bytes && base->getZExtValue()<=capacity-bytes-n*stride;
}

inline bool prefixFits(const GetElementPtrInst& gep, uint64_t align, uint64_t bytes, const DominatorTree& dt) {
  if (!gep.getSourceElementType()->isBFloatTy() || gep.getNumIndices()!=1 || !align ||
      2%align || !bytes || bytes>capacity) return false;
  auto n = prefixLimit(gep.getOperand(1),gep.getParent(),dt);
  return n && fits(gep.getPointerOperand(),align,2*(n-1)+bytes);
}

inline bool alignedPrefix(const GetElementPtrInst& gep, const CallInst& dma, const DominatorTree& dt) {
  if (gep.getPointerAddressSpace()!=6 || !gep.getSourceElementType()->isBFloatTy() ||
      gep.getNumIndices()!=1 || !prefixLimit(gep.getOperand(1),dma.getParent(),dt)) return false;
  return guarded(dma.getParent(),dt,[&](auto pred,auto* a,auto* b) {
    return pred==ICmpInst::ICMP_EQ && a==gep.getOperand(1) && is(b,0);
  });
}

inline bool row(const GetElementPtrInst& gep, uint64_t align, uint64_t bytes, const DominatorTree& dt, unsigned depth=0) {
  if (gep.getPointerAddressSpace() != 6 || gep.getNumIndices() != 1 ||
      !gep.getSourceElementType()->isIntegerTy(8) || !bytes || !align) return false;
  auto [index,stride] = scaledIndex(gep.getOperand(1));
  // LLVM folds multiplication by one out of a byte-wise inner loop.
  // Still check the trip bound, row pitch and all enclosing base choices.
  if (!index) {
    index = gep.getOperand(1);
    stride = 1;
  }
  uint64_t rows = indexLimit(index, gep.getParent(), dt);
  if (!rows || stride%align || bytes>stride) return false;
  uint64_t span = (rows-1)*stride + bytes;
  if (auto* outer = dyn_cast<GetElementPtrInst>(gep.getPointerOperand()))
    return !depth && (row(*outer,align,span,dt,depth+1) || prefixFits(*outer,align,span,dt));
  return fits(gep.getPointerOperand(),align,span);
}
// A strided slice of a tile. Convert the GEP element stride to bytes,
// then bound the last slice and its transfer against the outer row.
inline bool slice(const GetElementPtrInst& gep, uint64_t align, uint64_t bytes,
                  const DominatorTree& dt) {
  auto* type=gep.getSourceElementType();
  if (!align || !bytes || bytes>capacity || gep.getNumIndices()!=1 ||
      !(type->isBFloatTy() || type->isHalfTy() || type->isIntegerTy(8))) return false;
  auto [index,stride]=scaledIndex(gep.getOperand(1));
  if (!index) return false;
  stride *= type->getScalarSizeInBits()/8;
  auto n=trips(index,dt);
  if (!n || stride%align || n-1>(capacity-bytes)/stride) return false;
  auto extent=(n-1)*stride+bytes;
  auto* base = gep.getPointerOperand();
  if (auto* outer = dyn_cast<GetElementPtrInst>(base))
    return row(*outer,align,extent,dt);
  return fits(base,align,extent);
}

// DMA windows use a shifted start row and a clipped end row.
// Evaluate ranges in the original i64 arithmetic, including any wrap.
inline ConstantRange range64(const Value* v, unsigned depth=0) {
  auto unknown = ConstantRange::getFull(64);
  if (depth>16 || !v->getType()->isIntegerTy(64)) return unknown;
  if (auto* c = dyn_cast<ConstantInt>(v)) return ConstantRange(c->getValue());
  if (auto* cast = dyn_cast<CastInst>(v); cast && cast->getSrcTy()->isIntegerTy(32)) {
    auto word = ConstantRange::getFull(32);
    if (isa<SExtInst>(v)) return word.signExtend(64);
    if (isa<ZExtInst>(v)) return word.zeroExtend(64);
  }
  if (auto* call = dyn_cast<CallInst>(v)) {
    if (call->getIntrinsicID()!=Intrinsic::smin && call->getIntrinsicID()!=Intrinsic::smax)
      return unknown;
    auto a = range64(call->getArgOperand(0),depth+1);
    auto b = range64(call->getArgOperand(1),depth+1);
    return call->getIntrinsicID()==Intrinsic::smin ? a.smin(b) : a.smax(b);
  }
  if (auto* bin = dyn_cast<BinaryOperator>(v)) {
    auto a = range64(bin->getOperand(0),depth+1);
    auto b = range64(bin->getOperand(1),depth+1);
    switch (bin->getOpcode()) {
    case llvm::Instruction::Add: return a.add(b);
    case llvm::Instruction::Sub: return a.sub(b);
    case llvm::Instruction::Or:
      if (cast<PossiblyDisjointInst>(bin)->isDisjoint()) return a.add(b);
      return a.binaryOr(b);
    case llvm::Instruction::Xor:
      if (is(bin->getOperand(1),UINT64_MAX)) return b.sub(a);
      return a.binaryXor(b);
    default: break;
    }
  }
  return unknown;
}

// A transfer accesses [start,end) rows, each with the GEP byte pitch.
// A false skip test must prove a positive length, including for masked
// length tests. The argument and descriptor must refer to the same GEP.
inline bool window(const GetElementPtrInst& gep, const CallInst& dma) {
  if (!gep.hasOneUse() || !gep.getSourceElementType()->isIntegerTy(8) ||
      gep.getNumIndices()!=1 || !dma.getCalledFunction() || dma.arg_size()!=4 ||
      gep.getParent()!=dma.getParent()) return false;
  auto [start,pitch]=scaledIndex(gep.getOperand(1));
  if (!start || pitch%32) return false;
  auto* desc = op(dma.getArgOperand(2),llvm::Instruction::Or);
  auto name = dma.getCalledFunction()->getName();
  bool out = name=="llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV";
  if (!start || !desc || dma.getArgOperand(out ? 1 : 0)!=&gep) return false;
  const Value* count = nullptr;
  const ConstantInt *ubMask=nullptr, *gmMask=nullptr;
  if (name=="llvm.hivm.ND.DMA.OUT.TO.UB.b16") {
    auto* mask = op(desc->getOperand(0),llvm::Instruction::And);
    if (!mask || !is(mask->getOperand(1),0xfffffULL<<24) ||
        !is(desc->getOperand(1),(1ULL<<44)|((pitch/2)<<4))) return false;
    count = shifted(mask->getOperand(0),24);
  } else {
    if (!out && name!="llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.bf16.DV") return false;
    auto* mask = op(shifted(desc->getOperand(0),25),llvm::Instruction::And);
    auto* stride = op(dma.getArgOperand(3),llvm::Instruction::Or);
    if (!is(desc->getOperand(1),out ? 16 : (1ULL<<58)|16) || !stride) return false;
    if (mask) {
      if (shifted(stride->getOperand(0),40)!=mask) return false;
      auto* low = op(stride->getOperand(1),llvm::Instruction::And);
      if (!low || low->getOperand(0)!=mask->getOperand(0)) return false;
      auto amount=scaledIndex(mask->getOperand(0));
      if (amount.stride!=pitch) return false;
      count=amount.index;
      ubMask=dyn_cast<ConstantInt>(mask->getOperand(1));
      gmMask=dyn_cast<ConstantInt>(low->getOperand(1));
      if (!ubMask || !gmMask) return false;
    } else {
      // For power-of-two rows the element scaling can be fused into all
      // three descriptor shifts. The whole byte count is bounded below.
      if (!isPowerOf2_64(pitch)) return false;
      unsigned scale = Log2_64(pitch);
      count=shifted(desc->getOperand(0),25+scale);
      if (shifted(stride->getOperand(0),40+scale)!=count ||
          shifted(stride->getOperand(1),scale)!=count) return false;
    }
  }
  if (!count) return false;
  auto* pos = dyn_cast<CallInst>(count);
  if (pos && (pos->getIntrinsicID()!=Intrinsic::smax || !is(pos->getArgOperand(1),0))) return false;
  auto* diff = op(pos ? pos->getArgOperand(0) : count,llvm::Instruction::Sub);
  if (!diff || diff->getOperand(1)!=start) return false;
  auto* end = diff->getOperand(0);
  auto from = range64(start), to = range64(end);
  auto maxEnd=to.getSignedMax();
  if (!maxEnd.isStrictlyPositive() || maxEnd.ugt(capacity/pitch) ||
      !fits(gep.getPointerOperand(),32,maxEnd.getZExtValue()*pitch)) return false;
  if (ubMask) {
    // Prove both masks preserve every potentially live byte-count bit.
    auto maxBytes=maxEnd.getZExtValue()*pitch;
    uint64_t live=(llvm::PowerOf2Ceil(maxBytes+1)-1) & ~((pitch & -pitch)-1);
    if ((ubMask->getZExtValue() & live)!=live || (gmMask->getZExtValue() & live)!=live) return false;
  }
  if (from.getSignedMin().isNegative() ||
      to.signedSubMayOverflow(from)!=ConstantRange::OverflowResult::NeverOverflows) return false;

  auto* pred = dma.getParent()->getSinglePredecessor();
  auto* br = pred ? dyn_cast<BranchInst>(pred->getTerminator()) : nullptr;
  if (!br || !br->isConditional() || br->getSuccessor(0)==br->getSuccessor(1)) return false;
  auto* cmp = dyn_cast<ICmpInst>(br->getCondition());
  if (!cmp) return false;
  if (br->getSuccessor(1)==dma.getParent()) {
    if (cmp->getPredicate()==ICmpInst::ICMP_SLT && cmp->getOperand(0)==diff &&
        is(cmp->getOperand(1),1)) return true;
    auto* masked = op(cmp->getOperand(0),llvm::Instruction::And);
    return pos && cmp->getPredicate()==ICmpInst::ICMP_EQ && is(cmp->getOperand(1),0) &&
           masked && masked->getOperand(0)==count;
  }
  if (cmp->getPredicate()!=ICmpInst::ICMP_UGT || cmp->getOperand(0)!=end ||
      to.getSignedMin().isNegative()) return false;
  if (cmp->getOperand(1)==start) return true;
  auto* min = dyn_cast<CallInst>(start);
  return min && min->getIntrinsicID()==Intrinsic::smin &&
         min->getArgOperand(0)==cmp->getOperand(1) && min->getArgOperand(1)==end &&
         !range64(cmp->getOperand(1)).getSignedMin().isNegative();
}

// Load rows [skip,cap) with a fixed padded UB pitch. The branch proves
// the signed, non-wrapping shifted index is nonnegative, hence
// clamp(-index,0,cap)==0. A zero-length DMA is never admitted.
inline bool fixedTail(const GetElementPtrInst& gep, const CallInst& dma,
                      const DominatorTree& dt) {
  if (!gep.hasOneUse() || !gep.getSourceElementType()->isIntegerTy(8) ||
      gep.getNumIndices()!=1 || dma.arg_size()!=4 || dma.getArgOperand(0)!=&gep ||
      !dma.getCalledFunction() || !dma.getCalledFunction()->isDeclaration() ||
      dma.getCalledFunction()->getName()!="llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.bf16.DV") return false;
  auto [skip,pitch]=scaledIndex(gep.getOperand(1));
  const Value* raw=nullptr;
  auto cap=clampBound(skip,raw);
  if (!cap || cap>4095 || !pitch || pitch%32 || !fits(gep.getPointerOperand(),32,cap*pitch)) return false;
  auto* neg=dyn_cast<BinaryOperator>(raw);
  if (!neg || !raw->getType()->isIntegerTy(32) || neg->getOpcode()!=llvm::Instruction::Sub ||
      !is(neg->getOperand(0),0)) return false;
  auto* index=dyn_cast<BinaryOperator>(neg->getOperand(1));
  if (!index || index->getOpcode()!=llvm::Instruction::Shl || !index->hasNoSignedWrap() ||
      !isa<ConstantInt>(index->getOperand(1)) || cast<ConstantInt>(index->getOperand(1))->getZExtValue()>=32 ||
      !guarded(gep.getParent(),dt,[&](auto pred,auto* a,auto* b) {
        return pred==ICmpInst::ICMP_SGT && a==index->getOperand(0) && is(b,UINT32_MAX);
      })) return false;
  auto* desc=op(dma.getArgOperand(2),llvm::Instruction::Or);
  auto* stride=dyn_cast<ConstantInt>(dma.getArgOperand(3));
  if (!desc || !stride || stride->getBitWidth()!=64 || stride->getZExtValue()>>40!=pitch) return false;
  auto* diff=op(shifted(desc->getOperand(0),4),llvm::Instruction::Sub);
  auto* packed=dyn_cast<ConstantInt>(desc->getOperand(1));
  if (!diff || !packed || !is(diff->getOperand(0),cap) || diff->getOperand(1)!=skip) return false;
  auto bytes=(packed->getZExtValue()>>25)&0xffffffff;
  return bytes && !(bytes%2) && bytes<=pitch && is(packed,(1ULL<<58)|(bytes<<25));
}

} // namespace ub_analysis

// The selector emits the original GEP with the same element scaling as GM.
// Neither masking nor narrowing a dynamic offset is necessary.
inline bool proveUBIndex(const llvm::GetElementPtrInst& gep, unsigned alignment, uint64_t extent) {
  using namespace ub_analysis;
  if (gep.getPointerAddressSpace() != 6 || gep.getNumIndices() != 1 || !alignment || !extent) return false;
  auto* ty = gep.getSourceElementType();
  if (!ty->isIntegerTy(8) && !ty->isIntegerTy(32) && !ty->isHalfTy() &&
      !ty->isBFloatTy() && !ty->isFloatTy()) return false;
  DominatorTree dt(*const_cast<Function*>(gep.getFunction()));
  if (prefixFits(gep,alignment,extent,dt)) return true;
  if (ty->isBFloatTy() && alignment==1 && extent==1) {
    auto* base = dyn_cast<GetElementPtrInst>(gep.getPointerOperand());
    auto n = prefixLimit(gep.getOperand(1),gep.getParent(),dt);
    if (base && n && row(*base,1,2*(n-1)+1,dt)) return true;
  }
  if ((ty->isBFloatTy() || ty->isHalfTy()) && slice(gep,alignment,extent,dt)) return true;
  if (ty->isIntegerTy(8)) {
    if (gep.hasOneUse() && alignment==1 && extent==1)
      if (auto* call = dyn_cast<CallInst>(*gep.user_begin()); call &&
          (window(gep,*call) || fixedTail(gep,*call,dt))) return true;
    return row(gep,alignment,extent,dt) || paddedRow(gep,alignment,extent);
  }
  if (ty->isIntegerTy(32)) {
    auto n = indexLimit(gep.getOperand(1), gep.getParent(), dt);
    return n && 4 % alignment == 0 && extent <= 4 &&
           fits(gep.getPointerOperand(), alignment, (n-1)*4 + extent);
  }
  auto* base = dyn_cast<GetElementPtrInst>(gep.getPointerOperand());
  auto cols = trips(gep.getOperand(1), dt);
  unsigned width = ty->isFloatTy() ? 4 : 2;
  return base && cols && width % alignment == 0 && extent <= width &&
         row(*base, alignment, (cols-1)*width + extent, dt);
}

inline bool proveNDDma(const llvm::CallInst& dma);

inline bool proveUBDma(const llvm::GetElementPtrInst& gep, const llvm::CallInst& dma) {
  using namespace ub_analysis;
  auto* fn = dma.getCalledFunction();
  if (!fn || !fn->isDeclaration() || dma.arg_size() != 4 || dma.getFunction() != gep.getFunction()) return false;
  auto name = fn->getName();
  if (name=="llvm.hivm.ND.DMA.OUT.TO.UB.b8" || name=="llvm.hivm.ND.DMA.OUT.TO.UB.b16" ||
      name=="llvm.hivm.ND.DMA.OUT.TO.UB.b32")
    return dma.getArgOperand(0)==&gep && proveNDDma(dma);
  if (window(gep,dma)) return true;
  bool fp32 = name == "llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f32.DV" ||
              name == "llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.u32.DV" ||
              name == "llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.s32.DV" ||
              name == "llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.i32.DV";
  bool fp16 = name == "llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.bf16.DV" ||
              name == "llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f16.DV" ||
              name == "llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.u16.DV" ||
              name == "llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.s16.DV" ||
              name == "llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.i16.DV";
  bool input = name.starts_with("llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.") && name.ends_with(".DV");
  if ((!input && name != "llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV") ||
      dma.getArgOperand(input ? 0 : 1) != &gep) return false;
  // The UB stride equals the byte count per row. Only fixed descriptors
  // may transfer multiple packed rows. No padding is permitted.
  DominatorTree dt(*const_cast<Function*>(dma.getFunction()));
  if (fixedTail(gep,dma,dt)) return true;
  uint64_t flags = input ? (1ULL << 58) + 16 : 16;
  if (auto* fixed = dyn_cast<ConstantInt>(dma.getArgOperand(2))) {
    if (fixed->getBitWidth() != 64) return false;
    uint64_t bytes = (fixed->getZExtValue() >> 25) & 0xffffffff;
    uint64_t lines = (fixed->getZExtValue() >> 4) & 0xfff;
    auto* strides = dyn_cast<ConstantInt>(dma.getArgOperand(3));
    if (!lines || !bytes || bytes > capacity || bytes % 32 || !strides ||
        strides->getBitWidth() != 64 || strides->getZExtValue() >> 40 != bytes ||
        fixed->getZExtValue() != ((flags-16) | (lines << 4) | (bytes << 25))) return false;
    return row(gep, 32, bytes*lines, dt) || (lines==1 && slice(gep,32,bytes,dt));
  }
  auto* desc = op(dma.getArgOperand(2), llvm::Instruction::Or);
  auto* stride = op(dma.getArgOperand(3), llvm::Instruction::Or);
  if (!desc || !stride) return false;
  if (alignedPrefix(gep,dma,dt)) {
    auto* base = gep.getPointerOperand();
    auto* prefix = gep.getOperand(1);
    auto* block = dma.getParent();
    // A single short row. Both strides and the byte count must contain
    // precisely 2*columns, with no padding or extra descriptor flags.
    if (input && fp16 && is(desc->getOperand(1),flags)) {
      auto* len = op(shifted(desc->getOperand(0),25),llvm::Instruction::And);
      auto* low = op(stride->getOperand(1),llvm::Instruction::And);
      auto* rowBase = dyn_cast<GetElementPtrInst>(base);
      if (!len || !low || !rowBase || shifted(stride->getOperand(0),40)!=len ||
          len->getOperand(0)!=low->getOperand(0) || !is(len->getOperand(1),0x1ffffe) ||
          !is(low->getOperand(1),0xfffffffe)) return false;
      auto n = columnLimit(shifted(len->getOperand(0),1),block,dt,prefix);
      return n && row(*rowBase,32,alignTo(2*n,32),dt);
    }
    // Multi-row transfers pack the UB pitch in bits 40..63. Check that
    // the GM pitch cannot spill into the upper field.
    auto* pitch = dyn_cast<ConstantInt>(stride->getOperand(1));
    if (!pitch || !pitch->getZExtValue() || !is(pitch,(pitch->getZExtValue()>>40)<<40)) return false;
    auto step = pitch->getZExtValue()>>40;
    auto* gm = stride->getOperand(0);
    auto* mask = op(gm,llvm::Instruction::And);
    auto* ext = dyn_cast_or_null<SExtInst>(shifted(gm,1));
    if (!(mask && is(mask->getOperand(1),(1ULL<<40)-2)) &&
        !(ext && ext->getSrcTy()->isIntegerTy(32) && cast<BinaryOperator>(gm)->hasNoUnsignedWrap()))
      return false;
    if (!input) {
      auto rows = limit(shifted(desc->getOperand(0),4),block,dt);
      return rows && rows<=4095 && !(step%2) && is(desc->getOperand(1),step<<25) &&
             fits(base,32,step*rows);
    }
    auto* fields = op(desc->getOperand(0),llvm::Instruction::Or);
    if (fp32 || !is(desc->getOperand(1),1ULL<<58) || !fields) return false;
    auto* size = op(fields->getOperand(0),llvm::Instruction::And);
    if (!size || !is(size->getOperand(1),0xfffffULL<<26)) return false;
    auto cols = columnLimit(shifted(size->getOperand(0),26),block,dt,prefix);
    auto rows = limit(shifted(fields->getOperand(1),4),block,dt);
    return cols && rows && rows<=4095 && step==alignTo(2*cols,32) && fits(base,32,rows*step);
  }
  auto [skip,pitch]=scaledIndex(gep.getOperand(1));
  if (!fp32 && pitch && is(stride->getOperand(1),pitch<<40) && paddedRow(gep,32,1)) {
    auto* fields = desc;
    if (input) {
      if (!is(desc->getOperand(1),1ULL<<58)) return false;
      fields = op(desc->getOperand(0),llvm::Instruction::Or);
      if (!fields) return false;
    }
    auto* mask = op(fields->getOperand(input ? 1 : 0),llvm::Instruction::And);
    auto* count = mask && is(mask->getOperand(1),1048560) ? shifted(mask->getOperand(0),4) : nullptr;
    auto* cols = op(shifted(fields->getOperand(input ? 0 : 1),26),llvm::Instruction::Sub);
    const Value* raw = nullptr;
    auto remaining=remainingRows(count,skip);
    if (!cols || !is(cols->getOperand(0),pitch/2) || clampBound(cols->getOperand(1),raw)!=pitch/2 ||
        !remaining || remaining>0xffff) return false;
    // GM stride is (pitchGM - 2*cols) + 2*cols. It cannot corrupt the
    // upper 24 bits encoding the UB stride.
    auto* add = op(stride->getOperand(0),llvm::Instruction::Add);
    auto* gap = add ? op(add->getOperand(0),llvm::Instruction::Sub) : nullptr;
    auto* gm=gap ? dyn_cast<ConstantInt>(gap->getOperand(0)) : nullptr;
    return gm && gm->getBitWidth()==64 && gm->getZExtValue()<(1ULL<<40) && shifted(gap->getOperand(1),1)==cols &&
           shifted(add->getOperand(1),1)==cols;
  }
  auto *packed=dyn_cast<ConstantInt>(desc->getOperand(1));
  auto *ubStride=dyn_cast<ConstantInt>(stride->getOperand(1));
  if (packed && ubStride && packed->getBitWidth()==64 && ubStride->getBitWidth()==64) {
    auto bytes=(packed->getZExtValue()>>25)&0xffffffff;
    auto step=ubStride->getZExtValue()>>40;
    if (!bytes || bytes%32 || step<bytes || step%32 || !is(ubStride,step<<40) ||
        !is(packed,(flags-16)|(bytes<<25))) return false;
    auto* count = shifted(desc->getOperand(0),4);
    if (!count) return false;
    auto lines = limit(count,dma.getParent(),dt);
    auto* gm = stride->getOperand(0);
    bool bounded = false;
    if (auto* mask = op(gm,llvm::Instruction::And))
      bounded = is(mask->getOperand(1),(1ULL<<40)-2);
    if (auto* x = shifted(gm,1)) {
      auto* ext = dyn_cast<SExtInst>(x);
      bounded = ext && ext->getSrcTy()->isIntegerTy(32) &&
                cast<BinaryOperator>(gm)->hasNoUnsignedWrap();
    }
    return lines && lines<=0xfff && bounded && slice(gep,32,(lines-1)*step+bytes,dt);
  }
  if (!is(desc->getOperand(1), flags)) return false;
  unsigned scale = fp32 || (!input && shifted(desc->getOperand(0), 27)) ? 2 : 1;
  auto* count = shifted(desc->getOperand(0), 25+scale);
  if (!count || shifted(stride->getOperand(0), 40+scale) != count ||
      shifted(stride->getOperand(1), scale) != count) return false;
  auto cols = limit(count, dma.getParent(), dt);
  return cols && row(gep, 32, ((cols << scale) + 31) & ~uint64_t(31), dt);
}

inline bool proveNDDma(const llvm::CallInst& dma) {
  using namespace ub_analysis;
  auto* fn = dma.getCalledFunction();
  if (!fn || !fn->isDeclaration() ||
      dma.arg_size() != 4 || !is(dma.getArgOperand(3), 1048577)) return false;
  auto name = fn->getName();
  unsigned width = name=="llvm.hivm.ND.DMA.OUT.TO.UB.b8" ? 1 :
                   name=="llvm.hivm.ND.DMA.OUT.TO.UB.b16" ? 2 :
                   name=="llvm.hivm.ND.DMA.OUT.TO.UB.b32" ? 4 : 0;
  if (!width) return false;
  auto* desc = op(dma.getArgOperand(2), llvm::Instruction::Or);
  DominatorTree dt(*const_cast<Function*>(dma.getFunction()));
  // ND lengths occupy three 20-bit fields above the low flag bits.
  // Exactly one dynamic axis, or two independently clipped axes, can
  // be checked without relying on a particular matrix shape.
  constexpr uint64_t field=(1ULL<<20)-1;
  auto* packed=dyn_cast<ConstantInt>(desc ? desc->getOperand(1) : dma.getArgOperand(2));
  if (!packed || packed->getBitWidth()!=64) return false;
  uint64_t bits=packed->getZExtValue();
  if (bits & 15) return false;
  uint64_t cols=(bits>>4)&field, rows=(bits>>24)&field, planes=bits>>44;
  bool threeDimensional=cols && rows && !planes;
  bool transpose=!cols && rows && planes==1;
  bool fixedCols=cols && !rows && planes==1;
  auto* target = dyn_cast<GetElementPtrInst>(dma.getArgOperand(0));
  bool clipped = target && window(*target,dma);
  bool prefix = target && width==2 && alignedPrefix(*target,dma,dt);
  if (!desc) {
    // A fully constant 2D broadcast still needs the same stride, padding
    // and extent checks as a tile with dynamically clipped dimensions.
    if (!cols || !rows || planes!=1 || prefix || clipped) return false;
  } else if (prefix) {
    if (cols || rows || planes!=1) return false;
    auto* fields=op(desc->getOperand(0),llvm::Instruction::Or);
    if (!fields) return false;
    auto* mask=op(fields->getOperand(0),llvm::Instruction::And);
    if (!mask || !is(mask->getOperand(1),field<<4)) return false;
    cols=columnLimit(shifted(mask->getOperand(0),4),dma.getParent(),dt,target->getOperand(1));
    rows=limit(shifted(fields->getOperand(1),24),dma.getParent(),dt);
    // A padded pitch protects each row even when the last column clips.
    cols=alignTo(cols,16);
  } else if (clipped) {
    // window has already checked the whole [start,end) span.
    if (!fixedCols) return false;
    rows=1;
  } else if (threeDimensional) {
    planes=limit(shifted(desc->getOperand(0),44),dma.getParent(),dt);
  } else if (transpose) {
    // Check that the signed minimum cannot be negative before packing.
    auto* cap = dyn_cast_or_null<CallInst>(shifted(desc->getOperand(0),4));
    if (!cap || cap->getIntrinsicID()!=Intrinsic::smin ||
        !isa<ConstantInt>(cap->getArgOperand(1))) return false;
    auto* diff = op(cap->getArgOperand(0),llvm::Instruction::Sub);
    if (!diff || !diff->hasNoSignedWrap()) return false;
    auto* edge = dyn_cast<CallInst>(diff->getOperand(0));
    if (!edge || edge->getIntrinsicID()!=Intrinsic::smin) return false;
    auto* start = diff->getOperand(1);
    auto* end = op(edge->getArgOperand(0),llvm::Instruction::Add);
    if (!end || end->getOperand(0)!=start || !end->hasNoSignedWrap() ||
        end->getOperand(1)!=cap->getArgOperand(1)) return false;
    if (diff->hasNoUnsignedWrap()) {
      if (!isa<ZExtInst>(start) || !isa<ZExtInst>(edge->getArgOperand(1)) ||
          !cast<ZExtInst>(start)->getSrcTy()->isIntegerTy(32) ||
          !cast<ZExtInst>(edge->getArgOperand(1))->getSrcTy()->isIntegerTy(32)) return false;
    } else {
      auto* lower = dyn_cast<CallInst>(edge->getArgOperand(1));
      if (!lower || lower->getIntrinsicID()!=Intrinsic::smax ||
          lower->getArgOperand(0)!=start) return false;
    }
    cols = cast<ConstantInt>(cap->getArgOperand(1))->getZExtValue();
  } else if (fixedCols) {
    rows=limit(shifted(desc->getOperand(0),24),dma.getParent(),dt);
  } else if (!cols && !rows && planes==1) {
    auto* fields=op(desc->getOperand(0), llvm::Instruction::Or);
    if (!fields) return false;
    cols=limit(shifted(fields->getOperand(0),4),dma.getParent(),dt);
    rows=limit(shifted(fields->getOperand(1),24),dma.getParent(),dt);
  } else return false;
  if (!cols || !rows || !planes || cols>field || rows>field || planes>field) return false;
  // A fixed inner axis may be shorter than one UB block. The stride
  // checks below still require the exact dense pitch in elements. Charge
  // a whole final block per row, even when adjacent rows share it.
  uint64_t rowBytes = cols*width;
  if (rowBytes%32 && (clipped || !(fixedCols || threeDimensional))) return false;
  rowBytes = alignTo(rowBytes,32);
  if (rows>capacity/rowBytes/planes) return false;
  auto* base = prefix ? target->getPointerOperand() : dma.getArgOperand(0);
  if (!clipped && !fits(base,32,rows*planes*rowBytes)) return false;
  // ND DMA uses independent special registers. Recover their values by
  // register identity within this block. Do not reorder the instructions
  // or infer state across unknown calls, memory effects or control flow.
  const char* names[] = {"SET.LOOP4.STRIDE.NDDMA", "SET.LOOP3.STRIDE.NDDMA",
                         "SET.LOOP2.STRIDE.NDDMA", "SET.LOOP1.STRIDE.NDDMA",
                         "SET.LOOP0.STRIDE.NDDMA", "SET.PAD.VAL.NDDMA", "SET.PAD.CNT.NDDMA"};
  // LOOPn.STRIDE packs a GM element pitch above a 20-bit UB stride.
  // Only tightly packed UB rows and planes are admitted. GM can be
  // broadcast, transposed, or a clipped window with overlapping rows.
  uint64_t expected[] = {0, 0, 0, cols, (1ULL<<20)|1, 0, 0};
  uint64_t gmPlaneLimit=0;
  bool transposed=transpose || clipped;
  std::array<const Value*,std::size(names)> fieldsByRegister{};
  unsigned found=0;
  for (auto* prev=dma.getPrevNonDebugInstruction(); prev; prev=prev->getPrevNonDebugInstruction()) {
    if (isa<BinaryOperator,CastInst,GetElementPtrInst,CmpInst,SelectInst,FreezeInst>(prev)) continue;
    auto* call=dyn_cast<CallInst>(prev);
    auto* setter=call ? call->getCalledFunction() : nullptr;
    if (!setter || !setter->isDeclaration() || setter->isVarArg() ||
        call->getFunctionType()!=setter->getFunctionType() || call->hasOperandBundles() ||
        !call->getType()->isVoidTy() || call->arg_size()!=1 ||
        !call->getArgOperand(0)->getType()->isIntegerTy(64)) return false;
    auto name=setter->getName();
    if (!name.consume_front("llvm.hivm.")) return false;
    unsigned index=0;
    while (index<fieldsByRegister.size() && name!=names[index]) ++index;
    if (index==fieldsByRegister.size() || fieldsByRegister[index]) return false;
    fieldsByRegister[index]=call->getArgOperand(0);
    if (++found==fieldsByRegister.size()) break;
  }
  if (found!=fieldsByRegister.size()) return false;
  // Validate plane and row pitches before the dependent column pitch.
  for (unsigned i=0;i<fieldsByRegister.size();++i) {
    auto* arg=fieldsByRegister[i];
    if (threeDimensional && i==2) {
      auto* fields=op(arg,llvm::Instruction::Or);
      if (!fields || !is(fields->getOperand(1),cols*rows)) return false;
      auto* ext = dyn_cast_or_null<SExtInst>(shifted(fields->getOperand(0),20));
      auto* pred = dma.getParent()->getSinglePredecessor();
      auto* br = pred ? dyn_cast<BranchInst>(pred->getTerminator()) : nullptr;
      if (!ext || !ext->getSrcTy()->isIntegerTy(32) || !br || !br->isConditional() ||
          br->getSuccessor(0)!=dma.getParent() || br->getSuccessor(1)==dma.getParent()) return false;
      auto* cmp = dyn_cast<ICmpInst>(br->getCondition());
      if (!cmp || cmp->getPredicate()!=ICmpInst::ICMP_ULT || cmp->getOperand(0)!=ext->getOperand(0))
        return false;
      auto* bound=dyn_cast<ConstantInt>(cmp->getOperand(1));
      if (!bound || bound->isZero() || bound->isNegative()) return false;
      gmPlaneLimit=bound->getZExtValue();
    } else if (i==3 && threeDimensional) {
      if (!is(arg,(gmPlaneLimit<<20)|cols)) return false;
    } else if (i==3 && (transposed || ((fixedCols || prefix) && is(arg,(1ULL<<20)|cols)))) {
      if (!is(arg,(1ULL<<20)|cols)) return false;
      transposed=true;
    } else if (i==4 && transposed && prefix) {
      auto* packed = op(arg,llvm::Instruction::Or);
      if (!packed || !is(packed->getOperand(1),1)) return false;
      auto* pitch=dyn_cast_or_null<SExtInst>(shifted(packed->getOperand(0),20));
      if (!pitch || !pitch->getSrcTy()->isIntegerTy(32) ||
          !cast<BinaryOperator>(packed->getOperand(0))->hasNoUnsignedWrap()) return false;
    } else if (i==4 && transposed) {
      auto* stride=dyn_cast<ConstantInt>(arg);
      if (!stride || (stride->getZExtValue()&field)!=1 || (stride->getZExtValue()>>20)<rows)
        return false;
    } else if (!is(arg,expected[i])) return false;
  }
  return true;
}

namespace ub_analysis {
template<class Test>
inline bool guarded(const BasicBlock* use, const DominatorTree& dt, Test test) {
  for (auto* node = dt.getNode(use); node && node->getIDom(); node = node->getIDom()) {
    auto* block = node->getIDom()->getBlock();
    auto* br = dyn_cast<BranchInst>(block->getTerminator());
    if (!br || !br->isConditional() || br->getSuccessor(0)==br->getSuccessor(1)) continue;
    for (unsigned edge=0;edge<2;++edge) {
      if (!dt.dominates(BasicBlockEdge(block,br->getSuccessor(edge)),use)) continue;
      auto check = [&](const Value* x) {
        auto* cmp = dyn_cast<ICmpInst>(x);
        return cmp && test(edge ? cmp->getInversePredicate() : cmp->getPredicate(),
                           cmp->getOperand(0), cmp->getOperand(1));
      };
      auto* condition=br->getCondition();
      if (check(condition)) return true;
      if (auto* both=dyn_cast<BinaryOperator>(condition))
        if (both->getOpcode()==(edge ? llvm::Instruction::Or : llvm::Instruction::And) &&
            (check(both->getOperand(0)) || check(both->getOperand(1)))) return true;
      if (auto* sel=dyn_cast<SelectInst>(condition))
        if (edge && is(sel->getTrueValue(),1) &&
            (check(sel->getCondition()) || check(sel->getFalseValue()))) return true;
    }
  }
  return false;
}

// min(start+tile, max(start,end)) - start, with the maximum evaluated
// before sign extension. The live edge consumes both i32 arguments. Thus
// neither can be poison, and all intermediate signed arithmetic fits i64.
// Unsigned no-wrap flags would invalidate this reasoning for negative
// starts crossing zero, especially when followed by freeze.
inline uint64_t clippedSpan(const Value* v, const BasicBlock* use, const DominatorTree& dt,
                            bool allowJoin=false) {
  if (auto cap=positiveSpan(v,use,dt)) return cap;
  if (auto* freeze = dyn_cast<FreezeInst>(v)) v = freeze->getOperand(0);
  auto* diff = op(v, llvm::Instruction::Sub);
  if (!diff || diff->hasNoUnsignedWrap()) return 0;
  auto* stop = dyn_cast<CallInst>(diff->getOperand(0));
  auto* start = dyn_cast<SExtInst>(diff->getOperand(1));
  if (!start || !start->getSrcTy()->isIntegerTy(32) ||
      !stop || stop->getIntrinsicID()!=Intrinsic::smin || stop->hasOperandBundles() ||
      stop->hasRetAttr(Attribute::Range)) return 0;
  auto* high = op(stop->getArgOperand(0), llvm::Instruction::Add);
  auto* wide = dyn_cast<SExtInst>(stop->getArgOperand(1));
  if (!high || high->hasNoUnsignedWrap() || high->getOperand(0)!=start || !wide ||
      !wide->getSrcTy()->isIntegerTy(32)) return 0;
  auto* cap = dyn_cast<ConstantInt>(high->getOperand(1));
  auto* lower = dyn_cast<CallInst>(wide->getOperand(0));
  if (!cap || cap->isZero() || cap->getZExtValue()>capacity ||
      !lower || lower->getIntrinsicID()!=Intrinsic::smax || lower->hasOperandBundles() ||
      lower->hasRetAttr(Attribute::Range) || lower->getArgOperand(0)!=start->getOperand(0) ||
      isa<UndefValue>(lower->getArgOperand(0)) || isa<UndefValue>(lower->getArgOperand(1))) return 0;
  // A dominating comparison consumes both arguments even after the two
  // paths rejoin. The maximum clips a reversed interval to length zero.
  if (allowJoin) for (auto* node=dt.getNode(use); node && node->getIDom(); node=node->getIDom()) {
    auto* br=dyn_cast<BranchInst>(node->getIDom()->getBlock()->getTerminator());
    auto* cmp=br && br->isConditional() ? dyn_cast<ICmpInst>(br->getCondition()) : nullptr;
    if (cmp && cmp->getOperand(0)==lower->getArgOperand(0) &&
        cmp->getOperand(1)==lower->getArgOperand(1)) return cap->getZExtValue();
  }
  return guarded(use,dt,[&](auto pred,auto* a,auto* b) {
    return pred==ICmpInst::ICMP_SLT && a==lower->getArgOperand(0) && b==lower->getArgOperand(1);
  }) ? cap->getZExtValue() : 0;
}

inline bool subblock(const Value* lane) {
  auto* read=dyn_cast_or_null<CallInst>(lane);
  return read && read->getType()->isIntegerTy(64) && read->getCalledFunction() &&
         read->getCalledFunction()->getName()=="llvm.hivm.GET.SUBBLOCKID" &&
         read->getCalledFunction()->isDeclaration() && !read->arg_size() && !read->hasOperandBundles();
}

// In mixed mode the two AIVs of one AIC select adjacent UB slices.
// Reuse the selector's regular two-path alias and bounds checks.
inline void selectSubblocks(Function& fn) {
  SmallVector<GetElementPtrInst*> candidates;
  for (auto& block:fn) for (auto& inst:block) {
    auto* gep=dyn_cast<GetElementPtrInst>(&inst);
    if (!gep || gep->getPointerAddressSpace()!=6 || gep->getNumIndices()!=1 ||
        !gep->getSourceElementType()->isIntegerTy(8) || !gep->hasOneUse()) continue;
    auto* use=dyn_cast<CallInst>(*gep->user_begin());
    auto [index,stride]=scaledIndex(gep->getOperand(1));
    if (use && use->getCalledFunction() && !use->getCalledFunction()->isDeclaration() &&
        stride%32==0 && subblock(index)) candidates.push_back(gep);
  }
  for (auto* gep:candidates) {
    auto* base=dyn_cast<Constant>(gep->getPointerOperand());
    if (!base) continue;
    uint64_t offset=0;
    auto stride=scaledIndex(gep->getOperand(1)).stride;
    if (!isa<ConstantPointerNull>(base)) {
      auto* ptr=dyn_cast<ConstantExpr>(base);
      if (!ptr || ptr->getOpcode()!=llvm::Instruction::IntToPtr) continue;
      auto* bits=dyn_cast<ConstantInt>(ptr->getOperand(0));
      if (!bits || bits->getBitWidth()>64 || bits->getZExtValue()>=capacity-stride || bits->getZExtValue()%32) continue;
      offset=bits->getZExtValue();
    }
    IRBuilder<> builder(gep);
    auto* lane=cast<BinaryOperator>(gep->getOperand(1))->getOperand(0);
    auto* first=builder.CreateICmpEQ(builder.CreateAnd(lane,1),builder.getInt64(0));
    auto* other=ConstantExpr::getIntToPtr(builder.getInt64(offset+stride),base->getType());
    gep->replaceAllUsesWith(builder.CreateSelect(first,base,other));
    RecursivelyDeleteTriviallyDeadInstructions(gep);
  }
}

inline bool belowDivisor(const Value* v, uint64_t divisor, const BasicBlock* block, const DominatorTree& dt, bool mixed) {
  auto* min = dyn_cast<CallInst>(v);
  if (!min || min->getIntrinsicID()!=Intrinsic::smin) return false;
  auto* cap=dyn_cast<ConstantInt>(min->getArgOperand(1));
  if (!cap || cap->getZExtValue()>=divisor) return false;
  auto* frozen = dyn_cast<FreezeInst>(min->getArgOperand(0));
  auto* diff = frozen ? op(frozen->getOperand(0),llvm::Instruction::Sub) : nullptr;
  if (!diff) return false;
  const Value* raw = nullptr;
  auto* rows = diff->getOperand(0);
  auto* start = diff->getOperand(1);
  // end - (min(skip,end-base) + base) is (end-base)-min(skip,end-base)
  // modulo 2^64. It is zero or a positive signed difference because
  // skip is nonnegative. The final smin therefore fits in one tile.
  if (auto* sum=op(start,llvm::Instruction::Add)) {
    auto* clip=dyn_cast<CallInst>(sum->getOperand(0));
    if (!clip || clip->getIntrinsicID()!=Intrinsic::smin) return false;
    auto* len=op(clip->getArgOperand(1),llvm::Instruction::Sub);
    if (!mixed || !len || len->getOperand(0)!=rows || len->getOperand(1)!=sum->getOperand(1) ||
        sum->hasNoSignedWrap() || sum->hasNoUnsignedWrap() || diff->hasNoSignedWrap() ||
        diff->hasNoUnsignedWrap() || len->hasNoUnsignedWrap()) return false;
    // A poisoned length could pass an arbitrary value through freeze.
    return (!len->hasNoSignedWrap() ||
            range64(rows).signedSubMayOverflow(range64(len->getOperand(1)))==
                ConstantRange::OverflowResult::NeverOverflows) &&
           subblock(scaledIndex(clip->getArgOperand(0)).index);
  }
  // A clipped offset additionally clamps the skipped rows to
  // min(subblock * tile, rows). The guard still compares the raw start.
  if (auto* clip=dyn_cast<CallInst>(start); clip && clip->getIntrinsicID()==Intrinsic::smin &&
      clip->getArgOperand(1)==rows) start=clip->getArgOperand(0);
  return clampBound(rows,raw) && subblock(scaledIndex(start).index) &&
         guarded(block,dt,[&](auto pred,auto* a,auto* b) {
           return pred==ICmpInst::ICMP_SGT && a==rows && b==start;
         });
}
} // namespace ub_analysis

inline void simplifyUBTransfers(llvm::Function& fn, bool mixed=false) {
  using namespace ub_analysis;
  if (mixed) selectSubblocks(fn);
  DominatorTree dt(fn);
  SmallVector<llvm::Instruction*> work;
  SmallVector<llvm::Instruction*> revisit;
  SmallVector<PtrToIntInst*> alignmentTests;
  SmallVector<GetElementPtrInst*> zeroOffsets;
  for (auto& block:fn) for (auto& inst:block) {
    // Mixed AIV lane is 0 or 1. A clamped nonnegative lane offset
    // cancels exactly when both sides use the same lane and scale.
    if (auto* diff=op(&inst,llvm::Instruction::Sub); mixed && diff) {
      auto [clamped,scale]=scaledIndex(diff->getOperand(0));
      auto [lane,pitch]=scaledIndex(diff->getOperand(1));
      auto* start=dyn_cast_or_null<CallInst>(clamped);
      if (start && start->getIntrinsicID()==Intrinsic::smax && is(start->getArgOperand(1),0) &&
          subblock(lane)) {
        auto [source,step]=scaledIndex(start->getArgOperand(0));
        if (source==lane && step*scale==pitch) work.push_back(&inst);
      }
    }
    // On the full-width edge clamp(n,0,tile) == tile. The flat copy
    // length is then a multiple of the tile even for a short final row.
    if (auto* mask=op(&inst,llvm::Instruction::And); mask && mask->getType()->isIntegerTy(64)) {
      auto* bits=dyn_cast<ConstantInt>(mask->getOperand(1));
      if (auto* mul=op(mask->getOperand(0),llvm::Instruction::Mul)) {
        const Value* raw=nullptr;
        auto cap=clampBound(mul->getOperand(0),raw);
        if (cap && bits && bits->getValue().isMask() && !(cap & bits->getZExtValue()) && guarded(&block,dt,[&](auto pred,auto* a,auto* b) {
              return pred==ICmpInst::ICMP_SGT && a==raw && is(b,cap-1);
            })) work.push_back(&inst);
      }
    }
    // A nonzero masked value cannot test zero under a superset mask.
    if (auto* cmp=dyn_cast<ICmpInst>(&inst); cmp && cmp->getPredicate()==ICmpInst::ICMP_EQ &&
        is(cmp->getOperand(1),0)) {
      auto* mask=op(cmp->getOperand(0),llvm::Instruction::And);
      auto* bits=mask ? dyn_cast<ConstantInt>(mask->getOperand(1)) : nullptr;
      if (bits && guarded(&block,dt,[&](auto pred,auto* a,auto* b) {
            auto* low=op(a,llvm::Instruction::And);
            auto* subset=low ? dyn_cast<ConstantInt>(low->getOperand(1)) : nullptr;
            return pred==ICmpInst::ICMP_NE && is(b,0) && subset &&
                   low->getOperand(0)==mask->getOperand(0) && subset->getValue().isSubsetOf(bits->getValue());
          })) work.push_back(&inst);
    }
    // Truncating division of [0,cap] by a positive divisor is zero
    // precisely when cap < divisor. No particular buffer shape is assumed.
    if (auto* div=op(&inst,llvm::Instruction::SDiv); div && div->getType()->isIntegerTy(64)) {
      auto* divisor=dyn_cast<ConstantInt>(div->getOperand(1));
      if (divisor && divisor->getValue().isStrictlyPositive()) {
        auto chunk=divisor->getZExtValue();
        auto remaining=remainingRows(div->getOperand(0));
        auto span=clippedSpan(div->getOperand(0),&block,dt,true);
        if ((remaining && remaining<chunk) || (span && span<chunk) ||
            belowDivisor(div->getOperand(0),chunk,&block,dt,mixed)) work.push_back(&inst);
      }
    }
    auto* gep=dyn_cast<GetElementPtrInst>(&inst);
    if (!gep || gep->getPointerAddressSpace()!=6 || gep->getNumIndices()!=1 ||
        !gep->getSourceElementType()->isBFloatTy()) continue;
    // For a sub-block prefix the low five address bits are 2*skip.
    // Only the aligned edge proves skip==0. Fold its masked uses there,
    // cancelling negative corrections without exposing an invalid base.
    auto* skip = gep->getOperand(1);
    auto n = prefixLimit(skip,&block,dt);
    if (n && n<=16 && fits(gep->getPointerOperand(),32,2*n)) {
      for (auto* user : gep->users()) {
        auto* ptr = dyn_cast<PtrToIntInst>(user);
        if (!ptr || !ptr->getType()->isIntegerTy(64) || !ptr->hasOneUse()) continue;
        auto* mask = op(*ptr->user_begin(),llvm::Instruction::And);
        if (!mask || !is(mask->getOperand(1),30) || !mask->hasOneUse()) continue;
        auto* cmp = dyn_cast<ICmpInst>(*ptr->user_begin()->user_begin());
        if (!cmp || cmp->getPredicate()!=ICmpInst::ICMP_EQ || !is(cmp->getOperand(1),0) ||
            !cmp->hasOneUse()) continue;
        auto* br = dyn_cast<BranchInst>(*cmp->user_begin());
        if (!br || !br->isConditional() || br->getSuccessor(0)==br->getSuccessor(1)) continue;
        cmp->setOperand(0,skip);
        alignmentTests.push_back(ptr);
        BasicBlockEdge edge(br->getParent(),br->getSuccessor(0));
        for (auto* u : skip->users()) {
          auto* bits = dyn_cast<BinaryOperator>(u);
          if (!bits || bits->getOpcode()!=llvm::Instruction::And ||
              !isa<ConstantInt>(bits->getOperand(1))) continue;
          for (auto& use : make_early_inc_range(bits->uses())) {
            auto* consumer = dyn_cast<llvm::Instruction>(use.getUser());
            if (!consumer || isa<PHINode>(consumer) || !dt.dominates(edge,consumer->getParent())) continue;
            use.set(ConstantInt::get(skip->getType(),0));
            revisit.push_back(consumer);
          }
        }
      }
    }
    const Value* raw=nullptr;
    if (clampBound(gep->getOperand(1),raw) && guarded(&block,dt,[&](auto pred,auto* a,auto* b) {
          return pred==ICmpInst::ICMP_SLT && a==raw && is(b,1);
        })) zeroOffsets.push_back(gep);
  }
  if (work.empty() && zeroOffsets.empty() && alignmentTests.empty()) return;
  // Only propagate constants reached from the proven division. The DMA
  // tail uses a zero byte GEP and the quotient branch becomes unreachable.
  SmallPtrSet<llvm::Instruction*,32> dead;
  auto replace = [&](llvm::Instruction* i, Value* v) {
    for (auto* u:i->users()) if (auto* next=dyn_cast<llvm::Instruction>(u)) work.push_back(next);
    i->replaceAllUsesWith(v);
    dead.insert(i);
  };
  auto roots = work;
  work = std::move(revisit);
  for (auto* ptr : alignmentTests) {
    dead.insert(cast<llvm::Instruction>(*ptr->user_begin()));
    dead.insert(ptr);
  }
  for (auto* i:roots) replace(i,ConstantInt::get(i->getType(),0));
  for (auto* gep:zeroOffsets) replace(gep,gep->getPointerOperand());
  while (!work.empty()) {
    auto* i=work.pop_back_val();
    if (dead.contains(i)) continue;
    if (auto* ptr=dyn_cast<PtrToIntInst>(i); ptr && ptr->getType()->isIntegerTy(64) &&
        ptr->getPointerAddressSpace()==6 && ptr->hasOneUse()) {
      auto* mask=dyn_cast<BinaryOperator>(*ptr->user_begin());
      if (!mask || mask->getOpcode()!=llvm::Instruction::And || mask->getOperand(0)!=ptr) continue;
      // A 32-byte-aligned UB base clears any subset of the low five bits.
      auto* bits=dyn_cast<ConstantInt>(mask->getOperand(1));
      if (!bits || bits->getZExtValue()>=32) continue;
      auto* base=ptr->getPointerOperand();
      auto* gep=dyn_cast<GetElementPtrInst>(base);
      auto* literal=dyn_cast<ConstantExpr>(base);
      if ((gep && paddedRow(*gep,32,1)) ||
          (literal && literal->getOpcode()==llvm::Instruction::IntToPtr &&
           isa<ConstantInt>(literal->getOperand(0)) &&
           cast<ConstantInt>(literal->getOperand(0))->getValue().countTrailingZeros()>=5)) {
        replace(mask,ConstantInt::get(mask->getType(),0));
        dead.insert(ptr);
      }
    } else if (auto* gep=dyn_cast<GetElementPtrInst>(i); gep && gep->hasAllZeroIndices())
      replace(gep,gep->getPointerOperand());
    else if (auto* sel=dyn_cast<SelectInst>(i); sel && isa<ConstantInt>(sel->getCondition()))
      replace(i,is(sel->getCondition(),1) ? sel->getTrueValue() : sel->getFalseValue());
    else if (auto* either=op(i,llvm::Instruction::Or);
             either && (is(either->getOperand(0),0) || is(either->getOperand(1),0)))
      replace(i,either->getOperand(is(either->getOperand(0),0) ? 1 : 0));
    else if (auto* add=op(i,llvm::Instruction::Add); add && is(add->getOperand(0),0))
      replace(i,i->getOperand(1));
    else if (isa<BinaryOperator,ICmpInst,CastInst>(i) && i->getType()->isIntegerTy())
      if (auto* c=ConstantFoldInstruction(i,fn.getParent()->getDataLayout()); c && isa<ConstantInt>(c))
        replace(i,c);
  }
  for (auto* i:dead) i->dropAllReferences();
  for (auto* i:dead) i->eraseFromParent();
  removeUnreachableBlocks(fn);
}
} // namespace a5
