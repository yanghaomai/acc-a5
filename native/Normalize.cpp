#include "UBLayout.h"
#include "Normalize.h"


#include <llvm/IR/CFG.h>
#include <llvm/Transforms/Utils/Local.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>

#include <cctype>
#include <optional>
#include <string_view>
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
    else if (t == "ptc_simdvf" && next == "void") replacement = "cc 999";
    else if (t == "nocreateundeforpoison" && next != ":") replacement = "\"nocreateundeforpoison\"";
    else if (t == "simd_vf_outlined" && next != ":") replacement = "\"simd_vf_outlined\"";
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

void simplifyFrame(llvm::Function& fn) {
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

}

}  // namespace a5
