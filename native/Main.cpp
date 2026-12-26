#include "UBLayout.h"
#include "SimtScalar.h"
#include "SimtScan.h"
#include "GuardedInteger.h"
#include "Cube.h"
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/PromoteMemToReg.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include "CubeUnroll.h"
#include "Elf.h"
#include "Machine.h"
#include "BlockLayout.h"
#include "PipeBarrierOpt.h"
#include "Normalize.h"
#include "StaticPath.h"
#include "ScalarCopy.h"
#include "StaticVF.h"
#include "StaticSchedule.h"
#include "PadSlot.h"
#include "UBAnalysis.h"
#include "Vector.h"
#include "VectorSSA.h"
#include "VectorClamp.h"
#include "VectorDiv.h"
#include "VectorSchedule.h"
#include "Wrapper.h"
#include <llvm/IR/Dominators.h>
#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/GetElementPtrTypeIterator.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Verifier.h>
#include <llvm/IRReader/IRReader.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/ToolOutputFile.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/raw_ostream.h>
#include <algorithm>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <stdexcept>

namespace a5 {
namespace {
using namespace llvm;

void require(bool ok, const std::string& message) {
  if (!ok) throw std::invalid_argument(message);
}

std::string abi(Type* t) {
  if (t->isPointerTy() && (t->getPointerAddressSpace() == 1 || t->getPointerAddressSpace() == 0)) return "ptr";
  if (t->isFloatTy()) return "float";
  if (t->isDoubleTy()) return "f64";
  if (t->isHalfTy() || t->isBFloatTy()) return "f16";
  if (t->isIntegerTy(1) || t->isIntegerTy(8)) return "i8";
  if (t->isIntegerTy(16)) return "i16";
  if (t->isIntegerTy(32)) return "i32";
  if (t->isIntegerTy(64)) return "i64";
  throw std::invalid_argument("unsupported kernel parameter type or address space");
}

// LD/ST width fields encode log2(bytes), including unpadded ABI slots.
unsigned scalarWidth(Type* t) {
  if (t->isIntegerTy(1) || t->isIntegerTy(8)) return 0;
  if (t->isIntegerTy(16) || t->isHalfTy() || t->isBFloatTy()) return 1;
  if (t->isIntegerTy(32) || t->isFloatTy()) return 2;
  if (t->isIntegerTy(64) || t->isDoubleTy() || t->isPointerTy()) return 3;
  throw std::invalid_argument("unsupported scalar memory width");
}

uint64_t literal(const Value* v) {
  if (auto* c = dyn_cast<ConstantInt>(v)) {
    require(c->getBitWidth() <= 64, "oversized literal");
    return c->getZExtValue();
  }
  if (auto* c = dyn_cast<ConstantFP>(v)) {
    require(c->getType()->isFloatTy() || c->getType()->isHalfTy() ||
            c->getType()->isBFloatTy() || c->getType()->isDoubleTy(),
            "only scalar FP constants supported");
    return c->getValueAPF().bitcastToAPInt().getZExtValue();
  }
  if (isa<ConstantPointerNull>(v)) return 0;
  if (isa<UndefValue>(v)) return 0;
  if (auto* c = dyn_cast<ConstantExpr>(v))
    if (c->getOpcode() == llvm::Instruction::IntToPtr ||
        c->getOpcode() == llvm::Instruction::PtrToInt ||
        c->getOpcode() == llvm::Instruction::AddrSpaceCast ||
        c->getOpcode() == llvm::Instruction::BitCast)
      return literal(c->getOperand(0));
  std::string desc;
  llvm::raw_string_ostream os(desc);
  if (v) v->print(os);
  throw std::invalid_argument("expected constant integer or pointer: " + desc);
}

uint32_t ub(const Value* value) {
  require(value->getType()->isPointerTy() && value->getType()->getPointerAddressSpace() == 6,
          "expected UB pointer in address space 6");
  auto n = literal(value);
  // Bisheng represents an invalid/null __ubuf__ pointer as (inttoptr -1).
  if (n == UINT64_MAX || n == UINT32_MAX) return UINT32_MAX;
  require(n < ubCapacity, "UB offset out of range");
  return n;
}

// Verify a closed GM -> UB -> VF -> UB -> GM lifetime before allowing
// padded local accesses or forwarding an identity to the first buffer.
// In particular, neither DMA may observe the extra lanes.
void optimizeStandaloneStream(Function& entry, std::optional<StreamBody>& body, StreamMode mode) {
  if (entry.size()!=1 || !entry.hasFnAttribute("vec-only-kernel")) return;
  std::vector<CallInst*> calls;
  CallInst* clamp = nullptr;
  for (auto& inst : entry.front()) {
    auto* c = dyn_cast<CallInst>(&inst);
    if (!c) {
      if (inst.mayHaveSideEffects()) return;
      continue;
    }
    auto* f = c->getCalledFunction();
    if (!f || c->hasOperandBundles() || c->getFunctionType()!=f->getFunctionType()) return;
    // A scalar bit count contributes no memory or event operation.
    // Keep it in SSA and still require a proven bound on the DMA length.
    if ((f->getIntrinsicID()==Intrinsic::ctpop || f->getIntrinsicID()==Intrinsic::ctlz ||
         f->getIntrinsicID()==Intrinsic::cttz) && !c->mayHaveSideEffects() &&
        (c->getType()->isIntegerTy(32) || c->getType()->isIntegerTy(64))) continue;
    if (f->getIntrinsicID()==Intrinsic::smin && c->getType()->isIntegerTy(64) &&
        c->arg_size()==2 && !clamp) {
      clamp = c;
      continue;
    }
    calls.push_back(c);
  }
  if (calls.size()!=19) return;
  const char* names[] = {"GET.CTRL","SBITSET0","SET.CTRL","GET.CTRL","SBITSET1","SET.CTRL",
    "SET.MOV.PAD.VAL","MOV.OUT.TO.UB.ALIGN.V2.f32.DV","SET.FLAG.IMM","WAIT.FLAG.IMM",
    nullptr,"SET.FLAG.IMM","WAIT.FLAG.IMM","SET.MOV.PAD.VAL","MOV.UB.TO.OUT.ALIGN.V2.DV",
    "GET.CTRL","SBITSET1","SET.CTRL","BARRIER"};
  for (unsigned i=0;i<calls.size();++i) {
    auto* f = calls[i]->getCalledFunction();
    if (names[i] && (!f->isDeclaration() || f->getName()!=std::string("llvm.hivm.")+names[i])) return;
  }
  auto* vf = calls[10];
  auto* fn = vf->getCalledFunction();
  bool wrapper = streamABI(*fn)==StreamABI::MaskedCopy;
  if (wrapper!=bool(clamp)) return;
  if (!fn->hasInternalLinkage() || (!wrapper && fn->size()!=5) || !fn->hasOneUse() ||
      fn->getCallingConv()!=999 || vf->getCallingConv()!=999 ||
      vf->arg_size()!=(wrapper ? 4u : 3u) || !vf->getType()->isVoidTy()) return;
  auto imm = [&](unsigned i, std::initializer_list<uint64_t> args) {
    if (calls[i]->arg_size()!=args.size() || !calls[i]->getType()->isVoidTy()) return false;
    unsigned j=0;
    for (auto k : args)
      if (calls[i]->getArgOperand(j++)!=ConstantInt::get(Type::getInt64Ty(entry.getContext()),k))
        return false;
    return true;
  };
  auto control = [&](unsigned i, unsigned bit) {
    auto *get=calls[i], *setBit=calls[i+1], *set=calls[i+2];
    return get->arg_empty() && setBit->arg_size()==2 && set->arg_size()==1 &&
           setBit->getArgOperand(0)==get && set->getArgOperand(0)==setBit &&
           setBit->getArgOperand(1)==ConstantInt::get(Type::getInt64Ty(entry.getContext()),bit);
  };
  if (!control(0,60) || !control(3,48) || !control(15,60)) return;
  if (!imm(6,{0}) || !imm(13,{0}) || !imm(18,{6}) ||
      !imm(8,{4,1,0}) || !imm(9,{4,1,0}) || !imm(11,{1,5,0}) || !imm(12,{1,5,0})) return;
  auto *in=calls[7], *out=calls[14];
  auto *src=vf->getArgOperand(wrapper ? 1 : 0), *dst=vf->getArgOperand(wrapper ? 3 : 1);
  auto *n=vf->getArgOperand(wrapper ? 0 : 2);
  if (in->arg_size()!=4 || out->arg_size()!=4 || in->getArgOperand(0)!=src ||
      out->getArgOperand(1)!=dst || in->getArgOperand(3)!=out->getArgOperand(3)) return;
  auto lhs = [](Value* v, unsigned opcode, uint64_t rhs) -> Value* {
    auto* op = dyn_cast_or_null<BinaryOperator>(v);
    if (!op || !op->getType()->isIntegerTy(64) || op->getOpcode()!=opcode ||
        op->getOperand(1)!=ConstantInt::get(op->getType(),rhs)) return nullptr;
    return op->getOperand(0);
  };
  auto* wide = lhs(lhs(in->getArgOperand(2),llvm::Instruction::Or,(1ULL<<58)+16),
                   llvm::Instruction::Shl,27);
  auto* ext = dyn_cast_or_null<ZExtInst>(wide);
  auto* shape = dyn_cast<BinaryOperator>(in->getArgOperand(3));
  if (!wide || (wrapper ? wide!=n : (!ext || ext->getOperand(0)!=n)) ||
      lhs(lhs(out->getArgOperand(2),llvm::Instruction::Or,16),llvm::Instruction::Shl,27)!=wide ||
      !shape || shape->getOpcode()!=llvm::Instruction::Or ||
      lhs(shape->getOperand(0),llvm::Instruction::Shl,42)!=wide ||
      lhs(shape->getOperand(1),llvm::Instruction::Shl,2)!=wide) return;
  auto a=ub(src), b=ub(dst);
  if (a%32 || b%32) return;
  bool identity = false;
  StreamBody code;
  if (wrapper) {
    auto* input = dyn_cast<ZExtInst>(clamp->getArgOperand(0));
    auto* limit = dyn_cast<ConstantInt>(clamp->getArgOperand(1));
    if (n!=clamp || !input || !input->getSrcTy()->isIntegerTy(32) ||
        !limit || limit->getZExtValue()>ubCapacity/sizeof(float) || !isa<ConstantPointerNull>(vf->getArgOperand(2))) return;
    // Certify every allowed iteration and byte offset before removing the
    // wrapper. Equal DMA lengths alone are insufficient.
    (void)lowerWrapper(*fn,{n,a,uint32_t(0),b},limit->getZExtValue(),false);
    identity = true;
  } else {
    code = lowerDynamicCopy(*fn,a,b,n,mode,&identity);
  }
  if (!identity) {
    if (mode==StreamMode::Prefetch && code.second.size()==3 && std::holds_alternative<const Value*>(code.second[1])) {
      // The two independent control chains can hide argument-load latency.
      // Require that no earlier instruction performs memory or control effects.
      auto* first = &entry.front().front();
      bool pure = true;
      for (auto* inst=first; inst!=calls[0]; inst=inst->getNextNode())
        pure &= isa<BinaryOperator,ZExtInst>(inst);
      if (pure && first!=calls[0])
        for (unsigned i=0;i<6;++i) calls[i]->moveBefore(first->getIterator());
    }
    // The two disjoint length fields can be replicated by a single
    // multiply. The checked i32 range bounds n to 49152 or less, so
    // n<<2 and n<<42 cannot overlap or overflow. Retain shared shifts.
    if ((mode==StreamMode::FoldShape || hostTrips(mode)) && code.second.size()==3 &&
        (std::holds_alternative<const Value*>(code.second[1]) ||
         (mode==StreamMode::HostTrips && std::get<uint32_t>(code.second[1])==0))) {
      auto* hi = cast<BinaryOperator>(shape->getOperand(0));
      auto* lo = cast<BinaryOperator>(shape->getOperand(1));
      if (hi->hasOneUse() && lo->hasOneUse()) {
        auto* factor = ConstantInt::get(wide->getType(),(1ULL<<42)+4);
        auto* packed = BinaryOperator::CreateMul(wide,factor,"dma.shape",shape->getIterator());
        shape->replaceAllUsesWith(packed);
        shape->eraseFromParent();
        hi->eraseFromParent();
        lo->eraseFromParent();
      }
    }
    body = std::move(code);
    return;
  }
  out->setArgOperand(1,src);
  for (auto i : {8,9}) calls[i]->setArgOperand(1,calls[11]->getArgOperand(1));
  for (auto i : {10,11,12}) calls[i]->eraseFromParent();
}

// For x = zext i32, x + tile cannot wrap signed i64 for the small
// widths below. min(x+tile,max(x,n))-x is in [0,tile] for every signed n.
bool clippedLength(const Value* v, unsigned width) {
  auto* len = dyn_cast<BinaryOperator>(v);
  if (!len || len->getOpcode()!=llvm::Instruction::Sub || !len->getType()->isIntegerTy(64))
    return false;
  auto* x = dyn_cast<ZExtInst>(len->getOperand(1));
  auto* hi = dyn_cast<CallInst>(len->getOperand(0));
  if (!x || !x->getSrcTy()->isIntegerTy(32) ||
      !hi || hi->getIntrinsicID() != Intrinsic::smin) return false;
  auto* end = dyn_cast<BinaryOperator>(hi->getArgOperand(0));
  auto* lo = dyn_cast<CallInst>(hi->getArgOperand(1));
  if (!end || end->getOpcode() != llvm::Instruction::Add || end->getOperand(0) != x ||
      !lo || lo->getIntrinsicID() != Intrinsic::smax || lo->getArgOperand(0) != x)
    return false;
  auto* tile = dyn_cast<ConstantInt>(end->getOperand(1));
  return tile && tile->equalsInt(width);
}

bool clippedRow(const Value* v) {
  if (auto* mask = dyn_cast<BinaryOperator>(v); mask && mask->getOpcode()==llvm::Instruction::And) {
    auto* bits = dyn_cast<ConstantInt>(mask->getOperand(1));
    if (!bits || !bits->equalsInt(65535)) return false;
    v = mask->getOperand(0);
  }
  return clippedLength(v,32);
}

bool redundantTileMask(const BinaryOperator& op) {
  using I = llvm::Instruction;
  if (op.getOpcode() != I::And || !op.getType()->isIntegerTy(64)) return false;
  auto* mask = dyn_cast<ConstantInt>(op.getOperand(1));
  if (!mask || (mask->getZExtValue() & 0x1fc) != 0x1fc) return false;
  if (mask->equalsInt(65535) && clippedLength(op.getOperand(0),32)) return true;
  auto* sh = dyn_cast<BinaryOperator>(op.getOperand(0));
  if (!sh || sh->getOpcode() != I::Shl) return false;
  auto* bits = dyn_cast<ConstantInt>(sh->getOperand(1));
  if (!bits || !bits->equalsInt(2)) return false;
  return clippedLength(sh->getOperand(0),64);
}

// Reuse the double-buffer phase and its UB addresses across the tail-fill,
// DMA and VF blocks. Only constant-armed selects can be moved to the test.
void sharePhaseAddresses(Function& entry) {
  std::vector<SelectInst*> choices;
  for (auto& block : entry) {
    std::map<Value*, BinaryOperator*> bits;
    for (auto it = block.begin(); it != block.end();) {
      auto& inst = *it++;
      if (auto* op = dyn_cast<BinaryOperator>(&inst)) {
        if (op->getOpcode() != llvm::Instruction::And || !op->getType()->isIntegerTy(64) ||
            !isa<ConstantInt>(op->getOperand(1)) || literal(op->getOperand(1)) != 1) continue;
        auto [pos, fresh] = bits.emplace(op->getOperand(0),op);
        if (!fresh && op->isIdenticalTo(pos->second)) {
          op->replaceAllUsesWith(pos->second);
          op->eraseFromParent();
        }
      } else if (auto* choice = dyn_cast<SelectInst>(&inst)) {
        if (choice->getType()->isPointerTy() && choice->getType()->getPointerAddressSpace()==6 &&
            isa<ICmpInst>(choice->getCondition()) && isa<Constant>(choice->getTrueValue()) &&
            isa<Constant>(choice->getFalseValue())) choices.push_back(choice);
      }
    }
  }
  std::map<std::tuple<Value*,Value*,Value*>,SelectInst*> first;
  for (auto* choice : choices) {
    auto* cmp = cast<ICmpInst>(choice->getCondition());
    auto key = std::make_tuple(cmp,choice->getTrueValue(),choice->getFalseValue());
    auto [it, fresh] = first.emplace(key,choice);
    if (!fresh && choice->isIdenticalTo(it->second)) {
      it->second->moveAfter(cmp);
      choice->replaceAllUsesWith(it->second);
      choice->eraseFromParent();
    }
  }
}

// Only use a branch fact when a single edge dominates this test. This also
// rules out a bypass into the body and facts from the previous iteration.
std::optional<bool> knownCondition(const BranchInst& br) {
  auto* cmp = dyn_cast<ICmpInst>(br.getCondition());
  if (!cmp) return {};
  DominatorTree dt(*const_cast<Function*>(br.getFunction()));
  for (auto* node = dt.getNode(br.getParent()); node; node = node->getIDom()) {
    auto* parent = node->getBlock();
    if (parent == br.getParent()) continue;
    auto* guard = dyn_cast<BranchInst>(parent->getTerminator());
    if (!guard || !guard->isConditional() || guard->getSuccessor(0)==guard->getSuccessor(1))
      continue;
    auto* other = dyn_cast<ICmpInst>(guard->getCondition());
    if (!other || !cmp->isIdenticalTo(other)) continue;
    for (unsigned edge=0; edge<2; ++edge)
      if (dt.dominates(BasicBlockEdge(parent,guard->getSuccessor(edge)),br.getParent()))
        return edge==0;
  }
  return {};
}

struct Selector {
  bool patchConstants = false, coalesceCopies = false;
  bool shortLiterals = false, selectLocalChoices = false, immediateMul = false, barVFlag = false;
  int barVFlagId = -1;
  MachineFunction fn;
  std::map<const Value*, Operand> values;
  std::map<const AllocaInst*, uint64_t> allocaOffsets;
  uint64_t stackFrameSize = 0;
  std::map<uint64_t, Operand> constants;
  std::set<std::vector<int64_t>> events;
  bool optimize;
  bool shortCalls;
  bool overlapParams = false, overlapScalarWaits = false, earlyPipeSignals = false, pipeAwareBar = false, optPipeSched = false, optScalarPostRA = false, optRegalloc = false, optRegallocSplit = false, optConstReuse = false, optHotColdLayout = false, optBarDowngrade = false, optNarrowMte3Bar = false, optLdpStp = false;
  VFOptions vfOptions = {};
  bool immediateZero = false;
  bool extendDivRem = true, extendedDivRem = false;
  bool cube = false, reuseCubeDescriptors = false, pruneWords = false, forwardScalars = false, reuseFrame = false, earlyFrame = false, prunePrologueFlag = false, rematFrameArgs = false;
  bool mixedEntry = false;
  bool ascendc = false;
  bool reuseSecondPair = false;
  bool mergeStreams = true;
  std::optional<StreamBody> standaloneStream;
  StreamMode streamMode = StreamMode::Exact;
  std::optional<Operand> scratch;
  bool allowHoist = true, inLoop = false, rematerialize = false;
  // Cube loops reuse wide descriptors for MTE and MMAD on both banks.
  // Try to keep them live, then reduce the budget on register pressure.
  unsigned hoistLimit = 7;
  MachineFunction prelude;
  std::map<uint64_t, Operand> invariants;

  Operand materialize(uint64_t n, bool cache = true) {
    if (rematerialize) cache = false;
    if (optimize && cache && constants.count(n)) return constants.at(n);
    // Only hoist immutable data. In particular, the first PB register is
    // later overwritten by the PC-relative call sequence, so it cannot be
    // shared. Leave one-word immediates local to avoid extending lifetimes.
    bool lift = inLoop && cache && n >= (shortLiterals ? 65536ULL : 32768ULL) && !scratch;
    if (lift && invariants.count(n)) return invariants.at(n);
    lift = lift && invariants.size() < hoistLimit;
    auto& dst = lift ? prelude : fn;
    auto reg = scratch ? *scratch : fn.temp();
    scratch.reset();
    dst.emit("MOVI", {reg, int64_t(n & 65535)});
    if (shortLiterals) {
      for (int i = 1; i < 4; ++i) {
        auto part = int64_t((n >> (16*i)) & 65535);
        if (part) dst.emit("MOVK", {reg, part, i});
      }
    } else if (optimize && n >= 32768 && n <= 65535) {
      // MOVI zero-extends on A5. Retain the conservative sequence
      // until the shorter constant materialization path is validated.
      dst.emit("ZEROEXT", {reg,reg,1});
    } else {
      for (int i = 1; i < 4; ++i) {
        auto part = int64_t((n >> (16*i)) & 65535);
        if (part || (n & 0x8000)) dst.emit("MOVK", {reg, part, i});
      }
    }
    if (lift) invariants.emplace(n,reg);
    if (optimize && cache) constants.emplace(n, reg);
    return reg;
  }

  // Large communication kernels can have eight peer pointers live across
  // several loops. The launch frame in X0 remains immutable throughout.
  bool reloadScalars = false;
  bool packCounters = false;
  bool packLowWords = false;
  std::map<const Value*,const PHINode*> counterPairs;
  std::set<const Value*> upperCounters;
  std::map<const Value*,Operand> unpackedCounters;
  size_t unpackedScanPos = 0;
  std::map<const Value*,int64_t> framePointers;
  struct LocalChoice { const Value* phase; int64_t delta; uint32_t base; };
  std::map<const Value*,LocalChoice> localChoices;
  bool rebuildPhase(const Value* v) const {
    return packLowWords && v->getType()->isIntegerTy(64) && maskedBit(v) &&
           isa<PHINode>(cast<BinaryOperator>(v)->getOperand(0));
  }
  Operand value(const Value* v) {
    if (rebuildPhase(v)) {
      // Reconstruct the phase at the consumer. Keeping both the PHI and
      // its low bit live across several inner loops wastes a register.
      ++fn.group;
      auto r = fn.temp();
      fn.emit("AND",{r,value(cast<BinaryOperator>(v)->getOperand(0)),materialize(1)});
      ++fn.group;
      return r;
    }
    if (counterPairs.count(v)) {
      if (optimize) {
        for (; unpackedScanPos < fn.body.size(); ++unpackedScanPos) {
          if (fn.body[unpackedScanPos].opcode == "LABEL" || fn.body[unpackedScanPos].symbolic)
            unpackedCounters.clear();
        }
        if (auto it = unpackedCounters.find(v); it != unpackedCounters.end()) return it->second;
      }
      auto r = fn.temp(), pair = values.at(v);
      if (upperCounters.count(v)) {
        fn.emit("ADDI",{r,pair,0});
        fn.emit("SHRI",{r,32,1});
      } else fn.emit("ZEROEXT",{r,pair,2});
      if (optimize) {
        unpackedScanPos = fn.body.size();
        unpackedCounters.emplace(v, r);
      }
      return r;
    }
    if (auto it = localChoices.find(v); it != localChoices.end()) {
      const auto& c = it->second;
      if (selectLocalChoices) {
        auto yes = materialize(c.base, false);
        auto no = materialize(uint64_t(int64_t(c.base) + c.delta), false);
        auto ph = value(c.phase);
        auto r = fn.temp();
        ++fn.group;
        fn.emit("CMPI", {ph, 0, 0});
        fn.emit("SEL", {r, yes, no, 3});
        ++fn.group;
        return r;
      }
      // Rematerialization disables the constant cache. The multiplier
      // belongs exclusively to this use, including in a packed VF call.
      if (optimize && immediateMul && c.delta > 0 &&
          (uint64_t(c.delta) & (uint64_t(c.delta) - 1)) == 0) {
        auto r = fn.temp();
        fn.emit("ADDI", {r, value(c.phase), 0});
        unsigned sh = __builtin_ctzll(uint64_t(c.delta));
        if (sh) fn.emit("SHLI", {r, int64_t(sh), 3});
        if (c.base > 4095) fn.emit("ADD", {r, r, materialize(c.base, false)});
        else if (c.base) fn.emit("ADDI", {r, r, c.base});
        return r;
      }
      auto r = materialize(c.delta,false);
      fn.emit("MUL",{r,value(c.phase),r});
      if (c.base>4095) fn.emit("ADD",{r,r,materialize(c.base,false)});
      else if (c.base) fn.emit("ADDI",{r,r,c.base});
      return r;
    }
    if (auto it = framePointers.find(v); it != framePointers.end()) {
      auto reg = fn.temp();
      auto* ty = v->getType();
      fn.emit("LD_IO",{reg,0,it->second,scalarWidth(ty)});
      fn.body.back().frameArgument=true;
      return reg;
    }
    auto it = values.find(v);
    if (it != values.end()) return it->second;
    if (v->getType()->isIntegerTy(1) && isa<CmpInst>(v))
      return materializeBool(v);
    return materialize(literal(v));
  }

  // Match (x & 1) == 0/1 or != 0/1; returns {x&1, inverted} if matched.
  static std::optional<std::pair<const Value*, bool>> matchMaskedBitCmp(const Value* v) {
    auto* cmp = dyn_cast<ICmpInst>(v);
    if (!cmp) return {};
    auto pred = cmp->getPredicate();
    if (pred != CmpInst::ICMP_EQ && pred != CmpInst::ICMP_NE) return {};
    const Value* lhs = cmp->getOperand(0);
    const Value* rhs = cmp->getOperand(1);
    if (isa<ConstantInt>(lhs)) std::swap(lhs, rhs);
    auto* c = dyn_cast<ConstantInt>(rhs);
    if (!c || (c->getZExtValue() != 0 && c->getZExtValue() != 1)) return {};
    if (!maskedBit(lhs)) return {};
    bool inverted = (pred == CmpInst::ICMP_EQ) == (c->getZExtValue() == 0);
    return std::make_pair(lhs, inverted);
  }

  Operand materializeBool(const Value* v) {
    require(v->getType()->isIntegerTy(1), "expected i1 value");
    if (auto it = values.find(v); it != values.end()) return it->second;
    if (auto* c = dyn_cast<ConstantInt>(v)) return materialize(c->isOne() ? 1 : 0);
    if (optimize) {
      if (auto mb = matchMaskedBitCmp(v)) {
        auto bit = value(mb->first);
        if (!mb->second) return bit;
        auto d = fn.temp();
        fn.emit("XOR", {d, bit, materialize(1)});
        return d;
      }
      if (auto* cmp = dyn_cast<ICmpInst>(v)) {
        auto one = materialize(1);
        auto zero = materialize(0);
        auto bit = fn.temp();
        bool inv = emitIntegerCompare(cmp, true);
        fn.emit("SEL", {bit, inv ? zero : one, inv ? one : zero, 3});
        return bit;
      }
      if (auto* fc = dyn_cast<FCmpInst>(v); fc && fc->getOperand(0)->getType()->isFloatTy()) {
        auto pred = fc->getPredicate();
        bool invert = CmpInst::isUnordered(pred);
        if (invert) pred = CmpInst::getInversePredicate(pred);
        int cond = -1;
        switch (pred) {
          case CmpInst::FCMP_OEQ: cond = 0; break;
          case CmpInst::FCMP_OLT: cond = 2; break;
          case CmpInst::FCMP_OGT: cond = 3; break;
          case CmpInst::FCMP_OGE: cond = 4; break;
          case CmpInst::FCMP_OLE: cond = 5; break;
          default: break;
        }
        if (cond >= 0) {
          auto one = materialize(1);
          auto zero = materialize(0);
          auto x = value(fc->getOperand(0)), y = value(fc->getOperand(1));
          auto bit = fn.temp();
          fn.emit("CMP", {x, y, cond, 2});
          fn.emit("SEL", {bit, invert ? zero : one, invert ? one : zero, 3});
          return bit;
        }
      }
    }
    auto bit = fn.temp();
    auto done = nextLabel++;
    fn.emit("MOVI", {bit, 0});
    branchIf(v, false, done);
    fn.emit("MOVI", {bit, 1});
    fn.label(done);
    return bit;
  }

  // Statically bounded vector copies may use one masked VST. A guarded
  // SExt is non-negative only on the edge that proved its unsigned limit.
  std::optional<uint64_t> bound(const Value* v, const CallInst& call, unsigned depth = 0) {
    if (depth > 12) return {};
    if (auto* c = dyn_cast<ConstantInt>(v))
      return c->isNegative() ? std::nullopt : std::optional<uint64_t>(literal(c));
    if (v->getType()->isIntegerTy(64)) {
      // smin needs a signed nonnegative input, so only reuse unsigned
      // propagation when no possible value sets the sign bit.
      auto range = streamRange(v);
      if (range.max<=uint64_t(INT64_MAX)) return range.max;
      if (isa<FreezeInst>(v) || ub_analysis::op(v,llvm::Instruction::Sub)) {
        DominatorTree dt(*const_cast<Function*>(call.getFunction()));
        if (auto cap = ub_analysis::clippedSpan(v,call.getParent(),dt)) return cap;
      }
    }
    if (auto* ext = dyn_cast<SExtInst>(v); ext && ext->getSrcTy()->isIntegerTy(32)) {
      DominatorTree dom(*const_cast<Function*>(call.getFunction()));
      for (auto* user : ext->getOperand(0)->users()) {
        auto* cmp = dyn_cast<ICmpInst>(user);
        if (!cmp || cmp->getPredicate()!=CmpInst::ICMP_UGT || cmp->getOperand(0)!=ext->getOperand(0)) continue;
        auto* limit = dyn_cast<ConstantInt>(cmp->getOperand(1));
        if (!limit || limit->isNegative()) continue;
        for (auto* test : cmp->users()) {
          auto* br = dyn_cast<BranchInst>(test);
          if (!br || !br->isConditional() || br->getSuccessor(0)==br->getSuccessor(1)) continue;
          if (dom.dominates(BasicBlockEdge(br->getParent(),br->getSuccessor(1)),call.getParent()))
            return literal(limit);
        }
      }
    }
    if (auto* min = dyn_cast<CallInst>(v); min && min->getIntrinsicID() == Intrinsic::smin &&
        min->getType()->isIntegerTy(64)) {
      auto x = bound(min->getArgOperand(0),call,depth+1);
      auto y = bound(min->getArgOperand(1),call,depth+1);
      if (x && y) return std::min(*x,*y);
    }
    if (auto* add = dyn_cast<BinaryOperator>(v); add && add->getOpcode() == llvm::Instruction::Add &&
        add->getType()->isIntegerTy(64)) {
      auto x = bound(add->getOperand(0),call,depth+1);
      auto y = bound(add->getOperand(1),call,depth+1);
      if (x && y && *x <= uint64_t(INT64_MAX) - *y) return *x + *y;
    }
    if (!depth && v->getType()->isIntegerTy(64))
      return guardedMaximum(v,call,[](uint64_t n){return std::optional<uint64_t>(n);});
    return {};
  }

  std::pair<Bytes,std::vector<VFWord>> wrapper(const CallInst& call, const Function& callee) {
    std::vector<VFWord> args;
    if (streamABI(callee) == StreamABI::MaskedCopy) {
      require(call.arg_size() == 4 && isa<ConstantPointerNull>(call.getArgOperand(2)),
              "expected an eliminated empty DMA argument");
      auto* count = call.getArgOperand(0);
      auto upper = bound(count,call);
      require(upper && *upper <= ubCapacity/sizeof(float), "unproven DMA length for UB");
      if (isa<ConstantInt>(count)) args.emplace_back(uint32_t(literal(count)));
      else args.emplace_back(count);
      // A selected source or destination is safe only if every possible
      // pair has a valid footprint. Validate both arms before emitting PBs.
      auto bases = [&](unsigned idx) {
        auto* v=call.getArgOperand(idx);
        if (auto* sel=dyn_cast<SelectInst>(v))
          return std::vector<uint32_t>{ub(sel->getTrueValue()),ub(sel->getFalseValue())};
        return std::vector<uint32_t>{ub(v)};
      };
      auto src=bases(1), dst=bases(3);
      args.insert(args.end(),{src.front(),uint32_t(0),dst.front()});
      // A helper has one machine body for all its callers. Select the loop
      // uniformly, but prove the footprint separately at each call site.
      bool useLoop = *upper > 64;
      for (auto* user : callee.users()) {
        auto* other = dyn_cast<CallInst>(user);
        if (!other || other == &call || other->getCalledFunction() != &callee ||
            other->getFunction() != call.getFunction() || other->arg_size() != 4) continue;
        auto limit = bound(other->getArgOperand(0), *other);
        if (limit && *limit > 64) {
          useLoop = true;
          break;
        }
      }
      auto result=lowerWrapper(callee,args,unsigned(*upper),useLoop);
      for (auto a:src) for (auto b:dst) {
        if (a==src.front() && b==dst.front()) continue;
        args[1]=a;
        args[3]=b;
        auto alt=lowerWrapper(callee,args,unsigned(*upper),useLoop);
        require(alt.first==result.first && alt.second.size()==result.second.size(),
                "inconsistent selected copy");
      }
      if (src.size()>1) result.second.at(useLoop ? 0 : 1)=call.getArgOperand(1);
      if (dst.size()>1) result.second.at(useLoop ? 1 : 2)=call.getArgOperand(3);
      return result;
    } else {
      for (auto& a : call.args()) {
        uint64_t bits = a->getType()->isPointerTy() ? ub(a.get()) : literal(a.get());
        require(bits <= UINT32_MAX,"wrapper argument overflow");
        args.emplace_back(uint32_t(bits));
      }
    }
    return lowerWrapper(callee,args,0,false);
  }

  Operand packed(const VFWord& low, const VFWord& high, bool cache) {
    // Adjacent halves of an aligned i64 VF argument already occupy one X register.
    if (auto* src=std::get_if<const Value*>(&low); src && low==high && (*src)->getType()->isIntegerTy(64)) {
      // The call sequence may overwrite PB[0:1] after PUSH_PB.
      auto scratch=fn.temp();
      fn.emit("ADDI",{scratch,value(*src),0});
      return scratch;
    }
    auto* lo = std::get_if<uint32_t>(&low);
    auto* hi = std::get_if<uint32_t>(&high);
    if (lo && hi) return materialize(*lo | (uint64_t(*hi)<<32),cache);
    if (!lo && hi && hostTrips(streamMode) &&
        boundedStreamCount(std::get<const Value*>(low))) {
      auto range = streamRange(std::get<const Value*>(low));
      // A statically nonempty, single-vector body never reads S4.
      if (range.min && range.max<=64) return materialize(uint64_t(*hi)<<32,cache);
    }
    // A reconstructed UB offset is private and already zero extended.
    // It may be consumed in place while forming the parameter pair.
    bool privateLow = !lo && localChoices.count(std::get<const Value*>(low));
    auto d = privateLow ? value(std::get<const Value*>(low)) : fn.temp();
    if (lo) {
      fn.emit("MOVI",{d,*lo & 65535u});
      if (*lo >> 16 || (!shortLiterals && (*lo & 0x8000))) fn.emit("MOVK",{d,*lo >> 16,1});
      if (!shortLiterals && (*lo & 0x8000)) fn.emit("ZEROEXT",{d,d,2});
    } else if (hostTrips(streamMode) && boundedStreamCount(std::get<const Value*>(low))) {
      // The low PB word in the private stream holds the trip count.
      // n fits in 16 bits, hence the addition cannot wrap.
      fn.emit("ADDI",{d,value(std::get<const Value*>(low)),63});
      fn.emit("SHRI",{d,6,1});
    } else if (!privateLow) fn.emit("ZEROEXT",{d,value(std::get<const Value*>(low)),2});
    if (hi) {
      if (*hi & 65535u) fn.emit("MOVK",{d,*hi & 65535u,2});
      if (*hi >> 16) fn.emit("MOVK",{d,*hi >> 16,3});
    } else if (optimize) {
      fn.emit("INSERT",{d,value(std::get<const Value*>(high)),32,31});
    } else {
      auto* source = std::get<const Value*>(high);
      bool privateHigh = localChoices.count(source);
      auto r = privateHigh ? value(source) : fn.temp();
      if (!privateHigh) fn.emit("ADDI",{r,value(source),0});
      fn.emit("SHLI",{r,32});
      fn.emit("OR",{d,d,r});
    }
    return d;
  }

  struct UBChoice { const Value* phase; uint32_t first, second; };

  // General pointer expressions are only consumed by the VF path checker.
  // Keep DMA and scalar address validation independent of this extension.
  static bool checkedUBUsers(const SelectInst& choice) {
    SmallVector<const SelectInst*,8> todo{&choice};
    SmallPtrSet<const SelectInst*,8> seen;
    while (!todo.empty()) {
      auto* current=todo.pop_back_val();
      if (!seen.insert(current).second) continue;
      if (current->use_empty()) return false;
      for (auto* user : current->users()) {
        if (auto* next=dyn_cast<SelectInst>(user)) {
          todo.push_back(next);
          continue;
        }
        auto* call=dyn_cast<CallInst>(user);
        if (!call || (call->getCallingConv()!=999 &&
            (!call->getCalledFunction() ||
             call->getCalledFunction()->getName()!="llvm.hivm.MOV.UB.TO.UB.v310"))) return false;
      }
    }
    return true;
  }

  static UBChoice ubChoice(const Value* ptr) {
    auto* phi = dyn_cast<PHINode>(ptr);
    require(phi && phi->getNumIncomingValues()==2 &&
            phi->getIncomingBlock(0)!=phi->getIncomingBlock(1), "expected two UB predecessors");
    // PHIs in one block can list the same predecessors in opposite order.
    unsigned first = phi->getIncomingBlock(0)==*pred_begin(phi->getParent()) ? 0 : 1;
    return {phi->getParent(),ub(phi->getIncomingValue(first)),ub(phi->getIncomingValue(1-first))};
  }

  std::pair<Bytes,std::vector<VFWord>> vectorBody(const CallInst& call, const Function& callee) {
    auto kind = streamABI(callee);
    if (kind == StreamABI::TileCopy) return lowerTileCopy(call);
    if (kind == StreamABI::MaskedCopy || kind == StreamABI::IndexedReduction)
      return wrapper(call,callee);
    if (callee.size()>1 && call.arg_size()==3 && call.getArgOperand(2)->getType()->isIntegerTy(32)) {
      require(!call.hasOperandBundles() && call.getFunctionType()==callee.getFunctionType(),
              "invalid dynamic stream call");
      if (standaloneStream) return *standaloneStream;
      try {
        return lowerDynamicCopy(callee,ub(call.getArgOperand(0)),ub(call.getArgOperand(1)),
                                call.getArgOperand(2));
      } catch (const std::invalid_argument&) {
        if (!ascendc) throw;
      }
    }
    // Enumerate the independent predicates of nested selects and PHIs.
    // A PHI phase denotes its incoming edge, irrespective of operand order.
    // Split only on predicates actually reached. A chain selecting N
    // addresses needs N leaves, not a truth table of 2^(N-1) entries.
    // Reuse the same decision for every occurrence in the argument tuple.
    using Decisions = std::map<const Value*,bool>;
    std::vector<Decisions> work(1);
    std::vector<std::vector<VFWord>> paths;
    unsigned leaves = 1;
    while (!work.empty()) {
      Decisions choices=std::move(work.back());
      work.pop_back();
      auto second = [&](const Value* key) {
        auto [pos,inserted]=choices.emplace(key,false);
        if (inserted) {
          // Bound analysis cost for unrelated selectors. Never accept a
          // partial proof if the Cartesian product exceeds the budget.
          require(++leaves<=256,"too many independent UB paths");
          work.push_back(choices);
          work.back().at(key)=true;
        }
        return pos->second;
      };
      std::vector<VFWord> args;
      for (auto& a : call.args()) {
        const Value* v=a.get();
        if (!v->getType()->isPointerTy()) {
          args.emplace_back(v);
          continue;
        }
        while (auto* sel=dyn_cast<SelectInst>(v))
          v=second(sel->getCondition()) ? sel->getFalseValue() : sel->getTrueValue();
        if (isa<PHINode>(v)) {
          if (ascendc) {
            args.emplace_back(v);
          } else {
            auto c=ubChoice(v);
            args.emplace_back(second(c.phase) ? c.second : c.first);
          }
        } else if (ascendc && !isa<Constant>(v)) {
          args.emplace_back(v);
        } else args.emplace_back(ub(v));
      }
      if (std::find(paths.begin(),paths.end(),args)==paths.end()) paths.push_back(std::move(args));
    }
    bool condition=paths.size()>1;
    auto& even=paths.front();
    std::unique_ptr<Function> flat;
    auto cfgArgs = [&]() {
      std::vector<VFWord> mixed = even;
      if (condition) {
        for (unsigned i = 0; i < mixed.size() && i < call.arg_size(); ++i) {
          bool varies = false;
          for (size_t p = 1; p < paths.size(); ++p)
            if (paths[p][i] != even[i]) { varies = true; break; }
          if (varies) mixed[i] = call.getArgOperand(i);
        }
      }
      return mixed;
    };
    if (callee.size() > 1) {
      if (!condition && std::all_of(even.begin(),even.end(),[](const auto& v) {
            return std::holds_alternative<uint32_t>(v);
          })) {
        std::vector<uint32_t> args;
        for (auto& a : even) args.push_back(std::get<uint32_t>(a));
        try {
          auto [data,params] = lowerVector(callee,args);
          return {data,std::vector<VFWord>(params.begin(),params.end())};
        } catch (const std::invalid_argument&) {
          // The specialized 1-argument fill checker owns its layout rules
          // for 4/6-block top-tested pge/vci fill loops; let other 1-arg
          // static VFs (e.g. rotated 3-block Ascend C loops) fall through
          // to flattenVF + selectBody.
          auto* first = dyn_cast<CallInst>(&callee.front().front());
          bool isFillTemplate = args.size()==1 && (callee.size()==4 || callee.size()==6) &&
              first && first->getCalledFunction() &&
              (first->getCalledFunction()->getName().starts_with("llvm.hivm.pge.") ||
               first->getCalledFunction()->getName() == "llvm.hivm.vci.v64i32");
          if (isFillTemplate) throw;
        }
      }
      const auto* firstOp = dyn_cast<CallInst>(&callee.front().front());
      if (paths.size()==2 && even.size() == 1 && callee.front().size() == 3 &&
          firstOp && firstOp->getCalledFunction() &&
          firstOp->getCalledFunction()->getName() == "llvm.hivm.pge.b8" &&
          (callee.size() == 4 || callee.size() == 6)) {
        // Both bases must pass the fill span check. The final PB word
        // carries the selected address, so the VF loop stays compact.
        auto [data,params] = lowerVector(callee,{std::get<uint32_t>(even[0])},true);
        auto alt = lowerVector(callee,{std::get<uint32_t>(paths[1][0])},true);
        require(data == alt.first && params.size() == alt.second.size() && !params.empty(),
                "incompatible selected fill");
        std::vector<VFWord> words(params.begin(),params.end());
        words.back() = call.getArgOperand(0);
        return {data,words};
      }
      try {
        flat=flattenVF(callee, &call, vfOptions.flattenLimit);
      } catch (const std::invalid_argument& e) {
        if (ascendc && std::string(e.what()).find("dynamic or excessive VF loop") != std::string::npos)
          return lowerVectorCFG(callee, cfgArgs(), &call, vfOptions);
        throw;
      }
    }
    auto selectPaths=[&](const Function& body, VFOptions options)->StreamBody {
      // Prefer one parameter block for short alternating calls. Extra words
      // lengthen live ranges across both arms of a double-buffered loop.
      bool multiPB = optimize && (!condition || even.size()>7);
      // SSA literals also consume slots. Retry if even a short signature
      // exceeds one block, retaining the identical ABI on every address path.
      StreamBody result;
      try {
        result = lowerVectorSSAMixed(body,even,condition,multiPB,options);
      } catch (const ParameterBlockOverflow&) {
        if (!optimize || multiPB) throw;
        multiPB = true;
        result = lowerVectorSSAMixed(body,even,condition,true,options);
      }
      if (!condition) return result;
      // Every variant must have identical code. A varying parameter word
      // must match one whole caller address across *all* variants, so an
      // incidental equality on one edge cannot merge unrelated arguments.
      std::vector<std::vector<VFWord>> payloads{result.second};
      for (size_t i=1;i<paths.size();++i) {
        auto path=lowerVectorSSAMixed(body,paths[i],true,multiPB,options);
        require(path.first==result.first && path.second.size()==result.second.size(),
                "incompatible VF code for selected addresses");
        payloads.push_back(std::move(path.second));
      }
      for (size_t k=0;k<result.second.size();++k) {
        if (llvm::all_of(payloads,[&](const auto& pb){return pb[k]==result.second[k];})) continue;
        unsigned arg=0;
        for (;arg<call.arg_size();++arg) {
          if (!call.getArgOperand(arg)->getType()->isPointerTy()) continue;
          size_t i=0;
          while (i<paths.size() && paths[i][arg]==payloads[i][k]) ++i;
          if (i==paths.size()) break;
        }
        require(arg<call.arg_size(),"selected VF slot is not a base address");
        result.second[k]=call.getArgOperand(arg);
      }
      return result;
    };
    auto selectBody=[&](const Function& body)->StreamBody {
      if (!condition || (!vfOptions.forwardReloads && !vfOptions.reuseWidened && !vfOptions.foldStreams)) return selectPaths(body,vfOptions);
      try {
        return selectPaths(body,vfOptions);
      } catch (const std::invalid_argument&) {
        // A selected UB base can alias a prior store on only one path.
        // Both paths must use one common VF and one common PB layout.
        auto fallback = vfOptions;
        fallback.forwardReloads = false;
        fallback.reuseWidened = false;
        fallback.foldStreams = false;
        return selectPaths(body,fallback);
      }
    };
    if (optimize && flat && pipelinePlainVF(callee,flat->front())) {
      try {
        return selectBody(*flat);
      } catch (const std::invalid_argument&) {
        // Longer vector live ranges or a different PB layout can make the
        // reordered trace unencodable. Retry the unmodified SSA order.
        flat=flattenVF(callee, &call, vfOptions.flattenLimit);
      }
    }
    try {
      return selectBody(flat ? *flat : callee);
    } catch (const std::invalid_argument& e) {
      if (ascendc) {
        std::string msg = e.what();
        if (msg.find("expected static UB pointer") != std::string::npos ||
            msg.find("unsupported instruction") != std::string::npos ||
            msg.find("incompatible mask") != std::string::npos ||
            msg.find("store reads inactive lanes") != std::string::npos ||
            msg.find("unordered overlap after store") != std::string::npos ||
            msg.find("unbounded register gather index") != std::string::npos ||
            msg.find("PUSH_PB exceeds") != std::string::npos ||
            msg.find("vector register exhaustion") != std::string::npos)
          return lowerVectorCFG(callee, cfgArgs(), &call, vfOptions);
      }
      throw;
    }
  }

  // Byte offsets are unsigned and bounded by an explicit mask. Validate
  // the entire accessible range at the use site, including DMA row strides.
  void checkUBIndex(const GetElementPtrInst& gep, unsigned alignment, uint64_t extent) {
    if (proveUBIndex(gep,alignment,extent)) return;
    auto* index = dyn_cast<BinaryOperator>(gep.getOperand(1));
    require(gep.getNumIndices()==1 && gep.getSourceElementType()->isIntegerTy(8) &&
            index && index->getType()->isIntegerTy(64) &&
            index->getOpcode()==llvm::Instruction::And, "expected masked i64 UB byte offset at " + gep.getName().str());
    auto base = ub(gep.getPointerOperand());
    auto mask = literal(index->getOperand(1));
    require((base | mask) % alignment == 0 && mask < ubCapacity &&
            base + mask + extent <= ubCapacity, "unaligned or out-of-range indexed UB access");
  }

  Operand ubOperand(const Value* arg, const CallInst* dma=nullptr) {
    if (auto* gep = dyn_cast<GetElementPtrInst>(arg)) {
      if (ascendc && values.count(arg)) return values.at(arg);
      require(dma, "indexed UB requires DMA descriptor");
      if (proveUBDma(*gep,*dma)) return values.at(arg);
      auto desc = literal(dma->getArgOperand(2));
      auto rows = (desc >> 4) & 0xfff;
      auto bytes = (desc >> 25) & 0xffffffffULL;
      auto stride = literal(dma->getArgOperand(3)) >> 40;
      require(rows && bytes && !(bytes % 32 || stride % 32), "invalid indexed UB DMA");
      checkUBIndex(*gep,32,(rows-1)*stride+bytes);
      return values.at(arg);
    }
    if (isa<SelectInst,PHINode>(arg) || (ascendc && values.count(arg))) return value(arg);
    return materialize(ub(arg));
  }

  static bool maskedBit(const Value* v) {
    auto* op = dyn_cast<BinaryOperator>(v);
    return op && op->getOpcode() == llvm::Instruction::And &&
           isa<ConstantInt>(op->getOperand(1)) && literal(op->getOperand(1)) == 1;
  }

  // Compute the lower endpoint of the two possible IDs. The phase is a
  // single bit, so xor toggles the low bit regardless of the base parity.
  // Keep the original SSA value for emission and for pairing WAIT with SET.
  static std::optional<unsigned> alternatingBase(const Value* id, unsigned limit) {
    if (!id->getType()->isIntegerTy(64) || limit < 2) return {};
    if (maskedBit(id)) return 0;
    auto* op = dyn_cast<BinaryOperator>(id);
    if (!op) return {};
    bool left = isa<ConstantInt>(op->getOperand(0));
    auto* c = dyn_cast<ConstantInt>(op->getOperand(left ? 0 : 1));
    if (!c || !maskedBit(op->getOperand(left ? 1 : 0)) || c->getZExtValue() >= limit) return {};
    unsigned n = c->getZExtValue();
    switch (op->getOpcode()) {
      case llvm::Instruction::Sub:
        if (!left || !n) return {};
        return n-1;
      case llvm::Instruction::Xor: n &= ~1u; break;
      case llvm::Instruction::Or:
        if (n & 1) return {}; // Both phases would select the same ID.
        break;
      case llvm::Instruction::Add: break;
      default: return {};
    }
    if (n+1 >= limit) return {};
    return n;
  }

  static bool boundedIntraId(const Value* id, unsigned limit) {
    if (auto* c = dyn_cast<ConstantInt>(id)) return c->getZExtValue() < limit;
    return alternatingBase(id,limit).has_value();
  }

  // The scalar address operand is measured in bytes. A non-wrapping
  // product by a multiple of 32 proves alignment for every active slot.
  static std::optional<uint64_t> scaledL1Offset(const Value* index) {
    auto* mul=dyn_cast<BinaryOperator>(index);
    if (!mul || mul->getOpcode()!=llvm::Instruction::Mul ||
        !mul->getType()->isIntegerTy(64)) return {};
    const Value* variable = mul->getOperand(0);
    const auto* step = dyn_cast<ConstantInt>(mul->getOperand(1));
    if (!step) {
      step = dyn_cast<ConstantInt>(variable);
      variable = mul->getOperand(1);
    }
    if (!step || !step->getZExtValue() || step->getZExtValue()%32) return {};
    uint64_t stride=step->getZExtValue();
    uint64_t max = streamRange(variable).max;
    if (max>(512*1024)/stride) return {};
    return max*stride;
  }

  void selectAddress(const SelectInst& choice) {
    auto* cmp = dyn_cast<ICmpInst>(choice.getCondition());
    require(cmp && cmp->getPredicate() == CmpInst::ICMP_EQ &&
            maskedBit(cmp->getOperand(0)) && literal(cmp->getOperand(1)) == 0,
            "expected local pointer selected by a phase bit");
    auto offset = [&](const Value* arm) -> uint32_t {
      unsigned space = arm->getType()->getPointerAddressSpace();
      if (cube && space==5) {
        auto n = literal(arm);
        require(n < 256*1024 && n%512==0, "invalid selected L0C offset");
        return n;
      }
      if (cube && (space==3 || space==4)) {
        auto n = literal(arm);
        require(n < 64*1024 && n%32==0, "invalid selected L0 operand offset");
        return n;
      }
      if (space!=2)
        return ub(arm);
      auto n = literal(arm);
      require(n < 512*1024 && n%32==0, "invalid selected L1 offset");
      return n;
    };
    auto base = offset(choice.getTrueValue());
    int64_t delta = int64_t(offset(choice.getFalseValue())) - base;
    // Several double-buffered UB addresses can otherwise remain live
    // through unrelated scalar gather loops in the same tile. Their
    // checked constant arms depend only on one immutable phase bit.
    if (reloadScalars && rematerialize && !cube &&
        choice.getType()->getPointerAddressSpace()==6) {
      localChoices.emplace(&choice,LocalChoice{cmp->getOperand(0),delta,base});
      return;
    }
    auto bit = value(cmp->getOperand(0));
    auto result = fn.temp();
    if (delta >= -2048 && delta < 2048) fn.emit("MULI",{result,bit,delta});
    else if (optimize && immediateMul && delta > 0 && (uint64_t(delta) & (uint64_t(delta) - 1)) == 0) {
      fn.emit("ADDI",{result,bit,0});
      fn.emit("SHLI",{result,int64_t(__builtin_ctzll(uint64_t(delta))),3});
    }
    else fn.emit("MUL",{result,bit,materialize(delta)});
    if (base > 4095) fn.emit("ADD",{result,result,materialize(base)});
    else if (base) fn.emit("ADDI",{result,result,base});
    values.emplace(&choice,result);
  }

  // CANN allocates consecutive pairs of IDs within [0,7] for
  // independent double buffers on the same pair of pipelines.
  static bool alternatingSelect(const SelectInst* choice) {
    if (!choice || !choice->getType()->isIntegerTy(64) ||
        !isa<TruncInst>(choice->getCondition())) return false;
    auto* low=dyn_cast<ConstantInt>(choice->getTrueValue());
    auto* high=dyn_cast<ConstantInt>(choice->getFalseValue());
    return low && high && low->getZExtValue()<7 &&
           high->getZExtValue()==low->getZExtValue()+1;
  }

  void registerFlag(int64_t a, int64_t b, const Value* id, bool set) {
    if (cube) {
      require(a != 1 && b != 1, "invalid Cube event");
      auto r = value(id);
      fn.emit(set ? "SET_FLAG" : "WAIT_FLAG", {a, b, r});
      return;
    }
    if (ascendc) {
      auto r = value(id);
      if (set && a == 1) fn.emit("SET_FLAG_V",{b,r});
      else if (!set && b == 1) fn.emit("WAIT_FLAG_V",{a,r});
      else fn.emit(set ? "SET_FLAG" : "WAIT_FLAG",{a,b,r});
      return;
    }
    auto* sel=dyn_cast<SelectInst>(id);
    auto base = alternatingBase(id,8);
    if (alternatingSelect(sel)) base = literal(sel->getTrueValue());
    require(base.has_value(),"expected an alternating event ID");
    int64_t first = *base;
    Pipe pipe{a,b,first};
    if (!set) {
      require(events.erase({a,b,first}) && events.erase({a,b,first+1}) &&
              pending.emplace(pipe,id).second, "unmatched dynamic wait");
    } else {
      require(pending.count(pipe) && pending.at(pipe) == id &&
              events.insert({a,b,first}).second && events.insert({a,b,first+1}).second,
              "dynamic set must restore the same event");
      pending.erase(pipe);
    }
    auto r = value(id);
    if (set && a == 1) fn.emit("SET_FLAG_V",{b,r});
    else if (!set && b == 1) fn.emit("WAIT_FLAG_V",{a,r});
    else fn.emit(set ? "SET_FLAG" : "WAIT_FLAG",{a,b,r});
  }

  const CallInst* fusedNext = nullptr;

  std::optional<StreamBody> adjacentStreams(const CallInst& call, const Function& callee) {
    auto* next = dyn_cast_or_null<CallInst>(call.getNextNode());
    if (!optimize || !mergeStreams || !next || !callee.hasOneUse()) return {};
    auto* other = next->getCalledFunction();
    if (!other || !other->hasInternalLinkage() || other->isDeclaration() ||
        other->getCallingConv()!=999 || next->getCallingConv()!=999 ||
        !next->getType()->isVoidTy() || other->isVarArg()) return {};
    std::vector<VFWord> a,b;
    for (auto* c : {&call,next}) {
      if (c->arg_size()!=2 || c->hasOperandBundles() ||
          c->getFunctionType()!=c->getCalledFunction()->getFunctionType()) return {};
      for (auto& arg : c->args()) {
        if (!arg->getType()->isPointerTy() || arg->getType()->getPointerAddressSpace()!=6 ||
            !isa<Constant>(arg.get())) return {};
        (c==&call ? a : b).emplace_back(ub(arg.get()));
      }
    }
    auto joined = joinStreams(callee,a,*other,b);
    if (joined) fusedNext = next;
    return joined;
  }

  void vectorCall(const CallInst& call, const Function& callee) {
    require((callee.hasLocalLinkage() || (ascendc && !callee.isDeclaration())) &&
            callee.getCallingConv() == 999 &&
            call.getCallingConv() == 999 && call.getType()->isVoidTy(), "invalid VF ABI");
    if (&call==fusedNext) {
      fusedNext = nullptr;
      return;
    }
    auto fused = adjacentStreams(call,callee);
    auto [code, slots] = fused ? std::move(*fused) : vectorBody(call,callee);
    if (optimize) {
      if (vfOptions.scheduleBlocks) scheduleVectorBlocks(code);
      else scheduleVector(code);
    }
    require(!slots.empty() && slots.size() <= 20 && !code.empty() && !(code.size() % 4),
            "invalid VF or PUSH_PB layout");
    // Different UB bases can change literal sharing and therefore the PB
    // slots referenced by a VF. Keep the matching code for each call site.
    const std::string base = callee.getName().str();
    std::string name = base;
    size_t index = 0;
    for (; index < fn.helpers.size(); ++index) {
      const auto& h = fn.helpers[index];
      if (h.second == code && (optimize || h.first == name)) break;
      if (h.first == name) {
        unsigned suffix = 1;
        do {
          name = base + ".spec." + std::to_string(suffix++);
        } while (callee.getParent()->getNamedValue(name) ||
                 std::any_of(fn.helpers.begin(),fn.helpers.end(),
                             [&](const auto& old){return old.first == name;}));
      }
    }
    if (index == fn.helpers.size()) fn.helpers.emplace_back(name,code);
    size_t packStart = fn.body.size();
    slots.insert(slots.begin(), uint32_t((2u << slots.size()) - 2));
    if (slots.size() % 2) slots.push_back(uint32_t(0));
    std::vector<Operand> pb;
    for (size_t base = 0; base < slots.size(); base += 8) {
      pb.clear();
      size_t end = std::min(base+8,slots.size());
      for (size_t i=base; i<end; i+=2) {
        // Packed words survive until PUSH_PB. The scratch registers for
        // their UB offsets die once the corresponding word is complete.
        if (rematerialize && i!=base) ++fn.group;
        pb.push_back(packed(slots[i],slots[i+1],i>=base+(shortCalls && reuseSecondPair ? 2 : 4) && slots.size()<=8));
      }
      auto args = pb;
      args.resize(4, args.back());
      // For the isolated loop the PB depends only on kernel arguments.
      // Prepare it while MTE2 is active, without moving PUSH_PB or the VF.
      if (standaloneStream && base==0 && packStart && slots.size()==4 &&
          std::holds_alternative<const Value*>(slots[2]) &&
          fn.body[packStart-1].opcode=="WAIT_FLAGI_V")
        std::rotate(fn.body.begin()+packStart-1,fn.body.begin()+packStart,fn.body.end());
      fn.emit("PUSH_PB",args);
      // Each completed push has consumed its words. When rebuilding
      // parameters under pressure, start a new group for the next push.
      if (reloadScalars && end<slots.size()) ++fn.group;
    }
    auto pc = pb[0];
    bool single = pb.size() == 1;
    auto offset = shortCalls ? pc : single ? materialize(0, false) : pb[1];
    fn.emit("MOV_SPR2X", {pc, 0}, int(index));
    if (shortCalls) {
      fn.emit("ADDI", {pc, pc, 0});
      fn.emit("VF", {pc, int64_t(code.size()/4)});
      return;
    }
    fn.emit("MOVI", {offset, 0});
    if (!optimize) { fn.emit("NOP"); fn.emit("NOP"); }
    fn.emit("SHLI", {offset, 2});
    fn.emit("ADD", {offset, offset, pc});
    fn.emit("VF", {offset, int64_t(code.size()/4)});
  }

  Operand constantTable(const GlobalVariable& g, const CallInst& call) {
    require(g.hasPrivateLinkage() && g.isConstant() && g.hasInitializer() &&
            g.getAddressSpace()==1 && g.getAlign().valueOrOne().value()<=32,
            "expected private GM constant with alignment <= 32");
    auto* data = dyn_cast<ConstantDataArray>(g.getInitializer());
    require(data && data->getElementType()->isIntegerTy(32),
            "expected dense i32 constant array");
    uint64_t bytes = uint64_t(data->getNumElements())*4;
    require(bytes && bytes<=4096 && bytes%32==0 &&
            literal(call.getArgOperand(2))==(0x400000000000010ULL | (bytes<<25)) &&
            literal(call.getArgOperand(3))==(bytes | (bytes<<40)) &&
            ub(call.getArgOperand(0))%32==0 && ub(call.getArgOperand(0))+bytes<=ubCapacity,
            "constant array requires one exact contiguous DMA");
    Bytes table;
    for (unsigned i=0;i<data->getNumElements();++i) {
      auto word = data->getElementAsInteger(i);
      for (unsigned k=0;k<4;++k) table.push_back(uint8_t(word>>(8*k)));
    }
    require(fn.pool.empty() || fn.pool==table, "multiple different constant tables");
    fn.pool = std::move(table);
    auto dst = fn.temp();
    fn.emit("PC_TABLE",{dst});
    return dst;
  }

  // The row loop tests equality after incrementing. A zero trip count
  // would wrap the induction variable, so a clamp alone is insufficient.
  static uint64_t rowLimit(const Value* count, const BasicBlock* pre) {
    if (isa<ConstantInt>(count)) return literal(count);
    auto* hi = dyn_cast<CallInst>(count);
    require(hi && hi->getIntrinsicID()==Intrinsic::smin,
            "expected a bounded L1 row count");
    uint64_t limit = literal(hi->getArgOperand(1));
    auto* ext = dyn_cast<ZExtInst>(hi->getArgOperand(0));
    auto* lo = ext ? dyn_cast<CallInst>(ext->getOperand(0)) : nullptr;
    require(limit && limit<=INT64_MAX && lo && lo->getIntrinsicID()==Intrinsic::smax &&
            literal(lo->getArgOperand(1))==0, "invalid L1 row clamp");
    auto* pred = pre->getSinglePredecessor();
    auto* br = pred ? dyn_cast<BranchInst>(pred->getTerminator()) : nullptr;
    auto* cmp = br && br->isConditional() ? dyn_cast<ICmpInst>(br->getCondition()) : nullptr;
    require(cmp && br->getSuccessor(1)==pre && br->getSuccessor(0)!=pre &&
            cmp->getPredicate()==CmpInst::ICMP_SLT &&
            cmp->getOperand(0)==lo->getArgOperand(0) && literal(cmp->getOperand(1))==1,
            "expected positive L1 row count on entry");
    return limit;
  }

  // Each NZ column block holds one 32-byte fragment per row.
  // A partial final block still consumes a full fragment.
  // Prove the full destination footprint before lowering the byte address.
  static void checkL1Row(const GetElementPtrInst& gep) {
    using I = llvm::Instruction;
    auto* body = gep.getParent();
    require(gep.getNumIndices()==1 && gep.getSourceElementType()->isIntegerTy(8) &&
            gep.hasOneUse(), "expected a single-use L1 byte offset");
    auto* move = dyn_cast<CallInst>(*gep.user_begin());
    require(move && move->getParent()==body && move->getCalledFunction(), "expected an L1 row copy");
    auto format = cubeOp(move->getCalledFunction()->getName());
    bool byte = format==CubeOp::ND2NZ8;
    require((byte || format==CubeOp::ND2NZ16) &&
            move->arg_size()==4 && move->getArgOperand(0)==&gep &&
            literal(move->getArgOperand(2))==(uint64_t(1)<<48) &&
            ((isa<ConstantInt>(move->getArgOperand(3)) && literal(move->getArgOperand(3))>0 &&
              literal(move->getArgOperand(3))<=65535) ||
             clippedRow(move->getArgOperand(3))), "expected a bounded single-row L1 ND2NZ destination");
    auto* shift = dyn_cast<BinaryOperator>(gep.getOperand(1));
    require(shift && shift->getOpcode()==I::Shl && shift->getType()->isIntegerTy(64) &&
            literal(shift->getOperand(1))==5, "expected an L1 row stride of 32 bytes");
    auto* row = dyn_cast<PHINode>(shift->getOperand(0));
    require(row && row->getParent()==body && row->getNumIncomingValues()==2 &&
            row->getBasicBlockIndex(body)>=0, "expected an L1 row induction variable");
    unsigned start = 1 - row->getBasicBlockIndex(body);
    auto* pre = row->getIncomingBlock(start);
    auto* inc = dyn_cast<BinaryOperator>(row->getIncomingValue(1-start));
    require(pre!=body && literal(row->getIncomingValue(start))==0 &&
            inc && inc->getParent()==body && inc->getOpcode()==I::Add &&
            inc->getOperand(0)==row && literal(inc->getOperand(1))==1,
            "expected a zero-based L1 row loop with unit step");
    auto* br = dyn_cast<BranchInst>(body->getTerminator());
    require(br && br->isConditional() && br->getSuccessor(1)==body &&
            br->getSuccessor(0)!=body, "invalid L1 row loop backedge");
    auto* exit = dyn_cast<ICmpInst>(br->getCondition());
    require(exit && exit->getPredicate()==CmpInst::ICMP_EQ && exit->getOperand(0)==inc,
            "expected L1 row equality test");
    uint64_t rows = rowLimit(exit->getOperand(1),pre);
    auto* count = dyn_cast<ConstantInt>(move->getArgOperand(3));
    uint64_t elements = count ? count->getZExtValue() : 32; // clippedRow upper bound
    uint64_t stride = ((elements*(byte ? 1 : 2)+31)/32)*32;
    auto checkBase = [&](const Value* ptr) {
      constexpr uint64_t capacity = 512*1024;
      uint64_t base = literal(ptr);
      require(base%32==0 && base<capacity && rows && rows<=(capacity-base)/stride,
              "unaligned or out-of-range L1 ND2NZ tile");
    };
    if (auto* choice = dyn_cast<SelectInst>(gep.getPointerOperand())) {
      checkBase(choice->getTrueValue());
      checkBase(choice->getFalseValue());
    } else checkBase(gep.getPointerOperand());
    auto* setup = dyn_cast_or_null<CallInst>(move->getPrevNonDebugInstruction());
    require(setup && setup->getCalledFunction() &&
            setup->getCalledFunction()->getName()=="llvm.hivm.SET.MTE2.NZ.PARA" &&
            setup->arg_size()==1, "expected NZ parameter setup before row copy");
    auto* config = setup->getArgOperand(0);
    if (byte && elements<=32 && !isa<ConstantInt>(config)) {
      // One b8 block per row. The template selects stride 1 on partial
      // blocks and the number of rows on a full block.
      auto* pack = dyn_cast<BinaryOperator>(config);
      require(pack && pack->getOpcode()==I::Or && literal(pack->getOperand(1))==1,
              "invalid INT8 NZ row parameters");
      auto* stride = dyn_cast<SelectInst>(pack->getOperand(0));
      auto* width = move->getArgOperand(3);
      if (auto* mask = dyn_cast<BinaryOperator>(width); mask && mask->getOpcode()==I::And)
        width = mask->getOperand(0);
      auto* cmp = stride ? dyn_cast<ICmpInst>(stride->getCondition()) : nullptr;
      require(cmp && cmp->getPredicate()==CmpInst::ICMP_SLT && cmp->getOperand(0)==width &&
              literal(cmp->getOperand(1))==32 && literal(stride->getTrueValue())==(uint64_t(1)<<32) &&
              literal(stride->getFalseValue())==(rows<<32), "invalid INT8 NZ row stride");
      return;
    }
    require(literal(config)==((rows<<32)|1),
            "L1 ND2NZ block stride does not match row count");
  }

  void select(const CallInst& call) {
    auto* callee = call.getCalledFunction();
    require(callee && !callee->isVarArg(), "unsupported indirect or variadic call");
    if (!callee->isDeclaration()) {
      require(!cube, "vector call in Cube kernel");
      return vectorCall(call, *callee);
    }
    auto name = callee->getName();
    auto iid = callee->getIntrinsicID();
    if (iid == Intrinsic::lifetime_start || iid == Intrinsic::lifetime_end ||
        iid == Intrinsic::assume || iid == Intrinsic::experimental_noalias_scope_decl ||
        iid == Intrinsic::dbg_value || iid == Intrinsic::dbg_declare ||
        iid == Intrinsic::dbg_assign)
      return;
    if (iid == Intrinsic::annotation || iid == Intrinsic::ptr_annotation) {
      values.emplace(&call, value(call.getArgOperand(0)));
      return;
    }
    if (iid == Intrinsic::ctlz || iid == Intrinsic::cttz) {
      // Both zero-is-poison settings permit a defined width result at zero.
      auto src = extend(call.getArgOperand(0), false);
      bool narrow = call.getType()->isIntegerTy(32);
      auto dst = fn.temp();
      if (callee->getIntrinsicID() == Intrinsic::ctlz) {
        auto count = narrow ? fn.temp() : dst;
        fn.emit("CLZ", {count, src});
        if (narrow) fn.emit("SUBI", {dst, count, 32});
      } else {
        // ~x & (x-1) sets just the trailing zero bits. Both inputs to
        // AND are independent. At zero, truncate the all-ones mask to
        // the original width before counting its bits.
        auto inv = fn.temp(), prev = fn.temp(), mask = fn.temp();
        fn.emit("NOT", {inv, src, 3});
        fn.emit("SUBI", {prev, src, 1});
        fn.emit("AND", {mask, inv, prev});
        if (narrow) {
          auto low = fn.temp();
          fn.emit("ZEROEXT", {low, mask, 2});
          mask = low;
        }
        fn.emit("SBCNT1", {dst, mask});
      }
      values.emplace(&call,dst);
      return;
    }
    if (callee->getIntrinsicID() == Intrinsic::ctpop) {
      // SBCNT1 counts all 64 bits. Discard high garbage from i32 arithmetic.
      auto src = extend(call.getArgOperand(0), false);
      auto dst = fn.temp();
      fn.emit("SBCNT1", {dst,src});
      values.emplace(&call,dst);
      return;
    }
    if ((iid == Intrinsic::fshl || iid == Intrinsic::fshr) && call.arg_size() == 3 &&
        (call.getType()->isIntegerTy(32) || call.getType()->isIntegerTy(64))) {
      bool isRight = (iid == Intrinsic::fshr);
      bool w32 = call.getType()->isIntegerTy(32);
      uint64_t bits = w32 ? 32 : 64;
      auto a = value(call.getArgOperand(0));
      auto b = value(call.getArgOperand(1));
      auto* cshift = dyn_cast<ConstantInt>(call.getArgOperand(2));
      auto dst = fn.temp();
      if (cshift) {
        uint64_t s = cshift->getZExtValue() % bits;
        if (s == 0) {
          Operand src = isRight ? b : a;
          if (w32) fn.emit("ZEROEXT", {dst, src, 2});
          else fn.emit("ADDI", {dst, src, 0});
        } else {
          uint64_t lsh = isRight ? (bits - s) : s;
          uint64_t rsh = isRight ? s : (bits - s);
          auto hi = fn.temp(), lo = fn.temp();
          fn.emit("ADDI", {hi, a, 0});
          fn.emit("SHLI", {hi, int64_t(lsh), 3});
          if (w32) fn.emit("ZEROEXT", {lo, b, 2});
          else fn.emit("ADDI", {lo, b, 0});
          fn.emit("SHRI", {lo, int64_t(rsh), 1});
          fn.emit("OR", {dst, hi, lo});
          if (w32) fn.emit("ZEROEXT", {dst, dst, 2});
        }
      } else {
        auto s = fn.temp(), inv = fn.temp(), hi = fn.temp(), lo = fn.temp(), comb = fn.temp();
        fn.emit("AND", {s, value(call.getArgOperand(2)), materialize(bits - 1)});
        fn.emit("SUB", {inv, materialize(bits), s});
        fn.emit("ADDI", {hi, a, 0});
        fn.emit("SHL", {hi, isRight ? inv : s, 3});
        if (w32) fn.emit("ZEROEXT", {lo, b, 2});
        else fn.emit("ADDI", {lo, b, 0});
        fn.emit("SHR", {lo, isRight ? s : inv, 1});
        fn.emit("OR", {comb, hi, lo});
        Operand zeroRes = isRight ? b : a;
        if (w32) {
          fn.emit("ZEROEXT", {comb, comb, 2});
          auto zext = fn.temp();
          fn.emit("ZEROEXT", {zext, zeroRes, 2});
          zeroRes = zext;
        }
        ++fn.group;
        fn.emit("CMPI", {s, 0, 0});
        fn.emit("SEL", {dst, zeroRes, comb, 3});
        ++fn.group;
      }
      values.emplace(&call, dst);
      return;
    }
    if (iid == Intrinsic::memset && call.arg_size() == 4) {
      auto* lenC = dyn_cast<ConstantInt>(call.getArgOperand(2));
      require(lenC, "dynamic memset not supported");
      uint64_t len = lenC->getZExtValue();
      auto base = value(call.getArgOperand(0));
      auto* valC = dyn_cast<ConstantInt>(call.getArgOperand(1));
      uint64_t byteVal = valC ? (valC->getZExtValue() & 0xff) : 0;
      uint64_t word64 = byteVal * 0x0101010101010101ULL;
      Operand fill64 = valC ? materialize(word64) : [&]() {
        auto r = fn.temp();
        fn.emit("AND", {r, value(call.getArgOperand(1)), materialize(0xff)});
        fn.emit("MUL", {r, r, materialize(0x0101010101010101ULL), 1});
        return r;
      }();
      uint64_t off = 0;
      while (off + 8 <= len) {
        fn.emit("ST_IO", {fill64, base, int64_t(off), 3});
        off += 8;
      }
      while (off + 4 <= len) {
        fn.emit("ST_IO", {fill64, base, int64_t(off), 2});
        off += 4;
      }
      while (off < len) {
        fn.emit("ST_IO", {fill64, base, int64_t(off), 0});
        off += 1;
      }
      return;
    }
    if (iid == Intrinsic::smin || iid == Intrinsic::smax)
      return signedOp(call, iid == Intrinsic::smin ? "MIN" : "MAX");
    if (iid == Intrinsic::umin || iid == Intrinsic::umax) {
      auto dst = fn.temp();
      auto x = extend(call.getArgOperand(0), false);
      auto y = extend(call.getArgOperand(1), false);
      if (call.getType()->isIntegerTy(64)) {
        // dav-c310 has no unsigned 64-bit MIN/MAX (type=1 is an illegal opcode);
        // lower to CMP.LT.u64 + SEL.b64.
        fn.emit("CMP", {x, y, 2, 1});
        if (iid == Intrinsic::umin) fn.emit("SEL", {dst, x, y, 3});
        else fn.emit("SEL", {dst, y, x, 3});
      } else {
        std::string op = iid == Intrinsic::umin ? "MIN" : "MAX";
        fn.emit(op, {dst, x, y});
      }
      values.emplace(&call, dst);
      return;
    }
    if ((iid == Intrinsic::fmuladd || iid == Intrinsic::fma) &&
        call.arg_size() == 3 && call.getType()->isFloatTy()) {
      auto prod = fn.temp(), dst = fn.temp();
      fn.emit("MUL", {prod, value(call.getArgOperand(0)), value(call.getArgOperand(1)), 2});
      fn.emit("ADD", {dst, prod, value(call.getArgOperand(2)), 2});
      values.emplace(&call, dst);
      return;
    }
    if (iid == Intrinsic::usub_sat && call.arg_size() == 2 &&
        (call.getType()->isIntegerTy(8) || call.getType()->isIntegerTy(16) ||
         call.getType()->isIntegerTy(32) || call.getType()->isIntegerTy(64))) {
      auto mx = fn.temp(), dst = fn.temp();
      auto x = extend(call.getArgOperand(0), false);
      auto y = extend(call.getArgOperand(1), false);
      if (call.getType()->isIntegerTy(64)) {
        fn.emit("CMP", {x, y, 2, 1});
        fn.emit("SEL", {mx, y, x, 3});
      } else {
        fn.emit("MAX", {mx, x, y});
      }
      fn.emit("SUB", {dst, mx, y});
      values.emplace(&call, dst);
      return;
    }
    require(name.consume_front("llvm.hivm."), "unrecognized call @" + name.str());
    auto arg = [&](unsigned i){ return call.getArgOperand(i); };
    auto signature = [&](bool result, std::initializer_list<unsigned> spaces) {
      require(call.arg_size() == spaces.size() &&
              (result ? call.getType()->isIntegerTy(64) : call.getType()->isVoidTy()),
              "invalid signature for " + name.str());
      unsigned i = 0;
      for (auto space : spaces) {
        auto* t = arg(i++)->getType();
        require(space ? t->isPointerTy() && t->getPointerAddressSpace() == space : t->isIntegerTy(64),
                "invalid operand type for " + name.str());
      }
    };
    if (cube && name=="SET.PADDING") {
      signature(false,{0});
      fn.emit("MOV_X2SPR",{13,value(arg(0))});
      return;
    }
    if (cube && (name == "SET.MTE2.NZ.PARA" || name == "SET.ND.PARA" ||
                 name == "SET.LOOP3.PARA" || name == "SET.QUANT.PRE.v300")) {
      signature(false,{0});
      fn.emit("MOV_X2SPR",{name=="SET.MTE2.NZ.PARA" ? 127 :
                           (name=="SET.ND.PARA" || name=="SET.LOOP3.PARA") ? 97 : 65,
                           value(arg(0))});
      return;
    }
    auto localAddress = [&](unsigned i, uint64_t limit) {
      if (cube && (isa<PHINode>(arg(i)) || isa<IntToPtrInst>(arg(i)) ||
                   isa<SelectInst>(arg(i)) || isa<GetElementPtrInst>(arg(i)) ||
                   isa<LoadInst>(arg(i)) || (ascendc && values.count(arg(i))))) {
        unsigned space = arg(i)->getType()->getPointerAddressSpace();
        require(((space==3 || space==4) && limit==64*1024) ||
                (space==2 && limit==512*1024) || (space==5 && limit==256*1024),
                "invalid Cube local address space");
        return values.at(arg(i));
      }
      uint64_t offset = literal(arg(i));
      auto align = arg(i)->getType()->getPointerAddressSpace()==5 ? 512u : 32u;
      require(offset < limit && offset%align == 0, "invalid Cube local memory offset");
      return materialize(offset);
    };
    if ((!cube || ascendc) && (name=="LD.DEV.u8.GM" || name=="LD.DEV.u16.GM" ||
                               name=="LD.DEV.u32.GM" || name=="LD.DEV.u64.GM")) {
      signature(true,{1,0});
      unsigned width = name=="LD.DEV.u8.GM" ? 0 : name=="LD.DEV.u16.GM" ? 1 :
                       name=="LD.DEV.u32.GM" ? 2 : 3;
      if (!ascendc && (width == 1 || width == 2)) {
        // Consume only the requested bits. Upper bits of a narrow
        // device load are not part of its result.
        auto* trunc = call.hasOneUse() ? dyn_cast<TruncInst>(*call.user_begin()) : nullptr;
        require(literal(arg(1))==0 && trunc && trunc->getType()->isIntegerTy(8u << width),
                "expected zero-offset device load followed by matching truncation");
        auto dst = fn.temp();
        fn.emit("LD_DEV",{dst,value(arg(0)),0,width});
        values.emplace(&call,dst);
        return;
      }
      auto dst = fn.temp();
      if (auto* ci = dyn_cast<ConstantInt>(arg(1));
          ci && ci->getSExtValue() >= -2048 && ci->getSExtValue() <= 2047) {
        fn.emit("LD_DEV",{dst,value(arg(0)),ci->getSExtValue(),width});
      } else {
        auto addr = fn.temp();
        fn.emit("ADD",{addr,value(arg(0)),value(arg(1))});
        fn.emit("LD_DEV",{dst,addr,0,width});
      }
      values.emplace(&call,dst);
      return;
    }
    if ((!cube || ascendc) && (name=="ST.DEV.u8" || name=="ST.DEV.u16" ||
                               name=="ST.DEV.u32" || name=="ST.DEV.u64" ||
                               name=="ST.DEV.f32")) {
      bool fp32 = name=="ST.DEV.f32";
      if (fp32) {
        require(call.arg_size()==3 && call.getType()->isVoidTy() &&
                arg(0)->getType()->isFloatTy() && arg(1)->getType()->isPointerTy() &&
                arg(1)->getType()->getPointerAddressSpace()==1 && arg(2)->getType()->isIntegerTy(64),
                "invalid device FP32 store");
      } else signature(false,{0,1,0});
      unsigned btype = name=="ST.DEV.u8" ? 0 : name=="ST.DEV.u16" ? 1 :
                       (name=="ST.DEV.u32" || fp32) ? 2 : 3;
      if (!ascendc && (name=="ST.DEV.u16" || fp32)) {
        require(literal(arg(2))==0,"expected zero device store displacement");
        fn.emit("ST_DEV",{value(arg(0)),value(arg(1)),0,btype});
        return;
      }
      if (auto* ci = dyn_cast<ConstantInt>(arg(2));
          ci && ci->getSExtValue() >= -2048 && ci->getSExtValue() <= 2047) {
        fn.emit("ST_DEV",{value(arg(0)),value(arg(1)),ci->getSExtValue(),btype});
      } else {
        auto addr = fn.temp();
        fn.emit("ADD",{addr,value(arg(1)),value(arg(2))});
        fn.emit("ST_DEV",{value(arg(0)),addr,0,btype});
      }
      return;
    }
    if (name=="PRELOAD.V300") {
      require(call.arg_size()==2 && call.getType()->isVoidTy() &&
              arg(0)->getType()->isPointerTy() &&
              (arg(0)->getType()->getPointerAddressSpace()==0 ||
               arg(0)->getType()->getPointerAddressSpace()==1) &&
              arg(1)->getType()->isIntegerTy(64),
              "invalid PRELOAD.V300 signature");
      fn.emit("PRELOAD",{value(arg(0)),value(arg(1))});
      return;
    }
    if (!cube && name.ends_with(".NDDMA")) {
      static const std::map<StringRef,int> registers = {
        {"SET.PAD.CNT.NDDMA",118},{"SET.PAD.VAL.NDDMA",119},
        {"SET.LOOP0.STRIDE.NDDMA",120},{"SET.LOOP1.STRIDE.NDDMA",121},
        {"SET.LOOP2.STRIDE.NDDMA",122},{"SET.LOOP3.STRIDE.NDDMA",123},
        {"SET.LOOP4.STRIDE.NDDMA",124}};
      signature(false,{0});
      require(registers.count(name),"unsupported ND DMA register");
      fn.emit("MOV_X2SPR",{registers.at(name),value(arg(0))});
      return;
    }
    if (!cube && (name=="ND.DMA.OUT.TO.UB.b8" || name=="ND.DMA.OUT.TO.UB.b16" || name=="ND.DMA.OUT.TO.UB.b32")) {
      signature(false,{6,1,0,0});
      require(proveNDDma(call),"unsupported ND DMA descriptor or UB extent");
      const char* opcode = name.ends_with(".b8") ? "ND_DMA_OUT_TO_UB_B8" :
                           name.ends_with(".b16") ? "ND_DMA_OUT_TO_UB_B16" : "ND_DMA_OUT_TO_UB_B32";
      fn.emit(opcode,{ubOperand(arg(0),&call),value(arg(1)),value(arg(2)),value(arg(3))});
      return;
    }
    if (!cube && name=="MOV.UB.TO.L1.v310") {
      signature(false,{2,6,0});
      if (ascendc) {
        fn.emit("MOV_UB_TO_L1",{value(arg(0)),ubOperand(arg(1),&call),value(arg(2))});
        return;
      }
      // Bits 4..15 encode the number of bursts. Length and both gaps
      // count 32-byte blocks. No trailing gap follows the last burst.
      uint64_t desc = literal(arg(2)), count = (desc>>4)&4095;
      uint64_t length = (desc>>16)&65535, gap = std::max((desc>>32)&65535,desc>>48);
      auto* gep = dyn_cast<GetElementPtrInst>(arg(0));
      auto* base = gep ? gep->getPointerOperand() : arg(0);
      auto* choice = dyn_cast<SelectInst>(base);
      uint64_t displacement=0;
      bool interleaved=false;
      if (gep) {
        require(values.count(gep),"unverified L1 destination");
        if (auto offset=scaledL1Offset(gep->getOperand(1))) {
          displacement=*offset;
        } else {
          // The GEP selector established GET.SUBBLOCKID << k.
          auto* shift=cast<BinaryOperator>(gep->getOperand(1));
          displacement=uint64_t(1)<<literal(shift->getOperand(1));
          require(displacement==32*length && (desc>>48)==length,"invalid L1 subblock stride");
          interleaved=true;
        }
      }
      require(!(desc&15) && count && length && (interleaved || (count==1 && !gap)),
              "invalid UB to L1 transfer descriptor");
      uint64_t extent = 32*(count*length+(count-1)*gap);
      auto fits = [&](const Value* arm) {
        auto n = literal(arm);
        return n < 512*1024 && n%32==0 && n+displacement+extent<=512*1024;
      };
      auto src = ub(arg(1));
      require(src%32==0 && src+extent<=ubCapacity &&
              (choice ? fits(choice->getTrueValue()) && fits(choice->getFalseValue()) : fits(base)),
              "invalid UB to L1 transfer extent");
      auto dst = value(arg(0));
      fn.emit("MOV_UB_TO_L1",{dst,materialize(src),materialize(desc)});
      return;
    }
    if (cube && name=="CREATE.CBUF.MATRIX.bf16.ui") {
      signature(false,{2,0,0});
      auto dest = localAddress(0,512*1024);
      auto count = value(arg(1));
      fn.emit("MOV_X2SPR",{15,value(arg(2))}); // L0_SET_VALUE
      fn.emit("SET_L1_2D",{dest,count,0}); // b16
      return;
    }
    if (cube && (name=="CREATE.CBUF.MATRIX.f16.h" || name=="CREATE.CBUF.MATRIX.bf16.ori" ||
                 name=="CREATE.CBUF.MATRIX.v3.u16")) {
      require(call.getType()->isVoidTy() && call.arg_size()==3 &&
              arg(0)->getType()->isPointerTy() && arg(0)->getType()->getPointerAddressSpace()==2 &&
              arg(1)->getType()->isIntegerTy(64), "invalid L1 matrix fill signature");
      auto* fill = dyn_cast<ConstantFP>(arg(2));
      bool half = name=="CREATE.CBUF.MATRIX.f16.h";
      bool zero = name=="CREATE.CBUF.MATRIX.v3.u16" ?
          arg(2)->getType()->isIntegerTy(64) && literal(arg(2))==0 :
          fill && (half ? fill->getType()->isHalfTy() : fill->getType()->isBFloatTy()) &&
          fill->getValueAPF().isPosZero();
      require(zero, "expected positive zero for L1 matrix fill");
      // SET_L1_2D.b16 skips the gap after each run except the last.
      uint64_t desc = literal(arg(1)), repeats = desc & 65535;
      uint64_t blocks = (desc >> 16) & 65535, gap = desc >> 32;
      auto dest = localAddress(0,512*1024);
      auto* choice = dyn_cast<SelectInst>(arg(0));
      auto last = choice ? std::max(literal(choice->getTrueValue()),literal(choice->getFalseValue()))
                         : literal(arg(0));
      require(repeats && blocks && gap <= 32767 &&
              (name=="CREATE.CBUF.MATRIX.v3.u16" || (repeats==1 && !gap)) &&
              repeats*blocks+(repeats-1)*gap <= (512*1024-last)/32,
              "invalid L1 matrix fill extent");
      auto count = materialize(desc);
      fn.emit("MOV_X2SPR",{15,materialize(0)}); // L0_SET_VALUE
      fn.emit("SET_L1_2D",{dest,count,0}); // b16
      return;
    }
    if (cube && name.starts_with("MOV.OUT.TO.L1.ALIGN.V2.") && name.ends_with(".DV")) {
      signature(false,{2,1,0,0});
      static const std::map<std::string,int> widths = {
        {"u8",0},{"s8",0},{"e4m3",0},{"e5m2",0},
        {"u16",1},{"s16",1},{"f16",1},{"bf16",1},{"u32",2},{"s32",2},{"f32",2}};
      auto dtype = name.drop_front(StringRef("MOV.OUT.TO.L1.ALIGN.V2.").size()).drop_back(3);
      require(widths.count(dtype.str()), "unsupported Cube DMA type");
      fn.emit("MOV_OUT_TO_L1_ALIGN_V2",{localAddress(0,512*1024),value(arg(1)),
              value(arg(2)),value(arg(3)),widths.at(dtype.str())});
      return;
    }
    if (cube && (name=="LOAD.L1.TO.L0A.MX.2Dv2.v" || name=="LOAD.L1.TO.L0B.MX.2Dv2.v")) {
      signature(false,{0,2,0,0});
      // MX addresses are supplied in units of 16 code bytes by the caller.
      bool lhs = name=="LOAD.L1.TO.L0A.MX.2Dv2.v";
      fn.emit(lhs ? "LOAD_L1_TO_L0A_MX_2DV2" : "LOAD_L1_TO_L0B_MX_2DV2",
              {value(arg(0)),localAddress(1,512*1024),value(arg(2)),value(arg(3))});
      return;
    }
    if (cube && name.starts_with("MMAD.MX.")) {
      signature(false,{5,3,4,0});
      static const std::map<std::string,int> types = {
        {"e2m1x2e2m1x2",3},{"e4m3e4m3",4},{"e4m3e5m2",5},{"e5m2e4m3",6},{"e5m2e5m2",7}};
      auto type = name.drop_front(8).str();
      require(types.count(type), "unsupported MX dot product");
      fn.emit("MMAD_MX",{localAddress(0,256*1024),localAddress(1,64*1024),
                         localAddress(2,64*1024),value(arg(3)),types.at(type)});
      return;
    }
    auto op = cube ? cubeOp(callee->getName()) : CubeOp::Other;
    if (op==CubeOp::ND2NZ16 || op==CubeOp::ND2NZ8) {
      signature(false,{2,1,0,0});
      // An instruction-valued GEP reaches here only after checkL1Row.
      auto dst = isa<GetElementPtrInst>(arg(0)) ? values.at(arg(0)) : localAddress(0,512*1024);
      fn.emit("MOV_OUT_TO_L1_MULTI_ND2NZ",
              {dst,value(arg(1)),value(arg(2)),value(arg(3)),op==CubeOp::ND2NZ8 ? 0 : 1});
      return;
    }
    bool load4 = op==CubeOp::LoadA4 || op==CubeOp::LoadB4;
    bool load8 = op==CubeOp::LoadA8 || op==CubeOp::LoadB8;
    if (load4 || load8 || op==CubeOp::LoadA16 || op==CubeOp::LoadB16) {
      bool a = op==CubeOp::LoadA16 || op==CubeOp::LoadA8 || op==CubeOp::LoadA4;
      signature(false,{a ? 3u : 4u,2,0,0,0});
      auto transpose = literal(arg(4));
      require(transpose<=1, "invalid Cube transpose bit");
      int64_t type = load4 ? 2 : load8 ? 0 : 1;
      fn.emit(a ? "LOAD_L1_TO_L0A_2DV2" : "LOAD_L1_TO_L0B_2DV2",
              {localAddress(0,64*1024),localAddress(1,512*1024),value(arg(2)),value(arg(3)),type,int64_t(transpose)});
      return;
    }
    if (op==CubeOp::MadFP16 || op==CubeOp::MadBF16 || op==CubeOp::MadS8) {
      signature(false,{5,3,4,0});
      fn.emit("MMAD",{localAddress(0,256*1024),localAddress(1,64*1024),
                      localAddress(2,64*1024),value(arg(3)),op==CubeOp::MadBF16 ? 9 : op==CubeOp::MadS8 ? 1 : 3});
      return;
    }
    if (op==CubeOp::FixToUBFP32) {
      signature(false,{6,5,0,0});
      // FIX consumes byte addresses in UB and L0C. Unlike a GM destination,
      // both arms of a double-buffered UB pointer must be local and aligned.
      if (auto* choice = dyn_cast<SelectInst>(arg(0))) {
        require((ub(choice->getTrueValue()) | ub(choice->getFalseValue())) % 32 == 0,
                "unaligned selected FIX UB destination");
      } else require(ub(arg(0)) % 32 == 0, "unaligned FIX UB destination");
      fn.emit("FIX_L0C_TO_UB",{ubOperand(arg(0)),localAddress(1,256*1024),
                               value(arg(2)),value(arg(3)),0});
      return;
    }
    if (cube && (name=="FIX.L0C.TO.OUT.f32.EXT" || name=="FIX.L0C.TO.OUT.f322bf16.EXT" || name=="FIX.L0C.TO.OUT.s32.EXT")) {
      signature(false,{1,5,0,0});
      fn.emit("FIX_L0C_TO_OUT",{value(arg(0)),localAddress(1,256*1024),value(arg(2)),value(arg(3)),
                               name=="FIX.L0C.TO.OUT.s32.EXT" ? 1 : 0});
      return;
    }
    if (cube) require(!name.starts_with("MOV.") && name!="SET.MOV.PAD.VAL",
                      "vector DMA in Cube kernel");
    if (name=="GET.SUBBLOCKID") {
      signature(true,{});
      auto r = fn.temp();
      fn.emit("MOV_SPR2X", {r,96});
      values.emplace(&call,r);
      return;
    }
    if (name == "GET.CTRL" || name == "GET.BLOCK.ID" || name == "GET.BLOCK.IDX" ||
        name == "GET.BLOCK.DIM" || name == "GET.SYS.VA.BASE") {
      signature(true, {});
      auto r = fn.temp();
      int spr = name == "GET.CTRL" ? 3 :
                name == "GET.BLOCK.DIM" ? 9 :
                name == "GET.SYS.VA.BASE" ? 67 : 1;
      fn.emit("MOV_SPR2X", {r, spr});
      values.emplace(&call, r);
    } else if (name == "SBITSET0" || name == "SBITSET1") {
      signature(true, {0,0});
      auto src = value(arg(0));
      bool reuse = optimize && isa<CallInst>(arg(0)) && cast<CallInst>(arg(0))->getParent() == call.getParent() && arg(0)->hasOneUse() && !isa<Constant>(arg(0));
      auto d = reuse ? src : fn.temp();
      if (!reuse) {
        if (optimize) ++fn.group;
        fn.emit("ADDI", {d, src, 0});
        if (optimize) ++fn.group;
      }
      fn.emit(name.str(), {d, value(arg(1))});
      values.emplace(&call, d);
    } else if (name == "SET.CTRL" || name == "SET.MOV.PAD.VAL" ||
               name == "SET.ST.ATOMIC.CFG" || name == "SET.LOOP.SIZE.UBTOOUT" ||
               name == "SET.LOOP.SIZE.OUTTOUB" || name == "SET.LOOP3.PARA") {
      signature(false, {0});
      int spr = name == "SET.CTRL" ? 3 :
                name == "SET.MOV.PAD.VAL" ? 70 :
                name == "SET.ST.ATOMIC.CFG" ? 90 :
                name == "SET.LOOP.SIZE.UBTOOUT" ? 112 :
                name == "SET.LOOP.SIZE.OUTTOUB" ? 105 : 97;
      fn.emit("MOV_X2SPR", {spr, value(arg(0))});
    } else if (name == "MOVEMASK.V300") {
      signature(false, {0,0});
      auto mask = literal(arg(0));
      require(mask <= 1, "invalid MOVEMASK selector");
      fn.emit("MOVEMASK", {int64_t(mask), value(arg(1))});
    } else if (name == "DSB") {
      signature(false, {0});
      auto mem = literal(arg(0));
      require(mem <= 7, "invalid DSB memory scope");
      fn.emit("DSB", {int64_t(mem)});
    } else if (name == "DCCI") {
      signature(false, {1,0});
      require(literal(arg(1)) == 0, "only single-line GM DCCI is supported");
      fn.emit("DCCI",{value(arg(0)),0});
    } else if (name == "DCCI.DST") {
      signature(false, {1,0,0});
      auto entire = literal(arg(1)), dst = literal(arg(2));
      require(entire <= 1 && dst <= 3, "invalid DCCI.DST mode");
      fn.emit("DCCI", {value(arg(0)), int64_t(entire), int64_t(dst)});
    } else if (name == "SET.INTRA.BLOCKI.mode" || name == "WAIT.INTRA.BLOCKI.mode" ||
               name == "SET.INTRA.BLOCK.mode" || name == "WAIT.INTRA.BLOCK.mode") {
      signature(false,{0,0});
      int64_t pipe = literal(arg(0));
      bool vector = !cube && pipe == 1;
      require(vector || pipe == 0 || pipe == 4 || pipe == (cube ? 10 : 5) || (cube && pipe == 3),
              "unsupported inter-core pipeline");
      // Peer events are matched across cores. 04 encodes V on its own
      // queue with four ID bits, versus five on the scalar queues.
      bool set = name.starts_with("SET.");
      unsigned limit = vector ? 16 : 32;
      if (name.ends_with("BLOCKI.mode")) {
        auto id = literal(arg(1));
        require(id < limit, "invalid inter-core event id");
        if (vector) fn.emit(set ? "SET_INTRA_BLOCKI_V" : "WAIT_INTRA_BLOCKI_V",{int64_t(id)});
        else fn.emit(set ? "SET_INTRA_BLOCKI" : "WAIT_INTRA_BLOCKI",{pipe,int64_t(id)});
      } else {
        if (!ascendc) require(boundedIntraId(arg(1),limit), "unproven inter-core event id");
        auto reg = value(arg(1));
        if (vector) fn.emit(set ? "SET_INTRA_BLOCK_V" : "WAIT_INTRA_BLOCK_V",{reg});
        else fn.emit(set ? "SET_INTRA_BLOCK" : "WAIT_INTRA_BLOCK",{pipe,reg});
      }
    } else if (name == "SET.CROSS.CORE" || name == "WAIT.FLAG.DEV.PIPE.IMM" ||
               name == "WAIT.FLAG.DEV.PIPE.REG") {
      signature(false,{0,0});
      int64_t pipe = literal(arg(0));
      bool vector = !cube && pipe == 1 && (name == "WAIT.FLAG.DEV.PIPE.REG" || ascendc);
      require(vector || pipe == 0 || pipe == (cube ? 10 : 5) ||
              (ascendc && (pipe == 3 || pipe == 4 || pipe == 5 || pipe == 10)),
              "unsupported inter-core pipeline");
      if (name == "SET.CROSS.CORE") fn.emit("SET_CROSS_CORE",{pipe,value(arg(1))});
      else if (name == "WAIT.FLAG.DEV.PIPE.IMM") {
        auto id = literal(arg(1));
        require(id < 256, "invalid inter-core event id");
        if (vector) fn.emit("WAIT_FLAG_DEVI_V",{int64_t(id)});
        else fn.emit("WAIT_FLAG_DEVI",{pipe,int64_t(id)});
      } else {
        if (vector) fn.emit("WAIT_FLAG_DEV_V",{value(arg(1))});
        else fn.emit("WAIT_FLAG_DEV",{pipe,value(arg(1))});
      }
    } else if (name == "BARRIER") {
      signature(false, {0});
      int64_t pipe = literal(arg(0));
      // dav-c310 AIV faults on scalar BAR.V (0x40e00400) after VF calls.
      // Retain the source barrier in IR and drain all pipes on the device,
      // or drain only PIPE_V via a free V->S flag when --bar-v-flag is set.
      if (!cube && pipe == 1 && barVFlagId >= 0) {
        fn.emit("SET_FLAGI_V", {0, int64_t(barVFlagId)});
        fn.emit("WAIT_FLAGI", {1, 0, int64_t(barVFlagId)});
      } else {
        fn.emit("BAR", {!cube && pipe == 1 ? 6 : pipe});
      }
    } else if ((name == "SET.FLAG.REG" || name == "WAIT.FLAG.REG") &&
               !(cube && call.arg_size()==3 && isa<ConstantInt>(arg(2)))) {
      signature(false,{0,0,0});
      registerFlag(literal(arg(0)),literal(arg(1)),arg(2),name == "SET.FLAG.REG");
    } else if (name == "SET.FLAG.IMM" || name == "WAIT.FLAG.IMM" ||
               name == "SET.FLAG.REG" || name == "WAIT.FLAG.REG") {
      signature(false, {0,0,0});
      int64_t a = literal(arg(0)), b = literal(arg(1)), id = literal(arg(2));
      require(!cube || (a!=1 && b!=1 && id>=0 && id<8), "invalid Cube event");
      if (name == "SET.FLAG.IMM" || name == "SET.FLAG.REG") {
        if (!ascendc) require(events.insert({a,b,id}).second, "duplicate event");
        if (a == 1) fn.emit("SET_FLAGI_V", {b,id});
        else fn.emit("SET_FLAGI", {a,b,id});
      } else {
        if (!ascendc) require(events.erase({a,b,id}), "unmatched wait");
        if (b == 1) fn.emit("WAIT_FLAGI_V", {a,id});
        else fn.emit("WAIT_FLAGI", {a,b,id});
      }
    } else if (name == "MOV.UB.TO.OUT.ALIGN.V2.DV") {
      signature(false, {1,6,0,0});
      fn.emit("MOV_UB_TO_OUT_ALIGN_V2", {value(arg(0)), ubOperand(arg(1),&call), value(arg(2)), value(arg(3))});
    } else if (name == "MOV.UB.TO.UB.v310") {
      signature(false, {6,6,0});
      bool selected = isa<SelectInst,PHINode>(arg(0)) || isa<SelectInst,PHINode>(arg(1));
      uint64_t extent = 0;
      if (selected) {
        if (isa<ConstantInt>(arg(2))) extent=ub_analysis::copyExtent(literal(arg(2)));
        else extent=guardedMaximum(arg(2),call,[](uint64_t bits)->std::optional<uint64_t>{
          auto n=ub_analysis::copyExtent(bits);
          if (!n) return {};
          return n;
        }).value_or(0);
        require(extent,"invalid selected UB copy");
      }
      for (auto* ptr : {arg(0),arg(1)}) {
        if (isa<SelectInst>(ptr)) {
          require(ub_analysis::fits(ptr,32,extent),"invalid selected UB copy");
        } else if (isa<PHINode>(ptr)) {
          auto choice = ubChoice(ptr);
          require(extent && extent<=ub_analysis::capacity &&
                  std::max(choice.first,choice.second)<=ub_analysis::capacity-extent,
                  "invalid UB PHI copy");
        } else {
          auto base = ub(ptr);
          require(base%32==0,"unaligned UB copy");
          require(!selected || (extent && base<=ub_analysis::capacity-extent),"invalid selected UB copy");
        }
      }
      fn.emit("MOV_UB_TO_UB", {ubOperand(arg(0)), ubOperand(arg(1)), value(arg(2))});
    } else if (name.consume_front("MOV.OUT.TO.UB.ALIGN.V2.") && name.consume_back(".DV")) {
      signature(false, {6,1,0,0});
      static const std::map<std::string, int> widths = {
          {"f32",2},{"i32",2},{"u32",2},{"s32",2},
          {"f16",1},{"bf16",1},{"i16",1},{"u16",1},{"s16",1},
          {"i8",0},{"u8",0},{"s8",0}};
      require(widths.count(name.str()), "unsupported DMA type");
      if (auto* g = dyn_cast<GlobalVariable>(arg(1))) {
        require(widths.at(name.str())==2, "expected 32-bit table DMA");
        auto src = constantTable(*g,call);
        fn.emit("MOV_OUT_TO_UB_ALIGN_V2",{ubOperand(arg(0),&call),src,value(arg(2)),value(arg(3)),2});
      } else fn.emit("MOV_OUT_TO_UB_ALIGN_V2", {ubOperand(arg(0),&call), value(arg(1)), value(arg(2)), value(arg(3)), widths.at(name.str())});
    } else throw std::invalid_argument("unsupported HIVM call " + name.str());
  }

  std::map<unsigned, Operand> ubBases;
  std::optional<Operand> indexedBase;
  bool reuseIndexedBase = true;
  std::optional<Operand> counterBase;
  bool cacheCounters = true, usedCounterCache = false;

  // A mixed dav-c310 AIV has two subblocks. The compiler addresses their
  // counter banks at (SUBBLOCKID << 10) | slot, relative to the aligned
  // SYS_VA_BASE + 0x40000. Accept only the same word slots as static AS11.
  bool mixedCounter(const IntToPtrInst& ptr) const {
    if (!mixedEntry || cube || ptr.getAddressSpace()!=11 ||
        !ptr.getSrcTy()->isIntegerTy(64) || ptr.use_empty()) return false;
    auto* bank = dyn_cast<BinaryOperator>(ptr.getOperand(0));
    if (bank && bank->getOpcode()==llvm::Instruction::Or) {
      auto* slot = dyn_cast<ConstantInt>(bank->getOperand(1));
      if (!slot || slot->getZExtValue()>36 || slot->getZExtValue()%4) return false;
      bank = dyn_cast<BinaryOperator>(bank->getOperand(0));
    }
    if (!bank || bank->getOpcode()!=llvm::Instruction::Shl ||
        bank->getOperand(1)!=ConstantInt::get(bank->getType(),10)) return false;
    auto* id = dyn_cast<CallInst>(bank->getOperand(0));
    if (!id || !id->getCalledFunction() || !id->getCalledFunction()->isDeclaration() ||
        id->getCalledFunction()->getName()!="llvm.hivm.GET.SUBBLOCKID" ||
        id->arg_size() || id->hasOperandBundles()) return false;
    return llvm::all_of(ptr.users(),[&](const User* u) {
      if (auto* load = dyn_cast<LoadInst>(u)) return load->getPointerOperand()==&ptr;
      auto* store = dyn_cast<StoreInst>(u);
      return store && store->getPointerOperand()==&ptr;
    });
  }

  std::pair<Operand, int64_t> address(const Value* ptr, unsigned bytes) {
    if (ptr->getType()->getPointerAddressSpace()==11) {
      // Mixed kernels use two banks of word counters at SYS_VA_BASE
      // + 0x40000. Only accept the statically verified counter slots.
      auto* dynamic = dyn_cast<IntToPtrInst>(ptr);
      require(mixedEntry && bytes==4 && (isa<Constant>(ptr) || (dynamic && mixedCounter(*dynamic))),
              "unsupported mixed counter address");
      auto off = dynamic ? 0 : literal(ptr);
      require(off<2048 && off%4==0 && off%1024<=36, "invalid mixed counter offset");
      // Only share the aligned bank base within this basic block.
      // Counter reads/writes and their synchronization retain IR order.
      auto base = [&]() {
        if (counterBase) return *counterBase;
        auto base = fn.temp();
        fn.emit("MOV_SPR2X",{base,67});
        auto bank = materialize(0x40000);
        fn.emit("ADD",{base,base,bank});
        auto mask = reloadScalars ? bank : fn.temp();
        if (reloadScalars) {
          // Rematerialized constants are private to this access.
          fn.emit("MOVI",{mask,4});
          fn.emit("NEG",{mask,mask});
        } else fn.emit("NEG",{mask,materialize(4)});
        fn.emit("AND",{base,base,mask});
        if (optimize && cacheCounters) {
          counterBase=base;
          usedCounterCache=true;
        }
        return base;
      }();
      if (dynamic) {
        auto addr = counterBase ? fn.temp() : base;
        fn.emit("ADD",{addr,base,value(dynamic)});
        return {addr,0};
      }
      return {base,static_cast<int64_t>(off)};
    }
    static auto usesSysVaBase = [](const Value* v) -> bool {
      auto rec = [](auto& self, const Value* cur, unsigned depth) -> bool {
        if (!cur || depth > 8) return false;
        if (auto* c = dyn_cast<CallInst>(cur))
          return c->getCalledFunction() && c->getCalledFunction()->getName() == "llvm.hivm.GET.SYS.VA.BASE";
        if (auto* gep = dyn_cast<GetElementPtrInst>(cur)) {
          for (const Use& u : gep->operands())
            if (self(self, u.get(), depth + 1)) return true;
          return false;
        }
        if (auto* op = dyn_cast<BinaryOperator>(cur))
          return self(self, op->getOperand(0), depth + 1) || self(self, op->getOperand(1), depth + 1);
        if (auto* cast = dyn_cast<CastInst>(cur))
          return self(self, cast->getOperand(0), depth + 1);
        if (auto* sel = dyn_cast<SelectInst>(cur))
          return self(self, sel->getTrueValue(), depth + 1) || self(self, sel->getFalseValue(), depth + 1);
        if (auto* phi = dyn_cast<PHINode>(cur)) {
          for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i)
            if (self(self, phi->getIncomingValue(i), depth + 1)) return true;
        }
        return false;
      };
      return rec(rec, v, 0);
    };
    if (ascendc && usesSysVaBase(ptr)) return {value(ptr), 0};
    auto* indexed = dyn_cast<GetElementPtrInst>(ptr);
    if (indexed && !ascendc) checkUBIndex(*indexed,bytes,bytes);
    auto* choice = dyn_cast<SelectInst>(ptr);
    if (choice && !ascendc) {
      for (auto* arm : {choice->getTrueValue(),choice->getFalseValue()}) {
        auto off = ub(arm);
        require(off%bytes==0 && off+bytes<=ubCapacity, "invalid selected UB scalar address");
      }
    }
    bool dynamicPtr = indexed || choice || isa<PHINode>(ptr) ||
                      (ascendc && (isa<IntToPtrInst>(ptr) || isa<LoadInst>(ptr)));
    auto offset = dynamicPtr ? 0 : ub(ptr);
    require(offset % bytes == 0, "unaligned UB scalar access");
    // Last pressure retry only. The base is private to this indexed
    // access, so the address and alignment mask each need one scratch.
    // Do not overwrite a cached base or a shared materialized constant.
    if (rematerialize && reloadScalars && indexed && !cube && !ubBases.count(bytes)) {
      auto base = fn.temp(), mask = fn.temp();
      fn.emit("MOV_SPR2X",{base,67});
      fn.emit("MOVI",{mask,0});
      fn.emit("MOVK",{mask,8,1});
      fn.emit("ADD",{base,base,mask});
      fn.emit("MOVI",{mask,bytes});
      fn.emit("NEG",{mask,mask});
      fn.emit("AND",{base,base,mask});
      fn.emit("ADD",{base,base,values.at(ptr)});
      scratch = mask;
      return {base,0};
    }
    // Large unrolled gathers repeatedly access indexed i64 counters on
    // separate CFG paths. SYS_VA_BASE is invariant for the whole kernel.
    if (indexedBase && bytes==8) ubBases.emplace(bytes,*indexedBase);
    auto it = ubBases.find(bytes);
    if (it == ubBases.end()) {
      auto base = fn.temp();
      fn.emit("MOV_SPR2X", {base,67});
      fn.emit("ADD", {base,base,materialize(0x80000)});
      auto mask = fn.temp();
      fn.emit("NEG", {mask,materialize(bytes)});
      fn.emit("AND", {base,base,mask});
      it = ubBases.emplace(bytes,base).first;
      if (!optimize && !rematerialize) fn.liveOut.push_back(base);
      // The alignment mask dies before scalar data materialization.
      scratch = mask;
    }
    if (!dynamicPtr && offset <= 2047) return {it->second, offset};
    auto base = fn.temp();
    fn.emit("ADD", {base,it->second,dynamicPtr ? value(ptr) : materialize(offset)});
    return {base,0};
  }

  bool boundedStreamCount(const Value* v) const {
    if (streamMode!=StreamMode::FoldShape && !hostTrips(streamMode)) return false;
    if (!standaloneStream || standaloneStream->second.size()!=3) return false;
    auto* count = std::get_if<const Value*>(&standaloneStream->second[1]);
    // Dynamic stream validation proves that the count fits in 16 bits.
    return count && *count==v;
  }

  static bool predicateJoin(const Value* v) {
    auto* op = dyn_cast<BinaryOperator>(v);
    return op && op->getType()->isIntegerTy(1) &&
           (op->getOpcode()==llvm::Instruction::Or || op->getOpcode()==llvm::Instruction::And);
  }

  // Div/rem of the same SSA operands in one pure region share a division.
  // In particular, preserve the signed quotient until after the product.
  // The low n bits of x - trunc(x/y)*y give the remainder for every
  // defined input, even when x or y is negative.
  bool divRem(const llvm::Instruction& inst) {
    using I = llvm::Instruction;
    unsigned op=inst.getOpcode();
    bool sign=op==I::SDiv || op==I::SRem;
    if (!sign && op!=I::UDiv && op!=I::URem) return false;
    if (values.count(&inst)) return true;
    bool narrow=inst.getType()->isIntegerTy(32);
    if (!narrow && !(sign && inst.getType()->isIntegerTy(64))) return false;
    bool div=op==I::SDiv || op==I::UDiv;
    unsigned other=sign ? (div ? I::SRem : I::SDiv) : (div ? I::URem : I::UDiv);
    auto* next=inst.getNextNonDebugInstruction();
    // Both operands already dominate inst. Keep all effects in order and
    // never match through calls, branches, state changes or memory accesses.
    while (next && !next->isTerminator() && !isa<CallBase>(next) &&
           !next->mayReadOrWriteMemory() && !next->mayHaveSideEffects()) {
      if (next->getOpcode()==other && !values.count(next) &&
          inst.getOperand(0)==next->getOperand(0) && inst.getOperand(1)==next->getOperand(1)) break;
      if (!extendDivRem) return false;
      next=next->getNextNonDebugInstruction();
    }
    if (!next || next->getOpcode()!=other) return false;
    extendedDivRem |= next!=inst.getNextNonDebugInstruction();
    auto x=extend(inst.getOperand(0),sign);
    auto y=extend(inst.getOperand(1),sign);
    auto q=fn.temp(), product=fn.temp(), r=fn.temp();
    fn.emit("DIV",{q,x,y});
    fn.emit("MUL",{product,q,y});
    fn.emit("SUB",{r,x,product});
    if (sign && narrow) {
      fn.emit("ZEROEXT",{q,q,2});
      fn.emit("ZEROEXT",{r,r,2});
    }
    values.emplace(&inst,div ? q : r);
    values.emplace(next,div ? r : q);
    return true;
  }

  static bool isBranchOnlyPredicateJoin(const Value* v) {
    if (!predicateJoin(v)) return false;
    SmallVector<const Value*, 16> work{v};
    SmallPtrSet<const Value*, 16> seen;
    while (!work.empty()) {
      const Value* cur = work.pop_back_val();
      if (!seen.insert(cur).second) continue;
      auto* op = cast<BinaryOperator>(cur);
      for (const Value* in : {op->getOperand(0), op->getOperand(1)}) {
        if (isa<CmpInst>(in)) continue;
        if (predicateJoin(in)) { work.push_back(in); continue; }
        return false;
      }
      for (const User* u : op->users()) {
        if (isa<BranchInst>(u)) continue;
        if (predicateJoin(u)) { work.push_back(u); continue; }
        return false;
      }
    }
    return true;
  }

  void scalar(const llvm::Instruction& inst) {
    if (isBranchOnlyPredicateJoin(&inst)) {
      // branchIf lowers the comparison tree at its branch.
      return;
    }
    if (auto* freeze = dyn_cast<FreezeInst>(&inst)) {
      auto* src = freeze->getOperand(0);
      require(!isa<UndefValue>(src), "unsupported freeze operand");
      values.emplace(&inst, src->getType()->isIntegerTy(1) ? materializeBool(src) : value(src));
      return;
    }
    if (auto* choice = dyn_cast<SelectInst>(&inst)) {
      if (alternatingSelect(choice)) {
        auto dst=fn.temp();
        fn.emit("SUB",{dst,value(choice->getFalseValue()),value(choice->getCondition())});
        values.emplace(choice,dst);
        return;
      }
      if (choice->getType()->isIntegerTy(1)) {
        auto* arm = dyn_cast<ConstantInt>(choice->getTrueValue());
        auto* other = dyn_cast<ConstantInt>(choice->getFalseValue());
        bool isOr = arm && arm->isOne() && isa<ICmpInst>(choice->getFalseValue());
        bool isAnd = other && other->isZero() && isa<ICmpInst>(choice->getTrueValue());
        bool branchOnly = (isOr || isAnd) && isa<ICmpInst>(choice->getCondition()) && !choice->use_empty() &&
            llvm::all_of(choice->users(), [&](const User* u) {
              auto* br = dyn_cast<BranchInst>(u);
              return br && br->isConditional() && br->getCondition() == choice;
            });
        if (branchOnly) return; // branchIf emits both compares on the paths where needed.
        if (cube && arm && arm->isZero() && isa<ICmpInst>(choice->getFalseValue()) &&
            !choice->use_empty() && llvm::all_of(choice->users(), [](const User* u){ return isa<BranchInst>(u); }))
          require(false, "expected a short-circuit branch");
      }
      auto* type = choice->getType();
      bool gm = type->isPointerTy() && (type->getPointerAddressSpace() == 1 || type->getPointerAddressSpace() == 0);
      auto* cmp=dyn_cast<ICmpInst>(choice->getCondition());
      bool simplePhase=cmp && cmp->getPredicate()==CmpInst::ICMP_EQ &&
          maskedBit(cmp->getOperand(0)) && isa<Constant>(choice->getTrueValue()) &&
          isa<Constant>(choice->getFalseValue()) && isa<ConstantInt>(cmp->getOperand(1)) &&
          literal(cmp->getOperand(1))==0;
      bool checkedSelect = !cube && !simplePhase && type->isPointerTy() &&
                      type->getPointerAddressSpace()==6 && checkedUBUsers(*choice);
      bool localSelect = (cube || ascendc) && !simplePhase && type->isPointerTy() &&
                      type->getPointerAddressSpace() >= 2 && type->getPointerAddressSpace() <= 6;
      bool scalarTy = type->isIntegerTy(1) || type->isIntegerTy(8) || type->isIntegerTy(16) ||
                      type->isIntegerTy(32) || type->isIntegerTy(64) ||
                      type->isFloatTy() || type->isHalfTy() || type->isBFloatTy() || type->isDoubleTy();
      if (scalarTy || gm || checkedSelect || localSelect) {
        auto yes = type->isIntegerTy(1) ? materializeBool(choice->getTrueValue()) : value(choice->getTrueValue());
        auto no = type->isIntegerTy(1) ? materializeBool(choice->getFalseValue()) : value(choice->getFalseValue());
        auto dst = fn.temp();
        if (optimize && (cmp || !isa<FCmpInst>(choice->getCondition()))) {
          if (cmp) {
            if (emitIntegerCompare(cmp,true)) std::swap(yes,no);
          } else {
            fn.emit("CMPI",{materializeBool(choice->getCondition()),1,0});
          }
          fn.emit("SEL",{dst,yes,no,3});
          values.emplace(choice,dst);
          return;
        }
        if (optimize) {
          if (auto* fc = dyn_cast<FCmpInst>(choice->getCondition());
              fc && fc->getOperand(0)->getType()->isFloatTy() &&
              !CmpInst::isUnordered(fc->getPredicate())) {
            int cond = -1;
            switch (fc->getPredicate()) {
              case CmpInst::FCMP_OEQ: cond = 0; break;
              case CmpInst::FCMP_OLT: cond = 2; break;
              case CmpInst::FCMP_OGT: cond = 3; break;
              case CmpInst::FCMP_OGE: cond = 4; break;
              case CmpInst::FCMP_OLE: cond = 5; break;
              default: break;
            }
            if (cond >= 0) {
              auto x = value(fc->getOperand(0)), y = value(fc->getOperand(1));
              fn.emit("CMP", {x, y, cond, 2});
              fn.emit("SEL", {dst, yes, no, 3});
              values.emplace(choice, dst);
              return;
            }
          }
        }
        auto done = nextLabel++;
        fn.emit("ADDI",{dst,no,0});
        branchIf(choice->getCondition(),false,done);
        fn.emit("ADDI",{dst,yes,0});
        fn.label(done);
        values.emplace(choice,dst);
        return;
      }
      return selectAddress(*choice);
    }
    if (optimize && optScalarPostRA &&
        (inst.getOpcode() == llvm::Instruction::UDiv ||
         inst.getOpcode() == llvm::Instruction::URem) &&
        inst.getType()->isIntegerTy(32)) {
      if (auto* ci = dyn_cast<ConstantInt>(inst.getOperand(1))) {
        uint64_t d = ci->getZExtValue();
        if (d >= 3 && (d & (d - 1)) != 0) {
          // Exact 32-bit unsigned division by constant d via 64-bit MUL + SHRI:
          // Find shift S in [32..63] and M = ceil(2^S / d) such that for all x in [0, 2^32-1]:
          //   x * M < 2^64  and  (2^32 - 1) * (M * d - 2^S) < 2^S.
          unsigned bestS = 0;
          uint64_t bestM = 0;
          for (unsigned s = 32; s <= 63; ++s) {
            __uint128_t pow2 = __uint128_t(1) << s;
            __uint128_t m = (pow2 + d - 1) / d;
            __uint128_t maxProd = __uint128_t(0xffffffffULL) * m;
            __uint128_t err = __uint128_t(0xffffffffULL) * (m * d - pow2);
            if (maxProd < (__uint128_t(1) << 64) && err < pow2) {
              bestS = s;
              bestM = uint64_t(m);
              break;
            }
          }
          if (bestS != 0) {
            auto x = extend(inst.getOperand(0), false);
            auto mReg = materialize(bestM, false);
            auto q = fn.temp();
            fn.emit("MUL", {q, x, mReg});
            fn.emit("SHRI", {q, int64_t(bestS), 1});
            if (inst.getOpcode() == llvm::Instruction::UDiv) {
              values.emplace(&inst, q);
            } else {
              auto prod = fn.temp(), rem = fn.temp();
              if (immediateMul && d <= 2047)
                fn.emit("MULI", {prod, q, int64_t(d)});
              else
                fn.emit("MUL", {prod, q, materialize(d, false)});
              fn.emit("SUB", {rem, x, prod});
              values.emplace(&inst, rem);
            }
            return;
          }
        }
      }
    }
    if (optimize && divRem(inst)) return;
    if (inst.getOpcode() == llvm::Instruction::SDiv) return signedOp(inst,"DIV");
    if (inst.getOpcode() == llvm::Instruction::SRem) return signedOp(inst,"REM");
    if (inst.getOpcode()==llvm::Instruction::UDiv || inst.getOpcode()==llvm::Instruction::URem) {
      auto* ty = inst.getType();
      bool isRem = inst.getOpcode() == llvm::Instruction::URem;
      if (ty->isIntegerTy(8) || ty->isIntegerTy(16) || ty->isIntegerTy(32) ||
          (isRem && ty->isIntegerTy(64))) {
        auto dst = fn.temp();
        auto x = extend(inst.getOperand(0), false);
        auto y = extend(inst.getOperand(1), false);
        std::string op = isRem ? "REM" : "DIV";
        if (ty->isIntegerTy(64)) fn.emit(op, {dst, x, y, 1});
        else fn.emit(op, {dst, x, y});
        if (!ty->isIntegerTy(64) && !ty->isIntegerTy(32))
          fn.emit("ZEROEXT", {dst, dst, scalarWidth(ty)});
        values.emplace(&inst, dst);
        return;
      }
    }
    auto matchScaledGep = [](const Value* ptr, const DataLayout& dl, unsigned width)
        -> std::pair<const Value*, const Value*> {
      auto* gep = dyn_cast<GetElementPtrInst>(ptr);
      if (!gep) return {nullptr, nullptr};
      const Value* idx = nullptr;
      if (gep->getNumIndices() == 1) {
        idx = gep->getOperand(1);
      } else if (gep->getNumIndices() == 2) {
        auto* c0 = dyn_cast<ConstantInt>(gep->getOperand(1));
        if (c0 && c0->isZero()) idx = gep->getOperand(2);
      }
      if (!idx || isa<ConstantInt>(idx) || !idx->getType()->isIntegerTy(64))
        return {nullptr, nullptr};
      if (dl.getTypeAllocSize(gep->getResultElementType()) != (uint64_t{1} << width))
        return {nullptr, nullptr};
      return {gep->getPointerOperand(), idx};
    };
    if (auto* store = dyn_cast<StoreInst>(&inst)) {
      auto* v = store->getValueOperand();
      auto* ty = v->getType();
      unsigned width = scalarWidth(ty);
      if (store->getPointerAddressSpace() == 0) {
        require(store->isSimple(), "unsupported stack store");
        auto val = ty->isIntegerTy(1) ? materializeBool(v) : value(v);
        if (ascendc && optimize) {
          auto [baseP, idxV] = matchScaledGep(store->getPointerOperand(),
                                              store->getModule()->getDataLayout(), width);
          if (baseP) {
            fn.emit("ST", {val, value(baseP), value(idxV), width});
            return;
          }
        }
        fn.emit("ST_IO", {val, value(store->getPointerOperand()), 0, width});
        return;
      }
      bool counter = store->getPointerAddressSpace()==11;
      if (counter) require(!store->isAtomic() && ty->isIntegerTy(32) &&
                           store->getAlign().value()>=4, "invalid mixed counter store");
      require((store->isSimple() || counter || (ascendc && !store->isAtomic())) &&
              (!ty->isPointerTy() || store->getPointerAddressSpace() == 1),
              "unsupported scalar store");
      if (store->getPointerAddressSpace() == 1) {
        require(store->getAlign().value() >= (1u << width), "unaligned GM store");
        auto val = ty->isIntegerTy(1) ? materializeBool(v) : value(v);
        if (ascendc && optimize) {
          const Value* ptrOp = store->getPointerOperand();
          int64_t immOff = 0;
          if (auto* gep = dyn_cast<GetElementPtrInst>(ptrOp)) {
            APInt apOff(64, 0);
            if (gep->accumulateConstantOffset(store->getModule()->getDataLayout(), apOff)) {
              int64_t o = apOff.getSExtValue();
              if (o >= -2048 && o <= 2047) {
                ptrOp = gep->getPointerOperand();
                immOff = o;
              }
            } else if (auto [baseP, idxV] = matchScaledGep(ptrOp, store->getModule()->getDataLayout(), width);
                       baseP) {
              fn.emit("ST", {val, value(baseP), value(idxV), width});
              return;
            }
          }
          fn.emit("ST_IO", {val, value(ptrOp), immOff, width});
        } else {
          fn.emit("ST", {val,value(store->getPointerOperand()),materialize(0),width});
        }
        return;
      }
      auto [base, off] = address(store->getPointerOperand(), 1u << width);
      // 04 emits selector zero for a raw all-zero word. Test the
      // representation so that -0.0 retains its sign bit.
      if (width == 2 && immediateZero && (isa<ConstantInt>(v) || isa<ConstantFP>(v)) && literal(v) == 0) {
        scratch.reset();
        fn.emit("STI_IO_B32", {0,base,off,0});
      } else {
        auto val = ty->isIntegerTy(1) ? materializeBool(v) : value(v);
        fn.emit("ST_IO", {val,base,off,width});
      }
      return;
    }
    auto d = fn.temp();
    if (auto* slot = dyn_cast<AllocaInst>(&inst)) {
      uint64_t off = allocaOffsets.at(slot);
      if (off <= 4095) fn.emit("ADDI", {d, 29, int64_t(off)});
      else fn.emit("ADD", {d, 29, materialize(off, false)});
      values.emplace(&inst, d);
      return;
    }
    if (auto* load = dyn_cast<LoadInst>(&inst)) {
      unsigned width = scalarWidth(load->getType());
      if (load->getPointerAddressSpace() == 0) {
        require(load->isSimple(), "unsupported stack load");
        if (auto* slot = dyn_cast<AllocaInst>(load->getPointerOperand())) {
          const DataLayout& dl = load->getModule()->getDataLayout();
          require(dl.getTypeStoreSize(load->getType()) <= dl.getTypeAllocSize(slot->getAllocatedType()),
                  "out-of-bounds stack load");
        }
        if (ascendc && optimize) {
          if (auto [baseP, idxV] = matchScaledGep(load->getPointerOperand(),
                                                  load->getModule()->getDataLayout(), width);
              baseP) {
            fn.emit("LD", {d, value(baseP), value(idxV), width});
            values.emplace(&inst, d);
            return;
          }
        }
        fn.emit("LD_IO", {d, value(load->getPointerOperand()), 0, width});
        values.emplace(&inst, d);
        return;
      }
      if (load->getPointerAddressSpace()==11)
        require(load->getType()->isIntegerTy(32) && load->getAlign().value()>=4,
                "invalid mixed counter load");
      bool wideGM = width==3 && load->getPointerAddressSpace()==1;
      bool volatileGM = load->getPointerAddressSpace() == 1 && load->isVolatile() && !load->isAtomic();
      require((load->isSimple() || volatileGM) &&
              (!load->getType()->isPointerTy() || load->getPointerAddressSpace() == 1),
              "unsupported scalar load");
      if (load->getPointerAddressSpace() == 1) {
        // Some indexed GM tables only guarantee four-byte alignment.
        // Read the exact eight bytes with two aligned words, never by
        // issuing a misaligned LD.b64. Atomic and volatile accesses must
        // preserve their original width and transaction count.
        if (wideGM && load->isSimple() && load->getAlign().value()==4 &&
            isa<GetElementPtrInst>(load->getPointerOperand()) &&
            load->getModule()->getDataLayout().isLittleEndian()) {
          auto base = value(load->getPointerOperand());
          auto zero = materialize(0), upper = fn.temp(), addr = fn.temp();
          fn.emit("ADDI",{addr,base,4});
          fn.emit("LD",{d,base,zero,2});
          fn.emit("LD",{upper,addr,zero,2});
          fn.emit("ZEROEXT",{d,d,2});
          fn.emit("SHLI",{upper,32,3});
          fn.emit("OR",{d,d,upper});
          values.emplace(load,d);
          return;
        }
        require(load->getAlign().value() >= (1u << width), "unaligned GM load");
        if (ascendc && optimize) {
          const Value* ptrOp = load->getPointerOperand();
          int64_t immOff = 0;
          if (auto* gep = dyn_cast<GetElementPtrInst>(ptrOp)) {
            APInt apOff(64, 0);
            if (gep->accumulateConstantOffset(load->getModule()->getDataLayout(), apOff)) {
              int64_t o = apOff.getSExtValue();
              if (o >= -2048 && o <= 2047) {
                ptrOp = gep->getPointerOperand();
                immOff = o;
              }
            } else if (auto [baseP, idxV] = matchScaledGep(ptrOp, load->getModule()->getDataLayout(), width);
                       baseP) {
              fn.emit("LD", {d, value(baseP), value(idxV), width});
              values.emplace(&inst, d);
              return;
            }
          }
          fn.emit("LD_IO", {d, value(ptrOp), immOff, width});
        } else {
          auto base = value(load->getPointerOperand());
          fn.emit("LD",{d,base,materialize(0),width});
        }
      } else {
        auto [base, off] = address(load->getPointerOperand(), 1u << width);
        if (width==3) require(load->getAlign().value() >= 8,
                            "unaligned UB i64 load");
        fn.emit("LD_IO", {d,base,off,width});
      }
    } else if (auto* gep = dyn_cast<GetElementPtrInst>(&inst)) {
      if (!ascendc && !cube && gep->getPointerAddressSpace()==2) {
        auto* move = gep->hasOneUse() ? dyn_cast<CallInst>(*gep->user_begin()) : nullptr;
        auto* shift = gep->getNumIndices()==1 ? dyn_cast<BinaryOperator>(gep->getOperand(1)) : nullptr;
        auto* lane = shift ? dyn_cast<CallInst>(shift->getOperand(0)) : nullptr;
        require(move && move->getCalledFunction() &&
                move->getCalledFunction()->getName()=="llvm.hivm.MOV.UB.TO.L1.v310" &&
                move->arg_size()==3 && move->getArgOperand(0)==gep &&
                gep->getSourceElementType()->isIntegerTy(8) &&
                shift && (scaledL1Offset(shift) ||
                (shift->getOpcode()==llvm::Instruction::Shl && shift->getType()->isIntegerTy(64) &&
                literal(shift->getOperand(1))<19 && lane && lane->getCalledFunction() &&
                lane->getCalledFunction()->getName()=="llvm.hivm.GET.SUBBLOCKID" && lane->arg_empty())),
                "expected checked L1 subblock index");
        fn.emit("ADD",{d,value(gep->getPointerOperand()),value(shift)});
        values.emplace(&inst,d);
        return;
      }
      bool dynamicUB = !cube && gep->getPointerAddressSpace()==6 && (ascendc || proveUBIndex(*gep,1,1));
      if (!cube && gep->getPointerAddressSpace()==6 && !dynamicUB) {
        checkUBIndex(*gep,1,1);
        fn.emit("ADD",{d,materialize(ub(gep->getPointerOperand())),value(gep->getOperand(1))});
        values.emplace(&inst,d);
        return;
      }
      if (!ascendc && cube && gep->getPointerAddressSpace()==2 &&
          llvm::any_of(gep->users(), [](const User* u) {
            auto* c = dyn_cast<CallInst>(u);
            if (!c || !c->getCalledFunction()) return false;
            auto op = cubeOp(c->getCalledFunction()->getName());
            return op == CubeOp::ND2NZ16 || op == CubeOp::ND2NZ8;
          })) {
        checkL1Row(*gep);
        fn.emit("ADD", {d,value(gep->getPointerOperand()),value(gep->getOperand(1))});
        values.emplace(&inst,d);
        return;
      }
      bool generalGep = gep->getPointerAddressSpace() == 0 ||
                        ((gep->getPointerAddressSpace() == 1 ||
                          (ascendc && (gep->getPointerAddressSpace() == 6 ||
                                       gep->getPointerAddressSpace() == 2 ||
                                       (cube && gep->getPointerAddressSpace() >= 2 &&
                                        gep->getPointerAddressSpace() <= 5)))) &&
                         (gep->getNumIndices() != 1 ||
                          gep->getSourceElementType()->isPointerTy() ||
                          gep->getSourceElementType()->isAggregateType()));
      if (generalGep) {
        const DataLayout& dl = gep->getModule()->getDataLayout();
        Operand cur = value(gep->getPointerOperand());
        int64_t constOff = 0;
        bool copied = false;
        for (auto gti = gep_type_begin(*gep), gte = gep_type_end(*gep); gti != gte; ++gti) {
          Value* idx = gti.getOperand();
          if (StructType* st = gti.getStructTypeOrNull()) {
            unsigned field = cast<ConstantInt>(idx)->getZExtValue();
            constOff += int64_t(dl.getStructLayout(st)->getElementOffset(field));
            continue;
          }
          uint64_t elemSize = dl.getTypeAllocSize(gti.getIndexedType());
          if (auto* c = dyn_cast<ConstantInt>(idx)) {
            constOff += c->getSExtValue() * int64_t(elemSize);
            continue;
          }
          if (!elemSize) continue;
          auto step = fn.temp();
          if (idx->getType()->isIntegerTy(64)) fn.emit("ADDI", {step, value(idx), 0});
          else fn.emit("SIGNEXT", {step, value(idx), scalarWidth(idx->getType())});
          if (elemSize > 1) {
            if ((elemSize & (elemSize - 1)) == 0)
              fn.emit("SHLI", {step, int64_t(__builtin_ctzll(elemSize)), 3});
            else if (elemSize <= 2047)
              fn.emit("MULI", {step, step, int64_t(elemSize)});
            else
              fn.emit("MUL", {step, step, materialize(elemSize)});
          }
          auto next = fn.temp();
          fn.emit("ADD", {next, cur, step});
          cur = next;
          copied = true;
        }
        if (constOff > 0 && constOff <= 4095) fn.emit("ADDI", {d, cur, constOff});
        else if (constOff < 0 && -constOff <= 4095) fn.emit("SUBI", {d, cur, -constOff});
        else if (constOff != 0) fn.emit("ADD", {d, cur, materialize(uint64_t(constOff))});
        else if (copied) d = cur;
        else fn.emit("ADDI", {d, cur, 0});
        values.emplace(&inst, d);
        return;
      }
      require(gep->getNumIndices()==1, "expected a single integer GM index");
      auto* idx = gep->getOperand(1);
      bool cubeLocalGep = (cube && ((gep->getPointerAddressSpace() >= 2 && gep->getPointerAddressSpace() <= 5) ||
                                    (ascendc && gep->getPointerAddressSpace() == 6))) ||
                          (ascendc && gep->getPointerAddressSpace() == 2);
      require((dynamicUB || cubeLocalGep || gep->getPointerAddressSpace() == 1) &&
              (idx->getType()->isIntegerTy(32) || idx->getType()->isIntegerTy(64)),
              "expected a single integer GM index");
      Type* t = gep->getSourceElementType();
      require(t->isIntegerTy(8) || t->isIntegerTy(16) || t->isIntegerTy(32) ||
              t->isIntegerTy(64) || t->isFloatTy() || t->isHalfTy() || t->isBFloatTy(),
              "unsupported GM element type");
      unsigned bytes = t->getScalarSizeInBits()/8;
      unsigned shift = bytes == 8 ? 3 : bytes == 4 ? 2 : bytes == 2 ? 1 : 0;
      if (optimize && !shift && idx->getType()->isIntegerTy(64) &&
          isa<ConstantPointerNull>(gep->getPointerOperand())) {
        values.emplace(&inst, value(idx));
        return;
      }
      auto base = value(gep->getPointerOperand());
      if (auto* c = dyn_cast<ConstantInt>(idx)) {
        uint64_t delta = uint64_t(c->getSExtValue()) << shift;
        if (delta <= 4095) fn.emit("ADDI", {d,base,int64_t(delta)});
        else fn.emit("ADD", {d,base,materialize(delta)});
      } else if (optimize && !shift && idx->getType()->isIntegerTy(64)) {
        // An i64 byte displacement already has the exact addressing width.
        fn.emit("ADD", {d,base,value(idx)});
      } else {
        if (idx->getType()->isIntegerTy(32)) fn.emit("SIGNEXT", {d,value(idx),2});
        else fn.emit("ADDI", {d,value(idx),0});
        if (shift) fn.emit("SHLI", {d,shift});
        fn.emit("ADD", {d,base,d});
      }
    } else if (auto* cast = dyn_cast<CastInst>(&inst)) {
      if (isa<BitCastInst>(cast) &&
          ((cast->getSrcTy()->isIntegerTy(32) && cast->getDestTy()->isFloatTy()) ||
           (cast->getSrcTy()->isFloatTy() && cast->getDestTy()->isIntegerTy(32)) ||
           (cast->getSrcTy()->isIntegerTy(16) && (cast->getDestTy()->isHalfTy() || cast->getDestTy()->isBFloatTy())) ||
           ((cast->getSrcTy()->isHalfTy() || cast->getSrcTy()->isBFloatTy()) && cast->getDestTy()->isIntegerTy(16)) ||
           (cast->getSrcTy()->isIntegerTy(64) && cast->getDestTy()->isDoubleTy()) ||
           (cast->getSrcTy()->isDoubleTy() && cast->getDestTy()->isIntegerTy(64)))) {
        values.emplace(&inst,value(cast->getOperand(0)));
        return;
      }
      if (auto* p2i = dyn_cast<PtrToIntInst>(cast)) {
        unsigned space = p2i->getPointerAddressSpace();
        if (space == 0 || space == 1 || space == 2 || space == 3 || space == 4 || space == 5 || space == 6) {
          auto src = value(p2i->getOperand(0));
          if (p2i->getDestTy()->isIntegerTy(64)) values.emplace(&inst, src);
          else {
            fn.emit("ZEROEXT", {d, src, scalarWidth(p2i->getDestTy())});
            values.emplace(&inst, d);
          }
          return;
        }
      }
      if (auto* ptr = dyn_cast<IntToPtrInst>(cast); ptr && ptr->getAddressSpace()==11) {
        require(mixedCounter(*ptr), "unproven mixed counter address");
        values.emplace(&inst,value(ptr->getOperand(0)));
        return;
      }
      if (auto* ptr = dyn_cast<IntToPtrInst>(cast); ptr &&
          (ptr->getAddressSpace()==0 || ptr->getAddressSpace()==1)) {
        values.emplace(&inst, extend(ptr->getOperand(0), false));
        return;
      }
      if (cube && isa<IntToPtrInst>(cast)) {
        auto* ptr = llvm::cast<IntToPtrInst>(cast);
        unsigned space = ptr->getAddressSpace();
        require(space >= 2 && space <= 5 && ptr->getSrcTy()->isIntegerTy(64),
                "unproven Cube tile address");
        if (!ascendc && mixedEntry && (space == 2 || space == 5) &&
            (isa<PHINode>(ptr->getOperand(0)) || isa<SelectInst>(ptr->getOperand(0)))) {
          if (!validCubeTileCast(*ptr)) {
            std::string detail;
            raw_string_ostream os(detail);
            cast->print(os);
            require(false, "unproven Cube tile address " + os.str());
          }
        }
        values.emplace(&inst,value(ptr->getOperand(0)));
        return;
      }
      if (isa<SIToFPInst>(cast) && cast->getDestTy()->isFloatTy() &&
          (cast->getSrcTy()->isIntegerTy(8) || cast->getSrcTy()->isIntegerTy(16) ||
           cast->getSrcTy()->isIntegerTy(32))) {
        // CONV.s322f32 on dav-c310, e.g. 0x021a4585 for X13, X4.
        auto src = cast->getSrcTy()->isIntegerTy(32) ? value(cast->getOperand(0))
                                                     : extend(cast->getOperand(0), true);
        fn.emit("CONV",{d,src,5});
        values.emplace(&inst,d);
        return;
      }
      if (isa<UIToFPInst>(cast) && cast->getDestTy()->isFloatTy() &&
          (cast->getSrcTy()->isIntegerTy(8) || cast->getSrcTy()->isIntegerTy(16) ||
           cast->getSrcTy()->isIntegerTy(32))) {
        auto src = extend(cast->getOperand(0), false);
        if (!cast->getSrcTy()->isIntegerTy(32)) {
          fn.emit("CONV", {d, src, 5});
        } else {
          // Exact IEEE-754 u32 -> f32 via s322f32:
          // if u < 2^31: s322f32(u); else: s322f32((u >> 1) | (u & 1)) * 2.0f.
          auto hi = fn.temp(), lo = fn.temp(), half = fn.temp();
          auto isLarge = nextLabel++, done = nextLabel++;
          fn.emit("CMP", {src, materialize(0x80000000ULL), 4, 1}); // UGE
          fn.jump(isLarge, true);
          fn.emit("CONV", {d, src, 5});
          fn.jump(done, false);
          fn.label(isLarge);
          fn.emit("ADDI", {hi, src, 0});
          fn.emit("SHRI", {hi, 1, 1});
          fn.emit("AND", {lo, src, materialize(1)});
          fn.emit("OR", {hi, hi, lo});
          fn.emit("CONV", {half, hi, 5});
          fn.emit("ADD", {d, half, half, 2});
          fn.label(done);
        }
        values.emplace(&inst, d);
        return;
      }
      if (isa<FPToSIInst>(cast) && cast->getSrcTy()->isFloatTy() &&
          (cast->getDestTy()->isIntegerTy(8) || cast->getDestTy()->isIntegerTy(16) ||
           cast->getDestTy()->isIntegerTy(32))) {
        // CONV.f322s32z on dav-c310, e.g. 0x021ce583 for X14, X14.
        fn.emit("CONV",{d,value(cast->getOperand(0)),3});
        fn.emit("ZEROEXT",{d,d,scalarWidth(cast->getDestTy())});
        values.emplace(&inst,d);
        return;
      }
      if (isa<FPToUIInst>(cast) && cast->getSrcTy()->isFloatTy() &&
          (cast->getDestTy()->isIntegerTy(8) || cast->getDestTy()->isIntegerTy(16) ||
           cast->getDestTy()->isIntegerTy(32))) {
        auto src = value(cast->getOperand(0));
        if (!cast->getDestTy()->isIntegerTy(32)) {
          fn.emit("CONV", {d, src, 3});
          fn.emit("ZEROEXT", {d, d, scalarWidth(cast->getDestTy())});
        } else {
          // Exact IEEE-754 f32 -> u32 via f322s32z:
          // if x >= 2^31 (0x4f000000): f322s32z(x - 2^31) | 0x80000000; else: f322s32z(x).
          auto adj = fn.temp();
          auto isLarge = nextLabel++, done = nextLabel++;
          auto two31 = materialize(0x4f000000ULL);
          fn.emit("CMP", {src, two31, 4, 2}); // FCMP_OGE
          fn.jump(isLarge, true);
          fn.emit("CONV", {d, src, 3});
          fn.emit("ZEROEXT", {d, d, 2});
          fn.jump(done, false);
          fn.label(isLarge);
          fn.emit("SUB", {adj, src, two31, 2});
          fn.emit("CONV", {d, adj, 3});
          fn.emit("OR", {d, d, materialize(0x80000000ULL)});
          fn.emit("ZEROEXT", {d, d, 2});
          fn.label(done);
        }
        values.emplace(&inst, d);
        return;
      }
      bool trunc = isa<TruncInst>(cast);
      if (trunc && cast->getDestTy()->isIntegerTy(1)) {
        for (const User* u : cast->users()) {
          if (auto* sel = dyn_cast<SelectInst>(u); sel && sel->getCondition() == cast && !alternatingSelect(sel)) {
            for (const User* su : sel->users()) {
              if (auto* c = dyn_cast<CallInst>(su); c && c->getCalledFunction()) {
                auto n = c->getCalledFunction()->getName();
                require(n != "llvm.hivm.SET.FLAG.REG" && n != "llvm.hivm.WAIT.FLAG.REG",
                        "unsupported low-bit predicate");
              }
            }
          }
        }
        fn.emit("AND",{d,value(cast->getOperand(0)),materialize(1)});
        values.emplace(&inst,d);
        return;
      }
      if (isa<ZExtInst>(cast) && cast->getSrcTy()->isIntegerTy(1)) {
        values.emplace(&inst, materializeBool(cast->getOperand(0)));
        return;
      }
      if (isa<SExtInst>(cast) && cast->getSrcTy()->isIntegerTy(1)) {
        fn.emit("NEG", {d, materializeBool(cast->getOperand(0))});
        if (!cast->getDestTy()->isIntegerTy(64))
          fn.emit("ZEROEXT", {d, d, scalarWidth(cast->getDestTy())});
        values.emplace(&inst, d);
        return;
      }
      if (isa<ZExtInst>(cast) && cast->getSrcTy()->isIntegerTy() && cast->getDestTy()->isIntegerTy()) {
        if (cast->getSrcTy()->isIntegerTy(32) && cast->getDestTy()->isIntegerTy(64) &&
            boundedStreamCount(cast->getOperand(0))) {
          values.emplace(&inst, value(cast->getOperand(0)));
          return;
        }
        fn.emit("ZEROEXT", {d, value(cast->getOperand(0)), scalarWidth(cast->getSrcTy())});
        values.emplace(&inst, d);
        return;
      }
      if (isa<SExtInst>(cast) && cast->getSrcTy()->isIntegerTy() && cast->getDestTy()->isIntegerTy()) {
        fn.emit("SIGNEXT", {d, value(cast->getOperand(0)), scalarWidth(cast->getSrcTy())});
        if (!cast->getDestTy()->isIntegerTy(64))
          fn.emit("ZEROEXT", {d, d, scalarWidth(cast->getDestTy())});
        values.emplace(&inst, d);
        return;
      }
      if (trunc && cast->getSrcTy()->isIntegerTy() && cast->getDestTy()->isIntegerTy()) {
        fn.emit("ZEROEXT", {d, value(cast->getOperand(0)), scalarWidth(cast->getDestTy())});
        values.emplace(&inst, d);
        return;
      }
      require(false, "unsupported scalar cast");
    } else if (auto* uop = dyn_cast<UnaryOperator>(&inst)) {
      require(uop->getOpcode() == llvm::Instruction::FNeg, "unsupported unary instruction");
      Type* t = uop->getType();
      uint64_t signBit = t->isFloatTy() ? 0x80000000ULL :
                         t->isDoubleTy() ? 0x8000000000000000ULL :
                         (t->isHalfTy() || t->isBFloatTy()) ? 0x8000ULL : 0;
      require(signBit != 0, "unsupported fneg type");
      fn.emit("XOR", {d, value(uop->getOperand(0)), materialize(signBit)});
    } else if (auto* op = dyn_cast<BinaryOperator>(&inst)) {
      if (rebuildPhase(op)) return;
      if (op->getType()->isIntegerTy(1)) {
        if (optimize && op->getOpcode() == llvm::Instruction::Xor) {
          const Value* a = op->getOperand(0);
          const Value* b = op->getOperand(1);
          if (isa<ConstantInt>(a)) std::swap(a, b);
          if (auto* c = dyn_cast<ConstantInt>(b); c && c->isOne()) {
            if (auto mb = matchMaskedBitCmp(a)) {
              auto bit = value(mb->first);
              if (mb->second) {
                values.emplace(&inst, bit);
                return;
              }
              fn.emit("XOR", {d, bit, materialize(1)});
              values.emplace(&inst, d);
              return;
            }
          }
        }
        auto x = materializeBool(op->getOperand(0));
        auto y = materializeBool(op->getOperand(1));
        if (op->getOpcode() == llvm::Instruction::And) fn.emit("AND", {d, x, y});
        else if (op->getOpcode() == llvm::Instruction::Or) fn.emit("OR", {d, x, y});
        else if (op->getOpcode() == llvm::Instruction::Xor) fn.emit("XOR", {d, x, y});
        else require(false, "unsupported i1 arithmetic");
        values.emplace(&inst, d);
        return;
      }
      if (op->getType()->isIntegerTy(64) || op->getType()->isIntegerTy(32) ||
          op->getType()->isIntegerTy(16) || op->getType()->isIntegerTy(8)) {
        static const std::map<unsigned,std::string> alu = {
            {llvm::Instruction::Add,"ADD"}, {llvm::Instruction::Sub,"SUB"},
            {llvm::Instruction::Mul,"MUL"}, {llvm::Instruction::And,"AND"},
            {llvm::Instruction::Or,"OR"}, {llvm::Instruction::Xor,"XOR"}};
        bool narrow = !op->getType()->isIntegerTy(64);
        unsigned narrowWidth = narrow ? scalarWidth(op->getType()) : 3;
        unsigned bitWidth = op->getType()->getIntegerBitWidth();
        auto x = value(op->getOperand(0));
        auto* y = op->getOperand(1);
        if (boundedStreamCount(op) && op->getOpcode()==llvm::Instruction::And &&
            isa<ConstantInt>(y)) {
          auto mask = literal(y);
          if (!(mask & (mask+1)) && streamRange(op->getOperand(0)).max<=mask) {
            values.emplace(&inst,x);
            return;
          }
        }
        if (optimize && redundantTileMask(*op)) {
          values.emplace(&inst, x);
          return;
        }
        if (op->isShift()) {
          bool left = op->getOpcode() == llvm::Instruction::Shl;
          bool sign = op->getOpcode() == llvm::Instruction::AShr;
          if (narrow) fn.emit(sign ? "SIGNEXT" : "ZEROEXT", {d,x,narrowWidth});
          else {
            // A fresh SPR read has a private register. Reuse it only if
            // every visit to this shift executes the read first.
            auto* read = dyn_cast<CallInst>(op->getOperand(0));
            if (optimize && read && read->hasOneUse() && read->getCalledFunction() &&
                read->getCalledFunction()->getName()=="llvm.hivm.GET.SUBBLOCKID" &&
                (read->getParent()==op->getParent() ||
                 op->getParent()->getSinglePredecessor()==read->getParent()))
              d = x;
            else {
              if (optimize) ++fn.group;
              fn.emit("ADDI", {d,x,0});
              if (optimize) ++fn.group;
            }
          }
          int mode = left ? 3 : sign ? 0 : 1;
          if (auto* c = dyn_cast<ConstantInt>(y)) {
            require(c->getZExtValue() < bitWidth, "shift out of range");
            fn.emit(left ? "SHLI" : "SHRI", {d,int64_t(c->getZExtValue()),mode});
          } else fn.emit(left ? "SHL" : "SHR", {d,value(y),mode});
        } else {
          require(alu.count(op->getOpcode()), "unsupported integer operation");
          bool add = op->getOpcode() == llvm::Instruction::Add;
          bool sub = op->getOpcode() == llvm::Instruction::Sub;
          bool mul = op->getOpcode() == llvm::Instruction::Mul;
          if (optimize && (add || sub) && isa<ConstantInt>(y) && literal(y) <= 4095)
            fn.emit(add ? "ADDI" : "SUBI", {d,x,int64_t(literal(y))});
          else if (optimize && immediateMul && mul && isa<ConstantInt>(y) &&
                   llvm::cast<ConstantInt>(y)->getSExtValue() >= -2048 &&
                   llvm::cast<ConstantInt>(y)->getSExtValue() <= 2047)
            fn.emit("MULI", {d,x,llvm::cast<ConstantInt>(y)->getSExtValue()});
          else if (optimize && immediateMul && mul && !narrow && isa<ConstantInt>(y) &&
                   llvm::cast<ConstantInt>(y)->getValue().isPowerOf2()) {
            ++fn.group;
            fn.emit("ADDI", {d,x,0});
            ++fn.group;
            fn.emit("SHLI", {d,int64_t(llvm::cast<ConstantInt>(y)->getValue().logBase2()),3});
          }
          else if (optimize && op->getOpcode() == llvm::Instruction::Or &&
                   [&]() -> bool {
                     // Pattern 0a (i32 or i64): or(base, shl(1, bit)) -> ADDI d, base, 0; SBITSET1 d, bit
                     auto tryBitSet = [&](const Value* base, const Value* ins) -> bool {
                       if (auto* sh = dyn_cast<BinaryOperator>(ins);
                           sh && sh->getOpcode() == llvm::Instruction::Shl &&
                           isa<ConstantInt>(sh->getOperand(0)) &&
                           llvm::cast<ConstantInt>(sh->getOperand(0))->getZExtValue() == 1 &&
                           !isa<ConstantInt>(sh->getOperand(1))) {
                         if (op->getType()->isIntegerTy(64) || op->getType()->isIntegerTy(32)) {
                           fn.emit("ADDI", {d, value(base), 0});
                           fn.emit("SBITSET1", {d, value(sh->getOperand(1))});
                           return true;
                         }
                       }
                       // Pattern 0b (i64): or(base, 1ULL << k) for k >= 16 -> MOVI bit, k; SBITSET1 d, bit
                       if (!narrow) {
                         if (auto* ci = dyn_cast<ConstantInt>(ins)) {
                           uint64_t m = ci->getZExtValue();
                           if (m > 65535ULL && (m & (m - 1)) == 0) {
                             int64_t bit = int64_t(__builtin_ctzll(m));
                             fn.emit("ADDI", {d, value(base), 0});
                             fn.emit("SBITSET1", {d, materialize(uint64_t(bit))});
                             return true;
                           }
                         }
                       }
                       return false;
                     };
                     if (tryBitSet(op->getOperand(0), op->getOperand(1)) ||
                         tryBitSet(op->getOperand(1), op->getOperand(0)))
                       return true;
                     if (narrow) return false;
                     auto fieldMask = [](unsigned pos, unsigned w) -> uint64_t {
                       return (w == 64 ? ~uint64_t(0) : ((uint64_t(1) << w) - 1)) << pos;
                     };
                     std::function<bool(const Value*, uint64_t, unsigned)> bitsZero =
                         [&](const Value* v, uint64_t mask, unsigned depth) -> bool {
                       if (!mask) return true;
                       if (auto* ci = dyn_cast<ConstantInt>(v)) return (ci->getZExtValue() & mask) == 0;
                       if (auto* z = dyn_cast<ZExtInst>(v)) {
                         unsigned bw = z->getSrcTy()->getIntegerBitWidth();
                         uint64_t possible = bw >= 64 ? ~uint64_t(0) : ((uint64_t(1) << bw) - 1);
                         return (possible & mask) == 0;
                       }
                       if (auto* b = dyn_cast<BinaryOperator>(v)) {
                         if (b->getOpcode() == llvm::Instruction::And) {
                           if (auto* ci = dyn_cast<ConstantInt>(b->getOperand(1)))
                             return (ci->getZExtValue() & mask) == 0;
                         } else if (b->getOpcode() == llvm::Instruction::Shl) {
                           if (auto* ci = dyn_cast<ConstantInt>(b->getOperand(1))) {
                             uint64_t s = ci->getZExtValue();
                             if (s < 64) {
                               uint64_t possible = (~uint64_t(0)) << s;
                               return (possible & mask) == 0;
                             }
                           }
                         } else if (b->getOpcode() == llvm::Instruction::LShr) {
                           if (auto* ci = dyn_cast<ConstantInt>(b->getOperand(1))) {
                             uint64_t s = ci->getZExtValue();
                             if (s < 64) {
                               uint64_t possible = (~uint64_t(0)) >> s;
                               return (possible & mask) == 0;
                             }
                           }
                         } else if (b->getOpcode() == llvm::Instruction::Or && depth < 4) {
                           return bitsZero(b->getOperand(0), mask, depth + 1) &&
                                  bitsZero(b->getOperand(1), mask, depth + 1);
                         }
                       }
                       return false;
                     };
                     auto matchNarrow = [](const Value* v, unsigned maxW) -> std::pair<const Value*, unsigned> {
                       if (auto* z = dyn_cast<ZExtInst>(v)) {
                         unsigned bw = z->getSrcTy()->getIntegerBitWidth();
                         if (bw >= 1 && bw <= maxW && !isa<ConstantInt>(z->getOperand(0)) &&
                             z->getSrcTy()->isIntegerTy() && bw >= 8)
                           return {z->getOperand(0), bw};
                       }
                       if (auto* a = dyn_cast<BinaryOperator>(v); a && a->getOpcode() == llvm::Instruction::And) {
                         if (auto* ci = dyn_cast<ConstantInt>(a->getOperand(1))) {
                           uint64_t m = ci->getZExtValue();
                           if (m > 0 && (m & (m + 1)) == 0) {
                             unsigned w = unsigned(__builtin_ctzll(m + 1));
                             if (w >= 1 && w <= maxW && !isa<ConstantInt>(a->getOperand(0)))
                               return {a->getOperand(0), w};
                           }
                         }
                       }
                       return {nullptr, 0};
                     };
                     auto trySide = [&](const Value* base, const Value* ins) -> bool {
                       // Pattern 1: or(base, shl(val, pos)) -> INSERT d, val, pos, w-1
                       if (auto* sh = dyn_cast<BinaryOperator>(ins);
                           sh && sh->getOpcode() == llvm::Instruction::Shl) {
                         if (auto* ci = dyn_cast<ConstantInt>(sh->getOperand(1))) {
                           uint64_t pos = ci->getZExtValue();
                           if (pos >= 1 && pos < 64) {
                             unsigned maxW = unsigned(std::min<uint64_t>(32, 64 - pos));
                             auto [inner, w] = matchNarrow(sh->getOperand(0), maxW);
                             if (!inner && pos >= 32 && !isa<ConstantInt>(sh->getOperand(0))) {
                               inner = sh->getOperand(0);
                               w = unsigned(64 - pos);
                             }
                             if (inner && w >= 1 && w <= 32 && pos + w <= 64) {
                               uint64_t fm = fieldMask(unsigned(pos), w);
                               const Value* realBase = nullptr;
                               if (auto* ba = dyn_cast<BinaryOperator>(base);
                                   ba && ba->getOpcode() == llvm::Instruction::And) {
                                 if (auto* bc = dyn_cast<ConstantInt>(ba->getOperand(1));
                                     bc && (~bc->getZExtValue()) == fm)
                                   realBase = ba->getOperand(0);
                               }
                               if (!realBase && bitsZero(base, fm, 0)) realBase = base;
                               if (realBase) {
                                 fn.emit("ADDI", {d, value(realBase), 0});
                                 fn.emit("INSERT", {d, value(inner), int64_t(pos), int64_t(w - 1)});
                                 return true;
                               }
                             }
                           }
                         }
                       }
                       // Pattern 2 (pos == 0): or(base, zext(val)) / or(base, and(val, (1<<w)-1))
                       // -> ADDI d, base, 0; INSERT d, val, 0, w-1 (matches bisheng descriptor packing).
                       {
                         auto [inner, w] = matchNarrow(ins, 32);
                         if (inner && w >= 8 && w <= 32) {
                           uint64_t fm = fieldMask(0, w);
                           const Value* realBase = nullptr;
                           if (auto* ba = dyn_cast<BinaryOperator>(base);
                               ba && ba->getOpcode() == llvm::Instruction::And) {
                             if (auto* bc = dyn_cast<ConstantInt>(ba->getOperand(1));
                                 bc && (~bc->getZExtValue()) == fm)
                               realBase = ba->getOperand(0);
                           }
                           if (!realBase && bitsZero(base, fm, 0)) realBase = base;
                           auto* baseCI = realBase ? dyn_cast<ConstantInt>(realBase) : nullptr;
                           if (realBase && (!baseCI || !baseCI->isZero())) {
                             fn.emit("ADDI", {d, value(realBase), 0});
                             fn.emit("INSERT", {d, value(inner), int64_t(0), int64_t(w - 1)});
                             return true;
                           }
                         }
                       }
                       return false;
                     };
                     return trySide(op->getOperand(0), op->getOperand(1)) ||
                            trySide(op->getOperand(1), op->getOperand(0));
                   }()) {}
          else if (optimize && op->getOpcode() == llvm::Instruction::And &&
                   (op->getType()->isIntegerTy(64) || op->getType()->isIntegerTy(32)) &&
                   [&]() -> bool {
                     auto tryClear = [&](const Value* base, const Value* mask) -> bool {
                       // Pattern 0a (i64): and(base, ~(1ULL << k)) -> MOVI bit, k; SBITSET0 d, bit
                       if (!narrow) {
                         if (auto* ci = dyn_cast<ConstantInt>(mask)) {
                           uint64_t inv = ~ci->getZExtValue();
                           if (inv != 0 && (inv & (inv - 1)) == 0) {
                             int64_t bit = int64_t(__builtin_ctzll(inv));
                             fn.emit("ADDI", {d, value(base), 0});
                             fn.emit("SBITSET0", {d, materialize(uint64_t(bit))});
                             return true;
                           }
                         }
                       }
                       auto* xr = dyn_cast<BinaryOperator>(mask);
                       if (!xr || xr->getOpcode() != llvm::Instruction::Xor) return false;
                       const Value* shOp = nullptr;
                       if (auto* c = dyn_cast<ConstantInt>(xr->getOperand(1)); c && c->isMinusOne())
                         shOp = xr->getOperand(0);
                       else if (auto* c = dyn_cast<ConstantInt>(xr->getOperand(0)); c && c->isMinusOne())
                         shOp = xr->getOperand(1);
                       auto* sh = shOp ? dyn_cast<BinaryOperator>(shOp) : nullptr;
                       if (!sh || sh->getOpcode() != llvm::Instruction::Shl) return false;
                       auto* one = dyn_cast<ConstantInt>(sh->getOperand(0));
                       if (!one || one->getZExtValue() != 1 || isa<ConstantInt>(sh->getOperand(1)))
                         return false;
                       fn.emit("ADDI", {d, value(base), 0});
                       fn.emit("SBITSET0", {d, value(sh->getOperand(1))});
                       return true;
                     };
                     return tryClear(op->getOperand(0), op->getOperand(1)) ||
                            tryClear(op->getOperand(1), op->getOperand(0));
                   }()) {}
          else fn.emit(alu.at(op->getOpcode()), {d,x,value(y)});
        }
        if (narrow && !(op->getOpcode()==llvm::Instruction::And && boundedStreamCount(&inst)))
          fn.emit("ZEROEXT", {d,d,narrowWidth});
        values.emplace(&inst, d);
        return;
      }
      static const std::map<unsigned, std::string> fp = {
          {llvm::Instruction::FAdd,"ADD"}, {llvm::Instruction::FSub,"SUB"},
          {llvm::Instruction::FMul,"MUL"}, {llvm::Instruction::FDiv,"DIV"}};
      require(op->getType()->isFloatTy() && fp.count(op->getOpcode()), "unsupported scalar arithmetic");
      fn.emit(fp.at(op->getOpcode()), {d,value(op->getOperand(0)),value(op->getOperand(1)),2});
    } else throw std::invalid_argument(std::string("unsupported instruction ") + inst.getOpcodeName());
    values.emplace(&inst, d);
  }

  using Pipe = std::tuple<int64_t,int64_t,int64_t>;
  using Pending = std::map<Pipe,const Value*>;
  Pending pending;
  using State = std::pair<decltype(events), Pending>;
  std::map<const BasicBlock*, State> arrivals;
  std::map<const BasicBlock*, unsigned> labels;
  unsigned nextLabel = 0;

  Operand extend(const Value* x, bool sign) {
    Type* t = x->getType();
    if (t->isPointerTy()) return value(x);
    if (t->isIntegerTy(1)) {
      auto r = materializeBool(x);
      if (!sign) return r;
      auto d = fn.temp();
      fn.emit("NEG", {d, r});
      return d;
    }
    require(t->isIntegerTy(8) || t->isIntegerTy(16) || t->isIntegerTy(32) || t->isIntegerTy(64),
            "expected a native integer width");
    if (t->isIntegerTy(64)) return value(x);
    if (auto* c = dyn_cast<ConstantInt>(x))
      return materialize(sign ? uint64_t(c->getSExtValue()) : c->getZExtValue());
    auto d = fn.temp();
    fn.emit(sign ? "SIGNEXT" : "ZEROEXT", {d,value(x),scalarWidth(t)});
    return d;
  }

  void signedOp(const llvm::Instruction& op, const std::string& name) {
    auto d = fn.temp();
    auto x = extend(op.getOperand(0), true);
    auto y = extend(op.getOperand(1), true);
    fn.emit(name, {d,x,y});
    if (op.getType()->isIntegerTy(32)) fn.emit("ZEROEXT",{d,d,2});
    values.emplace(&op,d);
  }

  // CMPI compares against a sign-extended 12-bit immediate, with no
  // unsigned mode. Zero-extended u32 values fit in signed i64, u64 may not.
  bool compareImmediate(const Value* lhs, const Value* rhs, CmpInst::Predicate pred) {
    if (isa<ConstantInt>(lhs)) {
      std::swap(lhs,rhs);
      pred = CmpInst::getSwappedPredicate(pred);
    }
    auto* imm = dyn_cast<ConstantInt>(rhs);
    if (!imm || (imm->getBitWidth()!=32 && imm->getBitWidth()!=64)) return false;
    if (CmpInst::isUnsigned(pred) && (imm->getBitWidth()==64 || imm->isNegative())) return false;
    int64_t n = imm->getSExtValue();
    if (n < -2048 || n > 2047) return false;
    int cond;
    switch (pred) {
    case CmpInst::ICMP_EQ: cond = 0; break;
    case CmpInst::ICMP_NE: cond = 1; break;
    case CmpInst::ICMP_SLT: case CmpInst::ICMP_ULT: cond = 2; break;
    case CmpInst::ICMP_SGT: case CmpInst::ICMP_UGT: cond = 3; break;
    case CmpInst::ICMP_SGE: case CmpInst::ICMP_UGE: cond = 4; break;
    case CmpInst::ICMP_SLE: case CmpInst::ICMP_ULE: cond = 5; break;
    default: return false;
    }
    // For eq/ne extend both operands the same way, including negative i32.
    fn.emit("CMPI", {extend(lhs,CmpInst::isSigned(pred) || n<0),n,cond});
    return true;
  }

  // Return true when COND encodes the inverse. A register-register
  // comparison for NE uses EQ and reverses the consumer's alternatives.
  bool emitIntegerCompare(const ICmpInst* cmp, bool outcome) {
    auto pred = outcome ? cmp->getPredicate() : cmp->getInversePredicate();
    auto* a = cmp->getOperand(0);
    auto* b = cmp->getOperand(1);
    if (optimize && compareImmediate(a,b,pred)) return false;
    if (pred == CmpInst::ICMP_SGT || pred == CmpInst::ICMP_SLE ||
        pred == CmpInst::ICMP_UGT || pred == CmpInst::ICMP_ULE) {
      std::swap(a,b);
      pred = CmpInst::getSwappedPredicate(pred);
    }
    bool sign = CmpInst::isSigned(pred);
    auto x = extend(a,sign);
    auto y = extend(b,sign);
    int cond = pred == CmpInst::ICMP_EQ || pred == CmpInst::ICMP_NE ? 0 :
               pred == CmpInst::ICMP_SLT || pred == CmpInst::ICMP_ULT ? 2 : 4;
    fn.emit("CMP", {x,y,cond,!sign && a->getType()->isIntegerTy(64) ? 1 : 0});
    return pred==CmpInst::ICMP_NE;
  }

  // Materialize the compare at each use. COND is shared with vector launches.
  void branchIf(const Value* v, bool outcome, unsigned label) {
    if (v->getType()->isIntegerTy(1) &&
        (isa<PHINode>(v) || isa<TruncInst>(v) || values.count(v))) {
      fn.emit("CMPI",{value(v),int64_t(outcome),0});
      fn.jump(label,true);
      return;
    }
    if (auto* op = dyn_cast<BinaryOperator>(v)) {
      // OR short-circuits on true, AND on false. Prepare each comparison
      // on its own path, with no cross-edge reuse of materialized constants.
      bool stop = op->getOpcode()==llvm::Instruction::Or;
      require(stop || op->getOpcode()==llvm::Instruction::And,"unsupported predicate");
      unsigned done = outcome==stop ? label : nextLabel++;
      branchIf(op->getOperand(0),stop,done);
      // Each conditional jump consumes COND before the next comparison.
      // Its extension temporaries need not interfere with the next group.
      if (rematerialize) ++fn.group;
      branchIf(op->getOperand(1),outcome,label);
      if (outcome!=stop) fn.label(done);
      constants.clear();
      unpackedCounters.clear();
      return;
    }
    if (auto* choice = dyn_cast<SelectInst>(v)) {
      // select a, true, b short-circuits on true, select a, b, false on false.
      bool stop = isa<ConstantInt>(choice->getTrueValue());
      unsigned done = outcome==stop ? label : nextLabel++;
      branchIf(choice->getCondition(),stop,done);
      if (rematerialize) ++fn.group;
      branchIf(stop ? choice->getFalseValue() : choice->getTrueValue(),outcome,label);
      if (outcome!=stop) fn.label(done);
      constants.clear();
      unpackedCounters.clear();
      return;
    }
    if (auto* fc = dyn_cast<FCmpInst>(v)) {
      require(fc->getOperand(0)->getType()->isFloatTy(),"expected scalar FP32 comparison");
      auto pred = outcome ? fc->getPredicate() : fc->getInversePredicate();
      if (pred==CmpInst::FCMP_TRUE) { fn.jump(label,false); return; }
      if (pred==CmpInst::FCMP_FALSE) return;
      // Use ordered comparisons only. Complement the branch for unordered
      // relations so NaN never changes meaning when fallthrough is inverted.
      bool invert = CmpInst::isUnordered(pred);
      if (invert) pred = CmpInst::getInversePredicate(pred);
      auto x = value(fc->getOperand(0)), y = value(fc->getOperand(1));
      unsigned hit = invert ? nextLabel++ : label;
      auto test = [&](int cond) {
        fn.emit("CMP",{x,y,cond,2});
        fn.jump(hit,true);
      };
      switch (pred) {
        case CmpInst::FCMP_OEQ: test(0); break;
        case CmpInst::FCMP_OLT: test(2); break;
        case CmpInst::FCMP_OGT: test(3); break;
        case CmpInst::FCMP_OGE: test(4); break;
        case CmpInst::FCMP_OLE: test(5); break;
        case CmpInst::FCMP_ONE: test(2); test(3); break;
        case CmpInst::FCMP_ORD: test(2); test(4); break;
        default: throw std::invalid_argument("unsupported FP32 comparison");
      }
      if (invert) { fn.jump(label,false); fn.label(hit); }
      return;
    }
    auto* cmp = dyn_cast<ICmpInst>(v);
    require(cmp, "expected integer compare as branch condition");
    if (emitIntegerCompare(cmp,outcome)) {
      unsigned skip = nextLabel++;
      fn.jump(skip,true);
      fn.jump(label,false);
      fn.label(skip);
    } else fn.jump(label,true);
  }

  void checkEdge(const BasicBlock* dst) {
    State state{events,pending};
    if (arrivals.emplace(dst,state).first->second != state && !ascendc) {
      std::string detail;
      raw_string_ostream os(detail);
      dst->printAsOperand(os,false);
      require(false, "inconsistent synchronization events at CFG join " + os.str());
    }
  }

  void copyPhis(const BasicBlock* src, const BasicBlock* dst) {
    // Each incoming PHI bundle is simultaneous. Snapshot only sources that
    // are themselves destinations in this bundle, including cyclic moves.
    std::vector<std::pair<Operand,Operand>> moves;
    for (auto& phi : dst->phis()) {
      if (upperCounters.count(&phi)) continue;
      auto* incoming = phi.getIncomingValueForBlock(src);
      if (auto it = counterPairs.find(&phi); it!=counterPairs.end()) {
        auto* upper = it->second->getIncomingValueForBlock(src);
        if (incoming==&phi && upper==it->second) continue;
        // Build a new pair before writing any PHI. In particular, a
        // backedge may swap the halves or update just one of them.
        ++fn.group;
        auto pair = fn.temp(), low = fn.temp();
        fn.emit("ADDI",{pair,value(upper),0});
        fn.emit("SHLI",{pair,32,3});
        ++fn.group;
        fn.emit("ZEROEXT",{low,value(incoming),2});
        fn.emit("OR",{pair,pair,low});
        moves.emplace_back(values.at(&phi),pair);
        continue;
      }
      if (incoming == &phi) continue;
      if (isa<CmpInst>(incoming)) {
        // Materialize the predicate on its incoming edge, after the
        // terminator has consumed COND and before parallel PHI copies.
        auto bit = fn.temp();
        auto done = nextLabel++;
        fn.emit("MOVI",{bit,0});
        branchIf(incoming,false,done);
        fn.emit("MOVI",{bit,1});
        fn.label(done);
        moves.emplace_back(values.at(&phi),bit);
        continue;
      }
      auto from = value(incoming);
      if (auto* p = dyn_cast<PHINode>(incoming); p && p->getParent() == dst) {
        auto saved = fn.temp();
        if (optimize) ++fn.group;
        fn.emit("ADDI",{saved,from,0});
        from = saved;
      }
      moves.emplace_back(values.at(&phi),from);
    }
    for (auto [d,s] : moves) {
      // Cycles have already been broken by the snapshots above. After a
      // copy consumes its last source, later moves may reuse its register.
      if (rematerialize || optimize) ++fn.group;
      fn.emit("ADDI",{d,s,0});
    }
  }

  void switchBranch(const SwitchInst& sw) {
    auto* src = sw.getParent();
    auto* miss = sw.getDefaultDest();
    checkEdge(miss);
    auto x = extend(sw.getCondition(),true);
    for (auto item : sw.cases()) {
      auto* hit = item.getCaseSuccessor();
      if (hit==miss) continue;
      checkEdge(hit);
      ++fn.group;
      auto n = item.getCaseValue()->getSExtValue();
      bool immediate = n>=-2048 && n<=2047;
      bool copies = !hit->phis().empty();
      if (immediate) fn.emit("CMPI",{x,n,copies ? 1 : 0});
      else fn.emit("CMP",{x,materialize(uint64_t(n)),0,0});
      if (!copies) {
        fn.jump(labels.at(hit),true);
        continue;
      }
      unsigned skip = nextLabel++;
      if (immediate) fn.jump(skip,true);
      else {
        unsigned match = nextLabel++;
        fn.jump(match,true);
        fn.jump(skip,false);
        fn.label(match);
      }
      copyPhis(src,hit);
      fn.jump(labels.at(hit),false);
      fn.label(skip);
      constants.clear();
      unpackedCounters.clear();
    }
    copyPhis(src,miss);
    if (miss!=src->getNextNode()) fn.jump(labels.at(miss),false);
  }

  bool canHoistBranchPhis(const BranchInst& br, const BasicBlock* first, const BasicBlock* second) const {
    auto* src = br.getParent();
    SmallPtrSet<const Value*, 8> phiSet;
    for (auto& phi : first->phis()) {
      if (counterPairs.count(&phi) || upperCounters.count(&phi)) return false;
      auto* inc = phi.getIncomingValueForBlock(src);
      if (isa<CmpInst>(inc)) return false;
      phiSet.insert(&phi);
    }
    if (phiSet.empty()) return false;
    // Condition must not read any PHI that copyPhis will overwrite.
    SmallVector<const Value*, 8> condWork{br.getCondition()};
    SmallPtrSet<const Value*, 16> condSeen;
    while (!condWork.empty()) {
      auto* v = condWork.pop_back_val();
      if (!condSeen.insert(v).second) continue;
      if (phiSet.count(v)) return false;
      if (auto* cmp = dyn_cast<CmpInst>(v)) {
        condWork.push_back(cmp->getOperand(0));
        condWork.push_back(cmp->getOperand(1));
      } else if (auto* bop = dyn_cast<BinaryOperator>(v); bop && bop->getType()->isIntegerTy(1)) {
        condWork.push_back(bop->getOperand(0));
        condWork.push_back(bop->getOperand(1));
      } else if (auto* sel = dyn_cast<SelectInst>(v); sel && sel->getType()->isIntegerTy(1)) {
        condWork.push_back(sel->getCondition());
        condWork.push_back(sel->getTrueValue());
        condWork.push_back(sel->getFalseValue());
      }
    }
    // No overwritten PHI may be used on any path starting from second before re-entering first.
    SmallPtrSet<const BasicBlock*, 16> afterExit;
    SmallVector<const BasicBlock*, 16> bbWork{second};
    while (!bbWork.empty()) {
      auto* b = bbWork.pop_back_val();
      if (b == first || !afterExit.insert(b).second) continue;
      for (auto* s : successors(b)) bbWork.push_back(s);
    }
    for (auto& phi : first->phis()) {
      for (const Use& u : phi.uses()) {
        auto* user = cast<llvm::Instruction>(u.getUser());
        if (auto* userPhi = dyn_cast<PHINode>(user)) {
          if (afterExit.count(userPhi->getIncomingBlock(u))) return false;
        } else if (afterExit.count(user->getParent())) {
          return false;
        }
      }
    }
    return true;
  }

  void branch(const BranchInst& br) {
    auto* src = br.getParent();
    auto* next = src->getNextNode();
    auto* first = br.getSuccessor(0);
    checkEdge(first);
    if (!br.isConditional()) {
      copyPhis(src,first);
      if (first != next) fn.jump(labels.at(first),false);
      return;
    }
    if (isBranchOnlyPredicateJoin(br.getCondition())) {
      SmallPtrSet<const Value*,16> visited;
      SmallVector<const Value*,16> work{br.getCondition()};
      while (!work.empty()) {
        auto* v = work.pop_back_val();
        if (!predicateJoin(v)) continue;
        require(visited.insert(v).second, "repeated subtree in predicate expansion");
        auto* join = cast<BinaryOperator>(v);
        work.push_back(join->getOperand(0));
        work.push_back(join->getOperand(1));
      }
    }
    auto* second = br.getSuccessor(1);
    checkEdge(second);
    if (optimize) {
      if (auto fact = knownCondition(br)) {
        auto* dst = *fact ? first : second;
        copyPhis(src,dst);
        if (dst != next) fn.jump(labels.at(dst),false);
        return;
      }
    }
    bool take = true;
    if (first == next) { std::swap(first,second); take = false; }
    else if (optimize && second != next && !first->phis().empty() && !second->phis().empty() &&
             labels.at(second) <= labels.at(src) && labels.at(first) > labels.at(src)) {
      // Prefer placing the backward loop backedge in the fall-through of branchIf
      // so each loop iteration executes one taken branch instead of two.
      std::swap(first, second);
      take = !take;
    }
    if (first->phis().empty()) {
      branchIf(br.getCondition(),take,labels.at(first));
    } else if (ascendc && optimize && second == next && second->phis().empty() && first != second &&
               canHoistBranchPhis(br, first, second)) {
      copyPhis(src, first);
      // Temporarily map copied incoming values to their PHI registers so
      // branchIf reads the PHI register, letting copy coalescing fold the copy.
      SmallVector<std::pair<const Value*, Operand>, 4> savedVals;
      for (auto& phi : first->phis()) {
        auto* inc = phi.getIncomingValueForBlock(src);
        if (inc == &phi || !values.count(inc)) continue;
        // Only alias if inc is not itself one of first's overwritten PHIs.
        bool isOtherPhi = false;
        for (auto& other : first->phis())
          if (&other == inc) { isOtherPhi = true; break; }
        if (isOtherPhi) continue;
        savedVals.emplace_back(inc, values.at(inc));
        values.at(inc) = values.at(&phi);
      }
      branchIf(br.getCondition(), take, labels.at(first));
      for (auto& [k, v] : savedVals) values.at(k) = v;
      return;
    } else {
      unsigned skip = nextLabel++;
      branchIf(br.getCondition(),!take,skip);
      copyPhis(src,first);
      fn.jump(labels.at(first),false);
      fn.label(skip);
      constants.clear();
      unpackedCounters.clear();
    }
    copyPhis(src,second);
    if (second != next) fn.jump(labels.at(second),false);
  }

  // Internal PHIs do not form part of the kernel parameter ABI.
  void checkPhi(const PHINode& phi) const {
    auto* ty = phi.getType();
    if (ty->isIntegerTy(1)) {
      for (Value* v : phi.incoming_values())
        require(!isa<UndefValue>(v),"unproven boolean PHI");
      return;
    }
    if (!ty->isPointerTy() || ty->getPointerAddressSpace()==1 || ty->getPointerAddressSpace()==0) {
      abi(ty);
      return;
    }
    unsigned space = ty->getPointerAddressSpace();
    require(space==2 || space==3 || space==4 || space==5 || space==6, "unsupported local PHI space");
    // Preserve strict mixedEntry UB/L1 PHI validation for 2-incoming constant PHIs.
    if (!ascendc && mixedEntry && !phi.use_empty() && phi.getNumIncomingValues()==2 &&
        phi.getIncomingBlock(0)!=phi.getIncomingBlock(1)) {
      if (!cube && space==6) {
        auto choice = ubChoice(&phi);
        require((choice.first | choice.second)%32==0,"unaligned UB PHI");
        for (auto* user : phi.users()) {
          auto* call = dyn_cast<CallInst>(user);
          require(call && call->getCalledFunction() && !call->hasOperandBundles() &&
                  (call->getCallingConv()==999 ||
                   call->getCalledFunction()->getName()=="llvm.hivm.MOV.UB.TO.UB.v310"),
                  "unsupported UB PHI consumer");
        }
        return;
      }
      if (cube && space==2) {
        bool allLoadA16 = true;
        for (auto* user : phi.users()) {
          auto* call = dyn_cast<CallInst>(user);
          if (!call || !call->getCalledFunction() || call->arg_size()!=5 ||
              cubeOp(call->getCalledFunction()->getName())!=CubeOp::LoadA16 ||
              call->getArgOperand(1)!=&phi || literal(call->getArgOperand(4))!=1) {
            allLoadA16 = false;
            break;
          }
        }
        if (allLoadA16) {
          for (auto* user : phi.users()) {
            auto* call = cast<CallInst>(user);
            auto shape = literal(call->getArgOperand(2));
            auto n = (shape >> 32) & 255;
            require((n==2 || n==4) && shape==((n | (n<<8))<<32) &&
                    literal(call->getArgOperand(3))==(n | (n<<16)), "unproven L1 PHI shape");
            for (Value* arm : phi.incoming_values()) {
              auto base = literal(arm);
              require(base%32==0 && base<=512*1024-n*n*512,"invalid L1 PHI tile range");
            }
          }
          return;
        }
      }
    }
  }

  // Narrow an internal counter only if every observable use depends on
  // its low word. PHI edges and constant increments preserve equality
  // modulo 2^32, including cyclic recurrences and skipped iterations.
  static bool lowWordCounter(const PHINode& phi) {
    if (!phi.getType()->isIntegerTy(64)) return false;
    std::set<const Value*> seen;
    std::vector<const Value*> work{&phi};
    while (!work.empty()) {
      auto* v = work.back();
      work.pop_back();
      if (!seen.insert(v).second) continue;
      for (auto* user : v->users()) {
        if (auto* trunc = dyn_cast<TruncInst>(user);
            trunc && trunc->getDestTy()->getIntegerBitWidth()<=32) continue;
        if (maskedBit(user)) continue;
        auto* op = dyn_cast<BinaryOperator>(user);
        if (!isa<PHINode>(user) && !(op && op->getOpcode()==llvm::Instruction::Add &&
                                     isa<ConstantInt>(op->getOperand(1)))) return false;
        work.push_back(user);
      }
    }
    return true;
  }

  void lowerBlocks(const Function& entry) {
    for (auto& block : entry) {
      labels.emplace(&block,nextLabel++);
      const PHINode* low = nullptr;
      for (auto& phi : block.phis()) {
        checkPhi(phi);
        if (packCounters && (phi.getType()->isIntegerTy(32) || (packLowWords && lowWordCounter(phi)))) {
          if (low) {
            values.emplace(&phi,values.at(low));
            counterPairs.emplace(low,&phi);
            counterPairs.emplace(&phi,low);
            upperCounters.insert(&phi);
            low = nullptr;
            continue;
          }
          low = &phi;
        }
        values.emplace(&phi,fn.temp());
      }
    }
    std::map<const BasicBlock*, unsigned> loopDepth;
    unsigned maxLoopDepth = 0;
    if (optimize && allowHoist && entry.size()>1) {
      DominatorTree dt(*const_cast<Function*>(&entry));
      for (auto& latch : entry) {
        auto* br = dyn_cast<BranchInst>(latch.getTerminator());
        if (!br) continue;
        for (auto* head : br->successors()) {
          if (!dt.dominates(head,&latch)) continue;
          std::vector<const BasicBlock*> todo{&latch};
          std::set<const BasicBlock*> seen;
          while (!todo.empty()) {
            auto* b = todo.back();
            todo.pop_back();
            if (!seen.insert(b).second) continue;
            maxLoopDepth = std::max(maxLoopDepth, ++loopDepth[b]);
            if (b != head)
              for (auto* pred : predecessors(b)) todo.push_back(pred);
          }
        }
      }
    }
    arrivals.emplace(&entry.front(),State{});
    const BasicBlock* unrolledThrough=nullptr;
    for (auto& block : entry) {
      if (unrolledThrough) {
        if (&block==unrolledThrough) unrolledThrough=nullptr;
        continue;
      }
      unsigned depth = loopDepth.count(&block) ? loopDepth.at(&block) : 0;
      inLoop = depth >= (cube && maxLoopDepth > 1 ? 2u : 1u);
      require(arrivals.count(&block), "expected reachable blocks in forward layout");
      std::tie(events,pending) = arrivals.at(&block);
      constants.clear();
      unpackedCounters.clear();
      ubBases.clear();
      counterBase.reset();
      if (entry.size() > 1) fn.label(labels.at(&block));
      if (optimize && !cube) if (auto run=scalar_copy::match(block)) {
        ++fn.group;
        scratch.reset();
        auto [ub,offset]=address(run->ub->getPointerOperand(),2);
        require(!offset,"unexpected indexed UB displacement");
        scalar_copy::emit(fn,*run,ub,value(run->gm->getPointerOperand()),nextLabel);
        checkEdge(run->exit);
        copyPhis(run->latch,run->exit);
        if (run->exit!=run->latch->getNextNode()) fn.jump(labels.at(run->exit),false);
        if (run->latch!=&block) unrolledThrough=run->latch;
        continue;
      }
      for (auto& inst : block) {
        scratch.reset();
        ++fn.group;
        if (isa<PHINode,CmpInst>(inst)) continue;
        if (auto* br = dyn_cast<BranchInst>(&inst)) branch(*br);
        else if (auto* sw = dyn_cast<SwitchInst>(&inst)) switchBranch(*sw);
        else if (auto* call = dyn_cast<CallInst>(&inst)) select(*call);
        else if (isa<ReturnInst>(inst)) {
          require(events.empty() && pending.empty(), "unconsumed event");
          fn.emit("MOVI",{15,0});
          fn.emit("DCCI",{15,1});
          fn.emit("END");
        } else scalar(inst);
      }
    }
  }

  Bytes run(const Function& entry, bool relocatable) {
    require(entry.getReturnType()->isVoidTy() && !entry.isVarArg(),
            "expected a void kernel");
    cube = entry.hasFnAttribute("cube-only-kernel");
    barVFlagId = -1;
    if (!cube && barVFlag) {
      bool used[8] = {}, dyn = false;
      for (const auto& bb : entry) {
        for (const auto& inst : bb) {
          auto* c = dyn_cast<CallInst>(&inst);
          if (!c || !c->getCalledFunction() || !c->getCalledFunction()->isDeclaration() || c->arg_size() != 3) continue;
          auto n = c->getCalledFunction()->getName();
          bool imm = n == "llvm.hivm.SET.FLAG.IMM" || n == "llvm.hivm.WAIT.FLAG.IMM";
          bool reg = n == "llvm.hivm.SET.FLAG.REG" || n == "llvm.hivm.WAIT.FLAG.REG";
          if (!imm && !reg) continue;
          auto* a = dyn_cast<ConstantInt>(c->getArgOperand(0));
          auto* b = dyn_cast<ConstantInt>(c->getArgOperand(1));
          if (!a || !b) { dyn = true; break; }
          if (a->getSExtValue() == 1 && b->getSExtValue() == 0) {
            auto* id = dyn_cast<ConstantInt>(c->getArgOperand(2));
            if (reg || !id || id->getSExtValue() < 0 || id->getSExtValue() >= 8) { dyn = true; break; }
            used[id->getSExtValue()] = true;
          }
        }
        if (dyn) break;
      }
      if (!dyn) {
        for (int i = 0; i < 8; ++i)
          if (!used[i]) { barVFlagId = i; break; }
      }
    }
    require(entry.hasFnAttribute("target-cpu") && entry.getFnAttribute("target-cpu").getValueAsString() == "dav-c310" &&
            (cube != entry.hasFnAttribute("vec-only-kernel")), "expected a dav-c310 vector or Cube kernel");
    std::vector<std::string> types;
    for (auto& arg : entry.args()) types.push_back(abi(arg.getType()));
    auto offsets = argumentOffsets(types);
    uint64_t frameEnd = 0;
    for (unsigned i = 0; i < types.size(); ++i) {
      uint64_t sz = (types[i] == "ptr" || types[i] == "i64" || types[i] == "double") ? 8 : 4;
      frameEnd = std::max(frameEnd, uint64_t(offsets[i]) + sz);
    }
    bool streamFrame = streamMode==StreamMode::Prefetch && standaloneStream && standaloneStream->second.size()==3 &&
        std::holds_alternative<const Value*>(standaloneStream->second[1]) &&
        types==std::vector<std::string>{"ptr","ptr","i32"} &&
        offsets[0]==0 && offsets[1]==8 && offsets[2]==16;
    fn.emit("MOV_SPR2X", {0,4});
    fn.emit("MOVK", {0,0,3});
    if (optimize && ascendc && frameEnd > 0 && !streamFrame) {
      uint64_t preloadLimit = std::min<uint64_t>(frameEnd, 512);
      for (uint64_t off = 0; off < preloadLimit; off += 64) {
        fn.emit("DC_PRELOADI", {0, int64_t(off)});
      }
    }
    {
      const DataLayout& dl = entry.getParent()->getDataLayout();
      uint64_t stackBytes = 0;
      for (auto& bb : entry) {
        for (auto& inst : bb) {
          auto* slot = dyn_cast<AllocaInst>(&inst);
          if (!slot) continue;
          require(slot->isStaticAlloca() && !slot->isArrayAllocation(),
                  "unsupported dynamic alloca");
          uint64_t align = std::max<uint64_t>(8, slot->getAlign().value());
          stackBytes = (stackBytes + align - 1) & ~(align - 1);
          allocaOffsets.emplace(slot, stackBytes);
          stackBytes += dl.getTypeAllocSize(slot->getAllocatedType());
        }
      }
      stackFrameSize = (stackBytes + 31) & ~uint64_t(31);
      if (stackFrameSize) {
        // Initialize per-core scalar stack pointer X29 per dav-c310 ABI:
        // X29 = (0x100000 - frame) + SYS_VA_BASE + ((COREID & 0x7fff) + 1) * (((PARA_BASE >> 52) + 2) << 14)
        require(stackFrameSize <= 0x100000, "stack frame exceeds 1MB");
        uint64_t baseOff = 0x100000 - stackFrameSize;
        fn.emit("MOVI", {29, int64_t(baseOff & 65535)});
        fn.emit("MOVK", {29, int64_t((baseOff >> 16) & 65535), 1});
        auto sys = fn.temp(), para = fn.temp(), cid = fn.temp(), mask = fn.temp(), prod = fn.temp();
        fn.emit("MOV_SPR2X", {sys, 67});   // SYS_VA_BASE
        fn.emit("MOV_SPR2X", {para, 4});   // PARA_BASE
        fn.emit("ADD", {29, 29, sys});
        fn.emit("MOV_SPR2X", {cid, 16});   // COREID
        fn.emit("MOVI", {mask, 32767});
        fn.emit("SHRI", {para, 52, 1});
        fn.emit("AND", {cid, cid, mask});
        fn.emit("ADDI", {para, para, 2});
        fn.emit("SHLI", {para, 14, 3});
        fn.emit("ADDI", {cid, cid, 1});
        fn.emit("MUL", {prod, cid, para});
        fn.emit("ADD", {29, 29, prod});
        ++fn.group;
      }
    }
    // Issue the length load first and fetch the adjacent GM pointers as
    // a pair. No ABI padding is read. Keep general entry layouts unchanged.
    if (streamFrame) {
      auto x=fn.temp(), y=fn.temp(), n=fn.temp();
      fn.emit("DC_PRELOADI",{0,0});
      fn.emit("LD_IO",{n,0,16,2});
      fn.emit("LDP",{x,y,0,0,3});
      values.emplace(entry.getArg(0),x);
      values.emplace(entry.getArg(1),y);
      values.emplace(entry.getArg(2),n);
    } else for (auto& arg : entry.args()) {
      if (arg.use_empty()) continue;
      unsigned i = arg.getArgNo();
      auto r = fn.temp();
      require(offsets[i] <= 2047, "frame offset exceeds addressing range");
      if ((rematerialize || rematFrameArgs) && (types[i]=="ptr" || ((reloadScalars || rematFrameArgs) && (types[i]=="i32" || types[i]=="float")))) {
        framePointers.emplace(&arg,offsets[i]);
        continue;
      }
      fn.emit("LD_IO", {r,0,offsets[i],scalarWidth(arg.getType())});
      values.emplace(&arg, r);
    }
    if (rematerialize && optimize && !cube && reuseIndexedBase) {
      unsigned accesses = 0;
      for (auto& block : entry) for (auto& inst : block)
        if (auto* gep = dyn_cast<GetElementPtrInst>(&inst))
          accesses += gep->getPointerAddressSpace()==6;
      if (accesses >= 8) {
        auto base = fn.temp();
        fn.emit("MOV_SPR2X",{base,67});
        fn.emit("ADD",{base,base,materialize(0x80000)});
        auto mask = fn.temp();
        fn.emit("NEG",{mask,materialize(8)});
        fn.emit("AND",{base,base,mask});
        indexedBase = base;
      }
    }
    size_t init = fn.body.size();
    lowerBlocks(entry);
    if (!prelude.body.empty()) {
      fn.body.insert(fn.body.begin()+init,prelude.body.begin(),prelude.body.end());
      if (optimize) {
        simplify(fn, cube && reuseCubeDescriptors, optRegalloc);
        if (prunePrologueFlag) prunePrologue(fn);
      }
      // A loop-invariant value stays live across the backedge. Do not
      // sacrifice compilability when that would require spilling.
      try { (void)allocate(fn, optRegalloc); }
      catch (const std::runtime_error&) {
        Selector local;
        local.reuseCubeDescriptors = reuseCubeDescriptors;
        local.pruneWords = pruneWords;
        local.forwardScalars = forwardScalars;
        local.reuseFrame = reuseFrame;
        local.earlyFrame = earlyFrame;
        local.prunePrologueFlag = prunePrologueFlag;
        local.rematFrameArgs = rematFrameArgs;
        local.patchConstants = patchConstants;
        local.coalesceCopies = coalesceCopies;
      local.shortLiterals = shortLiterals;
      local.selectLocalChoices = selectLocalChoices;
      local.immediateMul = immediateMul;
      local.barVFlag = barVFlag;
        local.extendDivRem = extendDivRem && !extendedDivRem;
        local.mixedEntry = mixedEntry;
        local.ascendc = ascendc;
        local.cacheCounters = cacheCounters;
        local.optimize = optimize;
        local.overlapParams = overlapParams;
      local.overlapScalarWaits = overlapScalarWaits;
      local.earlyPipeSignals = earlyPipeSignals;
      local.pipeAwareBar = pipeAwareBar;
      local.optPipeSched = optPipeSched;
      local.optScalarPostRA = optScalarPostRA;
      local.optRegalloc = optRegalloc;
      local.optRegallocSplit = optRegallocSplit;
      local.optConstReuse = optConstReuse;
      local.optHotColdLayout = optHotColdLayout;
      local.optBarDowngrade = optBarDowngrade;
      local.optNarrowMte3Bar = optNarrowMte3Bar;
      local.optLdpStp = optLdpStp;
        local.vfOptions = vfOptions;
        local.immediateZero = immediateZero;
        local.shortCalls = shortCalls;
        local.reuseSecondPair = reuseSecondPair;
        local.mergeStreams = mergeStreams;
        unsigned nextLimit = 0;
        if (cube) {
          if (ascendc) {
            if (hoistLimit > 10) nextLimit = hoistLimit - 2;
            else if (hoistLimit > 1) nextLimit = hoistLimit - 1;
          } else {
            if (hoistLimit > 10) nextLimit = 10;
            else if (hoistLimit > 7) nextLimit = 7;
          }
        }
        local.allowHoist = nextLimit > 0;
        if (local.allowHoist) local.hoistLimit = nextLimit;
        return local.run(entry,relocatable);
      }
    } else if (optimize) {
      simplify(fn, cube && reuseCubeDescriptors, optRegalloc);
      if (prunePrologueFlag) prunePrologue(fn);
    }
    // Each scalar word takes four bytes. A VF can add a NOP and one
    // extension word. Bound all helper addresses before shortening calls.
    if (shortCalls) {
      size_t end = fn.body.size() * 4;
      for (const auto& op : fn.body) if (op.helper >= 0 || op.opcode=="PC_TABLE") end += 8;
      for (const auto& h : fn.helpers) {
        end = (end + 255) & ~size_t(255);
        if (end > 4095) {
          Selector longForm;
          longForm.reuseCubeDescriptors = reuseCubeDescriptors;
          longForm.pruneWords = pruneWords;
          longForm.forwardScalars = forwardScalars;
          longForm.reuseFrame = reuseFrame;
          longForm.earlyFrame = earlyFrame;
          longForm.prunePrologueFlag = prunePrologueFlag;
          longForm.rematFrameArgs = rematFrameArgs;
          longForm.patchConstants = patchConstants;
          longForm.coalesceCopies = coalesceCopies;
          longForm.shortLiterals = shortLiterals;
          longForm.selectLocalChoices = selectLocalChoices;
          longForm.immediateMul = immediateMul;
          longForm.barVFlag = barVFlag;
          longForm.extendDivRem = extendDivRem;
          longForm.mixedEntry = mixedEntry;
          longForm.ascendc = ascendc;
          longForm.cacheCounters = cacheCounters;
          longForm.optimize = true;
          longForm.mergeStreams = mergeStreams;
          longForm.overlapParams = overlapParams;
          longForm.overlapScalarWaits = overlapScalarWaits;
          longForm.earlyPipeSignals = earlyPipeSignals;
          longForm.pipeAwareBar = pipeAwareBar;
          longForm.optPipeSched = optPipeSched;
          longForm.optScalarPostRA = optScalarPostRA;
          longForm.optRegalloc = optRegalloc;
          longForm.optRegallocSplit = optRegallocSplit;
          longForm.optConstReuse = optConstReuse;
          longForm.optHotColdLayout = optHotColdLayout;
          longForm.optBarDowngrade = optBarDowngrade;
          longForm.optNarrowMte3Bar = optNarrowMte3Bar;
          longForm.optLdpStp = optLdpStp;
          longForm.vfOptions = vfOptions;
          longForm.immediateZero = immediateZero;
          longForm.shortCalls = false;
          longForm.allowHoist = allowHoist;
          longForm.hoistLimit = hoistLimit;
          return longForm.run(entry, relocatable);
        }
        end += h.second.size();
      }
    }
    std::vector<unsigned> regs;
    uint64_t spillBase = ~uint64_t(0);
    uint64_t spillBelow = 0;
    try {
      try { regs = allocate(fn, optRegalloc); }
      catch (const std::runtime_error&) {
        if (!optimize || !reloadScalars || (shortCalls && !fn.helpers.empty())) throw;
        regs = rematerializeScalars(fn);
        if (reuseFrame) reuseFrameLoads(fn,regs);
        if (pruneWords) pruneWordExtensions(fn, regs);
      }
    }
    catch (const std::runtime_error&) {
      // Large Cube tiles can otherwise keep one register per distinct
      // descriptor live across most of the unrolled K traversal.
      bool retryPacked = !(ascendc && optRegallocSplit) && (cube || mixedEntry) && reloadScalars && !packLowWords;
      bool exhausted = (rematerialize && !indexedBase && reloadScalars && !retryPacked) ||
                       (cube ? !optimize : entry.arg_size()<8);
      // A block-local base extends one register's live range. If the
      // ordinary retries fail, replay selection without sharing it.
      // Moving a remainder earlier lengthens its live interval. Retry
      // without that motion before rematerializing unrelated values.
      if (extendedDivRem) {
        Selector retry;
        retry.extendDivRem = false;
        retry.reuseCubeDescriptors = reuseCubeDescriptors;
        retry.pruneWords = pruneWords;
        retry.forwardScalars = forwardScalars;
        retry.reuseFrame = reuseFrame;
        retry.earlyFrame = earlyFrame;
        retry.prunePrologueFlag = prunePrologueFlag;
        retry.rematFrameArgs = rematFrameArgs;
        retry.patchConstants = patchConstants;
        retry.coalesceCopies = coalesceCopies;
        retry.shortLiterals = shortLiterals;
        retry.selectLocalChoices = selectLocalChoices;
        retry.immediateMul = immediateMul;
        retry.barVFlag = barVFlag;
        retry.mixedEntry = mixedEntry;
        retry.ascendc = ascendc;
        retry.cacheCounters = cacheCounters;
        retry.optimize = optimize;
        retry.shortCalls = shortCalls;
        retry.reuseSecondPair = reuseSecondPair;
        retry.mergeStreams = mergeStreams;
        retry.allowHoist = allowHoist;
        retry.hoistLimit = hoistLimit;
        retry.overlapParams = overlapParams;
        retry.overlapScalarWaits = overlapScalarWaits;
        retry.earlyPipeSignals = earlyPipeSignals;
        retry.pipeAwareBar = pipeAwareBar;
        retry.optPipeSched = optPipeSched;
        retry.optScalarPostRA = optScalarPostRA;
        retry.optRegalloc = optRegalloc;
        retry.optRegallocSplit = optRegallocSplit;
        retry.optConstReuse = optConstReuse;
        retry.optHotColdLayout = optHotColdLayout;
        retry.optBarDowngrade = optBarDowngrade;
        retry.optNarrowMte3Bar = optNarrowMte3Bar;
        retry.optLdpStp = optLdpStp;
        retry.vfOptions = vfOptions;
        retry.immediateZero = immediateZero;
        return retry.run(entry,relocatable);
      }
      if (exhausted && !usedCounterCache) {
        if (!ascendc) throw;
        uint64_t newFrame = stackFrameSize;
        if (optRegallocSplit) spillBase = (stackFrameSize + 7) & ~uint64_t(7);
        regs = spillAndAllocate(fn, newFrame, optRegalloc, optRegallocSplit, &spillBelow);
        require(newFrame + spillBelow <= 0x100000, "stack frame exceeds 1MB");
        if (newFrame > stackFrameSize) {
          uint64_t baseOff = 0x100000 - newFrame;
          if (stackFrameSize > 0) {
            bool patched = false;
            for (size_t i = 0; i + 1 < fn.body.size(); ++i) {
              if (fn.body[i].opcode == "LABEL" || fn.body[i].symbolic) break;
              if (fn.body[i].opcode == "MOVI" && fn.body[i].args.size() >= 2 &&
                  !fn.body[i].args[0].virt && fn.body[i].args[0].value == 29 &&
                  fn.body[i+1].opcode == "MOVK" && fn.body[i+1].args.size() >= 3 &&
                  !fn.body[i+1].args[0].virt && fn.body[i+1].args[0].value == 29 &&
                  !fn.body[i+1].args[2].virt && fn.body[i+1].args[2].value == 1) {
                fn.body[i].args[1].value = int64_t(baseOff & 65535);
                fn.body[i+1].args[1].value = int64_t((baseOff >> 16) & 65535);
                patched = true;
                break;
              }
            }
            require(patched, "missing existing X29 stack prologue");
            stackFrameSize = newFrame;
          } else {
            MachineFunction pro;
            pro.registers = fn.registers;
            pro.group = fn.group + 1;
            pro.emit("MOVI", {29, int64_t(baseOff & 65535)});
            pro.emit("MOVK", {29, int64_t((baseOff >> 16) & 65535), 1});
            auto sys = pro.temp(), para = pro.temp(), cid = pro.temp(), mask = pro.temp(), prod = pro.temp();
            pro.emit("MOV_SPR2X", {sys, 67});
            pro.emit("MOV_SPR2X", {para, 4});
            pro.emit("ADD", {29, 29, sys});
            pro.emit("MOV_SPR2X", {cid, 16});
            pro.emit("MOVI", {mask, 32767});
            pro.emit("SHRI", {para, 52, 1});
            pro.emit("AND", {cid, cid, mask});
            pro.emit("ADDI", {para, para, 2});
            pro.emit("SHLI", {para, 14, 3});
            pro.emit("ADDI", {cid, cid, 1});
            pro.emit("MUL", {prod, cid, para});
            pro.emit("ADD", {29, 29, prod});
            ++pro.group;
            fn.registers = pro.registers;
            fn.group = pro.group;
            size_t insertPos = 0;
            if (fn.body.size() >= 2 &&
                fn.body[0].opcode == "MOV_SPR2X" && !fn.body[0].args[0].virt && fn.body[0].args[0].value == 0 &&
                fn.body[1].opcode == "MOVK" && !fn.body[1].args[0].virt && fn.body[1].args[0].value == 0) {
              insertPos = 2;
            }
            fn.body.insert(fn.body.begin() + insertPos, pro.body.begin(), pro.body.end());
            stackFrameSize = newFrame;
            uint64_t spillBelow2 = 0;
            regs = spillAndAllocate(fn, stackFrameSize, optRegalloc, optRegallocSplit, &spillBelow2);
            spillBelow = std::max(spillBelow, spillBelow2);
          }
        }
      } else {
      Selector local;
      local.reuseCubeDescriptors = reuseCubeDescriptors;
      local.pruneWords = pruneWords;
      local.forwardScalars = forwardScalars;
      local.reuseFrame = reuseFrame;
      local.earlyFrame = earlyFrame;
      local.prunePrologueFlag = prunePrologueFlag;
      local.rematFrameArgs = rematFrameArgs;
      local.patchConstants = patchConstants;
      local.coalesceCopies = coalesceCopies;
      local.shortLiterals = shortLiterals;
      local.selectLocalChoices = selectLocalChoices;
      local.immediateMul = immediateMul;
      local.barVFlag = barVFlag;
      local.mixedEntry = mixedEntry;
      local.ascendc = ascendc;
      local.extendDivRem = extendDivRem;
      local.cacheCounters = cacheCounters && !exhausted;
      local.optimize = optimize;
      local.shortCalls = shortCalls && !rematerialize;
      local.allowHoist = false;
      local.overlapParams = overlapParams;
      local.overlapScalarWaits = overlapScalarWaits;
      local.earlyPipeSignals = earlyPipeSignals;
      local.pipeAwareBar = pipeAwareBar;
      local.optPipeSched = optPipeSched;
      local.optScalarPostRA = optScalarPostRA;
      local.optRegalloc = optRegalloc;
      local.optRegallocSplit = optRegallocSplit;
      local.optConstReuse = optConstReuse;
      local.optHotColdLayout = optHotColdLayout;
      local.optBarDowngrade = optBarDowngrade;
      local.optNarrowMte3Bar = optNarrowMte3Bar;
      local.optLdpStp = optLdpStp;
      local.vfOptions = vfOptions;
      local.immediateZero = immediateZero;
      if (exhausted) {
        local.reuseSecondPair = reuseSecondPair;
        return local.run(entry,relocatable);
      }
      local.reloadScalars = rematerialize && !indexedBase;
      local.packCounters = retryPacked;
      local.packLowWords = retryPacked && packCounters;
      local.rematerialize = true;
      local.reuseIndexedBase = !rematerialize;
      return local.run(entry,relocatable);
      }
    }
    if (optimize && forwardScalars) forwardRebuilt(fn,regs);
    if (optimize && (optScalarPostRA || optConstReuse)) optimizeScalarPostRA(fn, regs, optConstReuse, spillBase);
    if (optimize && (patchConstants || optConstReuse)) patchLiterals(fn,regs);
    if (optimize && (optBarDowngrade || optNarrowMte3Bar)) downgradeBarAll(fn, nullptr, optNarrowMte3Bar);
    if (optimize) schedule(fn, regs, ScheduleOptions{overlapParams, overlapScalarWaits, earlyPipeSignals, pipeAwareBar, optPipeSched, spillBase});
    if (optimize && earlyFrame) prefetchFrameLoads(fn,regs);
    if (optimize && coalesceCopies) coalesceScalarCopies(fn,regs);
    if (optimize && (optScalarPostRA || optConstReuse)) optimizeScalarPostRA(fn, regs, optConstReuse, spillBase);
    if (optimize && optLdpStp) pairLdpStp(fn, regs);
    if (optimize && optHotColdLayout) layoutBlocks(fn, regs);
    uint32_t schedMode = 0;
    if (const auto* M = entry.getParent()) {
      if (const auto* named = M->getNamedMetadata("hivm.annotations")) {
        for (unsigned i = 0; i < named->getNumOperands(); ++i) {
          const auto* md = named->getOperand(i);
          if (!md || md->getNumOperands() < 3) continue;
          const auto* fnMd = llvm::dyn_cast_or_null<llvm::ValueAsMetadata>(md->getOperand(0));
          const auto* keyMd = llvm::dyn_cast_or_null<llvm::MDString>(md->getOperand(1));
          const auto* valMd = llvm::dyn_cast_or_null<llvm::ConstantAsMetadata>(md->getOperand(2));
          if (!fnMd || !keyMd || !valMd) continue;
          if (fnMd->getValue() != &entry || keyMd->getString() != "launch-schedule-mode") continue;
          if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(valMd->getValue())) {
            schedMode = static_cast<uint32_t>(ci->getZExtValue());
          }
        }
      }
    }
    return emitElf(entry.getName().str(), assemble(fn, regs, true), types, fn.helpers, relocatable, fn.pool, cube, uint32_t(stackFrameSize + spillBelow), schedMode);
  }
};

struct MixedSignature {
  std::string base;
  std::vector<std::string> types;
};

struct ScalarOptions {
  bool aic = false, aiv = false, coalesce = false;
  bool shortLiterals = false, selectLocalChoices = false, simtVSync = false, immediateMul = false, barVFlag = false, vfRecipDiv = false, prunePrologue = false, rematFrameArgs = false, overlapScalarWaits = false, earlyPipeSignals = false, pipeAwareBar = false, optPipeSched = false, optScalarPostRA = false, optRegalloc = false, optRegallocSplit = false, optConstReuse = false, optHotColdLayout = false, optBarDowngrade = false, optNarrowMte3Bar = false, optUnrollCubeLoops = false, optLsr = false, optLdpStp = false;
};

// Eliminate side-effect-free counted single-block loops with no live-out values
// (e.g. residual address-math loops left behind after VF loop outlining).
void eliminateDeadPureLoops(Function& fn) {
  std::vector<BasicBlock*> toErase;
  for (auto& bb : fn) {
    auto* br = dyn_cast<BranchInst>(bb.getTerminator());
    if (!br || !br->isConditional()) continue;
    BasicBlock* tBB = br->getSuccessor(0);
    BasicBlock* fBB = br->getSuccessor(1);
    BasicBlock* exitBB = nullptr;
    bool backOnTrue = false;
    if (tBB == &bb && fBB != &bb) { exitBB = fBB; backOnTrue = true; }
    else if (fBB == &bb && tBB != &bb) { exitBB = tBB; backOnTrue = false; }
    else continue;

    BasicBlock* pre = nullptr;
    unsigned nPred = 0;
    bool hasSelf = false;
    for (BasicBlock* p : predecessors(&bb)) {
      ++nPred;
      if (p == &bb) hasSelf = true;
      else pre = p;
    }
    if (!hasSelf || nPred != 2 || !pre) continue;

    // Require no live-out values and no side-effecting instructions.
    bool pureAndDead = true;
    for (auto& inst : bb) {
      if (inst.isTerminator()) continue;
      if (!isa<PHINode>(inst) && (inst.mayHaveSideEffects() || inst.mayReadOrWriteMemory())) {
        pureAndDead = false; break;
      }
      for (User* u : inst.users()) {
        auto* ui = dyn_cast<llvm::Instruction>(u);
        if (!ui || ui->getParent() != &bb) { pureAndDead = false; break; }
      }
      if (!pureAndDead) break;
    }
    if (!pureAndDead) continue;

    // Verify finite counted termination: iv = phi [0, pre], [ivNext, bb],
    // ivNext = add iv, 1, cmp = icmp eq/ne/ult ivNext, tripCount.
    auto* cmp = dyn_cast<ICmpInst>(br->getCondition());
    if (!cmp || cmp->getParent() != &bb) continue;
    auto pred = cmp->getPredicate();
    bool eqExit = (!backOnTrue && pred == CmpInst::ICMP_EQ) ||
                  (backOnTrue && (pred == CmpInst::ICMP_NE ||
                                  pred == CmpInst::ICMP_ULT ||
                                  pred == CmpInst::ICMP_SLT));
    if (!eqExit) continue;
    auto checkIV = [&](Value* lhs, Value* rhs) {
      auto* inc = dyn_cast<BinaryOperator>(lhs);
      if (!inc || inc->getParent() != &bb || inc->getOpcode() != llvm::Instruction::Add) return false;
      auto* one = dyn_cast<ConstantInt>(inc->getOperand(1));
      if (!one || !one->isOne()) return false;
      auto* phi = dyn_cast<PHINode>(inc->getOperand(0));
      if (!phi || phi->getParent() != &bb) return false;
      int preIdx = phi->getBasicBlockIndex(pre);
      int backIdx = phi->getBasicBlockIndex(&bb);
      if (preIdx < 0 || backIdx < 0) return false;
      auto* zero = dyn_cast<ConstantInt>(phi->getIncomingValue(preIdx));
      if (!zero || !zero->isZero() || phi->getIncomingValue(backIdx) != inc) return false;
      if (auto* ri = dyn_cast<llvm::Instruction>(rhs); ri && ri->getParent() == &bb) return false;
      return true;
    };
    if (!checkIV(cmp->getOperand(0), cmp->getOperand(1)) &&
        !((pred == CmpInst::ICMP_EQ || pred == CmpInst::ICMP_NE) &&
          checkIV(cmp->getOperand(1), cmp->getOperand(0))))
      continue;

    // Ensure exitBB does not already have `pre` as a predecessor if exitBB has PHIs.
    bool exitHasPhis = isa<PHINode>(exitBB->front());
    bool preHasExit = false;
    if (exitHasPhis) {
      for (BasicBlock* s : successors(pre))
        if (s == exitBB) { preHasExit = true; break; }
      if (preHasExit) continue;
    }

    llvm::Instruction* preTerm = pre->getTerminator();
    for (unsigned s = 0; s < preTerm->getNumSuccessors(); ++s)
      if (preTerm->getSuccessor(s) == &bb) preTerm->setSuccessor(s, exitBB);
    if (exitHasPhis) {
      for (auto& phi : exitBB->phis()) {
        int idx = phi.getBasicBlockIndex(&bb);
        if (idx >= 0) phi.setIncomingBlock(idx, pre);
      }
    }
    toErase.push_back(&bb);
  }
  for (BasicBlock* bb : toErase) {
    bb->dropAllReferences();
    bb->eraseFromParent();
  }
}

// Widen provably 8-byte-aligned constant-byte fill loops:
//   for (i = 0; i < N; ++i) *(i8*)(base + i) = C   (N >= 16, N % 8 == 0)
// into 64-bit store loops:
//   for (i = 0; i < N/8; ++i) *((i64*)base + i) = splat64(C).
void widenConstantByteStoreLoops(Function& fn) {
  auto isAligned8 = [](const Value* ptr, unsigned storeAlign) -> bool {
    if (storeAlign >= 8) return true;
    auto isMultiple8 = [](const Value* v) -> bool {
      if (auto* c = dyn_cast<ConstantInt>(v)) return (c->getZExtValue() % 8) == 0;
      if (auto* add = dyn_cast<BinaryOperator>(v);
          add && add->getOpcode() == llvm::Instruction::Add) {
        auto* c = dyn_cast<ConstantInt>(add->getOperand(1));
        auto* call = dyn_cast<CallInst>(add->getOperand(0));
        if (c && (c->getZExtValue() % 8) == 0 && call && call->getCalledFunction() &&
            call->getCalledFunction()->getName() == "llvm.hivm.GET.SYS.VA.BASE")
          return true;
      }
      return false;
    };
    if (auto* gep = dyn_cast<GetElementPtrInst>(ptr)) {
      if (gep->getNumIndices() != 1) return false;
      const Value* base = gep->getPointerOperand();
      const Value* idx = gep->getOperand(1);
      bool baseOk = false;
      if (auto* ce = dyn_cast<ConstantExpr>(base);
          ce && ce->getOpcode() == llvm::Instruction::IntToPtr) {
        if (auto* c = dyn_cast<ConstantInt>(ce->getOperand(0)))
          baseOk = (c->getZExtValue() % 8) == 0;
      } else if (auto* i2p = dyn_cast<IntToPtrInst>(base)) {
        baseOk = isMultiple8(i2p->getOperand(0));
      }
      return baseOk && isMultiple8(idx);
    }
    if (auto* a = dyn_cast<AllocaInst>(ptr)) return a->getAlign().value() >= 8;
    return false;
  };

  for (auto& bb : fn) {
    auto* br = dyn_cast<BranchInst>(bb.getTerminator());
    if (!br || !br->isConditional()) continue;
    BasicBlock* tBB = br->getSuccessor(0);
    BasicBlock* fBB = br->getSuccessor(1);
    bool backOnTrue = (tBB == &bb && fBB != &bb);
    bool backOnFalse = (fBB == &bb && tBB != &bb);
    if (!backOnTrue && !backOnFalse) continue;

    BasicBlock* pre = nullptr;
    unsigned nPred = 0;
    bool hasSelf = false;
    for (BasicBlock* p : predecessors(&bb)) {
      ++nPred;
      if (p == &bb) hasSelf = true;
      else pre = p;
    }
    if (!hasSelf || nPred != 2 || !pre) continue;

    PHINode* iv = nullptr;
    GetElementPtrInst* gep = nullptr;
    StoreInst* st = nullptr;
    BinaryOperator* inc = nullptr;
    ICmpInst* cmp = dyn_cast<ICmpInst>(br->getCondition());
    if (!cmp || cmp->getParent() != &bb) continue;
    bool ok = true;
    for (auto& inst : bb) {
      if (&inst == br || &inst == cmp) continue;
      for (User* u : inst.users()) {
        auto* ui = dyn_cast<llvm::Instruction>(u);
        if (!ui || ui->getParent() != &bb) { ok = false; break; }
      }
      if (!ok) break;
      if (auto* p = dyn_cast<PHINode>(&inst)) {
        if (iv) { ok = false; break; }
        iv = p;
      } else if (auto* g = dyn_cast<GetElementPtrInst>(&inst)) {
        if (gep) { ok = false; break; }
        gep = g;
      } else if (auto* s = dyn_cast<StoreInst>(&inst)) {
        if (st || s->isVolatile() || s->isAtomic()) { ok = false; break; }
        st = s;
      } else if (auto* b = dyn_cast<BinaryOperator>(&inst)) {
        if (inc) { ok = false; break; }
        inc = b;
      } else {
        ok = false; break;
      }
    }
    if (!ok || !iv || !gep || !st || !inc) continue;
    if (!iv->getType()->isIntegerTy(64)) continue;
    int preIdx = iv->getBasicBlockIndex(pre);
    int backIdx = iv->getBasicBlockIndex(&bb);
    if (preIdx < 0 || backIdx < 0) continue;
    auto* zero = dyn_cast<ConstantInt>(iv->getIncomingValue(preIdx));
    if (!zero || !zero->isZero() || iv->getIncomingValue(backIdx) != inc) continue;
    if (inc->getOpcode() != llvm::Instruction::Add || inc->getOperand(0) != iv) continue;
    auto* one = dyn_cast<ConstantInt>(inc->getOperand(1));
    if (!one || !one->isOne()) continue;

    auto pred = cmp->getPredicate();
    bool eqExit = (!backOnTrue && pred == CmpInst::ICMP_EQ) ||
                  (backOnTrue && (pred == CmpInst::ICMP_NE || pred == CmpInst::ICMP_ULT));
    if (!eqExit) continue;
    unsigned tripOp = (cmp->getOperand(0) == inc) ? 1 : (cmp->getOperand(1) == inc ? 0 : 2);
    if (tripOp == 2) continue;
    auto* tripC = dyn_cast<ConstantInt>(cmp->getOperand(tripOp));
    if (!tripC || tripC->getZExtValue() < 16 || (tripC->getZExtValue() % 8) != 0) continue;

    auto* byteVal = dyn_cast<ConstantInt>(st->getValueOperand());
    if (!byteVal || !byteVal->getType()->isIntegerTy(8)) continue;
    if (st->getPointerOperand() != gep || !gep->hasOneUse()) continue;
    if (!gep->getSourceElementType()->isIntegerTy(8) || gep->getNumIndices() != 1 ||
        gep->getOperand(1) != iv) continue;
    if (!isAligned8(gep->getPointerOperand(), unsigned(st->getAlign().value()))) continue;

    uint64_t b = byteVal->getZExtValue() & 0xffULL;
    uint64_t splat = b * 0x0101010101010101ULL;
    Type* i64Ty = Type::getInt64Ty(fn.getContext());
    auto* newGep = GetElementPtrInst::Create(i64Ty, gep->getPointerOperand(), {iv}, "", st->getIterator());
    newGep->setIsInBounds(gep->isInBounds());
    new StoreInst(ConstantInt::get(i64Ty, splat), newGep, false, Align(8), st->getIterator());
    st->eraseFromParent();
    gep->eraseFromParent();
    cmp->setOperand(tripOp, ConstantInt::get(i64Ty, tripC->getZExtValue() / 8));
  }
}

// Hoist loop-invariant pure VF intrinsics (pset, vci, vbr, vdups, pure elementwise
// shifts/adds/logic) from a loop header into its unique unconditional preheader.
void hoistVFLoopInvariants(Function& fn) {
  auto isPureVFIntrinsic = [](StringRef name) {
    if (!name.consume_front("llvm.hivm.")) return false;
    return name.starts_with("pset.") || name.starts_with("vci.") ||
           name.starts_with("vbr.") || name.starts_with("vdups.") ||
           name.starts_with("vshrs.") || name.starts_with("vshls.") ||
           name.starts_with("vadds.") || name.starts_with("vmuls.") ||
           name.starts_with("vand.") || name.starts_with("vor.") ||
           name.starts_with("vxor.") || name.starts_with("vadd.") ||
           name.starts_with("vsub.") || name.starts_with("vmul.") ||
           name.starts_with("vselr.");
  };
  for (auto& bb : fn) {
    // Identify a loop header with a unique unconditional non-loop preheader
    // that is the function entry block (strictly dominates the entire loop).
    BasicBlock* entryBB = &fn.getEntryBlock();
    if (&bb == entryBB) continue;
    auto* preBr = dyn_cast<BranchInst>(entryBB->getTerminator());
    if (!preBr || preBr->isConditional() || preBr->getSuccessor(0) != &bb) continue;
    bool hasBackPred = false;
    for (BasicBlock* p : predecessors(&bb))
      if (p != entryBB) hasBackPred = true;
    if (!hasBackPred) continue;

    std::vector<llvm::Instruction*> toMove;
    std::set<Value*> moved;
    for (auto& inst : bb) {
      if (isa<PHINode>(inst) || inst.isTerminator()) continue;
      bool pure = false;
      if (auto* call = dyn_cast<CallInst>(&inst)) {
        if (auto* callee = call->getCalledFunction())
          pure = isPureVFIntrinsic(callee->getName());
      } else if (isa<BinaryOperator>(inst) || isa<CastInst>(inst)) {
        pure = true;
      }
      if (!pure) continue;
      bool inv = true;
      for (Value* op : inst.operands()) {
        if (auto* oi = dyn_cast<llvm::Instruction>(op)) {
          if (oi->getParent() != entryBB && !moved.count(oi)) {
            inv = false; break;
          }
        }
      }
      if (inv) {
        toMove.push_back(&inst);
        moved.insert(&inst);
      }
    }
    for (llvm::Instruction* inst : toMove)
      inst->moveBefore(preBr->getIterator());
  }
}

void foldReciprocalDivs(Module& module) {
  auto isFullMask = [](Value* v) {
    auto* c = dyn_cast_or_null<CallInst>(v);
    if (!c || !c->getCalledFunction() || c->getCalledFunction()->getName() != "llvm.hivm.pge.b32" || c->arg_size() != 2)
      return false;
    auto* a = dyn_cast<ConstantInt>(c->getArgOperand(0));
    auto* b = dyn_cast<ConstantInt>(c->getArgOperand(1));
    return a && b && a->isZero() && b->isZero();
  };
  auto dupConst = [](Value* v) -> std::optional<float> {
    auto* c = dyn_cast_or_null<CallInst>(v);
    if (!c || !c->getCalledFunction() || c->getCalledFunction()->getName() != "llvm.hivm.vdups.z.v64f32" || c->arg_size() != 3)
      return {};
    if (auto* fp = dyn_cast<ConstantFP>(c->getArgOperand(0)))
      return fp->getValueAPF().convertToFloat();
    return {};
  };
  for (auto& fn : module) {
    if (fn.isDeclaration() || fn.getCallingConv() != 999) continue;
    for (auto& bb : fn) {
      std::map<Value*, CallInst*> recips;
      SmallVector<CallInst*, 8> divs;
      for (auto& inst : bb) {
        auto* c = dyn_cast<CallInst>(&inst);
        if (!c || !c->getCalledFunction() || c->getCalledFunction()->getName() != "llvm.hivm.vdiv.s.x.v64f32" ||
            c->arg_size() != 3 || !isFullMask(c->getArgOperand(2))) continue;
        divs.push_back(c);
        auto val = dupConst(c->getArgOperand(0));
        if (val && *val == 1.0f && !recips.count(c->getArgOperand(1)))
          recips[c->getArgOperand(1)] = c;
      }
      if (recips.empty()) continue;
      auto* vecTy = FixedVectorType::get(Type::getFloatTy(module.getContext()), 64);
      auto* predTy = FixedVectorType::get(Type::getInt1Ty(module.getContext()), 256);
      auto vmulFn = module.getOrInsertFunction("llvm.hivm.vmul.s.x.v64f32", vecTy, vecTy, vecTy, predTy);
      auto vmulsFn = module.getOrInsertFunction("llvm.hivm.vmuls.s.x.v64f32", vecTy, vecTy, Type::getFloatTy(module.getContext()), predTy);
      for (auto& [denom, inv] : recips) {
        if (auto* dInst = dyn_cast<llvm::Instruction>(denom)) {
          if (dInst->getParent() == &bb) {
            if (auto* mInst = dyn_cast<llvm::Instruction>(inv->getArgOperand(2)))
              if (mInst->getParent() == &bb) mInst->moveAfter(dInst);
            inv->moveAfter(dInst);
            if (auto* mInst = dyn_cast<llvm::Instruction>(inv->getArgOperand(2)))
              if (mInst->getParent() == &bb) mInst->moveBefore(inv->getIterator());
          }
        }
      }
      for (auto* c : divs) {
        auto it = recips.find(c->getArgOperand(1));
        if (it == recips.end() || it->second == c) continue;
        CallInst* inv = it->second;
        IRBuilder<> b(c);
        auto val = dupConst(c->getArgOperand(0));
        Value* rep = (val && *val == -1.0f)
            ? static_cast<Value*>(b.CreateCall(vmulsFn, {inv, ConstantFP::get(Type::getFloatTy(module.getContext()), -1.0f), c->getArgOperand(2)}))
            : static_cast<Value*>(b.CreateCall(vmulFn, {c->getArgOperand(0), inv, c->getArgOperand(2)}));
        c->replaceAllUsesWith(rep);
        c->eraseFromParent();
      }
    }
  }
}

Bytes compile(StringRef input, bool optimize, bool relocatable, bool mergeInit, bool reusePair, unsigned grid, bool emitCubeIR, MixedSignature* pair = nullptr, bool vectorSide = false, bool mergeStreams = true, StreamMode streamMode = StreamMode::HostTrips, bool overlapParams = false, VFOptions vfOptions = {}, bool immediateZero = false, bool reuseCubeDescriptors = false, bool pruneWords = false, bool forwardScalars = false, ScalarOptions literals = {}, bool reuseFrame = false, bool earlyFrame = false, StringRef kernelName = "", std::optional<unsigned> hoistLimitOverride = {}) {
  LLVMContext context;
  auto file = MemoryBuffer::getFile(input);
  if (!file) throw std::runtime_error(file.getError().message());
  auto text = normalizeIR((*file)->getBuffer().str());
  SMDiagnostic diagnostic;
  auto module = parseIR(MemoryBufferRef(text, input), diagnostic, context);
  if (!module) {
    diagnostic.print("acc-a5-native", errs());
    throw std::invalid_argument("LLVM IR reader failed");
  }
  require(!verifyModule(*module, &errs()), "invalid LLVM module");
  require(module->getTargetTriple() == "hiipu64-hisilicon-cce", "unexpected target triple");
  lowerSimtScans(*module);
  lowerIndependentSimt(*module, literals.simtVSync);
  if (optimize) {
    foldVectorClamp(*module);
    foldVectorDiv(*module);
    if (literals.vfRecipDiv) foldReciprocalDivs(*module);
  }
  Function* entry = nullptr;
  for (auto& f : *module) {
    if (f.isDeclaration()) continue;
    // The template library can leave unreferenced SIMT helpers in scalar IR.
    // Reject any live reference not handled by the SIMT lowering passes.
    if (f.hasInternalLinkage() && f.getCallingConv() == 998) {
      require(f.use_empty(), "unsupported live SIMT entry reference");
      continue;
    }
    if (f.hasInternalLinkage() && f.getCallingConv() == 999) continue;
    if (!kernelName.empty()) {
      StringRef expectedSuffix = pair ? (vectorSide ? "_mix_aiv" : "_mix_aic") : "";
      if (f.getName() == kernelName ||
          (!expectedSuffix.empty() && f.getName() == (kernelName.str() + expectedSuffix.str()))) {
        require((f.hasExternalLinkage() || f.hasWeakODRLinkage()) && f.getCallingConv() == 0,
                "invalid selected CCE entry");
        entry = &f;
      }
      continue;
    }
    if (f.getName() == "__init_kfc_workspace_addr") continue;
    require(!entry && (f.hasExternalLinkage() || f.hasWeakODRLinkage()) && f.getCallingConv() == 0, "expected one CCE entry");
    entry = &f;
  }
  require(entry, "missing CCE entry");
  if (entry->hasFnAttribute("target-cpu")) {
    auto cpu = entry->getFnAttribute("target-cpu").getValueAsString();
    if (cpu == "dav-c310-vec" || cpu == "dav-c310-cube") {
      entry->addFnAttr("target-cpu", "dav-c310");
      if (!pair && !entry->hasFnAttribute("vec-only-kernel") && !entry->hasFnAttribute("cube-only-kernel"))
        entry->addFnAttr(cpu == "dav-c310-vec" ? "vec-only-kernel" : "cube-only-kernel");
    }
  }
  if (pair) {
    StringRef suffix = vectorSide ? "_mix_aiv" : "_mix_aic";
    auto baseRef = entry->getName();
    bool hasSuffix = baseRef.consume_back(suffix);
    std::string base = baseRef.str();
    require((hasSuffix || !kernelName.empty()) && !base.empty(), "expected paired _mix_aic and _mix_aiv entries");
    if (!hasSuffix) entry->setName(base + suffix.str());
    require(!entry->hasFnAttribute("cube-only-kernel") && !entry->hasFnAttribute("vec-only-kernel"),
            "mixed input must not declare a single-core entry");
    std::vector<std::string> types;
    for (auto& arg : entry->args()) types.push_back(abi(arg.getType()));
    if (!vectorSide) *pair = {base,types};
    else require(pair->base==base && pair->types==types,"mixed entry names or parameter types differ");
    entry->addFnAttr(vectorSide ? "vec-only-kernel" : "cube-only-kernel");
    if (vectorSide && optimize) {
      simplifyEmptyTripTest(*entry);
      SmallVector<AllocaInst*> counters;
      for (auto& block : *entry) for (auto& inst : block) {
        auto* slot = dyn_cast<AllocaInst>(&inst);
        if (!slot || slot->isArrayAllocation() || !slot->getAllocatedType()->isIntegerTy(32) ||
            !isAllocaPromotable(slot)) continue;
        auto* init = dyn_cast_or_null<StoreInst>(slot->getNextNode());
        if (init && init->isSimple() && init->getPointerOperand()==slot &&
            ub_analysis::is(init->getValueOperand(),0)) counters.push_back(slot);
      }
      if (!counters.empty()) {
        DominatorTree dom(*entry);
        PromoteMemToReg(counters,dom);
      }
    }
  }
  if (!kernelName.empty()) {
    // Inline non-VF scalar helper functions called by Ascend C kernels.
    for (unsigned round = 0; round < 64; ++round) {
      CallInst* target = nullptr;
      for (auto& bb : *entry) {
        for (auto& inst : bb) {
          auto* call = dyn_cast<CallInst>(&inst);
          if (!call) continue;
          auto* callee = call->getCalledFunction();
          if (callee && !callee->isDeclaration() && callee != entry &&
              callee->getCallingConv() != 999 && call->getCallingConv() != 999) {
            target = call;
            break;
          }
        }
        if (target) break;
      }
      if (!target) break;
      InlineFunctionInfo ifi;
      if (!InlineFunction(*target, ifi).isSuccess()) break;
    }
  }
  foldPadSlots(*entry);
  simplifyFrame(*entry, literals.optUnrollCubeLoops);
  // Promote promotable static allocas and drop lifetime-only dead allocas.
  {
    SmallVector<AllocaInst*, 8> allocas, promotable;
    for (auto& inst : entry->getEntryBlock())
      if (auto* slot = dyn_cast<AllocaInst>(&inst)) allocas.push_back(slot);
    for (auto* slot : allocas) {
      bool onlyLifetime = true;
      for (auto* u : slot->users()) {
        auto* call = dyn_cast<CallInst>(u);
        if (!call || (call->getIntrinsicID() != Intrinsic::lifetime_start &&
                      call->getIntrinsicID() != Intrinsic::lifetime_end)) {
          onlyLifetime = false;
          break;
        }
      }
      if (onlyLifetime) {
        SmallVector<llvm::Instruction*, 4> deadUsers;
        for (auto* u : slot->users()) deadUsers.push_back(cast<llvm::Instruction>(u));
        for (auto* u : deadUsers) u->eraseFromParent();
        slot->eraseFromParent();
      } else if (isAllocaPromotable(slot)) {
        promotable.push_back(slot);
      }
    }
    if (!promotable.empty()) {
      DominatorTree dom(*entry);
      PromoteMemToReg(promotable, dom);
    }
  }
  if (!entry->hasFnAttribute("cube-only-kernel")) simplifyUBTransfers(*entry,pair!=nullptr);
  require(!grid || entry->hasFnAttribute("cube-only-kernel"), "grid specialization requires Cube");
  if (entry->hasFnAttribute("cube-only-kernel")) simplifyCubeState(*entry,grid,optimize);
  if (entry->hasFnAttribute("cube-only-kernel")) unrollCubePhases(*entry);
  if (optimize && mergeInit) mergeUbInitializers(*entry);
  expandStaticPath(*entry);
  if (optimize) sharePhaseAddresses(*entry);
  // A legal LLVM block list need not follow control flow. Preserve an
  // already usable layout for fallthrough and branch scheduling. Otherwise
  // visit dominators before their uses, including out-of-line loop latches.
  SmallPtrSet<BasicBlock*,32> reached;
  reached.insert(&entry->front());
  for (auto& block : *entry) {
    if (!reached.count(&block)) {
      ReversePostOrderTraversal<Function*> order(entry);
      require(size_t(std::distance(order.begin(),order.end()))==entry->size(), "unreachable basic block");
      BasicBlock* previous = nullptr;
      for (auto* next : order) {
        if (previous && previous->getNextNode()!=next) next->moveAfter(previous);
        previous = next;
      }
      break;
    }
    for (auto* successor : successors(&block)) reached.insert(successor);
  }
  Selector selector;
  if (optimize && mergeStreams && !pair) {
    optimizeStandaloneStream(*entry,selector.standaloneStream,streamMode);
    selector.streamMode = streamMode;
  }
  require(!verifyModule(*module, &errs()), "invalid normalized module");
  if (emitCubeIR) {
    require(entry->hasFnAttribute("cube-only-kernel") && !relocatable, "expected Cube IR output without -c");
    std::string result;
    raw_string_ostream stream(result);
    module->print(stream,nullptr);
    return Bytes(result.begin(),result.end());
  }
  bool defaultAscendcOpt = !kernelName.empty() && optimize;
  selector.reuseCubeDescriptors = reuseCubeDescriptors || defaultAscendcOpt;
  selector.pruneWords = pruneWords || defaultAscendcOpt;
  selector.forwardScalars = forwardScalars || defaultAscendcOpt;
  selector.reuseFrame = reuseFrame;
  selector.earlyFrame = earlyFrame;
  selector.prunePrologueFlag = literals.prunePrologue;
  selector.rematFrameArgs = literals.rematFrameArgs;
  selector.coalesceCopies = literals.coalesce || defaultAscendcOpt;
  selector.shortLiterals = literals.shortLiterals || defaultAscendcOpt;
  selector.selectLocalChoices = literals.selectLocalChoices;
  selector.immediateMul = literals.immediateMul || defaultAscendcOpt;
  selector.barVFlag = literals.barVFlag;
  selector.patchConstants = entry->hasFnAttribute("cube-only-kernel") ? literals.aic : literals.aiv;
  selector.optimize = selector.shortCalls = optimize;
  selector.mixedEntry = pair != nullptr;
  selector.ascendc = !kernelName.empty();
  selector.overlapParams = overlapParams;
  selector.overlapScalarWaits = literals.overlapScalarWaits;
  selector.earlyPipeSignals = literals.earlyPipeSignals;
  selector.pipeAwareBar = literals.pipeAwareBar;
  selector.optPipeSched = literals.optPipeSched;
  selector.optScalarPostRA = literals.optScalarPostRA;
  selector.optRegalloc = literals.optRegalloc || literals.optRegallocSplit;
  selector.optRegallocSplit = literals.optRegallocSplit;
  selector.optConstReuse = literals.optConstReuse;
  selector.optHotColdLayout = literals.optHotColdLayout;
  selector.optBarDowngrade = literals.optBarDowngrade;
  selector.optNarrowMte3Bar = literals.optNarrowMte3Bar;
  selector.optLdpStp = literals.optLdpStp;
  selector.vfOptions = vfOptions;
  selector.immediateZero = immediateZero;
  selector.reuseSecondPair = reusePair;
  selector.mergeStreams = mergeStreams;
  if (hoistLimitOverride) {
    selector.allowHoist = *hoistLimitOverride > 0;
    selector.hoistLimit = *hoistLimitOverride;
  } else if (optimize && entry->hasFnAttribute("cube-only-kernel")) {
    for (const auto& block : *entry)
      for (const auto& inst : block)
        if (auto* call = dyn_cast<CallInst>(&inst))
          if (auto* f = call->getCalledFunction()) {
            auto op = cubeOp(f->getName());
            if (op == CubeOp::MadS8 || op == CubeOp::MadBF16 || op == CubeOp::MadFP16 ||
                f->getName().starts_with("llvm.hivm.MMAD.MX."))
              selector.hoistLimit = 14;
          }
  }
  if (selector.ascendc) {
    // Inline non-VF device helper functions before lowering.
    for (unsigned round = 0; round < 16; ++round) {
      std::vector<CallInst*> toInline;
      for (auto& block : *entry)
        for (auto& inst : block)
          if (auto* call = dyn_cast<CallInst>(&inst))
            if (auto* callee = call->getCalledFunction();
                callee && !callee->isDeclaration() && callee != entry &&
                callee->getCallingConv() != 999 && call->getCallingConv() != 999)
              toInline.push_back(call);
      if (toInline.empty()) break;
      bool changed = false;
      for (auto* call : toInline) {
        InlineFunctionInfo ifi;
        if (InlineFunction(*call, ifi).isSuccess()) changed = true;
      }
      if (!changed) break;
    }
  }
  if (optimize) {
    eliminateDeadPureLoops(*entry);
    widenConstantByteStoreLoops(*entry);
    if (literals.optLsr) reduceLoopStrength(*entry);
    for (auto& f : *module)
      if (!f.isDeclaration() && f.getCallingConv() == 999)
        hoistVFLoopInvariants(f);
  }
  return selector.run(*entry, relocatable);
}
}
}

int main(int argc, char** argv) {
  try {
    bool optimize = false, relocatable = false, mergeInit = false, reusePair = false, mergeStreams = true;
    bool reuseCubeDescriptors = false, pruneWords = false, forwardScalars = false, reuseFrame = false, earlyFrame = false;
    bool emitCubeIR = false, overlapParams = false, immediateZero = false;
    a5::VFOptions vfOptions;
    a5::ScalarOptions literals;
    std::optional<bool> strideFold;
    std::optional<unsigned> hoistLimit;
    auto streamMode = a5::StreamMode::HostTrips;
    unsigned grid = 0;
    std::string input, output, vectorInput, kernelName;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "-O2" || a == "-O0") optimize = a == "-O2";
      else if (a == "--mixed" && i+2<argc && input.empty()) {
        input = argv[++i];
        vectorInput = argv[++i];
        if (input.empty() || vectorInput.empty() || input.front()=='-' || vectorInput.front()=='-')
          throw std::invalid_argument("expected --mixed aic.ll aiv.ll");
      }
      else if (a == "--emit-cube-ir") emitCubeIR = true;
      else if (a == "--cube-grid-x" && i+1 < argc) {
        if (grid || llvm::StringRef(argv[++i]).getAsInteger(10,grid) || !grid || grid>32)
          throw std::invalid_argument("expected --cube-grid-x in [1,32]");
      }
      else if (a == "--masked-streams" || a == "--prefetch-stream-frame" ||
               a == "--stream-variant=padded" || a == "--stream-variant=shape" ||
               a == "--stream-variant=smov") {
        if (streamMode!=a5::StreamMode::HostTrips)
          throw std::invalid_argument("choose one stream mode");
        if (a=="--masked-streams") streamMode = a5::StreamMode::Masked;
        else if (a=="--prefetch-stream-frame") streamMode = a5::StreamMode::Prefetch;
        else if (a=="--stream-variant=smov") streamMode = a5::StreamMode::LocalPB;
        else if (a=="--stream-variant=shape") streamMode = a5::StreamMode::FoldShape;
        else streamMode = a5::StreamMode::PrivatePadding;
      }
      else if (a == "--no-merge-streams") mergeStreams = false;
      else if (a == "--merge-ub-init") mergeInit = true;
      else if (a == "--immediate-zero-store") immediateZero = true;
      else if (a == "--prune-word-extensions") pruneWords = true;
      else if (a == "--coalesce-scalar-copies") literals.coalesce = true;
      else if (a == "--short-literals") literals.shortLiterals = true;
      else if (a == "--select-local-choices") literals.selectLocalChoices = true;
      else if (a == "--simt-v-sync") literals.simtVSync = true;
      else if (a == "--immediate-mul") literals.immediateMul = true;
      else if (a == "--bar-v-flag") literals.barVFlag = true;
      else if (a == "--vf-recip-div") literals.vfRecipDiv = true;
      else if (a == "--prune-prologue") literals.prunePrologue = true;
      else if (a == "--remat-frame-args") literals.rematFrameArgs = true;
      else if (a == "--nested-vf-loops") vfOptions.nestedLoops = true;
      else if (a == "--patch-aic-literals") literals.aic = true;
      else if (a == "--patch-aiv-literals") literals.aiv = true;
      else if (a == "--forward-rebuilt-scalars") forwardScalars = true;
      else if (a == "--reuse-frame-loads") reuseFrame = true;
      else if (a == "--prefetch-frame-loads") earlyFrame = true;
      else if (a == "--reuse-cube-descriptors") reuseCubeDescriptors = true;
      else if (a == "--reuse-vf-selects") vfOptions.reuseSelects = true;
      else if (a == "--reuse-vf-broadcasts") vfOptions.reuseBroadcasts = true;
      else if (a == "--schedule-vf-loops") vfOptions.scheduleLoops = true;
      else if (a == "--schedule-vf-blocks") vfOptions.scheduleBlocks = true;
      else if (a == "--fold-vf-mem-offsets") vfOptions.foldMemOffsets = true;
      else if (a == "--opt-vf-cfg") vfOptions.optVfCfg = true;
      else if (a == "--opt-vf-vag") vfOptions.optVfVag = true;
      else if (a == "--vf-flatten-limit" && i+1 < argc) {
        unsigned lim = 0;
        if (llvm::StringRef(argv[++i]).getAsInteger(10, lim) || lim == 0)
          throw std::invalid_argument("expected positive --vf-flatten-limit");
        vfOptions.flattenLimit = lim;
      }
      else if (a == "--overlap-scalar-waits") literals.overlapScalarWaits = true;
      else if (a == "--early-pipe-signals") literals.earlyPipeSignals = true;
      else if (a == "--pipe-aware-bar") literals.pipeAwareBar = true;
      else if (a == "--opt-pipe-sched") literals.optPipeSched = true;
      else if (a == "--opt-scalar-postra") literals.optScalarPostRA = true;
      else if (a == "--opt-regalloc") literals.optRegalloc = true;
      else if (a == "--opt-regalloc-split") literals.optRegallocSplit = true;
      else if (a == "--opt-const-reuse") literals.optConstReuse = true;
      else if (a == "--opt-hot-cold-layout") literals.optHotColdLayout = true;
      else if (a == "--opt-bar-downgrade") literals.optBarDowngrade = true;
      else if (a == "--opt-narrow-mte3-bar") literals.optNarrowMte3Bar = true;
      else if (a == "--opt-unroll-cube-loops") literals.optUnrollCubeLoops = true;
      else if (a == "--opt-lsr") literals.optLsr = true;
      else if (a == "--opt-ldp-stp") literals.optLdpStp = true;
      else if (a == "--fold-vf-streams") vfOptions.foldStreams = true;
      else if (a == "--reuse-vf-widened") vfOptions.reuseWidened = true;
      else if (a == "--forward-vf-reloads") vfOptions.forwardReloads = true;
      else if (a == "--reuse-mac") vfOptions.reuseMac = true;
      else if (a == "--vf-stride-fold" || a == "--no-vf-stride-fold") {
        bool enable = a == "--vf-stride-fold";
        if (strideFold && *strideFold != enable)
          throw std::invalid_argument("conflicting VF stride folding options");
        strideFold = enable;
        vfOptions.strideFold = enable;
      }
      else if (a == "--overlap-vf-params") overlapParams = true;
      else if (a == "--reuse-pb-pair") reusePair = true;
      else if (a == "--hoist-limit" && i+1 < argc) {
        unsigned lim = 0;
        if (llvm::StringRef(argv[++i]).getAsInteger(10, lim) || lim > 28)
          throw std::invalid_argument("expected --hoist-limit in [0,28]");
        hoistLimit = lim;
      }
      else if (a == "-c") relocatable = true;
      else if (a == "--kernel" && i+1 < argc) kernelName = argv[++i];
      else if (a == "-o" && i+1 < argc) output = argv[++i];
      else if (input.empty() && a[0] != '-') input = a;
      else throw std::invalid_argument("unexpected argument " + a);
    }
    if (input.empty() || output.empty() || input == output || vectorInput == output)
      throw std::invalid_argument("usage: acc-a5-native [-c] [-O0|-O2] [--cube-grid-x X] [--emit-cube-ir] [--merge-ub-init] [--no-merge-streams|--masked-streams|--prefetch-stream-frame|--stream-variant={padded,shape,smov}] [--reuse-pb-pair] [--overlap-vf-params] [--reuse-cube-descriptors] [--prune-word-extensions] [--forward-rebuilt-scalars] [--coalesce-scalar-copies] [--reuse-frame-loads] [--prefetch-frame-loads] [--patch-aic-literals] [--patch-aiv-literals] [--reuse-mac] [--fold-vf-streams] [--reuse-vf-selects] [--reuse-vf-widened] [--forward-vf-reloads] [--vf-stride-fold|--no-vf-stride-fold] [--immediate-zero-store] (input.ll | --mixed aic.ll aiv.ll) -o output.elf");
    if (streamMode!=a5::StreamMode::HostTrips && (!mergeStreams || !vectorInput.empty()))
      throw std::invalid_argument("stream tuning requires standalone input with stream merging");
    if (immediateZero && (!optimize || emitCubeIR))
      throw std::invalid_argument("--immediate-zero-store requires O2 binary output");
    if (literals.coalesce && (!optimize || emitCubeIR))
      throw std::invalid_argument("--coalesce-scalar-copies requires -O2 machine code generation");
    if (literals.shortLiterals && (!optimize || emitCubeIR))
      throw std::invalid_argument("--short-literals requires O2 binary output");
    if (literals.selectLocalChoices && (!optimize || emitCubeIR))
      throw std::invalid_argument("--select-local-choices requires O2 binary output");
    if (literals.simtVSync && (!optimize || emitCubeIR))
      throw std::invalid_argument("--simt-v-sync requires O2 binary output");
    if (literals.immediateMul && (!optimize || emitCubeIR))
      throw std::invalid_argument("--immediate-mul requires O2 binary output");
    if (literals.barVFlag && (!optimize || emitCubeIR))
      throw std::invalid_argument("--bar-v-flag requires O2 binary output");
    if (literals.vfRecipDiv && (!optimize || emitCubeIR))
      throw std::invalid_argument("--vf-recip-div requires O2 binary output");
    if (literals.prunePrologue && (!optimize || emitCubeIR))
      throw std::invalid_argument("--prune-prologue requires O2 binary output");
    if (literals.rematFrameArgs && (!optimize || emitCubeIR))
      throw std::invalid_argument("--remat-frame-args requires O2 binary output");
    if (literals.overlapScalarWaits && (!optimize || emitCubeIR))
      throw std::invalid_argument("--overlap-scalar-waits requires O2 binary output");
    if (literals.earlyPipeSignals && (!optimize || emitCubeIR))
      throw std::invalid_argument("--early-pipe-signals requires O2 binary output");
    if (literals.pipeAwareBar && (!optimize || emitCubeIR))
      throw std::invalid_argument("--pipe-aware-bar requires O2 binary output");
    if (literals.optScalarPostRA && (!optimize || emitCubeIR))
      throw std::invalid_argument("--opt-scalar-postra requires O2 binary output");
    if (literals.optRegalloc && (!optimize || emitCubeIR))
      throw std::invalid_argument("--opt-regalloc requires O2 binary output");
    if (literals.optRegallocSplit && (!optimize || emitCubeIR))
      throw std::invalid_argument("--opt-regalloc-split requires O2 binary output");
    if (literals.optConstReuse && (!optimize || emitCubeIR))
      throw std::invalid_argument("--opt-const-reuse requires O2 binary output");
    if (literals.optHotColdLayout && (!optimize || emitCubeIR))
      throw std::invalid_argument("--opt-hot-cold-layout requires O2 binary output");
    if (literals.optBarDowngrade && (!optimize || emitCubeIR))
      throw std::invalid_argument("--opt-bar-downgrade requires O2 binary output");
    if (literals.optNarrowMte3Bar && (!optimize || emitCubeIR))
      throw std::invalid_argument("--opt-narrow-mte3-bar requires O2 binary output");
    if (literals.optLsr && (!optimize || emitCubeIR))
      throw std::invalid_argument("--opt-lsr requires O2 binary output");
    if (literals.optLdpStp && (!optimize || emitCubeIR))
      throw std::invalid_argument("--opt-ldp-stp requires O2 binary output");
    if (vfOptions.nestedLoops && (!optimize || emitCubeIR))
      throw std::invalid_argument("--nested-vf-loops requires O2 binary output");
    if ((literals.aic || literals.aiv) && (!optimize || emitCubeIR))
      throw std::invalid_argument("literal patching requires O2 binary output");
    if (earlyFrame && (!optimize || emitCubeIR))
      throw std::invalid_argument("--prefetch-frame-loads requires O2 binary output");
    if (reuseFrame && (!optimize || emitCubeIR))
      throw std::invalid_argument("--reuse-frame-loads requires O2 binary output");
    if (forwardScalars && (!optimize || emitCubeIR))
      throw std::invalid_argument("--forward-rebuilt-scalars requires O2 binary output");
    if (pruneWords && (!optimize || emitCubeIR))
      throw std::invalid_argument("--prune-word-extensions requires O2 binary output");
    if (reuseCubeDescriptors && (!optimize || emitCubeIR))
      throw std::invalid_argument("--reuse-cube-descriptors requires O2 binary output");
    if (strideFold && emitCubeIR)
      throw std::invalid_argument("VF stride folding requires binary output");
    if (vfOptions.reuseSelects && !vfOptions.foldStreams)
      throw std::invalid_argument("--reuse-vf-selects requires --fold-vf-streams");
    if (vfOptions.reuseBroadcasts && (!optimize || emitCubeIR))
      throw std::invalid_argument("--reuse-vf-broadcasts requires O2 binary output");
    if (vfOptions.scheduleLoops && (!optimize || emitCubeIR))
      throw std::invalid_argument("--schedule-vf-loops requires O2 binary output");
    if (vfOptions.scheduleBlocks && (!optimize || emitCubeIR))
      throw std::invalid_argument("--schedule-vf-blocks requires O2 binary output");
    if (vfOptions.foldStreams && (!optimize || emitCubeIR))
      throw std::invalid_argument("--fold-vf-streams requires O2 binary output");
    if (vfOptions.reuseWidened && (!optimize || emitCubeIR))
      throw std::invalid_argument("--reuse-vf-widened requires O2 binary output");
    if (vfOptions.forwardReloads && (!optimize || emitCubeIR))
      throw std::invalid_argument("--forward-vf-reloads requires O2 binary output");
    if (vfOptions.reuseMac && (!optimize || emitCubeIR))
      throw std::invalid_argument("--reuse-mac requires O2 binary output");
    if (overlapParams && (!optimize || emitCubeIR))
      throw std::invalid_argument("--overlap-vf-params requires O2 binary output");
    if (hoistLimit && (!optimize || emitCubeIR))
      throw std::invalid_argument("--hoist-limit requires O2 binary output");
    a5::Bytes image;
    if (!vectorInput.empty()) {
      if (relocatable || emitCubeIR || grid || vectorInput==input)
        throw std::invalid_argument("mixed EXEC requires two distinct, unspecialized modules");
      a5::MixedSignature signature;
      auto cube = a5::compile(input,optimize,false,false,false,0,false,&signature,false,true,a5::StreamMode::HostTrips,false,{},false,reuseCubeDescriptors,pruneWords,forwardScalars,literals,reuseFrame,earlyFrame,kernelName,hoistLimit);
      auto vec = a5::compile(vectorInput,optimize,false,mergeInit,reusePair,0,false,&signature,true,mergeStreams,streamMode,overlapParams,vfOptions,immediateZero,false,pruneWords,forwardScalars,literals,reuseFrame,earlyFrame,kernelName,hoistLimit);
      image = a5::emitMixedElf(signature.base,cube,vec);
    } else {
      image = a5::compile(input, optimize, relocatable, mergeInit, reusePair, grid, emitCubeIR, nullptr, false, mergeStreams, streamMode, overlapParams, vfOptions, immediateZero, reuseCubeDescriptors, pruneWords,forwardScalars,literals,reuseFrame,earlyFrame,kernelName,hoistLimit);
    }
    std::error_code error;
    llvm::ToolOutputFile file(output, error, llvm::sys::fs::OF_None);
    if (error) throw std::runtime_error(error.message());
    file.os().write(reinterpret_cast<const char*>(image.data()), image.size());
    file.os().flush();
    if (file.os().has_error()) throw std::runtime_error("write failed");
    file.keep();
    return 0;
  } catch (const std::exception& e) {
    llvm::errs() << "acc-a5-native: " << e.what() << "\n";
    return 1;
  }
}
