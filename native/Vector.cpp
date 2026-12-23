#include "UBLayout.h"
#include "Vector.h"

#include "Isa.h"

#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace a5 {
namespace {

constexpr uint32_t ubBytes = ubCapacity;
constexpr uint32_t vectorBytes = 256;
constexpr uint32_t lanes = vectorBytes / 4;

void require(bool condition, const char* message) {
  if (!condition) throw std::invalid_argument(std::string("VF: ") + message);
}

uint32_t constant(const llvm::Value* value) {
  auto* n = llvm::dyn_cast<llvm::ConstantInt>(value);
  require(n && n->getBitWidth() == 32, "expected a constant i32");
  return static_cast<uint32_t>(n->getZExtValue());
}

struct Tile {
  const llvm::BasicBlock* body;
  const llvm::Value* index = nullptr;
  const llvm::Instruction* increment = nullptr;
  uint32_t trips = 1;
  uint32_t elementStep = 0;
  const llvm::Value* row = nullptr;
  uint32_t rowLength = 0;
};

Tile matchTile(const llvm::Function& fn, bool fill, bool indices) {
  const auto& entry = fn.getEntryBlock();
  if (fn.size() == 1) {
    require(llvm::isa<llvm::ReturnInst>(entry.back()), "missing return");
    return {&entry};
  }
  // One induction variable per loop. Fills may also have a column loop
  // between the outer test and the row increment.
  auto* jump = llvm::dyn_cast<llvm::BranchInst>(&entry.back());
  const bool nested = fill && fn.size() == 6;
  require((fn.size() == 4 || nested) && entry.size() == (fill ? 3u : indices ? 2u : 1u) &&
              jump && jump->isUnconditional(),
          "unsupported loop entry");
  auto* header = jump->getSuccessor(0);
  auto* branch = llvm::dyn_cast<llvm::BranchInst>(&header->back());
  require(header->size() == 3 && branch && branch->isConditional(), "invalid loop header");
  auto* first = branch->getSuccessor(0);
  auto* exit = branch->getSuccessor(1);
  auto* inner = llvm::dyn_cast<llvm::BranchInst>(&first->back());
  if (nested) require(first->size() == 3 && inner && inner->isConditional(), "invalid inner loop");
  auto* body = nested ? inner->getSuccessor(1) : first;
  auto* back = llvm::dyn_cast<llvm::BranchInst>(&body->back());
  require(body != &entry && back && back->isUnconditional() && back->getSuccessor(0) == header &&
              exit->size() == 1 && llvm::isa<llvm::ReturnInst>(exit->back()),
          "invalid loop backedge or exit");
  auto* phi = llvm::dyn_cast<llvm::PHINode>(&header->front());
  auto* cmp = llvm::dyn_cast<llvm::ICmpInst>(branch->getCondition());
  require(phi && phi->getNumIncomingValues() == 2 && phi->getBasicBlockIndex(&entry) >= 0 &&
              phi->getBasicBlockIndex(body) >= 0 && constant(phi->getIncomingValueForBlock(&entry)) == 0 &&
              cmp && cmp->getParent() == header && cmp->getPredicate() == llvm::ICmpInst::ICMP_ULT &&
              cmp->getOperand(0) == phi,
          "expected zero-based unsigned loop");
  const uint32_t bound = constant(cmp->getOperand(1));
  auto* step = llvm::dyn_cast<llvm::BinaryOperator>(phi->getIncomingValueForBlock(body));
  require(step && step->getParent() == body && step->getOpcode() == llvm::Instruction::Add &&
              step->getOperand(0) == phi && bound, "invalid vector iteration step or bound");
  auto delta = constant(step->getOperand(1));
  if (nested) {
    // Flatten (row << log2(columns)) | col only for contiguous full rows.
    using namespace llvm;
    auto* stores = inner->getSuccessor(0);
    auto* latch = dyn_cast<BranchInst>(&stores->back());
    auto* col = dyn_cast<PHINode>(&first->front());
    auto* test = dyn_cast<ICmpInst>(inner->getCondition());
    require(body->size() == 2 && delta == 1 && latch && latch->isUnconditional() &&
                latch->getSuccessor(0) == first && col && col->getNumIncomingValues() == 2 &&
                col->getBasicBlockIndex(header) >= 0 && col->getBasicBlockIndex(stores) >= 0 &&
                constant(col->getIncomingValueForBlock(header)) == 0 && test && test->getParent() == first &&
                test->getPredicate() == ICmpInst::ICMP_ULT && test->getOperand(0) == col,
            "invalid fill column loop");
    auto* inc = dyn_cast<BinaryOperator>(col->getIncomingValueForBlock(stores));
    require(inc && inc->getParent() == stores && inc->getOpcode() == Instruction::Add &&
                inc->getOperand(0) == col, "invalid fill column increment");
    uint32_t cols = constant(test->getOperand(1)), width = constant(inc->getOperand(1));
    require((width == lanes || width == 2*lanes) && cols >= width && !(cols & (cols-1)) &&
                bound <= (ubBytes / vectorBytes) / (cols / width), "invalid fill tile dimensions");
    return {stores, col, inc, bound * (cols / width), width, phi, cols};
  }
  if (fill && delta != 1) {
    // An element induction variable already includes the vector stride.
    // Match the exact lane count and GEP below before using a trip count.
    require((delta == lanes || delta == 2*lanes) && bound % delta == 0,
            "invalid vector iteration step or bound");
    return {body, phi, step, bound / delta, delta};
  }
  if (fill) return {body, phi, step, bound};
  require(delta == lanes, "invalid vector iteration step or bound");
  require(!(bound % lanes) && bound / lanes <= (indices ? ubBytes/vectorBytes : 384),
          "expected whole 32-bit vector iterations");
  auto* index = llvm::dyn_cast<llvm::ZExtInst>(&body->front());
  require(index && index->getOperand(0) == phi && index->getType()->isIntegerTy(64),
          "expected i64 element index");
  return {body, index, step, bound / lanes};
}

struct Fill {
  uint32_t bits, pattern, stride, width, trips;
};

// A unit-stride i32 range is VCI(0..63) + broadcast(element index).
// Prove all lanes active and a contiguous ascending store before using
// one running vector of indices instead of a broadcast on each trip.
void matchIndices(const llvm::Function& fn, const Tile& tile, uint32_t base) {
  using namespace llvm;
  require(tile.body->size()==9 && tile.trips<=(ubBytes-base)/vectorBytes, "invalid index tile");
  auto* vec=FixedVectorType::get(Type::getInt32Ty(fn.getContext()),64);
  auto* pred=FixedVectorType::get(Type::getInt1Ty(fn.getContext()),256);
  auto intrinsic=[](const Instruction& i,StringRef name,unsigned arity,Type* result) {
    auto* c=dyn_cast<CallInst>(&i);
    require(c && c->getCalledFunction() && c->getCalledFunction()->isDeclaration() &&
            c->getCalledFunction()->getName()==name && c->getType()==result &&
            c->arg_size()==arity && !c->hasOperandBundles(),"invalid index intrinsic");
    return c;
  };
  auto full=[&](const Instruction& i) {
    auto* mask=intrinsic(i,"llvm.hivm.pge.b32",2,pred);
    require(!constant(mask->getArgOperand(0)) && !constant(mask->getArgOperand(1)),
            "partial index predicate");
    return mask;
  };
  auto* origin=intrinsic(fn.front().front(),"llvm.hivm.vci.v64i32",2,vec);
  auto it=tile.body->begin();
  auto* index=cast<ZExtInst>(&*it++);
  auto* scalar=intrinsic(*it++,"llvm.hivm.vbr.v64i32",1,vec);
  auto* active=full(*it++);
  auto* sum=intrinsic(*it++,"llvm.hivm.vadd.s.x.v64i32",3,vec);
  auto* write=full(*it++);
  auto* gep=dyn_cast<GetElementPtrInst>(&*it++);
  auto* store=intrinsic(*it++,"llvm.hivm.vstsx1.v64i32",6,Type::getVoidTy(fn.getContext()));
  require(!constant(origin->getArgOperand(0)) && !constant(origin->getArgOperand(1)) &&
          scalar->getArgOperand(0)==index->getOperand(0) && sum->getArgOperand(0)==scalar &&
          sum->getArgOperand(1)==origin && sum->getArgOperand(2)==active &&
          gep && gep->getSourceElementType()->isIntegerTy(32) && gep->getNumIndices()==1 &&
          gep->getPointerOperand()==fn.getArg(0) && gep->getOperand(1)==index &&
          store->getArgOperand(0)==sum && store->getArgOperand(1)==gep &&
          !constant(store->getArgOperand(2)) && constant(store->getArgOperand(3))==2 &&
          !constant(store->getArgOperand(4)) && store->getArgOperand(5)==write &&
          &*it==tile.increment, "invalid index sequence");
}

// The preheader broadcasts once. The store predicate may be computed
// before or after the row offset, so check SSA dependencies, not positions.
Fill matchFill(const llvm::Function& fn, const Tile& tile, uint32_t base) {
  using namespace llvm;
  auto* pred = FixedVectorType::get(Type::getInt1Ty(fn.getContext()), 256);
  auto intrinsic = [](const Value* v, const BasicBlock* block, StringRef name, unsigned arity) {
    auto* call = dyn_cast_or_null<CallInst>(v);
    require(call && call->getParent() == block && call->getCalledFunction() &&
                call->getCalledFunction()->isDeclaration() && call->getCalledFunction()->getName() == name &&
                call->arg_size() == arity && !call->hasOperandBundles(), "invalid fill intrinsic");
    return call;
  };
  // A packed BF16 row may use a fresh unaligned store stream per row.
  // Verify every instruction, including the flush of both tuple results,
  // before coalescing adjacent rows into aligned full-vector stores.
  const bool stream = !tile.row && !tile.elementStep && tile.body->size()==11;
  const CallInst* store = nullptr;
  if (stream) {
    auto* end = intrinsic(tile.increment->getPrevNode(),tile.body,"llvm.hivm.vstas",4);
    auto* state = dyn_cast<ExtractValueInst>(end->getArgOperand(0));
    auto* addr = dyn_cast<ExtractValueInst>(end->getArgOperand(1));
    require(state && addr && state->getParent()==tile.body && addr->getParent()==tile.body &&
            state->getNumIndices()==1 && state->getIndices()[0]==0 &&
            addr->getNumIndices()==1 && addr->getIndices()[0]==1 &&
            state->getAggregateOperand()==addr->getAggregateOperand() && end->getType()->isVoidTy() &&
            !constant(end->getArgOperand(2)) && !constant(end->getArgOperand(3)), "invalid fill stream flush");
    store = intrinsic(state->getAggregateOperand(),tile.body,"llvm.hivm.vstus.post.v128bf16",4);
    auto* init = intrinsic(store->getArgOperand(3),tile.body,"llvm.hivm.init.vector.align.data",0);
    auto* bytes = FixedVectorType::get(Type::getInt8Ty(fn.getContext()),32);
    require(init->getType()==bytes && state->getType()==bytes &&
            store->getType()==StructType::get(fn.getContext(),{bytes,PointerType::get(fn.getContext(),6)}) &&
            constant(store->getArgOperand(2))==8, "invalid fill stream length");
  } else {
    require(tile.body->size() == (tile.row ? 8 : tile.elementStep ? 6 : 7), "unexpected operation in fill loop");
    for (const auto& inst : *tile.body)
      if (isa<CallInst>(inst) && inst.getType()->isVoidTy()) store = cast<CallInst>(&inst);
    require(store && store->arg_size() == 6, "missing fill store");
  }
  auto* data = store->getArgOperand(0)->getType();
  const bool bf16 = data == FixedVectorType::get(Type::getBFloatTy(fn.getContext()), 2*lanes);
  const bool half = bf16 || data == FixedVectorType::get(Type::getHalfTy(fn.getContext()), 2*lanes);
  const bool byte = data == FixedVectorType::get(Type::getInt8Ty(fn.getContext()), 4*lanes);
  const uint32_t width = byte ? 0 : half ? 1 : 2;
  require(!tile.elementStep || tile.elementStep == (vectorBytes >> width), "invalid fill element step");
  auto mask = [&](const Value* v, const BasicBlock* block) {
    auto* p = intrinsic(v, block, byte ? "llvm.hivm.pge.b8" : half ? "llvm.hivm.pge.b16" : "llvm.hivm.pge.b32", 2);
    require(p->getType() == pred && !constant(p->getArgOperand(1)), "invalid fill predicate");
    return constant(p->getArgOperand(0));
  };
  // VDUPS and VSTI copy raw bits at the selected element width.
  const bool integer = data == FixedVectorType::get(Type::getInt32Ty(fn.getContext()), lanes);
  Type* elem = byte ? Type::getInt8Ty(fn.getContext()) : half ? (bf16 ? Type::getBFloatTy(fn.getContext()) : Type::getHalfTy(fn.getContext())) :
                      (integer ? Type::getInt32Ty(fn.getContext()) : Type::getFloatTy(fn.getContext()));
  std::string suffix = byte ? "v256i8" : half ? (bf16 ? "v128bf16" : "v128f16") : (integer ? "v64i32" : "v64f32");
  if (stream) require(bf16, "expected BF16 stream fill");
  else {
    intrinsic(store, tile.body, "llvm.hivm.vstsx1." + suffix, 6);
    require(!constant(store->getArgOperand(2)) && constant(store->getArgOperand(3)) == width &&
                !constant(store->getArgOperand(4)), "invalid fill store mode");
  }
  auto* entry = &fn.getEntryBlock();
  auto* dup = intrinsic(store->getArgOperand(0), entry, "llvm.hivm.vdups.z." + suffix, 3);
  auto* scalar = dup->getArgOperand(0);
  require(scalar->getType() == elem && dup->getType() == FixedVectorType::get(elem, vectorBytes >> width) &&
              !mask(dup->getArgOperand(1), entry) && constant(dup->getArgOperand(2)) == 1,
          "invalid fill broadcast");
  uint32_t bits;
  if (byte) {
    auto* literal = dyn_cast<ConstantInt>(scalar);
    require(literal, "expected a constant byte broadcast");
    bits = literal->getZExtValue();
  } else if (integer) bits = constant(scalar);
  else {
    auto* literal = dyn_cast<ConstantFP>(scalar);
    require(literal, "expected a constant floating broadcast");
    bits = uint32_t(literal->getValueAPF().bitcastToAPInt().getZExtValue());
  }
  uint32_t pattern = mask(stream ? &tile.body->front() : store->getArgOperand(5), tile.body);
  bool shortRow = bf16 && !tile.elementStep && pattern==4;
  require(!stream || (shortRow && tile.trips%32==0), "expected whole vectors of packed rows");
  require(shortRow || pattern == 0 || (!tile.elementStep && (pattern == 12 || (byte && pattern == 8))), "unsupported fill predicate");
  uint32_t shift = stream ? 3 : shortRow ? 5 : pattern == 0 ? 8 : pattern == 12 ? 7 : 6;
  uint32_t stride = 1u << shift;
  auto* gep = dyn_cast<GetElementPtrInst>(store->getArgOperand(1));
  require(gep && gep->getParent() == tile.body && gep->getSourceElementType() == elem &&
              gep->getPointerOperand() == fn.getArg(0) && gep->getNumIndices() == 1,
          "invalid fill address");
  auto* ext = dyn_cast<ZExtInst>(gep->getOperand(1));
  require(ext && ext->getParent() == tile.body && ext->getType()->isIntegerTy(64),
          "expected zero-extended fill offset");
  if (tile.row) {
    auto* offset = dyn_cast<BinaryOperator>(ext->getOperand(0));
    require(offset && offset->getParent() == tile.body && offset->getOpcode() == Instruction::Or &&
                offset->getOperand(1) == tile.index, "expected row and column fill offset");
    auto* sh = dyn_cast<BinaryOperator>(offset->getOperand(0));
    require(sh && sh->getParent() == tile.body && sh->getOpcode() == Instruction::Shl &&
                sh->getOperand(0) == tile.row && constant(sh->getOperand(1)) < 32 &&
                (1u << constant(sh->getOperand(1))) == tile.rowLength, "invalid fill row stride");
  } else if (tile.elementStep) {
    require(ext->getOperand(0) == tile.index, "expected direct fill element index");
  } else {
    auto* sh = dyn_cast<BinaryOperator>(ext->getOperand(0));
    require(sh && sh->getParent() == tile.body && sh->getOpcode() == Instruction::Shl &&
                sh->getOperand(0) == tile.index && constant(sh->getOperand(1)) == shift - width,
            "fill stride does not match active lanes");
  }
  require(tile.trips <= (ubBytes - base) / stride, "fill exceeds UB");
  if (stream) return {bits, 0, vectorBytes, width, tile.trips/32};
  return {bits, pattern, stride, width, tile.trips};
}

struct Binary {
  std::string opcode;
  unsigned x, y, out;
};

Binary matchBinary(const llvm::Function& fn, const Tile& tile) {
  auto* fp = llvm::Type::getFloatTy(fn.getContext());
  auto* vec = llvm::FixedVectorType::get(fp, lanes);
  auto* pred = llvm::FixedVectorType::get(llvm::Type::getInt1Ty(fn.getContext()), 256);
  auto address = [&](const llvm::Value* addr) {
    if (tile.index) {
      auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(addr);
      require(gep && gep->getParent() == tile.body && gep->getSourceElementType() == fp &&
                  gep->getNumIndices() == 1 && gep->getOperand(1) == tile.index,
              "invalid vector loop address");
      addr = gep->getPointerOperand();
    }
    auto* arg = llvm::dyn_cast<llvm::Argument>(addr);
    require(arg && arg->getParent() == &fn, "expected a UB argument");
    return arg->getArgNo();
  };

  std::array<const llvm::CallInst*, 2> loads{};
  unsigned numLoads = 0;
  std::vector<const llvm::Value*> masks;
  auto full = [&](const llvm::Value* v) {
    return std::find(masks.begin(), masks.end(), v) != masks.end();
  };
  const llvm::CallInst* alu = nullptr;
  const llvm::CallInst* store = nullptr;
  std::string opcode;
  for (const auto& inst : *tile.body) {
    if (&inst == tile.index || &inst == tile.increment || inst.isTerminator()) continue;
    if (tile.index && llvm::isa<llvm::GetElementPtrInst>(inst)) {
      address(&inst);
      continue;
    }
    auto* call = llvm::dyn_cast<llvm::CallInst>(&inst);
    require(call && call->getCalledFunction() && !call->hasOperandBundles(),
            "unsupported vector instruction");
    const auto name = call->getCalledFunction()->getName();
    auto arg = [&](unsigned i) { return call->getArgOperand(i); };
    if (name == "llvm.hivm.vldsx1.v64f32") {
      require(numLoads < 2 && call->arg_size() == 4 && call->getType() == vec &&
                  !constant(arg(1)) && !constant(arg(2)) && !constant(arg(3)),
              "expected full-width FP32 load");
      loads[numLoads++] = call;
    } else if (name == "llvm.hivm.pge.b32") {
      require(call->arg_size() == 2 && call->getType() == pred &&
                  !constant(arg(0)) && !constant(arg(1)), "expected all-lanes predicate");
      masks.push_back(call);
    } else if (name == "llvm.hivm.vstsx1.v64f32") {
      require(!store && alu && call->arg_size() == 6 && call->getType()->isVoidTy() &&
                  arg(0) == alu && !constant(arg(2)) && constant(arg(3)) == 2 &&
                  !constant(arg(4)) && full(arg(5)), "invalid FP32 result store");
      store = call;
    } else {
      if (name == "llvm.hivm.vadd.s.x.v64f32") opcode = "VADD";
      else if (name == "llvm.hivm.vsub.s.x.v64f32") opcode = "VSUB";
      else if (name == "llvm.hivm.vmul.s.x.v64f32") opcode = "VMUL";
      else if (name == "llvm.hivm.vdiv.s.x.v64f32") opcode = "VDIV";
      else if (name == "llvm.hivm.vmin.s.x.v64f32") opcode = "VMIN";
      else if (name == "llvm.hivm.vmax.s.x.v64f32") opcode = "VMAX";
      else throw std::invalid_argument("VF: unsupported intrinsic " + name.str());
      require(!alu && numLoads == 2 && call->arg_size() == 3 && call->getType() == vec &&
                  full(arg(2)), "expected one FP32 binary operation");
      if (arg(0) == loads[1]) std::swap(loads[0], loads[1]);
      require(arg(0) == loads[0] && arg(1) == loads[1], "expected both load results");
      alu = call;
    }
  }
  require(store, "missing vector store");
  return {opcode, address(loads[0]->getArgOperand(0)), address(loads[1]->getArgOperand(0)),
          address(store->getArgOperand(1))};
}

}  // namespace

std::pair<std::vector<uint8_t>, std::vector<uint32_t>>
lowerVector(const llvm::Function& fn, const std::vector<uint32_t>& args, bool parameterBase) {
  require(!fn.empty() && fn.getReturnType()->isVoidTy() && !fn.isVarArg() &&
              !args.empty() && fn.arg_size() == args.size() && args.size() <= 7,
          "invalid vector signature");
  for (const auto& block : fn)
    require(block.getTerminator(), "missing basic block terminator");
  for (const auto& param : fn.args()) {
    require(param.getType()->isPointerTy() && param.getType()->getPointerAddressSpace() == 6,
            "expected addrspace(6) pointer");
  }
  for (auto addr : args) require(addr < ubBytes && addr % 32 == 0, "invalid UB address");
  const bool fill = (fn.size() == 4 || fn.size() == 6) && args.size() == 1 && fn.getEntryBlock().size() == 3;
  require(!parameterBase || fill, "parameterized base requires a fill");
  const bool indices = fn.size()==4 && args.size()==1 && fn.front().size()==2;
  const auto tile = matchTile(fn, fill, indices);
  std::vector<uint8_t> code;
  std::vector<uint32_t> words;
  auto emit = [&](const std::string& opcode, const std::vector<int64_t>& operands) {
    const auto bytes = encode(opcode, operands);
    code.insert(code.end(), bytes.begin(), bytes.end());
  };
  auto base = [&](int reg, uint32_t addr) {
    if (!addr) emit("SMOV", {reg, 0, 1});
    else {
      emit("SMOVI", {reg, addr & 0xffff});
      if (addr >= 32768) emit("SMOVK", {reg, addr >> 16, 1});
    }
  };
  if (indices) {
    matchIndices(fn,tile,args[0]);
    words={tile.trips,lanes};
    base(1,args[0]);
    emit("PSET",{1,0,2});
    emit("VCI_I32",{0,0,0});
    emit("VBR",{1,4,2});
    emit("VLOOPV2",{2,2,1,1});
    emit("VSTI",{0,33,8,1,2,1});
    emit("VADD",{0,0,1,1,5});
    emit("SEND",{});
    return {std::move(code),std::move(words)};
  }
  if (fill) {
    auto spec = matchFill(fn, tile, args[0]);
    words.push_back(spec.trips);  // S2
    if (spec.bits) words.push_back(spec.bits);  // S4, preserving -0 and NaN payloads
    emit("PSET", {1, 0, spec.width});
    if (parameterBase) {
      words.push_back(args[0]);
      emit("SMOV", {1, int64_t(2 * words.size()), 1});
    } else base(1, args[0]);
    if (spec.width == 0) emit("VDUPS_B8", {0, spec.bits ? 4 : 0, 1});
    else if (spec.width == 1) emit("VDUPS_B16", {0, spec.bits ? 4 : 0, 1});
    else emit("VDUPS", {0, spec.bits ? 4 : 0, 1, 1});
    if (spec.pattern) emit("PSET", {1, spec.pattern, spec.width});
    emit("VLOOPV2", {2, 1, 1, 1});
    emit("VSTI", {0, 33, spec.stride / 32, 1, spec.width, 1});
    emit("SEND", {});
    return {std::move(code), std::move(words)};
  }
  const auto op = matchBinary(fn, tile);
  const auto x = args[op.x], y = args[op.y], out = args[op.out];
  const auto span = vectorBytes * tile.trips;
  require(std::max({x, y, out}) + span <= ubBytes, "vector access exceeds UB");
  for (auto src : {x, y}) {
    require(tile.trips == 1 || src == out || src + span <= out || out + span <= src,
            "loop-carried UB alias");
  }

  if (tile.trips >= 4) {
    words.push_back(tile.trips);
    emit("PSET", {1, 0, 2});
    // S2 is the trip count. Independent post-increment registers S65..S67
    // let an input and the output share the same initial address.
    base(3, y);
    base(1, x);
    base(2, out);
    emit("VLOOPV2", {2, 4, 1, 1});
    emit("VLDI", {0, 33, 8, 0, 1});
    emit("VLDI", {1, 35, 8, 0, 1});
    emit(op.opcode, {0, 0, 1, 1, 7});
    emit("VSTI", {0, 34, 8, 1, 2, 1});
  } else {
    auto slot = [&](uint32_t addr) -> int64_t {
      auto it = std::find(words.begin(), words.end(), addr);
      if (it != words.end()) return 1 + (it - words.begin());
      require(words.size() < 7, "PUSH_PB capacity exceeded");
      words.push_back(addr);
      return static_cast<int64_t>(words.size());
    };
    for (auto addr : args) slot(addr);
    auto address = [&](uint32_t base, uint32_t delta) -> std::pair<int64_t, int64_t> {
      if (words.size() < 7 || std::find(words.begin(), words.end(), base + delta) != words.end())
        return {slot(base + delta), 0};
      return {slot(base), delta / 32};
    };
    for (uint32_t i = 0; i < tile.trips; ++i) {
      const auto delta = vectorBytes * i;
      const auto left = address(x, delta);
      const auto right = address(y, delta);
      const auto dest = address(out, delta);
      emit("VLDI", {0, left.first, left.second, 0});
      emit("VLDI", {1, right.first, right.second, 0});
      if (!i) emit("PSET", {1, 0, 2});
      emit(op.opcode, {0, 0, 1, 1, 7});
      emit("VSTI", {0, dest.first, dest.second, 1, 2});
    }
  }
  emit("SEND", {});
  return {std::move(code), std::move(words)};
}

}  // namespace a5
