#include "UBLayout.h"
#include "VectorSSA.h"
#include "VectorSchedule.h"
#include "ShortBF16.h"

#include "Isa.h"

#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/Transforms/Utils/Local.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace a5 {
namespace {

using Value = const llvm::Value*;
using Type = llvm::Type*;
constexpr uint32_t ubSize = ubCapacity;

void check(bool condition, const std::string& error) {
  if (!condition) throw std::invalid_argument("VF SSA: " + error);
}

uint32_t i32(Value value) {
  auto* n = llvm::dyn_cast<llvm::ConstantInt>(value);
  check(n && n->getBitWidth() == 32, "expected constant i32");
  return static_cast<uint32_t>(n->getZExtValue());
}

uint32_t fp32(Value value) {
  auto* n = llvm::dyn_cast<llvm::ConstantFP>(value);
  check(n && n->getType()->isFloatTy(), "expected constant float");
  return static_cast<uint32_t>(n->getValueAPF().bitcastToAPInt().getZExtValue());
}

struct Vec {
  int reg;
  int valid;
  bool reduced;
  unsigned uses;
  // A narrowing conversion defines one half of each 32-bit lane.
  // For i8 vectors part 0 marks only the low byte of each word as valid.
  int part = -1;
};

struct Address {
  int slot;
  uint32_t base;
  int64_t delta;
};

struct Access {
  int slot;
  int offset;
  uint32_t start;
  bool registerOffset = false;
  bool post = false;
};

struct Mask {
  int count;
  int width;
  bool first;
  int pattern = -1;
};

struct Predicate {
  int count;
  int reg;
};

using Overflow = ParameterBlockOverflow;

// The post-increment intrinsics return tuples. Keep one load stream and
// one store stream in writable S64/S65. PB values S2/S4 stay immutable.
// Match the SSA edges rather than the helper's name or its temporary names.
struct Stream {
  uint32_t from, to, bytes;
};

Stream readStream(const llvm::Function& fn, const std::vector<VFWord>& args) {
  check(fn.size()==1 && fn.arg_size()==2 && args.size()==2 && !fn.isVarArg() &&
        fn.getReturnType()->isVoidTy() && llvm::isa<llvm::ReturnInst>(fn.front().back()),
        "invalid stream ABI");
  auto& ctx = fn.getContext();
  auto* ptr = llvm::PointerType::get(ctx,6);
  auto* align = llvm::FixedVectorType::get(llvm::Type::getInt8Ty(ctx),32);
  auto* vec = llvm::FixedVectorType::get(llvm::Type::getFloatTy(ctx),64);
  Type loadTy = llvm::StructType::get(ctx,{vec,align,ptr});
  Type storeTy = llvm::StructType::get(ctx,{align,ptr});
  std::vector<const llvm::CallInst*> calls;
  for (auto& inst : fn.front()) {
    if (auto* c = llvm::dyn_cast<llvm::CallInst>(&inst)) {
      auto* f = c->getCalledFunction();
      check(f && f->isDeclaration() && !f->isVarArg() && !c->hasOperandBundles() &&
            f->getFunctionType()==c->getFunctionType(), "indirect stream call");
      calls.push_back(c);
    } else if (auto* e = llvm::dyn_cast<llvm::ExtractValueInst>(&inst)) {
      check(e->getNumIndices()==1 && llvm::isa<llvm::CallInst>(e->getAggregateOperand()),
            "invalid stream extract");
    } else check(llvm::isa<llvm::ReturnInst>(inst), "unexpected stream instruction");
  }
  auto match = [](const llvm::CallInst* c, llvm::StringRef symbol, Type result, unsigned n) {
    check(c->getCalledFunction()->getName()==symbol && c->getType()==result &&
          c->arg_size()==n, "invalid stream intrinsic");
  };
  auto extracted = [](Value v, Value tuple, unsigned index) {
    auto* e = llvm::dyn_cast<llvm::ExtractValueInst>(v);
    return e && e->getAggregateOperand()==tuple && e->getIndices()[0]==index;
  };
  check(calls.size()>=5 && calls.size()%2==1, "incomplete stream");
  auto* init = calls[0];
  auto* start = calls[1];
  match(init,"llvm.hivm.init.vector.align.data",align,0);
  match(start,"llvm.hivm.vldas",align,1);
  auto address = [&](Value v) {
    auto* arg = llvm::dyn_cast<llvm::Argument>(v);
    check(arg && arg->getType()==ptr, "expected UB stream argument");
    auto* base = std::get_if<uint32_t>(&args[arg->getArgNo()]);
    check(base && *base<ubSize && *base%4==0, "invalid FP32 stream base");
    return *base;
  };
  Value src = start->getArgOperand(0);
  uint32_t from = address(src);
  Value prevLoad = nullptr, prevStore = nullptr;
  uint32_t to = 0, total = 0;
  for (size_t i=2; i+1<calls.size(); i+=2) {
    auto* load = calls[i];
    auto* store = calls[i+1];
    match(load,"llvm.hivm.vldus.post.v64f32",loadTy,3);
    match(store,"llvm.hivm.vstus.post.v64f32",storeTy,4);
    auto l = [&](unsigned j) { return load->getArgOperand(j); };
    auto s = [&](unsigned j) { return store->getArgOperand(j); };
    if (!prevLoad) {
      check(l(0)==src && l(1)==start && s(3)==init, "invalid initial stream state");
      to = address(s(1));
    } else {
      check(extracted(l(0),prevLoad,2) && extracted(l(1),prevLoad,1) &&
            extracted(s(1),prevStore,1) && extracted(s(3),prevStore,0),
            "broken post-increment chain");
    }
    uint32_t bytes = i32(l(2));
    check(bytes && bytes<=256 && bytes%4==0 && bytes==i32(s(2)) &&
          extracted(s(0),load,0), "invalid stream transfer");
    check(bytes==256 || i+3==calls.size(), "short non-final stream transfer");
    total += bytes;
    check(total<=ubSize-std::max(from,to) &&
          total<=std::max(from,to)-std::min(from,to), "overlapping or out-of-bounds stream");
    prevLoad = load;
    prevStore = store;
  }
  auto* flush = calls.back();
  match(flush,"llvm.hivm.vstas",llvm::Type::getVoidTy(ctx),4);
  check(extracted(flush->getArgOperand(0),prevStore,0) &&
        extracted(flush->getArgOperand(1),prevStore,1) &&
        !i32(flush->getArgOperand(2)) && !i32(flush->getArgOperand(3)),
        "invalid final stream flush");
  return {from,to,total};
}

std::pair<std::vector<uint8_t>, std::vector<VFWord>>
emitStream(Stream stream) {
  std::vector<uint8_t> code;
  auto emit = [&](const char* name, std::vector<int64_t> fields) {
    auto bytes = encode(name,fields);
    code.insert(code.end(),bytes.begin(),bytes.end());
  };
  emit("SMOV",{0,2,1});
  emit("VLDAS",{0,1});
  emit("SMOV",{1,4,1});
  while (stream.bytes) {
    auto bytes = std::min(stream.bytes,256u);
    emit("VLDUI",{0,0,32,bytes});
    emit("VSTUI",{0,33,bytes,0});
    stream.bytes -= bytes;
  }
  emit("VSTAI",{0,33,0,0});
  emit("SEND",{});
  return {std::move(code),{stream.from,stream.to}};
}

struct NotSequential {};

struct TraceInst {
  std::string op;
  std::vector<int64_t> fields;
};

// A post-indexed trace has no control transfers and reserves the trip register.
// Fold only exact runs of identical encoded instructions. Consequently
// expanding each VLOOPV2 reproduces the entire trace, including register
// allocation, predicate changes and UB fences.
std::vector<uint8_t> foldRuns(const std::vector<uint8_t>& code, unsigned trip,
                              const std::vector<TraceInst>* trace = nullptr) {
  std::vector<uint8_t> result;
  auto add = [&](const char* op, std::vector<int64_t> fields) {
    auto bytes = encode(op,fields);
    result.insert(result.end(),bytes.begin(),bytes.end());
  };
  for (auto at = code.begin(); at != code.end();) {
    unsigned remaining = unsigned(code.end()-at)/4;
    unsigned span = 1, reps = 1;
    for (unsigned n=1; n<=128 && n*3<=remaining; ++n) {
      if (!std::equal(at,at+4*n,at+4*n)) continue;
      unsigned k = 2;
      while (k<32767 && (k+1)*n<=remaining && std::equal(at,at+4*n,at+4*k*n)) ++k;
      if (k>=3 && (k-1)*n>2) {
        span = n;
        reps = k;
        break;
      }
    }
    if (reps>1) {
      add("SMOVI",{trip,reps});
      add("VLOOPV2",{64+2*trip,span,1,1});
      if (trace && span >= 6 && trace->size() == code.size() / 4) {
        std::vector<uint8_t> body(at, at + 4 * span);
        scheduleVectorLoopBody(body);
        result.insert(result.end(), body.begin(), body.end());
        at += 4*span*reps;
        continue;
      }
    }
    result.insert(result.end(),at,at+4*span);
    at += 4*span*reps;
  }
  return result;
}

enum class Rebase { None, Page, Centered };

class Selector {
  const llvm::Function& fn;
  const bool compact;
  const bool spillLiterals;
  const bool separateSlots;
  const VFOptions options;
  const Rebase strategy;
  const bool rebase;
  bool sequential = false, outputCursor = false;
  unsigned cursorEpoch = 0;
  struct Cursor {
    unsigned serial;
    uint32_t next;
    uint32_t start = 0;
    size_t begin = 0;
    unsigned steps = 0;
  };
  std::map<std::pair<int,bool>,Cursor> cursors;
  std::map<std::pair<int,bool>,std::vector<Cursor>> multiCursors;
  Type f32, s32, f16, bf16, s16, s8, pred;
  std::vector<uint8_t> code;
  std::vector<TraceInst> trace;
  std::vector<VFWord> words;
  std::bitset<20> literalSlots;
  const unsigned capacity;
  std::unordered_map<Value, int> scalarRegs;
  std::unordered_map<uint32_t, int> literalRegs;
  std::unordered_map<Value, uint32_t> upperBounds;
  std::unordered_map<Value, uint32_t> constBroadcasts;
  // For lane i, a zero-based VCI followed by logical right shifts is i >> k.
  std::unordered_map<Value, unsigned> laneShifts;
  struct Store {
    uint32_t start, end;
    bool fullFloat = false, reloaded = false;
  };
  std::vector<Store> stored;
  bool hadStore = false;
  // Only forward full, disjoint FP32 stores observed by a successful first
  // selection. The absolute UB offsets include both GEP and intrinsic offsets.
  // A fresh selector replays the exact same argument binding with longer
  // live ranges. If it cannot allocate them, retain the original selection.
  size_t unfoldedBytes = 0;
  struct Reloads {
    std::map<uint32_t,Value> sources;
    std::unordered_map<Value,std::vector<Value>> aliases;
    bool valid = true;
  } reloads;
  const Reloads* reuse = nullptr;
  // Cache only single-use, full-width unpack + widen pairs in a straight
  // line. No load is removed unless the baseline validated its UB bounds.
  struct Widens {
    std::unordered_map<Value,uint32_t> loaded;
    std::map<std::pair<uint32_t,bool>,Value> first;
    std::unordered_map<Value,std::vector<Value>> aliases;
    llvm::SmallPtrSet<Value,16> skip;
    bool valid = true;
  } widens;
  const Widens* reuseWidened = nullptr;
  size_t orderedStores = 0;
  struct OutputStream {
    Value init = nullptr, tail = nullptr;
    uint32_t next = 0;
    bool matches(Value v, unsigned field) const {
      auto* e = llvm::dyn_cast<llvm::ExtractValueInst>(v);
      return tail && e && e->getAggregateOperand() == tail &&
             e->getNumIndices() == 1 && e->getIndices()[0] == field;
    }
  } streams[2];
  // S80/S81 lie above the S64..S79 stream and literal scratch registers.
  // Each disjoint VSSTB stream advances by a single 32-byte block.
  // S81 is the descriptor, S84..S91 belong to indexed half streams.
  static constexpr std::array<unsigned,7> blockRegs{16,18,19,28,29,30,31};
  std::vector<Address> blockStreams;
  std::optional<Address> blockCursor;
  uint32_t blockStride = 0;
  std::unordered_map<Value, Address> addresses;
  struct SubblockIndex { int reg; int64_t stride; };
  std::unordered_map<Value, SubblockIndex> subblockIndices;
  struct BroadcastAddress { Address base; SubblockIndex index; };
  std::unordered_map<Value, BroadcastAddress> broadcasts;
  struct Lane { int reg; unsigned count; };
  struct IndexedHalf { Address base; Lane lane; };
  std::unordered_map<Value,Lane> halfLanes;
  std::unordered_map<Value,IndexedHalf> halfAddresses;
  struct HalfCursor { int reg; int64_t next; };
  std::map<std::pair<int,int>,HalfCursor> halfCursors;
  std::unordered_map<Value, Vec> vectors;
  std::unordered_map<Value, Mask> masks;
  std::unordered_map<Value, Predicate> comparisons, carries;
  std::unordered_map<Value, int> squeezedPrefix;
  static constexpr int wordPart = 2;
  static constexpr int byteInWord = 3;
  struct WordScope {
    Value guard = nullptr;
    int half = -1;
    bool wide = false;
  };
  std::unordered_map<Value,WordScope> wordScopes;
  std::unordered_map<Value,Value> restoredPred, parentPred, inversePred;
  std::unordered_map<Value, unsigned> predicateUses;
  std::map<std::pair<int, int>, int> predicates;
  std::unordered_map<Value, std::pair<Mask, uint32_t>> partial;
  std::unordered_map<Value, uint32_t> constants;

  void emit(const std::string& name, const std::vector<int64_t>& fields = {}) {
    // Indexed streams own S84..S91. Their cursor arithmetic never
    // reads or writes the trip counter used by foldRuns.
    bool indexed = sequential && !halfCursors.empty() && fields.size()==3 &&
                   fields[0]>=20 && fields[0]<28 &&
                   (name=="SSHLI_B32" || name=="SADD_B32" || name=="SADDI_B32");
    bool advance = sequential && fields.size()==3 &&
                   ((name=="SADDI_B32" && fields[0]>=1 && fields[0]<=(options.foldStreams && !splitReads ? 14 : 8) &&
                     fields[1]==64+2*fields[0]) ||
                    (options.foldStreams && !splitReads && name=="SADD_B32" && fields[0]>=1 && fields[0]<=14 &&
                     fields[2]==64+2*fields[0]) ||
                    ((name=="SADD_B32" || name=="SADDI_B32") &&
                     std::find(blockRegs.begin(),blockRegs.end(),fields[0])!=blockRegs.end()));
    if (sequential && !indexed && !advance && name[0]=='S' && name!="SMOV" && name!="SMEM_BAR_VST_VLD" &&
        !((name=="SMOVI" || name=="SMOVK") && fields[0]>=(options.foldStreams && !splitReads ? 1 : 9)))
      throw NotSequential();
    auto bytes = encode(name, fields);
    if (sequential && bytes.size()!=4) throw NotSequential();
    if (options.reuseBroadcasts && !name.empty() && name[0]=='V' &&
        name.rfind("VST",0)!=0 && name.rfind("VCMP",0)!=0 && name.rfind("VLOOP",0)!=0 &&
        !fields.empty() && fields[0]>=0 && fields[0]<32) {
      int r = static_cast<int>(fields[0]);
      regBroadcast[r].valid = false;
      if (r+1 < 32 && (name.find("INTLV")!=std::string::npos ||
                       (name.rfind("VLD",0)==0 && fields.size()>=4 && (fields[3]==19 || fields[3]==1))))
        regBroadcast[r+1].valid = false;
    }
    if (sequential && options.scheduleLoops) trace.push_back({name, fields});
    code.insert(code.end(), bytes.begin(), bytes.end());
  }

  struct LaneRead { size_t offset; int slot; uint32_t delta; };
  std::vector<LaneRead> laneReads;
  bool splitReads = false;

  // Assign one post-increment register per lane in a periodic trace.
  // The full read sequence has already passed UB extent/overlap checks.
  // Restrict the trial to a single input and an independent streamed
  // output in S64. S65..72 are free because no ordinary cursors exist.
  void splitCursors() {
    if (!outputCursor || cursorEpoch || streams[1].init || !halfCursors.empty() ||
        laneReads.empty()) throw NotSequential();
    const auto& first=laneReads.front();
    size_t period=1;
    uint32_t stride=0;
    for (; period<=8 && 3*period<=laneReads.size(); ++period) {
      stride=laneReads[period].delta-first.delta;
      if (!stride || stride%32 || stride>127*32) continue;
      size_t i=0;
      for (; i<laneReads.size(); ++i) {
        const auto& r=laneReads[i];
        if (r.slot!=first.slot || laneReads[i%period].delta>=32768 ||
            r.delta!=laneReads[i%period].delta+uint64_t(i/period)*stride) break;
      }
      if (i==laneReads.size()) break;
    }
    if (period>8 || 3*period>laneReads.size()) throw NotSequential();
    std::vector<uint8_t> setup;
    auto add=[&](const char* op,std::vector<int64_t> fields) {
      auto enc=encode(op,fields);
      setup.insert(setup.end(),enc.begin(),enc.end());
    };
    for (int reg=1; reg<=int(period); ++reg) {
      auto delta=laneReads[reg-1].delta;
      if (!delta) add("SMOV",{reg,2*first.slot,1});
      else {
        add("SMOVI",{reg,delta});
        add("SADD_B32",{reg,2*first.slot,64+2*reg});
      }
    }
    for (size_t i=0;i<laneReads.size();++i) {
      auto pos=code.begin()+laneReads[i].offset;
      auto op=decode({pos,pos+4},Domain::Vector);
      auto& a=op.operands;
      if (op.opcode!="VLDI" || a[1]!=first.slot || a[2] || a[3] || a[4])
        throw NotSequential();
      a[1]=33+i%period;
      a[2]=stride/32;
      a[4]=1;
      auto enc=encode(op.opcode,a);
      std::copy(enc.begin(),enc.end(),pos);
    }
    code.insert(code.begin(),setup.begin(),setup.end());
  }

  int findSlot(VFWord word, bool literal) const {
    for (size_t i = 0; i < words.size(); ++i)
      if (word == words[i] && (!separateSlots || literalSlots[i] == literal))
        return static_cast<int>(i) + 1;
    return 0;
  }

  int slot(VFWord word, bool literal = false) {
    if (int existing = findSlot(word, literal)) return existing;
    if (words.size() == capacity) throw Overflow(capacity);
    literalSlots[words.size()] = literal;
    words.push_back(word);
    return static_cast<int>(words.size());
  }

  int literal(uint32_t word) {
    if (!spillLiterals || (!rebase && words.size() < capacity) || findSlot(word, true)) return 2 * slot(word, true);
    // S64 is the PLT scratch register. Set high bits explicitly if bit 15 is set.
    auto it = literalRegs.find(word);
    if (it != literalRegs.end()) return it->second;
    if (streams[1].init) throw Overflow(); // S65 holds the second stream.
    if (literalRegs.size() == 15) literalRegs.clear();
    // S65..S72 hold address cursors. If a streamed store needs S64,
    // the final register check reserves S79 for the loop counter.
    int sd = (options.foldStreams && sequential && !splitReads)
        ? (outputCursor ? 14 : 15) - static_cast<int>(literalRegs.size())
        : (sequential ? 9 : 1) + static_cast<int>(literalRegs.size());
    if (sd<1 || sd>15) throw NotSequential();
    int low = static_cast<int>(word & 0xffff);
    if (low >= 32768) low -= 65536;
    emit("SMOVI", {sd, low});
    if (word >= 32768) emit("SMOVK", {sd, word >> 16, 1});
    // SMOVI writes S(64+sd). Vector scalar-source fields encode the
    // same local register as 64+2*sd, unlike parameter block operands.
    int encoded = 64 + 2 * sd;
    literalRegs.emplace(word, encoded);
    return encoded;
  }

  uint32_t bound(Value v) const {
    auto it = upperBounds.find(v);
    return it == upperBounds.end() ? UINT32_MAX : it->second;
  }

  // Rows can be 32 words apart although VLDI fetches 64 words. Prove
  // every path from this load drops its high half before a cross-lane
  // operation or side effect. Flattened VF bodies contain no backedges.
  bool dropsUpperWords(Value v, std::unordered_map<Value,bool>& memo) const {
    if (auto it=memo.find(v);it!=memo.end()) return it->second;
    memo.emplace(v,false);
    for (const auto& use : v->uses()) {
      auto* user = use.getUser();
      if (auto* cast = llvm::dyn_cast<llvm::BitCastInst>(user)) {
        if ((cast->getType()!=s32 && cast->getType()!=f32) || !dropsUpperWords(cast,memo)) return false;
        continue;
      }
      auto* call = llvm::dyn_cast<llvm::CallInst>(user);
      if (!call || !call->getCalledFunction()) return false;
      auto name = call->getCalledFunction()->getName();
      if (!name.consume_front("llvm.hivm.")) return false;
      auto stem = name.rsplit('.').first;
      auto i = use.getOperandNo();
      if (name=="vcvtff.f322bf16.x" && i==0 && call->arg_size()==5 &&
          llvm::isa<llvm::ConstantInt>(call->getArgOperand(4)) && i32(call->getArgOperand(4))==0) {
        // A duplicate deinterleave packs the even halfwords contiguously.
        // Only lanes 0..31 escape if the sole result is stored under VL32.
        for (const auto* u : call->users()) {
          auto* pack = llvm::dyn_cast<llvm::CallInst>(u);
          if (!pack || !pack->getCalledFunction() ||
              pack->getCalledFunction()->getName()!="llvm.hivm.vdintlv.v128bf16" ||
              pack->arg_size()!=2 || pack->getArgOperand(0)!=call || pack->getArgOperand(1)!=call ||
              !pack->hasOneUse()) return false;
          auto* low = llvm::dyn_cast<llvm::ExtractValueInst>(*pack->user_begin());
          if (!low || low->getNumIndices()!=1 || low->getIndices()[0]!=0 || !low->hasOneUse()) return false;
          auto* store = llvm::dyn_cast<llvm::CallInst>(*low->user_begin());
          if (!store || !store->getCalledFunction() ||
              store->getCalledFunction()->getName()!="llvm.hivm.vsstb.v128bf16" ||
              store->arg_size()!=5 || store->getArgOperand(0)!=low) return false;
          auto* pg = llvm::dyn_cast<llvm::CallInst>(store->getArgOperand(4));
          if (!pg || !pg->getCalledFunction() || pg->getCalledFunction()->getName()!="llvm.hivm.pge.b16" ||
              pg->arg_size()!=2 || i32(pg->getArgOperand(0))!=7 || i32(pg->getArgOperand(1))) return false;
        }
        continue;
      }
      if (name=="vexpdif.v64f32" && call->arg_size()==4 && i<2) {
        if (!dropsUpperWords(call,memo)) return false;
        continue;
      }
      if (call->arg_size()!=3 || !(name.ends_with(".v64f32") || name.ends_with(".v64i32"))) return false;
      bool sel = stem=="vsel";
      bool binary = stem=="vand.x" || stem=="vadd.s.x" || stem=="vsub.s.x" ||
                    stem=="vmul.s.x" || stem=="vcmp.ne.s.z" || stem=="vcmp.eq.s.z" || stem=="vcmp.gt.s.z";
      bool scalar = stem=="vadds.s.x" || stem=="vmins.s.x" || stem=="vmaxs.s.x" ||
                    stem=="vmuls.s.x";
      if (!(sel || (binary && i<2) || (scalar && !i))) return false;
      auto m = masks.find(call->getArgOperand(2));
      if ((!sel || !i) && m!=masks.end() && m->second.width==2 && m->second.count<=32) continue;
      if (!dropsUpperWords(call,memo)) return false;
    }
    return memo[v]=true;
  }

  enum class Mode { Normal, Broadcast, Reload, Update };
  Access access(Value pointer, uint32_t bytes, std::optional<int64_t> displacement = {},
                Mode mode = Mode::Normal, uint32_t activeBytes = 0,
                std::optional<bool> output = {}, uint32_t cursorStep = 0,
                bool deadUpperWords = false) {
    auto it = addresses.find(pointer);
    check(it != addresses.end(), "expected known UB pointer");
    const auto [sn, base, delta] = it->second;
    // Combine signed GEP and intrinsic byte offsets before narrowing. The
    // effective address, not the unadjusted pointer, owns the memory range.
    int64_t absolute = int64_t(base) + delta + displacement.value_or(0);
    check(absolute % (mode == Mode::Broadcast ? bytes : 32) == 0, "invalid UB displacement");
    check(absolute >= 0 && absolute + bytes <= ubSize, "access exceeds UB");
    auto start = static_cast<uint32_t>(absolute);
    for (size_t i=0; i<stored.size(); ++i) {
      auto& [a,b,fullFloat,reloaded] = stored[i];
      if (b <= start || a >= start + bytes) continue;
      bool inactive = activeBytes && a >= start + activeBytes;
      if (inactive || (deadUpperWords && a >= start+128)) continue;
      // An unrolled consumer can reload a complete vector or consume a
      // masked prefix of row statistics. Fence preceding writes once.
      bool exact = fullFloat && a == start && b == start + bytes;
      check((exact && (mode == Mode::Reload || (mode == Mode::Update && reloaded))) ||
            (mode == Mode::Reload && !streams[0].init && !streams[1].init &&
             activeBytes && activeBytes < bytes),
            "unordered overlap after store " + std::to_string(a)+".."+std::to_string(b)+
            " at "+std::to_string(start)+"+"+std::to_string(bytes)+" in "+fn.getName().str());
      if (mode == Mode::Update) continue;
      if (exact) reloaded = true;
      if (i >= orderedStores) {
        emit("SMEM_BAR_VST_VLD");
        orderedStores = stored.size();
      }
    }
    if (sequential) {
      // Reductions often reload the initial scalar through a broadcast
      // cursor and finally write lane zero to its original PB address.
      // The PB slot itself never advances. Avoid making this write depend
      // on the read cursor or changing its distribution-specific units.
      bool foldBroadcastStore = options.foldStreams && !splitReads &&
          mode==Mode::Broadcast && output && *output && bytes==4 &&
          displacement && !*displacement;
      if (!foldBroadcastStore && mode==Mode::Broadcast && output && *output && bytes==4 &&
          displacement && !*displacement && start==base &&
          std::get<uint32_t>(words.at(sn-1))==start)
        return {sn,0,start};
      bool broadcast = mode==Mode::Broadcast && output && (!*output || foldBroadcastStore) && bytes==4;
      if (!output || (!broadcast && bytes!=32 && bytes!=64 && bytes!=128 && bytes!=256 && bytes!=512) || !displacement || *displacement)
        throw NotSequential();
      if (splitReads) {
        if (*output || bytes!=256 || cursorStep || start<base ||
            words.at(sn-1)!=VFWord(base)) throw NotSequential();
        laneReads.push_back({code.size(),sn,start-base});
        return {sn,0,start,false,false};
      }
      if (options.foldStreams && !splitReads) {
        constexpr unsigned cap = 14u;
        auto& list = multiCursors[{sn, *output}];
        Cursor* found = nullptr;
        for (auto& c : list) {
          if (cursorEpoch - c.serial <= cap && c.next == start) { found = &c; break; }
        }
        if (!found && options.strideFold) {
          for (auto& c : list) {
            if (cursorEpoch - c.serial > cap || start <= c.start || (start - c.start) % 32 != 0 ||
                (c.steps > 1 && (start - c.start) % 64 != 0) ||
                (start - c.start) / 32 > 127 || code.size() < c.begin + 4) continue;
            size_t pos = c.begin;
            auto d = decode({code.begin() + pos, code.begin() + pos + 4}, Domain::Vector);
            if (*output && d.opcode == "PSET" && code.size() >= pos + 8) {
              pos += 4;
              d = decode({code.begin() + pos, code.begin() + pos + 4}, Domain::Vector);
            }
            auto& a = d.operands;
            if (d.opcode == (*output ? "VSTI" : "VLDI") && a.back() == 1 &&
                a[1] == 33 + int(c.serial % cap) && a[2] * 32 == c.next - c.start &&
                (*output ? a[4] <= 2 : a[3] == 0)) {
              a[2] = (start - c.start) / 32;
              auto patch = encode(d.opcode, a);
              std::copy(patch.begin(), patch.end(), code.begin() + pos);
              c.next = start;
              found = &c;
              break;
            }
          }
        }
        if (!found) {
          bool irregularNew = false;
          for (const auto& c : list) if (c.steps > 1 && (start - base) % 64 != 0) { irregularNew = true; break; }
          if (start != base && (irregularNew || !(start > base && start - base < 32768 && words.at(sn - 1) == VFWord(base))))
            throw NotSequential();
          if (list.size() >= cap) throw NotSequential();
          unsigned serial = cursorEpoch++;
          int id = int(serial % cap) + 1;
          if (start == base) {
            emit("SMOV", {id, 2 * sn, 1});
          } else {
            emit("SMOVI", {id, static_cast<int>(start - base)});
            emit("SADD_B32", {id, 2 * sn, 64 + 2 * id});
          }
          list.push_back(Cursor{serial, start, start, code.size(), 0});
          found = &list.back();
        }
        int id = int(found->serial % cap) + 1;
        auto stride = cursorStep ? cursorStep : bytes;
        found->begin = code.size();
        found->start = start;
        found->next += stride;
        ++found->steps;
        if (broadcast) return {32 + id, 0, start, false, false};
        return {32 + id, int(stride / 32), start, false, true};
      }
      auto [cursor,fresh] = cursors.try_emplace({sn,*output},Cursor{0,base});
      auto& [serial,next,prev,begin,steps] = cursor->second;
      // A later pass may start again at the original PB address. Reload
      // it explicitly. A wrapped register belongs to another stream and
      // must be allocated anew, even if the old offset happens to match.
      unsigned cap = (options.foldStreams && !splitReads) ? 14u : 8u;
      bool allocate = fresh || cursorEpoch-serial>cap;
      bool reset = allocate || next!=start;
      // A masked row may be shorter than a vector. Recover the step
      // from successive addresses, retaining the whole checked access.
      // Only an immediately preceding standard post-indexed transfer on
      // this same live cursor can be retargeted, and only its post step.
      if (options.strideFold && reset && !allocate && start>prev && (start-prev)%32==0 &&
          (start-prev)/32<=127 && code.size()>=begin+4) {
        size_t pos = begin;
        auto d=decode({code.begin()+pos,code.begin()+pos+4},Domain::Vector);
        if (options.foldStreams && *output && d.opcode=="PSET" && code.size()>=pos+8) {
          pos += 4;
          d=decode({code.begin()+pos,code.begin()+pos+4},Domain::Vector);
        }
        auto& a=d.operands;
        if (d.opcode==(*output ? "VSTI" : "VLDI") && a.back()==1 &&
            a[1]==33+int(serial%cap) && a[2]*32==next-prev &&
            (*output ? a[4]<=2 : a[3]==0)) {
          a[2]=(start-prev)/32;
          auto patch=encode(d.opcode,a);
          std::copy(patch.begin(),patch.end(),code.begin()+pos);
          next=start;
          reset=false;
        }
      }
      if (reset && start!=base) throw NotSequential();
      if (allocate) serial=cursorEpoch++;
      int id = int(serial%cap)+1;
      if (reset) {
        emit("SMOV",{id,2*sn,1});
        next=base;
      }
      auto stride = cursorStep ? cursorStep : bytes;
      begin=code.size();
      prev=start;
      next += stride;
      // Distribution-specific post increments have different units.
      // Keep broadcast loads at displacement zero and step in bytes.
      if (broadcast) return {32+id,0,start,false,false};
      return {32+id,int(stride/32),start,false,true};
    }
    // Gather/scatter only accept an exact base, even when their
    // conservatively bounded extent is exactly one vector.
    if (!displacement) return {slot(start), 0, start};
    // Compact PB mode may refer to a shared anchor rather than 'base'.
    int64_t diff = absolute - std::get<uint32_t>(words[sn-1]);
    if (mode == Mode::Broadcast && diff)
      return {sn, literal(static_cast<uint32_t>(diff))/2, start, true};
    bool fits = diff >= -4096 && diff < 4096;
    // A selected pointer must stay in the original PB slot on both edges.
    // Unpack loads and packed stores also use 32-byte displacement units.
    if ((bytes == 32 || bytes == 64 || bytes == 128 || ((separateSlots || rebase) && (bytes == 256 || bytes == 512))) && fits)
      return {sn, static_cast<int>(diff/32), start};
    if (separateSlots && (bytes == 32 || bytes == 64 || bytes == 256 || bytes == 128 || bytes == 512))
      return {sn, literal(static_cast<uint32_t>(diff))/2, start, true};
    if (*displacement || delta < 0 || delta >= 4096) {
      // Scalar broadcast/store operations need an exact base.
      if (bytes != 256 && bytes != 512 && !(rebase && bytes == 128)) return {slot(start), 0, start};
      if (fits) return {sn, static_cast<int>(diff/32), start};
      if (int exact = findSlot(start, false)) return {exact, 0, start};
      // Signed 8-bit immediates in 32-byte units span [-4096,4064].
      // Place an anchor at the midpoint of each 8 KiB address window.
      // Only the effective access has a memory footprint, checked above.
      if (rebase) {
        uint32_t anchor = strategy==Rebase::Centered
                            ? (start & ~8191u) + 4096 : start & ~4095u;
        return {slot(anchor), (int(start)-int(anchor))/32, start};
      }
      // VLDS/VSTS take byte offsets in compressed S registers. PB word k
      // occupies S(2*k), encoded as k. Preserve the two's-complement bits.
      return {sn, slot(static_cast<uint32_t>(diff), true), start, true};
    }
    if (compact) {
      if (bytes == 256 && fits) return {sn, static_cast<int>(diff/32), start};
      return {slot(start), 0, start};
    }
    if (words.size() < capacity || findSlot(start, false))
      return {slot(start), 0, start};
    return {sn, static_cast<int>(delta/32), start};
  }

  int nextPredicate(bool pair = false, int pinned = -1) {
    // Keep the original allocation order when possible. Under pressure,
    // reuse comparison results only after the last VSEL consuming them.
    auto count = predicates.size() + comparisons.size();
    std::bitset<8> busy;
    for (const auto& p : predicates) busy.set(p.second);
    for (const auto& p : comparisons)
      if (predicateUses.at(p.first)) busy.set(p.second.reg);
    for (const auto& c : carries) busy.set(c.second.reg);
    if (!(options.foldStreams && sequential) && !pair && count < 7 && !busy.test(count+1)) return static_cast<int>(count)+1;
    for (int reg=1; reg<=7; ++reg)
      if (!busy.test(reg) && (!pair || (!(reg&1) && !busy.test(reg+1)))) return reg;
    // A cached static predicate can be recreated at its next use. Leave
    // live comparisons and this instruction's governing register untouched.
    for (const auto& entry : predicates)
      if (entry.second!=pinned) busy.reset(entry.second);
    if (pair) {
      for (int reg=2; reg<=6; reg+=2) if (!busy.test(reg) && !busy.test(reg+1)) {
        for (auto it=predicates.begin();it!=predicates.end();) {
          if (it->second==reg || it->second==reg+1) it=predicates.erase(it);
          else ++it;
        }
        return reg;
      }
    } else {
      for (int reg=1; reg<=7; ++reg) if (!busy.test(reg)) {
        for (auto it=predicates.begin();it!=predicates.end();) {
          if (it->second==reg) it=predicates.erase(it);
          else ++it;
        }
        return reg;
      }
    }
    throw std::invalid_argument("VF SSA: predicate register exhaustion");
  }

  Predicate active(Value mask, int width, bool finalStore = false, int pinned = -1) {
    auto it = masks.find(mask);
    check(it != masks.end() && it->second.width == width, "incompatible mask");
    int count = it->second.count;
    auto key = std::make_pair(width, count);
    auto pg = predicates.find(key);
    if (pg != predicates.end()) return {count, pg->second};
    // At the final scalar store P1 can be overwritten even if previously used.
    int reg = finalStore ? 1 : nextPredicate(false, pinned);
    if (it->second.pattern >= 0) emit("PSET", {reg, it->second.pattern, width});
    else if (count == (256 >> width)) emit("PSET", {reg, 0, width});
    else if (count == 1 && width == 2) emit("PSET", {reg, 1, width});
    else {
      check(!streams[0].tail, "PLT scratch register in use by output stream");
      emit("SMOVI", {0, count});
      emit("PLT", {reg, 64, width});
    }
    predicates[key] = reg;
    return {count, reg};
  }

  Vec read(Value value, Type type, int part = -1) const {
    auto it = vectors.find(value);
    check(value->getType() == type && it != vectors.end(), "invalid vector operand");
    check(it->second.part == -1 || it->second.part == part, "inactive conversion part");
    return it->second;
  }

  // Uses of the current instruction have already been consumed. Last-use
  // sources can be clobbered, but every live bitcast alias still pins its reg.
  using SelectKey=std::tuple<Value,Value,int,int,int>;
  std::map<SelectKey,int> selected;
  std::map<std::tuple<Value,int,uint32_t>,Value> constDivs;
  unsigned savedDivs = 0;
  struct BroadcastVal {
    bool valid = false;
    bool isConst = false;
    uint32_t bits = 0;
    Value arg = nullptr;
    bool operator==(const BroadcastVal& o) const {
      return valid && o.valid && isConst == o.isConst && bits == o.bits && arg == o.arg;
    }
  };
  std::array<BroadcastVal, 32> regBroadcast{};
  std::bitset<32> pinned;
  std::bitset<32> liveRegisters() const {
    std::bitset<32> busy=pinned;
    for (const auto& item : vectors)
      if (item.second.uses) busy.set(item.second.reg);
    return busy;
  }

  int freeRegister(const std::bitset<32>& busy) const {
    check(!busy.all(), "vector register exhaustion");
    if (options.reuseBroadcasts) {
      for (int reg = 0; reg < 32; ++reg)
        if (!busy.test(reg) && !regBroadcast[reg].valid) return reg;
    }
    int reg = 0;
    while (busy.test(reg)) ++reg;
    return reg;
  }

  void write(Value dst, Type type, int count, const std::string& name,
             std::vector<int64_t> fields, bool reduced = false) {
    check(dst->getType() == type, "invalid result for " + name);
    int reg = freeRegister(liveRegisters());
    fields.insert(fields.begin(), reg);
    emit(name, fields);
    vectors.emplace(dst, Vec{reg, count, reduced, dst->getNumUses()});
  }

  // Every row uses the same bounded element index. Check the union
  // of all reachable load intervals before materializing S84. S85 is
  // needed only for large signed GEP displacements.
  int indexedHalf(Value pointer, unsigned bytes, unsigned post=0) {
    auto [addr,lane]=halfAddresses.at(pointer);
    int64_t pos=int64_t(addr.base)+addr.delta;
    int64_t end=pos+2*(lane.count-1)+bytes;
    check(pos>=0 && pos%2==0 && end<=ubSize,"indexed BF16 access exceeds UB");
    for (const auto& store : stored)
      check(store.end<=pos || store.start>=end,"unordered indexed BF16 access");
    auto delta=pos-std::get<uint32_t>(words.at(addr.slot-1));
    if (sequential) {
      // Keep the PB base and index immutable. Recompute the actual UB
      // range above for every access, even after a postincrement. A
      // nonmonotone path or large gap retries with explicit addresses.
      if (!subblockIndices.empty()) throw NotSequential();
      auto [it,fresh]=halfCursors.try_emplace({addr.slot,lane.reg},
          HalfCursor{20+int(halfCursors.size()),0});
      auto& cursor=it->second;
      int reg=cursor.reg, source=64+reg*2;
      int64_t gap=delta-cursor.next;
      if (reg>=28 || gap<0 || gap>=256) throw NotSequential();
      if (fresh) {
        emit("SSHLI_B32",{reg,lane.reg,1});
        emit("SADD_B32",{reg,source,2*addr.slot});
      }
      if (gap) emit("SADDI_B32",{reg,source,gap});
      cursor.next=delta+post;
      return 32+reg;
    }
    emit("SSHLI_B32",{20,lane.reg,1});
    emit("SADD_B32",{20,104,2*addr.slot});
    if (delta>0 && delta<256) emit("SADDI_B32",{20,104,delta});
    else if (delta) {
      int low=uint32_t(delta)&0xffff;
      emit("SMOVI",{21,low>=32768 ? low-65536 : low});
      if ((uint32_t(delta)>>16)!=0) emit("SMOVK",{21,uint32_t(delta)>>16,1});
      emit("SADD_B32",{20,104,106});
    }
    return 52;
  }

  void gep(const llvm::GetElementPtrInst& inst) {
    if (inst.getNumIndices()==1 && inst.getSourceElementType()->isBFloatTy() &&
        halfLanes.count(inst.getOperand(1))) {
      auto base=addresses.find(inst.getPointerOperand());
      check(base!=addresses.end(),"invalid indexed BF16 base");
      halfAddresses.emplace(&inst,IndexedHalf{base->second,halfLanes.at(inst.getOperand(1))});
      return;
    }
    // A subblock loads one of two equal, constant-stride slices. Keep
    // these pointers separate so no store or full-width load can use
    // the static base without accounting for the runtime index.
    if (inst.getNumIndices()==1 && (inst.getSourceElementType()->isIntegerTy(32) ||
                                   inst.getSourceElementType()->isFloatTy())) {
      auto index = subblockIndices.find(inst.getOperand(1));
      if (index!=subblockIndices.end()) {
        auto base = addresses.find(inst.getPointerOperand());
        check(base!=addresses.end(),"invalid subblock base");
        broadcasts.emplace(&inst,BroadcastAddress{base->second,index->second});
        return;
      }
      auto b = broadcasts.find(inst.getPointerOperand());
      if (b!=broadcasts.end()) {
        auto* lane = llvm::dyn_cast<llvm::ConstantInt>(inst.getOperand(1));
        check(lane && lane->getBitWidth()<=64 &&
              lane->getZExtValue()<uint64_t(b->second.index.stride)/4,"invalid subblock lane");
        auto addr = b->second;
        addr.base.delta += 4*lane->getZExtValue();
        broadcasts.emplace(&inst,addr);
        return;
      }
    }
    auto it = addresses.find(inst.getPointerOperand());
    check(it != addresses.end() && inst.getNumIndices() == 1, "invalid GEP");
    auto* offset = llvm::dyn_cast<llvm::ConstantInt>(inst.getOperand(1));
    Type type = inst.getSourceElementType();
    bool shortElement = type->isHalfTy() || type->isBFloatTy() || type->isIntegerTy(16);
    check(offset && (offset->getBitWidth() == 32 || offset->getBitWidth() == 64) &&
          (shortElement || type->isFloatTy() || type->isIntegerTy(32) || type->isIntegerTy(8) || type->isIntegerTy(64)),
          "expected static UB GEP");
    auto index = offset->getSExtValue();
    check(index >= -int64_t{ubSize} && index <= ubSize, "GEP out of range");
    Address addr = it->second;
    addr.delta += index * (type->isIntegerTy(8) ? 1 : shortElement ? 2 : type->isIntegerTy(64) ? 8 : 4);
    check(addr.delta >= -int64_t{ubSize} && addr.delta <= ubSize, "invalid GEP chain");
    addresses.emplace(&inst, addr);
  }

  void call(const llvm::CallInst& inst);

  // S64 is also the PLT scratch register. Stream accesses materialize it
  // from the immutable PB base only when no preceding stream is pending.
  void cursor(Address addr, unsigned id=0) {
    check(id == 16 || (sequential && std::find(blockRegs.begin(),blockRegs.end(),id)!=blockRegs.end()) || (id < 2 && !streams[id].tail), "output stream cursor in use");
    auto delta = int64_t(addr.base) + addr.delta - std::get<uint32_t>(words[addr.slot-1]);
    if (!delta) emit("SMOV",{id,2*addr.slot,1});
    else if (delta > 0 && delta < 256) emit("SADDI_B32",{id,2*addr.slot,delta});
    else emit("SADD_B32",{id,2*addr.slot,literal(static_cast<uint32_t>(delta))});
  }

public:
  unsigned foldedDivs() const { return savedDivs; }
  Selector(const llvm::Function& fn, bool compact, bool separateSlots, bool spillLiterals = false, unsigned limit = 7, VFOptions options = {}, Rebase strategy = Rebase::None)
      : fn(fn), compact(compact), spillLiterals(spillLiterals), separateSlots(separateSlots), options(options), strategy(strategy), rebase(strategy!=Rebase::None), capacity(limit) {
    auto& c = fn.getContext();
    f32 = llvm::FixedVectorType::get(llvm::Type::getFloatTy(c), 64);
    s32 = llvm::FixedVectorType::get(llvm::Type::getInt32Ty(c), 64);
    bf16 = llvm::FixedVectorType::get(llvm::Type::getBFloatTy(c), 128);
    f16 = llvm::FixedVectorType::get(llvm::Type::getHalfTy(c), 128);
    s16 = llvm::FixedVectorType::get(llvm::Type::getInt16Ty(c), 128);
    s8 = llvm::FixedVectorType::get(llvm::Type::getInt8Ty(c), 256);
    pred = llvm::FixedVectorType::get(llvm::Type::getInt1Ty(c), 256);
  }

  std::pair<std::vector<uint8_t>, std::vector<VFWord>>
  run(const std::vector<VFWord>& args, bool trySequential = false, bool requireLoop = false) {
    if (options.forwardReloads || (options.reuseWidened && !trySequential)) {
      auto baseline = select(args,trySequential,requireLoop);
      if (options.reuseWidened && widens.valid && !widens.aliases.empty()) {
        Selector other(fn, compact, separateSlots, spillLiterals, capacity, options, strategy);
        other.reuseWidened = &widens;
        try {
          auto trial = other.select(args,false,false);
          if (trial.first.size()<baseline.first.size() && trial.second==baseline.second)
            return trial;
        } catch (const std::invalid_argument&) {}
      }
      if (reloads.valid && !reloads.aliases.empty()) {
        Selector other(fn, compact, separateSlots, spillLiterals, capacity, options, strategy);
        other.reuse = &reloads;
        try {
          auto trial = other.select(args,trySequential,false);
          // Long live ranges can inhibit static loop compression. Compare
          // issued bytes, and leave the calling parameter block unchanged.
          // VF encodes its instruction count in an unsigned 16-bit field.
          if (other.unfoldedBytes < unfoldedBytes && trial.first.size()/4 <= 0xffff &&
              trial.second == baseline.second)
            return trial;
        } catch (const std::invalid_argument&) {}
          catch (const NotSequential&) {}
      }
      return baseline;
    }
    return select(args,trySequential,requireLoop);
  }

  StreamBody trial(const std::vector<VFWord>& args,bool split) {
    splitReads=split;
    return select(args,true,true);
  }

  StreamBody select(const std::vector<VFWord>& args, bool trySequential, bool requireLoop) {
    sequential = trySequential;
    check(fn.size() == 1 && fn.getReturnType()->isVoidTy() && !fn.isVarArg() &&
          !fn.front().empty() && llvm::isa<llvm::ReturnInst>(fn.front().back()),
          "expected a single block ending in ret void");
    check(args.size() == fn.arg_size() && !args.empty() && args.size() <= 20,
          "expected one to twenty UB or scalar arguments");
    uint32_t anchor = ubSize;
    for (const auto& a : args)
      if (auto* base = std::get_if<uint32_t>(&a)) anchor = std::min(anchor, *base);
    for (const auto& arg : fn.args()) {
      Type type = arg.getType();
      const auto& input = args[arg.getArgNo()];
      if (type->isIntegerTy(64)) {
        // PUSH_PB packs the mask at word 0 and payload at word 1.
        // Keep the low/high words together in a single aligned register.
        auto* source = std::get_if<Value>(&input);
        check(source && *source && (*source)->getType()==type &&
              llvm::isa<llvm::ConstantInt,llvm::Argument,llvm::Instruction>(*source), "invalid i64 argument");
        if (words.size() + 2 + !(words.size()%2) > capacity) throw Overflow(capacity);
        if (!(words.size()%2)) {
          literalSlots[words.size()]=true;
          words.emplace_back(0u);
        }
        int lo=2*(1+int(words.size()));
        words.push_back(input);
        words.push_back(input);
        scalarRegs.emplace(&arg,lo);
        for (const auto* u:arg.users()) {
          if (auto* gep=llvm::dyn_cast<llvm::GetElementPtrInst>(u)) {
            if (gep->getSourceElementType()->isBFloatTy()) {
              // The zext executes on the unique true edge of i32 idx < C.
              // No signed interpretation or assumed loop trip count.
              auto* z=llvm::dyn_cast<llvm::ZExtInst>(*source);
              auto* predBlock=z ? z->getParent()->getSinglePredecessor() : nullptr;
              auto* br=predBlock ? llvm::dyn_cast<llvm::BranchInst>(predBlock->getTerminator()) : nullptr;
              auto* cmp=br && br->isConditional() ? llvm::dyn_cast<llvm::ICmpInst>(br->getCondition()) : nullptr;
              auto* max=cmp ? llvm::dyn_cast<llvm::ConstantInt>(cmp->getOperand(1)) : nullptr;
              check(gep->getNumIndices()==1 && gep->getOperand(1)==&arg &&
                    max && max->getBitWidth()==32 && max->getZExtValue()>0 && max->getZExtValue()<=ubSize/2 &&
                    br->getSuccessor(0)==z->getParent() && br->getSuccessor(1)!=z->getParent() &&
                    cmp->getPredicate()==llvm::ICmpInst::ICMP_ULT && cmp->getOperand(0)==z->getOperand(0),
                    "unbounded BF16 lane");
              halfLanes.emplace(&arg,Lane{lo,unsigned(max->getZExtValue())});
              continue;
            }
            auto* sh=llvm::dyn_cast<llvm::BinaryOperator>(*source);
            auto* lane=sh ? llvm::dyn_cast<llvm::CallInst>(sh->getOperand(0)) : nullptr;
            auto* n=sh ? llvm::dyn_cast<llvm::ConstantInt>(sh->getOperand(1)) : nullptr;
            check(gep->getNumIndices()==1 && gep->getOperand(1)==&arg &&
                  sh && sh->getOpcode()==llvm::Instruction::Shl && n && n->getZExtValue()<63 &&
                  (uint64_t(1)<<n->getZExtValue())<=ubSize/4 &&
                  lane && lane->arg_empty() && lane->getCalledFunction() &&
                  lane->getCalledFunction()->getName()=="llvm.hivm.GET.SUBBLOCKID",
                  "unbounded subblock index");
            subblockIndices.emplace(&arg,SubblockIndex{lo,int64_t(4)<<n->getZExtValue()});
            continue;
          }
          auto* shift=llvm::dyn_cast<llvm::BinaryOperator>(u);
          if (!shift) {
            check(llvm::isa<llvm::TruncInst>(u) && u->getType()->isIntegerTy(32), "expected low i64 word");
            continue;
          }
          auto* n=llvm::dyn_cast<llvm::ConstantInt>(shift->getOperand(1));
          check(shift->getOpcode()==llvm::Instruction::LShr && n && n->equalsInt(32),
                "expected high i64 word");
          for (auto* t:shift->users())
            check(llvm::isa<llvm::TruncInst>(t) && t->getType()->isIntegerTy(32), "expected high i64 truncation");
          scalarRegs.emplace(shift,lo+2);
        }
        continue;
      }
      if (type->isFloatTy() || type->isIntegerTy(32)) {
        auto* caller = std::get_if<Value>(&input);
        check(caller && *caller && (*caller)->getType()==type, "expected matching 32-bit scalar");
        if (llvm::isa<llvm::ConstantFP>(*caller))
          scalarRegs.emplace(&arg, 2 * slot(fp32(*caller), true));
        else if (llvm::isa<llvm::ConstantInt>(*caller))
          scalarRegs.emplace(&arg, 2 * slot(i32(*caller), true));
        else {
          check(llvm::isa<llvm::Argument, llvm::Instruction>(*caller),
                "expected a defined 32-bit scalar");
          scalarRegs.emplace(&arg, 2 * slot(input));
        }
        continue;
      }
      check(type->isPointerTy() && type->getPointerAddressSpace() == 6 &&
            std::holds_alternative<uint32_t>(input), "expected static UB pointer");
      auto base = std::get<uint32_t>(input);
      check(base < ubSize && base % 32 == 0, "expected aligned static UB address");
      int sn = slot(compact && base - anchor < 4096 ? anchor : base);
      addresses.emplace(&arg, Address{sn, base, 0});
    }
    llvm::SmallPtrSet<Value,8> splitLoads;
    std::vector<Value> retire;
    for (const auto& inst : fn.front()) {
      if (&inst == &fn.front().back()) break;
      // Discard dead aliases only after their final instruction read them.
      // This keeps register selection linear even for a large static trace.
      for (auto v : retire) vectors.erase(v);
      retire.clear();
      for (const auto& operand : inst.operands()) {
        auto it = vectors.find(operand.get());
        if (it != vectors.end() && !--it->second.uses) retire.push_back(it->first);
      }
      // A pinned load already has the source register assigned. Skipping
      // access() also omits its cursor increment, so later loads recompute
      // their offsets through the normal addressing checks.
      if (reuse && vectors.count(&inst)) continue;
      if (reuseWidened && (reuseWidened->skip.count(&inst) || vectors.count(&inst))) continue;
      if (options.reuseWidened && !sequential && !reuseWidened && widens.valid) {
        auto* c=llvm::dyn_cast<llvm::CallInst>(&inst);
        if (c) {
          auto* f=c->getCalledFunction();
          auto name=f && !c->hasOperandBundles() && !c->isConvergent()
                    ? f->getName() : llvm::StringRef();
          if (name!="llvm.hivm.vldsx1.v128bf16" && name!="llvm.hivm.vldsx1.v128f16" &&
              name!="llvm.hivm.vcvtff.bf162f32.x" && name!="llvm.hivm.vcvtff.f162f32.x" &&
              name!="llvm.hivm.vcvtff.f322bf16.x" && name!="llvm.hivm.vcvtff.f322f16.x" &&
              name!="llvm.hivm.vldsx1.v64f32" &&
              name!="llvm.hivm.vstsx1.v64f32" && name!="llvm.hivm.pge.b32" &&
              name!="llvm.hivm.vadd.s.x.v64f32" && name!="llvm.hivm.vmul.s.x.v64f32")
            widens.valid=false;
        } else if (!llvm::isa<llvm::GetElementPtrInst,llvm::BitCastInst>(&inst)) widens.valid=false;
      }
      if (options.forwardReloads && !reuse && reloads.valid) {
        if (auto* c=llvm::dyn_cast<llvm::CallInst>(&inst)) {
          auto* callee=c->getCalledFunction();
          auto name=callee && !c->hasOperandBundles() && !c->isConvergent()
                      ? callee->getName() : llvm::StringRef();
          if (name!="llvm.hivm.vstsx1.v64f32" && name!="llvm.hivm.vldsx1.v64f32" &&
              name!="llvm.hivm.pge.b32" && name!="llvm.hivm.vbr.v64f32" &&
              name!="llvm.hivm.vdiv.s.x.v64f32" && name!="llvm.hivm.vadds.s.x.v64f32" &&
              name!="llvm.hivm.vadd.s.x.v64f32" && name!="llvm.hivm.vmul.s.x.v64f32")
            reloads.valid=false;
        } else if (!llvm::isa<llvm::GetElementPtrInst>(&inst)) reloads.valid=false;
      }
      if (scalarRegs.count(&inst) || splitLoads.count(&inst)) continue;
      // A non-atomic i64 UB load split into broadcast words can use two
      // B32 broadcast loads here, before any intervening memory operation.
      if (auto* ld=llvm::dyn_cast<llvm::LoadInst>(&inst); ld && ld->getType()->isIntegerTy(64)) {
        check(ld->isSimple() && ld->getPointerAddressSpace()==6 && ld->getNumUses()==2,
              "expected simple split i64 load");
        std::array<Value,2> halves{};
        for (auto* u:ld->users()) {
          int part=0;
          if (auto* sh=llvm::dyn_cast<llvm::BinaryOperator>(u)) {
            auto* n=llvm::dyn_cast<llvm::ConstantInt>(sh->getOperand(1));
            check(sh->getOpcode()==llvm::Instruction::LShr && n && n->getZExtValue()==32 &&
                  sh->hasOneUse(),"invalid high word shift");
            splitLoads.insert(sh);
            part=1;
            u=*sh->user_begin();
          }
          auto* tr=llvm::dyn_cast<llvm::TruncInst>(u);
          auto* br=tr && tr->hasOneUse() ? llvm::dyn_cast<llvm::CallInst>(*tr->user_begin()) : nullptr;
          check(!halves[part] && tr && tr->getType()->isIntegerTy(32) && br &&
                !br->hasOperandBundles() && br->getCalledFunction() && br->getCalledFunction()->isDeclaration() &&
                br->getCalledFunction()->getName()=="llvm.hivm.vbr.signed.v64i32" &&
                br->arg_size()==1 && br->getArgOperand(0)==tr && br->getType()==s32,
                "invalid split word broadcast");
          splitLoads.insert(tr);
          splitLoads.insert(br);
          halves[part]=br;
        }
        for (int j=0;j<2;++j) {
          auto a=access(ld->getPointerOperand(),4,4*j,Mode::Broadcast);
          write(halves[j],s32,64,a.registerOffset ? "VLDS" : "VLDI",{a.slot,a.offset,3,0});
        }
        continue;
      }
      if (auto* t=llvm::dyn_cast<llvm::TruncInst>(&inst); t && t->getSrcTy()->isIntegerTy(64) &&
          t->getDestTy()->isIntegerTy(32) && scalarRegs.count(t->getOperand(0)))
        scalarRegs.emplace(t,scalarRegs.at(t->getOperand(0)));
      else if (auto* c = llvm::dyn_cast<llvm::CallInst>(&inst)) call(*c);
      else if (auto* g = llvm::dyn_cast<llvm::GetElementPtrInst>(&inst)) gep(*g);
      else if (auto* cast = llvm::dyn_cast<llvm::BitCastInst>(&inst)) {
        Type src = cast->getSrcTy(), dst = cast->getDestTy();
        if (wordScopes.count(cast->getOperand(0))) {
          auto scope = wordScopes.at(cast->getOperand(0));
          auto* wide = llvm::FixedVectorType::get(llvm::Type::getInt64Ty(fn.getContext()),32);
          check(((src==s32 || src==f32) && (dst==s32 || dst==f32)) ||
                (scope.wide && src==wide && dst==s32),"invalid guarded bitcast");
          auto alias = read(cast->getOperand(0),src,wordPart);
          alias.uses = cast->getNumUses();
          vectors.emplace(cast,alias);
          wordScopes.emplace(cast,scope);
          continue;
        }
        if (src==s8 && dst==s32) {
          auto alias=read(cast->getOperand(0),src,0);
          check(alias.part==0,"expected B32-predicated bytes");
          vectors.emplace(cast,Vec{alias.reg,alias.valid,false,cast->getNumUses(),byteInWord});
          continue;
        }
        if ((src == bf16 || src == f16) && (dst == s32 || dst == f32)) {
          // The even 16-bit lanes alone are defined. Retain this restriction
          // through the bitcast until a packed B32 store consumes them.
          Vec alias = read(cast->getOperand(0), src, 0);
          vectors.emplace(cast, Vec{alias.reg, alias.valid, false, cast->getNumUses(), 0});
          continue;
        }
        check(((src == s32 || src == f32) && (dst == s32 || dst == f32)) ||
              ((src == s16 || src == f16) && (dst == s16 || dst == f16)), "invalid bitcast");
        Vec alias = read(cast->getOperand(0), src);
        vectors.emplace(cast, Vec{alias.reg, alias.valid, false, cast->getNumUses()});
      } else if (auto* e = llvm::dyn_cast<llvm::ExtractValueInst>(&inst)) {
        if (vectors.count(e) || comparisons.count(e) || masks.count(e) || carries.count(e)) continue;
        if ((e->getAggregateOperand() == streams[0].tail || e->getAggregateOperand() == streams[1].tail)
            && e->getNumIndices() == 1)
          continue;
        auto it = partial.find(e->getAggregateOperand());
        check(it != partial.end() && e->getNumIndices() == 1, "invalid PLT extract");
        if (e->getIndices()[0] == 0) masks.emplace(e, it->second.first);
        else constants.emplace(e, it->second.second);
      } else throw std::invalid_argument("VF SSA: unsupported instruction");
    }
    check(!streams[0].init && !streams[1].init, "missing output stream flush");
    check(!stored.empty() || hadStore, "missing vector store");
    if (options.reuseWidened && widens.valid && !widens.aliases.empty()) {
      // Include writes before, between and after the two loads. This
      // excludes every read/write alias, even an inactive trailing lane.
      for (const auto& store : stored) {
        auto pos=widens.first.lower_bound({store.start<128 ? 0u : store.start-127,false});
        if (pos!=widens.first.end() && pos->first.first<store.end) {
          widens.valid=false;
          break;
        }
      }
    }
    unfoldedBytes = code.size();
    if (sequential) {
      // Reserve S79 as trip counter when S64 holds a stream address.
      if (options.foldStreams && !splitReads) {
        if (std::min(cursorEpoch, 14u) + literalRegs.size() + (outputCursor ? 1u : 0u) > 15u)
          throw NotSequential();
      } else if (outputCursor && literalRegs.size()>=7) throw NotSequential();
      if (options.foldStreams && (splitReads && (!outputCursor || !blockStreams.empty() ||
                                  !halfCursors.empty() || streams[1].init))) throw NotSequential();
      if (splitReads) splitCursors();
      auto folded = foldRuns(code, outputCursor ? 15 : 0,
                             options.scheduleLoops ? &trace : nullptr);
      if (requireLoop && folded.size()>=code.size()) throw NotSequential();
      code = std::move(folded);
      sequential = false;
    }
    emit("SEND");
    if (stored.size()>=4)
      if (auto packed=short_bf16::lower(fn,args,addresses); packed && packed->first.size()<code.size())
        return std::move(*packed);
    return {std::move(code), std::move(words)};
  }
};

void Selector::call(const llvm::CallInst& inst) {
  auto* callee = inst.getCalledFunction();
  check(callee && callee->isDeclaration() && !callee->isVarArg() &&
        !inst.hasOperandBundles(), "expected direct intrinsic");
  auto symbol = callee->getName();
  check(symbol.consume_front("llvm.hivm."), "expected llvm.hivm intrinsic");
  std::string op = symbol.str();
  auto arity = [&](unsigned n) { check(inst.arg_size() == n, "wrong arity for " + op); };
  auto arg = [&](unsigned i) -> Value { return inst.getArgOperand(i); };
  auto imm = [&](unsigned i) { return i32(arg(i)); };
  // LayerNorm writes two row reductions concurrently. Bind each alignment
  // token to its own cursor and check its GEP chain before incrementing it.
  if (op == "init.vector.align.data") {
    if (sequential) {
      if (!options.strideFold || streams[0].init) throw NotSequential();
      outputCursor = true;
    }
    arity(0);
    unsigned id = streams[0].init ? 1 : 0;
    check(!streams[id].init && inst.getType() == llvm::FixedVectorType::get(
              llvm::Type::getInt8Ty(fn.getContext()),32), "invalid output stream init");
    if (id && !literalRegs.empty()) throw Overflow();
    streams[id].init = &inst;
    return;
  }
  if (op == "pstu.b32") {
    arity(3);
    unsigned id = streams[0].init == arg(2) ? 0 : 1;
    auto& s = streams[id];
    auto* ptr = llvm::PointerType::get(fn.getContext(),6);
    check(s.init == arg(2) && !s.tail && inst.getType()==llvm::StructType::get(
          fn.getContext(),{s.init->getType(),ptr}) && comparisons.count(arg(0)) &&
          (comparisons.at(arg(0)).count==64 ||
           (comparisons.at(arg(0)).count==32 && !wordScopes.count(arg(0)))) &&
          addresses.count(arg(1)),
          "invalid B32 predicate stream");
    auto addr = addresses.at(arg(1));
    int64_t pos = int64_t(addr.base)+addr.delta;
    // A half-width predicate stream is supported for complete 32-byte
    // UB slots only. Tight 8-byte destinations retain the full-mask rule.
    if (comparisons.at(arg(0)).count==32)
      check(pos>=0 && pos%32==0 && pos<=ubSize-32, "invalid B32 predicate stream");
    // PSTU always consumes 64 bits, including the zeroed upper bits of
    // a half-width comparison. An interleaved half is not a B32 mask.
    // Require one aligned predicate per stream before the matching VSTAI.
    check(pos>=0 && pos<=ubSize-8 && pos%8==0,"invalid B32 predicate address");
    for (const auto& store : stored)
      check(store.end<=pos || store.start>=pos+8,"unordered overlap after predicate store");
    if (options.foldStreams && sequential && !splitReads && id == 0) {
      auto [it, fresh] = cursors.try_emplace({addr.slot, true}, Cursor{0, addr.base});
      auto& [serial, next, prev, begin, steps] = it->second;
      bool allocate = fresh || cursorEpoch - serial > 14;
      bool reset = allocate || next != uint32_t(pos);
      if (reset && uint32_t(pos) != addr.base) throw NotSequential();
      if (allocate) serial = cursorEpoch++;
      int cid = int(serial % 14) + 1;
      if (reset) {
        emit("SMOV", {cid, 2 * addr.slot, 1});
        next = addr.base;
      }
      emit("SMOV", {0, 64 + 2 * cid, 1});
      emit("SADDI_B32", {cid, 64 + 2 * cid, 32});
      prev = uint32_t(pos);
      next += 32;
    } else {
      cursor(addr,id);
    }
    emit("PSTU_B32",{comparisons.at(arg(0)).reg,32+id,id});
    --predicateUses.at(arg(0));
    stored.push_back({uint32_t(pos),uint32_t(pos+8)});
    s.next=ubSize;
    s.tail=&inst;
    return;
  }
  if (op == "vstus.post.v64f32" || op == "vstus.post.v128bf16" || op=="vstus.post.v64i32") {
    arity(4);
    bool half = op == "vstus.post.v128bf16";
    bool pair = op=="vstus.post.v64i32";
    uint32_t bytes = half ? 16 : pair ? 8 : 4;
    auto* ptr = llvm::PointerType::get(fn.getContext(),6);
    auto accepts = [&](const OutputStream& s) {
      return s.init && (s.tail ? s.matches(arg(3),0) : arg(3)==s.init);
    };
    unsigned id = accepts(streams[0]) ? 0 : 1;
    auto& s = streams[id];
    check(accepts(s) && inst.getType() == llvm::StructType::get(fn.getContext(),
          {s.init->getType(),ptr}), "invalid scalar output stream");
    auto data = read(arg(0),half ? bf16 : pair ? s32 : f32);
    if (pair && !imm(2)) {
      check(s.matches(arg(1),1),"invalid empty stream append");
      emit("VSTUI",{data.reg,32+id,0,id});
      s.tail=&inst;
      return;
    }
    check(imm(2)==bytes,"invalid scalar output stream");
    check(data.valid >= (half ? 8 : pair ? 2 : 1) && addresses.count(arg(1)), "invalid scalar stream operand");
    auto addr = addresses.at(arg(1));
    auto pos = int64_t(addr.base) + addr.delta;
    if (!s.tail) {
      check(pos >= 0 && pos <= ubSize-bytes && pos % bytes == 0, "invalid output stream base");
      s.next = pos;
      if (options.foldStreams && sequential && !splitReads && id == 0) {
      auto [it, fresh] = cursors.try_emplace({addr.slot, true}, Cursor{0, addr.base});
      auto& [serial, next, prev, begin, steps] = it->second;
      bool allocate = fresh || cursorEpoch - serial > 14;
      bool reset = allocate || next != uint32_t(pos);
      if (reset && uint32_t(pos) != addr.base) throw NotSequential();
      if (allocate) serial = cursorEpoch++;
      int cid = int(serial % 14) + 1;
      if (reset) {
        emit("SMOV", {cid, 2 * addr.slot, 1});
        next = addr.base;
      }
      emit("SMOV", {0, 64 + 2 * cid, 1});
      emit("SADDI_B32", {cid, 64 + 2 * cid, 32});
      prev = uint32_t(pos);
      next += 32;
    } else {
      cursor(addr,id);
    }
    }
    check(pos == s.next && s.next <= ubSize-bytes, "invalid output stream position");
    for (auto store : stored)
      check(store.end <= s.next || store.start >= s.next+bytes, "unordered overlap after store");
    stored.push_back({s.next, s.next+bytes});
    emit("VSTUI",{data.reg,32+id,bytes,id});
    s.next += bytes;
    s.tail = &inst;
    return;
  }
  if (op == "vstas") {
    arity(4);
    unsigned id = streams[0].matches(arg(0),0) ? 0 : 1;
    auto& s = streams[id];
    check(inst.getType()->isVoidTy() && s.matches(arg(0),0) && s.matches(arg(1),1) &&
          !imm(2) && !imm(3), "invalid output stream flush");
    emit("VSTAI",{id,32+id,0,0});
    s = {};
    return;
  }
  // Short unaligned BF16 channels in rotary embeddings use just the
  // low tuple result; reject any attempt to consume the discarded tail.
  auto firstResult = [&]() {
    auto* e = inst.hasOneUse() ? llvm::dyn_cast<llvm::ExtractValueInst>(*inst.user_begin()) : nullptr;
    check(e && e->getNumIndices()==1 && e->getIndices()[0]==0 && e->getType()==bf16,
          "expected only the first BF16 tuple result");
    return e;
  };
  if (op == "vldas") {
    arity(1);
    if (sequential && !halfAddresses.count(arg(0))) throw NotSequential();
    check(inst.hasOneUse() && inst.getType() == llvm::FixedVectorType::get(
            llvm::Type::getInt8Ty(fn.getContext()),32), "invalid input stream init");
    auto* c = llvm::dyn_cast<llvm::CallInst>(*inst.user_begin());
    check(c && c->getCalledFunction() && c->getCalledFunction()->getName()=="llvm.hivm.vldus.post.v128bf16",
          "unsupported input stream");
    return;
  }
  if (op == "vldus.post.v128bf16") {
    arity(3);
    auto* init = llvm::dyn_cast<llvm::CallInst>(arg(1));
    check(init && init->getCalledFunction() && init->getCalledFunction()->getName()=="llvm.hivm.vldas" &&
          init->getNextNode()==&inst && init->getArgOperand(0)==arg(0) &&
          inst.getType()==llvm::StructType::get(fn.getContext(),
              {bf16,init->getType(),llvm::PointerType::get(fn.getContext(),6)}) &&
          (addresses.count(arg(0)) || halfAddresses.count(arg(0))) && !imm(2),
          "invalid BF16 input stream");
    if (halfAddresses.count(arg(0))) {
      auto* result=firstResult();
      // The low result of a duplicate BF16 interleave consumes exactly
      // the first 128 bytes. The stream pointer itself never escapes.
      // Preserve the original 256-byte UB footprint check regardless.
      unsigned post=0;
      if (sequential && result->hasNUses(2)) {
        auto* use=llvm::dyn_cast<llvm::CallInst>(*result->user_begin());
        if (use && use->getCalledFunction() && use->getCalledFunction()->getName()=="llvm.hivm.vintlv.v128bf16" &&
            use->arg_size()==2 && use->getArgOperand(0)==result && use->getArgOperand(1)==result)
          post=128;
      }
      int base=indexedHalf(arg(0),256,post);
      emit("VLDAS",{0,base});
      write(result,bf16,post ? 64 : 128,"VLDUI",{0,base,post});
      return;
    }
    auto addr = addresses.at(arg(0));
    auto pos = int64_t(addr.base) + addr.delta;
    check(pos >= 0 && pos <= ubSize-256 && pos%16==0, "invalid BF16 input position");
    for (auto store : stored)
      check(store.end <= pos || store.start >= pos+16, "unordered overlap after store");
    cursor(addr);
    emit("VLDAS",{0,32});
    write(firstResult(),bf16,8,"VLDUI",{0,32,0});
    return;
  }
  auto freePair = [](std::bitset<32> busy) {
    int reg = 0;
    while (reg < 32 && (busy[reg] || busy[reg+1])) reg += 2;
    check(reg < 32, "no free vector pair");
    return reg;
  };
  if (op == "vintlv.v128bf16" || op == "vdintlv.v128bf16") {
    arity(2);
    check(inst.getType()==llvm::StructType::get(fn.getContext(),{bf16,bf16}),
          "expected BF16 pair");
    auto* result = firstResult();
    auto x = read(arg(0),bf16,0);
    if (op == "vdintlv.v128bf16") {
      check(x.part == 0, "expected low BF16 conversion");
      if (arg(0)==arg(1)) {
        write(result,bf16,x.valid,"VPACK_B32",{x.reg,0});
      } else {
        auto y = read(arg(1),bf16,0);
        check(y.part==0 && x.valid==64 && y.valid==64,"expected complete low BF16 halves");
        int reg = freePair(liveRegisters().set(x.reg).set(y.reg));
        emit("VDINTLV_B16",{reg,x.reg,y.reg});
        vectors.emplace(result,Vec{reg,128,false,result->getNumUses()});
      }
    } else {
      check(arg(0)==arg(1) && x.part == -1 && x.valid >= 8, "invalid BF16 interleave operand");
      int reg = freePair(liveRegisters().set(x.reg));
      emit("VINTLV_B16",{reg,x.reg,x.reg});
      vectors.emplace(result,Vec{reg,std::min(64,x.valid),false,result->getNumUses(),0});
    }
    return;
  }
  if (op == "vor.x.v128bf16") {
    arity(3);
    auto x = read(arg(0),bf16,0), y = read(arg(1),bf16,1);
    auto p = active(arg(2),1);
    check(x.part==0 && y.part==1 && x.valid==64 && y.valid==64 && p.count==128,
          "expected complementary BF16 conversion parts");
    write(&inst,bf16,128,"VOR_B16",{x.reg,y.reg,p.reg});
    return;
  }
  auto byteOffset = [&](unsigned i) {
    auto* n = llvm::dyn_cast<llvm::ConstantInt>(arg(i));
    check(n && n->getBitWidth() == 32, "expected signed i32 byte offset");
    return n->getSExtValue();
  };
  auto scalar = [&](unsigned i, Type ty) {
    if ((ty==f32 || ty==s32) && scalarRegs.count(arg(i))) {
      check(arg(i)->getType()==ty->getScalarType(),"mismatched scalar register type");
      return scalarRegs.at(arg(i));
    }
    // Each 32-bit PB slot provides two half-word scalar registers. Use
    // its low half; no dependence on the unused upper 16 bits.
    if (ty == s16 || ty == f16 || ty == bf16) {
      uint32_t bits;
      if (ty == s16) {
        auto* value = llvm::dyn_cast<llvm::ConstantInt>(arg(i));
        check(value && value->getBitWidth() == 16, "expected constant i16");
        bits = value->getZExtValue();
      } else {
        auto* value = llvm::dyn_cast<llvm::ConstantFP>(arg(i));
        check(value && value->getType() == ty->getScalarType(), "expected matching 16-bit floating constant");
        bits = value->getValueAPF().bitcastToAPInt().getZExtValue();
      }
      return 2 * slot(bits, true);
    }
    return literal(ty == s32 ? imm(i) : fp32(arg(i)));
  };
  // A dynamic predicate is a set of lanes, not necessarily a prefix. Only
  // consume values under the same predicate, a refinement, or an explicit
  // merging instruction. For an interleave also track which half it covers.
  auto scope = [&](Value v) -> WordScope {
    auto it = wordScopes.find(v);
    return it == wordScopes.end() ? WordScope{} : it->second;
  };
  auto canonical = [&](Value v) { return restoredPred.count(v) ? restoredPred.at(v) : v; };
  auto word = [&](Value v, Type ty, Value under) {
    auto x = read(v,ty,wordPart);
    auto s = scope(v);
    check(x.valid==64 && s.half==-1 && (!s.guard || s.guard==under ||
          (parentPred.count(under) && parentPred.at(under)==s.guard)), "inactive word operand");
    return x.reg;
  };
  auto pairResults = [&](Type ty) {
    check(inst.getType()==llvm::StructType::get(fn.getContext(),{ty,ty}),"invalid pair result");
    std::array<Value,2> result{};
    for (auto* user : inst.users()) {
      auto* e = llvm::dyn_cast<llvm::ExtractValueInst>(user);
      check(e && e->getNumIndices()==1 && e->getIndices()[0]<2 &&
            !result[e->getIndices()[0]],"invalid tuple extraction");
      result[e->getIndices()[0]] = e;
    }
    return result;
  };
  if (op=="pintlv.b32" || op=="pdintlv.b32") {
    arity(2);
    bool split = op=="pintlv.b32";
    auto out = pairResults(pred);
    if (split && masks.count(arg(0)) && masks.count(arg(1))) {
      // Interleaving two identical short word prefixes doubles the
      // low prefix and clears the high predicate. Only use this for
      // direct integer stores, so the empty predicate cannot escape.
      auto m=masks.at(arg(0));
      if (arg(0)==arg(1) && m.width==2 && m.count>0 && m.count<=32 && out[0] && out[1]) {
        for (auto part:out) for (auto* user:part->users()) {
          auto* store=llvm::dyn_cast<llvm::CallInst>(user);
          check(store && store->getCalledFunction() && store->arg_size()==6 &&
                store->getCalledFunction()->getName()=="llvm.hivm.vstsx1.v64i32" &&
                store->getArgOperand(5)==part && i32(store->getArgOperand(3))==2,
                "expected full interleave mask");
        }
        masks.emplace(out[0],Mask{2*m.count,2,false});
        masks.emplace(out[1],Mask{0,2,false});
        return;
      }
      // Interleaving two all-true word predicates yields two all-true
      // word predicates. Shorter prefixes cannot use this identity.
      for (int i=0;i<2;++i) {
        const auto& m = masks.at(arg(i));
        check(m.width==2 && m.count==64, "expected full interleave mask");
      }
      for (auto part : out) if (part) masks.emplace(part, Mask{64,2,false,0});
      return;
    }
    check(out[0] && bool(out[1])==split && comparisons.count(arg(0)), "invalid predicate pair");
    auto a = comparisons.at(arg(0));
    // Both interleave instructions permit in-place update of a dying pair.
    --predicateUses.at(arg(0));
    if (!split) {
      check(comparisons.count(arg(1)), "missing high predicate");
      --predicateUses.at(arg(1));
    }
    int pd = nextPredicate(true);
    if (split) {
      check(llvm::isa<llvm::UndefValue>(arg(1)) && a.count==64,"expected even predicate expansion");
      emit("PINTLV_B32",{pd,a.reg,a.reg});
      for (int i=0;i<2;++i) {
        wordScopes[out[i]] = {canonical(arg(0)),i};
        comparisons.emplace(out[i],Predicate{32,pd+i});
        predicateUses.emplace(out[i],out[i]->getNumUses());
      }
    } else {
      auto lo = scope(arg(0)), hi = scope(arg(1));
      check(comparisons.count(arg(1)) && lo.half==0 && hi.half==1 && lo.guard==hi.guard,
            "incompatible predicate halves");
      emit("PDINTLV_B32",{pd,a.reg,comparisons.at(arg(1)).reg});
      restoredPred[out[0]]=lo.guard;
      comparisons.emplace(out[0],Predicate{64,pd});
      predicateUses.emplace(out[0],out[0]->getNumUses());
    }
    return;
  }
  if (op=="vintlv.v64i32" || op=="vdintlv.v64i32") {
    arity(2);
    bool split = op=="vintlv.v64i32";
    auto out = pairResults(s32);
    if (split && !llvm::isa<llvm::UndefValue>(arg(1))) {
      auto x = read(arg(0),s32), y = read(arg(1),s32);
      int valid = 2*std::min(x.valid,y.valid);
      int vd = freePair(liveRegisters().set(x.reg).set(y.reg));
      emit("VINTLV_B32",{vd,x.reg,y.reg});
      for (int i=0;i<2;++i) if (out[i])
        vectors.emplace(out[i],Vec{vd+i,std::clamp(valid-64*i,0,64),false,out[i]->getNumUses()});
      return;
    }
    check(out[0] && bool(out[1])==split, "invalid vector pair");
    auto x = read(arg(0),s32,wordPart);
    auto s = scope(arg(0));
    if (split) {
      check(llvm::isa<llvm::UndefValue>(arg(1)) && x.valid==64 && s.guard && s.half==-1,
            "expected guarded even expansion");
      int vd = freePair(liveRegisters().set(x.reg));
      emit("VINTLV_B32",{vd,x.reg,x.reg});
      for (int i=0;i<2;++i) {
        vectors.emplace(out[i],Vec{vd+i,32,false,out[i]->getNumUses(),wordPart});
        wordScopes[out[i]] = {s.guard,i};
      }
    } else {
      auto y = read(arg(1),s32,wordPart);
      auto t = scope(arg(1));
      check(s.half==0 && t.half==1 && s.guard==t.guard && s.wide && t.wide,
            "incompatible wide halves");
      int vd = freePair(liveRegisters().set(x.reg).set(y.reg));
      emit("VDINTLV_B32",{vd,x.reg,y.reg});
      vectors.emplace(out[0],Vec{vd,64,false,out[0]->getNumUses(),wordPart});
      wordScopes[out[0]] = {s.guard};
    }
    return;
  }
  if (op=="vcvtfi.f322s64.x") {
    arity(5);
    auto x = read(arg(0),f32,wordPart);
    auto s = scope(arg(0)), t = scope(arg(1));
    check(comparisons.count(arg(1)) && s.guard && s.guard==t.guard && s.half>=0 &&
          s.half==t.half && !s.wide && imm(2)==2 && !imm(3) && !imm(4),
          "invalid widening conversion");
    write(&inst,llvm::FixedVectorType::get(llvm::Type::getInt64Ty(fn.getContext()),32),
          32,"VCVTFI_F32_S64",{x.reg,comparisons.at(arg(1)).reg,2,0,0});
    --predicateUses.at(arg(1));
    vectors.at(&inst).part = wordPart;
    wordScopes[&inst] = {s.guard,s.half,true};
    return;
  }
  if ((op=="vsel.v64i32" || op=="vmov.m.v64i32") && inst.arg_size()==3 &&
      (wordScopes.count(arg(0)) || wordScopes.count(arg(1)))) {
    auto yes = arg(op=="vsel.v64i32" ? 0 : 1);
    auto no = arg(op=="vsel.v64i32" ? 1 : 0);
    check(comparisons.count(arg(2)) && comparisons.at(arg(2)).count==64, "invalid word selection");
    auto p = canonical(arg(2));
    auto a = scope(yes).guard, b = scope(no).guard;
    // A false arm defined under !p and a true arm defined under p cover
    // the complete vector. Otherwise preserve the false arm's restriction.
    bool complement = b && inversePred.count(b) && inversePred.at(b)==p;
    check(!a || a==p || a==b, "incompatible selection domains");
    auto guard = complement && a!=b ? nullptr : b;
    int x = word(yes,s32,a), y = word(no,s32,b);
    write(&inst,s32,64,"VSEL",{x,y,comparisons.at(arg(2)).reg});
    --predicateUses.at(arg(2));
    if (guard) {
      wordScopes[&inst] = {guard};
      vectors.at(&inst).part = wordPart;
    }
    return;
  }
  const bool unaryWord = op=="vabs.x.v64i32" || op=="vneg.x.v64i32";
  const bool castWord = op=="vcvtif.s322f32.x";
  const bool dupWord = op=="vdups.z.v64i32";
  const bool scalarWord = op=="vadds.u.x.v64i32";
  const bool geWord = op=="vcmp.ge.u.z.v64i32";
  const bool wideMul = op=="vmull.v64u32";
  static const std::map<std::string,std::string> wordBinary = {
    {"vdiv.s.x.v64f32","VDIV"},{"vxor.x.v64i32","VXOR_B32"},
    {"vmul.u.x.v64i32","VMUL"},{"vadd.u.x.v64i32","VADD"},{"vsub.u.x.v64i32","VSUB"}};
  if (unaryWord || castWord || dupWord || scalarWord || geWord || wideMul || wordBinary.count(op)) {
    arity(unaryWord ? 2 : 3);
    auto mask = arg((unaryWord || castWord || dupWord) ? 1 : 2);
    if (comparisons.count(mask)) {
      auto p = comparisons.at(mask);
      auto guard = canonical(mask);
      check(p.count==64, "expected word predicate");
      auto ty = op=="vdiv.s.x.v64f32" ? f32 : s32;
      if (dupWord) {
        check(imm(2)==1,"expected zeroing duplicate");
        write(&inst,s32,64,"VDUPS",{scalar(0,s32),p.reg});
      } else {
        int x = word(arg(0),ty,guard);
        if (castWord) {
          check(!imm(2),"invalid guarded cast mode");
          write(&inst,f32,64,"VCVTIF_S32_F32",{x,p.reg,0});
        } else if (unaryWord) {
          write(&inst,s32,64,op=="vabs.x.v64i32" ? "VABS_I32" : "VNEG_I32",{x,p.reg});
        } else if (scalarWord) {
          write(&inst,s32,64,"VADDS_U32",{x,scalar(1,s32),p.reg});
        } else {
          int y = word(arg(1),ty,guard);
          if (wideMul) {
            auto out = pairResults(s32);
            int vd = freePair(liveRegisters().set(x).set(y));
            emit("VMULL_U32",{vd,x,y,p.reg});
            for (int i=0;i<2;++i) if (out[i]) {
              vectors.emplace(out[i],Vec{vd+i,64,false,out[i]->getNumUses(),wordPart});
              wordScopes[out[i]] = {guard};
            }
          } else if (geWord) {
            check(inst.getType()==pred,"invalid guarded compare");
            int pd=nextPredicate(false,p.reg);
            emit("VCMP_GE_U32",{pd,x,y,p.reg});
            comparisons.emplace(&inst,Predicate{64,pd});
            predicateUses.emplace(&inst,inst.getNumUses());
            parentPred[&inst]=guard;
          } else {
            auto& opcode = wordBinary.at(op);
            std::vector<int64_t> args{x,y,p.reg};
            if (opcode!="VXOR_B32") args.push_back(ty==f32 ? 7 : 4);
            write(&inst,ty,64,opcode,args);
          }
        }
        if (!wideMul && !geWord) {
          wordScopes[&inst] = {guard};
          vectors.at(&inst).part = wordPart;
        }
      }
      --predicateUses.at(mask);
      return;
    }
  }
  if (op=="vsqz.x.v64i32") {
    arity(3);
    auto x=read(arg(0),s32);
    check(imm(2)==0 && squeezedPrefix.count(arg(1)),"expected complemented word prefix");
    auto p=comparisons.at(arg(1));
    // SQZN packs the selected suffix at lane zero. Only propagate
    // lanes known defined in the input, never any vacated tail.
    int valid=x.valid-squeezedPrefix.at(arg(1));
    check(valid>0,"inactive squeeze operand");
    write(&inst,s32,valid,"VSQZ_B32",{x.reg,p.reg});
    --predicateUses.at(arg(1));
    return;
  }
  if (op=="vaddc.v64s32" || op=="vaddcs.v64s32") {
    bool withCarry=op=="vaddcs.v64s32";
    arity(withCarry ? 4 : 3);
    auto x=read(arg(0),s32),y=read(arg(1),s32);
    auto p=active(arg(withCarry ? 3 : 2),2);
    check(inst.getType()==llvm::StructType::get(fn.getContext(),{s32,pred}),"invalid carry tuple");
    std::array<Value,2> result{};
    for (auto* user : inst.users()) {
      auto* e=llvm::dyn_cast<llvm::ExtractValueInst>(user);
      check(e && e->getNumIndices()==1 && e->getIndices()[0]<2 && !result[e->getIndices()[0]],
            "invalid carry extraction");
      result[e->getIndices()[0]]=e;
    }
    check(result[0] && (!result[1] || result[1]->hasOneUse()),"invalid carry consumers");
    int valid=std::min({p.count,x.valid,y.valid});
    int pd;
    if (withCarry) {
      auto it=carries.find(arg(2));
      check(it!=carries.end(),"expected carry input");
      pd=it->second.reg;
      valid=std::min(valid,it->second.count);
      carries.erase(it);
    } else pd=nextPredicate(false,p.reg);
    check(valid>0,"inactive carry input");
    write(result[0],s32,valid,withCarry ? "VADDCS" : "VADDC",{x.reg,y.reg,p.reg,pd});
    if (result[1]) carries.emplace(result[1],Predicate{valid,pd});
    return;
  }
  if (op == "mem.bar.vv.all") {
    arity(0);
    check(inst.getType()->isVoidTy(), "invalid vector memory barrier");
    emit("SMEM_BAR_VV_ALL", {});
    if (!stored.empty()) hadStore = true;
    stored.clear();
    reloads.valid = false;
    widens.valid = false;
    return;
  }
  if (op=="pset.b32" || op=="pset.b16" || op=="pset.b8") {
    arity(1);
    int width = op=="pset.b32" ? 2 : op=="pset.b16" ? 1 : 0;
    auto pattern=imm(0);
    int maxLanes = 256 >> width;
    bool validPat = pattern<=7 || pattern==12 ||
                    (pattern==8 && width<=1) ||
                    (pattern==9 && width==0);
    check(inst.getType()==pred && validPat,"invalid PSET");
    int count = pattern==0 ? maxLanes : pattern==12 ? maxLanes/2 :
                pattern<=4 ? int(pattern) : 1<<(pattern-2);
    masks.emplace(&inst,Mask{count,width,pattern==1 && width==2,int(pattern)});
    return;
  }
  if (op=="pnot.z") {
    arity(2);
    if (masks.count(arg(0))) {
      auto a=active(arg(0),2), p=active(arg(1),2,false,a.reg);
      check(inst.getType()==pred && a.count<64 && p.count==64,"invalid suffix predicate");
      // 04 permits PNOT in place. Drop the cached prefix before
      // repurposing its physical predicate, so another use rematerializes it.
      predicates.erase({2,a.count});
      emit("PNOT",{a.reg,a.reg,p.reg});
      comparisons.emplace(&inst,Predicate{64,a.reg});
      predicateUses.emplace(&inst,inst.getNumUses());
      squeezedPrefix.emplace(&inst,a.count);
      return;
    }
    check(inst.getType()==pred && comparisons.count(arg(0)) && masks.count(arg(1)),
          "expected comparison and governing mask for PNOT");
    auto x=comparisons.at(arg(0));
    int width=masks.at(arg(1)).width;
    auto p=active(arg(1),width);
    check(x.count==(256>>width) && p.count==x.count, "incompatible PNOT lanes");
    int pd=nextPredicate(false,p.reg);
    emit("PNOT",{pd,x.reg,p.reg});
    inversePred[&inst]=canonical(arg(0));
    --predicateUses.at(arg(0));
    comparisons.emplace(&inst,Predicate{p.count,pd});
    predicateUses.emplace(&inst,inst.getNumUses());
    return;
  }
  if (op=="pand.z") {
    arity(3);
    auto p=active(arg(2),2);
    check(inst.getType()==pred && (p.count==32 || p.count==64) && comparisons.count(arg(0)) && comparisons.count(arg(1)),
          "expected complete comparison masks");
    auto a=comparisons.at(arg(0)), b=comparisons.at(arg(1));
    check(a.count==p.count && b.count==p.count && !wordScopes.count(arg(0)) &&
          !wordScopes.count(arg(1)),"incompatible predicate widths");
    int pd=nextPredicate(false,p.reg);
    emit("PAND",{pd,a.reg,b.reg,p.reg});
    --predicateUses.at(arg(0));
    --predicateUses.at(arg(1));
    comparisons.emplace(&inst,Predicate{p.count,pd});
    predicateUses.emplace(&inst,inst.getNumUses());
    return;
  }
  if (op == "pge.b32" || op == "pge.b16" || op == "pge.b8") {
    arity(2);
    int width = op == "pge.b32" ? 2 : op == "pge.b16" ? 1 : 0;
    auto pattern = imm(0);
    check(inst.getType() == pred && imm(1) == 0 && (pattern <= 7 || pattern == 12 || (width <= 1 && pattern == 8)),
          "unsupported PGE pattern");
    // PSET describes a lane prefix. Pattern 12 is half a register, so
    // its length depends on the element width, unlike fixed VL patterns.
    int count = pattern == 0 ? 256 >> width : pattern == 12 ? 128 >> width :
                pattern <= 4 ? int(pattern) : 1 << (pattern-2);
    masks.emplace(&inst, Mask{count, width, pattern == 1 && width == 2, int(pattern)});
    return;
  }
  if (op == "plt.b32.v300" || op == "plt.b16.v300" || op == "plt.b8.v300") {
    arity(1);
    auto* pair = llvm::dyn_cast<llvm::StructType>(inst.getType());
    check(pair && !pair->isOpaque() && pair->getNumElements() == 2 &&
          pair->getElementType(0) == pred && pair->getElementType(1)->isIntegerTy(32),
          "invalid PLT result");
    uint32_t count = constants.count(arg(0)) ? constants.at(arg(0)) : imm(0);
    check(count, "zero PLT length");
    int width = op == "plt.b32.v300" ? 2 : op == "plt.b16.v300" ? 1 : 0;
    int length = static_cast<int>(std::min(count, 256u >> width));
    partial.emplace(&inst, std::make_pair(Mask{length, width, false}, count - length));
    return;
  }
  if (op == "vci.v64i32" || op == "vci.v64f32") {
    arity(2);
    check(imm(1) == 0, "only ascending VCI is supported");
    bool fp = op == "vci.v64f32";
    if (!fp) {
      auto start = imm(0);
      if (!start) laneShifts.emplace(&inst,0);
      if (start <= UINT32_MAX - 63) upperBounds.emplace(&inst,start+63);
    }
    write(&inst, fp ? f32 : s32, 64, fp ? "VCI_F32" : "VCI_I32", {scalar(0, fp ? f32 : s32), 0});
    return;
  }
  if (op == "vcgmax.s.x.v64f32") {
    arity(2);
    auto x = read(arg(0),f32);
    auto p = active(arg(1),2);
    // Each 32-byte group produces one contiguous maximum. An incomplete
    // group cannot define an output lane for a subsequent full reduction.
    int defined = std::min(x.valid,p.count)/8;
    check(defined > 0, "group reduction needs eight active lanes");
    write(&inst,f32,defined,"VCGMAX_F32",{x.reg,p.reg});
    return;
  }
  if (op == "vldsx2.v64f32" || op=="vldsx2.v64i32") {
    auto component = op=="vldsx2.v64i32" ? s32 : f32;
    arity(4);
    check(imm(2)==19 && !imm(3) && inst.getNumUses()==2 &&
          inst.getType()==llvm::StructType::get(fn.getContext(),{component,component}),
          "expected deinterleaved FP32 pair");
    auto a = access(arg(0),512,byteOffset(1),Mode::Normal,0,false);
    int reg = freePair(liveRegisters());
    emit(a.registerOffset ? "VLDS" : "VLDI",{reg,a.slot,a.offset,19,a.post});
    bool used[2] = {};
    for (auto* user : inst.users()) {
      auto* e = llvm::dyn_cast<llvm::ExtractValueInst>(user);
      check(e && e->getNumIndices()==1 && e->getIndices()[0]<2 && !used[e->getIndices()[0]],"expected both FP32 results");
      int idx = e->getIndices()[0];
      used[idx] = true;
      vectors.emplace(e,Vec{reg+idx,64,false,e->getNumUses()});
    }
    return;
  }
  if (op == "vldsx1.v256i8") {
    arity(4);
    if (imm(2)==20 && !imm(3)) {
      // DIST_UNPACK4_B8 loads 64 bytes, one into each 32-bit lane.
      auto a = access(arg(0),64,byteOffset(1),Mode::Normal,0,false);
      write(&inst,s8,64,a.registerOffset ? "VLDS" : "VLDI",{a.slot,a.offset,20,a.post});
      vectors.at(&inst).part = 0;
      return;
    }
    check(!imm(2) && !imm(3), "expected contiguous byte load");
    // In-place bit packing advances one row per masked comparison. The
    // full VLDI must fit in UB, but bytes masked off by its only consumer
    // cannot depend on preceding predicate stores in the adjacent tile.
    int used = 256;
    auto* cmp = inst.hasOneUse() ? llvm::dyn_cast<llvm::CallInst>(*inst.user_begin()) : nullptr;
    if (cmp && cmp->getCalledFunction() && cmp->getCalledFunction()->getName()=="llvm.hivm.vcmp.ne.s.z.v256i8" &&
        cmp->arg_size()==3 && masks.count(cmp->getArgOperand(2))) {
      auto mask = masks.at(cmp->getArgOperand(2));
      if (!mask.width && (mask.count==32 || mask.count==64 || mask.count==128)) used = mask.count;
    }
    auto a = access(arg(0),256,byteOffset(1),Mode::Normal,used,false,used);
    write(&inst,s8,used,a.registerOffset ? "VLDS" : "VLDI",{a.slot,a.offset,0,a.post});
    return;
  }
  if (op=="vcvtif.s82f16.x") {
    arity(3);
    // DIST_UNPACK4_B8 defines the low byte of each word. With a b32
    // predicate and part zero the low half is valid for the f16->f32 step.
    auto x=read(arg(0),s8,0);
    auto p=active(arg(1),2);
    check(x.part==0 && !imm(2) && x.valid>=p.count,"invalid unpacked byte conversion");
    write(&inst,f16,p.count,"VCVTIF_S8_F16",{x.reg,p.reg,0});
    vectors.at(&inst).part=0;
    return;
  }
  if (op == "vselr.v256i8") {
    arity(2);
    auto data = read(arg(0),s8);
    auto index = read(arg(1),s8);
    // Every byte value addresses a valid lane in a full 256-byte LUT.
    check(data.valid==256, "byte lookup needs a complete table");
    write(&inst,s8,index.valid,"VSELR_B8",{data.reg,index.reg});
    return;
  }
  if (op == "vselr.v64f32" || op == "vselr.v64i32") {
    arity(2);
    auto ty = op == "vselr.v64f32" ? f32 : s32;
    auto data = read(arg(0),ty);
    auto index = read(arg(1),s32);
    int defined = index.valid;
    if (data.valid < 64 && bound(arg(1)) >= unsigned(data.valid)) {
      auto shift = laneShifts.find(arg(1));
      check(shift != laneShifts.end(), "unbounded register gather index");
      defined = std::min(defined,data.valid << std::min(shift->second,6u));
    }
    write(&inst,ty,defined,"VSELR_B32",{data.reg,index.reg});
    return;
  }
  if (op == "vpack.x.v64i32" || op == "vpack.x.v128i16") {
    arity(2);
    bool word = op == "vpack.x.v64i32";
    auto half = imm(1);
    check(half <= 1, "invalid pack half");
    int expectedPart = -1;
    if (word && half == 0) {
      auto it = vectors.find(arg(0));
      if (it != vectors.end() && it->second.part == byteInWord) expectedPart = byteInWord;
    }
    auto x = read(arg(0), word ? s32 : s16, expectedPart);
    // Only the low half of the destination contains packed elements.
    write(&inst,word ? s16 : s8,x.valid,word ? "VPACK_B32" : "VPACK_B16",{x.reg,half});
    return;
  }
  if (op == "chistv2.m") {
    arity(4);
    check(inst.getType() == s16, "invalid histogram result");
    auto acc = read(arg(0), s16);
    auto data = read(arg(1), s8);
    auto p = active(arg(2), 0);
    auto bin = imm(3);
    check(bin <= 1, "invalid histogram bin");
    check(acc.valid == 128 && data.valid >= p.count, "inactive histogram operand");
    auto busy = liveRegisters();
    auto copyBusy = busy;
    copyBusy.set(data.reg);
    int dst = acc.reg;
    if (busy.test(dst)) {
      dst = freeRegister(copyBusy);
      emit("VMOV", {dst, acc.reg});
    }
    emit("CHISTV2", {dst, data.reg, p.reg, bin});
    vectors.emplace(&inst, Vec{dst, 128, false, inst.getNumUses()});
    return;
  }
  if (op == "vdups.z.v256i8") {
    arity(3);
    auto* bits = llvm::dyn_cast<llvm::ConstantInt>(arg(0));
    check(bits && bits->getBitWidth() == 8 && imm(2) == 1, "invalid byte broadcast");
    bool unpacked = masks.count(arg(1)) && masks.at(arg(1)).width == 2;
    auto p = active(arg(1),unpacked ? 2 : 0);
    int sn = bits->isZero() ? 0 : 2*slot(uint32_t(bits->getZExtValue()),true);
    write(&inst,s8,p.count,"VDUPS_B8",{sn,p.reg});
    if (unpacked) vectors.at(&inst).part = 0;
    return;
  }
  if (op == "plds.b8" || op == "psts.b8") {
    const bool load = op=="plds.b8";
    unsigned i = load ? 0 : 1;
    arity(4+i);
    check(!imm(i+2) && !imm(i+3), "unsupported predicate memory mode");
    auto a = access(arg(i),32,byteOffset(i+1),Mode::Normal,0,!load);
    if (load) {
      check(inst.getType()==pred, "invalid predicate load type");
      int pd = nextPredicate();
      emit(a.registerOffset ? "PLDS" : "PLDI",{pd,a.slot,a.offset,0,a.post});
      comparisons.emplace(&inst,Predicate{256,pd});
      predicateUses.emplace(&inst,inst.getNumUses());
    } else {
      check(inst.getType()->isVoidTy() && comparisons.count(arg(0)) &&
            comparisons.at(arg(0)).count==256,"invalid predicate store");
      auto pg = comparisons.at(arg(0)).reg;
      emit(a.registerOffset ? "PSTS" : "PSTI",{pg,a.slot,a.offset,0,a.post});
      --predicateUses.at(arg(0));
      stored.push_back({a.start,a.start+32});
    }
    return;
  }
  if (op == "pintlv.b8") {
    arity(2);
    auto* out = inst.hasOneUse() ? llvm::dyn_cast<llvm::ExtractValueInst>(*inst.user_begin()) : nullptr;
    auto p = active(arg(1),0);
    check(out && out->getNumIndices()==1 && !out->getIndices()[0] &&
          inst.getType()==llvm::StructType::get(fn.getContext(),{pred,pred}) &&
          comparisons.count(arg(0)) && p.count==256, "expected lower predicate interleave");
    auto src = comparisons.at(arg(0));
    check(src.count==256 || src.count==128, "unsupported predicate interleave width");
    // PINTLV permits in-place expansion on the final source use.
    --predicateUses.at(arg(0));
    int pd = nextPredicate(true,p.reg);
    emit("PINTLV_B8",{pd,src.reg,p.reg});
    comparisons.emplace(out,Predicate{src.count/2,pd});
    predicateUses.emplace(out,out->getNumUses());
    return;
  }
  if (op == "vbr.v256i8") {
    arity(1);
    auto* bits = llvm::dyn_cast<llvm::ConstantInt>(arg(0));
    check(bits && bits->getBitWidth()==8,"expected byte constant");
    write(&inst,s8,256,"VBR",{bits->isZero() ? 0 : literal(uint32_t(bits->getZExtValue())),0});
    return;
  }
  if (op == "vsel.v256i8") {
    arity(3);
    auto x = read(arg(0),s8), y = read(arg(1),s8);
    check(x.valid==256 && y.valid==256 && comparisons.count(arg(2)) &&
          comparisons.at(arg(2)).count==256,"invalid byte selection");
    write(&inst,s8,256,"VSEL_B8",{x.reg,y.reg,comparisons.at(arg(2)).reg});
    --predicateUses.at(arg(2));
    return;
  }
  if (op == "vdup.z.v256i8" || op == "vdup.z.v128f16") {
    arity(3);
    bool byte = op=="vdup.z.v256i8";
    auto type = byte ? s8 : f16;
    auto x = read(arg(0),type,0);
    auto p = active(arg(1),byte ? 0 : 2);
    check(x.valid && imm(2)==1,"invalid duplicate");
    write(&inst,type,p.count,byte ? "VDUP_B8" : "VDUP_B16",{x.reg,p.reg});
    if (!byte) vectors.at(&inst).part=0;
    return;
  }
  if (op == "vcmp.ne.s.z.v256i8" && inst.arg_size()==3 && masks.count(arg(2)) && masks.at(arg(2)).width==0) {
    arity(3);
    auto x = read(arg(0),s8), y = read(arg(1),s8);
    auto p = active(arg(2),0);
    check(inst.getType()==pred && std::min(x.valid,y.valid)>=p.count,"invalid byte comparison");
    int pd = nextPredicate(false,p.reg);
    emit("VCMP_NE_I8",{pd,x.reg,y.reg,p.reg});
    comparisons.emplace(&inst,Predicate{256,pd});
    predicateUses.emplace(&inst,inst.getNumUses());
    return;
  }
  if (op == "vcmp.ne.s.z.v256i8") {
    arity(3);
    auto x = read(arg(0),s8,0), y = read(arg(1),s8,0);
    auto p = active(arg(2),2);
    check(inst.getType()==pred && p.count==64 && x.part==0 && y.part==0 &&
          x.valid==64 && y.valid==64, "expected unpacked byte comparison");
    int pd = nextPredicate(false,p.reg);
    emit("VCMP_NE_I8",{pd,x.reg,y.reg,p.reg});
    comparisons.emplace(&inst,Predicate{64,pd});
    predicateUses.emplace(&inst,inst.getNumUses());
    return;
  }
  if (op == "vsstb.v128bf16") {
    arity(5);
    auto x = read(arg(0),bf16);
    auto p = active(arg(4),1);
    uint32_t descriptor = imm(2), step = descriptor >> 16;
    check(inst.getType()->isVoidTy() && !imm(3) && !(descriptor & 0xffff) &&
          step && (p.count==32 || p.count==64 || p.count==128) && x.valid>=p.count &&
          addresses.count(arg(1)), "invalid BF16 block store");
    auto addr = addresses.at(arg(1));
    int64_t base = int64_t(addr.base) + addr.delta;
    // VSSTB writes groups of 16 BF16 elements, with the block stride in
    // units of 32 bytes. Only the individual blocks participate in aliasing.
    check(base>=0 && base%32==0 && base+32LL*step*(p.count/16-1)+32<=ubSize,
          "BF16 block store exceeds UB");
    for (int i=0;i<p.count/16;++i) {
      auto pos = uint32_t(base)+32*step*i;
      for (const auto& s : stored)
        check(s.end<=pos || s.start>=pos+32, "overlapping BF16 block store");
      stored.push_back({pos,pos+32});
    }
    // Match the V310 post-index form. Advance one block only when the
    // following GEP agrees, otherwise reload the cursor from its PB base.
    unsigned reg = 16;
    if (sequential) {
      auto same = [&](const Address& a) {
        return addr.slot==a.slot && addr.base==a.base && addr.delta==a.delta;
      };
      auto it = std::find_if(blockStreams.begin(),blockStreams.end(),same);
      auto i = size_t(it-blockStreams.begin());
      if (i==blockRegs.size()) throw NotSequential();
      reg = blockRegs[i];
      if (it==blockStreams.end()) {
        cursor(addr,reg);
        blockStreams.push_back(addr);
      }
      blockStreams[i].delta += 32;
    } else if (!blockCursor || addr.slot!=blockCursor->slot || addr.base!=blockCursor->base ||
               addr.delta!=blockCursor->delta) {
      cursor(addr,reg);
    }
    if (blockStride!=step) {
      emit("SMOVI",{17,1});
      emit("SMOVK",{17,step,1});
      blockStride = step;
    }
    emit("VSSTB_B16",{x.reg,32+reg,49,p.reg,1});
    addr.delta += 32;
    blockCursor = addr;
    return;
  }
  if (op == "vstsx1.v256i8") {
    arity(6);
    check(inst.getType()->isVoidTy() && !imm(3) && !imm(4), "unsupported byte store mode");
    auto data = read(arg(0), s8);
    auto p = active(arg(5),0);
    check(data.valid >= p.count, "byte store reads inactive lanes");
    auto a = access(arg(1),256,byteOffset(2));
    if (a.registerOffset) emit("VSTS",{data.reg,a.slot,a.offset,0,p.reg,0});
    else emit("VSTI",{data.reg,a.slot,a.offset,p.reg,0});
    stored.push_back({a.start,a.start+p.count});
    return;
  }
  if (op == "vbr.v64f32" || op == "vbr.v64i32" || op=="vbr.signed.v64i32") {
    arity(1);
    auto ty = op == "vbr.v64f32" ? f32 : s32;
    if (ty == s32 && !scalarRegs.count(arg(0))) {
      upperBounds.emplace(&inst, imm(0));
      constBroadcasts.emplace(&inst, imm(0));
    }
    if (options.reuseBroadcasts && !sequential) {
      BroadcastVal key;
      if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(arg(0))) {
        key = {true, true, static_cast<uint32_t>(ci->getZExtValue()), nullptr};
      } else if (auto* cf = llvm::dyn_cast<llvm::ConstantFP>(arg(0))) {
        key = {true, true, static_cast<uint32_t>(cf->getValueAPF().bitcastToAPInt().getZExtValue()), nullptr};
      } else if (scalarRegs.count(arg(0))) {
        key = {true, false, 0, arg(0)};
      }
      if (key.valid) {
        for (int r = 0; r < 32; ++r) {
          if (regBroadcast[r] == key) {
            vectors.emplace(&inst, Vec{r, 64, false, inst.getNumUses()});
            return;
          }
        }
        write(&inst, ty, 64, "VBR", {scalar(0, ty), 2});
        regBroadcast[vectors.at(&inst).reg] = key;
        return;
      }
    }
    write(&inst, ty, 64, "VBR", {scalar(0, ty), 2});
    return;
  }
  if (op=="vcmin.s.x.v64i32") {
    arity(2);
    auto x=read(arg(0),s32);
    auto p=active(arg(1),2);
    check(p.count==64 && x.valid==64,"reduction requires a full vector");
    if (bound(arg(0)) < UINT32_MAX) upperBounds.emplace(&inst, bound(arg(0)));
    write(&inst,s32,1,"VCMIN_I32",{x.reg,p.reg},true);
    return;
  }
  if (op == "vcadd.s.x.v64f32.v64f32" || op == "vcmax.s.x.v64f32" || op == "vcmin.s.x.v64f32") {
    arity(2);
    auto x = read(arg(0), f32);
    auto p = active(arg(1), 2);
    check(p.count == 64 && x.valid == 64, "reduction requires a full vector");
    const char* opc = op == "vcmax.s.x.v64f32" ? "VCMAX" :
                      op == "vcmin.s.x.v64f32" ? "VCMIN_F32" : "VCADD";
    write(&inst, f32, 1, opc, {x.reg, p.reg}, true);
    return;
  }
  if (op == "vcvtff.f322f8e4m3.x" || op == "vcvtff.f322f8e5m2.x" ||
      op == "vcvtff.f8e4m32f32.x" || op == "vcvtff.f8e5m22f32.x") {
    bool narrow = op == "vcvtff.f322f8e4m3.x" || op == "vcvtff.f322f8e5m2.x";
    bool e4m3 = op == "vcvtff.f322f8e4m3.x" || op == "vcvtff.f8e4m32f32.x";
    arity(narrow ? 5 : 3);
    auto round = narrow ? imm(2) : 0u;
    auto sat = narrow ? imm(3) : 0u;
    auto part = imm(narrow ? 4 : 2);
    check(round <= 4 && sat <= 1 && part <= 3, "invalid FP8 conversion mode");
    auto x = read(arg(0), narrow ? f32 : s8, narrow ? -1 : int(part));
    auto p = active(arg(1), 2);
    check(x.valid >= p.count, "inactive conversion operand");
    auto opcode = e4m3 ? (narrow ? "VCVT_F32_E4M3" : "VCVT_E4M3_F32")
                       : (narrow ? "VCVT_F32_E5M2" : "VCVT_E5M2_F32");
    if (narrow) {
      write(&inst, s8, p.count, opcode, {x.reg, p.reg, round, sat, part});
      vectors.at(&inst).part = int(part);
    } else {
      write(&inst, f32, p.count, opcode, {x.reg, p.reg, part});
    }
    return;
  }
  bool bfloat = op == "vcvtff.f322bf16.x" || op == "vcvtff.bf162f32.x";
  if (bfloat || op == "vcvtff.f322f16.x" || op == "vcvtff.f162f32.x") {
    bool narrow = op == "vcvtff.f322f16.x" || op == "vcvtff.f322bf16.x";
    Type small = bfloat ? bf16 : f16;
    arity(narrow ? 5 : 3);
    auto round = narrow ? imm(2) : 0u;
    auto sat = narrow ? imm(3) : 0u;
    auto part = imm(narrow ? 4 : 2);
    check(round <= 4 && sat <= 1 && part <= 1, "invalid conversion mode");
    auto x = read(arg(0), narrow ? f32 : small, narrow ? -1 : int(part));
    auto mask = masks.find(arg(1));
    bool both = mask != masks.end() && mask->second.width == 1;
    auto p = active(arg(1), both ? 1 : 2);
    if (both) {
      check(p.count == 128, "incomplete conversion mask");
      p.count = 64;
    }
    check(x.valid >= p.count, "inactive conversion operand");
    auto opcode = bfloat ? (narrow ? "VCVT_F32_BF16" : "VCVT_BF16_F32")
                         : (narrow ? "VCVT_F32_F16" : "VCVT_F16_F32");
    if (narrow) {
      write(&inst, small, p.count, opcode, {x.reg, p.reg, round, sat, part});
      vectors.at(&inst).part = int(part);
    } else {
      write(&inst, f32, p.count, opcode, {x.reg, p.reg, part});
      if (reuseWidened) {
        auto it=reuseWidened->aliases.find(&inst);
        if (it!=reuseWidened->aliases.end()) for (auto* later:it->second) {
          auto alias=vectors.at(&inst);
          alias.uses=later->getNumUses();
          vectors.emplace(later,alias);
        }
      } else if (options.reuseWidened && widens.valid && p.count==64 && !both &&
                 !part && !inst.use_empty() && widens.loaded.count(arg(0))) {
        auto key=std::make_pair(widens.loaded.at(arg(0)),bfloat);
        auto [prev,fresh]=widens.first.emplace(key,&inst);
        if (!fresh) {
          widens.aliases[prev->second].push_back(&inst);
          widens.skip.insert(arg(0));
        }
      }
    }
    return;
  }

  if (op == "vscatter.v128s16.v300" || op == "vscatter.v64s32.v300") {
    arity(4);
    check(inst.getType()->isVoidTy(), "invalid scatter result");
    bool half = op == "vscatter.v128s16.v300";
    auto type = half ? s16 : s32;
    auto data = read(arg(0), type);
    auto indices = read(arg(2), type);
    auto p = active(arg(3), half ? 1 : 2);
    check(std::min(data.valid, indices.valid) >= p.count, "inactive scatter operand");
    // Indices are element offsets. Check before multiplying so a negative
    // or unknown index cannot wrap around to a small byte extent.
    uint32_t bytes = half ? 2 : 4, last = bound(arg(2));
    check(last < ubSize / bytes, "unbounded scatter index");
    uint32_t extent = bytes * (last + 1);
    auto a = access(arg(1), extent);
    emit(half ? "VSCATTER_B16" : "VSCATTER_B32", {data.reg, a.slot, indices.reg, p.reg});
    stored.push_back({a.start, a.start + extent});
    return;
  }
  if (op == "vgather2.v300.v64s32" || op == "vgather2.v300.v64u32" ||
      op == "vgather2.v300.v64f32" || op == "vgather2.v300.v128s16") {
    arity(3);
    bool half = op == "vgather2.v300.v128s16";
    auto indexType = half ? s16 : s32;
    auto resultType = op == "vgather2.v300.v64f32" ? f32 : indexType;
    uint32_t bytes = half ? 2 : 4;
    auto indices = read(arg(1), indexType);
    auto p = active(arg(2), half ? 1 : 2);
    check(indices.valid >= p.count, "inactive gather index");
    uint32_t last = bound(arg(1));
    bool dynamicScalarBroadcast = false;
    if (last >= ubSize / bytes) {
      if (auto* idxCall = llvm::dyn_cast<llvm::CallInst>(arg(1))) {
        if (auto* cf = idxCall->getCalledFunction()) {
          auto cname = cf->getName();
          if (cname == "llvm.hivm.vdups.z.v64i32" || cname == "llvm.hivm.vbr.v64i32" ||
              cname == "llvm.hivm.vbr.signed.v64i32")
            dynamicScalarBroadcast = true;
        }
      }
    }
    check(last < ubSize / bytes || dynamicScalarBroadcast, "unbounded gather index");
    uint32_t extent = last < ubSize / bytes ? bytes * (last + 1) : bytes;
    if (dynamicScalarBroadcast && orderedStores < stored.size()) {
      emit("SMEM_BAR_VST_VLD");
      orderedStores = stored.size();
    }
    auto a = access(arg(0), extent);
    write(&inst, resultType, p.count, half ? "VGATHER2_B16" : "VGATHER2_B32", {a.slot, indices.reg, p.reg});
    return;
  }
  if (op == "vcvtif.s322f32.x" || op == "vcvtfi.f322s32.x") {
    bool toInt = op == "vcvtfi.f322s32.x";
    arity(toInt ? 4 : 3);
    auto x = read(arg(0), toInt ? f32 : s32);
    auto p = active(arg(1), 2);
    auto round = imm(2);
    auto sat = toInt ? imm(3) : 0u;
    check(x.valid >= p.count && round <= 4 && sat <= 1, "unsupported conversion mask or mode");
    if (toInt)
      write(&inst, s32, p.count, "VCVTFI_F32_S32", {x.reg, p.reg, round, sat});
    else
      write(&inst, f32, p.count, "VCVTIF_S32_F32", {x.reg, p.reg, round});
    return;
  }
  if (op == "vshrs.u.x.v256i8" || op == "vshls.u.x.v256i8" ||
      op == "vshrs.s.x.v256i8" || op == "vshls.s.x.v256i8") {
    arity(3);
    auto x = read(arg(0), s8);
    auto* amount = llvm::dyn_cast<llvm::ConstantInt>(arg(1));
    auto p = active(arg(2), 0);
    check(amount && amount->getBitWidth() <= 16 &&
          amount->getZExtValue() < 8, "invalid byte shift amount");
    auto shift = static_cast<int>(amount->getZExtValue());
    const char* opc = op == "vshrs.u.x.v256i8" ? "VSHRI_U8"
                    : op == "vshrs.s.x.v256i8" ? "VSHRI_I8" : "VSHLI_B8";
    write(&inst, s8, std::min(x.valid, p.count), opc, {x.reg, shift, p.reg});
    return;
  }
  if (op == "vand.x.v256i8" || op == "vor.x.v256i8" || op == "vxor.x.v256i8") {
    arity(3);
    auto x = read(arg(0), s8), y = read(arg(1), s8);
    auto p = active(arg(2), 0);
    int valid = std::min({x.valid, y.valid, p.count});
    check(valid > 0, "inactive byte logic operand");
    const char* opc = op == "vand.x.v256i8" ? "VAND_B8"
                    : op == "vor.x.v256i8" ? "VOR_B8" : "VXOR_B8";
    write(&inst, s8, valid, opc, {x.reg, y.reg, p.reg});
    return;
  }
  if (op == "vshrs.u.x.v64i32" || op == "vshls.u.x.v64i32" ||
      op == "vshrs.s.x.v64i32" || op == "vshls.s.x.v64i32") {
    arity(3);
    auto x = read(arg(0), s32);
    auto* amount = llvm::dyn_cast<llvm::ConstantInt>(arg(1));
    auto p = active(arg(2), 2);
    check(amount && amount->getBitWidth() == 16 &&
          amount->getZExtValue() < 32, "invalid shift mask or amount");
    bool right = op == "vshrs.u.x.v64i32";
    auto shift = static_cast<int>(amount->getZExtValue());
    if (right) upperBounds.emplace(&inst, bound(arg(0)) >> shift);
    else if ((op == "vshls.u.x.v64i32" || op == "vshls.s.x.v64i32") &&
             bound(arg(0)) <= (UINT32_MAX >> shift))
      upperBounds.emplace(&inst, bound(arg(0)) << shift);
    if (right && laneShifts.count(arg(0)))
      laneShifts.emplace(&inst,std::min(6u,laneShifts.at(arg(0))+unsigned(shift)));
    write(&inst, s32, std::min(x.valid,p.count), right ? "VSHRI_U32" :
          op=="vshrs.s.x.v64i32" ? "VSHRI_I32" : "VSHLI_B32", {x.reg, shift, p.reg});
    return;
  }

  auto suffix = symbol.rsplit('.');
  Type type = suffix.second == "v64f32" ? f32 : suffix.second == "v64i32" ? s32 :
              suffix.second == "v128i16" ? s16 : suffix.second == "v128f16" ? f16 : nullptr;
  std::string stem = suffix.first.str();
  if (op == "vdups.z.v128bf16" || op == "vstsx1.v128bf16" || op == "vldsx1.v128bf16")
    type = bf16;
  if (op == "vtrc.f32.x") {
    type = f32;
    stem = "vtrc";
  }
  check(type != nullptr, "unsupported format " + op);
  int width = (type == s16 || type == f16 || type == bf16) ? 1 : 2;
  int lanes = 256 >> width;
  int aluType = type == f32 ? 7 : type == f16 ? 6 : type == s32 ? 5 : 3;
  static const std::map<std::string,std::string> scalarCompare = {
    {"vcmps.eq.s.z","VCMPS_EQ"}, {"vcmps.ne.s.z","VCMPS_NE"},
    {"vcmps.lt.s.z","VCMPS_LT"}, {"vcmps.le.s.z","VCMPS_LE"},
    {"vcmps.gt.s.z","VCMPS_GT"}, {"vcmps.ge.s.z","VCMPS_GE"}};
  if (scalarCompare.count(stem) && (type==s32 || type==f32)) {
    arity(3);
    auto x=read(arg(0),type,wordPart);
    if (x.part==wordPart) {
      check(comparisons.count(arg(2)),"expected comparison guard");
      word(arg(0),type,canonical(arg(2)));
    }
    check(arg(1)->getType()==type->getScalarType(),"invalid comparison scalar");
    int sn=scalar(1,type);
    bool chained = comparisons.count(arg(2));
    auto p=chained ? comparisons.at(arg(2)) : active(arg(2),2);
    check(inst.getType()==pred && p.count==64 && x.valid==64,"invalid scalar comparison mask");
    int pd=nextPredicate(false,p.reg);
    emit(scalarCompare.at(stem)+(type==s32 ? "_I32" : "_F32"),{pd,x.reg,sn,p.reg});
    if (chained) --predicateUses.at(arg(2));
    comparisons.emplace(&inst,Predicate{64,pd});
    predicateUses.emplace(&inst,inst.getNumUses());
    return;
  }
  if (stem == "vldsx1") {
    arity(4);
    uint32_t dist = imm(2);
    if (halfAddresses.count(arg(0))) {
      check(type==bf16 && dist==2 && !imm(1) && !imm(3),"invalid indexed BF16 broadcast");
      int base=indexedHalf(arg(0),2);
      write(&inst,bf16,128,"VLDI",{base,0,2,0});
      return;
    }
    if (auto it=broadcasts.find(arg(0)); it!=broadcasts.end()) {
      check((type==s32 || type==f32) && dist==3 && !imm(3),"invalid subblock broadcast");
      auto [addr,index]=it->second;
      int64_t start=int64_t(addr.base)+addr.delta+byteOffset(1);
      check(start>=0 && !(start%4) && start+index.stride+4<=ubSize,"subblock broadcast exceeds UB");
      for (auto& store : stored)
        for (auto offset : {start,start+index.stride})
          check(store.end<=offset || store.start>=offset+4,"unordered subblock broadcast");
      int64_t diff=start-std::get<uint32_t>(words.at(addr.slot-1));
      // S84 lies outside the stream, literal and block scratch ranges.
      // B32 scalar sources use half-word units; VLDS encodes word units.
      constexpr int scratch=20, source=64+2*scratch;
      emit("SSHLI_B32",{scratch,index.reg,2});
      if (diff>0 && diff<256) emit("SADDI_B32",{scratch,source,diff});
      else if (diff) emit("SADD_B32",{scratch,source,literal(uint32_t(diff))});
      write(&inst,type,64,"VLDS",{addr.slot,source/2,3,0});
      return;
    }
    bool unpack = (type == f16 || type == bf16) && dist == 14;
    bool halfBroadcast = (type == f16 || type == bf16) && dist == 2;
    check(!imm(3) && (unpack || halfBroadcast || (dist == 0 && type != bf16) || ((type == f32 || type == s32) && dist == 3)),
          "unsupported load mode");
    Mode mode = halfBroadcast || dist == 3 ? Mode::Broadcast : Mode::Normal;
    uint32_t activeBytes = 0;
    if ((type == f32 && !dist) || unpack) {
      // Row statistics and packed rotary channels can share the footprint
      // of one load. The full read must fit in UB. Its unused suffix has
      // no data dependency if every consumer masks those lanes.
      if (!unpack) mode = Mode::Reload;
      for (const auto* user : inst.users()) {
        auto* c = llvm::dyn_cast<llvm::CallInst>(user);
        if (!c || !c->getCalledFunction() || c->arg_size() != 3) {
          activeBytes = 0;
          break;
        }
        auto name = c->getCalledFunction()->getName();
        bool known = unpack ? name == "llvm.hivm.vcvtff.bf162f32.x" || name == "llvm.hivm.vcvtff.f162f32.x"
                            : name == "llvm.hivm.vmul.s.x.v64f32" || name == "llvm.hivm.vdiv.s.x.v64f32" ||
                              name == "llvm.hivm.vadd.s.x.v64f32" || name == "llvm.hivm.vmuls.s.x.v64f32";
        auto m = masks.find(c->getArgOperand(unpack ? 1 : 2));
        if (!known || m == masks.end() || m->second.width != 2) {
          activeBytes = 0;
          break;
        }
        activeBytes = std::max(activeBytes,(unpack ? 2u : 4u)*m->second.count);
      }
    }
    bool deadUpperWords = false;
    if ((!activeBytes || activeBytes>128) && !dist && type==f32 && !stored.empty()) {
      std::unordered_map<Value,bool> memo;
      deadUpperWords = dropsUpperWords(&inst,memo);
    }
    auto a = access(arg(0), unpack ? 128 : halfBroadcast ? 2 : dist == 3 ? 4 : 256,
                    byteOffset(1), mode, activeBytes, false, 0, deadUpperWords);
    if (options.reuseWidened && !reuseWidened && !sequential && widens.valid &&
        unpack && inst.hasOneUse())
      widens.loaded.emplace(&inst,a.start);
    if (options.forwardReloads && !reuse && reloads.valid && mode==Mode::Reload && !inst.use_empty()) {
      auto it=reloads.sources.find(a.start);
      if (it!=reloads.sources.end()) reloads.aliases[it->second].push_back(&inst);
    }
    write(&inst, type, unpack ? 64 : lanes, a.registerOffset ? "VLDS" : "VLDI",
          {a.slot, a.offset, dist, a.post});
    if (sequential && dist==3)
      emit("SADDI_B32",{a.slot-32,2*a.slot,4});
    if (unpack) vectors.at(&inst).part = 0;
    return;
  }
  if (stem == "vstsx1") {
    arity(6);
    uint32_t dist = imm(3);
    bool packWordByte = type==s32 && dist==12;
    bool packHalf = (type == s32 || type == f32) && dist == 7;
    bool singleHalf = type==bf16 && dist==4;
    auto data = read(arg(0), type, packWordByte ? byteInWord : packHalf || singleHalf ? 0 : -1);
    // DIST 12 packs the low byte of each word. Do not reuse the
    // ordinary 256-byte post-increment for this narrower stream.
    if (packWordByte && sequential) throw NotSequential();
    if (packWordByte) check(data.part==byteInWord,"expected low-byte word store");
    bool single = dist == 5 || singleHalf;
    bool packByte = type == s16 && dist == 6;
    check(inst.getType()->isVoidTy() && !imm(4) &&
          (single ? type == f32 || type==s32 || singleHalf : packWordByte || packByte || packHalf || dist == static_cast<uint32_t>(width)), "unsupported store");
    uint32_t size = single ? (singleHalf ? 2 : 4) : packHalf ? 128 : 256;
    bool undefSinglePred = single && llvm::isa<llvm::UndefValue>(arg(5));
    bool compPred = !single && !undefSinglePred && comparisons.count(arg(5));
    unsigned maskCount = 1;
    if (compPred) {
      auto cp = comparisons.at(arg(5));
      int expectedLanes = 256 >> (singleHalf ? 2 : width);
      check(cp.count == expectedLanes, "wrong store predicate");
      maskCount = cp.count;
    } else if (!undefSinglePred) {
      auto mask = masks.find(arg(5));
      check(mask != masks.end() && mask->second.first == single, "wrong store predicate");
      if (!mask->second.count) {
        check(type==s32 && dist==2 && mask->second.width==2,"invalid empty word store");
        (void)access(arg(1),size,byteOffset(2));
        return;
      }
      maskCount = mask->second.count;
    }
    bool full = !compPred && type == f32 && dist == 2 && maskCount == 64;
    auto extent = maskCount * (packByte ? 1u : packHalf ? 2u : 1u << width);
    auto a = access(arg(1), size, byteOffset(2), single ? Mode::Broadcast : full ? Mode::Update : Mode::Normal, extent, true);
    Predicate p;
    if (compPred) {
      p = comparisons.at(arg(5));
      --predicateUses.at(arg(5));
    } else if (undefSinglePred) {
      int predWidth = singleHalf ? 2 : width;
      if (auto it = predicates.find({predWidth, 1}); it != predicates.end()) {
        p = {1, it->second};
      } else {
        bool finalStore = inst.getNextNode() == &fn.front().back();
        int reg = finalStore ? 1 : nextPredicate();
        emit("PSET", {reg, 1, predWidth});
        predicates[{predWidth, 1}] = reg;
        p = {1, reg};
      }
    } else {
      p = active(arg(5), singleHalf ? 2 : width, single && inst.getNextNode()==&fn.front().back());
    }
    check(data.valid >= p.count, "store reads inactive lanes");
    if (a.registerOffset)
      emit("VSTS", {data.reg, a.slot, a.offset, dist, p.reg, 0});
    else
      emit("VSTI", {data.reg, a.slot, a.offset, p.reg, dist, a.post});
    if (options.foldStreams && !splitReads && sequential && single && !singleHalf)
      emit("SADDI_B32", {a.slot - 32, 2 * a.slot, 4});
    if (reuse) {
      // The store is still externally visible. Pin its input before it
      // retires, including the case where this store was its last user.
      auto it=reuse->aliases.find(&inst);
      if (it!=reuse->aliases.end()) for (auto* load:it->second) {
        auto alias=data;
        alias.uses=load->getNumUses();
        vectors.emplace(load,alias);
      }
    } else if (options.forwardReloads && reloads.valid) {
      // With aligned 256-byte stores, distinct starts prove disjointness.
      // A partial store or any rewrite invalidates the entire forwarding plan.
      if (!full || data.part != -1 || data.reduced || a.start % 256 ||
          !reloads.sources.emplace(a.start,&inst).second)
        reloads.valid = false;
    }
    stored.push_back({a.start, a.start + extent, full});
    return;
  }
  // A word predicate enables only the low half in each 32-bit lane.
  // Keep that restriction until a matching compare or duplicate consumes it.
  if (op=="vdups.z.v128f16" && inst.arg_size()==3 && masks.count(arg(1)) && masks.at(arg(1)).width==2) {
    auto p = active(arg(1),2);
    auto* bits = llvm::dyn_cast<llvm::ConstantFP>(arg(0));
    check(imm(2)==1 && bits && bits->getType()->isHalfTy(), "invalid unpacked half broadcast");
    auto raw = uint32_t(bits->getValueAPF().bitcastToAPInt().getZExtValue());
    write(&inst,f16,p.count,"VDUPS_B16",{raw ? literal(raw) : 0,p.reg});
    vectors.at(&inst).part=0;
    return;
  }
  if (op=="vdups.z.v128i16" && inst.arg_size()==3 && masks.count(arg(1)) && masks.at(arg(1)).width==2) {
    auto p=active(arg(1),2);
    check(imm(2)==1,"invalid unpacked i16 broadcast");
    for (auto* user:inst.users()) {
      auto* c=llvm::dyn_cast<llvm::CallInst>(user);
      check(c && c->getCalledFunction() &&
            (c->getCalledFunction()->getName()=="llvm.hivm.vsel.v128i16" ||
             c->getCalledFunction()->getName()=="llvm.hivm.vcmp.ne.s.z.v128i16"),
            "incompatible mask for unpacked i16 broadcast");
    }
    write(&inst,s16,p.count,"VDUPS_B16",{scalar(0,s16),p.reg});
    vectors.at(&inst).part=0;
    return;
  }
  if ((op=="vsel.v128f16" || op=="vsel.v128i16") && inst.arg_size()==3 && vectors.count(arg(0)) && vectors.at(arg(0)).part==0) {
    auto x = read(arg(0),type,0), y = read(arg(1),type,0);
    check(comparisons.count(arg(2)) && y.part==0 && x.valid==y.valid, "invalid unpacked half selection");
    auto p = comparisons.at(arg(2));
    check(!wordScopes.count(arg(2)) && (((p.count==32 || p.count==64) && x.valid>=p.count) ||
          (p.count==256 && x.valid==1)),"wrong unpacked half mask");
    write(&inst,type,std::min(x.valid,p.count),"VSEL_B16",{x.reg,y.reg,p.reg});
    vectors.at(&inst).part=0;
    --predicateUses.at(arg(2));
    return;
  }
  if (op=="vcmp.ne.s.z.v128f16" || (op=="vcmp.ne.s.z.v128i16" && inst.arg_size()==3 &&
                                   masks.count(arg(2)) && masks.at(arg(2)).width==2)) {
    arity(3);
    auto x = read(arg(0),type,0), y = read(arg(1),type,0);
    auto p = active(arg(2),2);
    check(inst.getType()==pred && x.part==0 && y.part==0 && (p.count==32 || p.count==64) &&
          x.valid>=p.count && y.valid>=p.count, "invalid unpacked half comparison");
    int pd = nextPredicate(false,p.reg);
    emit(type==s16 ? "VCMP_NE_I16" : "VCMP_NE_F16",{pd,x.reg,y.reg,p.reg});
    comparisons.emplace(&inst,Predicate{p.count,pd});
    predicateUses.emplace(&inst,inst.getNumUses());
    return;
  }
  if (op == "vdup.z.v64f32" || op == "vdup.z.v64i32") {
    arity(3);
    auto ty = op == "vdup.z.v64f32" ? f32 : s32;
    auto x = read(arg(0), ty);
    auto p = active(arg(1), 2);
    check(imm(2) == 1 && x.valid >= 1, "unsupported vector duplicate mode");
    if (ty == s32 && bound(arg(0)) < UINT32_MAX) upperBounds.emplace(&inst, bound(arg(0)));
    write(&inst, ty, p.count, "VDUP_F32", {x.reg, p.reg});
    return;
  }
  if (stem == "vdups.z") {
    arity(3);
    check(imm(2) == 1, "unsupported duplicate mode");
    int sn = scalar(0, type);
    if (type == s32) {
      if (llvm::isa<llvm::ConstantInt>(arg(0))) {
        upperBounds.emplace(&inst, imm(0));
        constBroadcasts.emplace(&inst, imm(0));
      }
    }
    // scalar() checked the constant type. Treat all index bits as unsigned.
    if (type == s16) upperBounds.emplace(&inst, llvm::cast<llvm::ConstantInt>(arg(0))->getZExtValue());
    auto p = active(arg(1), width);
    write(&inst, type, p.count, width == 1 ? "VDUPS_B16" : "VDUPS", {sn, p.reg});
    return;
  }

  if ((stem == "vmadd.m" || stem == "vmula.s.m") && (type == f32 || type == f16)) {
    arity(4);
    check(inst.getType() == type, "invalid multiply-add result");
    auto acc = read(arg(0), type), x = read(arg(1), type), y = read(arg(2), type);
    auto p = active(arg(3), width);
    check(std::min({acc.valid, x.valid, y.valid}) >= p.count, "inactive multiply-add operand");
    // The destination is also the first input. A preparatory copy must
    // not kill either of the other operands, even at their last use.
    auto busy = liveRegisters();
    bool madd = stem == "vmadd.m";
    // VMADD(a,b,c) = a*b+c and VMULA(c,a,b) = c+a*b. Keep the
    // multiplicands in order. A partial mask must merge from the original
    // destination, so only rotate a fully active instruction.
    auto copyBusy = busy;
    copyBusy.set(x.reg);
    copyBusy.set(y.reg);
    // Prefer the original instruction unless explicitly requested or
    // there is no scratch register for a legal copy.
    if ((options.reuseMac || copyBusy.all()) && p.count == lanes && busy.test(acc.reg)) {
      if (madd && !busy.test(y.reg)) {
        std::swap(acc, y);
        std::swap(x, y);
        madd = false;
      } else if (!madd && !busy.test(x.reg)) {
        std::swap(acc, x);
        std::swap(x, y);
        madd = true;
      }
    }
    int dst = acc.reg;
    if (busy.test(dst)) {
      dst = freeRegister(copyBusy);
      emit("VMOV", {dst, acc.reg});
    }
    std::string opcode = madd ? "VMADD" : "VMULA";
    emit(opcode + (type == f16 ? "_F16" : "_F32"), {dst, x.reg, y.reg, p.reg});
    vectors.emplace(&inst, Vec{dst, acc.valid, false, inst.getNumUses()});
    return;
  }

  const bool integer = type == s16 || type == s32;
  if (integer && stem == "vnot.x") {
    arity(2);
    auto x = read(arg(0), type);
    auto p = active(arg(1), width);
    check(x.valid >= p.count, "inactive complement operand");
    write(&inst, type, p.count, width == 1 ? "VNOT_B16" : "VNOT_B32", {x.reg, p.reg});
    return;
  }

  static const std::map<std::string, std::string> unary = {
      {"vabs.x", "VABS"}, {"vneg.x", "VNEG"}, {"vsqrt.x", "VSQRT"}, {"vexp.x", "VEXP"}, {"vln.x", "VLN"}};
  if (unary.count(stem) && (type == f32 || type == f16 || stem == "vabs.x" || stem == "vneg.x")) {
    arity(2);
    Vec x = read(arg(0), type);
    auto p = active(arg(1), width);
    check(x.valid >= p.count, "inactive unary operand");
    std::string opcode = unary.at(stem);
    if (stem == "vneg.x")
      opcode += type == f32 ? "_F32" : type == f16 ? "_F16" : type == s16 ? "_I16" : "_I32";
    else if (type != f32)
      opcode += type == f16 ? "_F16" : type == s16 ? "_I16" : "_I32";
    write(&inst, type, p.count, opcode, {x.reg, p.reg});
    return;
  }
  static const std::map<std::string, std::string> scaled = {
      {"vmuls.s.x.v64i32", "VMULS_I32"},
      {"vmuls.s.x.v64f32", "VMULS"}, {"vadds.s.x.v64f32", "VADDS"},
      {"vadds.s.x.v128i16", "VADDS_I16"}, {"vmins.s.x.v128i16", "VMINS_I16"},
      {"vmaxs.s.x.v128i16", "VMAXS_I16"},
      {"vmins.s.x.v64f32", "VMINS_F32"}, {"vmaxs.s.x.v64f32", "VMAXS_F32"},
      {"vadds.u.x.v64i32", "VADDS_U32"}, {"vadds.s.x.v64i32", "VADDS_I32"},
      {"vmins.s.x.v64i32", "VMINS_I32"}, {"vmins.u.x.v64i32", "VMINS_U32"},
      {"vmaxs.s.x.v64i32", "VMAXS_I32"}, {"vtrc.f32.x", "VTRC"}};
  if (scaled.count(op)) {
    arity(3);
    auto x = read(arg(0), type);
    int mode = 0;
    if (stem == "vtrc") {
      check(imm(1) == 2 || imm(1) == 3, "unsupported VTRC rounding");
      mode = static_cast<int>(imm(1));
    } else mode = scalar(1, type);
    auto p = active(arg(2), width);
    if (op=="vmaxs.s.x.v64f32" || op=="vadds.u.x.v64i32")
      p.count = std::min(p.count,x.valid);
    check(x.valid >= p.count, "inactive scalar-vector operand");
    if ((op == "vadds.s.x.v64i32" || op == "vadds.u.x.v64i32") &&
        llvm::isa<llvm::ConstantInt>(arg(1)) && bound(arg(0)) <= UINT32_MAX - imm(1))
      upperBounds.emplace(&inst, bound(arg(0)) + imm(1));
    if (op == "vmins.u.x.v64i32" && llvm::isa<llvm::ConstantInt>(arg(1)))
      upperBounds.emplace(&inst, std::min(bound(arg(0)), imm(1)));
    write(&inst, type, p.count, scaled.at(op), {x.reg, mode, p.reg});
    return;
  }

  static const std::map<std::string, std::string> integerCompare = {
      {"vcmp.eq.s.z", "VCMP_EQ"}, {"vcmp.ne.s.z", "VCMP_NE"},
      {"vcmp.lt.s.z", "VCMP_LT"}, {"vcmp.le.s.z", "VCMP_LE"},
      {"vcmp.gt.s.z", "VCMP_GT"}, {"vcmp.ge.s.z", "VCMP_GE"},
      {"vcmp.eq.u.z", "VCMP_EQ"}, {"vcmp.ne.u.z", "VCMP_NE"},
      {"vcmp.lt.u.z", "VCMP_LT"}, {"vcmp.le.u.z", "VCMP_LE"},
      {"vcmp.gt.u.z", "VCMP_GT"}, {"vcmp.ge.u.z", "VCMP_GE"}};
  static const std::map<std::string, std::string> floatCompare = {
      {"vcmp.gt.s.z.v64f32", "VCMP_GT"}, {"vcmp.lt.s.z.v64f32", "VCMP_LT"},
      {"vcmp.le.s.z.v128f16", "VCMP_LE_F16"},
      {"vcmp.le.s.z.v64f32", "VCMP_LE_F32"}, {"vcmp.ge.s.z.v64f32", "VCMP_GE_F32"},
      {"vcmp.eq.s.z.v64f32", "VCMP_EQ"}, {"vcmp.ne.s.z.v64f32", "VCMP_NE_F32"}};
  const auto& compare = integer ? integerCompare : floatCompare;
  auto cmp = compare.find(integer ? stem : op);
  static const std::map<std::string, std::pair<std::string, std::string>> logic = {
      {"vand.x", {"VAND_B16", "VAND"}}, {"vor.x", {"VOR_B16", "VOR_B32"}},
      {"vxor.x", {"VXOR_B16", "VXOR_B32"}},
      {"vshr.u.x", {"VSHR_U16", "VSHR_U32"}}, {"vshr.s.x", {"VSHR_I16", "VSHR_I32"}},
      {"vshl.u.x", {"VSHL_U16", "VSHL_U32"}}, {"vshl.s.x", {"VSHL_I16", "VSHL_I32"}}};
  auto bitOp = integer ? logic.find(stem) : logic.end();
  static const std::map<std::string, std::string> binary = {
      {"vadd.s.x", "VADD"}, {"vsub.s.x", "VSUB"}, {"vmul.s.x", "VMUL"},
      {"vdiv.s.x", "VDIV"}, {"vmax.s.x", "VMAX"}, {"vmin.s.x", "VMIN"}};
  if (type == s32 && (stem == "vadd.u.x" || stem == "vsub.u.x")) {
    arity(3);
    auto x = read(arg(0),s32), y = read(arg(1),s32);
    auto p = active(arg(2),2);
    check(std::min(x.valid,y.valid) >= p.count,"inactive unsigned operand");
    if (stem == "vadd.u.x" && bound(arg(0)) <= UINT32_MAX - bound(arg(1)))
      upperBounds.emplace(&inst, bound(arg(0)) + bound(arg(1)));
    write(&inst,s32,p.count,stem == "vadd.u.x" ? "VADD" : "VSUB",{x.reg,y.reg,p.reg,4});
    return;
  }
  bool sel = stem == "vsel";
  // A B32 predicate enables the low half of each word for the FP16
  // multiply in SiLU backward. Keep the high halves inaccessible.
  if (op == "vmul.s.x.v128f16") {
    arity(3);
    auto mask = masks.find(arg(2));
    if (mask != masks.end() && mask->second.width == 2) {
      auto x = read(arg(0),f16,0), y = read(arg(1),f16,0);
      auto p = active(arg(2),2);
      check(x.part == 0 && y.part == 0 && std::min(x.valid,y.valid) >= p.count,
            "expected active low FP16 operands");
      write(&inst,f16,p.count,"VMUL",{x.reg,y.reg,p.reg,aluType});
      vectors.at(&inst).part = 0;
      return;
    }
  }
  bool expDiff = op == "vexpdif.v64f32";
  bool arithmetic = binary.count(stem) && (type == f32 || type == f16 || stem != "vdiv.s.x");
  check(sel || bitOp != logic.end() || expDiff || arithmetic || cmp != compare.end(), "unsupported " + op);
  arity(expDiff ? 4 : 3);
  if (expDiff) check(imm(3) == 0, "unsupported VEXPDIF mode");
  auto x = read(arg(0), type), y = read(arg(1), type);
  bool compareSelect = sel && comparisons.count(arg(2));
  auto p = compareSelect ? comparisons.at(arg(2)) : active(arg(2), width);
  if (sel) check(!wordScopes.count(arg(2)) && (!compareSelect || p.count==lanes ||
                 (width==2 && (p.count==1 || p.count==4 || p.count==8 || p.count==16 || p.count==32))),"incompatible comparison width");
  int valid = p.count;
  // The reduction template combines lane zero with a broadcast under PALL.
  // Track lane zero as the only defined result, even though PALL was issued.
  if (((type == f32 && (stem == "vadd.s.x" || stem == "vmax.s.x" || stem == "vmin.s.x")) ||
       (type==s32 && stem=="vmin.s.x")) && y.reduced &&
      p.count == 64 && (x.valid == 64 || x.valid == 1)) valid = 1;
  else if (sel) valid = std::min({x.valid,y.valid,p.count});
  else check(std::min(x.valid, y.valid) >= valid, "inactive binary operand "+op);
  // VSEL consumes the false arm beyond a static active prefix. These
  // lanes stay defined up to the false operand's limit, even for short VL.
  if (sel && !compareSelect && x.valid>=p.count) valid = y.valid;
  if (cmp != compare.end()) {
    check(inst.getType() == pred && ((width == 2 && (valid == 1 || valid == 4 || valid == 8 || valid == 16 || valid == 32)) || valid == lanes), "invalid comparison mask");
    int pd = nextPredicate(false,p.reg);
    auto opcode = cmp->second;
    if (integer) {
      bool uns = stem.find(".u.z") != std::string::npos;
      opcode += width == 1 ? (uns ? "_U16" : "_I16") : (uns ? "_U32" : "_I32");
    }
    emit(opcode, {pd, x.reg, y.reg, p.reg});
    comparisons.emplace(&inst, Predicate{valid, pd});
    predicateUses.emplace(&inst,inst.getNumUses());
  } else if (arithmetic) {
    if (options.foldStreams && stem == "vdiv.s.x" && type == f32 && valid == 64) {
      if (auto* dup = llvm::dyn_cast<llvm::CallInst>(arg(0))) {
        if (dup->getCalledFunction() && dup->getCalledFunction()->getName() == "llvm.hivm.vdups.z.v64f32") {
          if (auto* fp = llvm::dyn_cast<llvm::ConstantFP>(dup->getArgOperand(0))) {
            uint32_t bits = static_cast<uint32_t>(fp->getValueAPF().bitcastToAPInt().getZExtValue());
            auto it = constDivs.find({arg(1), p.reg, bits ^ 0x80000000u});
            if (it != constDivs.end()) {
              auto vit = vectors.find(it->second);
              if (vit != vectors.end() && vit->second.uses > 0) {
                ++savedDivs;
                write(&inst, type, valid, "VMULS", {vit->second.reg, literal(0xbf800000u), p.reg});
                return;
              }
            }
            write(&inst, type, valid, binary.at(stem), {x.reg, y.reg, p.reg, aluType});
            constDivs[{arg(1), p.reg, bits}] = &inst;
            return;
          }
        }
      }
    }
    if (integer) {
      uint32_t b0 = bound(arg(0)), b1 = bound(arg(1));
      if ((stem == "vadd.u.x" || stem == "vadd.s.x") && b0 <= UINT32_MAX - b1)
        upperBounds.emplace(&inst, b0 + b1);
      else if (stem == "vmin.u.x")
        upperBounds.emplace(&inst, std::min(b0, b1));
      else if (stem == "vmax.u.x" && b0 < UINT32_MAX && b1 < UINT32_MAX)
        upperBounds.emplace(&inst, std::max(b0, b1));
      else if ((stem == "vmul.u.x" || stem == "vmul.s.x") && b0 < UINT32_MAX && b1 < UINT32_MAX &&
               uint64_t(b0) * uint64_t(b1) <= UINT32_MAX)
        upperBounds.emplace(&inst, b0 * b1);
    }
    write(&inst, type, valid, binary.at(stem), {x.reg, y.reg, p.reg, aluType});
  } else {
    if (stem == "vand.x") {
      uint32_t b0 = bound(arg(0)), b1 = bound(arg(1));
      uint32_t ub = std::min(b0, b1);
      auto tighten = [&](uint32_t m, Value maskVal) {
        auto it = constBroadcasts.find(maskVal);
        if (it == constBroadcasts.end()) return;
        uint32_t bits = m;
        bits |= bits >> 1;
        bits |= bits >> 2;
        bits |= bits >> 4;
        bits |= bits >> 8;
        bits |= bits >> 16;
        ub = std::min(ub, bits & it->second);
      };
      tighten(b0, arg(1));
      tighten(b1, arg(0));
      upperBounds.emplace(&inst, ub);
    }
    std::string opcode = "VEXPDIF";
    if (sel) {
      if (integer) {
        uint32_t b0 = bound(arg(0)), b1 = bound(arg(1));
        if (b0 < UINT32_MAX && b1 < UINT32_MAX)
          upperBounds.emplace(&inst, std::max(b0, b1));
      }
      opcode = width == 1 ? "VSEL_B16" : "VSEL";
      if (compareSelect) --predicateUses.at(arg(2));
    }
    else if (bitOp != logic.end()) opcode = width == 1 ? bitOp->second.first : bitOp->second.second;
    if (options.reuseSelects && options.foldStreams && sequential && sel && !compareSelect && type==s32 &&
        valid==64 && !arg(0)->hasOneUse() && !arg(1)->hasOneUse() &&
        !inst.isConvergent() && !inst.hasOperandBundles()) {
      auto m=masks.at(arg(2));
      auto key=SelectKey{arg(0),arg(1),m.width,m.count,m.pattern};
      auto it=selected.find(key);
      if (it!=selected.end()) {
        vectors.emplace(&inst, Vec{it->second,valid,false,inst.getNumUses()});
        return;
      }
      write(&inst,type,valid,opcode,{x.reg,y.reg,p.reg});
      auto reg=vectors.at(&inst).reg;
      pinned.set(reg);
      selected.emplace(key,reg);
      return;
    }
    write(&inst, type, valid, opcode, {x.reg, y.reg, p.reg});
  }
}

bool hasStreamLoad(const llvm::Function& fn) {
  if (fn.size()!=1) return false;
  for (const auto& inst : fn.front()) {
    auto* c = llvm::dyn_cast<llvm::CallInst>(&inst);
    if (c && c->getCalledFunction() &&
        c->getCalledFunction()->getName()=="llvm.hivm.vldus.post.v64f32")
      return true;
  }
  return false;
}

}  // namespace

std::optional<StreamBody> joinStreams(const llvm::Function& first, const std::vector<VFWord>& a,
                                      const llvm::Function& second, const std::vector<VFWord>& b) {
  if (!hasStreamLoad(first) || !hasStreamLoad(second)) return {};
  auto x = readStream(first,a);
  auto y = readStream(second,b);
  // A store from one invocation must never feed the next load. Bounds for
  // the second stream were checked independently before testing adjacency.
  if (x.from+x.bytes!=y.from || x.to+x.bytes!=y.to) return {};
  x.bytes += y.bytes;
  if (x.bytes>std::max(x.from,x.to)-std::min(x.from,x.to)) return {};
  return emitStream(x);
}

std::pair<std::vector<uint8_t>, std::vector<VFWord>>
lowerVectorSSAMixed(const llvm::Function& fn, const std::vector<VFWord>& args,
                    bool separateSlots, bool multiPB, VFOptions options) {
  if (hasStreamLoad(fn)) {
    check(!separateSlots, "dynamic UB selection for post-increment streams");
    return emitStream(readStream(fn,args));
  }
  // A short body can still cross several 4 KiB displacement windows.
  // Try cursor addressing for repeated memory operations, but keep the
  // original small-function encoding if no exact instruction run folds.
  bool large=fn.size()==1 && fn.front().size()>=1024;
  unsigned transfers=0;
  if (!large && fn.size()==1) for (const auto& inst:fn.front()) {
    auto* call=llvm::dyn_cast<llvm::CallInst>(&inst);
    if (!call || !call->getCalledFunction()) continue;
    auto name=call->getCalledFunction()->getName();
    if ((name.starts_with("llvm.hivm.vldsx1.") || name.starts_with("llvm.hivm.vstsx1.")) &&
        ++transfers>=32) break;
  }
  if (options.foldStreams && options.strideFold && (large || transfers>=3)) {
    auto original=options;
    original.foldStreams=false;
    auto best=lowerVectorSSAMixed(fn,args,separateSlots,multiPB,original);
    for (bool split : {false,true}) {
      try {
        unsigned lim = std::min<unsigned>(multiPB ? 20 : 7, static_cast<unsigned>(best.second.size()));
        Selector trialSel(fn,false,separateSlots,true,lim,options);
        auto candidate=trialSel.trial(args,split);
        bool better = candidate.first.size()<best.first.size() ||
                      (trialSel.foldedDivs()>0 && candidate.first.size()<=best.first.size());
        if (better && candidate.second.size()<=best.second.size())
          best=std::move(candidate);
      } catch (const NotSequential&) {}
        catch (const std::invalid_argument&) {}
    }
    return best;
  }
  options.foldStreams=false;
  if (large || transfers>=32) {
    try {
      return Selector(fn,false,separateSlots,true,multiPB ? 20 : 7,options).run(args,true,!large);
    } catch (const NotSequential&) {
      // Noncontiguous streams continue through the ordinary selector.
    } catch (const Overflow&) {}
  }
  // Preserve legacy output whenever either PB-only addressing strategy fits.
  for (bool spill : {false, true}) {
    if (spill && multiPB) {
      // Up to three consecutive PUSH_PB operations. Keep the first word
      // for the validity mask. Limit to the 20 payload words seen on 04.
      try {
        return Selector(fn, false, separateSlots, false, 20, options).run(args);
      } catch (const Overflow&) {}
    }
    for (bool compact : {false, true}) {
      if (compact && separateSlots) continue;
      try {
        return Selector(fn, compact, separateSlots, spill, 7, options).run(args);
      } catch (const Overflow&) {
        // Restart with a fresh register allocator and parameter block.
      }
    }
  }
  if (multiPB) {
    try {
      // Prefer natural page addresses already held by caller parameters.
      return Selector(fn,false,separateSlots,true,20,options,Rebase::Page).run(args);
    } catch (const Overflow&) {
      return Selector(fn,false,separateSlots,true,20,options,Rebase::Centered).run(args);
    }
  }
  throw Overflow();
}

std::pair<std::vector<uint8_t>, std::vector<uint32_t>>
lowerVectorSSA(const llvm::Function& fn, const std::vector<uint32_t>& args) {
  auto [code, slots] = lowerVectorSSAMixed(fn, std::vector<VFWord>(args.begin(), args.end()));
  std::vector<uint32_t> words;
  for (const auto& slot : slots) words.push_back(std::get<uint32_t>(slot));
  return {std::move(code), std::move(words)};
}

namespace {

static void cleanupVFCode(std::vector<uint8_t>& code);

class CFGVectorSelector {
  const llvm::Function& fn;
  const std::vector<VFWord>& args;
  const llvm::CallInst* callSite;
  VFOptions options;
  const llvm::DataLayout& dl;
  Type f32, s32, f16, bf16, s16, s8, pred;
  struct AutoIncInfo { int ptrReg; int64_t stride32; int strideReg = -1; };
  std::unordered_map<const llvm::CallInst*, AutoIncInfo> autoIncPtr;
  struct VagMemInfo { int encodedSn; int am; };
  std::unordered_map<const llvm::CallInst*, VagMemInfo> vagMem;
  std::unordered_map<Value, int> promotedBasePtr;
  std::optional<uint32_t> scratch29Val;
  std::optional<std::pair<int, uint32_t>> scratchP7;
  std::optional<std::pair<int, uint32_t>> scratchP0;
  int allTrueB32Pred = -1;
  std::unordered_set<const llvm::Instruction*> uniqueEntryAllTrueB32;
  std::unordered_map<const llvm::Instruction*, int> scalarFPScratchReg;

  std::vector<VFWord> pbWords;
  std::unordered_map<Value, const llvm::Constant*> constArgMap;
  std::unordered_map<Value, uint32_t> staticPtrArgs;
  std::unordered_map<Value, int> argPBSlot; // 1..20
  std::unordered_map<Value, int> argPBHiSlot; // 1..20 for i64 arguments
  struct UBRange { uint32_t start, end; };
  std::vector<UBRange> bbStored;

  std::optional<uint32_t> tryStaticUBAddr(Value ptr, Value off) const {
    auto [base, delta] = decomposeConstOffset(ptr);
    auto it = staticPtrArgs.find(base);
    if (it == staticPtrArgs.end()) return std::nullopt;
    auto cOff = tryConstU32(off);
    if (!cOff) return std::nullopt;
    int64_t addr = static_cast<int64_t>(it->second) + delta + static_cast<int64_t>(*cOff);
    if (addr < 0) return std::nullopt;
    return static_cast<uint32_t>(addr);
  }

  std::vector<const llvm::BasicBlock*> rpo;
  std::unordered_map<const llvm::BasicBlock*, size_t> bbIndex;

  enum class Bank { None, Vec, Pred, Scalar };

  static bool isVecType(Type t) {
    auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(t);
    return vt && !vt->getElementType()->isIntegerTy(1);
  }
  static bool isPredType(Type t) {
    auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(t);
    return vt && vt->getElementType()->isIntegerTy(1);
  }
  static bool isScalarType(Type t) {
    return t->isIntegerTy() || t->isFloatTy() || t->isPointerTy();
  }

  Value canon(Value v) const {
    while (v) {
      if (auto it = constArgMap.find(v); it != constArgMap.end()) return it->second;
      if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(v)) {
        if ((isVecType(bc->getType()) && isVecType(bc->getOperand(0)->getType())) ||
            (isScalarType(bc->getType()) && isScalarType(bc->getOperand(0)->getType()))) {
          v = bc->getOperand(0);
          continue;
        }
      }
      if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(v)) {
        if (ze->getSrcTy()->isIntegerTy(32) && ze->getDestTy()->isIntegerTy(64)) {
          v = ze->getOperand(0);
          continue;
        }
        if (ze->getSrcTy()->isIntegerTy() && ze->getDestTy()->isIntegerTy()) {
          auto it = boundedZeroExt.find(ze->getOperand(0));
          if (it != boundedZeroExt.end() && it->second <= ze->getSrcTy()->getIntegerBitWidth()) {
            v = ze->getOperand(0);
            continue;
          }
        }
      }
      if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(v)) {
        if (tr->getSrcTy()->isIntegerTy(64) && tr->getDestTy()->isIntegerTy(32)) {
          v = tr->getOperand(0);
          continue;
        }
        if (tr->getSrcTy()->isIntegerTy() && tr->getDestTy()->isIntegerTy()) {
          auto it = boundedZeroExt.find(tr->getOperand(0));
          if (it != boundedZeroExt.end() && it->second <= tr->getDestTy()->getIntegerBitWidth()) {
            v = tr->getOperand(0);
            continue;
          }
        }
      }
      if (auto* p2i = llvm::dyn_cast<llvm::PtrToIntInst>(v)) {
        v = p2i->getOperand(0);
        continue;
      }
      if (auto* i2p = llvm::dyn_cast<llvm::IntToPtrInst>(v)) {
        v = i2p->getOperand(0);
        continue;
      }
      if (auto* ci = llvm::dyn_cast<llvm::CallInst>(v); ci && fusedPackB16.count(ci)) {
        v = ci->getArgOperand(0);
        continue;
      }
      break;
    }
    return v;
  }

  std::optional<uint32_t> tryConstU32(Value v) const {
    v = canon(v);
    if (!v) return std::nullopt;
    if (auto it = staticPtrArgs.find(v); it != staticPtrArgs.end()) return it->second;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v))
      return static_cast<uint32_t>(ci->getZExtValue());
    if (auto* cf = llvm::dyn_cast<llvm::ConstantFP>(v)) {
      if (cf->getType()->isFloatTy())
        return static_cast<uint32_t>(cf->getValueAPF().bitcastToAPInt().getZExtValue());
    }
    if (llvm::isa<llvm::ConstantPointerNull>(v)) return 0u;
    if (llvm::isa<llvm::UndefValue>(v)) return 0u;
    if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
      if (ce->getOpcode() == llvm::Instruction::IntToPtr ||
          ce->getOpcode() == llvm::Instruction::PtrToInt ||
          ce->getOpcode() == llvm::Instruction::AddrSpaceCast ||
          ce->getOpcode() == llvm::Instruction::BitCast)
        return tryConstU32(ce->getOperand(0));
      if (ce->getOpcode() == llvm::Instruction::GetElementPtr) {
        auto base = tryConstU32(ce->getOperand(0));
        if (!base) return std::nullopt;
        llvm::APInt off(64, 0);
        if (llvm::cast<llvm::GEPOperator>(ce)->accumulateConstantOffset(dl, off))
          return static_cast<uint32_t>(*base + off.getSExtValue());
      }
    }
    if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(v)) {
      auto base = tryConstU32(gep->getPointerOperand());
      if (base) {
        llvm::APInt off(64, 0);
        if (gep->accumulateConstantOffset(dl, off))
          return static_cast<uint32_t>(*base + off.getSExtValue());
      }
    }
    return std::nullopt;
  }

  int allocPBSlot(VFWord w) {
    for (size_t i = 0; i < pbWords.size(); ++i)
      if (pbWords[i] == w) return static_cast<int>(i + 1);
    check(pbWords.size() < 20, "CFG VF: PUSH_PB exceeds 20 slots");
    pbWords.push_back(w);
    return static_cast<int>(pbWords.size());
  }
  std::pair<int, int> allocPBSlotPair(VFWord w) {
    for (size_t i = 1; i + 1 < pbWords.size(); i += 2) {
      if (pbWords[i] == w && pbWords[i + 1] == w)
        return {static_cast<int>(i + 1), static_cast<int>(i + 2)};
    }
    if ((pbWords.size() % 2) == 0) {
      check(pbWords.size() < 20, "CFG VF: PUSH_PB exceeds 20 slots");
      pbWords.push_back(uint32_t(0));
    }
    check(pbWords.size() + 2 <= 20, "CFG VF: PUSH_PB exceeds 20 slots");
    int lo = static_cast<int>(pbWords.size()) + 1;
    pbWords.push_back(w);
    pbWords.push_back(w);
    return {lo, lo + 1};
  }

  struct BankRA {
    std::unordered_map<Value, int> vregOf;
    std::vector<Value> valOf;
    std::vector<int> color;
    std::vector<std::vector<uint64_t>> liveIn;
    std::vector<std::vector<uint64_t>> phiDef;
    int maxRegs = 0;
    int regBase = 0;

    int intern(Value v) {
      auto it = vregOf.find(v);
      if (it != vregOf.end()) return it->second;
      int id = static_cast<int>(valOf.size());
      vregOf[v] = id;
      valOf.push_back(v);
      return id;
    }
  };
  BankRA vecRA, predRA, scalarRA;
  std::unordered_map<Value, unsigned> boundedZeroExt;
  std::vector<int> freeScalarRegs;
  std::vector<int> freeVecRegs;
  std::unordered_map<uint32_t, int> hoistedConst;
  std::unordered_map<uint32_t, int> globalHoistedConst;
  std::unordered_set<const llvm::CallInst*> fusedPackB16;
  std::unordered_set<const llvm::CallInst*> fusedNarrowStore;
  std::unordered_set<const llvm::CallInst*> fusedNarrowPred;
  bool rematBroadcasts = false;
  bool rematReadonlyLoads = false;
  bool rematPreds = false;
  bool rematPredUsesVecScratch = false;
  bool rematScalarConstOff = false;

  static const std::map<std::string, std::string>& cfgCmpMap() {
    static const std::map<std::string, std::string> m = {
      {"vcmp.eq.s.z.v64f32", "VCMP_EQ"}, {"vcmp.ne.s.z.v64f32", "VCMP_NE_F32"},
      {"vcmp.lt.s.z.v64f32", "VCMP_LT"}, {"vcmp.le.s.z.v64f32", "VCMP_LE_F32"},
      {"vcmp.gt.s.z.v64f32", "VCMP_GT"}, {"vcmp.ge.s.z.v64f32", "VCMP_GE_F32"},
      {"vcmp.eq.s.z.v64i32", "VCMP_EQ_I32"}, {"vcmp.ne.s.z.v64i32", "VCMP_NE_I32"},
      {"vcmp.lt.s.z.v64i32", "VCMP_LT_I32"}, {"vcmp.le.s.z.v64i32", "VCMP_LE_I32"},
      {"vcmp.gt.s.z.v64i32", "VCMP_GT_I32"}, {"vcmp.ge.s.z.v64i32", "VCMP_GE_I32"},
      {"vcmp.eq.u.z.v64i32", "VCMP_EQ_U32"}, {"vcmp.ne.u.z.v64i32", "VCMP_NE_U32"},
      {"vcmp.lt.u.z.v64i32", "VCMP_LT_U32"}, {"vcmp.le.u.z.v64i32", "VCMP_LE_U32"},
      {"vcmp.gt.u.z.v64i32", "VCMP_GT_U32"}, {"vcmp.ge.u.z.v64i32", "VCMP_GE_U32"},
      {"vcmp.eq.u.z.v128i16", "VCMP_EQ_U16"}, {"vcmp.ne.u.z.v128i16", "VCMP_NE_U16"},
      {"vcmp.lt.u.z.v128i16", "VCMP_LT_U16"}, {"vcmp.le.u.z.v128i16", "VCMP_LE_U16"},
      {"vcmp.gt.u.z.v128i16", "VCMP_GT_U16"}, {"vcmp.ge.u.z.v128i16", "VCMP_GE_U16"},
      {"vcmp.eq.s.z.v128i16", "VCMP_EQ_I16"}, {"vcmp.ne.s.z.v128i16", "VCMP_NE_I16"},
      {"vcmp.lt.s.z.v128i16", "VCMP_LT_I16"}, {"vcmp.le.s.z.v128i16", "VCMP_LE_I16"},
      {"vcmp.gt.s.z.v128i16", "VCMP_GT_I16"}, {"vcmp.ge.s.z.v128i16", "VCMP_GE_I16"},
      {"vcmp.eq.u.z.v256i8", "VCMP_EQ_U8"}, {"vcmp.ne.u.z.v256i8", "VCMP_NE_U8"},
      {"vcmp.lt.u.z.v256i8", "VCMP_LT_U8"}, {"vcmp.le.u.z.v256i8", "VCMP_LE_U8"},
      {"vcmp.gt.u.z.v256i8", "VCMP_GT_U8"}, {"vcmp.ge.u.z.v256i8", "VCMP_GE_U8"},
      {"vcmp.eq.s.z.v256i8", "VCMP_EQ_I8"}, {"vcmp.ne.s.z.v256i8", "VCMP_NE_I8"},
      {"vcmp.lt.s.z.v256i8", "VCMP_LT_I8"}, {"vcmp.le.s.z.v256i8", "VCMP_LE_I8"},
      {"vcmp.gt.s.z.v256i8", "VCMP_GT_I8"}, {"vcmp.ge.s.z.v256i8", "VCMP_GE_I8"},
    };
    return m;
  }

  bool isSimpleScalar(Value sv) const {
    sv = canon(sv);
    return tryConstU32(sv).has_value() || argPBSlot.count(sv);
  }

  bool isPureRematVec(Value v) const {
    v = canon(v);
    auto* call = llvm::dyn_cast<llvm::CallInst>(v);
    if (!call || !call->getCalledFunction()) return false;
    auto name = call->getCalledFunction()->getName();
    if (!name.consume_front("llvm.hivm.")) return false;
    if (name == "vbr.v64f32" || name == "vbr.v64i32" ||
        name == "vbr.signed.v64i32" || name == "vbr.v256i8")
      return isSimpleScalar(call->getArgOperand(0));
    if (name == "vci.v64i32" || name == "vci.v64f32")
      return isSimpleScalar(call->getArgOperand(0));
    if (name == "vdups.z.v64f32" || name == "vdups.z.v64i32" ||
        name == "vdups.z.v128i16" || name == "vdups.z.v128f16" ||
        name == "vdups.z.v256i8") {
      if (!isSimpleScalar(call->getArgOperand(0))) return false;
      auto* pCall = llvm::dyn_cast<llvm::CallInst>(canon(call->getArgOperand(1)));
      return pCall && pCall->getCalledFunction() &&
             pCall->getCalledFunction()->getName().starts_with("llvm.hivm.pset.");
    }
    return false;
  }

  bool isRematPred(Value v) const {
    if (!rematPreds) return false;
    v = canon(v);
    auto* call = llvm::dyn_cast<llvm::CallInst>(v);
    if (!call || !call->getCalledFunction()) return false;
    auto name = call->getCalledFunction()->getName();
    if (!name.consume_front("llvm.hivm.")) return false;
    if (name == "pset.b32" || name == "pset.b16" || name == "pset.b8") {
      if (fusedNarrowPred.count(call)) return false;
      return tryConstU32(call->getArgOperand(0)).has_value();
    }
    if (name == "pge.b32" || name == "pge.b16" || name == "pge.b8")
      return isSimpleScalar(call->getArgOperand(0)) && isSimpleScalar(call->getArgOperand(1));
    if (cfgCmpMap().count(name.str())) {
      auto* pCall = llvm::dyn_cast<llvm::CallInst>(canon(call->getArgOperand(2)));
      bool simpleMask = pCall && pCall->getCalledFunction() &&
                        pCall->getCalledFunction()->getName().starts_with("llvm.hivm.pset.") &&
                        tryConstU32(pCall->getArgOperand(0)).has_value();
      return simpleMask && isPureRematVec(call->getArgOperand(0)) &&
             isPureRematVec(call->getArgOperand(1));
    }
    return false;
  }

  std::pair<Value, int64_t> decomposeConstOffset(Value v) const {
    int64_t totalOff = 0;
    while (true) {
      v = canon(v);
      if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(v)) {
        llvm::APInt off(64, 0);
        if (gep->accumulateConstantOffset(dl, off)) {
          totalOff += off.getSExtValue();
          v = gep->getPointerOperand();
          continue;
        }
      }
      if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
        if (ce->getOpcode() == llvm::Instruction::GetElementPtr) {
          llvm::APInt off(64, 0);
          if (llvm::cast<llvm::GEPOperator>(ce)->accumulateConstantOffset(dl, off)) {
            totalOff += off.getSExtValue();
            v = ce->getOperand(0);
            continue;
          }
        }
      }
      break;
    }
    return {v, totalOff};
  }

  bool isFoldableMemGEP(Value v, unsigned depth = 0) const {
    if (!options.foldMemOffsets || depth >= 8) return false;
    v = canon(v);
    if (tryConstU32(v).has_value()) return false;
    auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(v);
    if (!gep || gep->use_empty()) return false;
    llvm::APInt off(64, 0);
    if (!gep->accumulateConstantOffset(dl, off)) return false;
    for (const auto* u : gep->users()) {
      if (auto* call = llvm::dyn_cast<llvm::CallInst>(u)) {
        if (!call->getCalledFunction()) return false;
        auto fnName = call->getCalledFunction()->getName();
        if (!fnName.consume_front("llvm.hivm.")) return false;
        bool isLoad = fnName.starts_with("vldsx1.");
        bool isStore = fnName.starts_with("vstsx1.");
        if (!isLoad && !isStore) return false;
        unsigned ptrIdx = isLoad ? 0 : 1;
        unsigned offIdx = isLoad ? 1 : 2;
        unsigned distIdx = isLoad ? 2 : 3;
        if (call->getArgOperand(ptrIdx) != gep) return false;
        for (unsigned k = 0; k < call->arg_size(); ++k)
          if (k != ptrIdx && call->getArgOperand(k) == gep) return false;
        auto distC = tryConstU32(call->getArgOperand(distIdx));
        if (!distC || *distC == 3 || *distC == 4 || *distC == 5) return false;
        auto offC = tryConstU32(call->getArgOperand(offIdx));
        if (!offC) return false;
        auto [base, gepOff] = decomposeConstOffset(gep);
        int64_t totalOff = int64_t(*offC) + gepOff;
        if (totalOff < 0 || (totalOff % 32) != 0 || (totalOff / 32) >= 128) return false;
      } else if (llvm::isa<llvm::GetElementPtrInst>(u)) {
        if (!isFoldableMemGEP(u, depth + 1)) return false;
      } else {
        return false;
      }
    }
    return true;
  }

  bool isRematScalar(Value v) const {
    if (!rematScalarConstOff) return false;
    v = canon(v);
    if (tryConstU32(v).has_value()) return false;
    if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(v)) {
      llvm::APInt off(64, 0);
      if (gep->accumulateConstantOffset(dl, off)) return true;
    }
    return false;
  }

  bool isReadonlyPtrBase(Value ptr) const {
    ptr = canon(ptr);
    while (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(ptr))
      ptr = canon(gep->getPointerOperand());
    if (auto* ce = llvm::dyn_cast<llvm::ConstantExpr>(ptr)) {
      if (ce->getOpcode() == llvm::Instruction::GetElementPtr)
        return isReadonlyPtrBase(ce->getOperand(0));
    }
    if (auto* arg = llvm::dyn_cast<llvm::Argument>(ptr))
      return arg->onlyReadsMemory();
    return false;
  }

  bool isRematVec(Value v) const {
    if (!rematBroadcasts && !rematReadonlyLoads) return false;
    if (rematBroadcasts && isPureRematVec(v)) return true;
    auto* call = llvm::dyn_cast<llvm::CallInst>(v);
    if (!call || !call->getCalledFunction()) return false;
    auto name = call->getCalledFunction()->getName();
    if (!name.consume_front("llvm.hivm.")) return false;
    if (rematReadonlyLoads && name.starts_with("vldsx1.")) {
      Value ptr = call->getArgOperand(0);
      if (isReadonlyPtrBase(ptr) && tryConstU32(ptr).has_value() &&
          tryConstU32(call->getArgOperand(1)).has_value() &&
          tryConstU32(call->getArgOperand(2)).has_value())
        return true;
    }
    return false;
  }

  static bool isVecPromotedScalarFP(Value v) {
    auto* inst = llvm::dyn_cast<llvm::Instruction>(v);
    if (!inst || !inst->getType()->isFloatTy()) return false;
    if (auto* bin = llvm::dyn_cast<llvm::BinaryOperator>(inst)) {
      auto opc = bin->getOpcode();
      return opc == llvm::Instruction::FAdd || opc == llvm::Instruction::FSub ||
             opc == llvm::Instruction::FMul || opc == llvm::Instruction::FDiv;
    }
    if (auto* uo = llvm::dyn_cast<llvm::UnaryOperator>(inst)) {
      if (uo->getOpcode() == llvm::Instruction::FNeg)
        return isVecPromotedScalarFP(uo->getOperand(0));
    }
    return false;
  }

  Bank classifyDef(const llvm::Instruction& inst) const {
    if (inst.getType()->isVoidTy()) return Bank::None;
    Value c = canon(&inst);
    if (c != &inst) return Bank::None;
    if (isVecType(inst.getType())) return isRematVec(&inst) ? Bank::None : Bank::Vec;
    if (isVecPromotedScalarFP(&inst)) return Bank::Vec;
    if (isPredType(inst.getType())) return isRematPred(&inst) ? Bank::None : Bank::Pred;
    if (isScalarType(inst.getType())) {
      if (tryConstU32(&inst).has_value() || isRematScalar(&inst) || isFoldableMemGEP(&inst)) return Bank::None;
      return Bank::Scalar;
    }
    return Bank::None;
  }

  bool allocateBank(Bank bank, BankRA& ra) {
    ra.vregOf.clear();
    ra.valOf.clear();
    ra.color.clear();
    const size_t nBB = rpo.size();
    for (auto* bb : rpo) {
      for (const auto& inst : *bb) {
        if (classifyDef(inst) == bank) ra.intern(&inst);
      }
    }
    const int nV = static_cast<int>(ra.valOf.size());
    if (nV == 0) return true;

    auto getVReg = [&](Value v) -> int {
      v = canon(v);
      if (bank == Bank::Scalar && ((rematScalarConstOff && isRematScalar(v)) || isFoldableMemGEP(v)))
        v = decomposeConstOffset(v).first;
      auto it = ra.vregOf.find(v);
      return it == ra.vregOf.end() ? -1 : it->second;
    };
    auto getDefVReg = [&](Value v) -> int {
      auto it = ra.vregOf.find(v);
      return it == ra.vregOf.end() ? -1 : it->second;
    };

    const size_t nWords = (nV + 63) / 64;
    auto setBit = [](std::vector<uint64_t>& bs, int id) { bs[id / 64] |= (1ULL << (id % 64)); };
    auto clrBit = [](std::vector<uint64_t>& bs, int id) { bs[id / 64] &= ~(1ULL << (id % 64)); };
    auto hasBit = [](const std::vector<uint64_t>& bs, int id) { return (bs[id / 64] >> (id % 64)) & 1ULL; };

    std::vector<std::vector<uint64_t>> liveIn(nBB, std::vector<uint64_t>(nWords, 0));
    std::vector<std::vector<uint64_t>> liveOut(nBB, std::vector<uint64_t>(nWords, 0));
    std::vector<std::vector<uint64_t>> use(nBB, std::vector<uint64_t>(nWords, 0));
    std::vector<std::vector<uint64_t>> def(nBB, std::vector<uint64_t>(nWords, 0));
    std::vector<std::vector<uint64_t>> phiDef(nBB, std::vector<uint64_t>(nWords, 0));

    for (size_t bi = 0; bi < nBB; ++bi) {
      const auto* bb = rpo[bi];
      for (const auto& inst : *bb) {
        if (llvm::isa<llvm::PHINode>(inst)) {
          int d = getDefVReg(&inst);
          if (d >= 0) setBit(phiDef[bi], d);
          continue;
        }
        if (getDefVReg(&inst) < 0 && (canon(&inst) != &inst || isRematScalar(&inst) || isFoldableMemGEP(&inst))) continue;
        for (const auto& op : inst.operands()) {
          int u = getVReg(op.get());
          if (u >= 0 && !hasBit(def[bi], u) && !hasBit(phiDef[bi], u)) setBit(use[bi], u);
        }
        int d = getDefVReg(&inst);
        if (d >= 0) setBit(def[bi], d);
      }
    }

    bool changed = true;
    while (changed) {
      changed = false;
      for (int bi = static_cast<int>(nBB) - 1; bi >= 0; --bi) {
        std::vector<uint64_t> out(nWords, 0);
        const auto* bb = rpo[bi];
        for (const auto* succ : llvm::successors(bb)) {
          auto sit = bbIndex.find(succ);
          if (sit == bbIndex.end()) continue;
          size_t si = sit->second;
          for (size_t w = 0; w < nWords; ++w)
            out[w] |= (liveIn[si][w] & ~phiDef[si][w]);
          for (const auto& phi : succ->phis()) {
            int idx = phi.getBasicBlockIndex(bb);
            if (idx >= 0) {
              int u = getVReg(phi.getIncomingValue(idx));
              if (u >= 0) setBit(out, u);
            }
          }
        }
        if (out != liveOut[bi]) { liveOut[bi] = out; changed = true; }
        std::vector<uint64_t> in(nWords, 0);
        for (size_t w = 0; w < nWords; ++w)
          in[w] = use[bi][w] | (out[w] & ~def[bi][w]) | phiDef[bi][w];
        if (in != liveIn[bi]) { liveIn[bi] = in; changed = true; }
      }
    }

    std::vector<std::vector<uint64_t>> adj(nV, std::vector<uint64_t>(nWords, 0));
    auto addEdge = [&](int a, int b) {
      if (a == b || a < 0 || b < 0) return;
      setBit(adj[a], b);
      setBit(adj[b], a);
    };

    for (size_t bi = 0; bi < nBB; ++bi) {
      const auto* bb = rpo[bi];
      auto live = liveOut[bi];
      for (auto it = bb->rbegin(); it != bb->rend(); ++it) {
        const auto& inst = *it;
        if (llvm::isa<llvm::PHINode>(inst)) continue;
        if (getDefVReg(&inst) < 0 && (canon(&inst) != &inst || isRematScalar(&inst) || isFoldableMemGEP(&inst))) continue;
        int d = getDefVReg(&inst);
        if (d >= 0) {
          for (size_t w = 0; w < nWords; ++w) {
            uint64_t bits = live[w];
            while (bits) {
              int v = static_cast<int>(w * 64) + __builtin_ctzll(bits);
              bits &= bits - 1;
              addEdge(d, v);
            }
          }
          clrBit(live, d);
        }
        for (const auto& op : inst.operands()) {
          int u = getVReg(op.get());
          if (u >= 0) setBit(live, u);
        }
      }
      std::vector<int> phis;
      for (const auto& phi : bb->phis()) {
        int d = getDefVReg(&phi);
        if (d >= 0) phis.push_back(d);
      }
      for (int p : phis) {
        for (size_t w = 0; w < nWords; ++w) {
          uint64_t bits = live[w];
          while (bits) {
            int v = static_cast<int>(w * 64) + __builtin_ctzll(bits);
            bits &= bits - 1;
            addEdge(p, v);
          }
        }
        for (int q : phis) addEdge(p, q);
      }
    }
    ra.liveIn = std::move(liveIn);
    ra.phiDef = std::move(phiDef);

    // For hardware VLOOPV2 loops, backedge PHI copies execute even on the final
    // iteration. Ensure each loop header PHI interferes with every value live-in
    // to the loop exit (except its own backedge incoming value, which may coalesce
    // with the PHI to make the backedge copy a no-op).
    if (options.optVfCfg) {
      auto addLoopExitInterf = [&](const llvm::BasicBlock* hdr,
                                   const llvm::BasicBlock* latch,
                                   const llvm::BasicBlock* exitBB) {
        auto eit = bbIndex.find(exitBB);
        if (eit == bbIndex.end()) return;
        size_t ei = eit->second;
        for (const auto& phi : hdr->phis()) {
          int p = getVReg(&phi);
          if (p < 0) continue;
          int bIdx = phi.getBasicBlockIndex(latch);
          int incV = (bIdx >= 0) ? getVReg(phi.getIncomingValue(bIdx)) : -1;
          for (size_t w = 0; w < nWords; ++w) {
            uint64_t bits = ra.liveIn[ei][w] & ~ra.phiDef[ei][w];
            while (bits) {
              int v = static_cast<int>(w * 64) + __builtin_ctzll(bits);
              bits &= bits - 1;
              if (v != p && v != incV) addEdge(p, v);
            }
          }
          for (const auto& ephi : exitBB->phis()) {
            int lIdx = ephi.getBasicBlockIndex(latch);
            if (lIdx < 0) continue;
            int v = getVReg(ephi.getIncomingValue(lIdx));
            if (v >= 0 && v != p && v != incV) addEdge(p, v);
          }
        }
      };
      for (size_t bi = 0; bi < rpo.size(); ++bi) {
        if (auto sl = matchSimpleLoop(rpo[bi]))
          addLoopExitInterf(rpo[bi], rpo[bi], sl->exitBB);
        if (auto ol = matchOuterLoop(rpo[bi], bi))
          addLoopExitInterf(rpo[bi], ol->latch, ol->exitBB);
      }
    }

    std::vector<std::vector<int>> hints(nV);
    for (auto* bb : rpo) {
      for (const auto& phi : bb->phis()) {
        int d = getVReg(&phi);
        if (d < 0) continue;
        size_t curBi = bbIndex.at(bb);
        for (int pass = 0; pass < 2; ++pass) {
          for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
            auto bit = bbIndex.find(phi.getIncomingBlock(i));
            bool isBack = (bit != bbIndex.end() && bit->second >= curBi);
            if ((pass == 0) != isBack) continue;
            int u = getVReg(phi.getIncomingValue(i));
            if (u >= 0 && u != d && !hasBit(adj[d], u)) {
              hints[d].push_back(u);
              hints[u].push_back(d);
            }
          }
        }
      }
      if (options.optVfCfg && bank == Bank::Vec) {
        for (const auto& inst : *bb) {
          auto* call = llvm::dyn_cast<llvm::CallInst>(&inst);
          if (!call || !call->getCalledFunction()) continue;
          auto name = call->getCalledFunction()->getName();
          if (name == "llvm.hivm.vmula.s.m.v64f32" || name == "llvm.hivm.vmadd.m.v64f32" ||
              name == "llvm.hivm.vmula.s.m.v128f16" || name == "llvm.hivm.vmadd.m.v128f16" ||
              name == "llvm.hivm.chistv2.v300.v256u8" || name == "llvm.hivm.chistv2.v300.v256s8" ||
              name == "llvm.hivm.vbr.v64f32" || name == "llvm.hivm.vdups.z.v64f32") {
            int d = getVReg(&inst);
            int u = getVReg(call->getArgOperand(0));
            if (d >= 0 && u >= 0 && u != d && !hasBit(adj[d], u)) {
              hints[d].push_back(u);
              hints[u].push_back(d);
            }
          }
        }
      }
    }

    // Conservative Briggs coalescing for loop backedge PHIs so loop-carried
    // accumulators share a physical register across iterations (eliminating
    // backedge copies and preventing false VLOOPV2 exit-clobber rejections).
    std::vector<int> uf(nV);
    for (int i = 0; i < nV; ++i) uf[i] = i;
    std::function<int(int)> findRep = [&](int x) -> int {
      while (uf[x] != x) { uf[x] = uf[uf[x]]; x = uf[x]; }
      return x;
    };
    if (options.optVfCfg && (bank == Bank::Vec || bank == Bank::Scalar)) {
      for (auto* bb : rpo) {
        size_t curBi = bbIndex.at(bb);
        for (const auto& phi : bb->phis()) {
          int d = getVReg(&phi);
          if (d < 0) continue;
          for (unsigned i = 0; i < phi.getNumIncomingValues(); ++i) {
            auto bit = bbIndex.find(phi.getIncomingBlock(i));
            if (bit == bbIndex.end() || bit->second < curBi) continue;
            int u = getVReg(phi.getIncomingValue(i));
            if (u < 0) continue;
            int rd = findRep(d), ru = findRep(u);
            if (rd == ru || hasBit(adj[rd], ru)) continue;
            int combDeg = 0;
            for (size_t w = 0; w < nWords; ++w)
              combDeg += __builtin_popcountll(adj[rd][w] | adj[ru][w]);
            if (combDeg < ra.maxRegs) {
              uf[ru] = rd;
              for (size_t w = 0; w < nWords; ++w) {
                uint64_t bits = adj[ru][w];
                while (bits) {
                  int nb = static_cast<int>(w * 64) + __builtin_ctzll(bits);
                  bits &= bits - 1;
                  clrBit(adj[nb], ru);
                  if (nb != rd) {
                    setBit(adj[nb], rd);
                    setBit(adj[rd], nb);
                  }
                }
                adj[ru][w] = 0;
              }
              hints[rd].insert(hints[rd].end(), hints[ru].begin(), hints[ru].end());
            }
          }
        }
      }
    }

    // Chaitin-Briggs simplify-select graph coloring
    std::vector<int> deg(nV, 0);
    std::vector<bool> removed(nV, false);
    int activeNodes = 0;
    for (int i = 0; i < nV; ++i) {
      if (findRep(i) != i) { removed[i] = true; continue; }
      ++activeNodes;
      for (size_t w = 0; w < nWords; ++w) deg[i] += __builtin_popcountll(adj[i][w]);
    }

    std::vector<int> stack;
    stack.reserve(activeNodes);
    for (int step = 0; step < activeNodes; ++step) {
      int pick = -1;
      for (int i = 0; i < nV; ++i) {
        if (!removed[i] && deg[i] < ra.maxRegs) { pick = i; break; }
      }
      if (pick < 0) {
        for (int i = 0; i < nV; ++i) {
          if (!removed[i] && (pick < 0 || deg[i] > deg[pick])) pick = i;
        }
      }
      removed[pick] = true;
      stack.push_back(pick);
      for (size_t w = 0; w < nWords; ++w) {
        uint64_t bits = adj[pick][w];
        while (bits) {
          int u = static_cast<int>(w * 64) + __builtin_ctzll(bits);
          bits &= bits - 1;
          if (!removed[u]) --deg[u];
        }
      }
    }

    ra.color.assign(nV, -1);
    int rrCursor = 0;
    for (int idx = static_cast<int>(stack.size()) - 1; idx >= 0; --idx) {
      int v = stack[idx];
      uint64_t used = 0;
      for (size_t w = 0; w < nWords; ++w) {
        uint64_t bits = adj[v][w];
        while (bits) {
          int u = static_cast<int>(w * 64) + __builtin_ctzll(bits);
          bits &= bits - 1;
          if (ra.color[u] >= 0) used |= (1ULL << ra.color[u]);
        }
      }
      int chosen = -1;
      for (int h : hints[v]) {
        int rh = findRep(h);
        if (ra.color[rh] >= 0 && !((used >> ra.color[rh]) & 1ULL)) {
          chosen = ra.color[rh];
          break;
        }
      }
      if (chosen < 0) {
        if (bank == Bank::Vec && options.scheduleBlocks) {
          for (int step = 0; step < ra.maxRegs; ++step) {
            int c = (rrCursor + step) % ra.maxRegs;
            if (!((used >> c) & 1ULL)) {
              chosen = c;
              rrCursor = (c + 1) % ra.maxRegs;
              break;
            }
          }
        } else {
          for (int c = 0; c < ra.maxRegs; ++c) {
            if (!((used >> c) & 1ULL)) { chosen = c; break; }
          }
        }
      }
      if (chosen < 0) return false;
      ra.color[v] = chosen;
    }
    for (int i = 0; i < nV; ++i) {
      if (ra.color[i] < 0) ra.color[i] = ra.color[findRep(i)];
    }
    return true;
  }

  std::vector<uint8_t> code;
  size_t branchEmitCount = 0;
  size_t curWord() const { return code.size() / 4; }
  void emit(const std::string& opcode, const std::vector<int64_t>& fields) {
    bool isBranch = (opcode.rfind("SJUMP", 0) == 0 || opcode.rfind("SCBZ", 0) == 0);
    if (isBranch) ++branchEmitCount;
    bool isCtrlOrBar = (opcode == "VLOOPV2" || isBranch ||
                        opcode.rfind("SMEM_BAR_", 0) == 0);
    if (isCtrlOrBar) {
      scratch29Val.reset();
      scratchP7.reset();
      scratchP0.reset();
    } else if (!opcode.empty() && opcode[0] == 'S' && !fields.empty()) {
      if (fields[0] == 29) scratch29Val.reset();
    } else if (!opcode.empty() &&
               (opcode[0] == 'P' || opcode.rfind("VCMP", 0) == 0) &&
               !fields.empty()) {
      if (fields[0] == 7) scratchP7.reset();
      if (fields[0] == 0) scratchP0.reset();
    }
    auto bytes = encode(opcode, fields);
    code.insert(code.end(), bytes.begin(), bytes.end());
  }
  void patchWord(size_t wordIdx, const std::string& opcode, const std::vector<int64_t>& fields) {
    auto bytes = encode(opcode, fields);
    std::copy_n(bytes.begin(), 4, code.begin() + 4 * wordIdx);
  }

  void loadImm(int sd, uint32_t val) {
    // SMOVI zero-extends its 16-bit immediate to 32 bits in hardware, so
    // values in [0, 0xffff] only need SMOVI; only non-zero upper 16 bits
    // (including negative 32-bit values) need a following SMOVK.
    int16_t lo = static_cast<int16_t>(val & 0xffffu);
    emit("SMOVI", {sd, static_cast<int64_t>(lo)});
    uint32_t hi = (val >> 16) & 0xffffu;
    if (hi != 0) {
      emit("SMOVK", {sd, static_cast<int64_t>(hi), 1});
    }
  }

  void emitP0(int width, uint32_t pat) {
    if (options.optVfCfg && scratchP0 &&
        scratchP0->first == width && scratchP0->second == pat) {
      return;
    }
    emit("PSET", {0, static_cast<int64_t>(pat), width});
    scratchP0 = {width, pat};
  }
  int getAllTrueB32Pred() {
    if (allTrueB32Pred >= 0) return allTrueB32Pred;
    emitP0(2, 0);
    return 0;
  }
  bool isAllTrueB32Pred(Value v) const {
    v = canon(v);
    auto* c = llvm::dyn_cast<llvm::CallInst>(v);
    if (!c || !c->getCalledFunction()) return false;
    if (c->getCalledFunction()->getName() != "llvm.hivm.pset.b32") return false;
    auto pat = tryConstU32(c->getArgOperand(0));
    return pat && *pat == 0 && !fusedNarrowPred.count(c);
  }
  int vDst(Value v) const {
    v = canon(v);
    auto it = vecRA.vregOf.find(v);
    check(it != vecRA.vregOf.end(), "CFG VF: missing vector dst register");
    return vecRA.color[it->second];
  }
  void emitPureRematVec(int reg, Value v) {
    v = canon(v);
    auto* call = llvm::cast<llvm::CallInst>(v);
    auto name = call->getCalledFunction()->getName();
    name.consume_front("llvm.hivm.");
    int sn = sSrc(call->getArgOperand(0), 28);
    if (name == "vci.v64i32" || name == "vci.v64f32") {
      emit(name == "vci.v64f32" ? "VCI_F32" : "VCI_I32", {reg, sn, 0});
    } else if (name.starts_with("vbr.")) {
      emit("VBR", {reg, sn, name == "vbr.v256i8" ? 0 : 2});
    } else {
      auto* pCall = llvm::cast<llvm::CallInst>(canon(call->getArgOperand(1)));
      auto pName = pCall->getCalledFunction()->getName();
      int pWidth = pName.ends_with(".b32") ? 2 : pName.ends_with(".b16") ? 1 : 0;
      uint32_t pat = *tryConstU32(pCall->getArgOperand(0));
      emitP0(pWidth, pat);
      const char* opc = name == "vdups.z.v256i8" ? "VDUPS_B8"
                      : (name == "vdups.z.v128i16" || name == "vdups.z.v128f16") ? "VDUPS_B16" : "VDUPS";
      emit(opc, {reg, sn, 0});
    }
  }

  int vSrc(Value v, int scratchIdx = 0) {
    v = canon(v);
    if (isRematVec(v)) {
      int reg = 30 + scratchIdx;
      auto* call = llvm::cast<llvm::CallInst>(v);
      auto name = call->getCalledFunction()->getName();
      name.consume_front("llvm.hivm.");
      if (name.starts_with("vldsx1.")) {
        uint32_t dist = *tryConstU32(call->getArgOperand(2));
        auto [base, imm32] = resolveMemAddr(call->getArgOperand(0), call->getArgOperand(1), 29,
                                            dist != 3 && dist != 4 && dist != 5);
        emit("VLDI", {reg, base, imm32, static_cast<int64_t>(dist), 0});
        return reg;
      }
      emitPureRematVec(reg, v);
      return reg;
    }
    auto it = vecRA.vregOf.find(v);
    check(it != vecRA.vregOf.end(), "CFG VF: missing vector register");
    return vecRA.color[it->second];
  }
  int vReg(Value v) { return vSrc(v, 0); }
  int pDst(Value v) const {
    v = canon(v);
    auto it = predRA.vregOf.find(v);
    check(it != predRA.vregOf.end(), "CFG VF: missing predicate dst register");
    return predRA.regBase + predRA.color[it->second];
  }
  void rematPredInto(int dstP, Value v) {
    v = canon(v);
    auto* call = llvm::cast<llvm::CallInst>(v);
    auto name = call->getCalledFunction()->getName();
    name.consume_front("llvm.hivm.");
    if (name == "pset.b32" || name == "pset.b16" || name == "pset.b8") {
      int width = name == "pset.b32" ? 2 : name == "pset.b16" ? 1 : 0;
      uint32_t pat = *tryConstU32(call->getArgOperand(0));
      if (options.optVfCfg && dstP == 7 && scratchP7 &&
          scratchP7->first == width && scratchP7->second == pat) {
        return;
      }
      emit("PSET", {dstP, static_cast<int64_t>(pat), width});
      if (dstP == 7) scratchP7 = {width, pat};
      return;
    }
    if (name == "pge.b32" || name == "pge.b16" || name == "pge.b8") {
      int width = name == "pge.b32" ? 2 : name == "pge.b16" ? 1 : 0;
      auto a0 = tryConstU32(call->getArgOperand(0)), a1 = tryConstU32(call->getArgOperand(1));
      if (a0 && a1 && *a0 == 0 && *a1 == 0) {
        emit("PSET", {dstP, 0, width});
      } else {
        int sn = sSrc(call->getArgOperand(0), 28);
        int sm = sSrc(call->getArgOperand(1), 29);
        emit("SSUB_B32", {30, sm, sn});
        emit("PLT", {dstP, 64 + 2 * 30, width});
      }
      return;
    }
    auto it = cfgCmpMap().find(name.str());
    check(it != cfgCmpMap().end(), "CFG VF: unexpected remat predicate");
    emitPureRematVec(30, call->getArgOperand(0));
    emitPureRematVec(31, call->getArgOperand(1));
    auto* pCall = llvm::cast<llvm::CallInst>(canon(call->getArgOperand(2)));
    auto pName = pCall->getCalledFunction()->getName();
    int pWidth = pName.ends_with(".b32") ? 2 : pName.ends_with(".b16") ? 1 : 0;
    uint32_t pat = *tryConstU32(pCall->getArgOperand(0));
    emitP0(pWidth, pat);
    emit(it->second, {dstP, 30, 31, 0});
  }
  int pSrc(Value v, int scratchP = 7) {
    v = canon(v);
    if (isRematPred(v)) {
      rematPredInto(scratchP, v);
      return scratchP;
    }
    auto it = predRA.vregOf.find(v);
    check(it != predRA.vregOf.end(), "CFG VF: missing predicate register");
    return predRA.regBase + predRA.color[it->second];
  }
  int pReg(Value v) { return pSrc(v, 7); }
  int sDst(Value v) const {
    v = canon(v);
    auto it = scalarRA.vregOf.find(v);
    check(it != scalarRA.vregOf.end(), "CFG VF: missing scalar dst register");
    return scalarRA.color[it->second];
  }
  void emitAddConst(int dstSD, int baseSN, int64_t off) {
    if (off == 0) {
      if (baseSN != 64 + 2 * dstSD) emit("SMOV", {dstSD, baseSN, 1});
    } else if (off > 0 && off < 256) {
      emit("SADDI_B32", {dstSD, baseSN, off});
    } else if (off < 0 && -off < 256) {
      emit("SSUBI_B32", {dstSD, baseSN, -off});
    } else {
      uint32_t uoff = static_cast<uint32_t>(off);
      if (auto hit = hoistedConst.find(uoff); hit != hoistedConst.end()) {
        emit("SADD_B32", {dstSD, baseSN, 64 + 2 * hit->second});
      } else {
        int immSD = (dstSD == 30) ? 31 : 30;
        loadImm(immSD, uoff);
        emit("SADD_B32", {dstSD, baseSN, 64 + 2 * immSD});
      }
    }
  }
  int sSrc(Value v, int scratchSD = 28) {
    v = canon(v);
    if (auto c = tryConstU32(v)) {
      if (auto hit = hoistedConst.find(*c); hit != hoistedConst.end())
        return 64 + 2 * hit->second;
      loadImm(scratchSD, *c);
      return 64 + 2 * scratchSD;
    }
    if (rematScalarConstOff && isRematScalar(v)) {
      auto [base, off] = decomposeConstOffset(v);
      int baseSN = sSrc(base, scratchSD);
      emitAddConst(scratchSD, baseSN, off);
      return 64 + 2 * scratchSD;
    }
    if (auto it = argPBSlot.find(v); it != argPBSlot.end()) return 2 * it->second;
    auto it = scalarRA.vregOf.find(v);
    check(it != scalarRA.vregOf.end(), "CFG VF: missing scalar src register");
    return 64 + 2 * scalarRA.color[it->second];
  }
  int sSrcHi(Value v, int scratchSD = 30) {
    if (!v) { loadImm(scratchSD, 0); return 64 + 2 * scratchSD; }
    if (auto it = constArgMap.find(v); it != constArgMap.end()) v = it->second;
    if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      uint32_t hi = static_cast<uint32_t>(ci->getZExtValue() >> 32);
      if (auto hit = hoistedConst.find(hi); hit != hoistedConst.end())
        return 64 + 2 * hit->second;
      loadImm(scratchSD, hi);
      return 64 + 2 * scratchSD;
    }
    if (llvm::isa<llvm::ZExtInst>(v)) {
      loadImm(scratchSD, 0);
      return 64 + 2 * scratchSD;
    }
    if (auto it = argPBHiSlot.find(v); it != argPBHiSlot.end()) return 2 * it->second;
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(v)) {
      int sc = sSrc(sel->getCondition(), 31);
      int fHi = sSrcHi(sel->getFalseValue(), scratchSD);
      if (fHi != 64 + 2 * scratchSD) emit("SMOV", {scratchSD, fHi, 1});
      size_t brPos = curWord();
      emit("SCBZI_U32_EQ", {sc, 0});
      int tHi = sSrcHi(sel->getTrueValue(), scratchSD);
      if (tHi != 64 + 2 * scratchSD) emit("SMOV", {scratchSD, tHi, 1});
      patchWord(brPos, "SCBZI_U32_EQ", {sc, static_cast<int64_t>(curWord() - brPos)});
      return 64 + 2 * scratchSD;
    }
    loadImm(scratchSD, 0);
    return 64 + 2 * scratchSD;
  }
  int memBase(Value ptr, int scratchSD = 29) {
    ptr = canon(ptr);
    if (auto c = tryConstU32(ptr)) {
      if (auto hit = hoistedConst.find(*c); hit != hoistedConst.end())
        return 32 + hit->second;
      loadImm(scratchSD, *c);
      return 32 + scratchSD;
    }
    if (rematScalarConstOff && isRematScalar(ptr)) {
      auto [base, off] = decomposeConstOffset(ptr);
      int baseReg = memBase(base, scratchSD);
      if (off == 0) return baseReg;
      int baseSN = baseReg < 32 ? 2 * baseReg : 64 + 2 * (baseReg - 32);
      emitAddConst(scratchSD, baseSN, off);
      return 32 + scratchSD;
    }
    if (auto it = promotedBasePtr.find(ptr); it != promotedBasePtr.end()) return 32 + it->second;
    if (auto it = argPBSlot.find(ptr); it != argPBSlot.end()) return it->second;
    auto it = scalarRA.vregOf.find(ptr);
    check(it != scalarRA.vregOf.end(), "CFG VF: missing pointer base register");
    return 32 + scalarRA.color[it->second];
  }
  std::pair<int, int64_t> resolveMemAddr(Value ptr, Value offArg, int scratchSD = 29,
                                         bool allowScaledImm = true) {
    ptr = canon(ptr);
    auto offC = tryConstU32(offArg);
    if (offC && allowScaledImm) {
      if (options.foldMemOffsets) {
        if (auto ptrC = tryConstU32(ptr)) {
          uint32_t fullAddr = *ptrC + *offC;
          if (auto hit = hoistedConst.find(fullAddr); hit != hoistedConst.end()) {
            return {32 + hit->second, 0};
          }
          if (scratchSD == 29 && scratch29Val.has_value() && fullAddr >= *scratch29Val) {
            uint32_t diff = fullAddr - *scratch29Val;
            if ((diff % 32 == 0) && (diff / 32 < 128)) {
              return {32 + 29, static_cast<int64_t>(diff / 32)};
            }
          }
          loadImm(scratchSD, fullAddr);
          if (scratchSD == 29) scratch29Val = fullAddr;
          return {32 + scratchSD, 0};
        }
        if (isFoldableMemGEP(ptr)) {
          auto [base, gepOff] = decomposeConstOffset(ptr);
          int64_t totalOff = int64_t(*offC) + gepOff;
          if (totalOff >= 0 && (totalOff % 32 == 0) && (totalOff / 32 < 128)) {
            return {memBase(base, scratchSD), totalOff / 32};
          }
        }
      }
      if (rematScalarConstOff && isRematScalar(ptr)) {
        auto [base, gepOff] = decomposeConstOffset(ptr);
        int64_t totalOff = int64_t(*offC) + gepOff;
        if (totalOff >= 0 && (totalOff % 32 == 0) && (totalOff / 32 < 128)) {
          return {memBase(base, scratchSD), totalOff / 32};
        }
      }
      if ((*offC % 32 == 0) && (*offC / 32 < 128)) {
        return {memBase(ptr, scratchSD), int64_t(*offC / 32)};
      }
    }
    if (offC && *offC == 0) {
      return {memBase(ptr, scratchSD), 0};
    }
    int base = memBase(ptr, scratchSD);
    int offSN = sSrc(offArg, 28);
    int baseSN = base < 32 ? 2 * base : 64 + 2 * (base - 32);
    emit("SADD_B32", {scratchSD, baseSN, offSN});
    return {32 + scratchSD, 0};
  }

  void emitScalarCopy(int dstSD, Value src) {
    src = canon(src);
    if (auto c = tryConstU32(src)) {
      loadImm(dstSD, *c);
      return;
    }
    int sn = sSrc(src, 31);
    if (sn == 64 + 2 * dstSD) return;
    emit("SMOV", {dstSD, sn, 1});
  }

  void emitEdgeCopies(
      const llvm::BasicBlock* from, const llvm::BasicBlock* to,
      const llvm::PHINode* skipPhi = nullptr,
      const std::unordered_set<const llvm::PHINode*>* skipPhis = nullptr,
      const std::unordered_map<const llvm::PHINode*, const llvm::PHINode*>* phiSrcOverride = nullptr) {
    struct VCopy { int dst; int src; };
    struct VRemat { int dst; Value src; };
    struct PCopy { int dst; int src; };
    struct PRemat { int dst; Value src; };
    struct SCopy { int dst; Value src; int srcLocal; };
    std::vector<VCopy> vcopies;
    std::vector<VRemat> vremats;
    std::vector<PCopy> pcopies;
    std::vector<PRemat> premats;
    std::vector<SCopy> scopies;

    for (const auto& phi : to->phis()) {
      if (&phi == skipPhi || (skipPhis && skipPhis->count(&phi))) continue;
      int idx = phi.getBasicBlockIndex(from);
      if (idx < 0) continue;
      Value inc = canon(phi.getIncomingValue(idx));
      if (phiSrcOverride) {
        auto oit = phiSrcOverride->find(&phi);
        if (oit != phiSrcOverride->end()) inc = canon(oit->second);
      }
      if (llvm::isa<llvm::UndefValue>(inc)) continue;
      Bank b = classifyDef(phi);
      if (b == Bank::Vec) {
        int d = vDst(&phi);
        if (isRematVec(inc)) {
          vremats.push_back({d, inc});
        } else {
          int s = vDst(inc);
          if (d != s) vcopies.push_back({d, s});
        }
      } else if (b == Bank::Pred) {
        int d = pDst(&phi);
        if (isRematPred(inc)) {
          premats.push_back({d, inc});
        } else {
          int s = pDst(inc);
          if (d != s) pcopies.push_back({d, s});
        }
      } else if (b == Bank::Scalar) {
        int d = sDst(&phi);
        int sLocal = -1;
        if (!tryConstU32(inc).has_value() && !isRematScalar(inc) && !argPBSlot.count(inc)) {
          auto it = scalarRA.vregOf.find(inc);
          if (it != scalarRA.vregOf.end()) sLocal = scalarRA.color[it->second];
        }
        if (sLocal == d) continue;
        scopies.push_back({d, inc, sLocal});
      }
    }

    while (!vcopies.empty()) {
      bool progressed = false;
      for (size_t i = 0; i < vcopies.size(); ++i) {
        bool readByOther = false;
        for (size_t j = 0; j < vcopies.size(); ++j)
          if (i != j && vcopies[j].src == vcopies[i].dst) { readByOther = true; break; }
        if (!readByOther) {
          emit("VMOV", {vcopies[i].dst, vcopies[i].src});
          vcopies.erase(vcopies.begin() + i);
          progressed = true;
          break;
        }
      }
      if (!progressed) {
        std::bitset<32> busy;
        for (auto& c : vcopies) { busy.set(c.dst); busy.set(c.src); }
        int tmp = -1;
        for (int r = 31; r >= 0; --r) if (!busy.test(r)) { tmp = r; break; }
        check(tmp >= 0, "CFG VF: no scratch vector register for PHI cycle");
        int saved = vcopies[0].src;
        emit("VMOV", {tmp, saved});
        for (auto& c : vcopies) if (c.src == saved) c.src = tmp;
      }
    }
    for (const auto& r : vremats) {
      int tmp = vSrc(r.src, 0);
      emit("VMOV", {r.dst, tmp});
    }

    while (!pcopies.empty()) {
      bool progressed = false;
      for (size_t i = 0; i < pcopies.size(); ++i) {
        bool readByOther = false;
        for (size_t j = 0; j < pcopies.size(); ++j)
          if (i != j && pcopies[j].src == pcopies[i].dst) { readByOther = true; break; }
        if (!readByOther) {
          emit("PAND", {pcopies[i].dst, pcopies[i].src, pcopies[i].src, pcopies[i].src});
          pcopies.erase(pcopies.begin() + i);
          progressed = true;
          break;
        }
      }
      if (!progressed) {
        int saved = pcopies[0].src;
        emit("PAND", {0, saved, saved, saved});
        for (auto& c : pcopies) if (c.src == saved) c.src = 0;
      }
    }
    for (const auto& r : premats) {
      rematPredInto(r.dst, r.src);
    }

    while (!scopies.empty()) {
      bool progressed = false;
      for (size_t i = 0; i < scopies.size(); ++i) {
        bool readByOther = false;
        for (size_t j = 0; j < scopies.size(); ++j)
          if (i != j && scopies[j].srcLocal == scopies[i].dst) { readByOther = true; break; }
        if (!readByOther) {
          if (scopies[i].srcLocal == 31) emit("SMOV", {scopies[i].dst, 64 + 2 * 31, 1});
          else emitScalarCopy(scopies[i].dst, scopies[i].src);
          scopies.erase(scopies.begin() + i);
          progressed = true;
          break;
        }
      }
      if (!progressed) {
        int saved = scopies[0].srcLocal;
        emit("SMOV", {31, 64 + 2 * saved, 1});
        for (auto& c : scopies) if (c.srcLocal == saved) c.srcLocal = 31;
      }
    }
  }

  bool needsEdgeCopies(const llvm::BasicBlock* from, const llvm::BasicBlock* to) const {
    for (const auto& phi : to->phis()) {
      int idx = phi.getBasicBlockIndex(from);
      if (idx < 0) continue;
      Value inc = canon(phi.getIncomingValue(idx));
      if (llvm::isa<llvm::UndefValue>(inc)) continue;
      Bank b = classifyDef(phi);
      if (b == Bank::Vec) {
        if (isRematVec(inc)) return true;
        if (vDst(&phi) != vDst(inc)) return true;
      }
      if (b == Bank::Pred) {
        if (isRematPred(inc)) return true;
        if (pDst(&phi) != pDst(inc)) return true;
      }
      if (b == Bank::Scalar) {
        int d = sDst(&phi);
        if (tryConstU32(inc).has_value() || isRematScalar(inc) || argPBSlot.count(inc)) return true;
        auto it = scalarRA.vregOf.find(inc);
        if (it == scalarRA.vregOf.end() || scalarRA.color[it->second] != d) return true;
      }
    }
    return false;
  }

  void lowerScalarInst(const llvm::Instruction& inst) {
    if (classifyDef(inst) != Bank::Scalar) return;
    int dst = sDst(&inst);

    if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&inst)) {
      Value baseVal = gep->getPointerOperand();
      auto baseConst = tryConstU32(baseVal);
      int64_t constOff = baseConst ? static_cast<int64_t>(*baseConst) : 0;
      bool hasBaseReg = !baseConst.has_value();

      struct DynTerm { Value idxV; uint64_t elemSize; };
      std::vector<DynTerm> dynTerms;
      llvm::Type* curTy = gep->getSourceElementType();
      for (unsigned i = 0; i < gep->getNumIndices(); ++i) {
        Value idxV = gep->getOperand(1 + i);
        uint64_t elemSize = (i == 0) ? dl.getTypeAllocSize(curTy) : 0;
        if (i > 0) {
          if (auto* st = llvm::dyn_cast<llvm::StructType>(curTy)) {
            unsigned field = static_cast<unsigned>(llvm::cast<llvm::ConstantInt>(idxV)->getZExtValue());
            constOff += static_cast<int64_t>(dl.getStructLayout(st)->getElementOffset(field));
            curTy = st->getElementType(field);
            continue;
          }
          curTy = llvm::GetElementPtrInst::getTypeAtIndex(curTy, const_cast<llvm::Value*>(idxV));
          elemSize = dl.getTypeAllocSize(curTy);
        }
        if (auto c = tryConstU32(idxV)) {
          constOff += static_cast<int64_t>(static_cast<int32_t>(*c)) * static_cast<int64_t>(elemSize);
        } else {
          dynTerms.push_back({idxV, elemSize});
        }
      }

      auto emitScaleTerm = [&](const DynTerm& dt) -> int {
        int sn = sSrc(dt.idxV, 28);
        if (dt.elemSize == 1) return sn;
        if (dt.elemSize && (dt.elemSize & (dt.elemSize - 1)) == 0) {
          unsigned sh = __builtin_ctzll(dt.elemSize);
          emit("SSHLI_B32", {29, sn, static_cast<int64_t>(sh)});
          return 64 + 2 * 29;
        }
        if (dt.elemSize < 256) {
          emit("SMULI_B32", {29, sn, static_cast<int64_t>(dt.elemSize)});
          return 64 + 2 * 29;
        }
        uint32_t es = static_cast<uint32_t>(dt.elemSize);
        int esSN = 64 + 2 * 30;
        if (auto hit = hoistedConst.find(es); hit != hoistedConst.end())
          esSN = 64 + 2 * hit->second;
        else
          loadImm(30, es);
        emit("SMUL_B32", {29, sn, esSN});
        return 64 + 2 * 29;
      };

      // Fast 3-operand path for the common 1-dynamic-index GEP (avoids SMOV + SADD).
      if (dynTerms.size() == 1) {
        int termSN = emitScaleTerm(dynTerms[0]);
        if (hasBaseReg) {
          int baseSN = sSrc(baseVal, 31);
          emit("SADD_B32", {dst, baseSN, termSN});
          if (constOff != 0) emitAddConst(dst, 64 + 2 * dst, constOff);
        } else if (constOff == 0) {
          if (termSN != 64 + 2 * dst) emit("SMOV", {dst, termSN, 1});
        } else {
          emitAddConst(dst, termSN, constOff);
        }
        return;
      }

      bool aliasIdx = false;
      for (const auto& dt : dynTerms) {
        Value idxV = canon(dt.idxV);
        auto it = scalarRA.vregOf.find(idxV);
        if (it != scalarRA.vregOf.end() && scalarRA.color[it->second] == dst) aliasIdx = true;
      }
      int curSD = aliasIdx ? 31 : dst;
      bool initialized = false;
      if (hasBaseReg) {
        emitScalarCopy(curSD, baseVal);
        initialized = true;
      }
      for (const auto& dt : dynTerms) {
        int termSN = emitScaleTerm(dt);
        if (!initialized) {
          emit("SMOV", {curSD, termSN, 1});
          initialized = true;
        } else {
          emit("SADD_B32", {curSD, 64 + 2 * curSD, termSN});
        }
      }
      if (!initialized) {
        loadImm(curSD, static_cast<uint32_t>(constOff));
      } else if (constOff != 0) {
        emitAddConst(curSD, 64 + 2 * curSD, constOff);
      }
      if (curSD != dst) emit("SMOV", {dst, 64 + 2 * curSD, 1});
      return;
    }

    if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(&inst)) {
      int sn = sSrc(ze->getOperand(0), 28);
      unsigned bits = ze->getSrcTy()->getIntegerBitWidth();
      auto bit = boundedZeroExt.find(ze->getOperand(0));
      bool alreadyZeroExt = (bit != boundedZeroExt.end() && bit->second <= bits);
      if (bits < 32 && !alreadyZeroExt) {
        uint32_t mask = (1u << bits) - 1u;
        int maskSN = 64 + 2 * 29;
        if (auto hit = hoistedConst.find(mask); hit != hoistedConst.end())
          maskSN = 64 + 2 * hit->second;
        else
          loadImm(29, mask);
        emit("SAND_B32", {dst, sn, maskSN});
      } else if (sn != 64 + 2 * dst) {
        emit("SMOV", {dst, sn, 1});
      }
      return;
    }
    if (auto* se = llvm::dyn_cast<llvm::SExtInst>(&inst)) {
      int sn = sSrc(se->getOperand(0), 28);
      unsigned bits = se->getSrcTy()->getIntegerBitWidth();
      if (bits < 32) {
        int sh = 32 - static_cast<int>(bits);
        emit("SSHLI_B32", {dst, sn, sh});
        emit("SSHRI_I32", {dst, 64 + 2 * dst, sh});
      } else if (sn != 64 + 2 * dst) {
        emit("SMOV", {dst, sn, 1});
      }
      return;
    }
    if (auto* tr = llvm::dyn_cast<llvm::TruncInst>(&inst)) {
      int sn = sSrc(tr->getOperand(0), 28);
      unsigned bits = tr->getDestTy()->getIntegerBitWidth();
      auto bit = boundedZeroExt.find(tr->getOperand(0));
      bool alreadyFits = (bit != boundedZeroExt.end() && bit->second <= bits);
      if (bits < 32 && !alreadyFits) {
        uint32_t mask = (1u << bits) - 1u;
        int maskSN = 64 + 2 * 29;
        if (auto hit = hoistedConst.find(mask); hit != hoistedConst.end())
          maskSN = 64 + 2 * hit->second;
        else
          loadImm(29, mask);
        emit("SAND_B32", {dst, sn, maskSN});
      } else if (sn != 64 + 2 * dst) {
        emit("SMOV", {dst, sn, 1});
      }
      return;
    }
    if (auto* bin = llvm::dyn_cast<llvm::BinaryOperator>(&inst)) {
      auto opc = bin->getOpcode();
      auto c0 = tryConstU32(bin->getOperand(0));
      auto c1 = tryConstU32(bin->getOperand(1));
      if (opc == llvm::Instruction::Add) {
        if (c1 && *c1 < 256) {
          int sn = sSrc(bin->getOperand(0), 28);
          if (*c1 == 0) { if (sn != 64 + 2 * dst) emit("SMOV", {dst, sn, 1}); }
          else emit("SADDI_B32", {dst, sn, static_cast<int64_t>(*c1)});
        } else if (c0 && *c0 < 256) {
          int sn = sSrc(bin->getOperand(1), 28);
          if (*c0 == 0) { if (sn != 64 + 2 * dst) emit("SMOV", {dst, sn, 1}); }
          else emit("SADDI_B32", {dst, sn, static_cast<int64_t>(*c0)});
        } else {
          int sn = sSrc(bin->getOperand(0), 28);
          emit("SADD_B32", {dst, sn, sSrc(bin->getOperand(1), 29)});
        }
      } else if (opc == llvm::Instruction::Sub) {
        int sn = sSrc(bin->getOperand(0), 28);
        if (c1 && *c1 < 256) {
          if (*c1 == 0) { if (sn != 64 + 2 * dst) emit("SMOV", {dst, sn, 1}); }
          else emit("SSUBI_B32", {dst, sn, static_cast<int64_t>(*c1)});
        } else {
          emit("SSUB_B32", {dst, sn, sSrc(bin->getOperand(1), 29)});
        }
      } else if (opc == llvm::Instruction::Mul) {
        auto emitMulConst = [&](Value varOp, uint32_t k) {
          if (k == 0) {
            loadImm(dst, 0);
          } else {
            int sn = sSrc(varOp, 28);
            if (k == 1) {
              if (sn != 64 + 2 * dst) emit("SMOV", {dst, sn, 1});
            } else if ((k & (k - 1)) == 0) {
              emit("SSHLI_B32", {dst, sn, static_cast<int64_t>(__builtin_ctz(k))});
            } else {
              emit("SMULI_B32", {dst, sn, static_cast<int64_t>(k)});
            }
          }
        };
        if (c1 && (*c1 < 256 || (*c1 != 0 && (*c1 & (*c1 - 1)) == 0))) {
          emitMulConst(bin->getOperand(0), *c1);
        } else if (c0 && (*c0 < 256 || (*c0 != 0 && (*c0 & (*c0 - 1)) == 0))) {
          emitMulConst(bin->getOperand(1), *c0);
        } else {
          int sn = sSrc(bin->getOperand(0), 28);
          emit("SMUL_B32", {dst, sn, sSrc(bin->getOperand(1), 29)});
        }
      } else if (opc == llvm::Instruction::Shl) {
        int sn = sSrc(bin->getOperand(0), 28);
        if (c1 && *c1 < 32) emit("SSHLI_B32", {dst, sn, static_cast<int64_t>(*c1)});
        else emit("SSHL_B32", {dst, sn, sSrc(bin->getOperand(1), 29)});
      } else if (opc == llvm::Instruction::LShr) {
        int sn = sSrc(bin->getOperand(0), 28);
        if (bin->getType()->isIntegerTy(64) &&
            !llvm::isa<llvm::ZExtInst>(bin->getOperand(0))) {
          int hiSN = sSrcHi(bin->getOperand(0), 30);
          if (c1) {
            uint32_t s = *c1 & 63u;
            if (s == 0) {
              if (sn != 64 + 2 * dst) emit("SMOV", {dst, sn, 1});
            } else if (s == 32) {
              emit("SMOV", {dst, hiSN, 1});
            } else if (s > 32) {
              emit("SSHRI_U32", {dst, hiSN, static_cast<int64_t>(s - 32)});
            } else {
              emit("SSHRI_U32", {31, sn, static_cast<int64_t>(s)});
              emit("SSHLI_B32", {30, hiSN, static_cast<int64_t>(32 - s)});
              emit("SOR_B32", {dst, 64 + 2 * 31, 64 + 2 * 30});
            }
          } else {
            int shSN = sSrc(bin->getOperand(1), 29);
            loadImm(31, 32);
            emit("SCMP_U32_GE", {31, shSN, 64 + 2 * 31});
            size_t brLt32 = curWord();
            emit("SCBZI_U32_EQ", {64 + 2 * 31, 0});
            // sh >= 32: res_lo = hi >> (sh - 32)
            emit("SSUBI_B32", {31, shSN, 32});
            emit("SSHR_U32", {dst, hiSN, 64 + 2 * 31});
            size_t brDone1 = curWord();
            emit("SJUMPI", {0});
            // sh < 32
            patchWord(brLt32, "SCBZI_U32_EQ", {64 + 2 * 31, static_cast<int64_t>(curWord() - brLt32)});
            size_t brShZero = curWord();
            emit("SCBZI_U32_EQ", {shSN, 0});
            // 0 < sh < 32: res_lo = (lo >> sh) | (hi << (32 - sh))
            emit("SSHR_U32", {31, sn, shSN});
            loadImm(28, 32);
            emit("SSUB_B32", {28, 64 + 2 * 28, shSN});
            emit("SSHL_B32", {30, hiSN, 64 + 2 * 28});
            emit("SOR_B32", {dst, 64 + 2 * 31, 64 + 2 * 30});
            size_t brDone2 = curWord();
            emit("SJUMPI", {0});
            // sh == 0: res_lo = lo
            patchWord(brShZero, "SCBZI_U32_EQ", {shSN, static_cast<int64_t>(curWord() - brShZero)});
            if (sn != 64 + 2 * dst) emit("SMOV", {dst, sn, 1});
            patchWord(brDone1, "SJUMPI", {static_cast<int64_t>(curWord() - brDone1)});
            patchWord(brDone2, "SJUMPI", {static_cast<int64_t>(curWord() - brDone2)});
          }
        } else if (c1 && *c1 < 32) {
          emit("SSHRI_U32", {dst, sn, static_cast<int64_t>(*c1)});
        } else {
          emit("SSHR_U32", {dst, sn, sSrc(bin->getOperand(1), 29)});
        }
      } else if (opc == llvm::Instruction::AShr) {
        int sn = sSrc(bin->getOperand(0), 28);
        if (c1 && *c1 < 32) emit("SSHRI_I32", {dst, sn, static_cast<int64_t>(*c1)});
        else emit("SSHR_I32", {dst, sn, sSrc(bin->getOperand(1), 29)});
      } else if (opc == llvm::Instruction::And) {
        int sn = sSrc(bin->getOperand(0), 28);
        emit("SAND_B32", {dst, sn, sSrc(bin->getOperand(1), 29)});
      } else if (opc == llvm::Instruction::Or) {
        int sn = sSrc(bin->getOperand(0), 28);
        emit("SOR_B32", {dst, sn, sSrc(bin->getOperand(1), 29)});
      } else if (opc == llvm::Instruction::Xor) {
        int sn = sSrc(bin->getOperand(0), 28);
        emit("SXOR_B32", {dst, sn, sSrc(bin->getOperand(1), 29)});
      } else {
        check(false, "CFG VF: unsupported scalar binary op");
      }
      unsigned bits = bin->getType()->getIntegerBitWidth();
      if (bits < 32 && opc != llvm::Instruction::And) {
        auto bit = boundedZeroExt.find(&inst);
        if (bit == boundedZeroExt.end() || bit->second > bits) {
          uint32_t mask = (1u << bits) - 1u;
          int maskSN = 64 + 2 * 29;
          if (auto hit = hoistedConst.find(mask); hit != hoistedConst.end())
            maskSN = 64 + 2 * hit->second;
          else
            loadImm(29, mask);
          emit("SAND_B32", {dst, 64 + 2 * dst, maskSN});
        }
      }
      return;
    }
    if (auto* cmp = llvm::dyn_cast<llvm::ICmpInst>(&inst)) {
      int sn = sSrc(cmp->getOperand(0), 28);
      int sm = sSrc(cmp->getOperand(1), 29);
      const char* opc = nullptr;
      switch (cmp->getPredicate()) {
        case llvm::CmpInst::ICMP_EQ:  opc = "SCMP_U32_EQ"; break;
        case llvm::CmpInst::ICMP_NE:  opc = "SCMP_U32_NE"; break;
        case llvm::CmpInst::ICMP_ULT: opc = "SCMP_U32_LT"; break;
        case llvm::CmpInst::ICMP_ULE: opc = "SCMP_U32_LE"; break;
        case llvm::CmpInst::ICMP_UGT: opc = "SCMP_U32_GT"; break;
        case llvm::CmpInst::ICMP_UGE: opc = "SCMP_U32_GE"; break;
        case llvm::CmpInst::ICMP_SLT: opc = "SCMP_I32_LT"; break;
        case llvm::CmpInst::ICMP_SLE: opc = "SCMP_I32_LE"; break;
        case llvm::CmpInst::ICMP_SGT: opc = "SCMP_I32_GT"; break;
        case llvm::CmpInst::ICMP_SGE: opc = "SCMP_I32_GE"; break;
        default: check(false, "CFG VF: unsupported icmp predicate");
      }
      emit(opc, {dst, sn, sm});
      return;
    }
    if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&inst)) {
      int sc = sSrc(sel->getCondition(), 28);
      if (sc == 64 + 2 * dst) {
        emit("SMOV", {31, sc, 1});
        sc = 64 + 2 * 31;
      }
      Value tv = canon(sel->getTrueValue());
      Value fv = canon(sel->getFalseValue());
      auto tvIt = scalarRA.vregOf.find(tv);
      bool dstIsTrue = (tvIt != scalarRA.vregOf.end() && scalarRA.color[tvIt->second] == dst &&
                        !tryConstU32(tv) && !argPBSlot.count(tv));
      if (dstIsTrue) {
        // dst already holds trueValue; only overwrite with falseValue when cond == 0.
        size_t brPos = curWord();
        emit("SCBZI_U32_NE", {sc, 0});
        emitScalarCopy(dst, fv);
        size_t endPos = curWord();
        patchWord(brPos, "SCBZI_U32_NE", {sc, static_cast<int64_t>(endPos - brPos)});
      } else {
        emitScalarCopy(dst, fv);
        size_t brPos = curWord();
        emit("SCBZI_U32_EQ", {sc, 0});
        emitScalarCopy(dst, tv);
        size_t endPos = curWord();
        patchWord(brPos, "SCBZI_U32_EQ", {sc, static_cast<int64_t>(endPos - brPos)});
      }
      return;
    }
    if (auto* call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
      auto iid = call->getCalledFunction() ? call->getCalledFunction()->getIntrinsicID()
                                           : llvm::Intrinsic::not_intrinsic;
      if (iid == llvm::Intrinsic::umin || iid == llvm::Intrinsic::umax ||
          iid == llvm::Intrinsic::smin || iid == llvm::Intrinsic::smax) {
        int sa = sSrc(call->getArgOperand(0), 28);
        int sb = sSrc(call->getArgOperand(1), 29);
        const char* cmpOp = iid == llvm::Intrinsic::umin ? "SCMP_U32_LT"
                          : iid == llvm::Intrinsic::umax ? "SCMP_U32_GT"
                          : iid == llvm::Intrinsic::smin ? "SCMP_I32_LT" : "SCMP_I32_GT";
        emit(cmpOp, {30, sa, sb});
        if (sa == 64 + 2 * dst) {
          size_t brPos = curWord();
          emit("SCBZI_U32_NE", {64 + 2 * 30, 0});
          if (sb != 64 + 2 * dst) emit("SMOV", {dst, sb, 1});
          patchWord(brPos, "SCBZI_U32_NE", {64 + 2 * 30, static_cast<int64_t>(curWord() - brPos)});
        } else {
          if (sb != 64 + 2 * dst) emit("SMOV", {dst, sb, 1});
          size_t brPos = curWord();
          emit("SCBZI_U32_EQ", {64 + 2 * 30, 0});
          if (sa != 64 + 2 * dst) emit("SMOV", {dst, sa, 1});
          patchWord(brPos, "SCBZI_U32_EQ", {64 + 2 * 30, static_cast<int64_t>(curWord() - brPos)});
        }
        return;
      }
      if (iid == llvm::Intrinsic::usub_sat) {
        int sa = sSrc(call->getArgOperand(0), 28);
        int sb = sSrc(call->getArgOperand(1), 29);
        emit("SCMP_U32_GT", {30, sa, sb});
        if (sa == 64 + 2 * dst || sb == 64 + 2 * dst) {
          emit("SSUB_B32", {31, sa, sb});
          emit("SMOV", {dst, 0, 1});
          size_t brPos = curWord();
          emit("SCBZI_U32_EQ", {64 + 2 * 30, 0});
          emit("SMOV", {dst, 64 + 2 * 31, 1});
          patchWord(brPos, "SCBZI_U32_EQ", {64 + 2 * 30, static_cast<int64_t>(curWord() - brPos)});
        } else {
          emit("SMOV", {dst, 0, 1});
          size_t brPos = curWord();
          emit("SCBZI_U32_EQ", {64 + 2 * 30, 0});
          emit("SSUB_B32", {dst, sa, sb});
          patchWord(brPos, "SCBZI_U32_EQ", {64 + 2 * 30, static_cast<int64_t>(curWord() - brPos)});
        }
        return;
      }
    }
    if (auto* uo = llvm::dyn_cast<llvm::UnaryOperator>(&inst)) {
      if (uo->getOpcode() == llvm::Instruction::FNeg && uo->getType()->isFloatTy()) {
        int sn = sSrc(uo->getOperand(0), 28);
        loadImm(29, 0x80000000u);
        emit("SXOR_B32", {dst, sn, 64 + 2 * 29});
        return;
      }
    }
    check(false, "CFG VF: unsupported scalar instruction " + std::string(inst.getOpcodeName()));
  }

  int loadU32Src(uint32_t val, int scratchSD) {
    if (auto hit = hoistedConst.find(val); hit != hoistedConst.end())
      return 64 + 2 * hit->second;
    loadImm(scratchSD, val);
    return 64 + 2 * scratchSD;
  }

  void lowerScalarFP(const llvm::Instruction& inst) {
    int vd = vDst(&inst);
    int pg = getAllTrueB32Pred();
    if (auto* uo = llvm::dyn_cast<llvm::UnaryOperator>(&inst)) {
      check(uo->getOpcode() == llvm::Instruction::FNeg && uo->getType()->isFloatTy(),
            "CFG VF: unsupported scalar FP unary op");
      emit("VNEG_F32", {vd, vReg(uo->getOperand(0)), pg});
      return;
    }
    auto* bin = llvm::dyn_cast<llvm::BinaryOperator>(&inst);
    check(bin && bin->getType()->isFloatTy(), "CFG VF: unsupported scalar FP op");
    Value a = canon(bin->getOperand(0)), b = canon(bin->getOperand(1));
    bool aVec = vecRA.vregOf.count(a) > 0;
    bool bVec = vecRA.vregOf.count(b) > 0;
    auto opc = bin->getOpcode();
    // Fold fsub(a, constFP) -> VADDS(a, -constFP), avoiding VBR + scratch reg.
    if (opc == llvm::Instruction::FSub && !bVec) {
      if (auto cb = tryConstU32(b)) {
        uint32_t negBits = *cb ^ 0x80000000u;
        if (aVec) {
          emit("VADDS", {vd, vReg(a), loadU32Src(negBits, 28), pg});
        } else {
          emit("VBR", {vd, sSrc(a, 28), 2});
          emit("VADDS", {vd, vd, loadU32Src(negBits, 29), pg});
        }
        return;
      }
    }
    if ((opc == llvm::Instruction::FAdd || opc == llvm::Instruction::FMul) && (!aVec || !bVec)) {
      const char* sop = (opc == llvm::Instruction::FAdd) ? "VADDS" : "VMULS";
      if (aVec && !bVec) {
        emit(sop, {vd, vReg(a), sSrc(b, 28), pg});
      } else if (!aVec && bVec) {
        emit(sop, {vd, vReg(b), sSrc(a, 28), pg});
      } else {
        emit("VBR", {vd, sSrc(a, 28), 2});
        emit(sop, {vd, vd, sSrc(b, 29), pg});
      }
      return;
    }
    const char* vop = opc == llvm::Instruction::FAdd ? "VADD"
                    : opc == llvm::Instruction::FSub ? "VSUB"
                    : opc == llvm::Instruction::FMul ? "VMUL" : "VDIV";
    if (aVec && bVec) {
      emit(vop, {vd, vReg(a), vReg(b), pg, 7});
      return;
    }
    if (aVec && !bVec) {
      int va = vReg(a);
      int vb = (vd != va) ? vd : scalarFPScratchReg.at(&inst);
      emit("VBR", {vb, sSrc(b, 28), 2});
      emit(vop, {vd, va, vb, pg, 7});
      return;
    }
    if (!aVec && bVec) {
      int vb = vReg(b);
      int va = (vd != vb) ? vd : scalarFPScratchReg.at(&inst);
      emit("VBR", {va, sSrc(a, 28), 2});
      emit(vop, {vd, va, vb, pg, 7});
      return;
    }
    // Both operands are scalar (non-const FSub or FDiv): reuse vd for a, 1 dead/scratch reg for b.
    int vtmp = scalarFPScratchReg.at(&inst);
    emit("VBR", {vd, sSrc(a, 28), 2});
    emit("VBR", {vtmp, sSrc(b, 29), 2});
    emit(vop, {vd, vd, vtmp, pg, 7});
  }

  void lowerVectorSelect(const llvm::SelectInst& sel) {
    check(sel.getCondition()->getType()->isIntegerTy(1),
          "CFG VF: vector select requires scalar i1 condition");
    int dst = vDst(&sel);
    int sc = sSrc(sel.getCondition(), 28);
    int vt = vReg(sel.getTrueValue());
    int vf = vReg(sel.getFalseValue());
    if (vt == vf) {
      if (dst != vt) emit("VMOV", {dst, vt});
      return;
    }
    int vTmp = (dst != vt && dst != vf) ? dst
             : (!freeVecRegs.empty() ? freeVecRegs[0] : -1);
    if (vTmp >= 0 && options.optVfCfg) {
      int pg = getAllTrueB32Pred();
      emit("VDUPS", {vTmp, sc, pg});
      emit("VCMPS_NE_I32", {0, vTmp, 0, pg});
      scratchP0.reset();
      emit("VSEL", {dst, vt, vf, 0});
      return;
    }
    if (dst == vt) {
      size_t brPos = curWord();
      emit("SCBZI_U32_NE", {sc, 0});
      if (dst != vf) emit("VMOV", {dst, vf});
      patchWord(brPos, "SCBZI_U32_NE", {sc, static_cast<int64_t>(curWord() - brPos)});
    } else {
      if (dst != vf) emit("VMOV", {dst, vf});
      size_t brPos = curWord();
      emit("SCBZI_U32_EQ", {sc, 0});
      if (dst != vt) emit("VMOV", {dst, vt});
      patchWord(brPos, "SCBZI_U32_EQ", {sc, static_cast<int64_t>(curWord() - brPos)});
    }
  }

  void lowerCall(const llvm::CallInst& inst) {
    auto* callee = inst.getCalledFunction();
    check(callee != nullptr, "CFG VF: indirect call");
    auto iid = callee->getIntrinsicID();
    if (iid == llvm::Intrinsic::lifetime_start || iid == llvm::Intrinsic::lifetime_end ||
        iid == llvm::Intrinsic::assume || iid == llvm::Intrinsic::experimental_noalias_scope_decl ||
        iid == llvm::Intrinsic::dbg_value || iid == llvm::Intrinsic::dbg_declare ||
        iid == llvm::Intrinsic::dbg_assign)
      return;
    if (iid == llvm::Intrinsic::umin || iid == llvm::Intrinsic::umax ||
        iid == llvm::Intrinsic::smin || iid == llvm::Intrinsic::smax ||
        iid == llvm::Intrinsic::usub_sat) {
      lowerScalarInst(inst);
      return;
    }

    auto fullName = callee->getName();
    check(fullName.consume_front("llvm.hivm."), "CFG VF: unsupported call " + callee->getName().str());
    const std::string op = fullName.str();
    auto arg = [&](unsigned i) { return inst.getArgOperand(i); };
    auto imm = [&](unsigned i) -> uint32_t {
      auto c = tryConstU32(arg(i));
      check(c.has_value(), "CFG VF: expected constant operand in " + op);
      return *c;
    };

    if (isRematVec(&inst) || isRematPred(&inst)) return;
    if (op == "mem.bar.vv.all") {
      emit("SMEM_BAR_VV_ALL", {});
      bbStored.clear();
      return;
    }

    if (op == "pset.b32" || op == "pset.b16" || op == "pset.b8") {
      int width = op == "pset.b32" ? 2 : op == "pset.b16" ? 1 : 0;
      int dstP = pDst(&inst);
      emit("PSET", {dstP, imm(0), width});
      if (fusedNarrowPred.count(&inst)) emit("PUNPACK", {dstP, dstP, 0});
      else if (uniqueEntryAllTrueB32.count(&inst)) allTrueB32Pred = dstP;
      return;
    }
    if (op == "pge.b32" || op == "pge.b16" || op == "pge.b8") {
      int width = op == "pge.b32" ? 2 : op == "pge.b16" ? 1 : 0;
      auto a0 = tryConstU32(arg(0)), a1 = tryConstU32(arg(1));
      if (a0 && a1 && *a0 == 0 && *a1 == 0) {
        emit("PSET", {pDst(&inst), 0, width});
      } else {
        int sn = sSrc(arg(0), 28);
        int sm = sSrc(arg(1), 29);
        emit("SSUB_B32", {30, sm, sn});
        emit("PLT", {pDst(&inst), 64 + 2 * 30, width});
      }
      return;
    }
    if (op == "pand.z") {
      int p0 = pSrc(arg(0), 7);
      int p1 = pSrc(arg(1), 0);
      int pm = pSrc(arg(2), (p0 == 7 || p1 == 7) ? 0 : 7);
      emit("PAND", {pDst(&inst), p0, p1, pm});
      return;
    }
    if (op == "pnot.z") {
      int p0 = pSrc(arg(0), 7);
      int pm = pSrc(arg(1), 0);
      emit("PNOT", {pDst(&inst), p0, pm});
      return;
    }

    if (fullName.starts_with("vldsx1.")) {
      uint32_t dist = imm(2);
      if (auto addr = tryStaticUBAddr(arg(0), arg(1))) {
        uint32_t end = *addr + 256u;
        for (const auto& r : bbStored) {
          if (r.start < end && *addr < r.end) {
            emit("SMEM_BAR_VST_VLD", {});
            bbStored.clear();
            break;
          }
        }
      }
      if (auto it = vagMem.find(&inst); it != vagMem.end()) {
        emit("VLD", {vReg(&inst), it->second.encodedSn, it->second.am, static_cast<int64_t>(dist)});
        return;
      }
      if (auto it = autoIncPtr.find(&inst); it != autoIncPtr.end()) {
        if (it->second.strideReg >= 0) {
          emit("VLDS", {vReg(&inst), 32 + it->second.ptrReg, 32 + it->second.strideReg, static_cast<int64_t>(dist), 1});
        } else {
          emit("VLDI", {vReg(&inst), 32 + it->second.ptrReg, it->second.stride32, static_cast<int64_t>(dist), 1});
        }
        return;
      }
      auto [base, imm32] = resolveMemAddr(arg(0), arg(1), 29, dist != 3 && dist != 4 && dist != 5);
      emit("VLDI", {vReg(&inst), base, imm32, static_cast<int64_t>(dist), 0});
      return;
    }
    if (fullName.starts_with("vstsx1.")) {
      uint32_t dist = fusedNarrowStore.count(&inst) ? 6u : imm(3);
      if (auto addr = tryStaticUBAddr(arg(1), arg(2))) {
        uint32_t end = *addr + 256u;
        for (const auto& r : bbStored) {
          if (r.start < end && *addr < r.end) {
            emit("SMEM_BAR_VST_VST", {});
            bbStored.clear();
            break;
          }
        }
        bbStored.push_back({*addr, end});
      }
      int pg;
      int v0;
      if (llvm::isa<llvm::UndefValue>(arg(5))) {
        v0 = vReg(arg(0));
        emitP0(2, 1);
        pg = 0;
      } else {
        pg = pReg(arg(5));
        v0 = vReg(arg(0));
      }
      if (auto it = vagMem.find(&inst); it != vagMem.end()) {
        emit("VST", {v0, it->second.encodedSn, it->second.am, pg, static_cast<int64_t>(dist)});
        return;
      }
      if (auto it = autoIncPtr.find(&inst); it != autoIncPtr.end()) {
        emit("VSTI", {v0, 32 + it->second.ptrReg, it->second.stride32, pg, static_cast<int64_t>(dist), 1});
        return;
      }
      auto [base, imm32] = resolveMemAddr(arg(1), arg(2), 29, dist != 3 && dist != 4 && dist != 5);
      emit("VSTI", {v0, base, imm32, pg, static_cast<int64_t>(dist), 0});
      return;
    }
    if (op == "vgather2.v300.v64f32" || op == "vgather2.v300.v64s32" ||
        op == "vgather2.v300.v64u32" || op == "vgather2.v300.v128s16") {
      bool half = op == "vgather2.v300.v128s16";
      int pg = pReg(arg(2));
      int idx = vReg(arg(1));
      int base = memBase(arg(0), 29);
      emit(half ? "VGATHER2_B16" : "VGATHER2_B32", {vDst(&inst), base, idx, pg});
      return;
    }
    if (op == "vscatter.v64f32" || op == "vscatter.v64s32" ||
        op == "vscatter.v64u32" || op == "vscatter.v128s16") {
      bool half = op == "vscatter.v128s16";
      int pg = pReg(arg(3));
      int v0 = vSrc(arg(0), 0), v2 = vSrc(arg(2), 1);
      int base = memBase(arg(1), 29);
      emit(half ? "VSCATTER_B16" : "VSCATTER_B32", {v0, base, v2, pg});
      return;
    }

    if (op == "vci.v64i32" || op == "vci.v64f32") {
      int sn = sSrc(arg(0), 28);
      emit(op == "vci.v64f32" ? "VCI_F32" : "VCI_I32", {vReg(&inst), sn, 0});
      return;
    }
    if (op == "vbr.v64f32" || op == "vbr.v64i32" || op == "vbr.signed.v64i32" || op == "vbr.v256i8") {
      if (op == "vbr.v64f32" && vecRA.vregOf.count(canon(arg(0)))) {
        int vd = vReg(&inst), vs = vReg(arg(0));
        if (vd != vs) emit("VMOV", {vd, vs});
        return;
      }
      int sn = sSrc(arg(0), 28);
      int w = op == "vbr.v256i8" ? 0 : 2;
      emit("VBR", {vReg(&inst), sn, w});
      return;
    }
    if (op == "vdups.z.v64f32" || op == "vdups.z.v64i32" || op == "vdups.z.v128i16" ||
        op == "vdups.z.v128f16" || op == "vdups.z.v256i8") {
      if (op == "vdups.z.v64f32" && vecRA.vregOf.count(canon(arg(0)))) {
        int vd = vDst(&inst), vs = vReg(arg(0));
        if (isAllTrueB32Pred(arg(1))) {
          if (vd != vs) emit("VMOV", {vd, vs});
        } else {
          int pg = pReg(arg(1));
          emit("VDUP_F32", {vd, vs, pg});
        }
        return;
      }
      int pg = pReg(arg(1));
      int sn = sSrc(arg(0), 28);
      const char* opc = op == "vdups.z.v256i8" ? "VDUPS_B8"
                      : (op == "vdups.z.v128i16" || op == "vdups.z.v128f16") ? "VDUPS_B16" : "VDUPS";
      emit(opc, {vDst(&inst), sn, pg});
      return;
    }
    if (op == "vdup.z.v64f32" || op == "vdup.z.v64i32") {
      int pg = pReg(arg(1));
      emit("VDUP_F32", {vDst(&inst), vReg(arg(0)), pg});
      return;
    }
    if (op == "vselr.v64f32" || op == "vselr.v64i32" || op == "vselr.v128i16" || op == "vselr.v256i8") {
      int a0 = vSrc(arg(0), 0), a1 = vSrc(arg(1), 1);
      const char* opc = op == "vselr.v256i8" ? "VSELR_B8"
                      : op == "vselr.v128i16" ? "VSELR_B16" : "VSELR_B32";
      emit(opc, {vDst(&inst), a0, a1});
      return;
    }
    if (op == "vpack.x.v64i32" || op == "vpack.x.v128i16") {
      if (fusedPackB16.count(&inst)) return;
      emit(op == "vpack.x.v64i32" ? "VPACK_B32" : "VPACK_B16", {vDst(&inst), vReg(arg(0)), imm(1)});
      return;
    }
    if (op == "vcvtff.f322bf16.x" || op == "vcvtff.f322f16.x" ||
        op == "vcvtff.f322f8e4m3.x" || op == "vcvtff.f322f8e5m2.x") {
      int pg = pReg(arg(1));
      const char* opc = op == "vcvtff.f322bf16.x" ? "VCVT_F32_BF16"
                      : op == "vcvtff.f322f16.x" ? "VCVT_F32_F16"
                      : op == "vcvtff.f322f8e4m3.x" ? "VCVT_F32_E4M3"
                      : "VCVT_F32_E5M2";
      emit(opc, {vDst(&inst), vReg(arg(0)), pg, imm(2), imm(3), imm(4)});
      return;
    }
    if (op == "vcvtff.bf162f32.x" || op == "vcvtff.f162f32.x" ||
        op == "vcvtff.f8e4m32f32.x" || op == "vcvtff.f8e5m22f32.x") {
      int pg = pReg(arg(1));
      const char* opc = op == "vcvtff.bf162f32.x" ? "VCVT_BF16_F32"
                      : op == "vcvtff.f162f32.x" ? "VCVT_F16_F32"
                      : op == "vcvtff.f8e4m32f32.x" ? "VCVT_E4M3_F32"
                      : "VCVT_E5M2_F32";
      emit(opc, {vDst(&inst), vReg(arg(0)), pg, imm(2)});
      return;
    }
    if (op == "chistv2.m") {
      int dst = vDst(&inst);
      int acc = vSrc(arg(0), 0);
      int data = vSrc(arg(1), 1);
      int pg = pReg(arg(2));
      uint32_t bin = imm(3);
      check(bin <= 1, "CFG VF: invalid histogram bin");
      if (dst != acc) {
        if (dst == data) {
          emit("VMOV", {30, data});
          data = 30;
        }
        emit("VMOV", {dst, acc});
      }
      emit("CHISTV2", {dst, data, pg, bin});
      return;
    }
    if (op == "vmula.s.m.v64f32" || op == "vmadd.m.v64f32" ||
        op == "vmula.s.m.v128f16" || op == "vmadd.m.v128f16") {
      int dst = vDst(&inst);
      int acc = vSrc(arg(0), 0);
      int a1 = vSrc(arg(1), 1);
      int a2 = vSrc(arg(2), 1);
      if (isRematVec(canon(arg(1))) && isRematVec(canon(arg(2)))) {
        a1 = vSrc(arg(1), 0);
        a2 = vSrc(arg(2), 1);
      } else if (isRematVec(canon(arg(0))) && isRematVec(canon(arg(2)))) {
        a1 = vSrc(arg(1), 0);
        a2 = vSrc(arg(2), 1);
      }
      int pg = pReg(arg(3));
      if (dst != acc) {
        if (dst == a1) {
          int tmp = (a2 == 30) ? 31 : 30;
          emit("VMOV", {tmp, a1});
          a1 = tmp;
        }
        if (dst == a2) {
          int tmp = (a1 == 30) ? 31 : 30;
          emit("VMOV", {tmp, a2});
          a2 = tmp;
        }
        emit("VMOV", {dst, acc});
      }
      const char* opc = op == "vmula.s.m.v64f32" ? "VMULA_F32"
                      : op == "vmadd.m.v64f32" ? "VMADD_F32"
                      : op == "vmula.s.m.v128f16" ? "VMULA_F16"
                      : "VMADD_F16";
      emit(opc, {dst, a1, a2, pg});
      return;
    }
    if (op == "vcgmax.s.x.v64f32") { int pg = pReg(arg(1)); emit("VCGMAX_F32", {vDst(&inst), vReg(arg(0)), pg}); return; }
    if (op == "vcadd.s.x.v64f32.v64f32") { int pg = pReg(arg(1)); emit("VCADD", {vDst(&inst), vReg(arg(0)), pg}); return; }
    if (op == "vcadd.s.x.v64i32.v64i32") { int pg = pReg(arg(1)); emit("VCADD_I32", {vDst(&inst), vReg(arg(0)), pg}); return; }
    if (op == "vcadd.u.x.v64i32.v64i32") { int pg = pReg(arg(1)); emit("VCADD_U32", {vDst(&inst), vReg(arg(0)), pg}); return; }
    if (op == "vcadd.s.x.v64i32.v128i16") { int pg = pReg(arg(1)); emit("VCADD_I16", {vDst(&inst), vReg(arg(0)), pg}); return; }
    if (op == "vcadd.u.x.v64i32.v128i16") { int pg = pReg(arg(1)); emit("VCADD_U16", {vDst(&inst), vReg(arg(0)), pg}); return; }
    if (op == "vcadd.s.x.v64i32.v256i8") { int pg = pReg(arg(1)); emit("VCADD_I8", {vDst(&inst), vReg(arg(0)), pg}); return; }
    if (op == "vcadd.u.x.v64i32.v256i8") { int pg = pReg(arg(1)); emit("VCADD_U8", {vDst(&inst), vReg(arg(0)), pg}); return; }
    if (op == "vcmax.s.x.v64f32") { int pg = pReg(arg(1)); emit("VCMAX", {vDst(&inst), vReg(arg(0)), pg}); return; }
    if (op == "vcmin.s.x.v64f32") { int pg = pReg(arg(1)); emit("VCMIN_F32", {vDst(&inst), vReg(arg(0)), pg}); return; }
    if (op == "vcmin.s.x.v64i32") { int pg = pReg(arg(1)); emit("VCMIN_I32", {vDst(&inst), vReg(arg(0)), pg}); return; }

    if (op == "vshrs.u.x.v64i32" || op == "vshls.u.x.v64i32" ||
        op == "vshrs.s.x.v64i32" || op == "vshls.s.x.v64i32" ||
        op == "vshrs.u.x.v256i8" || op == "vshls.u.x.v256i8" ||
        op == "vshrs.s.x.v256i8" || op == "vshls.s.x.v256i8") {
      const char* opc = op == "vshrs.u.x.v64i32" ? "VSHRI_U32"
                      : op == "vshrs.s.x.v64i32" ? "VSHRI_I32"
                      : (op == "vshls.u.x.v64i32" || op == "vshls.s.x.v64i32") ? "VSHLI_B32"
                      : op == "vshrs.u.x.v256i8" ? "VSHRI_U8"
                      : op == "vshrs.s.x.v256i8" ? "VSHRI_I8" : "VSHLI_B8";
      int pg = pReg(arg(2));
      emit(opc, {vDst(&inst), vReg(arg(0)), imm(1), pg});
      return;
    }

    static const std::map<std::string, std::string> unaryMap = {
      {"vabs.x.v64f32", "VABS"}, {"vabs.x.v64i32", "VABS_I32"},
      {"vneg.x.v64f32", "VNEG_F32"}, {"vneg.x.v64i32", "VNEG_I32"},
      {"vsqrt.x.v64f32", "VSQRT"}, {"vexp.x.v64f32", "VEXP"}, {"vln.x.v64f32", "VLN"},
    };
    if (auto it = unaryMap.find(op); it != unaryMap.end()) {
      int pg = pReg(arg(1));
      emit(it->second, {vDst(&inst), vReg(arg(0)), pg});
      return;
    }

    static const std::map<std::string, std::string> scaledMap = {
      {"vmuls.s.x.v64f32", "VMULS"}, {"vmuls.s.x.v64i32", "VMULS_I32"},
      {"vadds.s.x.v64f32", "VADDS"}, {"vadds.u.x.v64i32", "VADDS_U32"},
      {"vadds.s.x.v64i32", "VADDS_I32"}, {"vadds.s.x.v128i16", "VADDS_I16"},
      {"vmaxs.s.x.v64f32", "VMAXS_F32"}, {"vmaxs.s.x.v64i32", "VMAXS_I32"},
      {"vmins.s.x.v64f32", "VMINS_F32"}, {"vmins.s.x.v64i32", "VMINS_I32"},
      {"vmins.u.x.v64i32", "VMINS_U32"},
    };
    if (auto it = scaledMap.find(op); it != scaledMap.end()) {
      int pg = pReg(arg(2));
      if (vecRA.vregOf.count(canon(arg(1)))) {
        const char* vop = op == "vadds.s.x.v64f32" ? "VADD"
                        : op == "vmuls.s.x.v64f32" ? "VMUL"
                        : op == "vmaxs.s.x.v64f32" ? "VMAX"
                        : op == "vmins.s.x.v64f32" ? "VMIN" : nullptr;
        check(vop != nullptr, "CFG VF: unexpected vec-promoted scalar in " + op);
        emit(vop, {vDst(&inst), vReg(arg(0)), vReg(arg(1)), pg, 7});
        return;
      }
      int sn = sSrc(arg(1), 28);
      emit(it->second, {vDst(&inst), vReg(arg(0)), sn, pg});
      return;
    }

    if (op == "vsel.v64f32" || op == "vsel.v64i32" || op == "vsel.v128i16" || op == "vsel.v256i8") {
      const char* opc = op == "vsel.v128i16" ? "VSEL_B16" : op == "vsel.v256i8" ? "VSEL_B8" : "VSEL";
      int pg = pReg(arg(2));
      int a0 = vSrc(arg(0), 0), a1 = vSrc(arg(1), 1);
      emit(opc, {vDst(&inst), a0, a1, pg});
      return;
    }
    static const std::map<std::string, std::string> logicMap = {
      {"vand.x.v64i32", "VAND"}, {"vand.x.v128i16", "VAND_B16"}, {"vand.x.v256i8", "VAND_B8"},
      {"vor.x.v64i32", "VOR_B32"}, {"vor.x.v128i16", "VOR_B16"}, {"vor.x.v256i8", "VOR_B8"},
      {"vxor.x.v64i32", "VXOR_B32"}, {"vxor.x.v128i16", "VXOR_B16"}, {"vxor.x.v256i8", "VXOR_B8"},
      {"vshr.u.x.v64i32", "VSHR_U32"}, {"vshr.s.x.v64i32", "VSHR_I32"},
      {"vshl.u.x.v64i32", "VSHL_U32"}, {"vshl.s.x.v64i32", "VSHL_I32"},
      {"vshr.u.x.v128i16", "VSHR_U16"}, {"vshr.s.x.v128i16", "VSHR_I16"},
      {"vshl.u.x.v128i16", "VSHL_U16"}, {"vshl.s.x.v128i16", "VSHL_I16"},
      {"vshr.u.x.v256i8", "VSHR_U8"}, {"vshr.s.x.v256i8", "VSHR_I8"},
      {"vshl.u.x.v256i8", "VSHL_U8"}, {"vshl.s.x.v256i8", "VSHL_I8"},
    };
    if (auto it = logicMap.find(op); it != logicMap.end()) {
      int pg = pReg(arg(2));
      int a0 = vSrc(arg(0), 0), a1 = vSrc(arg(1), 1);
      emit(it->second, {vDst(&inst), a0, a1, pg});
      return;
    }

    static const std::map<std::string, std::string> scalarCmpMap = {
      {"vcmps.eq.u.z.v128i16", "VCMPS_EQ_U16"}, {"vcmps.ne.u.z.v128i16", "VCMPS_NE_U16"},
      {"vcmps.lt.u.z.v128i16", "VCMPS_LT_U16"}, {"vcmps.le.u.z.v128i16", "VCMPS_LE_U16"},
      {"vcmps.gt.u.z.v128i16", "VCMPS_GT_U16"}, {"vcmps.ge.u.z.v128i16", "VCMPS_GE_U16"},
      {"vcmps.eq.s.z.v128i16", "VCMPS_EQ_I16"}, {"vcmps.ne.s.z.v128i16", "VCMPS_NE_I16"},
      {"vcmps.lt.s.z.v128i16", "VCMPS_LT_I16"}, {"vcmps.le.s.z.v128i16", "VCMPS_LE_I16"},
      {"vcmps.gt.s.z.v128i16", "VCMPS_GT_I16"}, {"vcmps.ge.s.z.v128i16", "VCMPS_GE_I16"},
      {"vcmps.eq.s.z.v64i32", "VCMPS_EQ_I32"}, {"vcmps.ne.s.z.v64i32", "VCMPS_NE_I32"},
      {"vcmps.lt.s.z.v64i32", "VCMPS_LT_I32"}, {"vcmps.le.s.z.v64i32", "VCMPS_LE_I32"},
      {"vcmps.gt.s.z.v64i32", "VCMPS_GT_I32"}, {"vcmps.ge.s.z.v64i32", "VCMPS_GE_I32"},
      {"vcmps.eq.s.z.v64f32", "VCMPS_EQ"}, {"vcmps.ne.s.z.v64f32", "VCMPS_NE"},
      {"vcmps.lt.s.z.v64f32", "VCMPS_LT"}, {"vcmps.le.s.z.v64f32", "VCMPS_LE"},
      {"vcmps.gt.s.z.v64f32", "VCMPS_GT"}, {"vcmps.ge.s.z.v64f32", "VCMPS_GE"},
    };
    if (auto it = scalarCmpMap.find(op); it != scalarCmpMap.end()) {
      int pg = pReg(arg(2));
      if (vecRA.vregOf.count(canon(arg(1)))) {
        const char* vop = op == "vcmps.eq.s.z.v64f32" ? "VCMP_EQ"
                        : op == "vcmps.ne.s.z.v64f32" ? "VCMP_NE"
                        : op == "vcmps.lt.s.z.v64f32" ? "VCMP_LT"
                        : op == "vcmps.le.s.z.v64f32" ? "VCMP_LE"
                        : op == "vcmps.gt.s.z.v64f32" ? "VCMP_GT"
                        : op == "vcmps.ge.s.z.v64f32" ? "VCMP_GE" : nullptr;
        check(vop != nullptr, "CFG VF: unexpected vec-promoted scalar in " + op);
        emit(vop, {pDst(&inst), vReg(arg(0)), vReg(arg(1)), pg});
        return;
      }
      int sn = sSrc(arg(1), 28);
      emit(it->second, {pDst(&inst), vReg(arg(0)), sn, pg});
      return;
    }

    if (auto it = cfgCmpMap().find(op); it != cfgCmpMap().end()) {
      int pg = pReg(arg(2));
      int a0 = vSrc(arg(0), 0), a1 = vSrc(arg(1), 1);
      emit(it->second, {pDst(&inst), a0, a1, pg});
      return;
    }

    static const std::map<std::string, std::pair<std::string, int>> binMap = {
      {"vadd.s.x.v64f32", {"VADD", 7}}, {"vsub.s.x.v64f32", {"VSUB", 7}},
      {"vmul.s.x.v64f32", {"VMUL", 7}}, {"vdiv.s.x.v64f32", {"VDIV", 7}},
      {"vmax.s.x.v64f32", {"VMAX", 7}}, {"vmin.s.x.v64f32", {"VMIN", 7}},
      {"vadd.u.x.v64i32", {"VADD", 4}}, {"vsub.u.x.v64i32", {"VSUB", 4}},
      {"vadd.s.x.v64i32", {"VADD", 5}}, {"vsub.s.x.v64i32", {"VSUB", 5}},
      {"vmul.s.x.v64i32", {"VMUL", 5}}, {"vmax.s.x.v64i32", {"VMAX", 5}},
      {"vmin.s.x.v64i32", {"VMIN", 5}},
      {"vadd.u.x.v128i16", {"VADD", 2}}, {"vsub.u.x.v128i16", {"VSUB", 2}},
      {"vadd.s.x.v128i16", {"VADD", 3}}, {"vsub.s.x.v128i16", {"VSUB", 3}},
      {"vmul.s.x.v128i16", {"VMUL", 3}}, {"vmax.s.x.v128i16", {"VMAX", 3}},
      {"vmin.s.x.v128i16", {"VMIN", 3}},
    };
    if (auto it = binMap.find(op); it != binMap.end()) {
      int pg = pReg(arg(2));
      int a0 = vSrc(arg(0), 0), a1 = vSrc(arg(1), 1);
      emit(it->second.first, {vDst(&inst), a0, a1, pg, it->second.second});
      return;
    }

    check(false, "CFG VF: unsupported vector intrinsic " + op);
  }

  struct LoopInfo {
    const llvm::BasicBlock* exitBB = nullptr;
    const llvm::PHINode* iv = nullptr;
    const llvm::BinaryOperator* ivNext = nullptr;
    const llvm::ICmpInst* cmp = nullptr;
    Value tripCount = nullptr;
  };

  std::optional<LoopInfo> matchSimpleLoop(const llvm::BasicBlock* bb) const {
    auto* br = llvm::dyn_cast<llvm::BranchInst>(bb->getTerminator());
    if (!br || !br->isConditional()) return std::nullopt;
    const llvm::BasicBlock* s0 = br->getSuccessor(0);
    const llvm::BasicBlock* s1 = br->getSuccessor(1);
    if ((s0 == bb) == (s1 == bb)) return std::nullopt;
    bool backOnTrue = (s0 == bb);
    const llvm::BasicBlock* exitBB = backOnTrue ? s1 : s0;

    const llvm::BasicBlock* pre = nullptr;
    unsigned preds = 0;
    for (const auto* p : llvm::predecessors(bb)) {
      ++preds;
      if (p != bb) pre = p;
    }
    if (preds != 2 || !pre) return std::nullopt;

    auto* cmp = llvm::dyn_cast<llvm::ICmpInst>(br->getCondition());
    if (!cmp || cmp->getParent() != bb) return std::nullopt;
    auto pred = cmp->getPredicate();
    bool eqExit = (!backOnTrue && (pred == llvm::CmpInst::ICMP_EQ ||
                                   pred == llvm::CmpInst::ICMP_UGE ||
                                   pred == llvm::CmpInst::ICMP_SGE)) ||
                  (backOnTrue && (pred == llvm::CmpInst::ICMP_NE ||
                                  pred == llvm::CmpInst::ICMP_ULT ||
                                  pred == llvm::CmpInst::ICMP_SLT));
    if (!eqExit) return std::nullopt;

    auto matchIV = [&](Value lhs, Value rhs) -> std::optional<LoopInfo> {
      auto* inc = llvm::dyn_cast<llvm::BinaryOperator>(lhs);
      if (!inc || inc->getParent() != bb || inc->getOpcode() != llvm::Instruction::Add)
        return std::nullopt;
      auto* one = llvm::dyn_cast<llvm::ConstantInt>(inc->getOperand(1));
      if (!one || !one->isOne()) return std::nullopt;
      auto* phi = llvm::dyn_cast<llvm::PHINode>(inc->getOperand(0));
      if (!phi || phi->getParent() != bb) return std::nullopt;
      int preIdx = phi->getBasicBlockIndex(pre);
      int backIdx = phi->getBasicBlockIndex(bb);
      if (preIdx < 0 || backIdx < 0) return std::nullopt;
      auto* zero = llvm::dyn_cast<llvm::ConstantInt>(phi->getIncomingValue(preIdx));
      if (!zero || !zero->isZero() || phi->getIncomingValue(backIdx) != inc)
        return std::nullopt;
      if (auto* ri = llvm::dyn_cast<llvm::Instruction>(rhs); ri && ri->getParent() == bb)
        return std::nullopt;
      if (auto c = tryConstU32(rhs); c && *c == 0) return std::nullopt;
      return LoopInfo{exitBB, phi, inc, cmp, rhs};
    };

    if (auto li = matchIV(cmp->getOperand(0), cmp->getOperand(1))) return li;
    if (pred == llvm::CmpInst::ICMP_EQ || pred == llvm::CmpInst::ICMP_NE) {
      if (auto li = matchIV(cmp->getOperand(1), cmp->getOperand(0))) return li;
    }
    return std::nullopt;
  }

  struct OuterLoopInfo;
  struct InnerStage {
    bool isGuarded = false;
    const llvm::BasicBlock* guardPreBB = nullptr; // optional inner preheader when guarded by tripCount == 0
    const llvm::BasicBlock* innerBB = nullptr;
    LoopInfo innerLoop{};
    std::shared_ptr<OuterLoopInfo> nestedMid;     // optional 2-level nested middle loop (layer 2 inside layer 0)
    size_t nestedMidIdx = 0;
    const llvm::BasicBlock* midBB = nullptr;      // optional empty trampoline between innerBB and postBB
    const llvm::BasicBlock* postBB = nullptr;     // block after innerBB (intermediate body or outer latch)
    std::unordered_map<const llvm::PHINode*, const llvm::PHINode*> guardPhiMap;
  };

  struct OuterLoopInfo {
    std::vector<InnerStage> stages;
    const llvm::BasicBlock* latch = nullptr;
    const llvm::BasicBlock* exitBB = nullptr;
    const llvm::PHINode* iv = nullptr;
    const llvm::BinaryOperator* ivNext = nullptr;
    const llvm::ICmpInst* cmp = nullptr;
    Value tripCount = nullptr;
    size_t skipBlocks = 0;
    bool hasMidLoop = false;
  };

  std::optional<OuterLoopInfo> matchOuterLoop(const llvm::BasicBlock* header,
                                              size_t bi, int maxDepth = 2) const {
    if (!options.nestedLoops || bi + 2 >= rpo.size()) return std::nullopt;

    std::vector<InnerStage> stages;
    std::unordered_set<const llvm::BasicBlock*> loopBlocks;
    loopBlocks.insert(header);
    size_t curIdx = bi;
    const llvm::BasicBlock* curBB = header;

    // Match 1 or more sequential inner loops:
    //   curBB -> [optional zero-trip guardPreBB] -> innerBB -> [optional empty midBB] -> postBB
    // where innerBB may be a single-block loop or (when maxDepth >= 2) a 2-level nested loop,
    // and the final postBB is the outer loop latch.
    while (stages.size() < 4) {
      auto* br = llvm::dyn_cast<llvm::BranchInst>(curBB->getTerminator());
      if (!br) return std::nullopt;
      InnerStage st;
      if (!br->isConditional()) {
        if (curIdx + 2 >= rpo.size()) return std::nullopt;
        const auto* innerBB = rpo[curIdx + 1];
        if (br->getSuccessor(0) != innerBB) return std::nullopt;
        if (auto innerLoop = matchSimpleLoop(innerBB)) {
          for (const auto* p : llvm::predecessors(innerBB))
            if (p != innerBB && p != curBB) return std::nullopt;
          st.innerBB = innerBB;
          st.innerLoop = *innerLoop;
          loopBlocks.insert(innerBB);
          curIdx += 1;
        } else if (maxDepth >= 2) {
          auto mid = matchOuterLoop(innerBB, curIdx + 1, maxDepth - 1);
          if (!mid) return std::nullopt;
          for (const auto* p : llvm::predecessors(innerBB))
            if (p != mid->latch && p != curBB) return std::nullopt;
          for (size_t k = curIdx + 1; k <= curIdx + 1 + mid->skipBlocks; ++k)
            loopBlocks.insert(rpo[k]);
          st.innerBB = innerBB;
          st.nestedMidIdx = curIdx + 1;
          curIdx += 1 + mid->skipBlocks;
          st.nestedMid = std::make_shared<OuterLoopInfo>(std::move(*mid));
        } else {
          return std::nullopt;
        }
      } else {
        // Support loop-invariant zero-trip guard (either direct curBB -> innerBB / postBB,
        // or via an empty/pure guardPreBB: curBB -> guardPreBB -> innerBB).
        // On dav-c310, VLOOPV2 with tripCount == 0 executes 0 iterations, so
        // the guard branch can be elided when postBB's PHIs match innerBB's PHIs.
        const auto* tBB = br->getSuccessor(0);
        const auto* fBB = br->getSuccessor(1);
        auto matchGuardedInner = [&](const llvm::BasicBlock* guardPre,
                                     const llvm::BasicBlock* innerBB,
                                     const llvm::BasicBlock* expectedPost,
                                     bool skipOnTrue) -> bool {
          if (guardPre) {
            unsigned gpPreds = 0;
            for (const auto* p : llvm::predecessors(guardPre)) {
              if (p != curBB) return false;
              ++gpPreds;
            }
            if (gpPreds != 1 || !guardPre->phis().empty()) return false;
            auto* gpBr = llvm::dyn_cast<llvm::BranchInst>(guardPre->getTerminator());
            if (!gpBr || gpBr->isConditional() || gpBr->getSuccessor(0) != innerBB)
              return false;
          }
          const llvm::BasicBlock* innerPred = guardPre ? guardPre : curBB;
          auto innerLoop = matchSimpleLoop(innerBB);
          if (!innerLoop || innerLoop->exitBB != expectedPost) return false;
          for (const auto* p : llvm::predecessors(innerBB))
            if (p != innerBB && p != innerPred) return false;

          auto* gCmp = llvm::dyn_cast<llvm::ICmpInst>(br->getCondition());
          if (!gCmp) return false;
          if (loopBlocks.count(gCmp->getParent()) || gCmp->getParent() == guardPre ||
              gCmp->getParent() == innerBB || gCmp->getParent() == expectedPost)
            return false;
          Value lhs = gCmp->getOperand(0), rhs = gCmp->getOperand(1);
          auto pred = gCmp->getPredicate();
          if (rhs == innerLoop->tripCount) {
            std::swap(lhs, rhs);
            pred = llvm::ICmpInst::getSwappedPredicate(pred);
          }
          if (lhs != innerLoop->tripCount) return false;
          auto* zeroC = llvm::dyn_cast<llvm::ConstantInt>(rhs);
          if (!zeroC || !zeroC->isZero()) return false;
          bool validGuard =
              (skipOnTrue && pred == llvm::CmpInst::ICMP_EQ) ||
              (!skipOnTrue && (pred == llvm::CmpInst::ICMP_NE ||
                               pred == llvm::CmpInst::ICMP_UGT ||
                               pred == llvm::CmpInst::ICMP_SGT));
          if (!validGuard) return false;

          unsigned postPreds = 0;
          bool hasCurPred = false, hasInnerPred = false;
          for (const auto* p : llvm::predecessors(expectedPost)) {
            ++postPreds;
            if (p == curBB) hasCurPred = true;
            else if (p == innerBB) hasInnerPred = true;
            else return false;
          }
          if (postPreds != 2 || !hasCurPred || !hasInnerPred) return false;

          st.guardPhiMap.clear();
          for (const auto& pphi : expectedPost->phis()) {
            int cIdx = pphi.getBasicBlockIndex(curBB);
            int iIdx = pphi.getBasicBlockIndex(innerBB);
            if (cIdx < 0 || iIdx < 0) return false;
            Value initV = canon(pphi.getIncomingValue(cIdx));
            Value finalV = canon(pphi.getIncomingValue(iIdx));
            if (initV == finalV) continue;
            const llvm::PHINode* matchInnerPhi = nullptr;
            for (const auto& iphi : innerBB->phis()) {
              if (&iphi == innerLoop->iv) continue;
              int gpIdx = iphi.getBasicBlockIndex(innerPred);
              int bkIdx = iphi.getBasicBlockIndex(innerBB);
              if (gpIdx < 0 || bkIdx < 0) continue;
              if (canon(iphi.getIncomingValue(gpIdx)) == initV &&
                  canon(iphi.getIncomingValue(bkIdx)) == finalV) {
                matchInnerPhi = &iphi;
                break;
              }
            }
            if (!matchInnerPhi) return false;
            st.guardPhiMap[&pphi] = matchInnerPhi;
          }
          st.isGuarded = true;
          st.guardPreBB = guardPre;
          st.innerBB = innerBB;
          st.innerLoop = *innerLoop;
          return true;
        };

        bool matchedGuard = false;
        if (curIdx + 2 < rpo.size()) {
          const auto* innerBB = rpo[curIdx + 1];
          const auto* expectedPost = rpo[curIdx + 2];
          if ((tBB == expectedPost && fBB == innerBB &&
               matchGuardedInner(nullptr, innerBB, expectedPost, true)) ||
              (fBB == expectedPost && tBB == innerBB &&
               matchGuardedInner(nullptr, innerBB, expectedPost, false))) {
            loopBlocks.insert(innerBB);
            curIdx += 1;
            matchedGuard = true;
          }
        }
        if (!matchedGuard && curIdx + 3 < rpo.size()) {
          const auto* guardPre = rpo[curIdx + 1];
          const auto* innerBB = rpo[curIdx + 2];
          const auto* expectedPost = rpo[curIdx + 3];
          if ((tBB == expectedPost && fBB == guardPre &&
               matchGuardedInner(guardPre, innerBB, expectedPost, true)) ||
              (fBB == expectedPost && tBB == guardPre &&
               matchGuardedInner(guardPre, innerBB, expectedPost, false))) {
            loopBlocks.insert(guardPre);
            loopBlocks.insert(innerBB);
            curIdx += 2;
            matchedGuard = true;
          }
        }
        if (!matchedGuard) return std::nullopt;
      }

      const llvm::BasicBlock* postBB = st.nestedMid ? st.nestedMid->exitBB : st.innerLoop.exitBB;
      if (curIdx + 1 >= rpo.size() || postBB != rpo[curIdx + 1]) return std::nullopt;
      curIdx += 1;

      // Allow an empty unconditional trampoline block between innerBB and postBB (unguarded only).
      if (!st.isGuarded && !st.nestedMid && &postBB->front() == postBB->getTerminator()) {
        auto* mBr = llvm::dyn_cast<llvm::BranchInst>(postBB->getTerminator());
        if (mBr && !mBr->isConditional() && curIdx + 1 < rpo.size() &&
            mBr->getSuccessor(0) == rpo[curIdx + 1]) {
          unsigned midPreds = 0;
          for (const auto* p : llvm::predecessors(postBB)) {
            if (p != st.innerBB) { midPreds = 99; break; }
            ++midPreds;
          }
          if (midPreds == 1) {
            st.midBB = postBB;
            loopBlocks.insert(postBB);
            postBB = rpo[curIdx + 1];
            curIdx += 1;
          }
        }
      }

      if (!st.isGuarded) {
        const llvm::BasicBlock* expectedPostPred =
            st.nestedMid ? st.nestedMid->latch : (st.midBB ? st.midBB : st.innerBB);
        unsigned postPreds = 0;
        for (const auto* p : llvm::predecessors(postBB)) {
          if (p != expectedPostPred) return std::nullopt;
          ++postPreds;
        }
        if (postPreds != 1) return std::nullopt;
      }

      st.postBB = postBB;
      loopBlocks.insert(postBB);
      stages.push_back(std::move(st));

      // Check if postBB is the outer latch (conditional branch back to header).
      auto* pBr = llvm::dyn_cast<llvm::BranchInst>(postBB->getTerminator());
      if (!pBr) return std::nullopt;
      if (pBr->isConditional()) {
        const llvm::BasicBlock* tBB = pBr->getSuccessor(0);
        const llvm::BasicBlock* fBB = pBr->getSuccessor(1);
        if (tBB == header || fBB == header) {
          break; // found outer latch!
        }
        // Otherwise could be a guarded next inner loop; continue chaining.
      }
      curBB = postBB;
    }

    if (stages.empty()) return std::nullopt;
    const llvm::BasicBlock* latch = stages.back().postBB;
    size_t skipBlocks = curIdx - bi;

    const llvm::BasicBlock* pre = nullptr;
    unsigned nPred = 0;
    bool hasLatchPred = false;
    for (const auto* p : llvm::predecessors(header)) {
      ++nPred;
      if (p == latch) hasLatchPred = true;
      else pre = p;
    }
    if (!hasLatchPred || nPred != 2 || !pre) return std::nullopt;

    auto* lBr = llvm::dyn_cast<llvm::BranchInst>(latch->getTerminator());
    if (!lBr || !lBr->isConditional()) return std::nullopt;
    const llvm::BasicBlock* tBB = lBr->getSuccessor(0);
    const llvm::BasicBlock* fBB = lBr->getSuccessor(1);
    const llvm::BasicBlock* exitBB = nullptr;
    bool backOnTrue = false;
    if (tBB == header && fBB != header) { exitBB = fBB; backOnTrue = true; }
    else if (fBB == header && tBB != header) { exitBB = tBB; backOnTrue = false; }
    else return std::nullopt;

    auto* cmp = llvm::dyn_cast<llvm::ICmpInst>(lBr->getCondition());
    if (!cmp || cmp->getParent() != latch || !cmp->hasOneUse()) return std::nullopt;
    auto pred = cmp->getPredicate();
    bool eqExit = (!backOnTrue && pred == llvm::CmpInst::ICMP_EQ) ||
                  (backOnTrue && (pred == llvm::CmpInst::ICMP_NE ||
                                  pred == llvm::CmpInst::ICMP_ULT ||
                                  pred == llvm::CmpInst::ICMP_SLT));
    if (!eqExit) return std::nullopt;

    auto inLoop = [&](const llvm::BasicBlock* b) {
      return loopBlocks.count(b) != 0;
    };
    auto matchIV = [&](Value lhs, Value rhs) -> std::optional<OuterLoopInfo> {
      auto* inc = llvm::dyn_cast<llvm::BinaryOperator>(lhs);
      if (!inc || inc->getParent() != latch || inc->getOpcode() != llvm::Instruction::Add)
        return std::nullopt;
      auto* one = llvm::dyn_cast<llvm::ConstantInt>(inc->getOperand(1));
      if (!one || !one->isOne()) return std::nullopt;
      auto* phi = llvm::dyn_cast<llvm::PHINode>(inc->getOperand(0));
      if (!phi || phi->getParent() != header) return std::nullopt;
      int preIdx = phi->getBasicBlockIndex(pre);
      int backIdx = phi->getBasicBlockIndex(latch);
      if (preIdx < 0 || backIdx < 0) return std::nullopt;
      auto* zero = llvm::dyn_cast<llvm::ConstantInt>(phi->getIncomingValue(preIdx));
      if (!zero || !zero->isZero() || phi->getIncomingValue(backIdx) != inc)
        return std::nullopt;
      if (auto* ri = llvm::dyn_cast<llvm::Instruction>(rhs); ri && inLoop(ri->getParent()))
        return std::nullopt;
      if (auto c = tryConstU32(rhs); c && *c == 0) return std::nullopt;
      bool hasMid = false;
      for (const auto& s : stages) if (s.nestedMid) hasMid = true;
      return OuterLoopInfo{std::move(stages), latch, exitBB, phi, inc, cmp, rhs, skipBlocks, hasMid};
    };
    if (auto oi = matchIV(cmp->getOperand(0), cmp->getOperand(1))) return oi;
    if (pred == llvm::CmpInst::ICMP_EQ || pred == llvm::CmpInst::ICMP_NE) {
      if (auto oi = matchIV(cmp->getOperand(1), cmp->getOperand(0))) return oi;
    }
    return std::nullopt;
  }

  // Match linear index expression `iv * (1 << shift)` (through zext/sext/shl)
  // rooted at loop->iv. Returns stride in elements if matched, else std::nullopt.
  struct AffineIV {
    uint64_t strideElems = 1;
    uint64_t constElems = 0;
    Value invElems = nullptr;
    uint64_t invScale = 1;
  };
  static std::optional<AffineIV> matchAffineIV(
      Value v, const llvm::PHINode* iv, const llvm::BasicBlock* bb,
      const std::unordered_set<const llvm::PHINode*>* extraIVs = nullptr) {
    AffineIV res;
    uint64_t mul = 1;
    auto isMatchedIV = [&](Value x) {
      if (x == iv) return true;
      if (extraIVs) {
        if (auto* p = llvm::dyn_cast<llvm::PHINode>(x)) return extraIVs->count(p) != 0;
      }
      return false;
    };
    while (!isMatchedIV(v)) {
      if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(v)) {
        if (ze->getParent() != bb) return std::nullopt;
        v = ze->getOperand(0);
      } else if (auto* se = llvm::dyn_cast<llvm::SExtInst>(v)) {
        if (se->getParent() != bb) return std::nullopt;
        v = se->getOperand(0);
      } else if (auto* bin = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
        if (bin->getParent() != bb) return std::nullopt;
        if (bin->getOpcode() == llvm::Instruction::Shl) {
          auto* c = llvm::dyn_cast<llvm::ConstantInt>(bin->getOperand(1));
          if (!c || c->getZExtValue() > 20) return std::nullopt;
          mul <<= c->getZExtValue();
          v = bin->getOperand(0);
        } else if (bin->getOpcode() == llvm::Instruction::Mul) {
          auto* c = llvm::dyn_cast<llvm::ConstantInt>(bin->getOperand(1));
          if (!c || c->getZExtValue() == 0 || c->getZExtValue() > 65536) return std::nullopt;
          mul *= c->getZExtValue();
          v = bin->getOperand(0);
        } else if (bin->getOpcode() == llvm::Instruction::Add) {
          Value op0 = bin->getOperand(0), op1 = bin->getOperand(1);
          auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0);
          auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1);
          if (c1 && c1->getSExtValue() >= 0 && c1->getZExtValue() <= 65536) {
            res.constElems += c1->getZExtValue() * mul;
            v = op0;
          } else if (c0 && c0->getSExtValue() >= 0 && c0->getZExtValue() <= 65536) {
            res.constElems += c0->getZExtValue() * mul;
            v = op1;
          } else if (!res.invElems) {
            auto isLoopInv = [&](Value x) {
              auto* xi = llvm::dyn_cast<llvm::Instruction>(x);
              return !xi || xi->getParent() != bb;
            };
            if (isLoopInv(op0) && !isLoopInv(op1)) {
              res.invElems = op0;
              res.invScale = mul;
              v = op1;
            } else if (isLoopInv(op1) && !isLoopInv(op0)) {
              res.invElems = op1;
              res.invScale = mul;
              v = op0;
            } else {
              return std::nullopt;
            }
          } else {
            return std::nullopt;
          }
        } else {
          return std::nullopt;
        }
      } else {
        return std::nullopt;
      }
    }
    res.strideElems = mul;
    return res;
  }

  static std::optional<uint64_t> matchLinearIVStride(
      Value v, const llvm::PHINode* iv, const llvm::BasicBlock* bb,
      const std::unordered_set<const llvm::PHINode*>* extraIVs = nullptr) {
    uint64_t mul = 1;
    auto isMatchedIV = [&](Value x) {
      if (x == iv) return true;
      if (extraIVs) {
        if (auto* p = llvm::dyn_cast<llvm::PHINode>(x)) return extraIVs->count(p) != 0;
      }
      return false;
    };
    while (!isMatchedIV(v)) {
      if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(v)) {
        if (ze->getParent() != bb) return std::nullopt;
        v = ze->getOperand(0);
      } else if (auto* se = llvm::dyn_cast<llvm::SExtInst>(v)) {
        if (se->getParent() != bb) return std::nullopt;
        v = se->getOperand(0);
      } else if (auto* bin = llvm::dyn_cast<llvm::BinaryOperator>(v)) {
        if (bin->getParent() != bb) return std::nullopt;
        if (bin->getOpcode() == llvm::Instruction::Shl) {
          auto* c = llvm::dyn_cast<llvm::ConstantInt>(bin->getOperand(1));
          if (!c || c->getZExtValue() > 20) return std::nullopt;
          mul <<= c->getZExtValue();
          v = bin->getOperand(0);
        } else if (bin->getOpcode() == llvm::Instruction::Mul) {
          auto* c = llvm::dyn_cast<llvm::ConstantInt>(bin->getOperand(1));
          if (!c || c->getZExtValue() == 0 || c->getZExtValue() > 65536) return std::nullopt;
          mul *= c->getZExtValue();
          v = bin->getOperand(0);
        } else {
          return std::nullopt;
        }
      } else {
        return std::nullopt;
      }
    }
    return mul;
  }

  void collectLoopHoistConsts(const llvm::BasicBlock* bb, const LoopInfo& loop,
                              const std::unordered_set<const llvm::Instruction*>& skipInsts,
                              bool ivUsedElsewhere, bool ivNextUsedElsewhere,
                              std::unordered_map<uint32_t, unsigned>& constUses) {
    auto addConst = [&](Value v) {
      if (auto c = tryConstU32(v)) constUses[*c]++;
    };
    for (const auto& inst : *bb) {
      if (llvm::isa<llvm::PHINode>(inst) || inst.isTerminator()) continue;
      if (&inst == loop.cmp || skipInsts.count(&inst)) continue;
      if (&inst == loop.ivNext && !ivUsedElsewhere && !ivNextUsedElsewhere) continue;
      if (auto* call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
        auto* callee = call->getCalledFunction();
        if (!callee) continue;
        auto iid = callee->getIntrinsicID();
        if (iid == llvm::Intrinsic::umin || iid == llvm::Intrinsic::umax ||
            iid == llvm::Intrinsic::smin || iid == llvm::Intrinsic::smax ||
            iid == llvm::Intrinsic::usub_sat) {
          addConst(call->getArgOperand(0));
          addConst(call->getArgOperand(1));
          continue;
        }
        auto fullName = callee->getName();
        if (!fullName.consume_front("llvm.hivm.")) continue;
        if (isRematPred(call)) continue;
        const std::string op = fullName.str();
        const bool isRematV = isRematVec(call);
        if (!isRematV && (op == "vmuls.s.x.v64f32" || op == "vmuls.s.x.v64i32" ||
            op == "vadds.s.x.v64f32" || op == "vadds.u.x.v64i32" ||
            op == "vadds.s.x.v64i32" || op == "vadds.s.x.v128i16" ||
            op == "vmaxs.s.x.v64f32" || op == "vmaxs.s.x.v64i32" ||
            op == "vmins.s.x.v64f32" || op == "vmins.s.x.v64i32" ||
            op == "vmins.u.x.v64i32")) {
          addConst(call->getArgOperand(1));
        } else if (op == "vci.v64i32" || op == "vci.v64f32" ||
                   op == "vbr.v64f32" || op == "vbr.v64i32" ||
                   op == "vbr.signed.v64i32" || op == "vbr.v256i8" ||
                   op == "vdups.z.v64f32" || op == "vdups.z.v64i32" ||
                   op == "vdups.z.v128i16" || op == "vdups.z.v128f16" ||
                   op == "vdups.z.v256i8") {
          addConst(call->getArgOperand(0));
        } else if (!isRematV && (op == "pge.b32" || op == "pge.b16" || op == "pge.b8")) {
          auto a0 = tryConstU32(call->getArgOperand(0)), a1 = tryConstU32(call->getArgOperand(1));
          if (!(a0 && a1 && *a0 == 0 && *a1 == 0)) {
            addConst(call->getArgOperand(0));
            addConst(call->getArgOperand(1));
          }
        } else if (fullName.starts_with("vldsx1.")) {
          if (!autoIncPtr.count(call) && !vagMem.count(call)) {
            addConst(call->getArgOperand(0));
            if (auto offC = tryConstU32(call->getArgOperand(1));
                offC && !((*offC % 32 == 0) && (*offC / 32 < 256)))
              constUses[*offC]++;
          }
        } else if (fullName.starts_with("vstsx1.")) {
          if (!autoIncPtr.count(call) && !vagMem.count(call)) {
            addConst(call->getArgOperand(1));
            if (auto offC = tryConstU32(call->getArgOperand(2));
                offC && !((*offC % 32 == 0) && (*offC / 32 < 256)))
              constUses[*offC]++;
          }
        }
      } else if (classifyDef(inst) == Bank::Scalar) {
        if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&inst)) {
          auto baseConst = tryConstU32(gep->getPointerOperand());
          int64_t constOff = baseConst ? static_cast<int64_t>(*baseConst) : 0;
          llvm::Type* curTy = gep->getSourceElementType();
          for (unsigned i = 0; i < gep->getNumIndices(); ++i) {
            Value idxV = gep->getOperand(1 + i);
            uint64_t elemSize = (i == 0) ? dl.getTypeAllocSize(curTy) : 0;
            if (i > 0) {
              if (auto* st = llvm::dyn_cast<llvm::StructType>(curTy)) {
                unsigned field = static_cast<unsigned>(llvm::cast<llvm::ConstantInt>(idxV)->getZExtValue());
                constOff += static_cast<int64_t>(dl.getStructLayout(st)->getElementOffset(field));
                curTy = st->getElementType(field);
                continue;
              }
              curTy = llvm::GetElementPtrInst::getTypeAtIndex(curTy, const_cast<llvm::Value*>(idxV));
              elemSize = dl.getTypeAllocSize(curTy);
            }
            if (auto c = tryConstU32(idxV)) {
              constOff += static_cast<int64_t>(static_cast<int32_t>(*c)) * static_cast<int64_t>(elemSize);
            } else if (elemSize >= 256 && (elemSize & (elemSize - 1)) != 0) {
              constUses[static_cast<uint32_t>(elemSize)]++;
            }
          }
          if (constOff != 0 && !(constOff > 0 && constOff < 256) && !(constOff < 0 && -constOff < 256))
            constUses[static_cast<uint32_t>(constOff)]++;
        } else if (auto* bin = llvm::dyn_cast<llvm::BinaryOperator>(&inst)) {
          auto opc = bin->getOpcode();
          auto c0 = tryConstU32(bin->getOperand(0));
          auto c1 = tryConstU32(bin->getOperand(1));
          auto isFoldedMul = [](uint32_t k) { return k < 256 || (k != 0 && (k & (k - 1)) == 0); };
          if (c0) {
            bool folded0 = (opc == llvm::Instruction::Add && *c0 < 256) ||
                           (opc == llvm::Instruction::Mul && isFoldedMul(*c0));
            if (!folded0) constUses[*c0]++;
          }
          if (c1) {
            bool folded1 = ((opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub) && *c1 < 256) ||
                           (opc == llvm::Instruction::Mul && isFoldedMul(*c1)) ||
                           ((opc == llvm::Instruction::Shl || opc == llvm::Instruction::LShr ||
                             opc == llvm::Instruction::AShr) && *c1 < 32);
            if (!folded1) constUses[*c1]++;
          }
        } else if (auto* cmp = llvm::dyn_cast<llvm::ICmpInst>(&inst)) {
          addConst(cmp->getOperand(0));
          addConst(cmp->getOperand(1));
        }
      }
    }
  }

  // Emit a single-block hardware VLOOPV2 loop, promoting linear IV-indexed
  // vldsx1/vstsx1 accesses to post-increment VLDI/VSTI when free scalar regs
  // are available. Returns true if emitted as VLOOPV2.
  // Check if VLOOPV2's unconditional backedge PHI copies (latch -> header) on
  // the final iteration would clobber any physical register that is live-in to
  // exitBB (including exitBB's PHI incoming values from latch).
  bool hasVloopExitClobber(
      const llvm::BasicBlock* header, const llvm::BasicBlock* latch,
      const llvm::BasicBlock* exitBB, const llvm::PHINode* skipPhi = nullptr,
      const std::unordered_set<const llvm::PHINode*>* deadSet = nullptr) const {
    auto eit = bbIndex.find(exitBB);
    if (eit == bbIndex.end()) return false;
    size_t ei = eit->second;
    auto checkBank = [&](Bank bank, const BankRA& ra) -> bool {
      if (ra.valOf.empty() || ei >= ra.liveIn.size()) return false;
      uint64_t writtenMask = 0;
      for (const auto& phi : header->phis()) {
        if (&phi == skipPhi || (deadSet && deadSet->count(&phi))) continue;
        if (classifyDef(phi) != bank) continue;
        int idx = phi.getBasicBlockIndex(latch);
        if (idx < 0) continue;
        auto dit = ra.vregOf.find(&phi);
        if (dit == ra.vregOf.end()) continue;
        int dstColor = ra.color[dit->second];
        Value inc = canon(phi.getIncomingValue(idx));
        auto sit = ra.vregOf.find(inc);
        if (sit != ra.vregOf.end() && ra.color[sit->second] == dstColor) continue;
        writtenMask |= (1ULL << dstColor);
      }
      if (!writtenMask) return false;
      const auto& lin = ra.liveIn[ei];
      const auto& pdef = ra.phiDef[ei];
      for (size_t w = 0; w < lin.size(); ++w) {
        uint64_t bits = lin[w] & ~pdef[w];
        while (bits) {
          int v = static_cast<int>(w * 64) + __builtin_ctzll(bits);
          bits &= bits - 1;
          if ((writtenMask >> ra.color[v]) & 1ULL) return true;
        }
      }
      for (const auto& sphi : exitBB->phis()) {
        if (classifyDef(sphi) != bank) continue;
        int idx = sphi.getBasicBlockIndex(latch);
        if (idx < 0) continue;
        Value inc = canon(sphi.getIncomingValue(idx));
        auto it = ra.vregOf.find(inc);
        if (it != ra.vregOf.end() && ((writtenMask >> ra.color[it->second]) & 1ULL)) return true;
      }
      return false;
    };
    return checkBank(Bank::Vec, vecRA) || checkBank(Bank::Pred, predRA) ||
           checkBank(Bank::Scalar, scalarRA);
  }

  bool emitSimpleLoop(const llvm::BasicBlock* bb, const LoopInfo& loop,
                      bool alreadyHoistedConsts,
                      const std::vector<int>& availFreeRegs,
                      int vloopLast = 1) {
    autoIncPtr.clear();
    promotedBasePtr.clear();
    std::unordered_set<const llvm::Instruction*> skipInsts;
    struct PromotedMem {
      const llvm::CallInst* call;
      Value base;
      uint32_t initOff;
      Value invElems;
      uint64_t invByteScale;
      int64_t stride32;
      int ptrReg;
    };
    std::vector<PromotedMem> promoted;
    struct PromotedBase {
      const llvm::GetElementPtrInst* gep;
      Value base;
      uint32_t initOff;
      Value invElems;
      uint64_t invByteScale;
      uint64_t byteStride;
      int ptrReg;
    };
    std::vector<PromotedBase> basePromoted;
    size_t regCursor = availFreeRegs.size();

    // Identify shadow induction variable PHIs in `bb` that count 0, 1, 2, ...
    // in lockstep with `loop.iv` (e.g. a widened i64 GEP counter alongside an
    // i16/i32 loop exit counter).
    std::unordered_set<const llvm::PHINode*> shadowIVs;
    std::unordered_map<const llvm::PHINode*, const llvm::Instruction*> shadowNextOf;
    if (options.optVfCfg) {
      for (const auto& phi : bb->phis()) {
        if (&phi == loop.iv || !phi.getType()->isIntegerTy() || phi.getNumIncomingValues() != 2)
          continue;
        int selfIdx = phi.getBasicBlockIndex(bb);
        if (selfIdx < 0) continue;
        Value initV = phi.getIncomingValue(1 - selfIdx);
        Value stepV = phi.getIncomingValue(selfIdx);
        auto* initC = llvm::dyn_cast<llvm::ConstantInt>(initV);
        if (!initC || !initC->isZero()) continue;
        bool ok = false;
        const llvm::Instruction* stepInst = llvm::dyn_cast<llvm::Instruction>(stepV);
        if (!stepInst || stepInst->getParent() != bb) continue;
        if ((llvm::isa<llvm::ZExtInst>(stepInst) || llvm::isa<llvm::SExtInst>(stepInst)) &&
            stepInst->getOperand(0) == loop.ivNext) {
          ok = true;
        } else if (auto* add = llvm::dyn_cast<llvm::BinaryOperator>(stepInst);
                   add && add->getOpcode() == llvm::Instruction::Add) {
          Value a0 = add->getOperand(0), a1 = add->getOperand(1);
          if (a0 == &phi) {
            if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(a1); c1 && c1->isOne()) ok = true;
          } else if (a1 == &phi) {
            if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(a0); c0 && c0->isOne()) ok = true;
          }
        }
        if (ok) {
          shadowIVs.insert(&phi);
          shadowNextOf[&phi] = stepInst;
        }
      }
    }

    // When foldMemOffsets is enabled, promote multi-use linear/affine-IV base GEPs
    // (and single-use non-32B-scaled broadcast GEPs) whose users are all in-block
    // vldsx1/vstsx1 or foldable constant-offset GEPs.
    if (options.foldMemOffsets) {
      for (const auto& inst : *bb) {
        if (regCursor == 0) break;
        auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&inst);
        if (!gep || gep->getNumIndices() != 1 || gep->use_empty()) continue;
        if (isFoldableMemGEP(gep)) continue;
        Value baseV = gep->getPointerOperand();
        if (auto* bi = llvm::dyn_cast<llvm::Instruction>(baseV); bi && bi->getParent() == bb)
          continue;
        auto aff = matchAffineIV(gep->getOperand(1), loop.iv, bb,
                                 options.optVfCfg ? &shadowIVs : nullptr);
        if (!aff) continue;
        uint64_t elemBytes = dl.getTypeAllocSize(gep->getSourceElementType());
        uint64_t byteStride = aff->strideElems * elemBytes;
        if (byteStride == 0) continue;
        // If single-use and eligible for hardware post-increment VLDI/VSTI, let
        // the autoIncPtr loop below handle it (0 extra SADD instructions!).
        bool singleAutoIncCandidate = false;
        if (gep->hasOneUse()) {
          if (auto* c = llvm::dyn_cast<llvm::CallInst>(*gep->user_begin());
              c && c->getParent() == bb && c->getCalledFunction()) {
            auto fnName = c->getCalledFunction()->getName();
            if (fnName.consume_front("llvm.hivm.")) {
              bool isL = fnName.starts_with("vldsx1.");
              bool isS = fnName.starts_with("vstsx1.");
              if (isL || isS) {
                auto distC = tryConstU32(c->getArgOperand(isL ? 2 : 3));
                auto offC = tryConstU32(c->getArgOperand(isL ? 1 : 2));
                if (distC && offC) {
                  if (*distC != 3 && *distC != 4 && *distC != 5 &&
                      (byteStride % 32) == 0 && (byteStride / 32) <= 127)
                    singleAutoIncCandidate = true;
                  else if (options.optVfCfg && isL && *distC == 3 &&
                           byteStride > 0 && byteStride <= 65535 && regCursor >= 6)
                    singleAutoIncCandidate = true;
                }
              }
            }
          }
        }
        if (singleAutoIncCandidate) continue;
        // When optVfCfg is enabled and all users of this GEP are directly or
        // via invariant-offset chained GEPs feeding auto-inc-eligible vldsx1/vstsx1
        // calls AND we have enough free scalar regs to give each leaf its own
        // hardware post-increment pointer, defer to autoIncPtr (0 SADD in loop!).
        if (options.optVfCfg && (byteStride % 32) == 0 && (byteStride / 32) <= 127) {
          size_t leafAutoInc = 0;
          bool allAutoInc = true;
          for (const auto* u : gep->users()) {
            auto* ui = llvm::dyn_cast<llvm::Instruction>(u);
            if (!ui || ui->getParent() != bb) { allAutoInc = false; break; }
            const llvm::CallInst* c = llvm::dyn_cast<llvm::CallInst>(ui);
            if (!c) {
              auto* cg = llvm::dyn_cast<llvm::GetElementPtrInst>(ui);
              if (cg && cg->getNumIndices() == 1 && cg->hasOneUse()) {
                auto* idxI = llvm::dyn_cast<llvm::Instruction>(cg->getOperand(1));
                if (!idxI || idxI->getParent() != bb)
                  c = llvm::dyn_cast<llvm::CallInst>(*cg->user_begin());
              }
            }
            if (!c || c->getParent() != bb || !c->getCalledFunction()) {
              allAutoInc = false; break;
            }
            auto fnName = c->getCalledFunction()->getName();
            if (!fnName.consume_front("llvm.hivm.")) { allAutoInc = false; break; }
            bool isL = fnName.starts_with("vldsx1.");
            bool isS = fnName.starts_with("vstsx1.");
            if (!isL && !isS) { allAutoInc = false; break; }
            auto distC = tryConstU32(c->getArgOperand(isL ? 2 : 3));
            auto offC = tryConstU32(c->getArgOperand(isL ? 1 : 2));
            if (!distC || *distC == 3 || *distC == 4 || *distC == 5 || !offC) {
              allAutoInc = false; break;
            }
            ++leafAutoInc;
          }
          if (allAutoInc && leafAutoInc > 0 && leafAutoInc <= 12 && regCursor >= leafAutoInc + 2)
            continue;
        }
        std::function<bool(const llvm::Value*)> checkUsers = [&](const llvm::Value* v) -> bool {
          bool anyNonVag = false;
          for (const auto* u : v->users()) {
            auto* ui = llvm::dyn_cast<llvm::Instruction>(u);
            if (!ui || ui->getParent() != bb) return false;
            if (auto* c = llvm::dyn_cast<llvm::CallInst>(ui)) {
              if (vagMem.count(c)) continue;
              if (!c->getCalledFunction()) return false;
              auto fnName = c->getCalledFunction()->getName();
              if (!fnName.consume_front("llvm.hivm.")) return false;
              bool isL = fnName.starts_with("vldsx1.");
              bool isS = fnName.starts_with("vstsx1.");
              if (!isL && !isS) return false;
              unsigned ptrIdx = isL ? 0 : 1;
              if (c->getArgOperand(ptrIdx) != v) return false;
              anyNonVag = true;
            } else if (llvm::isa<llvm::GetElementPtrInst>(ui) && isFoldableMemGEP(ui)) {
              if (!checkUsers(ui)) return false;
              anyNonVag = true;
            } else {
              return false;
            }
          }
          return anyNonVag;
        };
        if (!checkUsers(gep)) continue;
        int ptrReg = availFreeRegs[--regCursor];
        uint32_t initOff = static_cast<uint32_t>(aff->constElems * elemBytes);
        uint64_t invByteScale = aff->invElems ? aff->invScale * elemBytes : 0;
        basePromoted.push_back({gep, baseV, initOff, aff->invElems, invByteScale, byteStride, ptrReg});
        promotedBasePtr[gep] = ptrReg;
        skipInsts.insert(gep);
      }
    }

    // Detect vldsx1 / vstsx1 with GEP(invariantBase, affine(iv)) where
    // byteStride is a positive multiple of 32 fitting in VLDI/VSTI post-inc imm,
    // or a dist==3 broadcast load with arbitrary byteStride using VLDS post-inc.
    std::unordered_map<uint64_t, int> vldsStrideRegs;
    for (const auto& inst : *bb) {
      if (regCursor == 0) break;
      auto* call = llvm::dyn_cast<llvm::CallInst>(&inst);
      if (!call || !call->getCalledFunction()) continue;
      if (vagMem.count(call)) continue;
      auto fullName = call->getCalledFunction()->getName();
      if (!fullName.consume_front("llvm.hivm.")) continue;
      bool isLoad = fullName.starts_with("vldsx1.");
      bool isStore = fullName.starts_with("vstsx1.");
      if (!isLoad && !isStore) continue;
      auto distC = tryConstU32(call->getArgOperand(isLoad ? 2 : 3));
      if (!distC || *distC == 4 || *distC == 5) continue;
      bool isBrcLoad = (isLoad && *distC == 3);
      if (*distC == 3 && (!isBrcLoad || !options.optVfCfg)) continue;
      Value ptrV = call->getArgOperand(isLoad ? 0 : 1);
      auto offC = tryConstU32(call->getArgOperand(isLoad ? 1 : 2));
      if (!offC) continue;
      auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(ptrV);
      if (!gep || gep->getParent() != bb || gep->getNumIndices() != 1)
        continue;
      if (skipInsts.count(gep)) continue;
      uint32_t extraConstBytes = 0;
      Value extraInvElems = nullptr;
      uint64_t extraInvByteScale = 0;
      std::vector<const llvm::GetElementPtrInst*> peeledGeps;
      if (options.optVfCfg) {
        while (gep && gep->getParent() == bb && gep->getNumIndices() == 1) {
          auto* innerGep = llvm::dyn_cast<llvm::GetElementPtrInst>(gep->getPointerOperand());
          if (!innerGep || innerGep->getParent() != bb) break;
          Value idxV = gep->getOperand(1);
          auto* idxI = llvm::dyn_cast<llvm::Instruction>(idxV);
          if (idxI && idxI->getParent() == bb) break;
          uint64_t eb = dl.getTypeAllocSize(gep->getSourceElementType());
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idxV)) {
            if (ci->getSExtValue() < 0) break;
            extraConstBytes += static_cast<uint32_t>(ci->getZExtValue() * eb);
          } else if (!extraInvElems) {
            extraInvElems = idxV;
            extraInvByteScale = eb;
          } else {
            break;
          }
          peeledGeps.push_back(gep);
          gep = innerGep;
        }
      }
      if (!gep || gep->getParent() != bb || gep->getNumIndices() != 1) continue;
      if (skipInsts.count(gep)) continue;
      if (!options.optVfCfg && !gep->hasOneUse()) continue;
      Value baseV = gep->getPointerOperand();
      if (auto* bi = llvm::dyn_cast<llvm::Instruction>(baseV); bi && bi->getParent() == bb)
        continue;
      uint64_t elemBytes = dl.getTypeAllocSize(gep->getSourceElementType());
      uint64_t byteStride = 0;
      uint32_t initOff = *offC + extraConstBytes;
      Value invElems = extraInvElems;
      uint64_t invByteScale = extraInvByteScale;
      if (options.foldMemOffsets) {
        auto aff = matchAffineIV(gep->getOperand(1), loop.iv, bb,
                                 options.optVfCfg ? &shadowIVs : nullptr);
        if (!aff) continue;
        if (aff->invElems && invElems) continue;
        byteStride = aff->strideElems * elemBytes;
        initOff = static_cast<uint32_t>(uint64_t(*offC) + extraConstBytes + aff->constElems * elemBytes);
        if (aff->invElems) {
          invElems = aff->invElems;
          invByteScale = aff->invScale * elemBytes;
        }
      } else {
        auto strideElems = matchLinearIVStride(gep->getOperand(1), loop.iv, bb,
                                               options.optVfCfg ? &shadowIVs : nullptr);
        if (!strideElems) continue;
        byteStride = (*strideElems) * elemBytes;
      }
      if (isBrcLoad) {
        if (byteStride == 0 || byteStride > 65535) continue;
        int strideReg = -1;
        auto sit = vldsStrideRegs.find(byteStride);
        if (sit != vldsStrideRegs.end()) {
          if (regCursor < 5) continue;
          strideReg = sit->second;
        } else {
          if (regCursor < 6) continue;
          strideReg = availFreeRegs[--regCursor];
          vldsStrideRegs[byteStride] = strideReg;
        }
        int ptrReg = availFreeRegs[--regCursor];
        promoted.push_back({call, baseV, initOff, invElems, invByteScale, 0, ptrReg});
        autoIncPtr[call] = {ptrReg, 0, strideReg};
      } else {
        if (byteStride == 0 || (byteStride % 32) != 0 || (byteStride / 32) > 127)
          continue;
        int ptrReg = availFreeRegs[--regCursor];
        promoted.push_back({call, baseV, initOff, invElems, invByteScale, static_cast<int64_t>(byteStride / 32), ptrReg});
        autoIncPtr[call] = {ptrReg, static_cast<int64_t>(byteStride / 32), -1};
      }
      if (!options.optVfCfg) {
        skipInsts.insert(gep);
      } else {
        for (auto* pg : peeledGeps) {
          if (pg->hasOneUse()) skipInsts.insert(pg);
        }
        if (gep->hasOneUse()) skipInsts.insert(gep);
      }
    }

    // Propagate skipInsts backwards through pure scalar address-calculation ops
    // (and GEPs whose users are all promoted auto-inc calls or skipped ops).
    bool grew = true;
    while (grew) {
      grew = false;
      for (const auto& inst : *bb) {
        if (skipInsts.count(&inst) || llvm::isa<llvm::PHINode>(inst) || inst.isTerminator())
          continue;
        if (!llvm::isa<llvm::ZExtInst>(inst) && !llvm::isa<llvm::SExtInst>(inst) &&
            !llvm::isa<llvm::TruncInst>(inst) && !llvm::isa<llvm::BinaryOperator>(inst) &&
            !(options.optVfCfg && llvm::isa<llvm::GetElementPtrInst>(inst)))
          continue;
        if (inst.use_empty()) continue;
        bool allSkipped = true;
        for (const auto* u : inst.users()) {
          auto* ui = llvm::dyn_cast<llvm::Instruction>(u);
          if (!ui) { allSkipped = false; break; }
          if (skipInsts.count(ui)) continue;
          if (auto* uc = llvm::dyn_cast<llvm::CallInst>(ui); uc && vagMem.count(uc))
            continue;
          if (options.optVfCfg) {
            if (auto* uc = llvm::dyn_cast<llvm::CallInst>(ui); uc && autoIncPtr.count(uc))
              continue;
          }
          allSkipped = false;
          break;
        }
        if (allSkipped) { skipInsts.insert(&inst); grew = true; }
      }
    }

    // Identify dead shadow IVs (all users except their own increment are skipped).
    std::unordered_set<const llvm::PHINode*> deadShadowIVs;
    if (options.optVfCfg) {
      for (const auto* siv : shadowIVs) {
        const llvm::Instruction* sivNext = shadowNextOf[siv];
        bool used = false;
        for (const auto* u : siv->users()) {
          if (u == sivNext) continue;
          if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && skipInsts.count(ui)) continue;
          used = true;
          break;
        }
        if (!used) {
          for (const auto* u : sivNext->users()) {
            if (u == siv) continue;
            if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && skipInsts.count(ui)) continue;
            used = true;
            break;
          }
        }
        if (!used) {
          deadShadowIVs.insert(siv);
          skipInsts.insert(sivNext);
        }
      }
    }

    bool ivUsedElsewhere = false;
    for (const auto* u : loop.iv->users()) {
      if (u == loop.ivNext) continue;
      if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && skipInsts.count(ui)) continue;
      ivUsedElsewhere = true;
      break;
    }
    bool ivNextUsedElsewhere = false;
    for (const auto* u : loop.ivNext->users()) {
      if (u == loop.iv || u == loop.cmp) continue;
      if (options.foldMemOffsets) {
        if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && skipInsts.count(ui)) continue;
      }
      ivNextUsedElsewhere = true;
      break;
    }

    // Hoist loop-invariant 32-bit scalar constants into remaining free regs.
    if (!alreadyHoistedConsts) {
      hoistedConst = globalHoistedConst;
      if (regCursor > 0) {
        std::unordered_map<uint32_t, unsigned> constUses;
        collectLoopHoistConsts(bb, loop, skipInsts, ivUsedElsewhere, ivNextUsedElsewhere, constUses);
        for (const auto& bp : basePromoted) {
          if (bp.byteStride >= 256) constUses[static_cast<uint32_t>(bp.byteStride)] += 2;
        }
        std::vector<std::pair<uint32_t, unsigned>> cands;
        for (const auto& kv : constUses) {
          if (!hoistedConst.count(kv.first)) cands.push_back(kv);
        }
        auto isTwoWord = [](uint32_t v) {
          return (v >> 16) != 0;
        };
        std::sort(cands.begin(), cands.end(), [&](const auto& a, const auto& b) {
          bool twA = isTwoWord(a.first), twB = isTwoWord(b.first);
          if (twA != twB) return twA > twB;
          if (a.second != b.second) return a.second > b.second;
          return a.first < b.first;
        });
        size_t nHoist = std::min(cands.size(), regCursor);
        for (size_t hi = 0; hi < nHoist; ++hi) {
          int sd = availFreeRegs[hi];
          loadImm(sd, cands[hi].first);
          hoistedConst[cands[hi].first] = sd;
        }
      }
    }

    // Helper to initialize a promoted pointer register: base + initOff + invElems * invByteScale.
    auto initPromotedPtr = [&](int ptrReg, Value base, uint32_t initOff,
                               Value invElems, uint64_t invByteScale) {
      if (auto baseC = tryConstU32(base)) {
        loadImm(ptrReg, *baseC + initOff);
      } else {
        int baseSN = sSrc(base, 28);
        if (initOff == 0) {
          if (baseSN != 64 + 2 * ptrReg) emit("SMOV", {ptrReg, baseSN, 1});
        } else if (initOff < 256) {
          emit("SADDI_B32", {ptrReg, baseSN, static_cast<int64_t>(initOff)});
        } else {
          loadImm(29, initOff);
          emit("SADD_B32", {ptrReg, baseSN, 64 + 2 * 29});
        }
      }
      if (invElems && invByteScale > 0) {
        int invSN = sSrc(invElems, 28);
        int termSN = invSN;
        if (invByteScale != 1) {
          if ((invByteScale & (invByteScale - 1)) == 0) {
            emit("SSHLI_B32", {29, invSN, static_cast<int64_t>(__builtin_ctzll(invByteScale))});
            termSN = 64 + 2 * 29;
          } else if (invByteScale < 256) {
            emit("SMULI_B32", {29, invSN, static_cast<int64_t>(invByteScale)});
            termSN = 64 + 2 * 29;
          } else {
            loadImm(30, static_cast<uint32_t>(invByteScale));
            emit("SMUL_B32", {29, invSN, 64 + 2 * 30});
            termSN = 64 + 2 * 29;
          }
        }
        emit("SADD_B32", {ptrReg, 64 + 2 * ptrReg, termSN});
      }
    };

    // Initialize auto-increment pointer registers and VLDS byte-stride regs before VLOOPV2.
    for (const auto& [bStride, sReg] : vldsStrideRegs) {
      loadImm(sReg, static_cast<uint32_t>(bStride));
    }
    for (const auto& pm : promoted) {
      initPromotedPtr(pm.ptrReg, pm.base, pm.initOff, pm.invElems, pm.invByteScale);
    }

    // Initialize promoted multi-use base pointer registers before VLOOPV2.
    for (const auto& bp : basePromoted) {
      initPromotedPtr(bp.ptrReg, bp.base, bp.initOff, bp.invElems, bp.invByteScale);
    }

    if (hasVloopExitClobber(bb, bb, loop.exitBB,
                            (ivUsedElsewhere || ivNextUsedElsewhere) ? nullptr : loop.iv,
                            deadShadowIVs.empty() ? nullptr : &deadShadowIVs)) {
      autoIncPtr.clear();
      promotedBasePtr.clear();
      scratch29Val.reset();
      scratchP7.reset();
      scratchP0.reset();
      if (!alreadyHoistedConsts) hoistedConst = globalHoistedConst;
      return false;
    }
    int snTrip = sSrc(loop.tripCount, 28);
    size_t vloopPos = curWord();
    emit("VLOOPV2", {snTrip, 1, 1, vloopLast});
    size_t bodyStart = curWord();
    size_t brBefore = branchEmitCount;
    scratch29Val.reset();
    scratchP7.reset();
    scratchP0.reset();

    for (const auto& inst : *bb) {
      if (llvm::isa<llvm::PHINode>(inst) || inst.isTerminator()) continue;
      if (&inst == loop.cmp || skipInsts.count(&inst)) continue;
      if (&inst == loop.ivNext && !ivUsedElsewhere && !ivNextUsedElsewhere) continue;
      if (auto* call = llvm::dyn_cast<llvm::CallInst>(&inst)) lowerCall(*call);
      else if (classifyDef(inst) == Bank::Scalar) lowerScalarInst(inst);
      else if (isVecPromotedScalarFP(&inst)) lowerScalarFP(inst);
      else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&inst)) lowerVectorSelect(*sel);
      else if (llvm::isa<llvm::BitCastInst>(inst) || llvm::isa<llvm::ZExtInst>(inst) ||
               llvm::isa<llvm::TruncInst>(inst) || llvm::isa<llvm::PtrToIntInst>(inst) ||
               llvm::isa<llvm::IntToPtrInst>(inst) || llvm::isa<llvm::GetElementPtrInst>(inst))
        continue;
      else check(false, "CFG VF: unsupported instruction " + std::string(inst.getOpcodeName()));
    }
    for (const auto& bp : basePromoted) {
      emitAddConst(bp.ptrReg, 64 + 2 * bp.ptrReg, static_cast<int64_t>(bp.byteStride));
    }
    if (ivUsedElsewhere || ivNextUsedElsewhere) {
      emitEdgeCopies(bb, bb, nullptr, deadShadowIVs.empty() ? nullptr : &deadShadowIVs);
    } else {
      // Only emit non-IV loop-carried PHI copies (if any).
      std::vector<std::pair<int, Value>> copies;
      for (const auto& inst : *bb) {
        auto* phi = llvm::dyn_cast<llvm::PHINode>(&inst);
        if (!phi || phi == loop.iv || deadShadowIVs.count(phi)) continue;
        Bank b = classifyDef(*phi);
        if (b == Bank::None) continue;
        int idx = phi->getBasicBlockIndex(bb);
        if (idx >= 0) copies.push_back({idx, phi});
      }
      if (!copies.empty())
        emitEdgeCopies(bb, bb, loop.iv, deadShadowIVs.empty() ? nullptr : &deadShadowIVs);
    }
    autoIncPtr.clear();
    promotedBasePtr.clear();
    scratch29Val.reset();
    scratchP7.reset();
    scratchP0.reset();
    if (!alreadyHoistedConsts) hoistedConst = globalHoistedConst;
    size_t bodyLen = curWord() - bodyStart;
    if (branchEmitCount == brBefore && bodyLen >= 1 && bodyLen <= 8191) {
      std::vector<uint8_t> body(code.begin() + 4 * bodyStart, code.end());
      scheduleVectorLoopBody(body);
      std::copy(body.begin(), body.end(), code.begin() + 4 * bodyStart);
      patchWord(vloopPos, "VLOOPV2", {snTrip, static_cast<int64_t>(bodyLen), 1, vloopLast});
      return true;
    }
    return false;
  }

  struct Fixup {
    size_t wordIdx;
    const llvm::BasicBlock* targetBB;
    int edgeBlockIdx;
    bool isCond;
    std::string opc;
    int sn;
  };
  struct EdgeTask {
    const llvm::BasicBlock* from;
    const llvm::BasicBlock* to;
  };

  bool emitAll(bool longBranches) {
    code.clear();
    std::unordered_map<const llvm::BasicBlock*, size_t> bbStart;
    std::vector<Fixup> fixups;
    std::vector<EdgeTask> edgeTasks;
    std::vector<size_t> edgeStarts;

    auto emitJumpTo = [&](const llvm::BasicBlock* targetBB, int edgeIdx = -1) {
      fixups.push_back({curWord(), targetBB, edgeIdx, false, "SJUMPI", 0});
      emit("SJUMPI", {0});
    };
    auto emitCondJump = [&](const std::string& opc, const std::string& invOpc, int sn,
                            const llvm::BasicBlock* targetBB, int edgeIdx = -1) {
      if (!longBranches) {
        fixups.push_back({curWord(), targetBB, edgeIdx, true, opc, sn});
        emit(opc, {sn, 0});
      } else {
        emit(invOpc, {sn, 2});
        emitJumpTo(targetBB, edgeIdx);
      }
    };

    // Function-wide scalar constant hoisting for multi-BB loops and repeated
    // 32-bit immediates when --opt-vf-cfg is enabled.
    globalHoistedConst.clear();
    hoistedConst.clear();
    allTrueB32Pred = -1;
    scratchP0.reset();
    std::vector<int> loopFreeScalarRegs = freeScalarRegs;
    if (options.optVfCfg && !freeScalarRegs.empty() && !rpo.empty()) {
      std::unordered_map<const llvm::BasicBlock*, size_t> rpoIdx;
      for (size_t i = 0; i < rpo.size(); ++i) rpoIdx[rpo[i]] = i;
      // Mark blocks inside any natural loop (reachable backwards from a backedge).
      std::unordered_set<const llvm::BasicBlock*> inAnyLoop;
      for (size_t i = 0; i < rpo.size(); ++i) {
        const auto* bb = rpo[i];
        const auto* term = bb->getTerminator();
        for (unsigned s = 0; s < term->getNumSuccessors(); ++s) {
          const auto* hdr = term->getSuccessor(s);
          auto hit = rpoIdx.find(hdr);
          if (hit != rpoIdx.end() && hit->second <= i) {
            for (size_t k = hit->second; k <= i; ++k) inAnyLoop.insert(rpo[k]);
          }
        }
      }
      // Reserve enough free scalar regs for single-block VLOOPV2 auto-inc pointers.
      std::unordered_set<const llvm::BasicBlock*> simpleLoopBBs;
      size_t maxSimpleLoopMem = 0;
      for (size_t i = 0; i < rpo.size(); ++i) {
        if (matchSimpleLoop(rpo[i])) {
          simpleLoopBBs.insert(rpo[i]);
          size_t m = 0;
          for (const auto& inst : *rpo[i]) {
            if (auto* c = llvm::dyn_cast<llvm::CallInst>(&inst); c && c->getCalledFunction()) {
              auto n = c->getCalledFunction()->getName();
              if (n.starts_with("llvm.hivm.vldsx1.") || n.starts_with("llvm.hivm.vstsx1.")) ++m;
            }
          }
          maxSimpleLoopMem = std::max(maxSimpleLoopMem, m);
        }
      }
      size_t reserveForLoops = maxSimpleLoopMem > 0
          ? std::min<size_t>(maxSimpleLoopMem + 2, freeScalarRegs.size()) : 0;
      size_t globalBudget = freeScalarRegs.size() - reserveForLoops;
      if (globalBudget > 0) {
        std::unordered_map<uint32_t, unsigned> weightMap;
        std::unordered_map<uint32_t, unsigned> loopUseMap;
        std::unordered_map<uint32_t, unsigned> rawUseMap;
        std::unordered_set<const llvm::Instruction*> emptySkip;
        LoopInfo dummyLoop{};
        for (const auto* bb : rpo) {
          // Single-block VLOOPV2 loops promote GEPs to auto-inc pointers and do
          // their own post-promotion constant hoisting, so only count non-GEP
          // ALU constants from them when other blocks also exist.
          if (simpleLoopBBs.count(bb) && simpleLoopBBs.size() == 1 && rpo.size() <= 3) continue;
          std::unordered_map<uint32_t, unsigned> bbUses;
          if (simpleLoopBBs.count(bb)) {
            std::unordered_set<const llvm::Instruction*> skipGeps;
            for (const auto& inst : *bb) {
              if (llvm::isa<llvm::GetElementPtrInst>(inst)) skipGeps.insert(&inst);
            }
            collectLoopHoistConsts(bb, dummyLoop, skipGeps, true, true, bbUses);
          } else {
            collectLoopHoistConsts(bb, dummyLoop, emptySkip, true, true, bbUses);
          }
          unsigned w = inAnyLoop.count(bb) ? 8u : 1u;
          for (const auto& [val, cnt] : bbUses) {
            weightMap[val] += cnt * w;
            rawUseMap[val] += cnt;
            if (inAnyLoop.count(bb)) loopUseMap[val] += cnt;
          }
        }
        auto isTwoWord = [](uint32_t v) {
          return (v >> 16) != 0;
        };
        std::vector<std::pair<uint32_t, unsigned>> cands;
        for (const auto& [val, w] : weightMap) {
          if (loopUseMap[val] > 0 || (isTwoWord(val) && rawUseMap[val] >= 2))
            cands.push_back({val, w});
        }
        std::sort(cands.begin(), cands.end(), [&](const auto& a, const auto& b) {
          bool twA = isTwoWord(a.first), twB = isTwoWord(b.first);
          if (twA != twB) return twA > twB;
          if (a.second != b.second) return a.second > b.second;
          return a.first < b.first;
        });
        size_t nGlobal = std::min(cands.size(), globalBudget);
        for (size_t gi = 0; gi < nGlobal; ++gi) {
          int sd = freeScalarRegs[gi];
          loadImm(sd, cands[gi].first);
          globalHoistedConst[cands[gi].first] = sd;
          hoistedConst[cands[gi].first] = sd;
        }
        loopFreeScalarRegs.assign(freeScalarRegs.begin() + nGlobal, freeScalarRegs.end());
      }
    }

    std::function<bool(const llvm::BasicBlock*, const OuterLoopInfo&, size_t,
                       int, int, const std::vector<int>&, bool, bool,
                       const std::unordered_map<const llvm::PHINode*, const llvm::PHINode*>*)>
        tryEmitOuterLoop =
            [&](const llvm::BasicBlock* hdr, const OuterLoopInfo& outerInfo, size_t hdrBi,
                int vloopLayer, int outerVloopLast, const std::vector<int>& availRegs,
                bool allowVag, bool emitExit,
                const std::unordered_map<const llvm::PHINode*, const llvm::PHINode*>* exitGuardPhiMap) -> bool {
        const OuterLoopInfo* outer = &outerInfo;
        const llvm::BasicBlock* bb = hdr;
        size_t outerStartWord = curWord();
        size_t outerPbSize = pbWords.size();
        auto savedHoistedConst = hoistedConst;
        auto savedVagMem = vagMem;
        vagMem.clear();

        // Collect all blocks belonging to the outer loop.
        std::unordered_set<const llvm::BasicBlock*> outerLoopBlocks;
        std::function<void(const llvm::BasicBlock*, const OuterLoopInfo&)> collectBlocks =
            [&](const llvm::BasicBlock* h, const OuterLoopInfo& o) {
              outerLoopBlocks.insert(h);
              for (const auto& st : o.stages) {
                if (st.guardPreBB) outerLoopBlocks.insert(st.guardPreBB);
                if (st.nestedMid) collectBlocks(st.innerBB, *st.nestedMid);
                else outerLoopBlocks.insert(st.innerBB);
                if (st.midBB) outerLoopBlocks.insert(st.midBB);
                outerLoopBlocks.insert(st.postBB);
              }
            };
        collectBlocks(bb, *outer);

        auto collectShadowIVs = [&](const llvm::BasicBlock* loopBB,
                                    const llvm::BasicBlock* backBB,
                                    const llvm::PHINode* mainIV,
                                    const llvm::Instruction* mainNext) {
          std::unordered_set<const llvm::PHINode*> shadows;
          if (!options.optVfCfg) return shadows;
          for (const auto& phi : loopBB->phis()) {
            if (&phi == mainIV || !phi.getType()->isIntegerTy() || phi.getNumIncomingValues() != 2)
              continue;
            int backIdx = phi.getBasicBlockIndex(backBB);
            if (backIdx < 0) continue;
            auto* initC = llvm::dyn_cast<llvm::ConstantInt>(phi.getIncomingValue(1 - backIdx));
            if (!initC || !initC->isZero()) continue;
            auto* stepInst = llvm::dyn_cast<llvm::Instruction>(phi.getIncomingValue(backIdx));
            if (!stepInst || !outerLoopBlocks.count(stepInst->getParent())) continue;
            bool ok = false;
            if ((llvm::isa<llvm::ZExtInst>(stepInst) || llvm::isa<llvm::SExtInst>(stepInst)) &&
                stepInst->getOperand(0) == mainNext) {
              ok = true;
            } else if (auto* add = llvm::dyn_cast<llvm::BinaryOperator>(stepInst);
                       add && add->getOpcode() == llvm::Instruction::Add) {
              Value a0 = add->getOperand(0), a1 = add->getOperand(1);
              if (a0 == &phi) {
                if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(a1); c1 && c1->isOne()) ok = true;
              } else if (a1 == &phi) {
                if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(a0); c0 && c0->isOne()) ok = true;
              }
            }
            if (ok) shadows.insert(&phi);
          }
          return shadows;
        };

        auto outerShadowIVs = collectShadowIVs(bb, outer->latch, outer->iv, outer->ivNext);
        std::vector<std::unordered_set<const llvm::PHINode*>> innerShadowIVs(outer->stages.size());
        for (size_t si = 0; si < outer->stages.size(); ++si) {
          const auto& st = outer->stages[si];
          if (!st.nestedMid)
            innerShadowIVs[si] = collectShadowIVs(st.innerBB, st.innerBB, st.innerLoop.iv, st.innerLoop.ivNext);
        }

        // Recursive 2D affine index extractor:
        //   idx == constElems + outerElems * outerIV + innerElems * innerIV + invScale * invElems
        struct Index2D {
          int64_t constElems = 0;
          int64_t outerElems = 0;
          int64_t innerElems = 0;
          Value invElems = nullptr;
          int64_t invScale = 0;
        };
        std::function<std::optional<Index2D>(
            Value, const llvm::PHINode*,
            const std::unordered_set<const llvm::PHINode*>*, int)> extract2DIndex =
            [&](Value v, const llvm::PHINode* innerIV,
                const std::unordered_set<const llvm::PHINode*>* inShadows,
                int depth) -> std::optional<Index2D> {
          if (depth > 16) return std::nullopt;
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(v)) {
            if (ci->getBitWidth() > 64) return std::nullopt;
            return Index2D{ci->getSExtValue(), 0, 0, nullptr, 0};
          }
          if (v == outer->iv) return Index2D{0, 1, 0, nullptr, 0};
          if (auto* p = llvm::dyn_cast<llvm::PHINode>(v); p && outerShadowIVs.count(p))
            return Index2D{0, 1, 0, nullptr, 0};
          if (innerIV) {
            if (v == innerIV) return Index2D{0, 0, 1, nullptr, 0};
            if (auto* p = llvm::dyn_cast<llvm::PHINode>(v); p && inShadows && inShadows->count(p))
              return Index2D{0, 0, 1, nullptr, 0};
          }
          auto* vi = llvm::dyn_cast<llvm::Instruction>(v);
          if (!vi || !outerLoopBlocks.count(vi->getParent())) {
            return Index2D{0, 0, 0, v, 1};
          }
          if (auto* ze = llvm::dyn_cast<llvm::ZExtInst>(vi))
            return extract2DIndex(ze->getOperand(0), innerIV, inShadows, depth + 1);
          if (auto* se = llvm::dyn_cast<llvm::SExtInst>(vi))
            return extract2DIndex(se->getOperand(0), innerIV, inShadows, depth + 1);
          if (auto* bin = llvm::dyn_cast<llvm::BinaryOperator>(vi)) {
            auto opc = bin->getOpcode();
            if (opc == llvm::Instruction::Shl) {
              auto* c = llvm::dyn_cast<llvm::ConstantInt>(bin->getOperand(1));
              if (!c || c->getZExtValue() > 20) return std::nullopt;
              auto sub = extract2DIndex(bin->getOperand(0), innerIV, inShadows, depth + 1);
              if (!sub) return std::nullopt;
              int64_t f = 1LL << c->getZExtValue();
              sub->constElems *= f;
              sub->outerElems *= f;
              sub->innerElems *= f;
              sub->invScale *= f;
              return sub;
            }
            if (opc == llvm::Instruction::Mul) {
              Value op0 = bin->getOperand(0), op1 = bin->getOperand(1);
              auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(op0);
              auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(op1);
              if (c1 && std::abs(c1->getSExtValue()) <= 65536) {
                auto sub = extract2DIndex(op0, innerIV, inShadows, depth + 1);
                if (!sub) return std::nullopt;
                int64_t f = c1->getSExtValue();
                sub->constElems *= f;
                sub->outerElems *= f;
                sub->innerElems *= f;
                sub->invScale *= f;
                return sub;
              }
              if (c0 && std::abs(c0->getSExtValue()) <= 65536) {
                auto sub = extract2DIndex(op1, innerIV, inShadows, depth + 1);
                if (!sub) return std::nullopt;
                int64_t f = c0->getSExtValue();
                sub->constElems *= f;
                sub->outerElems *= f;
                sub->innerElems *= f;
                sub->invScale *= f;
                return sub;
              }
              return std::nullopt;
            }
            if (opc == llvm::Instruction::Add) {
              auto a = extract2DIndex(bin->getOperand(0), innerIV, inShadows, depth + 1);
              auto b = extract2DIndex(bin->getOperand(1), innerIV, inShadows, depth + 1);
              if (!a || !b) return std::nullopt;
              Index2D res;
              res.constElems = a->constElems + b->constElems;
              res.outerElems = a->outerElems + b->outerElems;
              res.innerElems = a->innerElems + b->innerElems;
              if (a->invElems && b->invElems) {
                if (canon(a->invElems) != canon(b->invElems)) return std::nullopt;
                res.invElems = a->invElems;
                res.invScale = a->invScale + b->invScale;
              } else if (a->invElems) {
                res.invElems = a->invElems;
                res.invScale = a->invScale;
              } else {
                res.invElems = b->invElems;
                res.invScale = b->invScale;
              }
              if (res.invScale == 0) res.invElems = nullptr;
              return res;
            }
          }
          return std::nullopt;
        };

        struct VagCand {
          const llvm::CallInst* call;
          Value base;
          uint32_t constBytes;
          Value invElems;
          uint64_t invByteScale;
          uint32_t outerStride;
          uint32_t innerStride;
          bool isInner;
        };
        auto matchVagCand = [&](const llvm::CallInst* call,
                                const llvm::PHINode* innerIV,
                                const std::unordered_set<const llvm::PHINode*>* inShadows,
                                bool isInner) -> std::optional<VagCand> {
          if (!call || !call->getCalledFunction()) return std::nullopt;
          auto fullName = call->getCalledFunction()->getName();
          if (!fullName.consume_front("llvm.hivm.")) return std::nullopt;
          bool isLoad = fullName.starts_with("vldsx1.");
          bool isStore = fullName.starts_with("vstsx1.");
          if (!isLoad && !isStore) return std::nullopt;
          auto distC = tryConstU32(call->getArgOperand(isLoad ? 2 : 3));
          if (!distC) return std::nullopt;
          uint32_t effDist = (!isLoad && fusedNarrowStore.count(call)) ? 6u : *distC;
          if (effDist == 4 || effDist == 5) return std::nullopt;
          if (!isLoad && effDist > 15) return std::nullopt;
          auto offC = tryConstU32(call->getArgOperand(isLoad ? 1 : 2));
          if (!offC) return std::nullopt;

          int64_t constBytes = static_cast<int64_t>(*offC);
          int64_t outerStride = 0;
          int64_t innerStride = 0;
          Value invElems = nullptr;
          int64_t invByteScale = 0;
          Value curPtr = call->getArgOperand(isLoad ? 0 : 1);
          for (int steps = 0; steps < 16; ++steps) {
            auto* ci = llvm::dyn_cast<llvm::Instruction>(curPtr);
            if (!ci || !outerLoopBlocks.count(ci->getParent())) break;
            if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(ci)) {
              curPtr = bc->getOperand(0);
              continue;
            }
            if (auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(ci)) {
              if (gep->getNumIndices() != 1) return std::nullopt;
              int64_t elemBytes = static_cast<int64_t>(dl.getTypeAllocSize(gep->getSourceElementType()));
              auto idx = extract2DIndex(gep->getOperand(1), innerIV, inShadows, 0);
              if (!idx) return std::nullopt;
              constBytes += idx->constElems * elemBytes;
              outerStride += idx->outerElems * elemBytes;
              innerStride += idx->innerElems * elemBytes;
              if (idx->invElems) {
                if (!invElems) {
                  invElems = idx->invElems;
                  invByteScale = idx->invScale * elemBytes;
                } else if (canon(invElems) == canon(idx->invElems)) {
                  invByteScale += idx->invScale * elemBytes;
                } else {
                  return std::nullopt;
                }
              }
              curPtr = gep->getPointerOperand();
              continue;
            }
            return std::nullopt;
          }
          if (auto* bi = llvm::dyn_cast<llvm::Instruction>(curPtr);
              bi && outerLoopBlocks.count(bi->getParent()))
            return std::nullopt;
          if (invByteScale == 0) invElems = nullptr;
          if (invByteScale < 0) return std::nullopt;
          if (constBytes < 0 || constBytes > static_cast<int64_t>(UINT32_MAX)) return std::nullopt;
          if (outerStride < 0 || outerStride > static_cast<int64_t>(UINT32_MAX)) return std::nullopt;
          if (innerStride < 0 || innerStride > static_cast<int64_t>(UINT32_MAX)) return std::nullopt;
          if (outerStride == 0 && innerStride == 0) return std::nullopt;
          return VagCand{call, curPtr, static_cast<uint32_t>(constBytes),
                         invElems, static_cast<uint64_t>(invByteScale),
                         static_cast<uint32_t>(outerStride), static_cast<uint32_t>(innerStride),
                         isInner};
        };

        std::vector<VagCand> vagCands;
        if ((options.optVfVag || (options.optVfCfg && options.nestedLoops)) &&
            allowVag && !outer->hasMidLoop) {
        // Scan inner loops first (highest priority: eliminates per-outer-iter pointer resets).
        for (size_t si = 0; si < outer->stages.size(); ++si) {
          const auto& st = outer->stages[si];
          for (const auto& inst : *st.innerBB) {
            if (auto* c = llvm::dyn_cast<llvm::CallInst>(&inst)) {
              if (auto vc = matchVagCand(c, st.innerLoop.iv, &innerShadowIVs[si], true))
                vagCands.push_back(*vc);
            }
          }
        }
        // Scan outer blocks (layer 2 only, innerStride == 0).
        auto scanOuterBlk = [&](const llvm::BasicBlock* blk) {
          if (!blk) return;
          for (const auto& inst : *blk) {
            if (auto* c = llvm::dyn_cast<llvm::CallInst>(&inst)) {
              if (auto vc = matchVagCand(c, nullptr, nullptr, false))
                vagCands.push_back(*vc);
            }
          }
        };
        scanOuterBlk(bb);
        for (const auto& st : outer->stages) {
          scanOuterBlk(st.guardPreBB);
          scanOuterBlk(st.postBB);
        }
        }

        // Compute scalar register colors written anywhere inside outerLoopBlocks
        // so we know which pre-existing scalarRA regs are safe to read directly.
        uint32_t outerWrittenScalarMask = 0;
        for (const auto* blk : outerLoopBlocks) {
          for (const auto& inst : *blk) {
            auto it = scalarRA.vregOf.find(&inst);
            if (it != scalarRA.vregOf.end()) {
              int c = scalarRA.color[it->second];
              if (c >= 0 && c < 32) outerWrittenScalarMask |= (1u << c);
            }
          }
        }

        // Step 1: Allocate hardware AGs A0..A7 for distinct (outerStride, innerStride) pairs.
        const size_t maxPb = 20u;
        struct VagAgSpec {
          uint32_t outerStride;
          uint32_t innerStride;
          int pbOuter;
          int pbInner;
          int am;
        };
        std::vector<VagAgSpec> vagAgs;
        auto findOrAllocPBConst = [&](uint32_t val, std::vector<uint32_t>& extraPb) -> int {
          if (val == 0) return 0; // S0 is hardcoded 0 in hardware
          VFWord w(val);
          for (size_t i = 0; i < pbWords.size(); ++i)
            if (pbWords[i] == w) return static_cast<int>(i + 1);
          for (size_t i = 0; i < extraPb.size(); ++i)
            if (extraPb[i] == val) return static_cast<int>(pbWords.size() + i + 1);
          if (pbWords.size() + extraPb.size() >= maxPb) return -1;
          extraPb.push_back(val);
          return static_cast<int>(pbWords.size() + extraPb.size());
        };
        std::vector<uint32_t> pendingPbConsts;
        std::vector<int> candAm(vagCands.size(), -1);
        for (size_t ci = 0; ci < vagCands.size(); ++ci) {
          const auto& vc = vagCands[ci];
          int found = -1;
          for (const auto& ag : vagAgs) {
            if (ag.outerStride == vc.outerStride && ag.innerStride == vc.innerStride) {
              found = ag.am;
              break;
            }
          }
          if (found >= 0) {
            candAm[ci] = found;
            continue;
          }
          if (vagAgs.size() >= 8) continue;
          size_t snap = pendingPbConsts.size();
          int pbO = findOrAllocPBConst(vc.outerStride, pendingPbConsts);
          int pbI = (pbO >= 0) ? findOrAllocPBConst(vc.innerStride, pendingPbConsts) : -1;
          if (pbO < 0 || pbI < 0) {
            pendingPbConsts.resize(snap);
            continue;
          }
          int am = static_cast<int>(vagAgs.size());
          vagAgs.push_back({vc.outerStride, vc.innerStride, pbO, pbI, am});
          candAm[ci] = am;
        }

        // Step 2: Deduplicate base pointers and allocate encodedSn (zero-cost reuse,
        // free scalar regs, or PB fallback for constants).
        struct BaseKey {
          bool isConst;
          uint32_t constAddr;
          Value base;
          uint32_t constBytes;
          Value invElems;
          uint64_t invByteScale;
          bool operator==(const BaseKey& o) const {
            if (isConst != o.isConst) return false;
            if (isConst) return constAddr == o.constAddr;
            return base == o.base && constBytes == o.constBytes &&
                   invElems == o.invElems && invByteScale == o.invByteScale;
          }
        };
        struct VagPtrInit {
          int ptrReg;
          Value base;
          uint32_t constBytes;
          Value invElems;
          uint64_t invByteScale;
        };
        std::vector<BaseKey> uniqBases;
        std::vector<int> uniqEncodedSn;
        std::vector<size_t> candBaseIdx(vagCands.size(), SIZE_MAX);
        for (size_t ci = 0; ci < vagCands.size(); ++ci) {
          if (candAm[ci] < 0) continue;
          const auto& vc = vagCands[ci];
          BaseKey key{};
          if (auto baseC = tryConstU32(vc.base); baseC && !vc.invElems) {
            key = {true, *baseC + vc.constBytes, nullptr, 0, nullptr, 0};
          } else {
            key = {false, 0, canon(vc.base), vc.constBytes,
                   vc.invElems ? canon(vc.invElems) : nullptr, vc.invByteScale};
          }
          size_t idx = SIZE_MAX;
          for (size_t ui = 0; ui < uniqBases.size(); ++ui) {
            if (uniqBases[ui] == key) { idx = ui; break; }
          }
          if (idx == SIZE_MAX) {
            idx = uniqBases.size();
            uniqBases.push_back(key);
            uniqEncodedSn.push_back(-1);
          }
          candBaseIdx[ci] = idx;
        }

        // First pass: zero-cost reuse for dynamic bases with constBytes==0 && !invElems.
        for (size_t ui = 0; ui < uniqBases.size(); ++ui) {
          const auto& bk = uniqBases[ui];
          if (bk.isConst || bk.constBytes != 0 || bk.invElems) continue;
          if (auto pit = argPBSlot.find(bk.base); pit != argPBSlot.end()) {
            uniqEncodedSn[ui] = pit->second;
          } else if (auto sit = scalarRA.vregOf.find(bk.base); sit != scalarRA.vregOf.end()) {
            int c = scalarRA.color[sit->second];
            if (c >= 0 && c < 28 && !((outerWrittenScalarMask >> c) & 1u))
              uniqEncodedSn[ui] = 32 + c;
          }
        }

        // Second pass: allocate free scalar regs for dynamic bases first, then constant bases
        // (falling back to PB slots for constant bases if free scalar regs run out).
        size_t vagRegCursor = availRegs.size();
        std::vector<VagPtrInit> vagPtrInits;
        for (int pass = 0; pass < 2; ++pass) {
          for (size_t ui = 0; ui < uniqBases.size(); ++ui) {
            if (uniqEncodedSn[ui] >= 0) continue;
            const auto& bk = uniqBases[ui];
            if ((pass == 0) == bk.isConst) continue;
            if (vagRegCursor > 0) {
              int ptrReg = availRegs[--vagRegCursor];
              uniqEncodedSn[ui] = 32 + ptrReg;
              if (bk.isConst) {
                vagPtrInits.push_back({ptrReg, nullptr, bk.constAddr, nullptr, 0});
              } else {
                vagPtrInits.push_back({ptrReg, bk.base, bk.constBytes, bk.invElems, bk.invByteScale});
              }
            } else if (bk.isConst) {
              int pbSlot = findOrAllocPBConst(bk.constAddr, pendingPbConsts);
              if (pbSlot >= 0) uniqEncodedSn[ui] = pbSlot;
            }
          }
        }

        // Commit vagMem for all candidates that have both a valid AG and a valid encodedSn.
        std::unordered_set<int> usedAgs;
        for (size_t ci = 0; ci < vagCands.size(); ++ci) {
          if (candAm[ci] < 0 || candBaseIdx[ci] == SIZE_MAX) continue;
          int sn = uniqEncodedSn[candBaseIdx[ci]];
          if (sn < 0) continue;
          vagMem[vagCands[ci].call] = {sn, candAm[ci]};
          usedAgs.insert(candAm[ci]);
        }

        // Propagate dead pure scalar address-calculation ops backwards across outerLoopBlocks.
        std::unordered_set<const llvm::Instruction*> outerSkipInsts;
        if (!vagMem.empty()) {
          bool grew = true;
          while (grew) {
            grew = false;
            for (const auto* blk : outerLoopBlocks) {
              for (const auto& inst : *blk) {
                if (outerSkipInsts.count(&inst) || llvm::isa<llvm::PHINode>(inst) || inst.isTerminator())
                  continue;
                if (!llvm::isa<llvm::ZExtInst>(inst) && !llvm::isa<llvm::SExtInst>(inst) &&
                    !llvm::isa<llvm::TruncInst>(inst) && !llvm::isa<llvm::BinaryOperator>(inst) &&
                    !llvm::isa<llvm::GetElementPtrInst>(inst) && !llvm::isa<llvm::BitCastInst>(inst))
                  continue;
                if (inst.use_empty()) continue;
                bool allSkipped = true;
                for (const auto* u : inst.users()) {
                  auto* ui = llvm::dyn_cast<llvm::Instruction>(u);
                  if (!ui) { allSkipped = false; break; }
                  if (outerSkipInsts.count(ui)) continue;
                  if (auto* uc = llvm::dyn_cast<llvm::CallInst>(ui); uc && vagMem.count(uc))
                    continue;
                  allSkipped = false;
                  break;
                }
                if (allSkipped) { outerSkipInsts.insert(&inst); grew = true; }
              }
            }
          }
        }

        // Remaining free scalar regs after VAG base pointers: reserve for any non-VAG
        // inner post-increment pointers, hoist outer scalar constants into the rest.
        std::vector<int> remFreeRegs(availRegs.begin(),
                                     availRegs.begin() + vagRegCursor);
        size_t maxInnerMem = 0;
        for (const auto& st : outer->stages) {
          if (st.nestedMid) {
            for (const auto& mst : st.nestedMid->stages) {
              size_t m = 0;
              for (const auto& inst : *mst.innerBB) {
                if (auto* c = llvm::dyn_cast<llvm::CallInst>(&inst); c && c->getCalledFunction()) {
                  auto n = c->getCalledFunction()->getName();
                  if (n.starts_with("llvm.hivm.vldsx1.") || n.starts_with("llvm.hivm.vstsx1.")) ++m;
                }
              }
              if (m > 0) maxInnerMem = std::max(maxInnerMem, m + 2);
            }
            continue;
          }
          size_t m = 0;
          for (const auto& inst : *st.innerBB) {
            if (auto* c = llvm::dyn_cast<llvm::CallInst>(&inst); c && c->getCalledFunction()) {
              if (vagMem.count(c)) continue;
              auto n = c->getCalledFunction()->getName();
              if (n.starts_with("llvm.hivm.vldsx1.") || n.starts_with("llvm.hivm.vstsx1.")) ++m;
            }
          }
          if (m > 0) maxInnerMem = std::max(maxInnerMem, m + 2);
        }
        size_t reserveForAutoInc = std::min<size_t>(maxInnerMem, remFreeRegs.size());
        size_t hoistBudget = remFreeRegs.size() - reserveForAutoInc;
        hoistedConst = savedHoistedConst;
        size_t nOuterHoist = 0;
        if (hoistBudget > 0 && !outer->hasMidLoop) {
          std::unordered_map<uint32_t, unsigned> constUses;
          for (const auto& st : outer->stages) {
            if (!st.nestedMid)
              collectLoopHoistConsts(st.innerBB, st.innerLoop, outerSkipInsts, false, false, constUses);
          }
          std::vector<std::pair<uint32_t, unsigned>> cands;
          for (const auto& kv : constUses) {
            if (!hoistedConst.count(kv.first)) cands.push_back(kv);
          }
          auto isTwoWord = [](uint32_t v) {
            int32_t sv = static_cast<int32_t>(v);
            return sv < -32768 || sv > 32767;
          };
          std::sort(cands.begin(), cands.end(), [&](const auto& a, const auto& b) {
            bool twA = isTwoWord(a.first), twB = isTwoWord(b.first);
            if (twA != twB) return twA > twB;
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
          });
          nOuterHoist = std::min(cands.size(), hoistBudget);
          for (size_t hi = 0; hi < nOuterHoist; ++hi) {
            int sd = remFreeRegs[hi];
            loadImm(sd, cands[hi].first);
            hoistedConst[cands[hi].first] = sd;
          }
        }
        std::vector<int> innerFreeRegs;
        for (size_t ri = nOuterHoist; ri < remFreeRegs.size(); ++ri)
          innerFreeRegs.push_back(remFreeRegs[ri]);

        // Identify dead outer shadow IVs (all users except their own step inst are skipped).
        std::unordered_set<const llvm::PHINode*> deadOuterShadows;
        if (!outerShadowIVs.empty()) {
          for (const auto* siv : outerShadowIVs) {
            int backIdx = siv->getBasicBlockIndex(outer->latch);
            if (backIdx < 0) continue;
            auto* stepInst = llvm::dyn_cast<llvm::Instruction>(siv->getIncomingValue(backIdx));
            if (!stepInst) continue;
            bool used = false;
            for (const auto* u : siv->users()) {
              if (u == stepInst) continue;
              if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && outerSkipInsts.count(ui)) continue;
              used = true;
              break;
            }
            if (!used) {
              for (const auto* u : stepInst->users()) {
                if (u == siv) continue;
                if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && outerSkipInsts.count(ui)) continue;
                used = true;
                break;
              }
            }
            if (!used) {
              deadOuterShadows.insert(siv);
              outerSkipInsts.insert(stepInst);
            }
          }
        }

        bool outerIvUsed = false;
        for (const auto* u : outer->iv->users()) {
          if (u == outer->ivNext) continue;
          if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && outerSkipInsts.count(ui)) continue;
          outerIvUsed = true; break;
        }
        bool outerIvNextUsed = false;
        for (const auto* u : outer->ivNext->users()) {
          if (u == outer->iv || u == outer->cmp) continue;
          if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && outerSkipInsts.count(ui)) continue;
          outerIvNextUsed = true; break;
        }
        const llvm::PHINode* skipOuterIv = (!outerIvUsed && !outerIvNextUsed) ? outer->iv : nullptr;
        const auto* deadOuterSet = deadOuterShadows.empty() ? nullptr : &deadOuterShadows;

        auto isInnerIvDead = [&](const InnerStage& st) -> bool {
          for (const auto* u : st.innerLoop.iv->users()) {
            if (u == st.innerLoop.ivNext) continue;
            if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && outerSkipInsts.count(ui)) continue;
            return false;
          }
          for (const auto* u : st.innerLoop.ivNext->users()) {
            if (u == st.innerLoop.iv || u == st.innerLoop.cmp) continue;
            if (auto* ui = llvm::dyn_cast<llvm::Instruction>(u); ui && outerSkipInsts.count(ui)) continue;
            return false;
          }
          return true;
        };

        auto emitBlockBody = [&](const llvm::BasicBlock* blk, bool isLatch) {
          for (const auto& inst : *blk) {
            if (llvm::isa<llvm::PHINode>(inst) || inst.isTerminator()) continue;
            if (outerSkipInsts.count(&inst)) continue;
            if (isLatch && &inst == outer->cmp) continue;
            if (isLatch && &inst == outer->ivNext && !outerIvUsed && !outerIvNextUsed) continue;
            if (auto* call = llvm::dyn_cast<llvm::CallInst>(&inst)) lowerCall(*call);
            else if (classifyDef(inst) == Bank::Scalar) lowerScalarInst(inst);
            else if (isVecPromotedScalarFP(&inst)) lowerScalarFP(inst);
            else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&inst)) lowerVectorSelect(*sel);
            else if (llvm::isa<llvm::BitCastInst>(inst) || llvm::isa<llvm::ZExtInst>(inst) ||
                     llvm::isa<llvm::TruncInst>(inst) || llvm::isa<llvm::PtrToIntInst>(inst) ||
                     llvm::isa<llvm::IntToPtrInst>(inst) || llvm::isa<llvm::GetElementPtrInst>(inst))
              continue;
            else check(false, "CFG VF: unsupported instruction " + std::string(inst.getOpcodeName()));
          }
        };

        if (!hasVloopExitClobber(bb, outer->latch, outer->exitBB, skipOuterIv, deadOuterSet)) {
        // Commit pending PB constants and emit VAG + base pointer setup ONCE before outer VLOOPV2.
        if (!vagMem.empty()) {
          for (uint32_t v : pendingPbConsts) pbWords.push_back(v);
          for (const auto& ag : vagAgs) {
            if (!usedAgs.count(ag.am)) continue;
            emit("VAG", {ag.pbOuter, ag.pbInner, 0, 0, ag.am});
          }
          for (const auto& pi : vagPtrInits) {
            if (!pi.base) {
              loadImm(pi.ptrReg, pi.constBytes);
            } else {
              int baseSN = sSrc(pi.base, 28);
              if (pi.constBytes == 0) {
                if (baseSN != 64 + 2 * pi.ptrReg) emit("SMOV", {pi.ptrReg, baseSN, 1});
              } else if (pi.constBytes < 256) {
                emit("SADDI_B32", {pi.ptrReg, baseSN, static_cast<int64_t>(pi.constBytes)});
              } else {
                loadImm(29, pi.constBytes);
                emit("SADD_B32", {pi.ptrReg, baseSN, 64 + 2 * 29});
              }
              if (pi.invElems && pi.invByteScale > 0) {
                int invSN = sSrc(pi.invElems, 28);
                int termSN = invSN;
                if (pi.invByteScale != 1) {
                  if ((pi.invByteScale & (pi.invByteScale - 1)) == 0) {
                    emit("SSHLI_B32", {29, invSN, static_cast<int64_t>(__builtin_ctzll(pi.invByteScale))});
                    termSN = 64 + 2 * 29;
                  } else if (pi.invByteScale < 256) {
                    emit("SMULI_B32", {29, invSN, static_cast<int64_t>(pi.invByteScale)});
                    termSN = 64 + 2 * 29;
                  } else {
                    loadImm(30, static_cast<uint32_t>(pi.invByteScale));
                    emit("SMUL_B32", {29, invSN, 64 + 2 * 30});
                    termSN = 64 + 2 * 29;
                  }
                }
                emit("SADD_B32", {pi.ptrReg, 64 + 2 * pi.ptrReg, termSN});
              }
            }
          }
          scratch29Val.reset();
        }
        int snOuterTrip = sSrc(outer->tripCount, 28);
        size_t outerVloopPos = curWord();
        emit("VLOOPV2", {snOuterTrip, 1, vloopLayer, outerVloopLast});
        size_t outerBodyStart = curWord();
        size_t outerBrBefore = branchEmitCount;

        // Emit outer header instructions.
        emitBlockBody(bb, false);

        bool allInnerOk = true;
        const llvm::BasicBlock* prevBB = bb;
        for (size_t si = 0; si < outer->stages.size(); ++si) {
          const auto& st = outer->stages[si];
          int vloopLast = (si + 1 == outer->stages.size()) ? 1 : 0;
          if (st.nestedMid) {
            emitEdgeCopies(prevBB, st.innerBB);
            if (!tryEmitOuterLoop(st.innerBB, *st.nestedMid, st.nestedMidIdx,
                                  /*vloopLayer=*/2, /*outerVloopLast=*/vloopLast,
                                  innerFreeRegs, /*allowVag=*/false, /*emitExit=*/false,
                                  nullptr)) {
              allInnerOk = false;
              break;
            }
            emitEdgeCopies(st.nestedMid->latch, st.postBB);
          } else {
            const llvm::PHINode* skipInnerIv = isInnerIvDead(st) ? st.innerLoop.iv : nullptr;
            if (st.guardPreBB) {
              emitBlockBody(st.guardPreBB, false);
              emitEdgeCopies(st.guardPreBB, st.innerBB, skipInnerIv);
            } else {
              emitEdgeCopies(prevBB, st.innerBB, skipInnerIv);
            }
            if (!emitSimpleLoop(st.innerBB, st.innerLoop, true, innerFreeRegs, vloopLast)) {
              allInnerOk = false;
              break;
            }
            if (st.midBB) {
              emitEdgeCopies(st.innerBB, st.midBB);
              emitEdgeCopies(st.midBB, st.postBB);
            } else if (st.isGuarded && !st.guardPhiMap.empty()) {
              emitEdgeCopies(st.innerBB, st.postBB, nullptr, nullptr, &st.guardPhiMap);
            } else {
              emitEdgeCopies(st.innerBB, st.postBB);
            }
          }
          bool isLatch = (si + 1 == outer->stages.size());
          emitBlockBody(st.postBB, isLatch);
          prevBB = st.postBB;
        }
        if (allInnerOk) {
          emitEdgeCopies(outer->latch, bb, skipOuterIv, deadOuterSet);
          size_t outerBodyLen = curWord() - outerBodyStart;
          hoistedConst = savedHoistedConst;
          vagMem = savedVagMem;
          if (branchEmitCount == outerBrBefore && outerBodyLen >= 1 && outerBodyLen <= 8191) {
            patchWord(outerVloopPos, "VLOOPV2",
                      {snOuterTrip, static_cast<int64_t>(outerBodyLen), vloopLayer, outerVloopLast});
            if (emitExit) {
              if (exitGuardPhiMap && !exitGuardPhiMap->empty())
                emitEdgeCopies(outer->latch, outer->exitBB, nullptr, nullptr, exitGuardPhiMap);
              else
                emitEdgeCopies(outer->latch, outer->exitBB);
              const llvm::BasicBlock* afterLatch =
                  (hdrBi + outer->skipBlocks + 1 < rpo.size()) ? rpo[hdrBi + outer->skipBlocks + 1] : nullptr;
              if (outer->exitBB != afterLatch) emitJumpTo(outer->exitBB);
            }
            return true;
          }
        }
        }
        hoistedConst = savedHoistedConst;
        vagMem = savedVagMem;
        pbWords.resize(outerPbSize);
        code.resize(outerStartWord * 4);
        return false;
    };

    for (size_t bi = 0; bi < rpo.size(); ++bi) {
      const auto* bb = rpo[bi];
      const llvm::BasicBlock* nextBB = (bi + 1 < rpo.size()) ? rpo[bi + 1] : nullptr;
      bbStart[bb] = curWord();
      bbStored.clear();
      scratch29Val.reset();
      scratchP7.reset();
      scratchP0.reset();

      if (auto outer = matchOuterLoop(bb, bi)) {
        int layer = outer->hasMidLoop ? 0 : 2;
        if (tryEmitOuterLoop(bb, *outer, bi, layer, 1, loopFreeScalarRegs,
                             !outer->hasMidLoop, true, nullptr)) {
          bi += outer->skipBlocks;
          continue;
        }
      }

      auto loop = matchSimpleLoop(bb);
      if (loop) {
        if (emitSimpleLoop(bb, *loop, false, loopFreeScalarRegs)) {
          emitEdgeCopies(bb, loop->exitBB);
          if (loop->exitBB != nextBB) emitJumpTo(loop->exitBB);
          continue;
        }
        code.resize(bbStart[bb] * 4);
      }

      size_t bbBodyStart = curWord();
      size_t bbBrBefore = branchEmitCount;
      for (const auto& inst : *bb) {
        if (llvm::isa<llvm::PHINode>(inst) || inst.isTerminator()) continue;
        if (auto* call = llvm::dyn_cast<llvm::CallInst>(&inst)) lowerCall(*call);
        else if (classifyDef(inst) == Bank::Scalar) lowerScalarInst(inst);
        else if (isVecPromotedScalarFP(&inst)) lowerScalarFP(inst);
        else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&inst)) lowerVectorSelect(*sel);
        else if (llvm::isa<llvm::BitCastInst>(inst) || llvm::isa<llvm::ZExtInst>(inst) ||
                 llvm::isa<llvm::TruncInst>(inst) || llvm::isa<llvm::PtrToIntInst>(inst) ||
                 llvm::isa<llvm::IntToPtrInst>(inst) || llvm::isa<llvm::GetElementPtrInst>(inst))
          continue;
        else check(false, "CFG VF: unsupported instruction " + std::string(inst.getOpcodeName()));
      }
      if (options.scheduleBlocks && branchEmitCount == bbBrBefore) {
        size_t bbBodyLen = curWord() - bbBodyStart;
        if (bbBodyLen >= 2) {
          std::vector<uint8_t> body(code.begin() + 4 * bbBodyStart, code.end());
          scheduleVectorLoopBody(body);
          std::copy(body.begin(), body.end(), code.begin() + 4 * bbBodyStart);
        }
      }

      const auto* term = bb->getTerminator();
      if (llvm::isa<llvm::ReturnInst>(term)) {
        if (nextBB != nullptr || !edgeTasks.empty()) emitJumpTo(nullptr);
      } else if (auto* br = llvm::dyn_cast<llvm::BranchInst>(term)) {
        if (!br->isConditional()) {
          const auto* succ = br->getSuccessor(0);
          emitEdgeCopies(bb, succ);
          if (succ != nextBB) emitJumpTo(succ);
        } else {
          const auto* tBB = br->getSuccessor(0);
          const auto* fBB = br->getSuccessor(1);
          if (auto c = tryConstU32(br->getCondition())) {
            const auto* succ = (*c != 0) ? tBB : fBB;
            emitEdgeCopies(bb, succ);
            if (succ != nextBB) emitJumpTo(succ);
          } else {
            // Elide top-level zero-trip guard around a hardware VLOOPV2 outer loop
            // when the preheader has no memory/sync side effects and exitBB's PHIs
            // match the outer loop header's PHIs.
            bool elidedTopGuard = false;
            if (options.nestedLoops && options.optVfCfg && bi + 3 < rpo.size()) {
              const auto* preBB = rpo[bi + 1];
              const auto* loopHdr = rpo[bi + 2];
              bool skipOnTrue = false;
              const llvm::BasicBlock* exitBB = nullptr;
              if (fBB == preBB) { skipOnTrue = true; exitBB = tBB; }
              else if (tBB == preBB) { skipOnTrue = false; exitBB = fBB; }
              if (exitBB && preBB->getSinglePredecessor() == bb && preBB->phis().empty()) {
                auto* preBr = llvm::dyn_cast<llvm::BranchInst>(preBB->getTerminator());
                bool prePure = (preBr && !preBr->isConditional() && preBr->getSuccessor(0) == loopHdr);
                if (prePure) {
                  for (const auto& pi : *preBB) {
                    if (pi.isTerminator()) continue;
                    if (pi.mayReadOrWriteMemory()) { prePure = false; break; }
                    if (auto* ci = llvm::dyn_cast<llvm::CallInst>(&pi); ci && ci->getCalledFunction()) {
                      auto nm = ci->getCalledFunction()->getName();
                      if (nm.contains("vld") || nm.contains("vst") || nm.contains("vgather") ||
                          nm.contains("bar") || nm.contains("BAR") || nm.contains("FLAG")) {
                        prePure = false; break;
                      }
                    }
                  }
                }
                if (prePure) {
                  if (auto outer = matchOuterLoop(loopHdr, bi + 2);
                      outer && outer->exitBB == exitBB) {
                    auto* gCmp = llvm::dyn_cast<llvm::ICmpInst>(br->getCondition());
                    bool validGuard = false;
                    if (gCmp) {
                      Value lhs = gCmp->getOperand(0), rhs = gCmp->getOperand(1);
                      auto pred = gCmp->getPredicate();
                      if (rhs == outer->tripCount) {
                        std::swap(lhs, rhs);
                        pred = llvm::ICmpInst::getSwappedPredicate(pred);
                      }
                      auto* zeroC = llvm::dyn_cast<llvm::ConstantInt>(rhs);
                      if (lhs == outer->tripCount && zeroC && zeroC->isZero()) {
                        validGuard =
                            (skipOnTrue && pred == llvm::CmpInst::ICMP_EQ) ||
                            (!skipOnTrue && (pred == llvm::CmpInst::ICMP_NE ||
                                             pred == llvm::CmpInst::ICMP_UGT ||
                                             pred == llvm::CmpInst::ICMP_SGT));
                      }
                    }
                    if (validGuard) {
                      unsigned exPreds = 0;
                      bool hasCur = false, hasLatch = false;
                      for (const auto* p : llvm::predecessors(exitBB)) {
                        ++exPreds;
                        if (p == bb) hasCur = true;
                        else if (p == outer->latch) hasLatch = true;
                      }
                      std::unordered_map<const llvm::PHINode*, const llvm::PHINode*> topPhiMap;
                      bool phisOk = (exPreds == 2 && hasCur && hasLatch);
                      if (phisOk) {
                        for (const auto& ephi : exitBB->phis()) {
                          int cIdx = ephi.getBasicBlockIndex(bb);
                          int lIdx = ephi.getBasicBlockIndex(outer->latch);
                          if (cIdx < 0 || lIdx < 0) { phisOk = false; break; }
                          Value initV = canon(ephi.getIncomingValue(cIdx));
                          Value finalV = canon(ephi.getIncomingValue(lIdx));
                          if (initV == finalV) continue;
                          const llvm::PHINode* matchHdrPhi = nullptr;
                          for (const auto& hphi : loopHdr->phis()) {
                            if (&hphi == outer->iv) continue;
                            int pIdx = hphi.getBasicBlockIndex(preBB);
                            int bIdx = hphi.getBasicBlockIndex(outer->latch);
                            if (pIdx < 0 || bIdx < 0) continue;
                            if (canon(hphi.getIncomingValue(pIdx)) == initV &&
                                canon(hphi.getIncomingValue(bIdx)) == finalV) {
                              matchHdrPhi = &hphi;
                              break;
                            }
                          }
                          if (!matchHdrPhi) { phisOk = false; break; }
                          topPhiMap[&ephi] = matchHdrPhi;
                        }
                      }
                      if (phisOk) {
                        size_t snapWord = curWord();
                        size_t snapPb = pbWords.size();
                        bbStart[preBB] = curWord();
                        for (const auto& pi : *preBB) {
                          if (llvm::isa<llvm::PHINode>(pi) || pi.isTerminator()) continue;
                          if (auto* call = llvm::dyn_cast<llvm::CallInst>(&pi)) lowerCall(*call);
                          else if (classifyDef(pi) == Bank::Scalar) lowerScalarInst(pi);
                          else if (isVecPromotedScalarFP(&pi)) lowerScalarFP(pi);
                          else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&pi)) lowerVectorSelect(*sel);
                          else if (llvm::isa<llvm::BitCastInst>(pi) || llvm::isa<llvm::ZExtInst>(pi) ||
                                   llvm::isa<llvm::TruncInst>(pi) || llvm::isa<llvm::PtrToIntInst>(pi) ||
                                   llvm::isa<llvm::IntToPtrInst>(pi) || llvm::isa<llvm::GetElementPtrInst>(pi))
                            continue;
                          else check(false, "CFG VF: unsupported preheader instruction");
                        }
                        emitEdgeCopies(preBB, loopHdr);
                        bbStart[loopHdr] = curWord();
                        int layer = outer->hasMidLoop ? 0 : 2;
                        if (tryEmitOuterLoop(loopHdr, *outer, bi + 2, layer, 1,
                                             loopFreeScalarRegs, !outer->hasMidLoop,
                                             true, &topPhiMap)) {
                          bi += 2 + outer->skipBlocks;
                          elidedTopGuard = true;
                        } else {
                          pbWords.resize(snapPb);
                          code.resize(snapWord * 4);
                        }
                      }
                    }
                  }
                }
              }
            }
            if (elidedTopGuard) continue;
            int sn = sSrc(br->getCondition(), 28);
            int edgeIdx = -1;
            if (needsEdgeCopies(bb, tBB)) {
              edgeIdx = static_cast<int>(edgeTasks.size());
              edgeTasks.push_back({bb, tBB});
            }
            emitCondJump("SCBZI_U32_NE", "SCBZI_U32_EQ", sn, edgeIdx >= 0 ? nullptr : tBB, edgeIdx);
            emitEdgeCopies(bb, fBB);
            if (fBB != nextBB) emitJumpTo(fBB);
          }
        }
      } else {
        check(false, "CFG VF: unsupported terminator");
      }
    }

    for (const auto& task : edgeTasks) {
      edgeStarts.push_back(curWord());
      emitEdgeCopies(task.from, task.to);
      emitJumpTo(task.to);
    }

    size_t sendWord = curWord();
    emit("SEND", {});

    for (const auto& fx : fixups) {
      size_t dstWord = fx.edgeBlockIdx >= 0 ? edgeStarts[fx.edgeBlockIdx]
                     : fx.targetBB ? bbStart.at(fx.targetBB) : sendWord;
      int64_t delta = static_cast<int64_t>(dstWord) - static_cast<int64_t>(fx.wordIdx);
      if (fx.isCond) {
        if (delta < -512 || delta > 511) return false;
        patchWord(fx.wordIdx, fx.opc, {fx.sn, delta});
      } else {
        check(delta >= -32768 && delta <= 32767, "CFG VF: SJUMPI offset out of range");
        patchWord(fx.wordIdx, "SJUMPI", {delta});
      }
    }
    return true;
  }

public:
  CFGVectorSelector(const llvm::Function& f, const std::vector<VFWord>& a,
                    const llvm::CallInst* c, VFOptions opts = {})
      : fn(f), args(a), callSite(c), options(opts), dl(f.getParent()->getDataLayout()),
        f32(llvm::FixedVectorType::get(llvm::Type::getFloatTy(f.getContext()), 64)),
        s32(llvm::FixedVectorType::get(llvm::Type::getInt32Ty(f.getContext()), 64)),
        f16(llvm::FixedVectorType::get(llvm::Type::getHalfTy(f.getContext()), 128)),
        bf16(llvm::FixedVectorType::get(llvm::Type::getBFloatTy(f.getContext()), 128)),
        s16(llvm::FixedVectorType::get(llvm::Type::getInt16Ty(f.getContext()), 128)),
        s8(llvm::FixedVectorType::get(llvm::Type::getInt8Ty(f.getContext()), 256)),
        pred(llvm::FixedVectorType::get(llvm::Type::getInt1Ty(f.getContext()), 256)) {
    vecRA.maxRegs = 32; vecRA.regBase = 0;
    predRA.maxRegs = 7; predRA.regBase = 1;
    scalarRA.maxRegs = 28; scalarRA.regBase = 0;
  }

  std::pair<std::vector<uint8_t>, std::vector<VFWord>> run() {
    check(!fn.empty() && fn.getReturnType()->isVoidTy() && args.size() == fn.arg_size(),
          "CFG VF: invalid signature");

    for (const auto& arg : fn.args()) {
      unsigned idx = arg.getArgNo();
      if (callSite && idx < callSite->arg_size() && !arg.getType()->isPointerTy()) {
        if (auto* c = llvm::dyn_cast<llvm::Constant>(callSite->getArgOperand(idx))) {
          if (c->getType() == arg.getType()) {
            constArgMap[&arg] = c;
            continue;
          }
        }
      }
      if (std::holds_alternative<uint32_t>(args[idx])) {
        staticPtrArgs[&arg] = std::get<uint32_t>(args[idx]);
      } else if (arg.getType()->isIntegerTy(64)) {
        auto [lo, hi] = allocPBSlotPair(args[idx]);
        argPBSlot[&arg] = lo;
        argPBHiSlot[&arg] = hi;
      } else {
        argPBSlot[&arg] = allocPBSlot(args[idx]);
      }
    }
    if (pbWords.empty()) pbWords.push_back(uint32_t(0));

    llvm::ReversePostOrderTraversal<const llvm::Function*> rpot(&fn);
    for (const auto* bb : rpot) {
      bbIndex[bb] = rpo.size();
      rpo.push_back(bb);
    }

    // Identify narrow counted-loop induction variables whose trip count fits
    // within their integer bit-width, so zext/trunc/mask operations are no-ops.
    for (const auto* bb : rpo) {
      if (auto loop = matchSimpleLoop(bb)) {
        unsigned bits = loop->iv->getType()->getIntegerBitWidth();
        if (bits < 32) {
          bool fits = false;
          if (auto tc = tryConstU32(loop->tripCount); tc && *tc <= ((1u << bits) - 1u))
            fits = true;
          else if (options.foldMemOffsets && loop->tripCount &&
                   loop->tripCount->getType()->isIntegerTy() &&
                   loop->tripCount->getType()->getIntegerBitWidth() <= bits)
            fits = true;
          if (fits) {
            boundedZeroExt[loop->iv] = bits;
            boundedZeroExt[loop->ivNext] = bits;
          }
        }
      }
      if (options.optVfCfg) {
        for (const auto& phi : bb->phis()) {
          if (!phi.getType()->isIntegerTy() || phi.getNumIncomingValues() != 2) continue;
          unsigned bits = phi.getType()->getIntegerBitWidth();
          if (bits >= 32 || boundedZeroExt.count(&phi)) continue;
          int zeroIdx = -1;
          for (unsigned i = 0; i < 2; ++i) {
            if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(phi.getIncomingValue(i));
                ci && ci->isZero()) {
              zeroIdx = static_cast<int>(i);
              break;
            }
          }
          if (zeroIdx < 0) continue;
          int backIdx = 1 - zeroIdx;
          const llvm::BasicBlock* latch = phi.getIncomingBlock(backIdx);
          auto* add = llvm::dyn_cast<llvm::BinaryOperator>(phi.getIncomingValue(backIdx));
          if (!add || add->getOpcode() != llvm::Instruction::Add) continue;
          Value a0 = add->getOperand(0), a1 = add->getOperand(1);
          bool stepOne = false;
          if (a0 == &phi) {
            if (auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(a1); c1 && c1->isOne()) stepOne = true;
          } else if (a1 == &phi) {
            if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(a0); c0 && c0->isOne()) stepOne = true;
          }
          if (!stepOne) continue;
          auto* br = llvm::dyn_cast<llvm::BranchInst>(latch->getTerminator());
          if (!br || !br->isConditional()) continue;
          if (br->getSuccessor(0) != bb && br->getSuccessor(1) != bb) continue;
          auto* cmp = llvm::dyn_cast<llvm::ICmpInst>(br->getCondition());
          if (!cmp) continue;
          Value lhs = cmp->getOperand(0), rhs = cmp->getOperand(1);
          auto pred = cmp->getPredicate();
          if (rhs == add) { std::swap(lhs, rhs); pred = llvm::ICmpInst::getSwappedPredicate(pred); }
          if (lhs != add) continue;
          if (pred == llvm::ICmpInst::ICMP_EQ || pred == llvm::ICmpInst::ICMP_NE ||
              pred == llvm::ICmpInst::ICMP_ULT) {
            if (auto tc = tryConstU32(rhs); tc && *tc <= ((1u << bits) - 1u)) {
              boundedZeroExt[&phi] = bits;
              boundedZeroExt[add] = bits;
            }
          }
        }
      }
    }

    // Fuse vpack.x.v128i16(src16, 0) + vstsx1.v256i8(packed, ptr, off, 0, 0, pset.b8(8))
    // into VSTI(src16, ..., dist=6, PUNPACK(pset.b8(8))) when --opt-vf-cfg is enabled.
    fusedPackB16.clear();
    fusedNarrowStore.clear();
    fusedNarrowPred.clear();
    if (options.optVfCfg) {
      std::unordered_map<const llvm::CallInst*, std::vector<std::pair<const llvm::CallInst*, const llvm::CallInst*>>> byPred;
      for (const auto* bb : rpo) {
        for (const auto& inst : *bb) {
          auto* st = llvm::dyn_cast<llvm::CallInst>(&inst);
          if (!st || !st->getCalledFunction() || st->getCalledFunction()->getName() != "llvm.hivm.vstsx1.v256i8")
            continue;
          auto distC = tryConstU32(st->getArgOperand(3));
          if (!distC || *distC != 0) continue;
          auto* pset = llvm::dyn_cast<llvm::CallInst>(canon(st->getArgOperand(5)));
          if (!pset || !pset->getCalledFunction() || pset->getCalledFunction()->getName() != "llvm.hivm.pset.b8")
            continue;
          auto patC = tryConstU32(pset->getArgOperand(0));
          if (!patC || *patC != 8) continue;
          const llvm::Value* val = st->getArgOperand(0);
          while (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(val)) val = bc->getOperand(0);
          auto* pack = llvm::dyn_cast<llvm::CallInst>(val);
          if (!pack || !pack->getCalledFunction() || pack->getCalledFunction()->getName() != "llvm.hivm.vpack.x.v128i16")
            continue;
          auto halfC = tryConstU32(pack->getArgOperand(1));
          if (!halfC || *halfC != 0) continue;
          // Ensure pack is only consumed by this store (directly or via single-use bitcast).
          bool singleStore = false;
          if (pack->hasOneUse()) {
            const llvm::User* u = *pack->user_begin();
            if (u == st) singleStore = true;
            else if (auto* bc = llvm::dyn_cast<llvm::BitCastInst>(u); bc && bc->hasOneUse() && *bc->user_begin() == st)
              singleStore = true;
          }
          if (!singleStore) continue;
          byPred[pset].push_back({st, pack});
        }
      }
      for (const auto& [pset, pairs] : byPred) {
        if (pset->getNumUses() == pairs.size()) {
          fusedNarrowPred.insert(pset);
          for (auto [st, pack] : pairs) {
            fusedNarrowStore.insert(st);
            fusedPackB16.insert(pack);
          }
        }
      }
    }

    if (!allocateBank(Bank::Pred, predRA)) {
      rematPreds = true;
      predRA.maxRegs = 6;
      check(allocateBank(Bank::Pred, predRA), "CFG VF: predicate register exhaustion");
      for (auto* bb : rpo) {
        for (const auto& inst : *bb) {
          if (isRematPred(&inst)) {
            auto* c = llvm::dyn_cast<llvm::CallInst>(&inst);
            if (c && c->getCalledFunction() &&
                c->getCalledFunction()->getName().starts_with("llvm.hivm.vcmp."))
              rematPredUsesVecScratch = true;
          }
        }
      }
      if (rematPredUsesVecScratch) vecRA.maxRegs = 30;
    }
    // Identify entry-block all-true pset.b32(0) whose physical pred reg is never overwritten.
    uniqueEntryAllTrueB32.clear();
    if (!predRA.color.empty() && !rpo.empty()) {
      std::array<int, 8> colorCnt{};
      for (int c : predRA.color)
        if (c >= 0 && c < 8) ++colorCnt[c];
      for (const auto& inst : *rpo[0]) {
        if (isAllTrueB32Pred(&inst)) {
          auto it = predRA.vregOf.find(&inst);
          if (it != predRA.vregOf.end() && colorCnt[predRA.color[it->second]] == 1)
            uniqueEntryAllTrueB32.insert(&inst);
        }
      }
    }
    auto assignScalarFPScratchRegs = [&](int scratchUpper) -> bool {
      scalarFPScratchReg.clear();
      const size_t nV = vecRA.valOf.size();
      const size_t nWords = (nV + 63) / 64;
      for (size_t bi = 0; bi < rpo.size(); ++bi) {
        const auto* bb = rpo[bi];
        bool bbNeedsScratch = false;
        for (const auto& inst : *bb) {
          auto* bin = llvm::dyn_cast<llvm::BinaryOperator>(&inst);
          if (!bin || !bin->getType()->isFloatTy()) continue;
          auto opc = bin->getOpcode();
          if (opc != llvm::Instruction::FSub && opc != llvm::Instruction::FDiv) continue;
          Value a = canon(bin->getOperand(0)), b = canon(bin->getOperand(1));
          bool aVec = vecRA.vregOf.count(a) > 0;
          bool bVec = vecRA.vregOf.count(b) > 0;
          if (opc == llvm::Instruction::FSub && !bVec && tryConstU32(b).has_value()) continue;
          if (aVec && bVec) continue;
          int vd = vDst(&inst);
          if (aVec && !bVec && vd != vecRA.color[vecRA.vregOf.at(a)]) continue;
          if (!aVec && bVec && vd != vecRA.color[vecRA.vregOf.at(b)]) continue;
          bbNeedsScratch = true;
          break;
        }
        if (!bbNeedsScratch) continue;
        std::vector<uint64_t> live(nWords, 0);
        auto setBit = [](std::vector<uint64_t>& bs, int id) { bs[id / 64] |= (1ULL << (id % 64)); };
        auto clrBit = [](std::vector<uint64_t>& bs, int id) { bs[id / 64] &= ~(1ULL << (id % 64)); };
        for (const auto* succ : llvm::successors(bb)) {
          auto sit = bbIndex.find(succ);
          if (sit == bbIndex.end()) continue;
          size_t si = sit->second;
          for (size_t w = 0; w < nWords; ++w)
            live[w] |= (vecRA.liveIn[si][w] & ~vecRA.phiDef[si][w]);
          for (const auto& phi : succ->phis()) {
            int idx = phi.getBasicBlockIndex(bb);
            if (idx >= 0) {
              auto it = vecRA.vregOf.find(canon(phi.getIncomingValue(idx)));
              if (it != vecRA.vregOf.end()) setBit(live, it->second);
            }
          }
        }
        for (auto it = bb->rbegin(); it != bb->rend(); ++it) {
          const auto& inst = *it;
          if (llvm::isa<llvm::PHINode>(inst)) continue;
          if (auto* bin = llvm::dyn_cast<llvm::BinaryOperator>(&inst);
              bin && bin->getType()->isFloatTy() &&
              (bin->getOpcode() == llvm::Instruction::FSub ||
               bin->getOpcode() == llvm::Instruction::FDiv)) {
            Value a = canon(bin->getOperand(0)), b = canon(bin->getOperand(1));
            bool aVec = vecRA.vregOf.count(a) > 0;
            bool bVec = vecRA.vregOf.count(b) > 0;
            bool foldSub = (bin->getOpcode() == llvm::Instruction::FSub && !bVec && tryConstU32(b).has_value());
            if (!foldSub && !(aVec && bVec)) {
              int vd = vDst(&inst);
              bool needTmp = (!aVec && !bVec) ||
                             (aVec && !bVec && vd == vecRA.color[vecRA.vregOf.at(a)]) ||
                             (!aVec && bVec && vd == vecRA.color[vecRA.vregOf.at(b)]);
              if (needTmp) {
                uint32_t busy = (1u << vd);
                if (aVec) busy |= (1u << vecRA.color[vecRA.vregOf.at(a)]);
                if (bVec) busy |= (1u << vecRA.color[vecRA.vregOf.at(b)]);
                for (size_t w = 0; w < nWords; ++w) {
                  uint64_t bits = live[w];
                  while (bits) {
                    int v = static_cast<int>(w * 64) + __builtin_ctzll(bits);
                    bits &= bits - 1;
                    if (vecRA.color[v] >= 0) busy |= (1u << vecRA.color[v]);
                  }
                }
                int pick = -1;
                for (int r = scratchUpper - 1; r >= 0; --r) {
                  if (!((busy >> r) & 1u)) { pick = r; break; }
                }
                if (pick < 0) return false;
                scalarFPScratchReg[&inst] = pick;
              }
            }
          }
          if (auto dit = vecRA.vregOf.find(&inst); dit != vecRA.vregOf.end())
            clrBit(live, dit->second);
          for (const auto& op : inst.operands()) {
            auto uit = vecRA.vregOf.find(canon(op.get()));
            if (uit != vecRA.vregOf.end()) setBit(live, uit->second);
          }
        }
      }
      return true;
    };
    auto allocVecAndScratch = [&]() -> bool {
      if (!allocateBank(Bank::Vec, vecRA)) return false;
      if (assignScalarFPScratchRegs(vecRA.maxRegs)) return true;
      if (vecRA.maxRegs > 1) {
        int scratchReg = vecRA.maxRegs - 1;
        vecRA.maxRegs = scratchReg;
        if (!allocateBank(Bank::Vec, vecRA)) return false;
        return assignScalarFPScratchRegs(scratchReg + 1);
      }
      return false;
    };
    if (!allocVecAndScratch()) {
      rematBroadcasts = true;
      vecRA.maxRegs = 30;
      if (!allocVecAndScratch()) {
        rematReadonlyLoads = true;
        vecRA.maxRegs = 30;
        check(allocVecAndScratch(), "CFG VF: vector register exhaustion");
      }
    }
    if (!allocateBank(Bank::Scalar, scalarRA)) {
      rematScalarConstOff = true;
      check(allocateBank(Bank::Scalar, scalarRA), "CFG VF: scalar register exhaustion");
    }
    uint32_t usedVecMask = 0;
    for (int c : vecRA.color)
      if (c >= 0 && c < 32) usedVecMask |= (1u << c);
    for (const auto& kv : scalarFPScratchReg)
      if (kv.second >= 0 && kv.second < 32) usedVecMask |= (1u << kv.second);
    freeVecRegs.clear();
    for (int r = 0; r < vecRA.maxRegs; ++r)
      if (!((usedVecMask >> r) & 1u)) freeVecRegs.push_back(r);
    uint32_t usedScalarMask = 0;
    for (int c : scalarRA.color)
      if (c >= 0 && c < 28) usedScalarMask |= (1u << c);
    freeScalarRegs.clear();
    for (int r = 0; r < 28; ++r)
      if (!((usedScalarMask >> r) & 1u)) freeScalarRegs.push_back(r);

    // Save base PB size in case emitAll(false) fails and retries emitAll(true).
    size_t basePbSize = pbWords.size();
    if (!emitAll(false)) {
      pbWords.resize(basePbSize);
      check(emitAll(true), "CFG VF: failed to layout branches");
    }
    cleanupVFCode(code);
    return {std::move(code), std::move(pbWords)};
  }
};

// Post-emission machine-level VF scalar setup cleanup & VLOOPV2 scalar LICM.
// Performs:
//  1. Redundant SMOVK Sd, #0, #1 elision when preceded by SMOVI Sd in same block.
//  2. Prologue single-def read-only SMOVI/SMOVI+SMOVK constant deduplication.
//  3. VLOOPV2 loop-invariant pure scalar op hoisting into the preheader.
//  4. Fixed-point dead pure scalar def DCE (e.g. unused VLOOPV2 IV inits).
// All SJUMPI, SCBZI_* branch offsets and VLOOPV2 body lengths are remapped
// exactly; if any offset or loop invariant cannot be preserved, `code` is
// left unmodified.
struct VfScalarEffect {
  uint32_t sRead = 0;
  uint32_t sWrite = 0;
  bool pureScalarDef = false;
  bool isCtrl = false;
  bool unsupportedCtrl = false;
  bool unknown = false;
};

static VfScalarEffect analyzeVfScalarOp(const Decoded& op) {
  VfScalarEffect e;
  const std::string_view s = op.opcode;
  const auto& a = op.operands;
  auto starts = [&](std::string_view p) {
    return s.size() >= p.size() && s.substr(0, p.size()) == p;
  };
  auto addSD = [&](uint32_t& m, int64_t r) {
    if (r >= 0 && r < 32) m |= (1u << r);
  };
  auto addSN = [&](uint32_t& m, int64_t sn) {
    if (sn >= 64) {
      int64_t r = (sn - 64) / 2;
      if (r >= 0 && r < 32) m |= (1u << r);
    }
  };
  auto addBase = [&](uint32_t& m, int64_t b) {
    if (b >= 32 && b < 64) m |= (1u << (b - 32));
  };

  if (s == "SEND" || s == "SJUMPI") {
    e.isCtrl = true;
    return e;
  }
  if (starts("SCBZI_") && a.size() >= 2) {
    e.isCtrl = true;
    addSN(e.sRead, a[0]);
    return e;
  }
  if (starts("SCBZ_") || starts("SEXT_") || s == "SJUMP") {
    e.isCtrl = true;
    e.unsupportedCtrl = true;
    return e;
  }
  if (s == "VLOOPV2" && a.size() >= 4) {
    e.isCtrl = true;
    addSN(e.sRead, a[0]);
    return e;
  }
  if (starts("SMEM_BAR_") || s == "SNOP") return e;

  // Scalar instructions
  if (s == "SMOVI" && a.size() >= 2) {
    addSD(e.sWrite, a[0]);
    e.pureScalarDef = true;
    return e;
  }
  if (s == "SMOVK" && a.size() >= 3) {
    addSD(e.sRead, a[0]);
    addSD(e.sWrite, a[0]);
    e.pureScalarDef = true;
    return e;
  }
  if ((s == "SMOV" || starts("SABS_") || starts("SNOT_") ||
       s == "SSIGNEXT" || s == "SZEROEXT") && a.size() >= 2) {
    addSD(e.sWrite, a[0]);
    addSN(e.sRead, a[1]);
    e.pureScalarDef = true;
    return e;
  }
  if ((starts("SADDI_") || starts("SSUBI_") || starts("SMULI_") ||
       starts("SMULLI_") || starts("SSHLI_") || starts("SSHRI_")) && a.size() >= 3) {
    addSD(e.sWrite, a[0]);
    addSN(e.sRead, a[1]);
    e.pureScalarDef = true;
    return e;
  }
  if ((starts("SADD_") || starts("SSUB_") || starts("SMUL_") ||
       starts("SMULL_") || starts("SSHL_") || starts("SSHR_") ||
       starts("SAND_") || starts("SOR_") || starts("SXOR_") ||
       starts("SCMP_") || starts("SMAX_") || starts("SMIN_")) && a.size() >= 3) {
    addSD(e.sWrite, a[0]);
    addSN(e.sRead, a[1]);
    addSN(e.sRead, a[2]);
    e.pureScalarDef = true;
    return e;
  }
  if (starts("SLDI_") && a.size() >= 4) {
    addSD(e.sWrite, a[0]);
    addBase(e.sRead, a[1]);
    if (a[3] != 0) addBase(e.sWrite, a[1]);
    return e;
  }
  if (starts("SLD_") && a.size() >= 4) {
    addSD(e.sWrite, a[0]);
    addBase(e.sRead, a[1]);
    addBase(e.sRead, a[2]);
    if (a[3] != 0) addBase(e.sWrite, a[1]);
    return e;
  }
  if (starts("SSTI_") && a.size() >= 4) {
    addSD(e.sRead, a[0]);
    addBase(e.sRead, a[1]);
    if (a[3] != 0) addBase(e.sWrite, a[1]);
    return e;
  }
  if (starts("SST_") && a.size() >= 4) {
    addSD(e.sRead, a[0]);
    addBase(e.sRead, a[1]);
    addBase(e.sRead, a[2]);
    if (a[3] != 0) addBase(e.sWrite, a[1]);
    return e;
  }
  if (!s.empty() && s[0] == 'S') {
    e.unknown = true;
    return e;
  }

  // Predicate instructions reading scalar regs
  if (s == "PLT" && a.size() >= 3) {
    addSN(e.sRead, a[1]);
    return e;
  }
  if ((s == "PLD" || s == "PST" || starts("PSTU_")) && a.size() >= 2) {
    addBase(e.sRead, a[1]);
    return e;
  }
  if ((s == "PLDI" || s == "PSTI") && a.size() >= 5) {
    addBase(e.sRead, a[1]);
    if (a[4] != 0) addBase(e.sWrite, a[1]);
    return e;
  }
  if ((s == "PLDS" || s == "PSTS") && a.size() >= 5) {
    addBase(e.sRead, a[1]);
    addBase(e.sRead, a[2]);
    if (a[4] != 0) addBase(e.sWrite, a[1]);
    return e;
  }

  // Vector instructions reading/writing scalar regs.
  // Note: VAG reads PB slots S0..S62 (0..31) and writes hardware AG reg A0..A7,
  // never touching S64..S95.
  if (s == "VAG") return e;
  if ((s == "VBR" || starts("VCI_") || s == "VDUPS" || starts("VDUPS_")) && a.size() >= 2) {
    addSN(e.sRead, a[1]);
    return e;
  }
  if ((s == "VADDS" || starts("VADDS_") || s == "VMULS" || starts("VMULS_") ||
       starts("VMAXS_") || starts("VMINS_") || starts("VAXPY_") ||
       starts("VLRELU_") || starts("VCMPS_") || starts("VRNDS_") ||
       starts("VSADDS_") || starts("VSHLS_") || starts("VSHRS_")) && a.size() >= 3) {
    addSN(e.sRead, a[2]);
    return e;
  }
  if (s == "VLDI" && a.size() >= 5) {
    addBase(e.sRead, a[1]);
    if (a[4] != 0) addBase(e.sWrite, a[1]);
    return e;
  }
  if (s == "VLDS" && a.size() >= 5) {
    addBase(e.sRead, a[1]);
    addBase(e.sRead, a[2]);
    if (a[4] != 0) addBase(e.sWrite, a[1]);
    return e;
  }
  if (s == "VSTI" && a.size() >= 6) {
    addBase(e.sRead, a[1]);
    if (a[5] != 0) addBase(e.sWrite, a[1]);
    return e;
  }
  if (s == "VSTS" && a.size() >= 6) {
    addBase(e.sRead, a[1]);
    addBase(e.sRead, a[2]);
    if (a[5] != 0) addBase(e.sWrite, a[1]);
    return e;
  }
  if (starts("VSSTB_") && a.size() >= 5) {
    addBase(e.sRead, a[1]);
    addBase(e.sRead, a[2]);
    if (a[4] != 0) addBase(e.sWrite, a[1]);
    return e;
  }
  if (s == "VSTAI" && a.size() >= 4) {
    addBase(e.sRead, a[1]);
    if (a[3] != 0) addBase(e.sWrite, a[1]);
    return e;
  }
  if (s == "VSTAS" && a.size() >= 4) {
    addBase(e.sRead, a[1]);
    addBase(e.sRead, a[2]);
    if (a[3] != 0) addBase(e.sWrite, a[1]);
    return e;
  }
  if (s == "VLDUI" && a.size() >= 4) {
    addBase(e.sRead, a[2]);
    addBase(e.sWrite, a[2]);
    return e;
  }
  if (s == "VLDUS" && a.size() >= 4) {
    addBase(e.sRead, a[2]);
    addBase(e.sRead, a[3]);
    addBase(e.sWrite, a[2]);
    return e;
  }
  if (s == "VSTUI" && a.size() >= 4) {
    addBase(e.sRead, a[1]);
    addBase(e.sWrite, a[1]);
    return e;
  }
  if (s == "VSTUS" && a.size() >= 4) {
    addBase(e.sRead, a[1]);
    addBase(e.sRead, a[2]);
    addBase(e.sWrite, a[1]);
    return e;
  }
  if (s == "VLDU" && a.size() >= 5) {
    addBase(e.sRead, a[1]);
    addBase(e.sRead, a[4]);
    return e;
  }
  if ((s == "VLD" || s == "VLDA" || s == "VLDAS" || s == "VSST" ||
       s == "VST" || s == "VSTA" || s == "VSTU" ||
       starts("VGATHER") || starts("VSCATTER")) && a.size() >= 2) {
    addBase(e.sRead, a[1]);
    return e;
  }
  return e;
}

static bool rewriteVfScalarRead(Decoded& op, int fromReg, int toReg) {
  const std::string_view s = op.opcode;
  auto& a = op.operands;
  auto starts = [&](std::string_view p) {
    return s.size() >= p.size() && s.substr(0, p.size()) == p;
  };
  bool changed = false;
  auto rwSN = [&](size_t idx) {
    if (idx < a.size() && a[idx] == 64 + 2 * fromReg) {
      a[idx] = 64 + 2 * toReg;
      changed = true;
    }
  };
  auto rwBase = [&](size_t idx) {
    if (idx < a.size() && a[idx] == 32 + fromReg) {
      a[idx] = 32 + toReg;
      changed = true;
    }
  };
  auto rwSD = [&](size_t idx) {
    if (idx < a.size() && a[idx] == fromReg) {
      a[idx] = toReg;
      changed = true;
    }
  };

  if (starts("SCBZI_") || s == "VLOOPV2") { rwSN(0); return changed; }
  if (s == "SMOV" || starts("SABS_") || starts("SNOT_") || s == "SSIGNEXT" || s == "SZEROEXT" ||
      starts("SADDI_") || starts("SSUBI_") || starts("SMULI_") ||
      starts("SMULLI_") || starts("SSHLI_") || starts("SSHRI_")) {
    rwSN(1);
    return changed;
  }
  if (starts("SADD_") || starts("SSUB_") || starts("SMUL_") || starts("SMULL_") ||
      starts("SSHL_") || starts("SSHR_") || starts("SAND_") || starts("SOR_") ||
      starts("SXOR_") || starts("SCMP_") || starts("SMAX_") || starts("SMIN_")) {
    rwSN(1); rwSN(2);
    return changed;
  }
  if (starts("SLDI_")) { if (a[3] == 0) rwBase(1); return changed; }
  if (starts("SLD_")) { if (a[3] == 0) rwBase(1); rwBase(2); return changed; }
  if (starts("SSTI_")) { rwSD(0); if (a[3] == 0) rwBase(1); return changed; }
  if (starts("SST_")) { rwSD(0); if (a[3] == 0) rwBase(1); rwBase(2); return changed; }
  if (s == "PLT") { rwSN(1); return changed; }
  if (s == "PLD" || s == "PST" || starts("PSTU_")) { rwBase(1); return changed; }
  if (s == "PLDI" || s == "PSTI") { if (a[4] == 0) rwBase(1); return changed; }
  if (s == "PLDS" || s == "PSTS") { if (a[4] == 0) rwBase(1); rwBase(2); return changed; }
  if (s == "VAG") return false;
  if (s == "VBR" || starts("VCI_") || s == "VDUPS" || starts("VDUPS_")) { rwSN(1); return changed; }
  if (s == "VADDS" || starts("VADDS_") || s == "VMULS" || starts("VMULS_") ||
      starts("VMAXS_") || starts("VMINS_") || starts("VAXPY_") ||
      starts("VLRELU_") || starts("VCMPS_") || starts("VRNDS_") ||
      starts("VSADDS_") || starts("VSHLS_") || starts("VSHRS_")) {
    rwSN(2);
    return changed;
  }
  if (s == "VLDI") { if (a[4] == 0) rwBase(1); return changed; }
  if (s == "VLDS") { if (a[4] == 0) rwBase(1); rwBase(2); return changed; }
  if (s == "VSTI") { if (a[5] == 0) rwBase(1); return changed; }
  if (s == "VSTS") { if (a[5] == 0) rwBase(1); rwBase(2); return changed; }
  if (starts("VSSTB_")) { if (a[4] == 0) rwBase(1); rwBase(2); return changed; }
  if (s == "VSTAI") { if (a[3] == 0) rwBase(1); return changed; }
  if (s == "VSTAS") { if (a[3] == 0) rwBase(1); rwBase(2); return changed; }
  if (s == "VLDUS") { rwBase(3); return changed; }
  if (s == "VSTUS") { rwBase(2); return changed; }
  if (s == "VLDU") { rwBase(1); rwBase(4); return changed; }
  if (s == "VLD" || s == "VLDA" || s == "VLDAS" || s == "VSST" ||
      s == "VST" || s == "VSTA" || s == "VSTU" ||
      starts("VGATHER") || starts("VSCATTER")) {
    rwBase(1);
    return changed;
  }
  return changed;
}

static void cleanupVFCode(std::vector<uint8_t>& code) {
  if (code.size() < 8 || (code.size() % 4) != 0) return;
  auto rebuild = [](const std::vector<Decoded>& insns,
                    const std::vector<int>& branchTarget,
                    const std::vector<int>& vloopEnd,
                    const std::vector<bool>& dead,
                    std::vector<uint8_t>& out) -> bool {
    const size_t n = insns.size();
    std::vector<int> oldToNew(n + 1, 0);
    int cur = 0;
    for (size_t i = 0; i < n; ++i) {
      oldToNew[i] = cur;
      if (!dead[i]) ++cur;
    }
    oldToNew[n] = cur;
    std::vector<uint8_t> res;
    res.reserve(static_cast<size_t>(cur) * 4);
    for (size_t i = 0; i < n; ++i) {
      if (dead[i]) continue;
      Decoded op = insns[i];
      int ni = oldToNew[i];
      if (op.opcode == "SJUMPI") {
        int tgt = branchTarget[i];
        if (tgt < 0 || static_cast<size_t>(tgt) > n) return false;
        int64_t delta = static_cast<int64_t>(oldToNew[tgt]) - ni;
        if (delta < -32768 || delta > 32767) return false;
        op.operands[0] = delta;
      } else if (op.opcode.rfind("SCBZI_", 0) == 0) {
        int tgt = branchTarget[i];
        if (tgt < 0 || static_cast<size_t>(tgt) > n) return false;
        int64_t delta = static_cast<int64_t>(oldToNew[tgt]) - ni;
        if (delta < -512 || delta > 511) return false;
        op.operands[1] = delta;
      } else if (op.opcode == "VLOOPV2") {
        int end = vloopEnd[i];
        if (end < 0 || static_cast<size_t>(end) > n) return false;
        int64_t newLen = static_cast<int64_t>(oldToNew[end]) - (ni + 1);
        if (newLen < 1 || newLen > 8191) return false;
        op.operands[1] = newLen;
      }
      auto bytes = encode(op.opcode, op.operands);
      if (bytes.size() != 4) return false;
      res.insert(res.end(), bytes.begin(), bytes.end());
    }
    out = std::move(res);
    return true;
  };

  auto decodeAll = [](const std::vector<uint8_t>& buf,
                      std::vector<Decoded>& insns,
                      std::vector<VfScalarEffect>& eff,
                      std::vector<int>& branchTarget,
                      std::vector<int>& vloopEnd,
                      std::vector<bool>& isTarget) -> bool {
    const size_t n = buf.size() / 4;
    insns.clear(); insns.reserve(n);
    eff.clear(); eff.reserve(n);
    branchTarget.assign(n, -1);
    vloopEnd.assign(n, -1);
    isTarget.assign(n + 1, false);
    for (size_t i = 0; i < n; ++i) {
      auto d = decode({buf.begin() + 4 * i, buf.begin() + 4 * i + 4}, Domain::Vector);
      auto e = analyzeVfScalarOp(d);
      if (e.unsupportedCtrl || e.unknown) return false;
      if (d.opcode == "SJUMPI") {
        int tgt = static_cast<int>(i) + static_cast<int>(d.operands[0]);
        if (tgt < 0 || static_cast<size_t>(tgt) > n) return false;
        branchTarget[i] = tgt;
        isTarget[tgt] = true;
      } else if (d.opcode.rfind("SCBZI_", 0) == 0) {
        int tgt = static_cast<int>(i) + static_cast<int>(d.operands[1]);
        if (tgt < 0 || static_cast<size_t>(tgt) > n) return false;
        branchTarget[i] = tgt;
        isTarget[tgt] = true;
      } else if (d.opcode == "VLOOPV2") {
        int end = static_cast<int>(i) + 1 + static_cast<int>(d.operands[1]);
        if (end <= static_cast<int>(i) + 1 || static_cast<size_t>(end) > n) return false;
        vloopEnd[i] = end;
      }
      insns.push_back(std::move(d));
      eff.push_back(e);
    }
    return true;
  };

  // Phase 1: Redundant SMOVK #0,#1 elision, prologue constant dedup, and dead scalar DCE.
  {
    std::vector<Decoded> insns;
    std::vector<VfScalarEffect> eff;
    std::vector<int> branchTarget, vloopEnd;
    std::vector<bool> isTarget;
    if (!decodeAll(code, insns, eff, branchTarget, vloopEnd, isTarget)) return;
    const size_t n = insns.size();
    std::vector<bool> dead(n, false);
    bool anyChanged = false;

    auto canDelete = [&](size_t idx) -> bool {
      for (size_t h = 0; h < idx; ++h) {
        if (vloopEnd[h] > static_cast<int>(idx)) {
          int alive = 0;
          for (size_t k = h + 1; k < static_cast<size_t>(vloopEnd[h]); ++k)
            if (!dead[k] && k != idx) ++alive;
          if (alive == 0) return false;
        }
      }
      return true;
    };

    // Pass A: Elide redundant SMOVK Sd, #0, #1 when preceded by SMOVI Sd in same block.
    for (size_t i = 0; i < n; ++i) {
      if (insns[i].opcode == "SMOVK" && insns[i].operands[1] == 0 && insns[i].operands[2] == 1) {
        int sd = static_cast<int>(insns[i].operands[0]);
        bool precededBySmovi = false;
        for (size_t j = i; j-- > 0;) {
          if (isTarget[j + 1] || eff[j].isCtrl) break;
          bool crossesLoopEnd = false;
          for (size_t h = 0; h < j; ++h)
            if (vloopEnd[h] == static_cast<int>(j + 1)) { crossesLoopEnd = true; break; }
          if (crossesLoopEnd) break;
          if ((eff[j].sWrite >> sd) & 1u) {
            if (insns[j].opcode == "SMOVI") precededBySmovi = true;
            break;
          }
        }
        if (precededBySmovi && canDelete(i)) {
          dead[i] = true;
          anyChanged = true;
        }
      }
    }

    // Pass B: Deduplicate identical single-def read-only SMOVI / SMOVI+SMOVK constants
    // materialized in the VF prologue.
    std::array<int, 32> writeCnt{};
    std::array<int, 32> firstWriteIdx{};
    firstWriteIdx.fill(-1);
    std::array<int, 32> secondWriteIdx{};
    secondWriteIdx.fill(-1);
    for (size_t i = 0; i < n; ++i) {
      if (dead[i]) continue;
      uint32_t w = eff[i].sWrite;
      while (w) {
        int r = __builtin_ctz(w);
        w &= w - 1;
        if (writeCnt[r] == 0) firstWriteIdx[r] = static_cast<int>(i);
        else if (writeCnt[r] == 1) secondWriteIdx[r] = static_cast<int>(i);
        ++writeCnt[r];
      }
    }
    auto getSingleDefConst = [&](int r, uint32_t& outVal) -> bool {
      if (writeCnt[r] == 1) {
        int idx = firstWriteIdx[r];
        if (insns[idx].opcode != "SMOVI") return false;
        outVal = static_cast<uint32_t>(insns[idx].operands[1]) & 0xffffu;
        return true;
      }
      if (writeCnt[r] == 2) {
        int i0 = firstWriteIdx[r], i1 = secondWriteIdx[r];
        if (insns[i0].opcode != "SMOVI" || insns[i1].opcode != "SMOVK") return false;
        if (insns[i1].operands[2] != 1) return false;
        // Ensure no read of r or control flow between SMOVI and SMOVK.
        for (int k = i0 + 1; k < i1; ++k) {
          if (dead[k]) continue;
          if (isTarget[k] || eff[k].isCtrl || ((eff[k].sRead >> r) & 1u)) return false;
        }
        uint32_t lo = static_cast<uint32_t>(insns[i0].operands[1]) & 0xffffu;
        uint32_t hi = static_cast<uint32_t>(insns[i1].operands[1]) & 0xffffu;
        outVal = lo | (hi << 16);
        return true;
      }
      return false;
    };
    size_t prologueEnd = 0;
    while (prologueEnd < n && !eff[prologueEnd].isCtrl && (prologueEnd == 0 || !isTarget[prologueEnd])) {
      ++prologueEnd;
    }
    std::unordered_map<uint32_t, int> prologueConstReg;
    for (int r = 0; r < 32; ++r) {
      uint32_t val = 0;
      if (!getSingleDefConst(r, val)) continue;
      int defEnd = (writeCnt[r] == 2) ? secondWriteIdx[r] : firstWriteIdx[r];
      if (defEnd >= 0 && static_cast<size_t>(defEnd) < prologueEnd) {
        auto [it, inserted] = prologueConstReg.emplace(val, r);
        if (!inserted && it->second != r) {
          int canonR = it->second;
          for (size_t i = 0; i < n; ++i) {
            if (dead[i] || insns[i].opcode == "SMOVK") continue;
            if (rewriteVfScalarRead(insns[i], r, canonR)) {
              eff[i] = analyzeVfScalarOp(insns[i]);
              anyChanged = true;
            }
          }
        }
      }
    }
    // Also deduplicate any later single-def read-only constant matching a prologue constant.
    for (int r = 0; r < 32; ++r) {
      uint32_t val = 0;
      if (!getSingleDefConst(r, val)) continue;
      auto it = prologueConstReg.find(val);
      if (it != prologueConstReg.end() && it->second != r) {
        int canonR = it->second;
        for (size_t i = 0; i < n; ++i) {
          if (dead[i] || insns[i].opcode == "SMOVK") continue;
          if (rewriteVfScalarRead(insns[i], r, canonR)) {
            eff[i] = analyzeVfScalarOp(insns[i]);
            anyChanged = true;
          }
        }
      }
    }

    // Pass B2: Intra-basic-block SMOVI CSE.
    // Deduplicates repeated SMOVI materializations within each straight-line
    // VF basic block (e.g. multiple SMOVI #32768 before SADD stream setup, or
    // redundant SMOVI reloads into the same register), using zero insertions.
    {
      std::vector<bool> isBbStart(n + 1, false);
      isBbStart[0] = true;
      isBbStart[n] = true;
      for (size_t i = 0; i < n; ++i) {
        if (isTarget[i]) isBbStart[i] = true;
        if (eff[i].isCtrl && i + 1 <= n) isBbStart[i + 1] = true;
        if (vloopEnd[i] >= 0 && static_cast<size_t>(vloopEnd[i]) <= n)
          isBbStart[static_cast<size_t>(vloopEnd[i])] = true;
      }

      uint32_t usedRegs = 0;
      for (size_t i = 0; i < n; ++i) {
        if (!dead[i]) usedRegs |= eff[i].sRead | eff[i].sWrite;
      }

      auto isFollowedBySmovk = [&](size_t idx, size_t bbEnd, int r) -> bool {
        for (size_t k = idx + 1; k < bbEnd; ++k) {
          if (dead[k]) continue;
          if (insns[k].opcode == "SMOVK" && insns[k].operands[0] == r) return true;
          if (((eff[k].sRead | eff[k].sWrite) >> r) & 1u) return false;
        }
        return false;
      };

      auto findOverwrite = [&](size_t idx, size_t bbEnd, int r) -> int {
        for (size_t k = idx + 1; k < bbEnd; ++k) {
          if (dead[k]) continue;
          if ((eff[k].sWrite >> r) & 1u) return static_cast<int>(k);
        }
        return -1;
      };

      auto canRewriteSpan = [&](int r, int c, size_t fromIdx, size_t toIdx) -> bool {
        if (r == c) return false;
        for (size_t k = fromIdx; k <= toIdx; ++k) {
          if (dead[k]) continue;
          if ((eff[k].sWrite >> c) & 1u) return false;
          if (k < toIdx && ((eff[k].sWrite >> r) & 1u)) return false;
          if (k == toIdx) {
            if (!((eff[k].sWrite >> r) & 1u)) return false;
            if (insns[k].opcode == "SMOVK") return false;
          }
          if ((eff[k].sRead >> r) & 1u) {
            Decoded tmp = insns[k];
            if (!rewriteVfScalarRead(tmp, r, c)) return false;
            if ((analyzeVfScalarOp(tmp).sRead >> r) & 1u) return false;
          }
        }
        return true;
      };

      auto applyRewriteSpan = [&](int r, int c, size_t fromIdx, size_t toIdx) {
        for (size_t k = fromIdx; k <= toIdx; ++k) {
          if (dead[k]) continue;
          if ((eff[k].sRead >> r) & 1u) {
            if (rewriteVfScalarRead(insns[k], r, c))
              eff[k] = analyzeVfScalarOp(insns[k]);
          }
        }
      };

      for (size_t bbStart = 0; bbStart < n; ) {
        size_t bbEnd = bbStart + 1;
        while (bbEnd < n && !isBbStart[bbEnd]) ++bbEnd;

        // Sub-pass B2a: Group repeated standalone SMOVI values in this BB.
        struct SmoviOcc {
          size_t idx;
          int reg;
          int overwriteIdx;
        };
        std::unordered_map<uint32_t, std::vector<SmoviOcc>> byVal;
        std::vector<uint32_t> valOrder;
        for (size_t i = bbStart; i < bbEnd; ++i) {
          if (dead[i] || insns[i].opcode != "SMOVI") continue;
          int r = static_cast<int>(insns[i].operands[0]);
          if (r < 0 || r >= 32) continue;
          if (isFollowedBySmovk(i, bbEnd, r)) continue;
          uint32_t val = static_cast<uint32_t>(insns[i].operands[1]) & 0xffffu;
          auto& vec = byVal[val];
          if (vec.empty()) valOrder.push_back(val);
          vec.push_back({i, r, findOverwrite(i, bbEnd, r)});
        }

        for (uint32_t val : valOrder) {
          auto& occs = byVal[val];
          if (occs.size() < 2) continue;

          // Case 1: Try hoisting a later unmodified SMOVI c, #val to occs[0].idx
          // (zero extra registers; e.g. SMOVI S90, #32768 hoisted above S89..S86).
          bool hoisted = false;
          for (size_t t = 1; t < occs.size(); ++t) {
            if (occs[t].overwriteIdx != -1) continue;
            int c = occs[t].reg;
            // Ensure c is neither read nor written in [occs[0].idx, occs[t].idx - 1].
            bool cBusy = false;
            for (size_t k = occs[0].idx; k < occs[t].idx; ++k) {
              if (dead[k]) continue;
              if (((eff[k].sRead | eff[k].sWrite) >> c) & 1u) {
                cBusy = true;
                break;
              }
            }
            if (cBusy) continue;
            // occs[0] must be rewritable to c so we can repurpose insns[occs[0].idx].
            if (occs[0].overwriteIdx < 0 ||
                !canRewriteSpan(occs[0].reg, c, occs[0].idx + 1,
                                static_cast<size_t>(occs[0].overwriteIdx)))
              continue;
            if (!canDelete(occs[t].idx)) continue;

            insns[occs[0].idx].operands[0] = c;
            eff[occs[0].idx] = analyzeVfScalarOp(insns[occs[0].idx]);
            applyRewriteSpan(occs[0].reg, c, occs[0].idx + 1,
                             static_cast<size_t>(occs[0].overwriteIdx));
            dead[occs[t].idx] = true;
            anyChanged = true;

            for (size_t p = 1; p < occs.size(); ++p) {
              if (p == t || dead[occs[p].idx]) continue;
              if (occs[p].overwriteIdx >= 0 &&
                  canDelete(occs[p].idx) &&
                  canRewriteSpan(occs[p].reg, c, occs[p].idx + 1,
                                 static_cast<size_t>(occs[p].overwriteIdx))) {
                applyRewriteSpan(occs[p].reg, c, occs[p].idx + 1,
                                 static_cast<size_t>(occs[p].overwriteIdx));
                dead[occs[p].idx] = true;
              }
            }
            hoisted = true;
            break;
          }
          if (hoisted) continue;

          // Case 2: All occurrences overwrite their own register; share a free
          // VF scalar register across >= 2 rewritable occurrences.
          int freeReg = -1;
          for (int r = 31; r >= 0; --r) {
            if (!((usedRegs >> r) & 1u)) {
              freeReg = r;
              break;
            }
          }
          if (freeReg >= 0) {
            std::vector<size_t> elig;
            for (size_t p = 0; p < occs.size(); ++p) {
              if (dead[occs[p].idx] || occs[p].overwriteIdx < 0) continue;
              if (canRewriteSpan(occs[p].reg, freeReg, occs[p].idx + 1,
                                 static_cast<size_t>(occs[p].overwriteIdx)))
                elig.push_back(p);
            }
            if (elig.size() >= 2) {
              size_t p0 = elig[0];
              bool canDelRest = false;
              for (size_t k = 1; k < elig.size(); ++k)
                if (canDelete(occs[elig[k]].idx)) { canDelRest = true; break; }
              if (canDelRest) {
                usedRegs |= (1u << freeReg);
                insns[occs[p0].idx].operands[0] = freeReg;
                eff[occs[p0].idx] = analyzeVfScalarOp(insns[occs[p0].idx]);
                applyRewriteSpan(occs[p0].reg, freeReg, occs[p0].idx + 1,
                                 static_cast<size_t>(occs[p0].overwriteIdx));
                for (size_t k = 1; k < elig.size(); ++k) {
                  size_t pk = elig[k];
                  if (!canDelete(occs[pk].idx)) continue;
                  applyRewriteSpan(occs[pk].reg, freeReg, occs[pk].idx + 1,
                                   static_cast<size_t>(occs[pk].overwriteIdx));
                  dead[occs[pk].idx] = true;
                  anyChanged = true;
                }
              }
            }
          }
        }

        // Sub-pass B2b: Sequential forward SMOVI constant tracking within BB.
        std::array<bool, 32> hasConst{};
        std::array<uint32_t, 32> constVal{};
        for (size_t i = bbStart; i < bbEnd; ++i) {
          if (dead[i]) continue;
          if (insns[i].opcode == "SMOVI") {
            int r = static_cast<int>(insns[i].operands[0]);
            uint32_t val = static_cast<uint32_t>(insns[i].operands[1]) & 0xffffu;
            if (r >= 0 && r < 32 && !isFollowedBySmovk(i, bbEnd, r)) {
              if (hasConst[r] && constVal[r] == val && canDelete(i)) {
                dead[i] = true;
                anyChanged = true;
                continue;
              }
              int ov = findOverwrite(i, bbEnd, r);
              if (ov >= 0 && canDelete(i)) {
                bool reused = false;
                for (int c = 0; c < 32; ++c) {
                  if (c != r && hasConst[c] && constVal[c] == val &&
                      canRewriteSpan(r, c, i + 1, static_cast<size_t>(ov))) {
                    applyRewriteSpan(r, c, i + 1, static_cast<size_t>(ov));
                    dead[i] = true;
                    anyChanged = true;
                    reused = true;
                    break;
                  }
                }
                if (reused) continue;
              }
              hasConst[r] = true;
              constVal[r] = val;
              continue;
            }
          }
          if (insns[i].opcode == "SMOVK" && insns[i].operands[2] == 1) {
            int r = static_cast<int>(insns[i].operands[0]);
            if (r >= 0 && r < 32 && hasConst[r]) {
              constVal[r] = (constVal[r] & 0xffffu) |
                            ((static_cast<uint32_t>(insns[i].operands[1]) & 0xffffu) << 16);
              continue;
            }
          }
          uint32_t w = eff[i].sWrite;
          while (w) {
            int r = __builtin_ctz(w);
            w &= w - 1;
            hasConst[r] = false;
          }
        }

        bbStart = bbEnd;
      }
    }

    // Pass D: Fixed-point dead pure scalar def DCE.
    bool dceChanged = true;
    while (dceChanged) {
      dceChanged = false;
      uint32_t readMask = 0;
      for (size_t i = 0; i < n; ++i) {
        if (dead[i]) continue;
        if (insns[i].opcode == "SMOVK") continue;
        readMask |= eff[i].sRead;
      }
      for (size_t i = 0; i < n; ++i) {
        if (dead[i] || !eff[i].pureScalarDef) continue;
        int sd = static_cast<int>(insns[i].operands[0]);
        if (sd >= 0 && sd < 32 && !((readMask >> sd) & 1u) && canDelete(i)) {
          dead[i] = true;
          dceChanged = true;
          anyChanged = true;
        }
      }
    }

    if (anyChanged) {
      std::vector<uint8_t> rebuilt;
      if (rebuild(insns, branchTarget, vloopEnd, dead, rebuilt)) {
        code = std::move(rebuilt);
      }
    }
  }

  // Phase 2: Machine-level VLOOPV2 loop-invariant pure scalar hoisting.
  for (int pass = 0; pass < 4; ++pass) {
    std::vector<Decoded> insns;
    std::vector<VfScalarEffect> eff;
    std::vector<int> branchTarget, vloopEnd;
    std::vector<bool> isTarget;
    if (!decodeAll(code, insns, eff, branchTarget, vloopEnd, isTarget)) return;
    const size_t n = insns.size();

    // Find innermost VLOOPV2 loops first.
    std::vector<size_t> loops;
    for (size_t i = 0; i < n; ++i) {
      if (vloopEnd[i] > 0) loops.push_back(i);
    }
    if (loops.empty()) break;
    std::sort(loops.begin(), loops.end(), [&](size_t a, size_t b) {
      return (vloopEnd[a] - static_cast<int>(a)) < (vloopEnd[b] - static_cast<int>(b));
    });

    bool hoistedAny = false;
    for (size_t hdr : loops) {
      const size_t bodyBegin = hdr + 1;
      const size_t bodyEnd = static_cast<size_t>(vloopEnd[hdr]);
      if (bodyEnd <= bodyBegin + 1) continue;
      bool hasNestedCtrl = false;
      for (size_t k = bodyBegin; k < bodyEnd; ++k) {
        if ((eff[k].isCtrl && insns[k].opcode != "VLOOPV2") || isTarget[k]) {
          hasNestedCtrl = true;
          break;
        }
      }
      if (hasNestedCtrl) continue;

      uint32_t loopWriteMask = 0;
      std::array<int, 32> loopWriteCnt{};
      for (size_t k = bodyBegin; k < bodyEnd; ++k) {
        uint32_t w = eff[k].sWrite;
        loopWriteMask |= w;
        while (w) {
          int r = __builtin_ctz(w);
          w &= w - 1;
          ++loopWriteCnt[r];
        }
      }
      uint32_t outsideMask = eff[hdr].sRead;
      uint32_t afterLoopRead = 0;
      uint32_t allUsedMask = eff[hdr].sRead | loopWriteMask;
      for (size_t k = 0; k < n; ++k) {
        allUsedMask |= eff[k].sRead | eff[k].sWrite;
        if (k < bodyBegin || k >= bodyEnd) outsideMask |= eff[k].sRead | eff[k].sWrite;
        if (k >= bodyEnd) afterLoopRead |= eff[k].sRead;
      }

      // Find first hoistable pure scalar instruction in [bodyBegin, bodyEnd).
      for (size_t k = bodyBegin; k < bodyEnd; ++k) {
        if (!eff[k].pureScalarDef || insns[k].opcode == "SMOVK") continue;
        if ((eff[k].sRead & loopWriteMask) != 0) continue;
        int sd = static_cast<int>(insns[k].operands[0]);
        if (sd < 0 || sd >= 32) continue;
        if (loopWriteCnt[sd] != 1) continue;
        // Must not be read before its def inside the loop (loop-carried).
        bool readBeforeDef = false;
        for (size_t j = bodyBegin; j < k; ++j) {
          if ((eff[j].sRead >> sd) & 1u) { readBeforeDef = true; break; }
        }
        if (readBeforeDef) continue;
        if ((eff[hdr].sRead >> sd) & 1u) continue;

        int targetReg = sd;
        bool needRename = ((outsideMask >> sd) & 1u) != 0;
        if (needRename) {
          if ((afterLoopRead >> sd) & 1u) continue;
          int fresh = -1;
          for (int r = 0; r < 32; ++r) {
            if (!((allUsedMask >> r) & 1u)) { fresh = r; break; }
          }
          if (fresh < 0) continue;
          targetReg = fresh;
        }

        // Perform hoist: move insns[k] to right before `hdr` (with optional rename).
        Decoded hoistedOp = insns[k];
        if (targetReg != sd) {
          hoistedOp.operands[0] = targetReg;
          for (size_t j = k + 1; j < bodyEnd; ++j) {
            rewriteVfScalarRead(insns[j], sd, targetReg);
          }
        }

        // Build new instruction stream with `hoistedOp` inserted at `hdr`,
        // and `insns[k]` removed. Any branch targeting `hdr` now targets
        // `hoistedOp` (same index `hdr`).
        std::vector<int> oldToNew(n + 1, 0);
        for (size_t i = 0; i <= n; ++i) {
          if (i < hdr) oldToNew[i] = static_cast<int>(i);
          else if (i == hdr) oldToNew[i] = static_cast<int>(hdr); // branch to hdr lands on hoistedOp!
          else if (i <= k) oldToNew[i] = static_cast<int>(i) + 1;
          else oldToNew[i] = static_cast<int>(i);
        }
        std::vector<Decoded> newInsns;
        newInsns.reserve(n);
        for (size_t i = 0; i < hdr; ++i) newInsns.push_back(insns[i]);
        newInsns.push_back(hoistedOp);
        for (size_t i = hdr; i < n; ++i) {
          if (i == k) continue;
          newInsns.push_back(insns[i]);
        }

        // Re-patch all branches and VLOOPV2 lengths.
        std::vector<uint8_t> rebuilt;
        rebuilt.reserve(n * 4);
        bool ok = true;
        for (size_t newIdx = 0; newIdx < newInsns.size(); ++newIdx) {
          Decoded op = newInsns[newIdx];
          size_t origIdx = (newIdx < hdr) ? newIdx
                         : (newIdx == hdr) ? k
                         : (newIdx <= k) ? (newIdx - 1)
                         : newIdx;
          if (op.opcode == "SJUMPI") {
            int tgt = branchTarget[origIdx];
            int64_t delta = static_cast<int64_t>(oldToNew[tgt]) - static_cast<int64_t>(newIdx);
            if (delta < -32768 || delta > 32767) { ok = false; break; }
            op.operands[0] = delta;
          } else if (op.opcode.rfind("SCBZI_", 0) == 0) {
            int tgt = branchTarget[origIdx];
            int64_t delta = static_cast<int64_t>(oldToNew[tgt]) - static_cast<int64_t>(newIdx);
            if (delta < -512 || delta > 511) { ok = false; break; }
            op.operands[1] = delta;
          } else if (op.opcode == "VLOOPV2") {
            int end = vloopEnd[origIdx];
            int64_t newLen = static_cast<int64_t>(oldToNew[end]) - static_cast<int64_t>(newIdx + 1);
            if (newLen < 1 || newLen > 8191) { ok = false; break; }
            op.operands[1] = newLen;
          }
          auto bytes = encode(op.opcode, op.operands);
          if (bytes.size() != 4) { ok = false; break; }
          rebuilt.insert(rebuilt.end(), bytes.begin(), bytes.end());
        }
        if (ok) {
          code = std::move(rebuilt);
          hoistedAny = true;
          break;
        }
      }
      if (hoistedAny) break;
    }
    if (!hoistedAny) break;
  }
}

}  // namespace

std::pair<std::vector<uint8_t>, std::vector<VFWord>>
lowerVectorCFG(const llvm::Function& fn, const std::vector<VFWord>& args,
               const llvm::CallInst* call, VFOptions options) {
  if (options.optVfCfg && fn.getParent()) {
    bool hasConstNonPtrArg = false;
    if (call) {
      for (const auto& arg : fn.args()) {
        unsigned idx = arg.getArgNo();
        if (idx < call->arg_size() && !arg.getType()->isPointerTy() && !arg.use_empty()) {
          if (auto* c = llvm::dyn_cast<llvm::Constant>(call->getArgOperand(idx));
              c && c->getType() == arg.getType()) {
            hasConstNonPtrArg = true;
            break;
          }
        }
      }
    }
    // Selective cost-model small-loop unroller for VF single-block loops:
    //  - Inner loops (preBB != entry): tc in 2..8, bb.size() <= 16 (flattens nested VLOOPV2).
    //  - General/top-level pure compute loops: tc in 2..4, non-phi body <= 30, tc*body <= 112,
    //    zero BAR/sync calls (exposes cross-iteration VLDI/compute/VSTI scheduling and
    //    constant-offset addressing under -fno-unroll-loops without ICache bloat).
    struct SmallLoopMatch {
      llvm::BasicBlock* loopBB = nullptr;
      llvm::BasicBlock* preBB = nullptr;
      llvm::BasicBlock* exitBB = nullptr;
      llvm::PHINode* ivPhi = nullptr;
      llvm::Instruction* ivNext = nullptr;
      int64_t initVal = 0;
      int64_t stepVal = 0;
      unsigned tc = 0;
    };
    auto findSmallPureLoop = [&options](llvm::Function& f) -> SmallLoopMatch {
      for (auto& bb : f) {
        if (&bb == &f.getEntryBlock()) continue;
        auto* br = llvm::dyn_cast<llvm::BranchInst>(bb.getTerminator());
        if (!br || !br->isConditional()) continue;
        llvm::BasicBlock* exitBB = nullptr;
        bool backOnTrue = false;
        if (br->getSuccessor(0) == &bb && br->getSuccessor(1) != &bb) {
          exitBB = br->getSuccessor(1); backOnTrue = true;
        } else if (br->getSuccessor(1) == &bb && br->getSuccessor(0) != &bb) {
          exitBB = br->getSuccessor(0); backOnTrue = false;
        } else continue;
        llvm::BasicBlock* preBB = nullptr;
        unsigned predCnt = 0;
        for (auto* p : llvm::predecessors(&bb)) {
          ++predCnt;
          if (p != &bb) preBB = p;
        }
        if (predCnt != 2 || !preBB) continue;
        auto* preBr = llvm::dyn_cast<llvm::BranchInst>(preBB->getTerminator());
        if (!preBr || preBr->isConditional() || preBr->getSuccessor(0) != &bb) continue;
        if (exitBB->getSinglePredecessor() != &bb) continue;
        auto* cmp = llvm::dyn_cast<llvm::ICmpInst>(br->getCondition());
        if (!cmp || cmp->getParent() != &bb) continue;
        bool hasSyncOrBar = false;
        unsigned nonPhiBody = 0;
        for (auto& inst : bb) {
          if (llvm::isa<llvm::PHINode>(inst) || inst.isTerminator() || &inst == cmp) continue;
          ++nonPhiBody;
          if (auto* ci = llvm::dyn_cast<llvm::CallInst>(&inst); ci && ci->getCalledFunction()) {
            auto nm = ci->getCalledFunction()->getName();
            if (nm.contains("bar") || nm.contains("BAR") || nm.contains("FLAG") ||
                nm.contains("SYNC") || nm.contains("CROSS")) {
              hasSyncOrBar = true;
              break;
            }
          }
        }
        if (hasSyncOrBar || nonPhiBody == 0) continue;
        bool isInner = (preBB != &f.getEntryBlock());
        for (auto& phi : bb.phis()) {
          if (!phi.getType()->isIntegerTy() || phi.getNumIncomingValues() != 2) continue;
          auto* initC = llvm::dyn_cast<llvm::ConstantInt>(phi.getIncomingValueForBlock(preBB));
          if (!initC || initC->getBitWidth() > 64) continue;
          auto* add = llvm::dyn_cast<llvm::BinaryOperator>(phi.getIncomingValueForBlock(&bb));
          if (!add || add->getParent() != &bb || add->getOpcode() != llvm::Instruction::Add) continue;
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
          if (bd <= iv0) continue;
          if ((bd - iv0) % st != 0 && (pred == llvm::ICmpInst::ICMP_EQ || pred == llvm::ICmpInst::ICMP_NE)) continue;
          int64_t trips = (bd - iv0 + st - 1) / st;
          if (trips < 2 || trips > 8) continue;
          bool hasDynChainedMem = false;
          for (auto& mi : bb) {
            auto* mc = llvm::dyn_cast<llvm::CallInst>(&mi);
            if (!mc || !mc->getCalledFunction()) continue;
            auto mn = mc->getCalledFunction()->getName();
            bool isL = mn.starts_with("llvm.hivm.vldsx1.");
            bool isS = mn.starts_with("llvm.hivm.vstsx1.");
            if (!isL && !isS) continue;
            auto* g = llvm::dyn_cast<llvm::GetElementPtrInst>(mc->getArgOperand(isL ? 0 : 1));
            if (g && g->getParent() == &bb && g->getNumIndices() == 1 &&
                !llvm::isa<llvm::ConstantInt>(g->getOperand(1))) {
              auto* idxI = llvm::dyn_cast<llvm::Instruction>(g->getOperand(1));
              auto* innerG = llvm::dyn_cast<llvm::GetElementPtrInst>(g->getPointerOperand());
              if ((!idxI || idxI->getParent() != &bb) && innerG && innerG->getParent() == &bb) {
                hasDynChainedMem = true;
                break;
              }
            }
          }
          if (hasDynChainedMem) continue;
          bool allowInner = isInner && bb.size() <= 16;
          bool allowPureSmall = (trips <= 4 && nonPhiBody <= 12 && static_cast<unsigned>(trips) * nonPhiBody <= 40);
          if (!allowInner && !allowPureSmall) continue;
          return {&bb, preBB, exitBB, &phi, add, iv0, st, static_cast<unsigned>(trips)};
        }
      }
      return {};
    };
    bool hasTinyInner = findSmallPureLoop(const_cast<llvm::Function&>(fn)).loopBB != nullptr;
    // Check if `fn` has loop-invariant constant vdups calls outside entry block
    // that can be hoisted to entry and CSE'd.
    auto isHoistableConstVdups = [&](const llvm::Instruction& inst, const llvm::BasicBlock& entryBB) -> bool {
      if (inst.getParent() == &entryBB) return false;
      auto* c = llvm::dyn_cast<llvm::CallInst>(&inst);
      if (!c || !c->getCalledFunction() || c->arg_size() < 2) return false;
      auto name = c->getCalledFunction()->getName();
      if (!name.starts_with("llvm.hivm.vdups.z.")) return false;
      if (!llvm::isa<llvm::ConstantInt>(c->getArgOperand(0)) &&
          !llvm::isa<llvm::ConstantFP>(c->getArgOperand(0)))
        return false;
      auto* predI = llvm::dyn_cast<llvm::Instruction>(c->getArgOperand(1));
      if (!predI || predI->getParent() == &entryBB) return true;
      if (auto* pc = llvm::dyn_cast<llvm::CallInst>(predI); pc && pc->getCalledFunction()) {
        auto pn = pc->getCalledFunction()->getName();
        if ((pn == "llvm.hivm.pset.b32" || pn == "llvm.hivm.pset.b16" || pn == "llvm.hivm.pset.b8") &&
            llvm::isa<llvm::ConstantInt>(pc->getArgOperand(0)))
          return true;
      }
      return false;
    };
    bool hasHoistableVdups = false;
    bool hasHoistableLoopScalar = false;
    auto isPureHoistableScalar = [](const llvm::Instruction& inst, const llvm::BasicBlock* loopBB) -> bool {
      if (llvm::isa<llvm::PHINode>(inst) || inst.isTerminator()) return false;
      bool okOp = false;
      if (auto* bin = llvm::dyn_cast<llvm::BinaryOperator>(&inst)) {
        if (bin->getType()->isIntegerTy() && bin->getType()->getIntegerBitWidth() <= 64) {
          switch (bin->getOpcode()) {
            case llvm::Instruction::Add:
            case llvm::Instruction::Sub:
            case llvm::Instruction::Mul:
            case llvm::Instruction::Shl:
            case llvm::Instruction::LShr:
            case llvm::Instruction::AShr:
            case llvm::Instruction::And:
            case llvm::Instruction::Or:
            case llvm::Instruction::Xor:
              okOp = true;
              break;
            default: break;
          }
        }
      } else if (llvm::isa<llvm::ZExtInst>(inst) || llvm::isa<llvm::SExtInst>(inst) ||
                 llvm::isa<llvm::TruncInst>(inst)) {
        okOp = inst.getType()->isIntegerTy() && inst.getOperand(0)->getType()->isIntegerTy();
      } else if (auto* cmp = llvm::dyn_cast<llvm::ICmpInst>(&inst)) {
        okOp = cmp->getOperand(0)->getType()->isIntegerTy();
      } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&inst)) {
        okOp = sel->getType()->isIntegerTy() || sel->getType()->isPointerTy();
      } else if (llvm::isa<llvm::GetElementPtrInst>(inst)) {
        okOp = true;
      }
      if (!okOp) return false;
      for (const auto& op : inst.operands()) {
        if (auto* opI = llvm::dyn_cast<llvm::Instruction>(op.get()); opI && opI->getParent() == loopBB)
          return false;
      }
      return true;
    };
    if (fn.size() > 1) {
      const auto& entryBB = fn.getEntryBlock();
      for (const auto& bb : fn) {
        if (&bb == &entryBB) continue;
        for (const auto& inst : bb) {
          if (isHoistableConstVdups(inst, entryBB)) { hasHoistableVdups = true; break; }
        }
        // Check single-block loop for loop-invariant pure scalar ops.
        const llvm::BasicBlock* preBB = nullptr;
        unsigned predCnt = 0;
        bool hasSelfPred = false;
        for (const auto* p : llvm::predecessors(&bb)) {
          ++predCnt;
          if (p == &bb) hasSelfPred = true;
          else preBB = p;
        }
        if (hasSelfPred && predCnt == 2 && preBB) {
          for (const auto& inst : bb) {
            if (isPureHoistableScalar(inst, &bb)) { hasHoistableLoopScalar = true; break; }
          }
        }
        if (hasHoistableVdups && hasHoistableLoopScalar) break;
      }
    }
    if (hasConstNonPtrArg || hasTinyInner || hasHoistableVdups || hasHoistableLoopScalar) {
      llvm::ValueToValueMapTy vmap;
      llvm::Function* clone = llvm::CloneFunction(const_cast<llvm::Function*>(&fn), vmap);
      struct EraseGuard {
        llvm::Function* f;
        ~EraseGuard() { if (f) f->eraseFromParent(); }
      } guard{clone};
      if (call) {
        for (auto& arg : clone->args()) {
          unsigned idx = arg.getArgNo();
          if (idx < call->arg_size() && !arg.getType()->isPointerTy()) {
            if (auto* c = llvm::dyn_cast<llvm::Constant>(call->getArgOperand(idx));
                c && c->getType() == arg.getType()) {
              arg.replaceAllUsesWith(c);
            }
          }
        }
      }
      // Unroll small constant-trip single-block pure loops into their preheader.
      for (int uiter = 0; uiter < 8; ++uiter) {
        auto lm = findSmallPureLoop(*clone);
        if (!lm.loopBB) break;
        auto* loopBB = lm.loopBB;
        auto* preBB = lm.preBB;
        auto* exitBB = lm.exitBB;
        auto* ivNext = lm.ivNext;
        unsigned tc = lm.tc;
        auto* preTerm = preBB->getTerminator();
        std::unordered_map<llvm::Value*, llvm::Value*> curVal;
        for (auto& phi : loopBB->phis()) {
          curVal[&phi] = phi.getIncomingValueForBlock(preBB);
        }
        std::vector<llvm::Instruction*> bodyInsts;
        for (auto& inst : *loopBB) {
          if (llvm::isa<llvm::PHINode>(inst) || inst.isTerminator()) continue;
          if (&inst == llvm::cast<llvm::BranchInst>(loopBB->getTerminator())->getCondition()) continue;
          bodyInsts.push_back(&inst);
        }
        for (unsigned iter = 0; iter < tc; ++iter) {
          std::unordered_map<llvm::Value*, llvm::Value*> iterMap;
          for (auto& phi : loopBB->phis()) iterMap[&phi] = curVal[&phi];
          for (auto* orig : bodyInsts) {
            if (orig == ivNext) {
              iterMap[orig] = llvm::ConstantInt::get(orig->getType(), lm.initVal + static_cast<int64_t>(iter + 1) * lm.stepVal);
              continue;
            }
            auto* dup = orig->clone();
            for (unsigned oi = 0; oi < dup->getNumOperands(); ++oi) {
              if (auto it = iterMap.find(dup->getOperand(oi)); it != iterMap.end())
                dup->setOperand(oi, it->second);
            }
            dup->insertBefore(preTerm->getIterator());
            iterMap[orig] = dup;
          }
          for (auto& phi : loopBB->phis()) {
            llvm::Value* backV = phi.getIncomingValueForBlock(loopBB);
            curVal[&phi] = iterMap.count(backV) ? iterMap[backV] : backV;
          }
          // After the last iteration, replace external uses of loopBB values.
          if (iter + 1 == tc) {
            for (auto& phi : loopBB->phis()) {
              phi.replaceAllUsesWith(iterMap[&phi]);
            }
            for (auto* orig : bodyInsts) {
              orig->replaceAllUsesWith(iterMap[orig]);
            }
          }
        }
        // Redirect preBB -> exitBB and erase loopBB.
        for (auto& phi : exitBB->phis()) {
          int idx = phi.getBasicBlockIndex(loopBB);
          if (idx >= 0) phi.setIncomingBlock(idx, preBB);
        }
        llvm::cast<llvm::BranchInst>(preTerm)->setSuccessor(0, exitBB);
        loopBB->dropAllReferences();
        loopBB->eraseFromParent();
      }
      for (int iter = 0; iter < 16; ++iter) {
        bool changed = false;
        for (auto& bb : *clone) {
          for (auto it = bb.begin(); it != bb.end(); ) {
            llvm::Instruction& inst = *it++;
            if (auto* phi = llvm::dyn_cast<llvm::PHINode>(&inst)) {
              if (phi->getNumIncomingValues() == 1) {
                phi->replaceAllUsesWith(phi->getIncomingValue(0));
                phi->eraseFromParent();
                changed = true;
              }
            } else if (auto* cmp = llvm::dyn_cast<llvm::ICmpInst>(&inst)) {
              auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(cmp->getOperand(0));
              auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(cmp->getOperand(1));
              if (c0 && c1) {
                bool res = llvm::ICmpInst::compare(c0->getValue(), c1->getValue(), cmp->getPredicate());
                cmp->replaceAllUsesWith(llvm::ConstantInt::getBool(clone->getContext(), res));
                cmp->eraseFromParent();
                changed = true;
              }
            } else if (auto* sel = llvm::dyn_cast<llvm::SelectInst>(&inst)) {
              if (auto* cond = llvm::dyn_cast<llvm::ConstantInt>(sel->getCondition())) {
                sel->replaceAllUsesWith(cond->isOne() ? sel->getTrueValue() : sel->getFalseValue());
                sel->eraseFromParent();
                changed = true;
              }
            } else if (auto* uo = llvm::dyn_cast<llvm::UnaryOperator>(&inst)) {
              if (uo->getOpcode() == llvm::Instruction::FNeg && uo->getType()->isFloatTy()) {
                if (auto* cf = llvm::dyn_cast<llvm::ConstantFP>(uo->getOperand(0))) {
                  llvm::APFloat res = cf->getValueAPF();
                  res.changeSign();
                  uo->replaceAllUsesWith(llvm::ConstantFP::get(uo->getType(), res));
                  uo->eraseFromParent();
                  changed = true;
                }
              }
            } else if (auto* bin = llvm::dyn_cast<llvm::BinaryOperator>(&inst)) {
              auto* cf0 = llvm::dyn_cast<llvm::ConstantFP>(bin->getOperand(0));
              auto* cf1 = llvm::dyn_cast<llvm::ConstantFP>(bin->getOperand(1));
              if (cf0 && cf1 && bin->getType()->isFloatTy()) {
                llvm::APFloat res = cf0->getValueAPF();
                bool ok = true;
                switch (bin->getOpcode()) {
                  case llvm::Instruction::FAdd: res.add(cf1->getValueAPF(), llvm::APFloat::rmNearestTiesToEven); break;
                  case llvm::Instruction::FSub: res.subtract(cf1->getValueAPF(), llvm::APFloat::rmNearestTiesToEven); break;
                  case llvm::Instruction::FMul: res.multiply(cf1->getValueAPF(), llvm::APFloat::rmNearestTiesToEven); break;
                  case llvm::Instruction::FDiv: res.divide(cf1->getValueAPF(), llvm::APFloat::rmNearestTiesToEven); break;
                  default: ok = false; break;
                }
                if (ok) {
                  bin->replaceAllUsesWith(llvm::ConstantFP::get(bin->getType(), res));
                  bin->eraseFromParent();
                  changed = true;
                  continue;
                }
              }
              auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(bin->getOperand(0));
              auto* c1 = llvm::dyn_cast<llvm::ConstantInt>(bin->getOperand(1));
              if (c0 && c1) {
                llvm::Constant* folded = nullptr;
                const auto& a = c0->getValue();
                const auto& b = c1->getValue();
                switch (bin->getOpcode()) {
                  case llvm::Instruction::Add: folded = llvm::ConstantInt::get(bin->getType(), a + b); break;
                  case llvm::Instruction::Sub: folded = llvm::ConstantInt::get(bin->getType(), a - b); break;
                  case llvm::Instruction::Mul: folded = llvm::ConstantInt::get(bin->getType(), a * b); break;
                  case llvm::Instruction::And: folded = llvm::ConstantInt::get(bin->getType(), a & b); break;
                  case llvm::Instruction::Or:  folded = llvm::ConstantInt::get(bin->getType(), a | b); break;
                  case llvm::Instruction::Xor: folded = llvm::ConstantInt::get(bin->getType(), a ^ b); break;
                  case llvm::Instruction::Shl:
                    if (b.ult(a.getBitWidth())) folded = llvm::ConstantInt::get(bin->getType(), a.shl(b));
                    break;
                  case llvm::Instruction::LShr:
                    if (b.ult(a.getBitWidth())) folded = llvm::ConstantInt::get(bin->getType(), a.lshr(b));
                    break;
                  case llvm::Instruction::AShr:
                    if (b.ult(a.getBitWidth())) folded = llvm::ConstantInt::get(bin->getType(), a.ashr(b));
                    break;
                  case llvm::Instruction::UDiv:
                    if (!b.isZero()) folded = llvm::ConstantInt::get(bin->getType(), a.udiv(b));
                    break;
                  case llvm::Instruction::URem:
                    if (!b.isZero()) folded = llvm::ConstantInt::get(bin->getType(), a.urem(b));
                    break;
                  default: break;
                }
                if (folded) {
                  bin->replaceAllUsesWith(folded);
                  bin->eraseFromParent();
                  changed = true;
                }
              } else if (c0 || c1) {
                // Algebraic identities & commutative constant canonicalization (const on RHS).
                auto opc = bin->getOpcode();
                bool isComm = (opc == llvm::Instruction::Add || opc == llvm::Instruction::Mul ||
                               opc == llvm::Instruction::And || opc == llvm::Instruction::Or ||
                               opc == llvm::Instruction::Xor);
                if (c0 && !c1 && isComm) {
                  bin->swapOperands();
                  std::swap(c0, c1);
                  changed = true;
                }
                if (c1) {
                  llvm::Value* repl = nullptr;
                  if (opc == llvm::Instruction::Mul) {
                    if (c1->isOne()) repl = bin->getOperand(0);
                    else if (c1->isZero()) repl = llvm::ConstantInt::get(bin->getType(), 0);
                  } else if (opc == llvm::Instruction::Add || opc == llvm::Instruction::Sub ||
                             opc == llvm::Instruction::Or || opc == llvm::Instruction::Xor ||
                             opc == llvm::Instruction::Shl || opc == llvm::Instruction::LShr ||
                             opc == llvm::Instruction::AShr) {
                    if (c1->isZero()) repl = bin->getOperand(0);
                  } else if (opc == llvm::Instruction::And) {
                    if (c1->isZero()) repl = llvm::ConstantInt::get(bin->getType(), 0);
                    else if (c1->isAllOnesValue()) repl = bin->getOperand(0);
                  }
                  if (repl) {
                    bin->replaceAllUsesWith(repl);
                    bin->eraseFromParent();
                    changed = true;
                  }
                }
              }
            } else if (auto* cast = llvm::dyn_cast<llvm::CastInst>(&inst)) {
              if (auto* c0 = llvm::dyn_cast<llvm::ConstantInt>(cast->getOperand(0));
                  c0 && cast->getType()->isIntegerTy()) {
                unsigned dstBits = cast->getType()->getIntegerBitWidth();
                llvm::Constant* folded = nullptr;
                if (llvm::isa<llvm::ZExtInst>(cast))
                  folded = llvm::ConstantInt::get(cast->getType(), c0->getValue().zext(dstBits));
                else if (llvm::isa<llvm::SExtInst>(cast))
                  folded = llvm::ConstantInt::get(cast->getType(), c0->getValue().sext(dstBits));
                else if (llvm::isa<llvm::TruncInst>(cast))
                  folded = llvm::ConstantInt::get(cast->getType(), c0->getValue().trunc(dstBits));
                if (folded) {
                  cast->replaceAllUsesWith(folded);
                  cast->eraseFromParent();
                  changed = true;
                }
              }
            }
          }
          if (llvm::ConstantFoldTerminator(&bb)) changed = true;
        }
        if (llvm::EliminateUnreachableBlocks(*clone)) changed = true;
        for (auto it = std::next(clone->begin()); it != clone->end(); ) {
          llvm::BasicBlock& bb = *it++;
          if (llvm::MergeBlockIntoPredecessor(&bb)) changed = true;
        }
        if (!changed) break;
      }
      // Hoist loop-invariant pure scalar instructions out of single-block loops
      // into their unique outside predecessor (preheader). This exposes invariant
      // offsets for VLOOPV2 post-increment VLDI/VSTI promotion and eliminates
      // redundant scalar stride arithmetic inside hot vector loops.
      if (clone->size() > 1) {
        for (int licmPass = 0; licmPass < 4; ++licmPass) {
          bool hoisted = false;
          for (auto& bb : *clone) {
            if (&bb == &clone->getEntryBlock()) continue;
            llvm::BasicBlock* preBB = nullptr;
            unsigned predCnt = 0;
            bool hasSelfPred = false;
            for (auto* p : llvm::predecessors(&bb)) {
              ++predCnt;
              if (p == &bb) hasSelfPred = true;
              else preBB = p;
            }
            if (!hasSelfPred || predCnt != 2 || !preBB) continue;
            unsigned hoistedInLoop = 0;
            bool progress = true;
            while (progress && hoistedInLoop < 16) {
              progress = false;
              for (auto it = bb.begin(); it != bb.end(); ) {
                llvm::Instruction& inst = *it++;
                if (isPureHoistableScalar(inst, &bb)) {
                  inst.moveBefore(preBB->getTerminator()->getIterator());
                  ++hoistedInLoop;
                  progress = true;
                  hoisted = true;
                  if (hoistedInLoop >= 16) break;
                }
              }
            }
          }
          if (!hoisted) break;
        }
      }
      // Hoist and CSE loop-invariant constant vdups.z.* calls into entry block
      // (capped at 4 distinct constants so we don't increase vector reg pressure).
      if (clone->size() > 1) {
        auto& entryBB = clone->getEntryBlock();
        struct VdupsKey {
          std::string op;
          uint32_t bits;
          const llvm::Value* pred;
          bool operator==(const VdupsKey& o) const {
            return op == o.op && bits == o.bits && pred == o.pred;
          }
        };
        std::vector<std::pair<VdupsKey, llvm::CallInst*>> hoisted;
        std::vector<llvm::CallInst*> toHoist;
        for (auto& bb : *clone) {
          if (&bb == &entryBB) continue;
          for (auto& inst : bb) {
            if (isHoistableConstVdups(inst, entryBB))
              toHoist.push_back(llvm::cast<llvm::CallInst>(&inst));
          }
        }
        for (auto* c : toHoist) {
          uint32_t bits = 0;
          if (auto* ci = llvm::dyn_cast<llvm::ConstantInt>(c->getArgOperand(0)))
            bits = static_cast<uint32_t>(ci->getZExtValue());
          else if (auto* cf = llvm::dyn_cast<llvm::ConstantFP>(c->getArgOperand(0)))
            bits = static_cast<uint32_t>(cf->getValueAPF().bitcastToAPInt().getZExtValue());
          VdupsKey key{c->getCalledFunction()->getName().str(), bits, c->getArgOperand(1)};
          llvm::CallInst* existing = nullptr;
          for (auto& [k, inst] : hoisted) {
            if (k == key) { existing = inst; break; }
          }
          if (existing) {
            c->replaceAllUsesWith(existing);
            c->eraseFromParent();
          } else if (hoisted.size() < 4) {
            if (auto* predI = llvm::dyn_cast<llvm::Instruction>(c->getArgOperand(1));
                predI && predI->getParent() != &entryBB) {
              predI->moveBefore(entryBB.getTerminator()->getIterator());
            }
            c->moveBefore(entryBB.getTerminator()->getIterator());
            hoisted.push_back({std::move(key), c});
          }
        }
      }
      return CFGVectorSelector(*clone, args, call, options).run();
    }
  }
  return CFGVectorSelector(fn, args, call, options).run();
}

}  // namespace a5
