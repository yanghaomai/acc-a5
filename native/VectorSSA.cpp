#include "UBLayout.h"
#include "VectorSSA.h"
#include "ShortBF16.h"

#include "Isa.h"

#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>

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

// Post-RA dependence-respecting list scheduler for a single VLOOPV2 body.
// Preserves all intra-iteration RAW/WAR/WAW register edges and all store/memory
// ordering edges so every iteration has identical semantics.
std::vector<uint8_t> scheduleLoopBody(const std::vector<uint8_t>& code,
                                      size_t baseIdx, unsigned span,
                                      const std::vector<TraceInst>& trace) {
  struct Node {
    uint64_t vRead = 0, vWrite = 0;
    uint32_t pRead = 0, pWrite = 0;
    std::vector<int> sRead, sWrite;
    bool isLoad = false, isStore = false;
    int latency = 4;
  };
  std::vector<Node> nodes(span);
  for (unsigned i = 0; i < span; ++i) {
    const auto& t = trace[baseIdx + i];
    const auto& op = t.op;
    const auto& f = t.fields;
    Node& nd = nodes[i];
    auto addV = [](uint64_t& m, int64_t r) { if (r >= 0 && r < 64) m |= (1ULL << r); };
    auto addP = [](uint32_t& m, int64_t r) { if (r >= 0 && r < 32) m |= (1U << r); };
    if (op == "VLDI" && f.size() >= 5) {
      addV(nd.vWrite, f[0]);
      if (f[3] == 19 || f[3] == 1) addV(nd.vWrite, f[0] + 1);
      nd.sRead.push_back(static_cast<int>(f[1]));
      if (f[4] != 0) nd.sWrite.push_back(static_cast<int>(f[1]));
      nd.isLoad = true;
      nd.latency = 6;
    } else if (op == "VSTI" && f.size() >= 5) {
      addV(nd.vRead, f[0]);
      if (f[4] == 19 || f[4] == 1) addV(nd.vRead, f[0] + 1);
      addP(nd.pRead, f[3]);
      nd.sRead.push_back(static_cast<int>(f[1]));
      if (f.size() >= 6 && f[5] != 0) nd.sWrite.push_back(static_cast<int>(f[1]));
      nd.isStore = true;
      nd.latency = 2;
    } else if ((op == "VEXP" || op == "VLN" || op == "VSQRT" || op == "VABS" ||
                op == "VCVT_F32_BF16" || op == "VCVT_BF16_F32" ||
                op == "VCVT_F32_F16" || op == "VCVT_F16_F32" ||
                op == "VCVTFI_F32_S32" || op == "VCVTIF_S32_F32") && f.size() >= 3) {
      addV(nd.vWrite, f[0]);
      addV(nd.vRead, f[1]);
      addP(nd.pRead, f[2]);
      nd.latency = (op == "VEXP" || op == "VLN" || op == "VSQRT") ? 12 : 4;
    } else if ((op == "VADD" || op == "VSUB" || op == "VMUL" || op == "VDIV" ||
                op == "VMAX" || op == "VMIN") && f.size() >= 4) {
      addV(nd.vWrite, f[0]);
      addV(nd.vRead, f[1]);
      addV(nd.vRead, f[2]);
      addP(nd.pRead, f[3]);
      nd.latency = (op == "VDIV") ? 12 : 4;
    } else if ((op == "VADDS" || op == "VSUBS" || op == "VMULS" ||
                op == "VMAXS" || op == "VMINS") && f.size() >= 4) {
      addV(nd.vWrite, f[0]);
      addV(nd.vRead, f[1]);
      nd.sRead.push_back(static_cast<int>(f[2]));
      addP(nd.pRead, f[3]);
      nd.latency = 4;
    } else {
      return {};
    }
  }

  auto overlapS = [](const std::vector<int>& a, const std::vector<int>& b) {
    for (int x : a) for (int y : b) if (x == y) return true;
    return false;
  };
  std::vector<std::vector<std::pair<unsigned, int>>> adj(span);
  std::vector<unsigned> inDeg(span, 0);
  for (unsigned i = 0; i < span; ++i) {
    for (unsigned j = i + 1; j < span; ++j) {
      bool raw = (nodes[i].vWrite & nodes[j].vRead) ||
                 (nodes[i].pWrite & nodes[j].pRead) ||
                 overlapS(nodes[i].sWrite, nodes[j].sRead);
      bool war = (nodes[i].vRead & nodes[j].vWrite) ||
                 (nodes[i].pRead & nodes[j].pWrite) ||
                 overlapS(nodes[i].sRead, nodes[j].sWrite);
      bool waw = (nodes[i].vWrite & nodes[j].vWrite) ||
                 (nodes[i].pWrite & nodes[j].pWrite) ||
                 overlapS(nodes[i].sWrite, nodes[j].sWrite);
      bool mem = (nodes[i].isStore && (nodes[j].isStore || nodes[j].isLoad)) ||
                 (nodes[i].isLoad && nodes[j].isStore);
      if (raw || war || waw || mem) {
        int w = raw ? nodes[i].latency : 1;
        adj[i].push_back({j, w});
        ++inDeg[j];
      }
    }
  }

  std::vector<int> height(span, 0);
  for (int i = static_cast<int>(span) - 1; i >= 0; --i) {
    int h = nodes[i].latency;
    for (auto [j, w] : adj[i]) h = std::max(h, w + height[j]);
    height[i] = h;
  }

  std::vector<int> readyCycle(span, 0);
  std::vector<bool> done(span, false);
  std::vector<unsigned> order;
  order.reserve(span);
  int cycle = 0;
  for (unsigned step = 0; step < span; ++step) {
    unsigned best = span;
    int bestStart = 0;
    for (unsigned i = 0; i < span; ++i) {
      if (done[i] || inDeg[i] != 0) continue;
      int st = std::max(cycle, readyCycle[i]);
      if (best == span || st < bestStart ||
          (st == bestStart && (height[i] > height[best] ||
                               (height[i] == height[best] && i < best)))) {
        best = i;
        bestStart = st;
      }
    }
    if (best == span) return {};
    done[best] = true;
    order.push_back(best);
    cycle = bestStart + 1;
    for (auto [j, w] : adj[best]) {
      readyCycle[j] = std::max(readyCycle[j], bestStart + w);
      --inDeg[j];
    }
  }

  std::vector<uint8_t> out;
  out.reserve(4 * span);
  for (unsigned idx : order) {
    size_t off = (baseIdx + idx) * 4;
    out.insert(out.end(), code.begin() + off, code.begin() + off + 4);
  }
  return out;
}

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
        size_t baseIdx = static_cast<size_t>(at - code.begin()) / 4;
        auto sched = scheduleLoopBody(code, baseIdx, span, *trace);
        if (sched.size() == 4 * span) {
          result.insert(result.end(), sched.begin(), sched.end());
          at += 4*span*reps;
          continue;
        }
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
  // For lane i, a zero-based VCI followed by logical right shifts is i >> k.
  std::unordered_map<Value, unsigned> laneShifts;
  struct Store {
    uint32_t start, end;
    bool fullFloat = false, reloaded = false;
  };
  std::vector<Store> stored;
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
    if (pair) {
      for (const auto& entry : predicates)
        if (entry.second!=pinned) busy.reset(entry.second);
      for (int reg=2; reg<=6; reg+=2) if (!busy.test(reg) && !busy.test(reg+1)) {
        for (auto it=predicates.begin();it!=predicates.end();) {
          if (it->second==reg || it->second==reg+1) it=predicates.erase(it);
          else ++it;
        }
        return reg;
      }
    }
    throw std::invalid_argument("VF SSA: predicate register exhaustion");
  }

  Predicate active(Value mask, int width, bool finalStore = false) {
    auto it = masks.find(mask);
    check(it != masks.end() && it->second.width == width, "incompatible mask");
    int count = it->second.count;
    auto key = std::make_pair(width, count);
    auto pg = predicates.find(key);
    if (pg != predicates.end()) return {count, pg->second};
    // At the final scalar store P1 can be overwritten even if previously used.
    int reg = finalStore ? 1 : nextPredicate();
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
      if (delta<-32768 || delta>=32768) emit("SMOVK",{21,uint32_t(delta)>>16,1});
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
    check(!stored.empty(), "missing vector store");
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
            int pd=nextPredicate();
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
    } else pd=nextPredicate();
    check(valid>0,"inactive carry input");
    write(result[0],s32,valid,withCarry ? "VADDCS" : "VADDC",{x.reg,y.reg,p.reg,pd});
    if (result[1]) carries.emplace(result[1],Predicate{valid,pd});
    return;
  }
  if (op=="pset.b32") {
    arity(1);
    auto pattern=imm(0);
    check(inst.getType()==pred && pattern<=7,"invalid word PSET");
    int count=!pattern ? 64 : pattern<=4 ? int(pattern) : 1<<(pattern-2);
    masks.emplace(&inst,Mask{count,2,pattern==1,int(pattern)});
    return;
  }
  if (op=="pnot.z") {
    arity(2);
    if (masks.count(arg(0))) {
      auto a=active(arg(0),2), p=active(arg(1),2);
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
    int pd=nextPredicate();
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
    int pd=nextPredicate();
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
    check(inst.getType() == pred && imm(1) == 0 && (pattern <= 7 || pattern == 12 || (width == 0 && pattern == 8)),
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
  if (op == "vci.v64i32") {
    arity(2);
    check(imm(1) == 0, "only ascending VCI is supported");
    auto start = imm(0);
    if (!start) laneShifts.emplace(&inst,0);
    if (start <= UINT32_MAX - 63) upperBounds.emplace(&inst,start+63);
    write(&inst,s32,64,"VCI_I32",{scalar(0,s32),0});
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
    if (bound(arg(1)) >= unsigned(data.valid)) {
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
    auto x = read(arg(0), word ? s32 : s16);
    auto half = imm(1);
    check(half <= 1, "invalid pack half");
    // Only the low half of the destination contains packed elements.
    write(&inst,word ? s16 : s8,x.valid,word ? "VPACK_B32" : "VPACK_B16",{x.reg,half});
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
    int pd = nextPredicate();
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
    int pd = nextPredicate();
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
    if (ty == s32 && !scalarRegs.count(arg(0))) upperBounds.emplace(&inst,imm(0));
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
    write(&inst,s32,1,"VCMIN_I32",{x.reg,p.reg},true);
    return;
  }
  if (op == "vcadd.s.x.v64f32.v64f32" || op == "vcmax.s.x.v64f32") {
    arity(2);
    auto x = read(arg(0), f32);
    auto p = active(arg(1), 2);
    check(p.count == 64 && x.valid == 64, "reduction requires a full vector");
    write(&inst, f32, 1, op == "vcmax.s.x.v64f32" ? "VCMAX" : "VCADD",
          {x.reg, p.reg}, true);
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
  if (op == "vgather2.v300.v64s32" || op == "vgather2.v300.v128s16") {
    arity(3);
    bool half = op == "vgather2.v300.v128s16";
    auto type = half ? s16 : s32;
    uint32_t bytes = half ? 2 : 4;
    auto indices = read(arg(1), type);
    auto p = active(arg(2), half ? 1 : 2);
    check(indices.valid >= p.count, "inactive gather index");
    uint32_t last = bound(arg(1));
    check(last < ubSize / bytes, "unbounded gather index");
    auto a = access(arg(0), bytes * (last + 1));
    write(&inst, type, p.count, half ? "VGATHER2_B16" : "VGATHER2_B32", {a.slot, indices.reg, p.reg});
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
  if (op == "vshrs.u.x.v64i32" || op == "vshls.u.x.v64i32" || op=="vshrs.s.x.v64i32") {
    arity(3);
    auto x = read(arg(0), s32);
    auto* amount = llvm::dyn_cast<llvm::ConstantInt>(arg(1));
    auto p = active(arg(2), 2);
    check(amount && amount->getBitWidth() == 16 &&
          amount->getZExtValue() < 32, "invalid shift mask or amount");
    bool right = op == "vshrs.u.x.v64i32";
    auto shift = static_cast<int>(amount->getZExtValue());
    if (right) upperBounds.emplace(&inst, bound(arg(0)) >> shift);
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
    int pd=nextPredicate();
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
    auto mask = masks.find(arg(5));
    check(mask != masks.end() && mask->second.first == single, "wrong store predicate");
    if (!mask->second.count) {
      check(type==s32 && dist==2 && mask->second.width==2,"invalid empty word store");
      (void)access(arg(1),size,byteOffset(2));
      return;
    }
    bool full = type == f32 && dist == 2 && mask->second.count == 64;
    auto extent = mask->second.count * (packByte ? 1u : packHalf ? 2u : 1u << width);
    auto a = access(arg(1), size, byteOffset(2), single ? Mode::Broadcast : full ? Mode::Update : Mode::Normal, extent, true);
    auto p = active(arg(5), singleHalf ? 2 : width, single && inst.getNextNode()==&fn.front().back());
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
    int pd = nextPredicate();
    emit(type==s16 ? "VCMP_NE_I16" : "VCMP_NE_F16",{pd,x.reg,y.reg,p.reg});
    comparisons.emplace(&inst,Predicate{p.count,pd});
    predicateUses.emplace(&inst,inst.getNumUses());
    return;
  }
  if (op == "vdup.z.v64f32") {
    arity(3);
    auto x = read(arg(0), f32);
    auto p = active(arg(1), 2);
    check(imm(2) == 1 && x.valid >= 1, "unsupported vector duplicate mode");
    write(&inst, f32, p.count, "VDUP_F32", {x.reg, p.reg});
    return;
  }
  if (stem == "vdups.z") {
    arity(3);
    check(imm(2) == 1, "unsupported duplicate mode");
    int sn = scalar(0, type);
    if (type == s32) upperBounds.emplace(&inst, imm(0));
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
      {"vabs.x", "VABS"}, {"vsqrt.x", "VSQRT"}, {"vexp.x", "VEXP"}, {"vln.x", "VLN"}};
  if (unary.count(stem) && (type == f32 || type == f16 || stem == "vabs.x")) {
    arity(2);
    Vec x = read(arg(0), type);
    auto p = active(arg(1), width);
    check(x.valid >= p.count, "inactive unary operand");
    std::string opcode = unary.at(stem);
    if (type != f32) opcode += type == f16 ? "_F16" : type == s16 ? "_I16" : "_I32";
    write(&inst, type, p.count, opcode, {x.reg, p.reg});
    return;
  }
  static const std::map<std::string, std::string> scaled = {
      {"vmuls.s.x.v64i32", "VMULS_I32"},
      {"vmuls.s.x.v64f32", "VMULS"}, {"vadds.s.x.v64f32", "VADDS"},
      {"vadds.s.x.v128i16", "VADDS_I16"}, {"vmins.s.x.v128i16", "VMINS_I16"},
      {"vmaxs.s.x.v128i16", "VMAXS_I16"},
      {"vmins.s.x.v64f32", "VMINS_F32"}, {"vmaxs.s.x.v64f32", "VMAXS_F32"},
      {"vadds.u.x.v64i32", "VADDS_U32"}, {"vadds.s.x.v64i32", "VADDS_I32"}, {"vmins.s.x.v64i32", "VMINS_I32"},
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
    write(&inst, type, p.count, scaled.at(op), {x.reg, mode, p.reg});
    return;
  }

  static const std::map<std::string, std::string> integerCompare = {
      {"vcmp.eq.s.z", "VCMP_EQ"}, {"vcmp.ne.s.z", "VCMP_NE"},
      {"vcmp.lt.s.z", "VCMP_LT"}, {"vcmp.le.s.z", "VCMP_LE"},
      {"vcmp.gt.s.z", "VCMP_GT"}, {"vcmp.ge.s.z", "VCMP_GE"}};
  static const std::map<std::string, std::string> floatCompare = {
      {"vcmp.gt.s.z.v64f32", "VCMP_GT"}, {"vcmp.lt.s.z.v64f32", "VCMP_LT"},
      {"vcmp.le.s.z.v128f16", "VCMP_LE_F16"},
      {"vcmp.le.s.z.v64f32", "VCMP_LE_F32"}, {"vcmp.ge.s.z.v64f32", "VCMP_GE_F32"},
      {"vcmp.eq.s.z.v64f32", "VCMP_EQ"}, {"vcmp.ne.s.z.v64f32", "VCMP_NE_F32"}};
  const auto& compare = integer ? integerCompare : floatCompare;
  auto cmp = compare.find(integer ? stem : op);
  static const std::map<std::string, std::pair<std::string, std::string>> logic = {
      {"vand.x", {"VAND_B16", "VAND"}}, {"vor.x", {"VOR_B16", "VOR_B32"}},
      {"vxor.x", {"VXOR_B16", "VXOR_B32"}}};
  auto bitOp = integer ? logic.find(stem) : logic.end();
  static const std::map<std::string, std::string> binary = {
      {"vadd.s.x", "VADD"}, {"vsub.s.x", "VSUB"}, {"vmul.s.x", "VMUL"},
      {"vdiv.s.x", "VDIV"}, {"vmax.s.x", "VMAX"}, {"vmin.s.x", "VMIN"}};
  if (type == s32 && (stem == "vadd.u.x" || stem == "vsub.u.x")) {
    arity(3);
    auto x = read(arg(0),s32), y = read(arg(1),s32);
    auto p = active(arg(2),2);
    check(std::min(x.valid,y.valid) >= p.count,"inactive unsigned operand");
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
                 (width==2 && (p.count==1 || p.count==4 || p.count==16 || p.count==32))),"incompatible comparison width");
  int valid = p.count;
  // The reduction template combines lane zero with a broadcast under PALL.
  // Track lane zero as the only defined result, even though PALL was issued.
  if (((type == f32 && (stem == "vadd.s.x" || stem == "vmax.s.x")) ||
       (type==s32 && stem=="vmin.s.x")) && y.reduced &&
      p.count == 64 && (x.valid == 64 || x.valid == 1)) valid = 1;
  else if (sel) valid = std::min({x.valid,y.valid,p.count});
  else check(std::min(x.valid, y.valid) >= valid, "inactive binary operand "+op);
  // VSEL consumes the false arm beyond a static active prefix. These
  // lanes stay defined up to the false operand's limit, even for short VL.
  if (sel && !compareSelect && x.valid>=p.count) valid = y.valid;
  if (cmp != compare.end()) {
    check(inst.getType() == pred && ((width == 2 && (valid == 1 || valid == 4 || valid == 16 || valid == 32)) || valid == lanes), "invalid comparison mask");
    int pd = nextPredicate();
    auto opcode = cmp->second;
    if (integer) opcode += width == 1 ? "_I16" : "_I32";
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
    write(&inst, type, valid, binary.at(stem), {x.reg, y.reg, p.reg, aluType});
  } else {
    if (stem == "vand.x") upperBounds.emplace(&inst, std::min(bound(arg(0)), bound(arg(1))));
    std::string opcode = "VEXPDIF";
    if (sel) {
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

}  // namespace a5
