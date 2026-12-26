#include "Machine.h"
#include "Isa.h"
#include <algorithm>
#include <array>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace a5 {
namespace {
// Only integer instructions with a write-only destination may be commoned.
// Unknown operations conservatively clobber all their virtual operands.
bool pure(const Instruction& ins) {
  static const std::unordered_set<std::string> allowed = {
    "MOVI","ADDI","SUBI","MULI","ADD","SUB","MUL","AND","OR","XOR",
    "ZEROEXT","SIGNEXT","NEG","MAX","MIN","SBCNT1","CLZ","NOT"
  };
  if (ins.helper >= 0 || !allowed.count(ins.opcode)) return false;
  const auto& a = ins.args;
  if (a.size() < 2 || a.size() > 3 || !a[0].virt) return false;
  if (ins.opcode == "MOVI") return a.size() == 2 && !a[1].virt;
  if (!a[1].virt) return false; // Never value-number fixed physical registers.
  if (ins.opcode == "NEG" || ins.opcode == "SBCNT1" || ins.opcode == "CLZ") return a.size() == 2;
  bool immediate = ins.opcode == "NOT" || ins.opcode == "ADDI" || ins.opcode == "SUBI" ||
                   ins.opcode == "MULI" || ins.opcode == "SIGNEXT" ||
                   ins.opcode == "ZEROEXT";
  return a.size() == 3 && a[2].virt != immediate;
}

bool readOnly(const Instruction& ins, bool reuseCubeDescriptors) {
  // These operations write tensor storage, never their X-register operands.
  // The operation itself remains in place. Only its scalar inputs can alias.
  if (reuseCubeDescriptors) {
    static const std::set<std::string> cubeReads = {
      "MOV_OUT_TO_L1_MULTI_ND2NZ","MOV_OUT_TO_L1_ALIGN_V2",
      "LOAD_L1_TO_L0A_2DV2","LOAD_L1_TO_L0B_2DV2",
      "LOAD_L1_TO_L0A_MX_2DV2","LOAD_L1_TO_L0B_MX_2DV2",
      "MMAD","MMAD_MX","FIX_L0C_TO_OUT","FIX_L0C_TO_UB","SET_L1_2D"
    };
    if (cubeReads.count(ins.opcode)) return true;
  }
  static const std::set<std::string> reads = {
    "CMP","ST","ST_IO","STI_IO_B32","PUSH_PB","MOV_X2SPR","MOV_OUT_TO_UB_ALIGN_V2",
    "MOV_UB_TO_OUT_ALIGN_V2","MOV_UB_TO_UB","SET_FLAG_V","WAIT_FLAG_V",
    "SET_FLAG","WAIT_FLAG"
  };
  return reads.count(ins.opcode);
}
} // namespace

void simplify(MachineFunction& fn, bool reuseCubeDescriptors, bool spillSafe) {
  const size_t n = fn.body.size();
  std::vector<size_t> first(fn.registers,n), last(fn.registers), write(fn.registers);
  std::vector<bool> cut(n);
  bool call = false;
  for (size_t i = 0; i < n; ++i) {
    const auto& ins = fn.body[i];
    // A raw displacement or PC read is not relocated by the assembler.
    if ((ins.opcode.rfind("JUMP",0)==0 && !ins.symbolic) ||
        (ins.opcode=="MOV_SPR2X" && ins.helper<0 && ins.args.at(1).value==0)) return;
    if (ins.helper >= 0) call = true;
    cut[i] = call || ins.symbolic || ins.opcode=="LABEL" || ins.opcode=="PC_TABLE" ||
             ins.opcode=="VF" || ins.opcode=="END";
    if (ins.opcode=="VF") call = false;
    for (size_t j = 0; j < ins.args.size(); ++j) {
      auto a = ins.args[j];
      if (!a.virt) continue;
      first.at(a.value) = std::min(first.at(a.value),i);
      last[a.value] = i;
      if (cut[i] || (!readOnly(ins,reuseCubeDescriptors) && (!j || !pure(ins)))) write[a.value] = i;
    }
  }
  for (auto r : fn.liveOut) if (r.virt) last.at(r.value) = n;

  // Track whether a block-local value is observed only modulo 2^32.
  // Demand flows through low-word arithmetic, never through right shifts,
  // comparisons, memory operations or implicit reads of a two-address op.
  enum Demand : unsigned char { Unseen, Low, Full };
  std::vector<Demand> demand(fn.registers,Unseen);
  std::vector<bool> redundant(n);
  static const std::set<std::string> lowOps{
      "ADD","ADDI","SUB","SUBI","MUL","MULI","AND","OR","XOR","NEG"};
  using Key = std::pair<std::string,std::vector<std::pair<bool,int64_t>>>;
  std::vector<Instruction> out;
  std::vector<unsigned> alias(fn.registers);
  for (unsigned i = 0; i < fn.registers; ++i) alias[i] = i;
  for (size_t begin = 0; begin < n;) {
    if (cut[begin]) {
      out.push_back(fn.body[begin++]);
      continue;
    }
    size_t end = begin+1;
    while (end < n && !cut[end]) ++end;
    for (size_t i=end; i-- > begin;) {
      const auto& ins=fn.body[i];
      const auto& args=ins.args;
      // Each segment has its own register history. Values spanning a cut
      // may also be consumed along another path, including a backedge.
      if (!pure(ins)) {
        for (auto a:args) if (a.virt) demand[a.value]=Full;
        continue;
      }
      auto dst=args[0].value;
      bool word=(ins.opcode=="ZEROEXT" || ins.opcode=="SIGNEXT") && args[2].value==2;
      const auto& def=fn.body[first[dst]];
      bool local=first[dst]>=begin && last[dst]<end && pure(def) &&
                 def.args[0].value==dst &&
                 std::none_of(def.args.begin()+1,def.args.end(),[&](Operand a) {
                   return a.virt && a.value==dst;
                 });
      bool low=local && demand[dst]==Low;
      if (word && low && args[1].value==dst) redundant[i]=true;
      demand[dst]=Unseen;
      bool readsLow=word || (low && lowOps.count(ins.opcode));
      for (size_t j=1; j<args.size(); ++j) if (args[j].virt) {
        auto& need=demand[args[j].value];
        if (!readsLow) need=Full;
        else if (need==Unseen) need=Low;
      }
    }

    std::map<Key,unsigned> available;
    for (size_t i = begin; i < end;) {
      if (redundant[i]) { ++i; continue; }
      size_t next = i+1;
      auto ins = fn.body[i];
      for (auto& a : ins.args) if (a.virt) a.value = alias[a.value];
      if (pure(ins)) {
        const auto dst = unsigned(ins.args[0].value);
        Key key{ins.opcode,{}};
        bool stable = true;
        for (size_t j = 1; j < ins.args.size(); ++j) {
          auto a = ins.args[j];
          key.second.emplace_back(a.virt,a.value);
          if (a.virt && write[a.value] >= i) stable = false;
        }
        // A MOVI plus adjacent same-register MOVKs forms one definition.
        // Never match an intermediate prefix or a PC-relative call fixup.
        while (ins.opcode=="MOVI" && next < end) {
          const auto& k = fn.body[next];
          if (k.opcode!="MOVK" || k.args.size()!=3 || !k.args[0].virt ||
              k.args[0].value!=dst || k.args[1].virt || k.args[2].virt) break;
          key.second.emplace_back(false,k.args[1].value);
          key.second.emplace_back(false,k.args[2].value);
          ++next;
        }
        // A replacement cannot escape its straight-line region, overlap an
        // earlier PHI definition, or alias a two-address update.
        if (stable && first[dst]==i && write[dst]==next-1) {
          auto prior = available.emplace(key,dst).first;
          bool copy = ins.opcode=="ADDI" && ins.args.size()==3 && ins.args[1].virt &&
                      !ins.args[2].virt && ins.args[2].value==0;
          if (last[dst] < end && (copy || prior->second!=dst)) {
            alias[dst] = copy ? unsigned(ins.args[1].value) : prior->second;
            prior->second = alias[dst];
            i = next;
            continue;
          }
        }
      }
      out.push_back(std::move(ins));
      while (++i < next) out.push_back(fn.body[i]);
    }
    begin = end;
  }
  if (out.size() == n) return;
  auto peakPressure = [](const MachineFunction& m) -> size_t {
    const size_t sz = m.body.size();
    std::vector<size_t> lo(m.registers, sz), hi(m.registers, 0);
    for (size_t i = 0; i < sz; ++i) {
      for (auto a : m.body[i].args) {
        if (!a.virt || a.value < 0 || size_t(a.value) >= m.registers) continue;
        lo[size_t(a.value)] = std::min(lo[size_t(a.value)], i);
        hi[size_t(a.value)] = i;
      }
    }
    for (auto r : m.liveOut)
      if (r.virt && r.value >= 0 && size_t(r.value) < m.registers)
        hi[size_t(r.value)] = sz;
    std::vector<int> diff(sz + 2, 0);
    for (unsigned v = 0; v < m.registers; ++v) {
      if (lo[v] < sz) {
        ++diff[lo[v]];
        --diff[std::min(hi[v] + 1, sz + 1)];
      }
    }
    size_t peak = 0;
    int cur = 0;
    for (size_t i = 0; i <= sz; ++i) {
      cur += diff[i];
      if (cur > 0) peak = std::max(peak, size_t(cur));
    }
    return peak;
  };
  size_t origPeak = spillSafe ? peakPressure(fn) : 0;
  fn.body.swap(out);
  // Reusing an earlier result can extend its interval over a pressure peak.
  // Keep the original lowering if the target cannot allocate the new one,
  // unless spillSafe is set and the simplification is pressure-reducing/neutral.
  try { (void)allocate(fn); }
  catch (const std::runtime_error&) {
    if (!spillSafe || peakPressure(fn) > origPeak) {
      fn.body.swap(out);
    }
  }
}

namespace {
[[noreturn]] void pressure() {
  throw std::runtime_error("A5 scalar register pressure exceeds 28 live values");
}

// Register argument mask, then the subset fully defined without reading.
// MOVK, shifts and SBITSET are read-modify-write, never kills. Every virtual
// argument is included even if a future instruction adds an extra operand.
struct Effects { unsigned regs, defs; };
Effects effects(const std::string& op) {
  static const std::unordered_map<std::string,Effects> table = {
    {"MOVI",{1,1}}, {"MOV_SPR2X",{1,1}}, {"PC_TABLE",{1,1}},
    {"ADDI",{3,1}}, {"SUBI",{3,1}}, {"MULI",{3,1}}, {"SIGNEXT",{3,1}},
    {"ZEROEXT",{3,1}}, {"NOT",{3,1}}, {"NEG",{3,1}}, {"CONV",{3,1}},
    {"SBCNT1",{3,1}}, {"CLZ",{3,1}}, {"LD_IO",{3,1}}, {"LD_DEV",{3,1}},
    {"ADD",{7,1}}, {"SUB",{7,1}}, {"MUL",{7,1}}, {"DIV",{7,1}},
    {"REM",{7,1}}, {"AND",{7,1}}, {"OR",{7,1}}, {"XOR",{7,1}},
    {"MAX",{7,1}}, {"MIN",{7,1}}, {"LD",{7,1}}, {"LDP",{7,3}},
    {"MOVK",{1,0}}, {"SHLI",{1,0}}, {"SHRI",{1,0}}, {"SHL",{3,0}},
    {"SHR",{3,0}}, {"SBITSET0",{3,0}}, {"SBITSET1",{3,0}},
    {"INSERT",{3,0}}, {"INSERTI",{1,0}},
    {"CMP",{3,0}}, {"CMPI",{1,0}}, {"SEL",{7,1}}, {"ST",{7,0}}, {"ST_IO",{3,0}}, {"STP",{7,0}},
    {"ST_DEV",{3,0}}, {"STI_IO_B32",{2,0}}, {"PUSH_PB",{15,0}},
    {"MOV_X2SPR",{2,0}}, {"MOVEMASK",{2,0}}, {"VF",{1,0}}, {"DCCI",{1,0}}, {"DC_PRELOADI",{1,0}}, {"PRELOAD",{3,0}},
    {"SET_FLAG",{4,0}}, {"WAIT_FLAG",{4,0}}, {"SET_FLAG_V",{2,0}},
    {"WAIT_FLAG_V",{2,0}}, {"SET_CROSS_CORE",{2,0}},
    {"WAIT_FLAG_DEV",{2,0}}, {"WAIT_FLAG_DEV_V",{1,0}},
    {"MOV_OUT_TO_UB_ALIGN_V2",{15,0}}, {"MOV_UB_TO_OUT_ALIGN_V2",{15,0}},
    {"MOV_UB_TO_UB",{7,0}}, {"ND_DMA_OUT_TO_UB_B8",{15,0}},
    {"ND_DMA_OUT_TO_UB_B16",{15,0}},
    {"ND_DMA_OUT_TO_UB_B32",{15,0}}, {"MOV_UB_TO_L1",{7,0}},
    {"MOV_OUT_TO_L1_MULTI_ND2NZ",{15,0}}, {"MOV_OUT_TO_L1_ALIGN_V2",{15,0}},
    {"MMAD",{15,0}}, {"MMAD_MX",{15,0}}, {"FIX_L0C_TO_OUT",{15,0}},
    {"FIX_L0C_TO_UB",{15,0}},
    {"LOAD_L1_TO_L0A_2DV2",{15,0}}, {"LOAD_L1_TO_L0B_2DV2",{15,0}},
    {"LOAD_L1_TO_L0A_MX_2DV2",{15,0}}, {"LOAD_L1_TO_L0B_MX_2DV2",{15,0}},
    {"SET_L1_2D",{3,0}},
    {"LABEL",{}}, {"END",{}}, {"BAR",{}}, {"DSB",{}}, {"NOP",{}},
    {"JUMPI",{}}, {"JUMPCI",{}}, {"SET_FLAGI",{}}, {"WAIT_FLAGI",{}},
    {"SET_FLAGI_V",{}}, {"WAIT_FLAGI_V",{}}, {"WAIT_FLAG_DEVI",{}},
    {"SET_INTRA_BLOCKI",{}}, {"WAIT_INTRA_BLOCKI",{}},
    {"SET_INTRA_BLOCKI_V",{}}, {"WAIT_INTRA_BLOCKI_V",{}},
    {"SET_INTRA_BLOCK",{2,0}}, {"WAIT_INTRA_BLOCK",{2,0}},
    {"SET_INTRA_BLOCK_V",{1,0}}, {"WAIT_INTRA_BLOCK_V",{1,0}}
  };
  auto it = table.find(op);
  if (it==table.end()) pressure(); // no proof of register effects
  return it->second;
}

struct SparseLiveSet {
  std::vector<unsigned> dense;
  std::vector<int> pos;
  explicit SparseLiveSet(size_t numV) : pos(numV, -1) { dense.reserve(64); }
  void clear() {
    for (unsigned v : dense) pos[v] = -1;
    dense.clear();
  }
  bool has(unsigned v) const { return pos[v] >= 0; }
  bool insert(unsigned v) {
    if (pos[v] >= 0) return false;
    pos[v] = int(dense.size());
    dense.push_back(v);
    return true;
  }
  bool erase(unsigned v) {
    int p = pos[v];
    if (p < 0) return false;
    unsigned last = dense.back();
    dense[p] = last;
    pos[last] = p;
    dense.pop_back();
    pos[v] = -1;
    return true;
  }
  size_t size() const { return dense.size(); }
};

struct FastCFG {
  struct InstInfo {
    uint32_t useOff = 0, defOff = 0;
    uint16_t useLen = 0, defLen = 0;
    size_t branch = 0;
    bool fall = false;
  };
  struct Block {
    size_t start = 0, end = 0;
    int succ0 = -1, succ1 = -1;
    bool exits = false;
  };
  std::vector<InstInfo> insts;
  std::vector<unsigned> regPool;
  std::vector<Block> blocks;
  std::vector<size_t> bbOf;
  size_t nWords = 0;
  std::vector<uint64_t> bbIn, bbOut;
  std::vector<unsigned> compactToOrig;

  void computeLiveness(size_t n, unsigned numV, const std::vector<unsigned>& outputs) {
    if (n == 0) { nWords = 0; return; }
    // Compact only referenced vertices so bitsets stay minimal even after many spills.
    std::vector<int> origToCompact(numV, -1);
    compactToOrig.clear();
    auto mapV = [&](unsigned v) -> unsigned {
      int c = origToCompact[v];
      if (c < 0) {
        c = int(compactToOrig.size());
        origToCompact[v] = c;
        compactToOrig.push_back(v);
      }
      return unsigned(c);
    };
    for (unsigned v : outputs) mapV(v);
    for (unsigned v : regPool) mapV(v);
    const size_t numC = compactToOrig.size();
    nWords = (numC + 63) / 64;
    if (nWords == 0) nWords = 1;

    std::vector<uint8_t> isLeader(n, 0);
    isLeader[0] = 1;
    for (size_t i = 0; i < n; ++i) {
      if (insts[i].branch < n) {
        isLeader[insts[i].branch] = 1;
        if (i + 1 < n) isLeader[i + 1] = 1;
      }
      if (!insts[i].fall && i + 1 < n) isLeader[i + 1] = 1;
    }
    bbOf.assign(n, 0);
    blocks.clear();
    for (size_t i = 0; i < n; ++i) {
      if (isLeader[i]) {
        if (!blocks.empty()) blocks.back().end = i;
        Block b;
        b.start = i;
        blocks.push_back(b);
      }
      bbOf[i] = blocks.size() - 1;
    }
    blocks.back().end = n;

    const size_t nB = blocks.size();
    std::vector<std::vector<size_t>> bbPreds(nB);
    for (size_t bi = 0; bi < nB; ++bi) {
      auto& b = blocks[bi];
      const auto& last = insts[b.end - 1];
      if (last.fall && b.end < n) {
        b.succ0 = int(bbOf[b.end]);
      } else if (last.fall || last.branch == n) {
        b.exits = true;
      }
      if (last.branch != n) {
        int tgt = int(bbOf[last.branch]);
        if (b.succ0 < 0) b.succ0 = tgt;
        else if (b.succ0 != tgt) b.succ1 = tgt;
      }
      if (b.succ0 >= 0) bbPreds[size_t(b.succ0)].push_back(bi);
      if (b.succ1 >= 0) bbPreds[size_t(b.succ1)].push_back(bi);
    }

    std::vector<uint64_t> bbUse(nB * nWords, 0), bbDef(nB * nWords, 0);
    for (size_t bi = 0; bi < nB; ++bi) {
      uint64_t* uBits = bbUse.data() + bi * nWords;
      uint64_t* dBits = bbDef.data() + bi * nWords;
      for (size_t i = blocks[bi].start; i < blocks[bi].end; ++i) {
        const auto& ins = insts[i];
        for (uint16_t k = 0; k < ins.useLen; ++k) {
          unsigned c = unsigned(origToCompact[regPool[ins.useOff + k]]);
          if (!((dBits[c >> 6] >> (c & 63)) & 1ULL))
            uBits[c >> 6] |= 1ULL << (c & 63);
        }
        for (uint16_t k = 0; k < ins.defLen; ++k) {
          unsigned c = unsigned(origToCompact[regPool[ins.defOff + k]]);
          dBits[c >> 6] |= 1ULL << (c & 63);
        }
      }
    }

    std::vector<uint64_t> outBits(nWords, 0);
    for (unsigned v : outputs) {
      unsigned c = unsigned(origToCompact[v]);
      outBits[c >> 6] |= 1ULL << (c & 63);
    }

    bbIn.assign(nB * nWords, 0);
    bbOut.assign(nB * nWords, 0);
    std::vector<uint8_t> dirty(nB, 1);
    bool anyDirty = true;
    while (anyDirty) {
      anyDirty = false;
      for (size_t bi = nB; bi--;) {
        if (!dirty[bi]) continue;
        dirty[bi] = 0;
        const auto& b = blocks[bi];
        uint64_t* out = bbOut.data() + bi * nWords;
        uint64_t* in = bbIn.data() + bi * nWords;
        const uint64_t* uBits = bbUse.data() + bi * nWords;
        const uint64_t* dBits = bbDef.data() + bi * nWords;
        const uint64_t* s0 = b.succ0 >= 0 ? (bbIn.data() + size_t(b.succ0) * nWords) : nullptr;
        const uint64_t* s1 = b.succ1 >= 0 ? (bbIn.data() + size_t(b.succ1) * nWords) : nullptr;
        bool changed = false;
        for (size_t w = 0; w < nWords; ++w) {
          uint64_t ow = b.exits ? outBits[w] : 0ULL;
          if (s0) ow |= s0[w];
          if (s1) ow |= s1[w];
          out[w] = ow;
          uint64_t nw = uBits[w] | (ow & ~dBits[w]);
          if (nw != in[w]) {
            in[w] = nw;
            changed = true;
          }
        }
        if (changed) {
          for (size_t p : bbPreds[bi]) {
            dirty[p] = 1;
            anyDirty = true;
          }
        }
      }
    }
  }

  void loadOutInto(size_t bi, SparseLiveSet& live) const {
    live.clear();
    const uint64_t* out = bbOut.data() + bi * nWords;
    for (size_t w = 0; w < nWords; ++w) {
      uint64_t bits = out[w];
      while (bits) {
        unsigned b = unsigned(__builtin_ctzll(bits));
        bits &= bits - 1;
        live.insert(compactToOrig[w * 64 + b]);
      }
    }
  }
};

struct CopyEdge {
  unsigned u;
  unsigned v;
  unsigned weight;
};

struct DSaturItem {
  unsigned sat;
  unsigned deg;
  unsigned affWeight;
  unsigned v;
  bool operator<(const DSaturItem& o) const {
    if (sat != o.sat) return sat < o.sat;
    if (deg != o.deg) return deg < o.deg;
    if (affWeight != o.affWeight) return affWeight < o.affWeight;
    return v > o.v; // smaller v has higher priority
  }
};

bool dsaturColorCore(unsigned count,
                     const std::vector<uint8_t>& isActive,
                     const std::vector<std::vector<unsigned>>& adj,
                     const std::vector<std::vector<std::pair<unsigned, unsigned>>>& affinity,
                     bool optRegalloc,
                     std::vector<unsigned>& phys,
                     unsigned& failedV) {
  phys.assign(count, 0);
  std::vector<uint32_t> forbidden(count, 0);
  std::vector<uint8_t> colored(count, 0);
  for (unsigned i = 0; i < 28; ++i) {
    uint32_t bit = 1u << (i + 1);
    for (unsigned w : adj[count + i])
      if (w < count) forbidden[w] |= bit;
  }
  std::vector<unsigned> totalAff(count, 0);
  if (optRegalloc && affinity.size() >= count) {
    for (unsigned v = 0; v < count; ++v) {
      unsigned sum = 0;
      for (const auto& [u, w] : affinity[v]) sum += w;
      totalAff[v] = sum;
    }
  }
  std::priority_queue<DSaturItem> pq;
  for (unsigned v = 0; v < count; ++v) {
    if (isActive[v]) {
      pq.push({unsigned(__builtin_popcount(forbidden[v])), unsigned(adj[v].size()), totalAff[v], v});
    }
  }
  while (!pq.empty()) {
    auto top = pq.top();
    pq.pop();
    unsigned v = top.v;
    if (colored[v]) continue;
    unsigned curSat = unsigned(__builtin_popcount(forbidden[v]));
    if (top.sat != curSat) continue;
    unsigned r = 0;
    if (optRegalloc && v < affinity.size() && !affinity[v].empty()) {
      std::array<unsigned, 29> pref{};
      unsigned bestWeight = 0;
      for (const auto& [u, w] : affinity[v]) {
        unsigned c = (u >= count) ? (u - count + 1) : phys[u];
        if (c >= 1 && c <= 28 && !(forbidden[v] & (1u << c))) {
          pref[c] += w;
          if (pref[c] > bestWeight) { bestWeight = pref[c]; r = c; }
        }
      }
    }
    if (!r) {
      r = 1;
      while (r <= 28 && (forbidden[v] & (1u << r))) ++r;
    }
    if (r > 28) {
      failedV = v;
      return false;
    }
    phys[v] = r;
    colored[v] = 1;
    uint32_t bit = 1u << r;
    for (unsigned w : adj[v]) {
      if (w < count && !colored[w] && !(forbidden[w] & bit)) {
        forbidden[w] |= bit;
        if (isActive[w])
          pq.push({unsigned(__builtin_popcount(forbidden[w])), unsigned(adj[w].size()), totalAff[w], w});
      }
    }
  }
  return true;
}

bool dsaturColor(unsigned count,
                 const std::vector<uint8_t>& isActive,
                 std::vector<std::vector<unsigned>>& adj,
                 const std::vector<std::vector<std::pair<unsigned, unsigned>>>& affinity,
                 bool optRegalloc,
                 std::vector<unsigned>& phys,
                 unsigned& failedV,
                 const std::vector<CopyEdge>* copyEdges = nullptr) {
  for (auto& nb : adj) {
    if (nb.size() > 1) {
      std::sort(nb.begin(), nb.end());
      nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
    }
  }

  // Pre-coloring conservative coalescing (Briggs for virt-virt, George for
  // precolored-virt), prioritizing highest loop-weighted copies first.
  // Try progressively stricter tiers (all -> loop-only -> low-degree loop-only)
  // so a single high-pressure region never discards all inner-loop coalescing.
  if (optRegalloc && copyEdges && !copyEdges->empty()) {
    const unsigned numV = count + 28;
    std::vector<CopyEdge> sorted = *copyEdges;
    for (auto& e : sorted) {
      if (e.u > e.v) std::swap(e.u, e.v);
    }
    std::sort(sorted.begin(), sorted.end(), [](const CopyEdge& a, const CopyEdge& b) {
      if (a.u != b.u) return a.u < b.u;
      return a.v < b.v;
    });
    std::vector<CopyEdge> merged;
    merged.reserve(sorted.size());
    for (const auto& e : sorted) {
      if (e.u == e.v) continue;
      if (!merged.empty() && merged.back().u == e.u && merged.back().v == e.v) {
        merged.back().weight += e.weight;
      } else {
        merged.push_back(e);
      }
    }
    std::sort(merged.begin(), merged.end(), [](const CopyEdge& a, const CopyEdge& b) {
      if (a.weight != b.weight) return a.weight > b.weight;
      if (a.u != b.u) return a.u < b.u;
      return a.v < b.v;
    });

    auto tryCoalesceTier = [&](unsigned minWeight, unsigned maxUnionDeg) -> bool {
      std::vector<unsigned> parent(numV);
      for (unsigned i = 0; i < numV; ++i) parent[i] = i;
      auto findRoot = [&](unsigned x) {
        while (parent[x] != x) {
          parent[x] = parent[parent[x]];
          x = parent[x];
        }
        return x;
      };

      std::vector<std::vector<unsigned>> curAdj = adj;
      auto hasEdge = [&](unsigned a, unsigned b) {
        const auto& nb = curAdj[a];
        return std::binary_search(nb.begin(), nb.end(), b);
      };
      unsigned coalescedCnt = 0;
      std::vector<unsigned> unionNb;
      for (const auto& e : merged) {
        if (e.weight < minWeight) break;
        unsigned ru = findRoot(e.u);
        unsigned rv = findRoot(e.v);
        if (ru == rv) continue;
        if (ru >= count && rv >= count) continue;
        if (rv >= count) std::swap(ru, rv); // keep precolored as root
        if (hasEdge(ru, rv)) continue;

        bool safe = false;
        if (ru >= count) {
          // George criterion: every neighbor w of rv either interferes with ru or has degree < 28.
          safe = true;
          for (unsigned w : curAdj[rv]) {
            if (w < count && curAdj[w].size() >= 28 && !hasEdge(ru, w)) {
              safe = false;
              break;
            }
          }
        } else {
          // Briggs criterion: fewer than 28 distinct neighbors in adj(ru) U adj(rv) have degree >= 28.
          unionNb.clear();
          unionNb.reserve(curAdj[ru].size() + curAdj[rv].size());
          std::set_union(curAdj[ru].begin(), curAdj[ru].end(),
                         curAdj[rv].begin(), curAdj[rv].end(),
                         std::back_inserter(unionNb));
          if (unionNb.size() > maxUnionDeg) continue;
          unsigned highDeg = 0;
          for (unsigned w : unionNb) {
            if (w >= count || curAdj[w].size() >= 28) {
              if (++highDeg >= 28) break;
            }
          }
          safe = (highDeg < 28);
        }
        if (!safe) continue;

        // Contract rv into ru.
        parent[rv] = ru;
        for (unsigned w : curAdj[rv]) {
          auto& wnb = curAdj[w];
          auto it = std::lower_bound(wnb.begin(), wnb.end(), rv);
          if (it != wnb.end() && *it == rv) wnb.erase(it);
          auto insIt = std::lower_bound(wnb.begin(), wnb.end(), ru);
          if (insIt == wnb.end() || *insIt != ru) wnb.insert(insIt, ru);
        }
        unionNb.clear();
        unionNb.reserve(curAdj[ru].size() + curAdj[rv].size());
        std::set_union(curAdj[ru].begin(), curAdj[ru].end(),
                       curAdj[rv].begin(), curAdj[rv].end(),
                       std::back_inserter(unionNb));
        curAdj[ru].swap(unionNb);
        curAdj[rv].clear();
        ++coalescedCnt;
      }

      if (!coalescedCnt) return false;
      std::vector<uint8_t> coalActive(count, 0);
      for (unsigned v = 0; v < count; ++v) {
        if (!isActive[v]) continue;
        unsigned r = findRoot(v);
        if (r < count) coalActive[r] = 1;
      }
      std::vector<std::vector<std::pair<unsigned, unsigned>>> coalAff(count);
      for (const auto& e : merged) {
        unsigned ru = findRoot(e.u);
        unsigned rv = findRoot(e.v);
        if (ru == rv) continue;
        if (ru < count) coalAff[ru].push_back({rv, e.weight});
        if (rv < count) coalAff[rv].push_back({ru, e.weight});
      }
      std::vector<unsigned> coalPhys;
      unsigned coalFailed = count;
      if (dsaturColorCore(count, coalActive, curAdj, coalAff, true, coalPhys, coalFailed)) {
        phys.assign(count, 0);
        for (unsigned v = 0; v < count; ++v) {
          if (!isActive[v]) continue;
          unsigned r = findRoot(v);
          phys[v] = (r >= count) ? (r - count + 1) : coalPhys[r];
        }
        return true;
      }
      return false;
    };

    if (tryCoalesceTier(1u, ~0u) ||
        tryCoalesceTier(2u, ~0u) ||
        tryCoalesceTier(2u, 24u)) {
      return true;
    }
  }

  return dsaturColorCore(count, isActive, adj, affinity, optRegalloc, phys, failedV);
}

std::vector<unsigned> color(const MachineFunction& fn, const std::map<int64_t,size_t>& labels,
                            bool optRegalloc = false) {
  size_t n = fn.body.size();
  // Precolor explicit X1..X28 operands. X0 and X29..31 never participate.
  const unsigned count = fn.registers;
  const unsigned numV = count + 28;
  FastCFG cfg;
  cfg.insts.resize(n);
  cfg.regPool.reserve(n * 4);
  std::map<unsigned, std::vector<unsigned>> groups;
  std::map<unsigned, unsigned> groupSize;
  std::vector<std::vector<std::pair<unsigned, unsigned>>> affinity(optRegalloc ? count : 0);
  std::vector<CopyEdge> copyEdges;
  std::vector<unsigned> outputs;
  std::vector<uint8_t> isActive(count, 0);
  auto vertex = [&](Operand a) { return unsigned(a.virt ? a.value : count + a.value - 1); };
  for (auto a : fn.liveOut) {
    if (a.virt) isActive[unsigned(a.value)] = 1;
    if (a.virt || (a.value >= 1 && a.value <= 28)) outputs.push_back(vertex(a));
  }
  std::array<unsigned, 32> tmpUse, tmpDef;
  for (size_t i = 0; i < n; ++i) {
    const auto& ins = fn.body[i];
    auto& node = cfg.insts[i];
    node.branch = n;
    node.fall = ins.opcode != "END";
    if (ins.symbolic) {
      auto target = labels.find(ins.args.at(0).value);
      if (target == labels.end() || (ins.opcode != "JUMPI" && ins.opcode != "JUMPCI")) pressure();
      node.branch = target->second;
      node.fall = ins.opcode == "JUMPCI";
    } else if (ins.opcode.rfind("JUMP", 0) == 0) pressure();
    auto mask = effects(ins.opcode);
    if (ins.args.size() > 32) pressure();
    ++groupSize[ins.group];
    auto& gvec = groups[ins.group];
    uint16_t uLen = 0, dLen = 0;
    for (size_t j = 0; j < ins.args.size(); ++j) {
      auto a = ins.args[j];
      if (!a.virt && (!(mask.regs & (1u << j)) || a.value < 1 || a.value > 28)) continue;
      auto v = vertex(a);
      if (mask.defs & (1u << j)) {
        bool dup = false;
        for (uint16_t k = 0; k < dLen; ++k) if (tmpDef[k] == v) { dup = true; break; }
        if (!dup) tmpDef[dLen++] = v;
      } else {
        bool dup = false;
        for (uint16_t k = 0; k < uLen; ++k) if (tmpUse[k] == v) { dup = true; break; }
        if (!dup) tmpUse[uLen++] = v;
      }
      gvec.push_back(v);
      if (a.virt) isActive[unsigned(a.value)] = 1;
    }
    node.useOff = uint32_t(cfg.regPool.size());
    node.useLen = uLen;
    for (uint16_t k = 0; k < uLen; ++k) cfg.regPool.push_back(tmpUse[k]);
    node.defOff = uint32_t(cfg.regPool.size());
    node.defLen = dLen;
    for (uint16_t k = 0; k < dLen; ++k) cfg.regPool.push_back(tmpDef[k]);
    if (optRegalloc && ins.opcode == "ADDI" && ins.args.size() == 3 &&
        !ins.args[2].virt && ins.args[2].value == 0) {
      auto d = ins.args[0], s = ins.args[1];
      bool dOk = d.virt || (d.value >= 1 && d.value <= 28);
      bool sOk = s.virt || (s.value >= 1 && s.value <= 28);
      if (dOk && sOk) {
        unsigned dv = vertex(d), sv = vertex(s);
        if (dv != sv) {
          copyEdges.push_back({dv, sv, 1u});
        }
      }
    }
  }
  if (optRegalloc && !copyEdges.empty()) {
    std::vector<int> diff(n + 1, 0);
    for (size_t i = 0; i < n; ++i) {
      if (cfg.insts[i].branch < i) {
        ++diff[cfg.insts[i].branch];
        --diff[i + 1];
      }
    }
    std::vector<unsigned> loopDepth(n, 0);
    int curDepth = 0;
    for (size_t i = 0; i < n; ++i) {
      curDepth += diff[i];
      loopDepth[i] = curDepth > 0 ? unsigned(curDepth) : 0u;
    }
    copyEdges.clear();
    for (size_t i = 0; i < n; ++i) {
      const auto& ins = fn.body[i];
      if (ins.opcode == "ADDI" && ins.args.size() == 3 &&
          !ins.args[2].virt && ins.args[2].value == 0) {
        auto d = ins.args[0], s = ins.args[1];
        bool dOk = d.virt || (d.value >= 1 && d.value <= 28);
        bool sOk = s.virt || (s.value >= 1 && s.value <= 28);
        if (dOk && sOk) {
          unsigned dv = vertex(d), sv = vertex(s);
          if (dv != sv) {
            unsigned w = 1u << std::min(loopDepth[i], 4u);
            copyEdges.push_back({dv, sv, w});
            if (dv < count) affinity[dv].push_back({sv, w});
            if (sv < count) affinity[sv].push_back({dv, w});
          }
        }
      }
    }
  }
  cfg.computeLiveness(n, numV, outputs);

  std::vector<std::vector<unsigned>> adj(numV);
  auto addEdge = [&](unsigned a, unsigned b) {
    if (a != b) {
      adj[a].push_back(b);
      adj[b].push_back(a);
    }
  };
  auto addClique = [&](const std::vector<unsigned>& live) {
    if (live.size() > 28) pressure();
    for (size_t a = 0; a < live.size(); ++a)
      for (size_t b = a + 1; b < live.size(); ++b)
        addEdge(live[a], live[b]);
  };
  // A multi-instruction group may include labels or conditional copies.
  // Preserve all intra-group exclusions for multi-instruction groups.
  for (auto& [gid, gvec] : groups) {
    if (groupSize[gid] > 1) {
      std::sort(gvec.begin(), gvec.end());
      gvec.erase(std::unique(gvec.begin(), gvec.end()), gvec.end());
      addClique(gvec);
    }
  }

  std::vector<int> copySrc(optRegalloc ? count : 0, -2);
  std::vector<std::vector<unsigned>> copiesOf(optRegalloc ? count : 0);
  if (optRegalloc) {
    bool inCallScan = false;
    for (size_t i = 0; i < n; ++i) {
      const auto& ins = fn.body[i];
      if (ins.helper >= 0) inCallScan = true;
      const auto& node = cfg.insts[i];
      bool isRmw = ins.opcode == "MOVK" || ins.opcode == "SHLI" || ins.opcode == "SHRI" ||
                   ins.opcode == "SHL" || ins.opcode == "SHR" || ins.opcode == "SBITSET0" ||
                   ins.opcode == "SBITSET1" || ins.opcode == "INSERT" || ins.opcode == "INSERTI";
      if (isRmw && !ins.args.empty() && ins.args[0].virt) {
        copySrc[unsigned(ins.args[0].value)] = -1;
      }
      bool isPureCopy = !inCallScan && ins.opcode == "ADDI" && ins.args.size() == 3 &&
                        !ins.args[2].virt && ins.args[2].value == 0 &&
                        ins.args[0].virt && ins.args[1].virt &&
                        ins.args[0].value != ins.args[1].value &&
                        groupSize[ins.group] <= 1;
      for (uint16_t k = 0; k < node.defLen; ++k) {
        unsigned d = cfg.regPool[node.defOff + k];
        if (d >= count) continue;
        if (isPureCopy && node.defLen == 1 && unsigned(ins.args[0].value) == d) {
          int s = int(ins.args[1].value);
          if (copySrc[d] == -2) copySrc[d] = s;
          else if (copySrc[d] != s) copySrc[d] = -1;
        } else {
          copySrc[d] = -1;
        }
      }
      if (ins.opcode == "VF") inCallScan = false;
    }
    for (unsigned v = 0; v < count; ++v) {
      if (copySrc[v] >= 0) copiesOf[unsigned(copySrc[v])].push_back(v);
    }
  }

  SparseLiveSet live(numV);
  std::array<unsigned, 32> addedBuf;
  for (size_t bi = 0; bi < cfg.blocks.size(); ++bi) {
    cfg.loadOutInto(bi, live);
    addClique(live.dense);
    const auto& blk = cfg.blocks[bi];
    for (size_t i = blk.end; i-- > blk.start;) {
      const auto& node = cfg.insts[i];
      if (optRegalloc) {
        const auto& ins = fn.body[i];
        bool isRmw = ins.opcode == "MOVK" || ins.opcode == "SHLI" || ins.opcode == "SHRI" ||
                     ins.opcode == "SHL" || ins.opcode == "SHR" || ins.opcode == "SBITSET0" ||
                     ins.opcode == "SBITSET1" || ins.opcode == "INSERT" || ins.opcode == "INSERTI";
        if (isRmw && !ins.args.empty() && ins.args[0].virt) {
          unsigned d = unsigned(ins.args[0].value);
          if (d < count && !copiesOf[d].empty()) {
            for (unsigned cv : copiesOf[d]) {
              if (live.has(cv)) copySrc[cv] = -1;
            }
          }
        }
        for (uint16_t k = 0; k < node.defLen; ++k) {
          unsigned d = cfg.regPool[node.defOff + k];
          if (d < count && !copiesOf[d].empty()) {
            for (unsigned cv : copiesOf[d]) {
              if (live.has(cv)) copySrc[cv] = -1;
            }
          }
        }
      }
      if (node.defLen <= 1) {
        // defSet = after U def
        if (node.defLen == 1) {
          unsigned d = cfg.regPool[node.defOff];
          bool dInAfter = live.has(d);
          if (live.size() + (dInAfter ? 0 : 1) > 28) pressure();
          if (!dInAfter) {
            for (unsigned x : live.dense) addEdge(d, x);
          }
        }
        if (optRegalloc) {
          // before = (after \ def) U use
          for (uint16_t k = 0; k < node.defLen; ++k)
            live.erase(cfg.regPool[node.defOff + k]);
          uint16_t nAdded = 0;
          for (uint16_t k = 0; k < node.useLen; ++k) {
            unsigned u = cfg.regPool[node.useOff + k];
            if (live.insert(u)) addedBuf[nAdded++] = u;
          }
          if (live.size() > 28) pressure();
          for (uint16_t k = 0; k < nAdded; ++k) {
            unsigned u = addedBuf[k];
            for (unsigned x : live.dense) addEdge(u, x);
          }
        } else {
          // before = after U use (for clique), while next instruction's after = (after \ def) U use
          uint16_t nAdded = 0;
          for (uint16_t k = 0; k < node.useLen; ++k) {
            unsigned u = cfg.regPool[node.useOff + k];
            if (live.insert(u)) addedBuf[nAdded++] = u;
          }
          if (live.size() > 28) pressure();
          for (uint16_t k = 0; k < nAdded; ++k) {
            unsigned u = addedBuf[k];
            for (unsigned x : live.dense) addEdge(u, x);
          }
          if (node.defLen == 1) {
            unsigned d = cfg.regPool[node.defOff];
            bool dUsed = false;
            for (uint16_t k = 0; k < node.useLen; ++k)
              if (cfg.regPool[node.useOff + k] == d) { dUsed = true; break; }
            if (!dUsed) live.erase(d);
          }
          if (live.size() > 28) pressure();
        }
      } else {
        // Multi-def: clique(after U use U def), then live = (after \ def) U use
        uint16_t nAdded = 0;
        for (uint16_t k = 0; k < node.useLen; ++k) {
          unsigned u = cfg.regPool[node.useOff + k];
          if (live.insert(u)) addedBuf[nAdded++] = u;
        }
        for (uint16_t k = 0; k < node.defLen; ++k) {
          unsigned d = cfg.regPool[node.defOff + k];
          if (live.insert(d)) addedBuf[nAdded++] = d;
        }
        if (live.size() > 28) pressure();
        for (uint16_t k = 0; k < nAdded; ++k) {
          unsigned v = addedBuf[k];
          for (unsigned x : live.dense) addEdge(v, x);
        }
        for (uint16_t k = 0; k < node.defLen; ++k) {
          unsigned d = cfg.regPool[node.defOff + k];
          bool dUsed = false;
          for (uint16_t k2 = 0; k2 < node.useLen; ++k2)
            if (cfg.regPool[node.useOff + k2] == d) { dUsed = true; break; }
          if (!dUsed) live.erase(d);
        }
        if (live.size() > 28) pressure();
      }
    }
  }

  if (optRegalloc) {
    for (unsigned v = 0; v < count; ++v) {
      if (copySrc[v] >= 0) {
        unsigned s = unsigned(copySrc[v]);
        auto& av = adj[v];
        av.erase(std::remove(av.begin(), av.end(), s), av.end());
        auto& as = adj[s];
        as.erase(std::remove(as.begin(), as.end(), v), as.end());
      }
    }
  }

  std::vector<unsigned> phys;
  unsigned failedV = count;
  if (!dsaturColor(count, isActive, adj, affinity, optRegalloc, phys, failedV,
                   optRegalloc ? &copyEdges : nullptr))
    pressure();
  return phys;
}

bool isReadModifyWrite(const std::string& op) {
  return op == "MOVK" || op == "SHLI" || op == "SHRI" ||
         op == "SHL" || op == "SHR" || op == "SBITSET0" || op == "SBITSET1" ||
         op == "INSERT" || op == "INSERTI";
}

bool isImmutableSpr(int64_t spr) {
  return spr == 1 || spr == 4 || spr == 9 || spr == 16 || spr == 67 || spr == 96;
}

static inline bool isDirectSpillOff(int64_t off, uint64_t spillBase) {
  return (off < 0 && off >= -2048) ||
         (off >= 0 && uint64_t(off) >= spillBase && off <= 2047);
}

void eliminateDeadSpillStores(MachineFunction& fn, uint64_t spillBase) {
  const size_t n = fn.body.size();
  if (n < 2) return;
  std::vector<uint8_t> dead(n, 0);
  bool anyDead = false;
  std::unordered_set<int64_t> overwritten;
  auto isSpillSlot = [&](const Instruction& ins, const char* op, int64_t& off) {
    if (ins.opcode != op || ins.args.size() < 4 || ins.helper >= 0) return false;
    if (ins.args[1].virt || ins.args[1].value != 29) return false;
    if (ins.args[2].virt) return false;
    if (ins.args[3].virt || ins.args[3].value != 3) return false;
    off = ins.args[2].value;
    return isDirectSpillOff(off, spillBase);
  };
  for (size_t i = n; i-- > 0;) {
    const auto& ins = fn.body[i];
    if (ins.opcode == "LABEL" || ins.opcode == "END" || ins.opcode == "VF" ||
        ins.opcode == "PC_TABLE" || ins.symbolic ||
        ins.opcode.rfind("JUMP", 0) == 0 || ins.helper >= 0) {
      overwritten.clear();
      continue;
    }
    auto mask = effects(ins.opcode);
    bool writesX29 = false;
    for (size_t j = 0; j < ins.args.size(); ++j) {
      if (!ins.args[j].virt && (mask.regs & (1u << j)) && ins.args[j].value == 29 &&
          ((mask.defs & (1u << j)) || (isReadModifyWrite(ins.opcode) && j == 0))) {
        writesX29 = true;
        break;
      }
    }
    if (writesX29) {
      overwritten.clear();
      continue;
    }
    int64_t off = 0;
    if (isSpillSlot(ins, "ST_IO", off)) {
      if (overwritten.count(off)) {
        dead[i] = 1;
        anyDead = true;
      } else {
        overwritten.insert(off);
      }
    } else if (isSpillSlot(ins, "LD_IO", off)) {
      overwritten.erase(off);
    }
  }
  if (!anyDead) return;
  std::vector<Instruction> out;
  out.reserve(n);
  for (size_t i = 0; i < n; ++i)
    if (!dead[i]) out.push_back(std::move(fn.body[i]));
  fn.body.swap(out);
}

void promoteLoopInvariantSpills(MachineFunction& fn, uint64_t spillBase,
                                std::vector<unsigned>& phys, bool optRegalloc) {
  for (unsigned pass = 0; pass < 1; ++pass) {
    const size_t n = fn.body.size();
    if (n < 6) return;
    std::map<int64_t, size_t> labels;
    int64_t maxLabelId = 0;
    for (size_t i = 0; i < n; ++i) {
      const auto& ins = fn.body[i];
      if (ins.opcode == "PC_TABLE") return;
      if (!ins.symbolic && ins.opcode.rfind("JUMP", 0) == 0) return;
      if (ins.opcode == "LABEL") {
        int64_t id = ins.args.at(0).value;
        labels[id] = i;
        if (id > maxLabelId) maxLabelId = id;
      }
    }
    const unsigned count = fn.registers;
    const unsigned numV = count + 28;
    FastCFG cfg;
    cfg.insts.resize(n);
    cfg.regPool.reserve(n * 4);
    std::vector<unsigned> outputs;
    auto vertex = [&](Operand a) { return unsigned(a.virt ? a.value : count + a.value - 1); };
    for (auto a : fn.liveOut)
      if (a.virt || (a.value >= 1 && a.value <= 28)) outputs.push_back(vertex(a));

    auto fixedOp = [](Operand a, int64_t v) { return !a.virt && a.value == v; };
    bool hasFramePrologue = n >= 2 &&
        fn.body[0].opcode == "MOV_SPR2X" && fn.body[1].opcode == "MOVK" &&
        fn.body[0].args.size() == 2 && fn.body[1].args.size() == 3 &&
        fixedOp(fn.body[0].args[0], 0) && fixedOp(fn.body[0].args[1], 4) &&
        fixedOp(fn.body[1].args[0], 0) && fixedOp(fn.body[1].args[1], 0) &&
        fixedOp(fn.body[1].args[2], 3);
    bool x0ReadOnly = true;
    std::vector<uint8_t> writesX29(n, 0);
    std::vector<uint8_t> inCall(n, 0);
    bool call = false;
    unsigned maxGroup = fn.group;
    for (size_t i = 0; i < n; ++i)
      if (fn.body[i].group > maxGroup) maxGroup = fn.body[i].group;
    std::vector<unsigned> groupSize(maxGroup + 1, 0);
    std::array<unsigned, 32> tmpUse, tmpDef;
    for (size_t i = 0; i < n; ++i) {
      const auto& ins = fn.body[i];
      if (ins.helper >= 0) call = true;
      inCall[i] = call ? 1 : 0;
      auto& node = cfg.insts[i];
      node.branch = n;
      node.fall = ins.opcode != "END";
      if (ins.symbolic) {
        auto target = labels.find(ins.args.at(0).value);
        if (target == labels.end()) return;
        node.branch = target->second;
        node.fall = ins.opcode == "JUMPCI";
      }
      auto mask = effects(ins.opcode);
      if (ins.args.size() > 32) return;
      ++groupSize[ins.group];
      bool rmw = isReadModifyWrite(ins.opcode);
      uint16_t uLen = 0, dLen = 0;
      for (size_t j = 0; j < ins.args.size(); ++j) {
        auto a = ins.args[j];
        bool isDef = (mask.defs & (1u << j)) || (rmw && j == 0);
        if (!a.virt) {
          if ((mask.regs & (1u << j)) && isDef) {
            if (a.value == 0 && !(hasFramePrologue && i < 2)) x0ReadOnly = false;
            if (a.value == 29) writesX29[i] = 1;
          }
          if (!(mask.regs & (1u << j)) || a.value < 1 || a.value > 28) continue;
        }
        auto v = vertex(a);
        if (mask.defs & (1u << j)) {
          bool dup = false;
          for (uint16_t k = 0; k < dLen; ++k) if (tmpDef[k] == v) { dup = true; break; }
          if (!dup) tmpDef[dLen++] = v;
        } else {
          bool dup = false;
          for (uint16_t k = 0; k < uLen; ++k) if (tmpUse[k] == v) { dup = true; break; }
          if (!dup) tmpUse[uLen++] = v;
        }
      }
      node.useOff = uint32_t(cfg.regPool.size());
      node.useLen = uLen;
      for (uint16_t k = 0; k < uLen; ++k) cfg.regPool.push_back(tmpUse[k]);
      node.defOff = uint32_t(cfg.regPool.size());
      node.defLen = dLen;
      for (uint16_t k = 0; k < dLen; ++k) cfg.regPool.push_back(tmpDef[k]);
      if (ins.opcode == "VF") call = false;
    }

    // Identify single-entry natural loops [hIdx, endIdx).
    std::map<size_t, size_t> loopSpan;
    std::vector<int> depthDiff(n + 1, 0);
    for (size_t i = 0; i < n; ++i) {
      size_t br = cfg.insts[i].branch;
      if (br < i) {
        auto it = loopSpan.find(br);
        if (it == loopSpan.end() || i + 1 > it->second) loopSpan[br] = i + 1;
        ++depthDiff[br];
        --depthDiff[i + 1];
      }
    }
    if (loopSpan.empty()) return;
    std::vector<unsigned> loopDepth(n, 0);
    int curD = 0;
    for (size_t i = 0; i < n; ++i) {
      curD += depthDiff[i];
      loopDepth[i] = curD > 0 ? unsigned(curD) : 0u;
    }

    // Collect valid single-entry loops (no external branch into (hIdx, endIdx)).
    struct LoopInfo { size_t hIdx, endIdx; int64_t hdrLabel; };
    std::vector<LoopInfo> loops;
    for (const auto& [hIdx, endIdx] : loopSpan) {
      if (hIdx < 2 || fn.body[hIdx].opcode != "LABEL" || inCall[hIdx]) continue;
      bool valid = true;
      for (size_t i = hIdx; i < endIdx; ++i) {
        if (writesX29[i]) { valid = false; break; }
      }
      if (!valid) continue;
      for (size_t i = 0; i < n; ++i) {
        if (i >= hIdx && i < endIdx) continue;
        size_t br = cfg.insts[i].branch;
        if (br > hIdx && br < endIdx) { valid = false; break; }
      }
      if (!valid) continue;
      loops.push_back({hIdx, endIdx, fn.body[hIdx].args.at(0).value});
    }
    if (loops.empty()) return;

    // Sort innermost-first (smallest span first).
    std::sort(loops.begin(), loops.end(), [](const LoopInfo& a, const LoopInfo& b) {
      size_t la = a.endIdx - a.hIdx, lb = b.endIdx - b.hIdx;
      if (la != lb) return la < lb;
      return a.hIdx < b.hIdx;
    });

    cfg.computeLiveness(n, numV, outputs);
    std::vector<unsigned> baseLiveCount(n, 0);
    SparseLiveSet live(numV);
    for (size_t bi = 0; bi < cfg.blocks.size(); ++bi) {
      cfg.loadOutInto(bi, live);
      const auto& blk = cfg.blocks[bi];
      for (size_t i = blk.end; i-- > blk.start;) {
        const auto& node = cfg.insts[i];
        if (optRegalloc && node.defLen <= 1) {
          size_t defSz = live.size();
          unsigned dReg = 0;
          if (node.defLen == 1) {
            dReg = cfg.regPool[node.defOff];
            if (!live.has(dReg)) ++defSz;
            live.erase(dReg);
          }
          for (uint16_t k = 0; k < node.useLen; ++k) live.insert(cfg.regPool[node.useOff + k]);
          baseLiveCount[i] = unsigned(std::max(defSz, live.size()));
        } else {
          for (uint16_t k = 0; k < node.useLen; ++k) live.insert(cfg.regPool[node.useOff + k]);
          for (uint16_t k = 0; k < node.defLen; ++k) live.insert(cfg.regPool[node.defOff + k]);
          baseLiveCount[i] = unsigned(live.size());
          for (uint16_t k = 0; k < node.defLen; ++k) {
            unsigned d = cfg.regPool[node.defOff + k];
            bool dUsed = false;
            for (uint16_t k2 = 0; k2 < node.useLen; ++k2)
              if (cfg.regPool[node.useOff + k2] == d) { dUsed = true; break; }
            if (!dUsed) live.erase(d);
          }
        }
      }
    }

    using SlotKey = std::tuple<int64_t, int64_t, int64_t>; // (baseReg: 29 or 0, off, width)
    struct PromoItem {
      Operand vPin;
      int64_t baseReg, off, width;
      bool isFrameArg;
    };

    bool committed = false;
    for (unsigned targetPeak : {27u, 25u}) {
      std::vector<unsigned> liveCount = baseLiveCount;
      MachineFunction trial = fn;
      std::map<size_t, std::pair<int64_t, std::vector<PromoItem>>> preheaderInserts;
      std::map<size_t, Operand> replacements;
      std::map<int64_t, std::tuple<size_t, size_t, int64_t>> redirectHdr; // hdrLabel -> (hIdx, endIdx, preLabel)
      int64_t nextLabel = maxLabelId + 1;

      for (const auto& L : loops) {
        unsigned peak = 0;
        for (size_t i = L.hIdx; i < L.endIdx; ++i)
          if (liveCount[i] > peak) peak = liveCount[i];
        if (peak >= targetPeak) continue;
        unsigned budget = std::min<unsigned>(targetPeak - peak, 8u);

        std::unordered_set<int64_t> dirtyX29;
        std::map<SlotKey, std::vector<size_t>> slotLoads;
        std::map<SlotKey, double> slotScore;
        for (size_t i = L.hIdx; i < L.endIdx; ++i) {
          const auto& ins = fn.body[i];
          if (ins.opcode == "ST_IO" && ins.args.size() >= 4 &&
              !ins.args[1].virt && ins.args[1].value == 29 && !ins.args[2].virt) {
            dirtyX29.insert(ins.args[2].value);
            continue;
          }
          if (replacements.count(i) || inCall[i] || ins.helper >= 0) continue;
          if (ins.opcode != "LD_IO" || ins.args.size() != 4 || !ins.args[0].virt ||
              ins.args[1].virt || ins.args[2].virt || ins.args[3].virt) continue;
          int64_t base = ins.args[1].value;
          int64_t off = ins.args[2].value;
          int64_t width = ins.args[3].value;
          if (off < -2048 || off > 2047) continue;
          bool ok = false;
          if (base == 29 && isDirectSpillOff(off, spillBase) && width == 3) ok = true;
          else if (base == 0 && ins.frameArgument && x0ReadOnly && off >= 0 && (width == 2 || width == 3)) ok = true;
          if (!ok) continue;
          SlotKey key{base, off, width};
          slotLoads[key].push_back(i);
          unsigned relD = (loopDepth[i] > loopDepth[L.hIdx]) ? std::min(loopDepth[i] - loopDepth[L.hIdx], 4u) : 0u;
          double w = (relD == 0) ? 1.0 : (relD == 1) ? 10.0 : (relD == 2) ? 100.0 : (relD == 3) ? 1000.0 : 10000.0;
          slotScore[key] += (base == 29 ? 1.5 * w : w);
        }

        std::vector<std::pair<double, SlotKey>> cands;
        for (const auto& [key, idxs] : slotLoads) {
          int64_t base = std::get<0>(key);
          int64_t off = std::get<1>(key);
          if (base == 29 && dirtyX29.count(off)) continue;
          if (base == 0 && idxs.size() < 2 && slotScore[key] < 5.0) continue;
          cands.emplace_back(slotScore[key], key);
        }
        if (cands.empty()) continue;
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
          if (a.first != b.first) return a.first > b.first;
          return a.second < b.second;
        });
        size_t take = std::min<size_t>(cands.size(), budget);
        int64_t preLabel = nextLabel++;
        auto& pEntry = preheaderInserts[L.hIdx];
        pEntry.first = preLabel;
        redirectHdr[L.hdrLabel] = {L.hIdx, L.endIdx, preLabel};
        for (size_t k = 0; k < take; ++k) {
          auto key = cands[k].second;
          Operand vPin = trial.temp();
          pEntry.second.push_back({vPin, std::get<0>(key), std::get<1>(key), std::get<2>(key),
                                   std::get<0>(key) == 0});
          for (size_t loadIdx : slotLoads[key]) replacements.emplace(loadIdx, vPin);
        }
        for (size_t i = L.hIdx; i < L.endIdx; ++i) liveCount[i] += unsigned(take);
      }

      if (replacements.empty()) return;

      std::vector<Instruction> newBody;
      newBody.reserve(n + preheaderInserts.size() * 4);
      for (size_t i = 0; i < n; ++i) {
        auto pit = preheaderInserts.find(i);
        if (pit != preheaderInserts.end()) {
          newBody.push_back({"LABEL", {pit->second.first}, ++trial.group});
          for (const auto& item : pit->second.second) {
            Instruction ld{"LD_IO", {item.vPin, item.baseReg, item.off, item.width}, ++trial.group};
            ld.frameArgument = item.isFrameArg;
            newBody.push_back(std::move(ld));
          }
        }
        auto rit = replacements.find(i);
        if (rit != replacements.end()) {
          Instruction mv{"ADDI", {fn.body[i].args[0], rit->second, 0}, fn.body[i].group};
          newBody.push_back(std::move(mv));
          continue;
        }
        Instruction ins = fn.body[i];
        if (ins.symbolic && !ins.args.empty()) {
          auto rhit = redirectHdr.find(ins.args[0].value);
          if (rhit != redirectHdr.end()) {
            size_t hIdx = std::get<0>(rhit->second);
            size_t endIdx = std::get<1>(rhit->second);
            if (i < hIdx || i >= endIdx) {
              ins.args[0].value = std::get<2>(rhit->second);
            }
          }
        }
        newBody.push_back(std::move(ins));
      }
      trial.body.swap(newBody);
      std::map<int64_t, size_t> trialLabels;
      for (size_t i = 0; i < trial.body.size(); ++i)
        if (trial.body[i].opcode == "LABEL")
          trialLabels[trial.body[i].args.at(0).value] = i;
      try {
        auto trialPhys = color(trial, trialLabels, optRegalloc);
        fn = std::move(trial);
        phys = std::move(trialPhys);
        committed = true;
        break;
      } catch (const std::runtime_error&) {
        // Back off to lower targetPeak or keep previous allocation.
      }
    }
    if (!committed) break;
  }
}
} // namespace

std::vector<unsigned> spillAndAllocate(MachineFunction& fn, uint64_t& stackFrameSize,
                                       bool optRegalloc, bool optRegallocSplit,
                                       uint64_t* spillBelowOut) {
  const bool optRA = optRegalloc || optRegallocSplit;
  const uint64_t origSpillBase = (stackFrameSize + 7) & ~uint64_t(7);
  uint64_t spillOffset = origSpillBase;
  int64_t negSpillOffset = 0; // negative direct spill slots [-8..-2048] below X29
  std::vector<int64_t> directSlots; // reusable compiler spill slots in [-2048..2047]
  std::vector<bool> isSpillTemp(fn.registers, false);
  std::vector<uint8_t> isLiveOut(fn.registers, 0);
  for (auto a : fn.liveOut) if (a.virt) isLiveOut[unsigned(a.value)] = 1;

  auto allocNewSlot = [&]() -> int64_t {
    if (spillOffset <= 2040) {
      int64_t off = int64_t(spillOffset);
      spillOffset += 8;
      return off;
    }
    if (spillBelowOut && negSpillOffset - 8 >= -2048) {
      negSpillOffset -= 8;
      return negSpillOffset;
    }
    int64_t off = int64_t(spillOffset);
    spillOffset += 8;
    return off;
  };

  auto emitSpillLoad = [&](std::vector<Instruction>& out, Operand dst, int64_t off, unsigned grp) {
    if (off >= -2048 && off <= 2047) {
      out.push_back({"LD_IO", {dst, 29, off, 3}, grp});
    } else if (off > 2047 && off <= 4095) {
      Operand addr = fn.temp();
      isSpillTemp.push_back(true);
      out.push_back({"ADDI", {addr, 29, off}, grp});
      out.push_back({"LD_IO", {dst, addr, 0, 3}, grp});
    } else {
      Operand addr = fn.temp();
      isSpillTemp.push_back(true);
      uint64_t uoff = uint64_t(off);
      out.push_back({"MOVI", {addr, int64_t(uoff & 65535)}, grp});
      if (uoff >> 16) out.push_back({"MOVK", {addr, int64_t((uoff >> 16) & 65535), 1}, grp});
      out.push_back({"ADD", {addr, 29, addr}, grp});
      out.push_back({"LD_IO", {dst, addr, 0, 3}, grp});
    }
  };
  auto emitSpillStore = [&](std::vector<Instruction>& out, Operand src, int64_t off, unsigned grp) {
    if (off >= -2048 && off <= 2047) {
      out.push_back({"ST_IO", {src, 29, off, 3}, grp});
    } else if (off > 2047 && off <= 4095) {
      Operand addr = fn.temp();
      isSpillTemp.push_back(true);
      out.push_back({"ADDI", {addr, 29, off}, grp});
      out.push_back({"ST_IO", {src, addr, 0, 3}, grp});
    } else {
      Operand addr = fn.temp();
      isSpillTemp.push_back(true);
      uint64_t uoff = uint64_t(off);
      out.push_back({"MOVI", {addr, int64_t(uoff & 65535)}, grp});
      if (uoff >> 16) out.push_back({"MOVK", {addr, int64_t((uoff >> 16) & 65535), 1}, grp});
      out.push_back({"ADD", {addr, 29, addr}, grp});
      out.push_back({"ST_IO", {src, addr, 0, 3}, grp});
    }
  };

  for (unsigned iter = 0; iter < 256; ++iter) {
    isSpillTemp.resize(fn.registers, false);
    isLiveOut.resize(fn.registers, 0);
    std::map<int64_t, size_t> labels;
    size_t n = fn.body.size();
    for (size_t i = 0; i < n; ++i)
      if (fn.body[i].opcode == "LABEL") labels[fn.body[i].args.at(0).value] = i;

    const unsigned count = fn.registers;
    const unsigned numV = count + 28;
    FastCFG cfg;
    cfg.insts.resize(n);
    cfg.regPool.reserve(n * 4);
    std::vector<Effects> instEffects(n);
    unsigned maxGroup = fn.group;
    for (size_t i = 0; i < n; ++i)
      if (fn.body[i].group > maxGroup) maxGroup = fn.body[i].group;
    std::vector<std::vector<unsigned>> groups(maxGroup + 1);
    std::vector<unsigned> groupSize(maxGroup + 1, 0);
    std::vector<std::vector<std::pair<unsigned, unsigned>>> affinity(optRA ? count : 0);
    std::vector<CopyEdge> copyEdges;
    std::vector<unsigned> outputs;
    std::vector<uint8_t> isActive(count, 0);
    std::vector<unsigned> refCount(count, 0);
    auto vertex = [&](Operand a) { return unsigned(a.virt ? a.value : count + a.value - 1); };
    for (auto a : fn.liveOut) {
      if (a.virt) isActive[unsigned(a.value)] = 1;
      if (a.virt || (a.value >= 1 && a.value <= 28)) outputs.push_back(vertex(a));
    }
    std::array<unsigned, 32> tmpUse, tmpDef;
    for (size_t i = 0; i < n; ++i) {
      const auto& ins = fn.body[i];
      auto& node = cfg.insts[i];
      node.branch = n;
      node.fall = ins.opcode != "END";
      if (ins.symbolic) {
        auto target = labels.find(ins.args.at(0).value);
        if (target == labels.end() || (ins.opcode != "JUMPI" && ins.opcode != "JUMPCI")) pressure();
        node.branch = target->second;
        node.fall = ins.opcode == "JUMPCI";
      } else if (ins.opcode.rfind("JUMP", 0) == 0) pressure();
      auto mask = effects(ins.opcode);
      instEffects[i] = mask;
      if (ins.args.size() > 32) pressure();
      ++groupSize[ins.group];
      auto& gvec = groups[ins.group];
      uint16_t uLen = 0, dLen = 0;
      for (size_t j = 0; j < ins.args.size(); ++j) {
        auto a = ins.args[j];
        if (!a.virt && (!(mask.regs & (1u << j)) || a.value < 1 || a.value > 28)) continue;
        auto v = vertex(a);
        if (mask.defs & (1u << j)) {
          bool dup = false;
          for (uint16_t k = 0; k < dLen; ++k) if (tmpDef[k] == v) { dup = true; break; }
          if (!dup) tmpDef[dLen++] = v;
        } else {
          bool dup = false;
          for (uint16_t k = 0; k < uLen; ++k) if (tmpUse[k] == v) { dup = true; break; }
          if (!dup) tmpUse[uLen++] = v;
        }
        gvec.push_back(v);
        if (a.virt) {
          isActive[v] = 1;
          ++refCount[v];
        }
      }
      node.useOff = uint32_t(cfg.regPool.size());
      node.useLen = uLen;
      for (uint16_t k = 0; k < uLen; ++k) cfg.regPool.push_back(tmpUse[k]);
      node.defOff = uint32_t(cfg.regPool.size());
      node.defLen = dLen;
      for (uint16_t k = 0; k < dLen; ++k) cfg.regPool.push_back(tmpDef[k]);
    }

    // Loop-depth weighting & rematerialization analysis when optRA is enabled.
    std::vector<double> refCost(count, 0.0);
    std::map<unsigned, std::vector<size_t>> rematDefIdxs;
    std::vector<uint8_t> hasRemat(count, 0);
    std::vector<uint8_t> rematIsAlu(count, 0);
    std::vector<uint8_t> rematLen(count, 0);
    if (optRA) {
      std::vector<int> diff(n + 1, 0);
      for (size_t i = 0; i < n; ++i) {
        if (cfg.insts[i].branch < i) {
          ++diff[cfg.insts[i].branch];
          --diff[i + 1];
        }
      }
      std::vector<unsigned> loopDepth(n, 0);
      int curDepth = 0;
      for (size_t i = 0; i < n; ++i) {
        curDepth += diff[i];
        loopDepth[i] = curDepth > 0 ? unsigned(curDepth) : 0u;
      }
      for (size_t i = 0; i < n; ++i) {
        const auto& ins = fn.body[i];
        if (ins.opcode == "ADDI" && ins.args.size() == 3 &&
            !ins.args[2].virt && ins.args[2].value == 0) {
          auto d = ins.args[0], s = ins.args[1];
          bool dOk = d.virt || (d.value >= 1 && d.value <= 28);
          bool sOk = s.virt || (s.value >= 1 && s.value <= 28);
          if (dOk && sOk) {
            unsigned dv = vertex(d), sv = vertex(s);
            if (dv != sv) {
              unsigned w = 1u << std::min(loopDepth[i], 4u);
              copyEdges.push_back({dv, sv, w});
              if (dv < count) affinity[dv].push_back({sv, w});
              if (sv < count) affinity[sv].push_back({dv, w});
            }
          }
        }
      }

      // Check if X0 and X29 are read-only after their prologue initialization.
      auto fixedOp = [](Operand a, int64_t v) { return !a.virt && a.value == v; };
      bool hasFramePrologue = n >= 2 &&
          fn.body[0].opcode == "MOV_SPR2X" && fn.body[1].opcode == "MOVK" &&
          fn.body[0].args.size() == 2 && fn.body[1].args.size() == 3 &&
          fixedOp(fn.body[0].args[0], 0) && fixedOp(fn.body[0].args[1], 4) &&
          fixedOp(fn.body[1].args[0], 0) && fixedOp(fn.body[1].args[1], 0) &&
          fixedOp(fn.body[1].args[2], 3);
      bool x0ReadOnly = true;
      bool hasX29Def = false;
      size_t lastX29DefIdx = 0;

      std::vector<bool> inCall(n, false);
      bool call = false;
      std::vector<bool> usedInCall(count, false);
      std::vector<std::vector<size_t>> defSites(count);
      std::vector<size_t> minUseIdx(count, n);

      for (size_t i = 0; i < n; ++i) {
        const auto& ins = fn.body[i];
        if (ins.helper >= 0) call = true;
        inCall[i] = call;
        auto mask = instEffects[i];
        bool rmw = isReadModifyWrite(ins.opcode);
        static constexpr double kDepthWeights[6] = {
            1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0};
        unsigned d = std::min(loopDepth[i], optRegallocSplit ? 5u : 3u);
        double w = kDepthWeights[d];
        for (size_t j = 0; j < ins.args.size(); ++j) {
          auto a = ins.args[j];
          bool isDef = (mask.defs & (1u << j)) || (rmw && j == 0);
          if (!a.virt) {
            if ((mask.regs & (1u << j)) && isDef) {
              if (a.value == 0 && !(hasFramePrologue && i < 2)) x0ReadOnly = false;
              if (a.value == 29) {
                hasX29Def = true;
                lastX29DefIdx = i;
              }
            }
            continue;
          }
          unsigned v = unsigned(a.value);
          refCost[v] += isDef ? (1.5 * w) : w;
          if (call) usedInCall[v] = true;
          if (isDef) defSites[v].push_back(i);
          else minUseIdx[v] = std::min(minUseIdx[v], i);
        }
        if (ins.opcode == "VF") call = false;
      }

      // X29 is safe to rematerialize from after lastX29DefIdx as long as no
      // backward branch can re-enter the X29 initialization region.
      bool x29SafeAfterInit = true;
      if (hasX29Def) {
        for (size_t i = 0; i < n; ++i) {
          if (cfg.insts[i].branch < i && cfg.insts[i].branch <= lastX29DefIdx) {
            x29SafeAfterInit = false;
            break;
          }
        }
      }

      for (unsigned v = 0; v < count; ++v) {
        if (usedInCall[v] || isLiveOut[v]) continue;
        const auto& ds = defSites[v];
        if (ds.size() == 1) {
          size_t di = ds[0];
          const auto& ins = fn.body[di];
          if (inCall[di] || ins.helper >= 0) continue;
          if (ins.opcode == "MOVI" && ins.args.size() == 2 &&
              ins.args[0].virt && unsigned(ins.args[0].value) == v && !ins.args[1].virt) {
            rematDefIdxs[v] = {di};
            hasRemat[v] = 1;
            rematIsAlu[v] = 1;
          } else if (x29SafeAfterInit && (!hasX29Def || (di > lastX29DefIdx && minUseIdx[v] > lastX29DefIdx)) &&
                     ins.opcode == "ADDI" && ins.args.size() == 3 &&
                     ins.args[0].virt && unsigned(ins.args[0].value) == v &&
                     !ins.args[1].virt && ins.args[1].value == 29 && !ins.args[2].virt) {
            rematDefIdxs[v] = {di};
            hasRemat[v] = 1;
            rematIsAlu[v] = 1;
          } else if (optRegallocSplit && ins.opcode == "MOV_SPR2X" && ins.args.size() == 2 &&
                     ins.args[0].virt && unsigned(ins.args[0].value) == v &&
                     !ins.args[1].virt && isImmutableSpr(ins.args[1].value)) {
            rematDefIdxs[v] = {di};
            hasRemat[v] = 1;
            rematIsAlu[v] = 1;
            rematLen[v] = 1;
          } else if (x0ReadOnly && ins.frameArgument && ins.opcode == "LD_IO" &&
                     ins.args.size() >= 4 && ins.args[0].virt &&
                     unsigned(ins.args[0].value) == v &&
                     !ins.args[1].virt && ins.args[1].value == 0 &&
                     !ins.args[2].virt && !ins.args[3].virt &&
                     (!hasFramePrologue || minUseIdx[v] >= 2)) {
            rematDefIdxs[v] = {di};
            hasRemat[v] = 1;
            rematLen[v] = 1;
          }
        } else if (ds.size() >= 2 && ds.size() <= (optRegallocSplit ? 4u : 2u)) {
          bool contig = true;
          for (size_t k = 1; k < ds.size(); ++k)
            if (ds[k] != ds[0] + k) { contig = false; break; }
          if (contig) {
            const auto& i0 = fn.body[ds[0]];
            bool ok = !inCall[ds[0]] && i0.helper < 0 &&
                      i0.opcode == "MOVI" && i0.args.size() == 2 &&
                      i0.args[0].virt && unsigned(i0.args[0].value) == v && !i0.args[1].virt;
            for (size_t k = 1; ok && k < ds.size(); ++k) {
              const auto& ik = fn.body[ds[k]];
              ok = !inCall[ds[k]] && ik.helper < 0 &&
                   ik.opcode == "MOVK" && ik.args.size() == 3 &&
                   ik.args[0].virt && unsigned(ik.args[0].value) == v &&
                   !ik.args[1].virt && !ik.args[2].virt;
            }
            if (ok) {
              rematDefIdxs[v] = ds;
              hasRemat[v] = 1;
              rematIsAlu[v] = 1;
              rematLen[v] = uint8_t(ds.size());
            }
          }
        }
      }
    } else {
      for (unsigned v = 0; v < count; ++v) refCost[v] = double(refCount[v]);
    }

    cfg.computeLiveness(n, numV, outputs);

    // Measure peak live pressure and how often each vreg is in an over-pressure set.
    size_t maxLive = 0;
    std::vector<unsigned> overPressure(count, 0);
    std::vector<unsigned> liveSpan(count, 0);
    SparseLiveSet live(numV);
    for (size_t bi = 0; bi < cfg.blocks.size(); ++bi) {
      cfg.loadOutInto(bi, live);
      const auto& blk = cfg.blocks[bi];
      for (size_t i = blk.end; i-- > blk.start;) {
        const auto& node = cfg.insts[i];
        if (optRA && node.defLen <= 1) {
          size_t defSetSize = live.size();
          unsigned dReg = 0;
          bool dInAfter = false;
          if (node.defLen == 1) {
            dReg = cfg.regPool[node.defOff];
            dInAfter = live.has(dReg);
            if (!dInAfter) ++defSetSize;
          }
          if (defSetSize > 28) {
            for (unsigned v : live.dense) if (v < count) ++overPressure[v];
            if (node.defLen == 1 && !dInAfter && dReg < count) ++overPressure[dReg];
          }
          if (node.defLen == 1) live.erase(dReg);
          for (uint16_t k = 0; k < node.useLen; ++k) live.insert(cfg.regPool[node.useOff + k]);
          size_t beforeSize = live.size();
          maxLive = std::max(maxLive, std::max(beforeSize, defSetSize));
          for (unsigned v : live.dense) if (v < count) ++liveSpan[v];
          if (node.defLen == 1 && !live.has(dReg) && dReg < count) ++liveSpan[dReg];
          if (beforeSize > 28) {
            for (unsigned v : live.dense) if (v < count) ++overPressure[v];
          }
        } else {
          for (uint16_t k = 0; k < node.useLen; ++k) live.insert(cfg.regPool[node.useOff + k]);
          for (uint16_t k = 0; k < node.defLen; ++k) live.insert(cfg.regPool[node.defOff + k]);
          size_t sz = live.size();
          maxLive = std::max(maxLive, sz);
          if (sz > 28) {
            for (unsigned v : live.dense) {
              if (v < count) {
                ++liveSpan[v];
                ++overPressure[v];
              }
            }
          } else {
            for (unsigned v : live.dense) if (v < count) ++liveSpan[v];
          }
          for (uint16_t k = 0; k < node.defLen; ++k) {
            unsigned d = cfg.regPool[node.defOff + k];
            bool dUsed = false;
            for (uint16_t k2 = 0; k2 < node.useLen; ++k2)
              if (cfg.regPool[node.useOff + k2] == d) { dUsed = true; break; }
            if (!dUsed) live.erase(d);
          }
        }
      }
    }
    for (unsigned gid = 0; gid <= maxGroup; ++gid) {
      if (groupSize[gid] == 0) continue;
      if (optRA && groupSize[gid] <= 1) continue;
      auto& gvec = groups[gid];
      if (gvec.size() > 1) {
        std::sort(gvec.begin(), gvec.end());
        gvec.erase(std::unique(gvec.begin(), gvec.end()), gvec.end());
      }
      maxLive = std::max(maxLive, gvec.size());
      if (gvec.size() > 28) {
        for (unsigned v : gvec) if (v < count) overPressure[v] += 16;
      }
    }

    std::vector<unsigned> toSpill;
    if (maxLive <= 28) {
      // Try full graph coloring.
      std::vector<std::vector<unsigned>> adj(numV);
      auto addEdge = [&](unsigned a, unsigned b) {
        if (a != b) {
          adj[a].push_back(b);
          adj[b].push_back(a);
        }
      };
      auto addClique = [&](const std::vector<unsigned>& s) {
        for (size_t a = 0; a < s.size(); ++a)
          for (size_t b = a + 1; b < s.size(); ++b)
            addEdge(s[a], s[b]);
      };
      for (unsigned gid = 0; gid <= maxGroup; ++gid)
        if (groupSize[gid] > (optRA ? 1u : 0u)) addClique(groups[gid]);
      std::array<unsigned, 32> addedBuf;
      for (size_t bi = 0; bi < cfg.blocks.size(); ++bi) {
        cfg.loadOutInto(bi, live);
        addClique(live.dense);
        const auto& blk = cfg.blocks[bi];
        for (size_t i = blk.end; i-- > blk.start;) {
          const auto& node = cfg.insts[i];
          if (optRA && node.defLen <= 1) {
            if (node.defLen == 1) {
              unsigned d = cfg.regPool[node.defOff];
              if (!live.has(d)) {
                for (unsigned x : live.dense) addEdge(d, x);
              }
              live.erase(d);
            }
            uint16_t nAdded = 0;
            for (uint16_t k = 0; k < node.useLen; ++k) {
              unsigned u = cfg.regPool[node.useOff + k];
              if (live.insert(u)) addedBuf[nAdded++] = u;
            }
            for (uint16_t k = 0; k < nAdded; ++k) {
              unsigned u = addedBuf[k];
              for (unsigned x : live.dense) addEdge(u, x);
            }
          } else {
            uint16_t nAdded = 0;
            for (uint16_t k = 0; k < node.useLen; ++k) {
              unsigned u = cfg.regPool[node.useOff + k];
              if (live.insert(u)) addedBuf[nAdded++] = u;
            }
            for (uint16_t k = 0; k < node.defLen; ++k) {
              unsigned d = cfg.regPool[node.defOff + k];
              if (live.insert(d)) addedBuf[nAdded++] = d;
            }
            for (uint16_t k = 0; k < nAdded; ++k) {
              unsigned v = addedBuf[k];
              for (unsigned x : live.dense) addEdge(v, x);
            }
            for (uint16_t k = 0; k < node.defLen; ++k) {
              unsigned d = cfg.regPool[node.defOff + k];
              bool dUsed = false;
              for (uint16_t k2 = 0; k2 < node.useLen; ++k2)
                if (cfg.regPool[node.useOff + k2] == d) { dUsed = true; break; }
              if (!dUsed) live.erase(d);
            }
          }
        }
      }
      std::vector<unsigned> phys;
      unsigned failedV = count;
      if (dsaturColor(count, isActive, adj, affinity, optRA, phys, failedV,
                      optRA ? &copyEdges : nullptr)) {
        if (spillOffset > stackFrameSize)
          stackFrameSize = (spillOffset + 31) & ~uint64_t(31);
        if (spillBelowOut)
          *spillBelowOut = (uint64_t(-negSpillOffset) + 31) & ~uint64_t(31);
        if (optRegallocSplit) {
          eliminateDeadSpillStores(fn, origSpillBase);
          promoteLoopInvariantSpills(fn, origSpillBase, phys, optRA);
        }
        return phys;
      }
      // Pick best unspilled candidate among failedV and its neighbors.
      std::vector<unsigned> cands;
      auto consider = [&](unsigned v) {
        if (v < count && !isSpillTemp[v] && !isLiveOut[v] && liveSpan[v] > 2)
          cands.push_back(v);
      };
      consider(failedV);
      for (auto w : adj[failedV]) consider(w);
      if (cands.empty()) {
        for (unsigned v = 0; v < count; ++v) if (isActive[v]) consider(v);
      }
      if (cands.empty()) pressure();
      auto spillPenalty = [&](unsigned v) {
        double c = refCost[v];
        if (optRA) {
          double mult = rematIsAlu[v] ? (rematLen[v] >= 3 ? 0.45 : 0.25) : (hasRemat[v] ? 0.75 : 1.0);
          return c * mult * (1.0 + 0.04 * double(refCount[v]));
        }
        return c;
      };
      auto best = std::max_element(cands.begin(), cands.end(), [&](unsigned a, unsigned b) {
        double ca = spillPenalty(a);
        double cb = spillPenalty(b);
        double sa = double(liveSpan[a] + adj[a].size() * 4) / (ca + 1.0);
        double sb = double(liveSpan[b] + adj[b].size() * 4) / (cb + 1.0);
        return sa < sb;
      });
      toSpill.push_back(*best);
    } else {
      // Spill a batch of highest-pressure unspilled virtual registers.
      std::vector<unsigned> cands;
      for (unsigned v = 0; v < count; ++v) {
        if (isActive[v] && !isSpillTemp[v] && !isLiveOut[v] &&
            overPressure[v] > 0 && liveSpan[v] > 2)
          cands.push_back(v);
      }
      if (cands.empty()) {
        for (unsigned v = 0; v < count; ++v)
          if (isActive[v] && !isSpillTemp[v] && !isLiveOut[v] && liveSpan[v] > 1)
            cands.push_back(v);
      }
      if (cands.empty()) pressure();
      auto spillPenalty = [&](unsigned v) {
        double c = refCost[v];
        if (optRA) {
          double mult = rematIsAlu[v] ? (rematLen[v] >= 3 ? 0.45 : 0.25) : (hasRemat[v] ? 0.75 : 1.0);
          return c * mult * (1.0 + 0.04 * double(refCount[v]));
        }
        return c;
      };
      std::vector<double> candScore(count, 0.0);
      for (unsigned v : cands) {
        double cv = spillPenalty(v);
        candScore[v] = double(overPressure[v] * 8 + liveSpan[v]) / (cv + 1.0);
      }
      std::sort(cands.begin(), cands.end(), [&](unsigned a, unsigned b) {
        return candScore[a] > candScore[b];
      });
      size_t maxBatch = optRA ? std::min<size_t>(4, (maxLive - 28 + 1) / 2) : std::min<size_t>(8, maxLive - 28);
      size_t batch = std::min<size_t>(cands.size(), std::max<size_t>(1, maxBatch));
      toSpill.assign(cands.begin(), cands.begin() + batch);
    }

    // Assign rematerialization recipes or stack slots for all registers in toSpill.
    std::map<unsigned, int64_t> slotMap;
    std::map<unsigned, std::vector<Instruction>> rematMap;
    std::set<size_t> dropDefIdxs;
    std::vector<unsigned> needSlot;
    for (unsigned s : toSpill) {
      auto rit = rematDefIdxs.find(s);
      if (optRA && rit != rematDefIdxs.end()) {
        std::vector<Instruction> seq;
        for (size_t di : rit->second) {
          seq.push_back(fn.body[di]);
          dropDefIdxs.insert(di);
        }
        rematMap.emplace(s, std::move(seq));
      } else {
        needSlot.push_back(s);
      }
    }
    if (!needSlot.empty()) {
      if (optRegallocSplit && !directSlots.empty()) {
        // Exact CFG liveness for existing direct spill slots [origSpillBase..2047]
        // and newly spilled vregs in needSlot so non-interfering vregs share slots.
        const size_t nB = cfg.blocks.size();
        const size_t nSlots = directSlots.size();
        const size_t nNew = needSlot.size();
        const size_t nItems = nSlots + nNew;
        const size_t sw = (nItems + 63) / 64;
        std::unordered_map<int64_t, size_t> offToSlot;
        offToSlot.reserve(nSlots * 2);
        for (size_t k = 0; k < nSlots; ++k) offToSlot[directSlots[k]] = k;
        std::unordered_map<unsigned, size_t> vregToItem;
        for (size_t k = 0; k < nNew; ++k) vregToItem[needSlot[k]] = nSlots + k;

        std::vector<uint64_t> sUse(nB * sw, 0), sDef(nB * sw, 0), sTouch(nB * sw, 0);
        std::vector<std::vector<size_t>> sPreds(nB);
        for (size_t bi = 0; bi < nB; ++bi) {
          const auto& b = cfg.blocks[bi];
          if (b.succ0 >= 0) sPreds[size_t(b.succ0)].push_back(bi);
          if (b.succ1 >= 0) sPreds[size_t(b.succ1)].push_back(bi);
          uint64_t* uB = sUse.data() + bi * sw;
          uint64_t* dB = sDef.data() + bi * sw;
          uint64_t* tB = sTouch.data() + bi * sw;
          for (size_t i = b.start; i < b.end; ++i) {
            const auto& ins = fn.body[i];
            if (ins.args.size() >= 4 && !ins.args[1].virt && ins.args[1].value == 29 &&
                !ins.args[2].virt && ins.args[2].value >= -2048 && ins.args[2].value <= 2047 &&
                !ins.args[3].virt && ins.args[3].value == 3) {
              auto it = offToSlot.find(ins.args[2].value);
              if (it != offToSlot.end()) {
                size_t id = it->second;
                tB[id >> 6] |= 1ULL << (id & 63);
                if (ins.opcode == "LD_IO") {
                  if (!((dB[id >> 6] >> (id & 63)) & 1ULL)) uB[id >> 6] |= 1ULL << (id & 63);
                } else if (ins.opcode == "ST_IO") {
                  dB[id >> 6] |= 1ULL << (id & 63);
                }
              }
            }
            auto mask = instEffects[i];
            bool rmw = isReadModifyWrite(ins.opcode);
            for (size_t j = 0; j < ins.args.size(); ++j) {
              auto a = ins.args[j];
              if (!a.virt) continue;
              auto it = vregToItem.find(unsigned(a.value));
              if (it == vregToItem.end()) continue;
              size_t id = it->second;
              tB[id >> 6] |= 1ULL << (id & 63);
              bool d = (mask.defs & (1u << j)) || (rmw && j == 0);
              bool u = !(mask.defs & (1u << j)) || (rmw && j == 0);
              if (u && !((dB[id >> 6] >> (id & 63)) & 1ULL)) uB[id >> 6] |= 1ULL << (id & 63);
              if (d) dB[id >> 6] |= 1ULL << (id & 63);
            }
          }
        }
        std::vector<uint64_t> sIn(nB * sw, 0), sOut(nB * sw, 0);
        std::vector<uint8_t> dirty(nB, 1);
        bool anyDirty = true;
        while (anyDirty) {
          anyDirty = false;
          for (size_t bi = nB; bi--;) {
            if (!dirty[bi]) continue;
            dirty[bi] = 0;
            const auto& b = cfg.blocks[bi];
            uint64_t* out = sOut.data() + bi * sw;
            uint64_t* in = sIn.data() + bi * sw;
            const uint64_t* uB = sUse.data() + bi * sw;
            const uint64_t* dB = sDef.data() + bi * sw;
            const uint64_t* p0 = b.succ0 >= 0 ? (sIn.data() + size_t(b.succ0) * sw) : nullptr;
            const uint64_t* p1 = b.succ1 >= 0 ? (sIn.data() + size_t(b.succ1) * sw) : nullptr;
            bool changed = false;
            for (size_t w = 0; w < sw; ++w) {
              uint64_t ow = (p0 ? p0[w] : 0ULL) | (p1 ? p1[w] : 0ULL);
              out[w] = ow;
              uint64_t nw = uB[w] | (ow & ~dB[w]);
              if (nw != in[w]) { in[w] = nw; changed = true; }
            }
            if (changed) {
              for (size_t p : sPreds[bi]) { dirty[p] = 1; anyDirty = true; }
            }
          }
        }
        // Build per-item block presence bitsets (live-in | live-out | touched in block).
        const size_t bw = (nB + 63) / 64;
        std::vector<uint64_t> itemBlocks(nItems * bw, 0);
        for (size_t bi = 0; bi < nB; ++bi) {
          for (size_t w = 0; w < sw; ++w) {
            uint64_t m = sIn[bi * sw + w] | sOut[bi * sw + w] | sTouch[bi * sw + w];
            while (m) {
              unsigned bit = unsigned(__builtin_ctzll(m));
              m &= m - 1;
              size_t id = w * 64 + bit;
              itemBlocks[id * bw + (bi >> 6)] |= 1ULL << (bi & 63);
            }
          }
        }
        // Greedily assign each newly spilled vreg to the lowest-offset non-interfering direct slot.
        for (size_t k = 0; k < nNew; ++k) {
          unsigned s = needSlot[k];
          const uint64_t* newBlk = itemBlocks.data() + (nSlots + k) * bw;
          int chosen = -1;
          for (size_t sl = 0; sl < nSlots; ++sl) {
            const uint64_t* slBlk = itemBlocks.data() + sl * bw;
            bool clash = false;
            for (size_t w = 0; w < bw; ++w) {
              if (newBlk[w] & slBlk[w]) { clash = true; break; }
            }
            if (!clash) { chosen = int(sl); break; }
          }
          if (chosen >= 0) {
            slotMap[s] = directSlots[size_t(chosen)];
            // Merge new vreg's live blocks into the chosen slot for remaining vregs in this batch.
            uint64_t* slBlk = itemBlocks.data() + size_t(chosen) * bw;
            for (size_t w = 0; w < bw; ++w) slBlk[w] |= newBlk[w];
          } else {
            int64_t off = allocNewSlot();
            slotMap[s] = off;
            if (off >= -2048 && off <= 2047) directSlots.push_back(off);
          }
        }
      } else {
        for (unsigned s : needSlot) {
          int64_t off = allocNewSlot();
          slotMap[s] = off;
          if (optRegallocSplit && off >= -2048 && off <= 2047) directSlots.push_back(off);
        }
      }
    }
    std::vector<Instruction> rewritten;
    rewritten.reserve(fn.body.size() + toSpill.size() * 8);
    // Intra-block short-window reload coalescing: reuse a recently reloaded temp
    // for back-to-back uses of the same spilled/remat vreg within a straight-line
    // window (<= 10 insns, at most 2 active cached temps so register pressure stays low).
    struct CachedReload { Operand temp; size_t lastIdx; };
    std::map<unsigned, CachedReload> reloadCache;
    const bool enableReloadCoalesce = optRA && iter < 12;
    const size_t reloadWindow = 10u;
    const size_t reloadCap = 2u;
    for (size_t i = 0; i < fn.body.size(); ++i) {
      if (dropDefIdxs.count(i)) continue;
      Instruction ins = fn.body[i];
      if (ins.opcode == "LABEL" || ins.opcode == "END" || ins.opcode == "VF" ||
          ins.opcode.rfind("JUMP", 0) == 0 || ins.helper >= 0) {
        reloadCache.clear();
      }
      auto mask = instEffects[i];
      bool rmw = isReadModifyWrite(ins.opcode);
      // Find all spilled/rematerialized vregs referenced by this instruction.
      std::map<unsigned, std::tuple<Operand, bool, bool, bool>> touched; // s -> (temp, isUse, isDef, reused)
      for (size_t j = 0; j < ins.args.size(); ++j) {
        auto a = ins.args[j];
        if (!a.virt) continue;
        unsigned s = unsigned(a.value);
        if (!slotMap.count(s) && !rematMap.count(s)) continue;
        bool d = (mask.defs & (1u << j)) || (rmw && j == 0);
        bool u = !(mask.defs & (1u << j)) || (rmw && j == 0);
        auto it = touched.find(s);
        if (it == touched.end()) {
          bool reused = false;
          Operand t = Operand::reg(0);
          if (enableReloadCoalesce && u && !d) {
            auto cit = reloadCache.find(s);
            if (cit != reloadCache.end() && i - cit->second.lastIdx <= reloadWindow) {
              t = cit->second.temp;
              cit->second.lastIdx = i;
              reused = true;
            }
          }
          if (!reused) {
            t = fn.temp();
            isSpillTemp.push_back(true);
          }
          it = touched.emplace(s, std::make_tuple(t, false, false, reused)).first;
        }
        if (u) std::get<1>(it->second) = true;
        if (d) {
          std::get<2>(it->second) = true;
          if (std::get<3>(it->second)) {
            // Also defined by this instruction: must not reuse read-only cache temp.
            Operand t = fn.temp();
            isSpillTemp.push_back(true);
            std::get<0>(it->second) = t;
            std::get<3>(it->second) = false;
          }
          reloadCache.erase(s);
        }
      }
      if (touched.empty()) {
        rewritten.push_back(std::move(ins));
        continue;
      }
      for (auto& [s, info] : touched) {
        if (std::get<1>(info) && !std::get<3>(info)) {
          auto rit = rematMap.find(s);
          if (rit != rematMap.end()) {
            unsigned grp = ++fn.group;
            for (auto rIns : rit->second) {
              rIns.args[0] = std::get<0>(info);
              rIns.group = grp;
              rewritten.push_back(std::move(rIns));
            }
          } else {
            emitSpillLoad(rewritten, std::get<0>(info), slotMap[s], ++fn.group);
          }
          if (enableReloadCoalesce && !std::get<2>(info)) {
            if (reloadCache.size() >= reloadCap) {
              auto oldest = std::min_element(reloadCache.begin(), reloadCache.end(),
                  [](const auto& a, const auto& b) { return a.second.lastIdx < b.second.lastIdx; });
              reloadCache.erase(oldest);
            }
            reloadCache.insert_or_assign(s, CachedReload{std::get<0>(info), i});
          }
        }
      }
      for (auto& a : ins.args) {
        if (a.virt) {
          auto it = touched.find(unsigned(a.value));
          if (it != touched.end()) a = std::get<0>(it->second);
        }
      }
      bool isBoundary = ins.opcode == "LABEL" || ins.opcode == "END" || ins.opcode == "VF" ||
                        ins.opcode.rfind("JUMP", 0) == 0 || ins.helper >= 0;
      rewritten.push_back(std::move(ins));
      for (auto& [s, info] : touched) {
        if (std::get<2>(info) && slotMap.count(s)) {
          emitSpillStore(rewritten, std::get<0>(info), slotMap[s], ++fn.group);
          if (optRegallocSplit && enableReloadCoalesce && !isBoundary) {
            if (reloadCache.size() >= reloadCap) {
              auto oldest = std::min_element(reloadCache.begin(), reloadCache.end(),
                  [](const auto& a, const auto& b) { return a.second.lastIdx < b.second.lastIdx; });
              reloadCache.erase(oldest);
            }
            reloadCache.insert_or_assign(s, CachedReload{std::get<0>(info), i});
          }
        }
      }
    }
    fn.body.swap(rewritten);
  }
  pressure();
}

// Rematerialization can leave several partially evaluated operands live
// until a DMA or VF launch. Order each pure expression tree deepest first.
// Keep all RAW, WAR and WAW edges, including read-modify-write patches.
// Labels, jumps, side effects and the entire PC-relative VF setup are fixed.
static void orderRebuilt(MachineFunction& fn, bool frameABI) {
  bool call = false;
  for (size_t start = 0; start < fn.body.size();) {
    if (fn.body[start].helper >= 0) call = true;
    if (call) {
      if (fn.body[start++].opcode == "VF") call = false;
      continue;
    }
    std::map<unsigned,size_t> producer;
    std::map<unsigned,std::vector<size_t>> readers;
    std::vector<std::vector<size_t>> pred;
    std::vector<size_t> height;
    std::set<size_t> needed;
    // Bound both dependency tracking and recursion depth for large tiles.
    for (size_t i = start; i < fn.body.size() && i-start < 128; ++i) {
      const auto& ins = fn.body[i];
      const auto& a = ins.args;
      bool frame = frameABI && ins.opcode=="LD_IO" && a.size()==4 && !a[1].virt && !a[1].value &&
                   !a[2].virt && a[2].value>=0 && !a[3].virt && (a[3].value==2 || a[3].value==3);
      bool patch = ins.opcode=="MOVK" || ins.opcode=="SHLI" || ins.opcode=="SHRI";
      if ((!frame && !patch && !pure(ins)) || ins.helper>=0 || a.empty() || !a[0].virt) break;
      size_t node = i-start;
      unsigned dst = a[0].value;
      auto& deps = pred.emplace_back();
      for (size_t j = 1; j < a.size(); ++j) {
        if (!a[j].virt) continue;
        unsigned v = a[j].value;
        if (producer.count(v)) deps.push_back(producer.at(v));
        if (v!=dst) readers[v].push_back(node);
      }
      if (producer.count(dst)) deps.push_back(producer.at(dst));
      deps.insert(deps.end(),readers[dst].begin(),readers[dst].end());
      readers[dst].clear();
      producer[dst] = node;
      std::stable_sort(deps.begin(),deps.end(),[&](size_t a,size_t b){return height[a]>height[b];});
      height.push_back(deps.empty() ? 1 : height[deps.front()]+1);
      needed.insert(deps.begin(),deps.end());
    }
    if (pred.size()<4) {
      start += std::max<size_t>(1,pred.size());
      continue;
    }
    std::vector<size_t> roots;
    for (size_t i=0; i<pred.size(); ++i) if (!needed.count(i)) roots.push_back(i);
    std::stable_sort(roots.begin(),roots.end(),[&](size_t a,size_t b){return height[a]>height[b];});
    std::vector<Instruction> out;
    std::vector<bool> done(pred.size());
    auto visit = [&](auto&& self, size_t i) -> void {
      if (done[i]) return;
      done[i] = true;
      for (auto d : pred[i]) self(self,d);
      out.push_back(std::move(fn.body[start+i]));
    };
    for (auto r : roots) visit(visit,r);
    std::move(out.begin(),out.end(),fn.body.begin()+start);
    start += pred.size();
  }
}

// Last resort for kernels with many loop-invariant scalar expressions.
// Clone only a complete side-effect-free selection group, and only when
// every path back from each use reaches its definition before any input
// is redefined. In particular, PHI updates on a backedge are real writes.
static std::vector<unsigned> rebuildGroups(MachineFunction& fn, unsigned depth,
                                           size_t limit, bool deep, bool compact=false) {
  using Set = std::set<unsigned>;
  const size_t n = fn.body.size();
  std::vector<std::vector<unsigned>> preds(n), uses(fn.registers), defs(fn.registers), writeInsts(fn.registers);
  std::map<int64_t,size_t> labels;
  std::map<unsigned,std::vector<unsigned>> groups;
  std::vector<uint8_t> pinned(fn.registers, 0);
  bool helper = false;
  // Only loads from the ABI launch frame are immutable. Other LD_IO
  // instructions may read a UB buffer or an address overwritten by DMA.
  auto fixed = [](Operand a,int64_t v) { return !a.virt && a.value==v; };
  bool frameABI = n>=2 && fn.body[0].opcode=="MOV_SPR2X" && fn.body[1].opcode=="MOVK" &&
                  fn.body[0].args.size()==2 && fn.body[1].args.size()==3 &&
                  fixed(fn.body[0].args[0],0) && fixed(fn.body[0].args[1],4) &&
                  fixed(fn.body[1].args[0],0) && fixed(fn.body[1].args[1],0) &&
                  fixed(fn.body[1].args[2],3);
  for (auto a : fn.liveOut) if (a.virt) pinned[unsigned(a.value)] = 1;
  for (unsigned i=0; i<n; ++i) {
    const auto& ins = fn.body[i];
    if (ins.opcode=="LABEL") labels.emplace(ins.args[0].value,i);
    if (ins.helper>=0) helper = true;
    auto mask = effects(ins.opcode);
    if (ins.args.size()>32) pressure();
    groups[ins.group].push_back(i);
    for (unsigned j=0; j<ins.args.size(); ++j) {
      auto arg = ins.args[j];
      if (!arg.virt) {
        if (i>=2 && (mask.regs & (1u<<j)) && !arg.value &&
            ((mask.defs & (1u<<j)) || !j)) frameABI = false;
        continue;
      }
      unsigned v = arg.value;
      if (helper) pinned[v] = 1;
      if (mask.defs & 1u<<j) {
        if (writeInsts[v].empty() || writeInsts[v].back() != i) writeInsts[v].push_back(i);
        if (defs[v].empty() || defs[v].back() != ins.group) defs[v].push_back(ins.group);
      } else {
        if (uses[v].empty() || uses[v].back() != i) uses[v].push_back(i);
        if (!j && (ins.opcode=="MOVK" || ins.opcode=="SHLI" || ins.opcode=="SHRI" ||
                   ins.opcode=="SHL" || ins.opcode=="SHR" ||
                   ins.opcode=="SBITSET0" || ins.opcode=="SBITSET1" ||
                   ins.opcode=="INSERT" || ins.opcode=="INSERTI")) {
          if (writeInsts[v].empty() || writeInsts[v].back() != i) writeInsts[v].push_back(i);
          if (defs[v].empty() || defs[v].back() != ins.group) defs[v].push_back(ins.group);
        }
      }
    }
    if (ins.opcode=="VF") helper = false;
  }
  for (unsigned v = 0; v < fn.registers; ++v) {
    if (defs[v].size() > 1) {
      std::sort(defs[v].begin(), defs[v].end());
      defs[v].erase(std::unique(defs[v].begin(), defs[v].end()), defs[v].end());
    }
  }
  std::vector<uint8_t> isLeader(n, 0);
  if (n > 0) isLeader[0] = 1;
  for (unsigned i=0; i<n; ++i) {
    const auto& ins = fn.body[i];
    if (ins.symbolic) {
      auto it = labels.find(ins.args[0].value);
      if (it==labels.end() || (ins.opcode!="JUMPI" && ins.opcode!="JUMPCI")) pressure();
      preds[it->second].push_back(i);
      isLeader[it->second] = 1;
      if (i + 1 < n) isLeader[i + 1] = 1;
    }
    else if (ins.opcode.rfind("JUMP",0)==0) pressure();
    if (i+1<n && ins.opcode!="JUMPI" && ins.opcode!="END") preds[i+1].push_back(i);
    else if (i+1<n) isLeader[i + 1] = 1;
  }
  std::vector<unsigned> bbOf(n, 0), bbStart, bbEnd;
  for (unsigned i = 0; i < n; ++i) {
    if (isLeader[i]) {
      if (!bbStart.empty()) bbEnd.push_back(i);
      bbStart.push_back(i);
    }
    bbOf[i] = unsigned(bbStart.size() - 1);
  }
  if (!bbStart.empty()) bbEnd.push_back(unsigned(n));
  const size_t nB = bbStart.size();
  std::vector<unsigned> bbSeen(nB, 0);
  unsigned curStamp = 0;
  std::vector<unsigned> work;
  work.reserve(64);
  auto hasWriteInRange = [&](unsigned v, unsigned lo, unsigned hi) -> bool {
    if (lo >= hi) return false;
    const auto& ws = writeInsts[v];
    auto it = std::lower_bound(ws.begin(), ws.end(), lo);
    return it != ws.end() && *it < hi;
  };
  auto writesAt = [&](unsigned v, unsigned idx) -> bool {
    const auto& ws = writeInsts[v];
    return std::binary_search(ws.begin(), ws.end(), idx);
  };

  struct Recipe { unsigned group; Set outputs, inputs; };
  std::map<unsigned,Recipe> available;
  for (const auto& [group,indices] : groups) {
    if (indices.size()>(deep ? 12u : 7u) ||
        indices.back()-indices.front()+1!=indices.size()) continue;
    Set inputs, outputs, external;
    bool valid = true, expensive = false;
    for (unsigned i : indices) {
      const auto& ins = fn.body[i];
      const auto& a = ins.args;
      bool frame = frameABI && ins.opcode=="LD_IO" && a.size()==4 && fixed(a[1],0) &&
                   !a[2].virt && a[2].value>=0 && (fixed(a[3],2) || fixed(a[3],3));
      bool patch = ins.opcode=="MOVK" || ins.opcode=="SHLI" || ins.opcode=="SHRI";
      // Division is never speculated. Both inputs must be virtual and
      // stable on every path from the original operation to its use.
      bool div = deep && (ins.opcode=="DIV" || ins.opcode=="REM") &&
                 a.size()==3 && a[1].virt && a[2].virt;
      expensive |= div;
      if (ins.helper>=0 || (!pure(ins) && !frame && !patch && !div) || !a.at(0).virt ||
          defs[a[0].value].size()!=1 || pinned[unsigned(a[0].value)]) {
        valid = false;
        break;
      }
      for (size_t j=patch ? 0 : 1; j<a.size(); ++j)
        if (a[j].virt && !outputs.count(a[j].value)) inputs.insert(a[j].value);
      outputs.insert(a[0].value);
    }
    if (!valid || inputs.size()>(deep ? 2u : 1u)) continue;
    for (unsigned d : outputs) {
      if (inputs.count(d)) valid=false;
      for (unsigned u : uses[d]) if (fn.body[u].group!=group) external.insert(d);
    }
    if (!valid || external.size()!=1) continue;
    auto result = *external.begin();
    auto& sites = uses[result];
    // Bound code growth and avoid rebuilding values already near their uses.
    if (sites.size()>(compact ? 8u : 16u) || sites.back()<=indices.back()+8) continue;
    work.clear();
    for (unsigned u : sites) if (fn.body[u].group!=group) work.push_back(u);
    if (expensive && work.size()>(compact ? 5u : 2u)) continue;
    ++curStamp;
    if (curStamp == 0) {
      std::fill(bbSeen.begin(), bbSeen.end(), 0);
      curStamp = 1;
    }
    const unsigned stop = indices.back();
    while (valid && !work.empty()) {
      unsigned i = work.back();
      work.pop_back();
      unsigned b = bbOf[i];
      unsigned bStart = bbStart[b];
      unsigned bLast = bbEnd[b] - 1;
      if (i == bLast) {
        if (bbSeen[b] == curStamp) continue;
        bbSeen[b] = curStamp;
      }
      if (stop >= bStart && stop < i) {
        for (unsigned v : inputs) {
          if (hasWriteInRange(v, stop + 1, i)) { valid = false; break; }
        }
        continue;
      }
      for (unsigned v : inputs) {
        if (hasWriteInRange(v, bStart, i)) { valid = false; break; }
      }
      if (!valid) break;
      if (!bStart || preds[bStart].empty()) { valid = false; break; }
      for (unsigned p : preds[bStart]) {
        if (p == stop) continue;
        for (unsigned v : inputs) {
          if (writesAt(v, p)) { valid = false; break; }
        }
        if (!valid) break;
        if (bbSeen[bbOf[p]] != curStamp) work.push_back(p);
      }
    }
    if (valid) available.emplace(result,Recipe{group,outputs,inputs});
  }
  // Adjacent expressions compete: prefer the consumer first, then
  // the producer. Also try keeping inputs that would otherwise die early.
  for (unsigned policy : {0u,1u,2u,3u}) {
    if (deep && policy) break; // One consumer-first walk, not a search tree.
    MachineFunction trial = fn;
    trial.body.clear();
    trial.rebuiltGroups = true;
    Set removed, retained;
    std::map<unsigned,const Recipe*> selected;
    std::vector<unsigned> order;
    for (const auto& item : available) order.push_back(item.first);
    if (!(policy&1)) std::reverse(order.begin(),order.end());
    for (auto result : order) {
      const auto& recipe = available.at(result);
      if ((policy&2) && !recipe.inputs.empty()) {
        unsigned in = *recipe.inputs.begin();
        if (*uses[in].rbegin() <= groups.at(recipe.group).back()) continue;
      }
      if (retained.count(result) || std::any_of(recipe.inputs.begin(),recipe.inputs.end(),
          [&](unsigned in) { return selected.count(in); })) continue;
      retained.insert(recipe.inputs.begin(),recipe.inputs.end());
      selected.emplace(result,&recipe);
      removed.insert(recipe.group);
    }
    if (removed.empty()) continue;
    for (const auto& ins : fn.body) {
      if (removed.count(ins.group)) continue;
      auto adjusted = ins;
      std::map<unsigned,Operand> fresh;
      for (auto& arg : adjusted.args) {
        if (!arg.virt || !selected.count(arg.value)) continue;
        unsigned v = arg.value;
        if (!fresh.count(v)) {
          const auto& recipe = *selected.at(v);
          for (auto d : recipe.outputs) fresh.emplace(d,trial.temp());
          ++trial.group;
          for (auto index : groups.at(recipe.group)) {
            auto copy = fn.body[index];
            copy.group = trial.group;
            for (auto& a : copy.args)
              if (a.virt && fresh.count(a.value)) a=fresh.at(a.value);
            trial.body.push_back(std::move(copy));
          }
        }
        arg=fresh.at(v);
      }
      trial.body.push_back(std::move(adjusted));
    }
    if (deep && trial.body.size()>limit) continue;
    labels.clear();
    for (size_t i=0; i<trial.body.size(); ++i)
      if (trial.body[i].opcode=="LABEL") labels.emplace(trial.body[i].args[0].value,i);
    try {
      auto regs = color(trial,labels);
      fn = std::move(trial);
      return regs;
    } catch (const std::runtime_error&) {
      if (!policy && depth<=(compact ? 3u : 1u)) {
        auto ordered = trial;
        orderRebuilt(ordered,frameABI);
        try {
          auto regs = color(ordered,labels);
          fn = std::move(ordered);
          return regs;
        } catch (const std::runtime_error&) {}
      }
      if (depth && trial.body.size()<2*n) {
        try {
          auto regs = rebuildGroups(trial,depth-1,limit,deep,compact);
          fn = std::move(trial);
          return regs;
        } catch (const std::runtime_error&) {}
      }
    }
  }
  pressure();
}

// Shorten literal construction after coloring. A known predecessor in the
// same physical register can supply every unchanged halfword. The resulting
// MOVK is a read-modify-write, just like a normal upper-halfword update.
void patchLiterals(MachineFunction& fn,const std::vector<unsigned>& regs) {
  for (const auto& ins:fn.body)
    if ((ins.opcode.rfind("JUMP",0)==0 && !ins.symbolic) ||
        (ins.opcode=="MOV_SPR2X" && ins.helper<0 && !ins.args.at(1).value)) return;
  std::array<bool,32> known{};
  std::array<uint64_t,32> bits{};
  std::vector<Instruction> out;
  bool call=false;
  for (size_t i=0;i<fn.body.size();++i) {
    auto& ins=fn.body[i];
    auto& op=ins.opcode;
    auto& a=ins.args;
    call |= ins.helper>=0;
    if (call || ins.symbolic || op=="LABEL" || op=="VF" || op=="END" || op=="PC_TABLE") {
      known.fill(false);
      if (op=="VF") call=false;
    } else if (op=="MOVI" && pure(ins) && uint64_t(a[1].value)<65536) {
      auto dst=regs.at(a[0].value);
      uint64_t literal=a[1].value;
      unsigned written=1;
      size_t end=i+1;
      for (;end<fn.body.size();++end) {
        auto& k=fn.body[end];
        auto& b=k.args;
        if (k.opcode!="MOVK" || k.symbolic || k.helper>=0 || b.size()!=3 ||
            !b[0].virt || b[0].value!=a[0].value || b[1].virt || b[2].virt ||
            uint64_t(b[1].value)>=65536 || b[2].value<1 || b[2].value>3 ||
            (written&(1u<<b[2].value))) break;
        written |= 1u<<b[2].value;
        literal |= uint64_t(b[1].value)<<(16*b[2].value);
      }
      // A negative-looking low immediate is accepted only when every
      // high field is explicit, independent of MOVI extension semantics.
      if ((literal&32768) && written!=15) {
        known.at(dst)=false;
      } else {
        uint64_t diff=literal^bits.at(dst);
        unsigned changes=0;
        for (unsigned h=0;h<4;++h) if (uint16_t(diff>>(16*h))) ++changes;
        if (known.at(dst) && changes<end-i) {
          for (unsigned h=0;h<4;++h)
            if (uint16_t(diff>>(16*h)))
              out.push_back({"MOVK",{a[0],int64_t(uint16_t(literal>>(16*h))),h},ins.group});
        } else {
          for (size_t j=i;j<end;++j) out.push_back(std::move(fn.body[j]));
        }
        known.at(dst)=true;
        bits[dst]=literal;
        i=end-1;
        continue;
      }
    } else {
      // Use per-register clobber mask from effects(op) instead of invalidating all regs.
      if (a.size() > 32) {
        known.fill(false);
      } else {
        try {
          auto e = effects(op);
          bool rmw = isReadModifyWrite(op);
          bool wb = ((op == "LD" || op == "ST" || op == "LD_IO" || op == "ST_IO") &&
                     a.size() > 4 && a[4].value) ||
                    (op == "STI_IO_B32" && a.size() > 3 && a[3].value);
          if (wb) {
            known.fill(false);
          } else {
            for (unsigned j = 0; j < a.size(); ++j) {
              if ((e.defs & (1u << j)) || (j == 0 && rmw)) {
                unsigned r = a[j].virt ? regs.at(a[j].value) : unsigned(a[j].value);
                if (r < 32) known[r] = false;
                else known.fill(false);
              }
            }
          }
        } catch (const std::runtime_error&) {
          known.fill(false);
        }
      }
    }
    out.push_back(std::move(ins));
  }
  fn.body.swap(out);
}

// Move an immutable argument load before independent scalar address math.
// Stop at every memory access, helper, event, label or physical hazard.
// No memory operation can change order relative to any other one.
void prefetchFrameLoads(MachineFunction& fn, const std::vector<unsigned>& regs) {
  if (!fn.rebuiltGroups) return;
  auto& code=fn.body;
  for (const auto& op:code)
    if ((op.opcode.rfind("JUMP",0)==0 && !op.symbolic) ||
        (op.opcode=="MOV_SPR2X" && op.helper<0 && !op.args.at(1).value)) return;
  bool call=false;
  for (size_t i=0;i<code.size();++i) {
    const auto& ins=code[i];
    call |= ins.helper>=0;
    if (ins.opcode=="VF") call=false;
    const auto& a=ins.args;
    if (call || ins.symbolic || !ins.frameArgument || ins.opcode!="LD_IO" ||
        a.size()!=4 || !a[0].virt || a[1].virt || a[1].value!=0) continue;
    auto dst=regs.at(a[0].value);
    if (!dst || dst>28) continue;
    size_t start=i;
    while (start) {
      const auto& prev=code[start-1];
      bool patch=prev.opcode=="MOVK" || prev.opcode=="SHLI" || prev.opcode=="SHRI";
      if (prev.args.size()>32 || prev.symbolic || prev.helper>=0 || (!patch && !pure(prev)) ||
          prev.args.empty() || !prev.args[0].virt) break;
      auto e=effects(prev.opcode);
      bool conflict=false;
      for (size_t j=0;j<prev.args.size();++j) {
        auto x=prev.args[j];
        if (x.virt ? regs.at(x.value)==dst : (e.regs&(1u<<j)) && x.value==dst)
          conflict=true;
      }
      if (conflict) break;
      --start;
    }
    if (start<i) std::rotate(code.begin()+start,code.begin()+i,code.begin()+i+1);
  }
}

// Immutable argument slots may be reloaded many times by the pressure
// fallback. Retain one hot slot at entry if it fits. Otherwise coalesce
// only within straight-line regions. Each alternative must color without
// another round of rebuilding, and no memory or synchronization is moved
// except loads explicitly marked by the launch argument selector.
void reuseFrameLoads(MachineFunction& fn, std::vector<unsigned>& regs) {
  const size_t n=fn.body.size();
  if (!fn.rebuiltGroups || n<3) return;
  auto fixed=[](Operand a,int64_t v){return !a.virt && a.value==v;};
  const auto& p=fn.body[0];
  const auto& q=fn.body[1];
  if (p.opcode!="MOV_SPR2X" || p.args.size()!=2 || !fixed(p.args[0],0) ||
      !fixed(p.args[1],4) || q.opcode!="MOVK" || q.args.size()!=3 ||
      !fixed(q.args[0],0) || !fixed(q.args[1],0) || !fixed(q.args[2],3) ||
      p.helper>=0 || q.helper>=0) return;
  std::vector<size_t> first(fn.registers,n),last(fn.registers),writes(fn.registers);
  std::vector<size_t> region(n);
  size_t block=1;
  bool helper=false;
  for (size_t i=2;i<n;++i) {
    const auto& ins=fn.body[i];
    const auto& op=ins.opcode;
    const auto& a=ins.args;
    if ((op.rfind("JUMP",0)==0 && !ins.symbolic) ||
        (op=="MOV_SPR2X" && ins.helper<0 && !a.at(1).value)) return;
    if ((op=="LD" || op=="ST" || op=="LD_IO" || op=="ST_IO") && a.size()>4 && a[4].value) return;
    if (op=="STI_IO_B32" && a.size()>3 && a[3].value) return;
    if ((op=="ST" || op=="ST_IO" || op=="ST_DEV" || op=="STI_IO_B32") &&
        fixed(a.at(1),0)) return;
    helper |= ins.helper>=0;
    bool cut=helper || op=="END" || op=="LABEL" || ins.symbolic || op=="PC_TABLE" || op=="VF";
    if (cut) ++block;
    else region[i]=block;
    if (op=="VF") helper=false;
    auto mask=effects(op);
    if (a.size()>32) return;
    for (unsigned j=0;j<a.size();++j) {
      auto arg=a[j];
      if (!arg.virt) {
        if ((mask.regs&(1u<<j)) && !arg.value && (!j || (mask.defs&(1u<<j)))) return;
        continue;
      }
      auto v=arg.value;
      first[v]=std::min(first[v],i);
      last[v]=i;
      // A two-address destination is both read and written. Treat an
      // unknown use of operand zero as a potential write as well.
      if (cut || (mask.defs&(1u<<j)) || (!j && !readOnly(ins,true))) ++writes[v];
    }
  }
  for (auto a:fn.liveOut) if (a.virt) last[a.value]=n;
  using Slot=std::pair<int64_t,int64_t>;
  std::map<Slot,std::vector<size_t>> loads;
  for (size_t i=2;i<n;++i) {
    const auto& ins=fn.body[i];
    const auto& a=ins.args;
    if (!region[i] || !ins.frameArgument || ins.opcode!="LD_IO" ||
        a.size()!=4 || !a[0].virt || !fixed(a[1],0) || a[2].virt ||
        a[2].value<0 || a[2].value>2047 || (!fixed(a[3],2) && !fixed(a[3],3))) continue;
    auto dst=a[0].value;
    if (first[dst]!=i || writes[dst]!=1 || last[dst]==n) continue;
    loads[{a[2].value,a[3].value}].push_back(i);
  }
  if (loads.empty()) return;
  auto hot=std::max_element(loads.begin(),loads.end(),[](auto& x,auto& y) {
    return x.second.size()<y.second.size();
  });
  for (bool lift:{true,false}) {
    if (lift && hot->second.size()<3) continue;
    std::vector<bool> drop(n);
    std::map<unsigned,unsigned> alias;
    for (const auto& [slot,indices]:loads) {
      auto start=indices.front();
      for (auto i:indices) {
        auto dst=fn.body[i].args[0].value;
        if (!lift || slot!=hot->first) {
          if (region[i]!=region[start]) start=i;
          if (i==start || region[last[dst]]!=region[i]) continue;
        }
        drop[i]=true;
        alias[dst]=fn.body[start].args[0].value;
      }
    }
    if (alias.empty()) return;
    MachineFunction trial=fn;
    trial.body.clear();
    for (size_t i=0;i<n;++i) {
      if (i==2 && lift) {
        auto load=fn.body[hot->second.front()];
        load.group=++trial.group;
        trial.body.push_back(std::move(load));
      }
      if (drop[i]) continue;
      auto ins=fn.body[i];
      for (auto& a:ins.args) if (a.virt && alias.count(a.value)) a.value=alias.at(a.value);
      trial.body.push_back(std::move(ins));
    }
    try {
      auto assigned=allocate(trial);
      regs=std::move(assigned);
      fn=std::move(trial);
      return;
    } catch (const std::runtime_error&) {}
  }
}

// After scheduling, retarget a pure producer directly into the copy's
// destination. Neither register may be touched between producer and copy.
// Use exact CFG liveness on physical registers to prove the old source dead.
void coalesceScalarCopies(MachineFunction& fn, const std::vector<unsigned>& regs) {
  auto& code = fn.body;
  auto reg = [&](Operand x) { return x.virt ? regs.at(x.value) : unsigned(x.value); };
  uint32_t liveOutMask = 0;
  for (auto a : fn.liveOut) {
    unsigned r = reg(a);
    if (r < 32) liveOutMask |= 1u << r;
  }
  for (unsigned pass = 0; pass < 4; ++pass) {
    struct Access { uint32_t read=0, write=0; bool barrier=false; size_t branch=0; bool fall=true; };
    const size_t n = code.size();
    std::vector<Access> access(n);
    std::map<int64_t, size_t> labels;
    for (size_t i = 0; i < n; ++i)
      if (code[i].opcode == "LABEL") labels[code[i].args.at(0).value] = i;
    bool inCall = false;
    for (size_t i = 0; i < n; ++i) {
      const auto& ins = code[i];
      const auto& op = ins.opcode;
      const auto& a = ins.args;
      if ((op.rfind("JUMP",0)==0 && !ins.symbolic) ||
          (op=="MOV_SPR2X" && ins.helper<0 && !a.at(1).value)) return;
      if (ins.helper>=0) inCall = true;
      auto& x = access[i];
      x.branch = n;
      x.fall = op != "END";
      if (ins.symbolic) {
        auto target = labels.find(a.at(0).value);
        if (target == labels.end() || (op != "JUMPI" && op != "JUMPCI")) return;
        x.branch = target->second;
        x.fall = op == "JUMPCI";
      }
      if (inCall || ins.symbolic || op=="LABEL" || op=="END" || op=="PC_TABLE" || op=="VF") {
        x.barrier = true;
        if (inCall || op=="PC_TABLE" || op=="VF") x.read = ~0u;
        if (op=="VF") inCall = false;
        continue;
      }
      Effects e;
      try { e = effects(op); } catch (const std::runtime_error&) { return; }
      if (a.size()>32) return;
      for (size_t j=0; j<a.size(); ++j) {
        if (!(e.regs & (1u<<j))) {
          if (a[j].virt) return;
          continue;
        }
        unsigned r = reg(a[j]);
        if (r>31 || (a[j].virt && (!r || r>28))) return;
        (e.defs & (1u<<j) ? x.write : x.read) |= 1u<<r;
      }
    }
    std::vector<uint32_t> liveIn(n, 0);
    auto liveAfter = [&](size_t i) {
      uint32_t live = 0;
      if (access[i].fall) live = (i + 1 < n) ? liveIn[i + 1] : ~0u;
      else if (access[i].branch == n) live = liveOutMask;
      if (access[i].branch != n) live |= liveIn[access[i].branch];
      return live;
    };
    bool livenessChanged;
    do {
      livenessChanged = false;
      for (size_t i = n; i--;) {
        uint32_t live = (liveAfter(i) & ~access[i].write) | access[i].read;
        if (live != liveIn[i]) { liveIn[i] = live; livenessChanged = true; }
      }
    } while (livenessChanged);

    std::vector<bool> deleted(n);
    bool anyDeleted = false;
    for (size_t i=1; i<n; ++i) {
      const auto& move = code[i];
      if (access[i].barrier || move.opcode!="ADDI" || !pure(move) || move.args[2].value) continue;
      uint32_t src = access[i].read, dst = access[i].write;
      if (src==dst) { deleted[i]=true; access[i]={}; anyDeleted=true; continue; }
      if (liveAfter(i) & src) continue;
      for (size_t k=i; k--;) {
        auto& x = access[k];
        if (x.barrier) break;
        if (x.write & src) {
          if (pure(code[k]) && !(x.write & dst)) {
            code[k].args[0] = move.args[0];
            x.write = dst;
            deleted[i] = true;
            access[i] = {};
            anyDeleted = true;
          }
          break;
        }
        if (((x.read|x.write)&dst) || (x.read&src)) break;
      }
    }
    if (!anyDeleted) break;
    size_t end=0;
    for (size_t i=0; i<n; ++i) if (!deleted[i]) {
      if (end!=i) code[end]=std::move(code[i]);
      ++end;
    }
    code.resize(end);
  }
}

// Rebuilding long-lived scalar expressions makes allocation feasible, but two
// uses in a single block may rematerialize the same address even when the
// original bits are still in a register. Track physical values after coloring.
// Keep ALL registers live at every boundary, so no alias escapes a block.
void forwardRebuilt(MachineFunction& fn,const std::vector<unsigned>& regs) {
  if (!fn.rebuiltGroups) return;
  auto reg=[&](Operand a){return a.virt ? regs.at(a.value) : unsigned(a.value);};
  // Preflight before changing any instructions. The allocator's defs mask
  // means "fully overwritten", not "does not write". Address writeback is
  // outside this pass. Raw PC users are not relocated if a word disappears.
  for (const auto& ins:fn.body) {
    const auto& op=ins.opcode;
    const auto& a=ins.args;
    if ((op.rfind("JUMP",0)==0 && !ins.symbolic) ||
        (op=="MOV_SPR2X" && ins.helper<0 && !a.at(1).value)) return;
    if (ins.symbolic || ins.helper>=0 || op=="LABEL" || op=="PC_TABLE") continue;
    if (a.size()>32) return;
    auto e=effects(op);
    for (unsigned j=0;j<a.size();++j) {
      if (!(e.regs&(1u<<j))) {
        if (a[j].virt) return;
        continue;
      }
      // X0 and X29..X31 are reserved by the ABI.
      if (a[j].virt) {
        if (reg(a[j])<1 || reg(a[j])>28) return;
      } else if (a[j].value<0 || a[j].value>31) return;
    }
    if ((op=="LD" || op=="ST" || op=="LD_IO" || op=="ST_IO") &&
        a.size()>4 && a[4].value) return;
    if (op=="STI_IO_B32" && a.size()>3 && a[3].value) return;
    // Keep invalid immediate forms observable even if dead. In particular,
    // check the MOVK halfword and SHLI amount before host-side shifts.
    if (pure(ins) || op=="MOVK" || op=="SHLI" || op=="SHRI") {
      std::vector<int64_t> fields;
      for (auto x:a) fields.push_back(x.virt ? int64_t(reg(x)) : x.value);
      (void)encode(op,fields);
    }
  }
  struct Step { unsigned read=0,write=0; bool removable=false,noop=false; };
  std::vector<Step> steps(fn.body.size());
  std::vector<bool> erase(fn.body.size());
  using Key=std::pair<std::string,std::vector<std::pair<bool,int64_t>>>;
  std::map<Key,unsigned> numbers;
  unsigned id=0;
  // Upper bound on the possible set bits of each scalar. Index by physical
  // register, and forget all such facts at every control or helper boundary.
  std::array<uint64_t,32> mask{};
  std::array<unsigned,32> low32{};
  std::array<unsigned,32> value{},age{};
  auto setUnknown=[&](unsigned r) {
    mask[r]=~uint64_t{0};
    low32[r]=value[r];
  };
  std::array<int,32> owner{};
  auto clear=[&] {
    numbers.clear();
    owner.fill(-1);
    for (auto& v:value) v=++id;
    for (unsigned r=0;r<32;++r) setUnknown(r);
  };
  clear();
  bool call=false;
  for (size_t i=0;i<fn.body.size();++i) {
    auto& ins=fn.body[i];
    auto& op=ins.opcode;
    auto& a=ins.args;
    auto& step=steps[i];
    // The first operand of these two-address instructions is both a
    // source and a destination. Never forward the destination itself.
    const bool modify=op=="SHLI" || op=="SHRI" || op=="MOVK";
    call |= ins.helper>=0;
    if (call || ins.symbolic || op=="LABEL" || op=="VF" || op=="END" ||
        op=="PC_TABLE" || op=="SHL" || op=="SHR" ||
        op=="SBITSET0" || op=="SBITSET1" || op=="INSERT" || op=="INSERTI") {
      if (op=="VF") call=false;
      clear();
      step.read=~0u;
      continue;
    }
    const auto e=effects(op);
    // Precolored registers may share a slot with a virtual value in
    // another interval. Invalidate both aliases and the backward demand
    // analysis at explicit X1..X28 uses, including the DCCI epilogue.
    bool fixed=false;
    for (unsigned j=0;j<a.size();++j)
      if ((e.regs&(1u<<j)) && !a[j].virt && a[j].value>=1 && a[j].value<=28)
        fixed=true;
    // Only these are known to consume registers without defining them.
    // A newly added implicit write must not inherit read-only semantics
    // just because it has no write-only operand in the allocator table.
    static const std::set<std::string> reads{
      "BAR","DSB","NOP","SET_FLAGI","WAIT_FLAGI","SET_FLAGI_V","WAIT_FLAGI_V","WAIT_FLAG_DEVI",
      "SET_INTRA_BLOCKI","WAIT_INTRA_BLOCKI","SET_INTRA_BLOCKI_V","WAIT_INTRA_BLOCKI_V",
      "CMPI","ST_DEV","DCCI","DC_PRELOADI","PRELOAD","SET_CROSS_CORE","MOVEMASK",
      "WAIT_FLAG_DEV","WAIT_FLAG_DEV_V",
      "SET_INTRA_BLOCK","WAIT_INTRA_BLOCK","SET_INTRA_BLOCK_V","WAIT_INTRA_BLOCK_V",
      "MOV_UB_TO_L1","ND_DMA_OUT_TO_UB_B8","ND_DMA_OUT_TO_UB_B16","ND_DMA_OUT_TO_UB_B32"
    };
    if (fixed || (!modify && !e.defs && !readOnly(ins,true) && !reads.count(op))) {
      clear();
      step.read=~0u;
      continue;
    }
    const bool simple=pure(ins);
    step.removable=simple || (modify && a[0].virt);
    Key key{op,{}};
    unsigned source=0;
    for (unsigned j=0;j<a.size();++j) {
      if (!(e.regs&(1u<<j)) && !a[j].virt) {
        key.second.push_back({false,a[j].value});
        continue;
      }
      auto r=reg(a[j]);
      if (e.defs&(1u<<j)) { step.write |= 1u<<r; continue; }
      // A subword extension is the only consumer allowed to ignore a
      // differing high half. All other operands require full equality.
      bool readLow=j==1 && (op=="ZEROEXT" || op=="SIGNEXT") &&
                   a.size()==3 && a[2].value>=0 && a[2].value<=2;
      if (!j && modify) step.write |= 1u<<r;
      else if (a[j].virt && owner[r]>=0 && (!e.defs || simple)) {
        // Do not introduce input/output overlap on loads, conversions or
        // other non-pure instructions with destination constraints.
        // Pick the earliest extant copy. No physical register is reserved.
        for (unsigned k=1;k<=28;++k)
          if (owner[k]>=0 && (readLow ? low32[k]==low32[r] : value[k]==value[r]) && age[k]<age[r]) r=k;
        a[j]=Operand::reg(owner[r]);
      }
      step.read |= 1u<<r;
      if (j==1) source=value[r];
      key.second.push_back({true,readLow ? low32[r] : value[r]});
    }
    if (step.removable) {
      unsigned dst=reg(a[0]);
      unsigned v=numbers.try_emplace(key,++id).first->second;
      auto may=~uint64_t{0};
      unsigned low=v;
      if (op=="MOVI") {
        // The A5 scalar MOVI zero-extends its immediate.
        may=uint64_t(a[1].value)&65535;
      } else if (op=="MOVK") {
        auto shift=16u*unsigned(a[2].value);
        may=(mask[dst]&~(uint64_t{65535}<<shift)) | ((uint64_t(a[1].value)&65535)<<shift);
        if (shift>=32) low=low32[dst];
      } else if (op=="SHLI" && (a.size()==2 || a[2].value==3)) {
        may=mask[dst]<<unsigned(a[1].value);
      } else if (op=="ADDI" && !a[2].value) {
        unsigned src=reg(a[1]);
        low=low32[src];
        may=mask[src];
        v=source;
      } else if ((op=="ZEROEXT" || op=="SIGNEXT") && a[2].value>=0 && a[2].value<=2) {
        auto src=reg(a[1]);
        auto width=8u<<a[2].value;
        auto full=(uint64_t{1}<<width)-1;
        auto bound=op=="ZEROEXT" ? full : full/2;
        if (mask[src]<=bound) { v=source; may=mask[src]; low=low32[src]; }
        else if (op=="ZEROEXT") may=mask[src]&full;
        if (width==32) low=low32[src];
      } else if (op=="AND" || op=="OR" || op=="XOR") {
        auto x=reg(a[1]),y=reg(a[2]);
        may=op=="AND" ? mask[x]&mask[y] : mask[x]|mask[y];
      }
      low32[dst]=low;
      mask[dst]=may;
      if (v==value[dst]) {step.noop=true; continue;}
      owner[dst]=a[0].value;
      value[dst]=v;
      age[dst]=i;
    } else {
      for (unsigned j=0;j<a.size();++j) if (e.defs&(1u<<j)) {
        unsigned dst=reg(a[j]);
        value[dst]=++id;
        setUnknown(dst);
        owner[dst]=a[j].virt ? int(a[j].value) : -1;
        age[dst]=i;
      }
    }
  }
  unsigned live=~0u;
  for (size_t i=fn.body.size();i--;) {
    const auto& step=steps[i];
    if (step.noop || (step.removable && !(live&step.write))) erase[i]=true;
    else live=(live&~step.write)|step.read;
  }
  std::vector<Instruction> body;
  for (size_t i=0;i<fn.body.size();++i) if (!erase[i]) body.push_back(std::move(fn.body[i]));
  fn.body.swap(body);
}

// Rematerialization can recreate a word truncation immediately before
// another word extension. Track demanded high halves backwards, at the
// assigned X register level. All values are observable at block exits.
void pruneWordExtensions(MachineFunction& fn,const std::vector<unsigned>& regs) {
  static const std::set<std::string> lowOps{
    "ADD","SUB","MUL","AND","OR","XOR","ADDI","SUBI","MULI","NEG","SHLI"
  };
  uint32_t high=~0u;
  auto bit=[&](Operand a) {
    auto r=a.virt ? regs.at(a.value) : unsigned(a.value);
    if (r>=32) throw std::invalid_argument("invalid scalar register");
    return uint32_t(1)<<r;
  };
  std::vector<Instruction> out;
  out.reserve(fn.body.size());
  for (auto i=fn.body.rbegin();i!=fn.body.rend();++i) {
    const auto& op=i->opcode;
    const auto& a=i->args;
    if (i->symbolic || i->helper>=0 || op=="LABEL" || op=="END" || op=="VF" || op=="PC_TABLE") {
      high=~0u;
    } else {
      auto e=effects(op);
      // All instructions have passed the register allocator's effect
      // validation. Right shifts and 64-bit consumers demand the full input.
      if (a.size()>32) throw std::invalid_argument("invalid scalar operand count");
      bool extend=(op=="ZEROEXT" || op=="SIGNEXT") && a.size()==3 && a[2].value==2;
      if (extend && a[0].virt && a[1].virt && bit(a[0])==bit(a[1]) && !(high&bit(a[0]))) continue;
      bool low=extend || (lowOps.count(op) && !(high&bit(a[0])));
      for (unsigned j=0;j<a.size();++j)
        if (e.defs & (1u<<j)) high &= ~bit(a[j]);
      if (!low) for (unsigned j=0;j<a.size();++j) {
        auto b=1u<<j;
        if (!(e.defs&b) && (a[j].virt || (e.regs&b))) high |= bit(a[j]);
      }
    }
    out.push_back(*i);
  }
  std::reverse(out.begin(),out.end());
  fn.body.swap(out);
}

// General post-RA scalar optimization pass operating on physical registers
// after allocation (never increases register pressure; works for direct
// allocate, rematerializeScalars, and spillAndAllocate paths alike):
// Round 1 + Round 2 post-RA scalar optimization pass (gated by --opt-scalar-postra):
//   1a. Global CFG forward known-u32 ZEROEXT.u32 pruning (preserving across VF)
//   1b. Global CFG backward dead-high-half ZEROEXT/SIGNEXT pruning (+ AND/ST_IO)
//   1c. Global CFG forward constant, frame-load, and X29 spill-slot availability + folding
//   2.  Local value numbering, known-bits forwarding, and frame-load CSE (no spurious clears)
//   3.  Exact-liveness forward copy propagation, forward/backward copy coalescing & global DCE
void optimizeScalarPostRA(MachineFunction& fn, const std::vector<unsigned>& regs,
                          bool optConstReuse, uint64_t spillBase) {
  auto& code = fn.body;
  if (code.empty()) return;
  auto reg = [&](Operand x) { return x.virt ? regs.at(x.value) : unsigned(x.value); };
  auto isRMW = [](const std::string& op) {
    return op == "MOVK" || op == "SHLI" || op == "SHRI" ||
           op == "SHL" || op == "SHR" || op == "SBITSET0" || op == "SBITSET1" ||
           op == "INSERT" || op == "INSERTI";
  };

  // Preflight: verify all instructions have known register effects, valid
  // symbolic branch targets, no raw PC reads, and no address writeback.
  {
    std::map<int64_t, size_t> labels;
    for (size_t i = 0; i < code.size(); ++i)
      if (code[i].opcode == "LABEL") labels[code[i].args.at(0).value] = i;
    for (const auto& ins : code) {
      const auto& op = ins.opcode;
      const auto& a = ins.args;
      if ((op.rfind("JUMP", 0) == 0 && !ins.symbolic) ||
          (op == "MOV_SPR2X" && ins.helper < 0 && !a.at(1).value)) return;
      if (ins.symbolic) {
        if ((op != "JUMPI" && op != "JUMPCI") || !labels.count(a.at(0).value)) return;
        continue;
      }
      if (ins.helper >= 0 || op == "LABEL" || op == "PC_TABLE" || op == "VF" || op == "END")
        continue;
      if (a.size() > 32) return;
      Effects e;
      try { e = effects(op); } catch (const std::runtime_error&) { return; }
      for (unsigned j = 0; j < a.size(); ++j) {
        if (!(e.regs & (1u << j))) {
          if (a[j].virt) return;
          continue;
        }
        if (a[j].virt) {
          unsigned r = reg(a[j]);
          if (r < 1 || r > 28) return;
        } else if (a[j].value < 0 || a[j].value > 31) return;
      }
      if ((op == "LD" || op == "ST" || op == "LD_IO" || op == "ST_IO") &&
          a.size() > 4 && a[4].value) return;
      if (op == "STI_IO_B32" && a.size() > 3 && a[3].value) return;
    }
  }

  std::array<int, 32> physToVirt{};
  physToVirt.fill(-1);
  for (size_t v = 0; v < regs.size(); ++v) {
    unsigned r = regs[v];
    if (r >= 1 && r <= 28 && physToVirt[r] < 0) physToVirt[r] = int(v);
  }

  uint32_t liveOutMask = 0;
  for (auto a : fn.liveOut) {
    unsigned r = reg(a);
    if (r < 32) liveOutMask |= 1u << r;
  }

  struct CFG {
    std::vector<size_t> branch;
    std::vector<bool> fall, inCall, reachable;
    std::vector<std::vector<size_t>> preds;
  };
  auto buildCFG = [&]() -> CFG {
    const size_t n = code.size();
    CFG g;
    g.branch.assign(n, n);
    g.fall.assign(n, true);
    g.inCall.assign(n, false);
    g.reachable.assign(n, false);
    g.preds.resize(n);
    if (!n) return g;
    std::map<int64_t, size_t> labels;
    for (size_t i = 0; i < n; ++i)
      if (code[i].opcode == "LABEL") labels[code[i].args[0].value] = i;
    bool call = false;
    for (size_t i = 0; i < n; ++i) {
      const auto& ins = code[i];
      if (ins.helper >= 0) call = true;
      g.inCall[i] = call;
      if (ins.opcode == "END") g.fall[i] = false;
      if (ins.symbolic) {
        g.branch[i] = labels.at(ins.args[0].value);
        g.fall[i] = ins.opcode == "JUMPCI";
      }
      if (g.fall[i] && i + 1 < n) g.preds[i + 1].push_back(i);
      if (g.branch[i] < n) g.preds[g.branch[i]].push_back(i);
      if (ins.opcode == "VF") call = false;
    }
    std::vector<size_t> work{0};
    g.reachable[0] = true;
    while (!work.empty()) {
      size_t u = work.back();
      work.pop_back();
      if (g.fall[u] && u + 1 < n && !g.reachable[u + 1]) {
        g.reachable[u + 1] = true;
        work.push_back(u + 1);
      }
      if (g.branch[u] < n && !g.reachable[g.branch[u]]) {
        g.reachable[g.branch[u]] = true;
        work.push_back(g.branch[u]);
      }
    }
    return g;
  };

  using MaskState = std::array<uint64_t, 32>;
  auto computeKnownMask = [&](const CFG& g) -> std::vector<MaskState> {
    const size_t n = code.size();
    MaskState topMask{}, botMask{};
    topMask.fill(0ULL);
    botMask.fill(~uint64_t{0});
    auto transfer = [&](size_t i, const MaskState& in) -> MaskState {
      const auto& ins = code[i];
      const auto& op = ins.opcode;
      const auto& a = ins.args;
      if (op == "PC_TABLE" || op == "END") return botMask;
      if (op == "LABEL" || ins.symbolic) return in;
      MaskState out = in;
      Effects e = effects(op);
      for (unsigned j = 0; j < a.size(); ++j)
        if ((e.defs & (1u << j)) || (j == 0 && isRMW(op)))
          out[reg(a[j])] = ~uint64_t{0};
      if (g.inCall[i] || op == "VF" || a.empty()) return out;
      unsigned dst = reg(a[0]);
      if (op == "MOVI" && a.size() == 2 && !a[1].virt) {
        out[dst] = uint64_t(a[1].value) & 0xffffULL;
      } else if (op == "MOVK" && a.size() == 3 && !a[1].virt && !a[2].virt &&
                 a[2].value >= 0 && a[2].value <= 3) {
        unsigned sh = 16u * unsigned(a[2].value);
        out[dst] = (in[dst] & ~(0xffffULL << sh)) |
                   ((uint64_t(a[1].value) & 0xffffULL) << sh);
      } else if (op == "ZEROEXT" && a.size() == 3 && a[2].value >= 0 && a[2].value <= 2) {
        uint64_t full = (uint64_t{1} << (8u << a[2].value)) - 1;
        out[dst] = in[reg(a[1])] & full;
      } else if ((op == "LD_IO" || op == "LD") && a.size() >= 4 && !a[3].virt &&
                 a[3].value >= 0 && a[3].value <= 2) {
        // dav-c310 scalar b8/b16/b32 loads (LD_IO/LD) zero-extend to 64 bits.
        out[dst] = (uint64_t{1} << (8u << a[3].value)) - 1;
      } else if (op == "ADDI" && a.size() == 3 && !a[2].virt) {
        uint64_t sm = in[reg(a[1])];
        if (a[2].value == 0) {
          out[dst] = sm;
        } else if (a[2].value > 0) {
          uint64_t imm = uint64_t(a[2].value);
          if (sm <= (~uint64_t{0} - imm)) {
            uint64_t maxVal = sm + imm;
            out[dst] = maxVal == 0 ? 0ULL : (~uint64_t{0} >> __builtin_clzll(maxVal));
          }
        }
      } else if (op == "AND" && a.size() == 3) {
        out[dst] = in[reg(a[1])] & in[reg(a[2])];
      } else if ((op == "OR" || op == "XOR" || op == "MAX") &&
                 a.size() == 3) {
        out[dst] = in[reg(a[1])] | in[reg(a[2])];
      } else if (op == "SEL" && a.size() >= 3) {
        out[dst] = in[reg(a[1])] | in[reg(a[2])];
      } else if (op == "SIGNEXT" && a.size() == 3 && !a[2].virt &&
                 a[2].value >= 0 && a[2].value <= 2) {
        uint64_t posMask = (uint64_t{1} << ((8u << a[2].value) - 1)) - 1;
        if ((in[reg(a[1])] & ~posMask) == 0) out[dst] = in[reg(a[1])];
      } else if (op == "SUBI" && a.size() == 3 && !a[2].virt && a[2].value == 0) {
        out[dst] = in[reg(a[1])];
      } else if (op == "MIN" && a.size() == 3) {
        uint64_t m1 = in[reg(a[1])], m2 = in[reg(a[2])];
        if ((m1 >> 63) == 0 && (m2 >> 63) == 0) {
          uint64_t mn = std::min(m1, m2);
          out[dst] = mn == 0 ? 0ULL : (~uint64_t{0} >> __builtin_clzll(mn));
        } else {
          out[dst] = m1 | m2;
        }
      } else if (op == "SHL" && a.size() >= 2 && a[1].virt) {
        uint64_t sm = in[reg(a[1])];
        if (sm < 64 && in[dst] <= (~uint64_t{0} >> unsigned(sm))) {
          uint64_t mx = in[dst] << unsigned(sm);
          out[dst] = mx == 0 ? 0ULL : (~uint64_t{0} >> __builtin_clzll(mx));
        }
      } else if (op == "SHRI" && a.size() == 3 && !a[1].virt && a[2].value == 1 &&
                 a[1].value >= 0 && a[1].value < 64) {
        out[dst] = in[dst] >> unsigned(a[1].value);
      } else if (op == "SHLI" && a.size() >= 2 && !a[1].virt &&
                 (a.size() == 2 || a[2].value == 3) &&
                 a[1].value >= 0 && a[1].value < 64) {
        out[dst] = in[dst] << unsigned(a[1].value);
      } else if (op == "ADD" && a.size() == 3) {
        uint64_t m1 = in[reg(a[1])], m2 = in[reg(a[2])];
        if (m1 <= (~uint64_t{0} - m2)) {
          uint64_t mx = m1 + m2;
          out[dst] = mx == 0 ? 0ULL : (~uint64_t{0} >> __builtin_clzll(mx));
        }
      } else if (op == "MULI" && a.size() == 3 && !a[2].virt && a[2].value >= 0) {
        uint64_t m1 = in[reg(a[1])], imm = uint64_t(a[2].value);
        if (m1 == 0 || imm == 0) {
          out[dst] = 0ULL;
        } else if (m1 <= (~uint64_t{0} / imm)) {
          uint64_t mx = m1 * imm;
          out[dst] = ~uint64_t{0} >> __builtin_clzll(mx);
        }
      } else if (op == "MUL" && a.size() == 3) {
        uint64_t m1 = in[reg(a[1])], m2 = in[reg(a[2])];
        if (m1 == 0 || m2 == 0) {
          out[dst] = 0ULL;
        } else if (m1 <= (~uint64_t{0} / m2)) {
          uint64_t mx = m1 * m2;
          out[dst] = ~uint64_t{0} >> __builtin_clzll(mx);
        }
      } else if (op == "SHR" && a.size() == 3 && !a[2].virt && a[2].value == 1) {
        uint64_t m = in[dst];
        out[dst] = m == 0 ? 0ULL : (~uint64_t{0} >> __builtin_clzll(m));
      } else if (op == "MOV_SPR2X" && a.size() == 2 && !a[1].virt) {
        if (a[1].value == 96) out[dst] = 0xfULL; // SUBBLOCKID (0..1)
        else if (a[1].value == 1 || a[1].value == 9) out[dst] = 0xffffULL; // BLOCKID / BLOCKDIM
      } else if (op == "INSERT" && a.size() == 4 && !a[2].virt && !a[3].virt &&
                 a[2].value >= 0 && a[3].value >= 0 && a[2].value + a[3].value + 1 <= 64) {
        unsigned pos = unsigned(a[2].value), w = unsigned(a[3].value) + 1;
        uint64_t lowM = (w >= 64) ? ~uint64_t{0} : ((uint64_t{1} << w) - 1);
        uint64_t fm = lowM << pos;
        uint64_t srcBits = (in[reg(a[1])] & lowM) << pos;
        out[dst] = (in[dst] & ~fm) | srcBits;
      } else if (op == "SBITSET0" && a.size() == 2 && !a[1].virt &&
                 a[1].value >= 0 && a[1].value < 64) {
        out[dst] = in[dst] & ~(uint64_t{1} << unsigned(a[1].value));
      } else if (op == "SBITSET1" && a.size() == 2 && !a[1].virt &&
                 a[1].value >= 0 && a[1].value < 64) {
        out[dst] = in[dst] | (uint64_t{1} << unsigned(a[1].value));
      } else if (op == "CLZ" || op == "SBCNT1") {
        out[dst] = 0x7fULL;
      }
      return out;
    };

    std::vector<MaskState> knownIn(n, topMask), knownOut(n, topMask);
    for (size_t i = 0; i < n; ++i) {
      if (i == 0 || !g.reachable[i]) {
        knownIn[i] = botMask;
        if (!g.reachable[i]) knownOut[i] = botMask;
      }
    }
    bool changed = true;
    while (changed) {
      changed = false;
      for (size_t i = 0; i < n; ++i) {
        if (!g.reachable[i]) continue;
        MaskState in = (i == 0) ? botMask : topMask;
        if (i != 0) {
          bool anyPred = false;
          for (size_t p : g.preds[i]) {
            if (!g.reachable[p]) continue;
            for (unsigned r = 0; r < 32; ++r) in[r] |= knownOut[p][r];
            anyPred = true;
          }
          if (!anyPred) in = botMask;
        }
        MaskState out = transfer(i, in);
        if (in != knownIn[i] || out != knownOut[i]) {
          knownIn[i] = in;
          knownOut[i] = out;
          changed = true;
        }
      }
    }
    return knownIn;
  };

  // --- Sub-pass 1a: Global CFG forward known-bits ZEROEXT pruning ---
  {
    auto g = buildCFG();
    auto knownIn = computeKnownMask(g);
    const size_t n = code.size();
    std::vector<Instruction> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      auto& ins = code[i];
      if (g.reachable[i] && !g.inCall[i] &&
          (ins.opcode == "ZEROEXT" || ins.opcode == "SIGNEXT") &&
          ins.args.size() == 3 && ins.args[2].value >= 0 && ins.args[2].value <= 2 &&
          ins.args[0].virt && ins.args[1].virt) {
        unsigned dst = reg(ins.args[0]), src = reg(ins.args[1]);
        uint64_t okMask = (ins.opcode == "ZEROEXT")
            ? ((uint64_t{1} << (8u << ins.args[2].value)) - 1)
            : ((uint64_t{1} << ((8u << ins.args[2].value) - 1)) - 1);
        if ((knownIn[i][src] & ~okMask) == 0) {
          if (dst == src) continue;
          ins.opcode = "ADDI";
          ins.args[2] = Operand(0);
        }
      }
      out.push_back(std::move(ins));
    }
    code.swap(out);
  }

  // --- Sub-pass 1b: Global CFG backward dead-high-half ZEROEXT/SIGNEXT pruning ---
  {
    static const std::set<std::string> lowOps{
      "ADD","SUB","MUL","AND","OR","XOR","ADDI","SUBI","MULI","NEG","SHLI","SEL"
    };
    auto g = buildCFG();
    auto knownIn = computeKnownMask(g);
    const size_t n = code.size();
    std::vector<uint32_t> highIn(n, 0), highOut(n, 0);
    bool changed = true;
    while (changed) {
      changed = false;
      for (size_t i = n; i--;) {
        uint32_t out = 0;
        if (g.fall[i]) out = (i + 1 < n) ? highIn[i + 1] : ~0u;
        else if (g.branch[i] == n) out = liveOutMask;
        if (g.branch[i] < n) out |= highIn[g.branch[i]];

        uint32_t in = out;
        const auto& ins = code[i];
        const auto& op = ins.opcode;
        const auto& a = ins.args;
        if (op == "PC_TABLE") {
          in = ~0u;
        } else if (op != "LABEL" && op != "END" && !ins.symbolic) {
          auto e = effects(op);
          bool extend = !g.inCall[i] && (op == "ZEROEXT" || op == "SIGNEXT") &&
                        a.size() == 3 && a[2].value == 2;
          bool low = extend || (!g.inCall[i] && lowOps.count(op) && !a.empty() &&
                                !(out & (1u << reg(a[0]))));
          for (unsigned j = 0; j < a.size(); ++j)
            if (e.defs & (1u << j)) in &= ~(1u << reg(a[j]));
          if (!low) {
            bool narrowStore = !g.inCall[i] && (op == "ST_IO" || op == "ST") &&
                               a.size() >= 4 && a[3].value >= 0 && a[3].value <= 2;
            bool isAnd = !g.inCall[i] && op == "AND" && a.size() == 3;
            bool isInsert = !g.inCall[i] && op == "INSERT" && a.size() == 4 &&
                            !a[3].virt && a[3].value >= 0 && a[3].value <= 31;
            for (unsigned j = 0; j < a.size(); ++j) {
              auto b = 1u << j;
              if ((e.defs & b) || !(a[j].virt || (e.regs & b))) continue;
              if (narrowStore && j == 0) continue;
              if (isInsert && j == 1) continue;
              if (isAnd && j == 1 && knownIn[i][reg(a[2])] <= 0xffffffffULL) continue;
              if (isAnd && j == 2 && knownIn[i][reg(a[1])] <= 0xffffffffULL) continue;
              in |= 1u << reg(a[j]);
            }
          }
        }
        if (in != highIn[i] || out != highOut[i]) {
          highIn[i] = in;
          highOut[i] = out;
          changed = true;
        }
      }
    }
    std::vector<Instruction> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      auto& ins = code[i];
      const auto& op = ins.opcode;
      const auto& a = ins.args;
      bool extend = !g.inCall[i] && (op == "ZEROEXT" || op == "SIGNEXT") &&
                    a.size() == 3 && a[2].value == 2;
      if (extend && a[0].virt && a[1].virt && !(highOut[i] & (1u << reg(a[0])))) {
        unsigned dst = reg(a[0]), src = reg(a[1]);
        if (dst == src) continue;
        ins.opcode = "ADDI";
        ins.args[2] = Operand(0);
      }
      out.push_back(std::move(ins));
    }
    code.swap(out);
  }

  // --- Sub-pass 1c: Global CFG forward constant, frame-load & X29 spill availability ---
  {
    struct Avail {
      uint8_t kind = 0; // 0=Top, 1=Const, 2=FrameLd, 3=SpillSlot, 4=Bottom, 5=ImmutableSpr, 6=SpAddr
      uint64_t v1 = 0;
      int64_t v2 = 0;
      bool operator==(const Avail& o) const { return kind == o.kind && v1 == o.v1 && v2 == o.v2; }
      bool operator!=(const Avail& o) const { return !(*this == o); }
    };
    using State = std::array<Avail, 32>;
    constexpr Avail kTop{0, 0, 0}, kBot{4, 0, 0};
    auto meetVal = [&](Avail a, Avail b) -> Avail {
      if (a.kind == 0) return b;
      if (b.kind == 0) return a;
      return (a == b) ? a : kBot;
    };
    auto makeState = [&](Avail init) {
      State s;
      s.fill(init);
      return s;
    };

    auto g = buildCFG();
    auto knownIn1c = computeKnownMask(g);
    const size_t n = code.size();
    std::vector<State> availIn(n, makeState(kTop)), availOut(n, makeState(kTop));
    for (size_t i = 0; i < n; ++i) {
      if (i == 0 || !g.reachable[i]) {
        availIn[i] = makeState(kBot);
        if (!g.reachable[i]) availOut[i] = makeState(kBot);
      }
    }

    auto transfer = [&](size_t i, const State& in) -> State {
      const auto& ins = code[i];
      const auto& op = ins.opcode;
      const auto& a = ins.args;
      if (op == "PC_TABLE" || op == "END") return makeState(kBot);
      if (op == "LABEL" || ins.symbolic) return in;
      State out = in;
      // Handle memory stores for X29 spill-slot coherence (never invalidates Const or FrameLd).
      if (op == "ST_IO" && a.size() >= 4 && !a[1].virt && a[1].value == 29) {
        int64_t sOff = a[2].value;
        int64_t sEnd = sOff + (1LL << a[3].value);
        for (unsigned r = 1; r <= 28; ++r) {
          if (out[r].kind == 3) {
            int64_t rOff = int64_t(out[r].v1);
            int64_t rEnd = rOff + (1LL << out[r].v2);
            if (rOff < sEnd && sOff < rEnd) out[r] = kBot;
          }
        }
        if (a[0].virt) {
          unsigned sr = reg(a[0]);
          if (out[sr].kind == 4 || out[sr].kind == 5 || out[sr].kind == 7 || out[sr].kind == 8)
            out[sr] = Avail{3, uint64_t(sOff), a[3].value};
        }
      } else if (op == "ST" || op == "ST_IO" || op == "ST_DEV" || op == "STI_IO_B32") {
        for (unsigned r = 1; r <= 28; ++r)
          if (out[r].kind == 3 && !isDirectSpillOff(int64_t(out[r].v1), spillBase)) out[r] = kBot;
      }

      Effects e = effects(op);
      State prev = out;
      for (unsigned j = 0; j < a.size(); ++j)
        if ((e.defs & (1u << j)) || (j == 0 && isRMW(op))) {
          unsigned wr = reg(a[j]);
          out[wr] = kBot;
          if (wr == 29) {
            for (unsigned r = 1; r <= 28; ++r)
              if (out[r].kind == 3 || out[r].kind == 6) out[r] = kBot;
          }
          for (unsigned r = 1; r <= 28; ++r)
            if ((out[r].kind == 7 || out[r].kind == 8) && out[r].v1 == wr) out[r] = kBot;
        }
      if (g.inCall[i] || op == "VF" || a.empty() || !a[0].virt) return out;

      unsigned dst = reg(a[0]);
      if (op == "MOVI" && a.size() == 2 && !a[1].virt) {
        out[dst] = Avail{1, uint64_t(a[1].value) & 0xffffULL, 0};
      } else if (op == "MOVK" && a.size() == 3 && !a[1].virt && !a[2].virt &&
                 prev[dst].kind == 1 && a[2].value >= 0 && a[2].value <= 3) {
        unsigned sh = 16u * unsigned(a[2].value);
        uint64_t nv = (prev[dst].v1 & ~(0xffffULL << sh)) |
                      ((uint64_t(a[1].value) & 0xffffULL) << sh);
        out[dst] = Avail{1, nv, 0};
      } else if (op == "ADDI" && a.size() == 3 && !a[1].virt && a[1].value == 29 && !a[2].virt) {
        out[dst] = Avail{6, uint64_t(a[2].value), 0};
      } else if (op == "ADDI" && a.size() == 3 && a[1].virt && !a[2].virt) {
        unsigned src = reg(a[1]);
        if (a[2].value == 0) {
          out[dst] = prev[src];
        } else if (prev[src].kind == 1) {
          out[dst] = Avail{1, prev[src].v1 + uint64_t(a[2].value), 0};
        } else if (prev[src].kind == 6) {
          out[dst] = Avail{6, prev[src].v1 + uint64_t(a[2].value), 0};
        }
      } else if (op == "SUBI" && a.size() == 3 && a[1].virt && !a[2].virt) {
        unsigned src = reg(a[1]);
        if (a[2].value == 0) {
          out[dst] = prev[src];
        } else if (prev[src].kind == 1) {
          out[dst] = Avail{1, prev[src].v1 - uint64_t(a[2].value), 0};
        }
      } else if (op == "SHLI" && a.size() >= 2 && !a[1].virt &&
                 (a.size() == 2 || a[2].value == 3) &&
                 prev[dst].kind == 1 && a[1].value >= 0 && a[1].value < 64) {
        out[dst] = Avail{1, prev[dst].v1 << unsigned(a[1].value), 0};
      } else if (op == "SHRI" && a.size() == 3 && !a[1].virt && a[2].value == 1 &&
                 prev[dst].kind == 1 && a[1].value >= 0 && a[1].value < 64) {
        out[dst] = Avail{1, prev[dst].v1 >> unsigned(a[1].value), 0};
      } else if (op == "ZEROEXT" && a.size() == 3 && a[1].virt &&
                 !a[2].virt && a[2].value >= 0 && a[2].value <= 2) {
        unsigned src = reg(a[1]);
        if (prev[src].kind == 1) {
          uint64_t m = (uint64_t{1} << (8u << a[2].value)) - 1;
          out[dst] = Avail{1, prev[src].v1 & m, 0};
        } else if (src >= 1 && src <= 28) {
          out[dst] = Avail{8, uint64_t(src), a[2].value};
        }
      } else if (op == "SIGNEXT" && a.size() == 3 && a[1].virt && !a[2].virt && a[2].value == 2) {
        unsigned src = reg(a[1]);
        if (src >= 1 && src <= 28) {
          out[dst] = Avail{7, uint64_t(src), 2};
        }
      } else if (op == "LD_IO" && a.size() == 4 && !a[1].virt) {
        if (ins.frameArgument && a[1].value == 0) {
          out[dst] = Avail{2, uint64_t(a[2].value), a[3].value};
        } else if (!ins.frameArgument && a[1].value == 29) {
          out[dst] = Avail{3, uint64_t(a[2].value), a[3].value};
        }
      } else if (op == "MOV_SPR2X" && a.size() == 2 && !a[1].virt &&
                 isImmutableSpr(a[1].value)) {
        out[dst] = Avail{5, uint64_t(a[1].value), 0};
      }
      return out;
    };

    bool changed = true;
    while (changed) {
      changed = false;
      for (size_t i = 0; i < n; ++i) {
        if (!g.reachable[i]) continue;
        State in = (i == 0) ? makeState(kBot) : makeState(kTop);
        if (i != 0) {
          bool anyPred = false;
          for (size_t p : g.preds[i]) {
            if (!g.reachable[p]) continue;
            for (unsigned r = 1; r <= 28; ++r) in[r] = meetVal(in[r], availOut[p][r]);
            anyPred = true;
          }
          if (!anyPred) in = makeState(kBot);
        }
        State out = transfer(i, in);
        if (in != availIn[i] || out != availOut[i]) {
          availIn[i] = in;
          availOut[i] = out;
          changed = true;
        }
      }
    }

    auto findReg = [&](const State& st, Avail target, unsigned skip) -> unsigned {
      for (unsigned k = 1; k <= 28; ++k)
        if (k != skip && st[k] == target && physToVirt[k] >= 0) return k;
      return 0;
    };

    std::vector<bool> skipChain(n, false);
    std::vector<Instruction> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      if (skipChain[i]) continue;
      auto& ins = code[i];
      const auto& op = ins.opcode;
      const auto& a = ins.args;
      if (!g.reachable[i] || g.inCall[i] || op == "VF") {
        out.push_back(std::move(ins));
        continue;
      }
      // 1. Redundant MOVI / MOVI+MOVK* constant chain elimination / reuse
      //    (supports both contiguous and scheduled/interleaved MOVI+MOVK chains in same BB)
      if (op == "MOVI" && a.size() == 2 && a[0].virt && !a[1].virt) {
        unsigned dst = reg(a[0]);
        uint64_t val = uint64_t(a[1].value) & 0xffffULL;
        std::vector<size_t> chain{i};
        for (size_t j = i + 1; j < n; ++j) {
          if (skipChain[j] || g.inCall[j]) break;
          const auto& cj = code[j];
          const auto& cop = cj.opcode;
          if (cj.symbolic || cop == "LABEL" || cop == "END" ||
              cop == "PC_TABLE" || cop == "VF" || cop.rfind("JUMP", 0) == 0)
            break;
          if (cop == "MOVK" && cj.args.size() == 3 && cj.args[0].virt &&
              !cj.args[1].virt && !cj.args[2].virt &&
              reg(cj.args[0]) == dst &&
              cj.args[2].value >= 0 && cj.args[2].value <= 3) {
            unsigned sh = 16u * unsigned(cj.args[2].value);
            val = (val & ~(0xffffULL << sh)) |
                  ((uint64_t(cj.args[1].value) & 0xffffULL) << sh);
            chain.push_back(j);
            continue;
          }
          Effects ej = effects(cop);
          bool touchesDst = false;
          for (unsigned u = 0; u < cj.args.size(); ++u) {
            if ((ej.regs & (1u << u)) && reg(cj.args[u]) == dst) {
              touchesDst = true;
              break;
            }
          }
          if (touchesDst) break;
        }
        auto markChain = [&]() {
          for (size_t idx : chain) skipChain[idx] = true;
          if (chain.size() >= 2 && chain.back() != i + chain.size() - 1) {
            for (size_t m = i + 1; m <= chain.back(); ++m)
              availIn[m][dst] = kBot;
          }
        };
        Avail target{1, val, 0};
        if (availIn[i][dst] == target) {
          markChain();
          continue;
        }
        if (chain.size() >= 2) {
          unsigned k = findReg(availIn[i], target, dst);
          if (k != 0) {
            Instruction mv = std::move(ins);
            mv.opcode = "ADDI";
            mv.args = {mv.args[0], Operand::reg(physToVirt[k]), Operand(0)};
            out.push_back(std::move(mv));
            markChain();
            continue;
          }
          if (optConstReuse) {
            const size_t chainLen = chain.size();
            // Helper: check if (a ^ b) differs in exactly one 16-bit halfword.
            auto singleDiffHW = [](uint64_t a, uint64_t b) -> int {
              uint64_t diff = a ^ b;
              int hw = -1;
              for (int h = 0; h < 4; ++h) {
                if ((diff >> (16 * h)) & 0xffffULL) {
                  if (hw >= 0) return -1;
                  hw = h;
                }
              }
              return hw;
            };
            // 1. Try 1-instruction delta reuse (ADDI / SUBI / in-place MOVK) for chainLen >= 2.
            bool replaced = false;
            for (unsigned rk = 1; rk <= 28; ++rk) {
              if (availIn[i][rk].kind != 1 || physToVirt[rk] < 0) continue;
              uint64_t vk = availIn[i][rk].v1;
              if (val > vk && (val - vk) <= 4095ULL) {
                Instruction delta = std::move(ins);
                delta.opcode = "ADDI";
                delta.args = {delta.args[0], Operand::reg(physToVirt[rk]), int64_t(val - vk)};
                out.push_back(std::move(delta));
                markChain();
                replaced = true;
                break;
              }
              if (vk > val && (vk - val) <= 4095ULL) {
                Instruction delta = std::move(ins);
                delta.opcode = "SUBI";
                delta.args = {delta.args[0], Operand::reg(physToVirt[rk]), int64_t(vk - val)};
                out.push_back(std::move(delta));
                markChain();
                replaced = true;
                break;
              }
              if (rk == dst) {
                int hw = singleDiffHW(val, vk);
                if (hw >= 0) {
                  Instruction patch = std::move(ins);
                  patch.opcode = "MOVK";
                  patch.args = {patch.args[0], int64_t((val >> (16 * hw)) & 0xffffULL), int64_t(hw)};
                  out.push_back(std::move(patch));
                  markChain();
                  replaced = true;
                  break;
                }
              }
            }
            if (replaced) continue;
            // 2. Try 2-instruction cross-reg 1-halfword MOVK delta reuse for chainLen >= 3.
            if (chainLen >= 3) {
              for (unsigned rk = 1; rk <= 28; ++rk) {
                if (rk == dst || availIn[i][rk].kind != 1 || physToVirt[rk] < 0) continue;
                int hw = singleDiffHW(val, availIn[i][rk].v1);
                if (hw >= 0) {
                  Operand dstOp = ins.args[0];
                  unsigned grp = ins.group;
                  out.push_back({"ADDI", {dstOp, Operand::reg(physToVirt[rk]), Operand(0)}, grp});
                  out.push_back({"MOVK", {dstOp, int64_t((val >> (16 * hw)) & 0xffffULL), int64_t(hw)}, grp});
                  markChain();
                  replaced = true;
                  break;
                }
              }
              if (replaced) continue;
            }
          }
        }
      }
      // 2. Redundant frame-argument or X29 spill-slot LD_IO elimination / forwarding
      if (op == "LD_IO" && a.size() == 4 && a[0].virt && !a[1].virt &&
          ((ins.frameArgument && a[1].value == 0) || (!ins.frameArgument && a[1].value == 29))) {
        Avail target{ins.frameArgument ? uint8_t(2) : uint8_t(3), uint64_t(a[2].value), a[3].value};
        unsigned dst = reg(a[0]);
        if (availIn[i][dst] == target) continue;
        unsigned k = findReg(availIn[i], target, dst);
        if (k != 0) {
          ins.opcode = "ADDI";
          ins.frameArgument = false;
          ins.args = {a[0], Operand::reg(physToVirt[k]), Operand(0)};
          out.push_back(std::move(ins));
          continue;
        }
      }
      // 2b. Redundant immutable SPR read (BLOCKID/PARA_BASE/COREID/SYS_VA_BASE/SUBBLOCKID)
      if (op == "MOV_SPR2X" && a.size() == 2 && a[0].virt && !a[1].virt &&
          isImmutableSpr(a[1].value)) {
        Avail target{5, uint64_t(a[1].value), 0};
        unsigned dst = reg(a[0]);
        if (availIn[i][dst] == target) continue;
        unsigned k = findReg(availIn[i], target, dst);
        if (k != 0) {
          ins.opcode = "ADDI";
          ins.args = {a[0], Operand::reg(physToVirt[k]), Operand(0)};
          out.push_back(std::move(ins));
          continue;
        }
      }
      // 2b2. Redundant X29 + imm stack-address materialization
      if (op == "ADDI" && a.size() == 3 && a[0].virt && !a[1].virt &&
          a[1].value == 29 && !a[2].virt) {
        Avail target{6, uint64_t(a[2].value), 0};
        unsigned dst = reg(a[0]);
        if (availIn[i][dst] == target) continue;
        unsigned k = findReg(availIn[i], target, dst);
        if (k != 0) {
          ins.args = {a[0], Operand::reg(physToVirt[k]), Operand(0)};
          out.push_back(std::move(ins));
          continue;
        }
      }
      // 2c. Redundant X29 spill-slot ST_IO elimination (slot already holds exact reg value)
      if (op == "ST_IO" && a.size() == 4 && a[0].virt && !a[1].virt && a[1].value == 29) {
        Avail target{3, uint64_t(a[2].value), a[3].value};
        if (availIn[i][reg(a[0])] == target) continue;
      }
      // 2d. Redundant SIGNEXT.s32 / ZEROEXT elimination & CSE across CFG
      if (op == "SIGNEXT" && a.size() == 3 && a[0].virt && a[1].virt &&
          !a[2].virt && a[2].value == 2) {
        unsigned dst = reg(a[0]), src = reg(a[1]);
        Avail target{7, uint64_t(src), 2};
        if (availIn[i][dst] == target) continue;
        if (dst == src && availIn[i][src].kind == 7 && availIn[i][src].v2 == 2) continue;
        unsigned k = findReg(availIn[i], target, dst);
        if (k != 0) {
          ins.opcode = "ADDI";
          ins.args = {a[0], Operand::reg(physToVirt[k]), Operand(0)};
          out.push_back(std::move(ins));
          continue;
        }
      }
      if (op == "ZEROEXT" && a.size() == 3 && a[0].virt && a[1].virt &&
          !a[2].virt && a[2].value >= 0 && a[2].value <= 2) {
        unsigned dst = reg(a[0]), src = reg(a[1]);
        Avail target{8, uint64_t(src), a[2].value};
        if (availIn[i][dst] == target) continue;
        if (dst == src && availIn[i][src].kind == 8 && availIn[i][src].v2 == a[2].value) continue;
        unsigned k = findReg(availIn[i], target, dst);
        if (k != 0) {
          ins.opcode = "ADDI";
          ins.args = {a[0], Operand::reg(physToVirt[k]), Operand(0)};
          out.push_back(std::move(ins));
          continue;
        }
      }
      // 3. Algebraic constant folding & immediate strength reduction with known constants
      if (pure(ins)) {
        const auto& st = availIn[i];
        auto isZero = [&](unsigned r) { return st[r].kind == 1 && st[r].v1 == 0; };
        if (op == "ADD" && a.size() == 3) {
          unsigned r1 = reg(a[1]), r2 = reg(a[2]);
          if (st[r1].kind == 1 && st[r2].kind == 1 &&
              (st[r1].v1 + st[r2].v1) <= 65535ULL) {
            uint64_t nv = st[r1].v1 + st[r2].v1;
            if (st[reg(a[0])] == Avail{1, nv, 0}) continue;
            ins.opcode = "MOVI";
            ins.args = {a[0], Operand(int64_t(nv))};
          } else if (isZero(r1)) {
            ins.opcode = "ADDI";
            ins.args = {a[0], a[2], Operand(0)};
          } else if (isZero(r2)) {
            ins.opcode = "ADDI";
            ins.args = {a[0], a[1], Operand(0)};
          } else if (st[r2].kind == 1 && st[r2].v1 <= 4095ULL) {
            ins.opcode = "ADDI";
            ins.args = {a[0], a[1], Operand(int64_t(st[r2].v1))};
          } else if (st[r1].kind == 1 && st[r1].v1 <= 4095ULL) {
            ins.opcode = "ADDI";
            ins.args = {a[0], a[2], Operand(int64_t(st[r1].v1))};
          }
        } else if ((op == "OR" || op == "XOR") && a.size() == 3) {
          unsigned r1 = reg(a[1]), r2 = reg(a[2]);
          if (isZero(r1)) {
            ins.opcode = "ADDI";
            ins.args = {a[0], a[2], Operand(0)};
          } else if (isZero(r2)) {
            ins.opcode = "ADDI";
            ins.args = {a[0], a[1], Operand(0)};
          } else if (op == "OR" && st[r2].kind == 1 && st[r2].v1 <= 4095ULL &&
                     (knownIn1c[i][r1] & st[r2].v1) == 0) {
            ins.opcode = "ADDI";
            ins.args = {a[0], a[1], Operand(int64_t(st[r2].v1))};
          } else if (op == "OR" && st[r1].kind == 1 && st[r1].v1 <= 4095ULL &&
                     (knownIn1c[i][r2] & st[r1].v1) == 0) {
            ins.opcode = "ADDI";
            ins.args = {a[0], a[2], Operand(int64_t(st[r1].v1))};
          }
        } else if (op == "SUB" && a.size() == 3) {
          unsigned r2 = reg(a[2]);
          if (isZero(r2)) {
            ins.opcode = "ADDI";
            ins.args = {a[0], a[1], Operand(0)};
          } else if (st[r2].kind == 1 && st[r2].v1 <= 4095ULL) {
            ins.opcode = "SUBI";
            ins.args = {a[0], a[1], Operand(int64_t(st[r2].v1))};
          }
        } else if (op == "MUL" && a.size() == 3) {
          unsigned r1 = reg(a[1]), r2 = reg(a[2]);
          auto tryMulConst = [&](unsigned cReg, Operand otherOp) -> bool {
            if (st[cReg].kind != 1) return false;
            int64_t sv = int64_t(st[cReg].v1);
            if (sv == 0) {
              ins.opcode = "MOVI";
              ins.args = {a[0], Operand(0)};
              return true;
            }
            if (sv == 1) {
              ins.opcode = "ADDI";
              ins.args = {a[0], otherOp, Operand(0)};
              return true;
            }
            if (sv >= -2048 && sv <= 2047) {
              ins.opcode = "MULI";
              ins.args = {a[0], otherOp, Operand(sv)};
              return true;
            }
            return false;
          };
          if (isZero(r1) || isZero(r2)) {
            if (isZero(reg(a[0]))) continue;
            ins.opcode = "MOVI";
            ins.args = {a[0], Operand(0)};
          } else if (!tryMulConst(r2, a[1])) {
            tryMulConst(r1, a[2]);
          }
        } else if (op == "AND" && a.size() == 3) {
          if (isZero(reg(a[1])) || isZero(reg(a[2]))) {
            if (isZero(reg(a[0]))) continue;
            ins.opcode = "MOVI";
            ins.args = {a[0], Operand(0)};
          } else {
            auto tryMask = [&](unsigned mReg, Operand vOp) -> int {
              if (st[mReg].kind != 1) return 0;
              uint64_t m = st[mReg].v1;
              unsigned rv = reg(vOp);
              uint64_t km = knownIn1c[i][rv];
              if ((km & ~m) == 0) {
                if (reg(a[0]) == rv) return -1; // delete no-op AND
                ins.opcode = "ADDI";
                ins.args = {a[0], vOp, Operand(0)};
                return 1;
              }
              if (m <= 0xffULL && (km & 0xffULL & ~m) == 0) {
                ins.opcode = "ZEROEXT";
                ins.args = {a[0], vOp, Operand(0)};
                return 1;
              }
              if (m <= 0xffffULL && (km & 0xffffULL & ~m) == 0) {
                ins.opcode = "ZEROEXT";
                ins.args = {a[0], vOp, Operand(1)};
                return 1;
              }
              if (m <= 0xffffffffULL && (km & 0xffffffffULL & ~m) == 0) {
                ins.opcode = "ZEROEXT";
                ins.args = {a[0], vOp, Operand(2)};
                return 1;
              }
              return 0;
            };
            int res = tryMask(reg(a[2]), a[1]);
            if (res == 0) res = tryMask(reg(a[1]), a[2]);
            if (res < 0) continue;
          }
        } else if (op == "ADDI" && a.size() == 3 && a[2].value != 0 &&
                   st[reg(a[1])].kind == 1) {
          uint64_t nv = st[reg(a[1])].v1 + uint64_t(a[2].value);
          if (nv <= 65535ULL) {
            if (st[reg(a[0])] == Avail{1, nv, 0}) continue;
            ins.opcode = "MOVI";
            ins.args = {a[0], Operand(int64_t(nv))};
          }
        }
      } else if (op == "CMP" && a.size() == 4 && a[0].virt && a[1].virt &&
                 !a[2].virt && !a[3].virt) {
        const auto& st = availIn[i];
        int64_t cond = a[2].value, type = a[3].value;
        if ((type == 0 || (type == 1 && (cond == 0 || cond == 1))) &&
            cond >= 0 && cond <= 5) {
          static constexpr int64_t swapCond[6] = {0, 1, 3, 2, 5, 4};
          unsigned r0 = reg(a[0]), r1 = reg(a[1]);
          auto fits = [&](uint64_t v) -> bool {
            if (type == 0) return int64_t(v) >= -2048 && int64_t(v) <= 2047;
            return v <= 2047ULL;
          };
          if (st[r1].kind == 1 && fits(st[r1].v1)) {
            ins.opcode = "CMPI";
            ins.args = {a[0], Operand(int64_t(st[r1].v1)), Operand(cond)};
          } else if (st[r0].kind == 1 && fits(st[r0].v1)) {
            ins.opcode = "CMPI";
            ins.args = {a[1], Operand(int64_t(st[r0].v1)), Operand(swapCond[cond])};
          }
        }
      } else if ((op == "SHLI" || op == "SHRI") && a.size() >= 2 && a[0].virt && !a[1].virt) {
        if (a[1].value == 0) continue;
        unsigned dst = reg(a[0]);
        if (availIn[i][dst].kind == 1 && a[1].value > 0 && a[1].value < 64) {
          bool validShl = (op == "SHLI" && (a.size() == 2 || a[2].value == 3));
          bool validShr = (op == "SHRI" && a.size() == 3 && a[2].value == 1);
          if (validShl || validShr) {
            uint64_t oldv = availIn[i][dst].v1;
            uint64_t nv = validShl ? (oldv << unsigned(a[1].value)) : (oldv >> unsigned(a[1].value));
            if (nv == oldv) continue;
            if (nv <= 65535ULL) {
              ins.opcode = "MOVI";
              ins.args = {a[0], Operand(int64_t(nv))};
            }
          }
        }
      }
      out.push_back(std::move(ins));
    }
    code.swap(out);
  }

  // --- Sub-pass 2: Local value numbering, known-bits & frame-load CSE ---
  {
    struct Step { unsigned read = 0, write = 0; bool removable = false, noop = false; };
    std::vector<Step> steps(code.size());
    std::vector<bool> erase(code.size());
    using Key = std::pair<std::string, std::vector<std::pair<bool, int64_t>>>;
    std::map<Key, unsigned> numbers;
    unsigned id = 0;
    std::array<uint64_t, 32> mask{};
    std::array<unsigned, 32> low32{}, value{}, age{};
    auto setUnknown = [&](unsigned r) {
      mask[r] = ~uint64_t{0};
      low32[r] = value[r];
    };
    std::array<int, 32> owner{};
    auto clear = [&] {
      numbers.clear();
      owner.fill(-1);
      for (auto& v : value) v = ++id;
      for (unsigned r = 0; r < 32; ++r) setUnknown(r);
    };
    clear();
    bool call = false;
    for (size_t i = 0; i < code.size(); ++i) {
      auto& ins = code[i];
      auto& op = ins.opcode;
      auto& a = ins.args;
      auto& step = steps[i];
      const bool modify = op == "SHLI" || op == "SHRI" || op == "MOVK";
      call |= ins.helper >= 0;
      if (ins.symbolic || op == "LABEL" || op == "END" || op == "PC_TABLE" ||
          op == "SHL" || op == "SHR" || op == "SBITSET0" || op == "SBITSET1" ||
          op == "INSERT" || op == "INSERTI") {
        clear();
        step.read = ~0u;
        continue;
      }
      const auto e = effects(op);
      if (call || op == "VF") {
        for (unsigned j = 0; j < a.size(); ++j) {
          if (!(e.regs & (1u << j))) continue;
          unsigned r = reg(a[j]);
          if (e.defs & (1u << j)) {
            step.write |= 1u << r;
            value[r] = ++id;
            setUnknown(r);
            owner[r] = -1;
            age[r] = i;
          } else {
            step.read |= 1u << r;
            if (j == 0 && isRMW(op)) {
              step.write |= 1u << r;
              value[r] = ++id;
              setUnknown(r);
              owner[r] = -1;
              age[r] = i;
            }
          }
        }
        if (op == "VF") call = false;
        continue;
      }
      bool fixedDef = false;
      for (unsigned j = 0; j < a.size(); ++j)
        if (((e.defs & (1u << j)) || (j == 0 && modify)) &&
            !a[j].virt && a[j].value >= 1 && a[j].value <= 28)
          fixedDef = true;
      if (fixedDef) {
        clear();
        step.read = ~0u;
        continue;
      }
      const bool frameLd = ins.frameArgument && op == "LD_IO" && a.size() == 4 &&
                           a[0].virt && !a[1].virt && a[1].value == 0;
      const bool simple = pure(ins);
      step.removable = simple || frameLd || (modify && a[0].virt);
      Key key{frameLd ? "FRAME_LD" : op, {}};
      unsigned source = 0;
      for (unsigned j = 0; j < a.size(); ++j) {
        if (!(e.regs & (1u << j)) && !a[j].virt) {
          key.second.push_back({false, a[j].value});
          continue;
        }
        auto r = reg(a[j]);
        if (e.defs & (1u << j)) { step.write |= 1u << r; continue; }
        bool readLow = j == 1 && (op == "ZEROEXT" || op == "SIGNEXT") &&
                       a.size() == 3 && a[2].value >= 0 && a[2].value <= 2;
        if (!j && modify) step.write |= 1u << r;
        else if (a[j].virt && owner[r] >= 0 && (!e.defs || simple)) {
          for (unsigned k = 1; k <= 28; ++k)
            if (owner[k] >= 0 && (readLow ? low32[k] == low32[r] : value[k] == value[r]) &&
                age[k] < age[r]) r = k;
          a[j] = Operand::reg(owner[r]);
        }
        step.read |= 1u << r;
        if (j == 1) source = value[r];
        key.second.push_back({true, readLow ? low32[r] : value[r]});
      }
      if (step.removable) {
        unsigned dst = reg(a[0]);
        unsigned v = numbers.try_emplace(key, ++id).first->second;
        auto may = ~uint64_t{0};
        unsigned low = v;
        if (op == "MOVI") {
          may = uint64_t(a[1].value) & 65535;
        } else if (op == "MOVK") {
          auto shift = 16u * unsigned(a[2].value);
          may = (mask[dst] & ~(uint64_t{65535} << shift)) | ((uint64_t(a[1].value) & 65535) << shift);
          if (shift >= 32) low = low32[dst];
        } else if (op == "SHLI" && (a.size() == 2 || a[2].value == 3)) {
          may = mask[dst] << unsigned(a[1].value);
        } else if (op == "SHRI" && a.size() == 3 && a[2].value == 1) {
          may = mask[dst] >> unsigned(a[1].value);
        } else if (op == "ADDI" && !a[2].value) {
          unsigned src = reg(a[1]);
          low = low32[src];
          may = mask[src];
          v = source;
        } else if ((op == "ZEROEXT" || op == "SIGNEXT") && a[2].value >= 0 && a[2].value <= 2) {
          auto src = reg(a[1]);
          auto width = 8u << a[2].value;
          auto full = (uint64_t{1} << width) - 1;
          auto bound = op == "ZEROEXT" ? full : full / 2;
          if (mask[src] <= bound) { v = source; may = mask[src]; low = low32[src]; }
          else if (op == "ZEROEXT") may = mask[src] & full;
          if (width == 32) low = low32[src];
        } else if (op == "AND" || op == "OR" || op == "XOR") {
          auto x = reg(a[1]), y = reg(a[2]);
          may = op == "AND" ? (mask[x] & mask[y]) : (mask[x] | mask[y]);
        }
        low32[dst] = low;
        mask[dst] = may;
        if (v == value[dst]) { step.noop = true; continue; }
        owner[dst] = a[0].value;
        value[dst] = v;
        age[dst] = i;
      } else {
        for (unsigned j = 0; j < a.size(); ++j) if (e.defs & (1u << j)) {
          unsigned dst = reg(a[j]);
          value[dst] = ++id;
          setUnknown(dst);
          if ((op == "LD_IO" || op == "LD") && j == 0 && a.size() >= 4 && !a[3].virt &&
              a[3].value >= 0 && a[3].value <= 2) {
            mask[dst] = (uint64_t{1} << (8u << a[3].value)) - 1;
          }
          owner[dst] = a[j].virt ? int(a[j].value) : -1;
          age[dst] = i;
        }
      }
    }
    unsigned live = ~0u;
    for (size_t i = code.size(); i--;) {
      const auto& step = steps[i];
      if (step.noop || (step.removable && !(live & step.write))) erase[i] = true;
      else live = (live & ~step.write) | step.read;
    }
    std::vector<Instruction> body;
    body.reserve(code.size());
    for (size_t i = 0; i < code.size(); ++i)
      if (!erase[i]) body.push_back(std::move(code[i]));
    code.swap(body);
  }

  // --- Sub-pass 2b: Machine-Level LICM into loop preheaders using dead/free physical regs ---
  {
    const size_t n = code.size();
    if (n >= 6) {
      auto g = buildCFG();
      struct LAccess { uint32_t read = 0, write = 0; bool barrier = false; bool fixedDef = false; };
      std::vector<LAccess> access(n);
      int64_t maxLabelId = 0;
      for (size_t i = 0; i < n; ++i) {
        const auto& ins = code[i];
        const auto& op = ins.opcode;
        const auto& a = ins.args;
        if (op == "LABEL" && !a.empty() && a[0].value > maxLabelId) maxLabelId = a[0].value;
        auto& x = access[i];
        if (ins.symbolic || op == "LABEL" || op == "END" || op == "PC_TABLE") {
          x.barrier = true;
          if (op == "PC_TABLE") x.read = ~0u;
          continue;
        }
        auto e = effects(op);
        for (unsigned j = 0; j < a.size(); ++j) {
          if (!(e.regs & (1u << j))) continue;
          unsigned r = reg(a[j]);
          if (e.defs & (1u << j)) {
            x.write |= 1u << r;
            if (!a[j].virt && r >= 1 && r <= 28) x.fixedDef = true;
          } else {
            x.read |= 1u << r;
            if (j == 0 && isRMW(op)) {
              x.write |= 1u << r;
              if (!a[j].virt && r >= 1 && r <= 28) x.fixedDef = true;
            }
          }
        }
        if (g.inCall[i] || op == "VF") x.barrier = true;
      }

      // Identify natural single-entry loops [hIdx, endIdx).
      std::map<size_t, size_t> loopSpan;
      for (size_t i = 0; i < n; ++i) {
        if (g.branch[i] < i) {
          auto it = loopSpan.find(g.branch[i]);
          if (it == loopSpan.end() || i + 1 > it->second) loopSpan[g.branch[i]] = i + 1;
        }
      }
      struct LoopInfo { size_t hIdx, endIdx; int64_t hdrLabel; };
      std::vector<LoopInfo> loops;
      for (const auto& [hIdx, endIdx] : loopSpan) {
        if (hIdx < 2 || code[hIdx].opcode != "LABEL" || g.inCall[hIdx] || !g.reachable[hIdx]) continue;
        bool valid = true;
        for (size_t i = hIdx; i < endIdx; ++i) {
          if (code[i].opcode == "PC_TABLE") { valid = false; break; }
        }
        if (!valid) continue;
        for (size_t i = 0; i < n; ++i) {
          if (i >= hIdx && i < endIdx) continue;
          size_t br = g.branch[i];
          if (br > hIdx && br < endIdx) { valid = false; break; }
        }
        if (!valid) continue;
        loops.push_back({hIdx, endIdx, code[hIdx].args[0].value});
      }

      if (!loops.empty()) {
        std::sort(loops.begin(), loops.end(), [](const LoopInfo& a, const LoopInfo& b) {
          size_t la = a.endIdx - a.hIdx, lb = b.endIdx - b.hIdx;
          if (la != lb) return la < lb;
          return a.hIdx < b.hIdx;
        });

        // Exact CFG backward liveness.
        std::vector<uint32_t> liveIn(n, 0);
        auto liveAfter = [&](size_t i) {
          uint32_t live = 0;
          if (g.fall[i]) live = (i + 1 < n) ? liveIn[i + 1] : ~0u;
          else if (g.branch[i] == n) live = liveOutMask;
          if (g.branch[i] < n) live |= liveIn[g.branch[i]];
          return live;
        };
        bool lvChanged = true;
        while (lvChanged) {
          lvChanged = false;
          for (size_t i = n; i--;) {
            uint32_t live = (liveAfter(i) & ~access[i].write) | access[i].read;
            if (live != liveIn[i]) { liveIn[i] = live; lvChanged = true; }
          }
        }

        auto isCleanlyForwardable = [&](size_t startIdx, size_t limit, unsigned dstReg) -> bool {
          uint32_t dstBit = 1u << dstReg;
          if (!(liveAfter(startIdx - 1) & dstBit)) return false;
          for (size_t m = startIdx; m < limit; ++m) {
            if (access[m].barrier || access[m].fixedDef) return false;
            const auto& ins = code[m];
            auto e = effects(ins.opcode);
            bool rmw = isRMW(ins.opcode);
            if (access[m].read & dstBit) {
              for (unsigned j = 0; j < ins.args.size(); ++j) {
                if (!(e.regs & (1u << j)) || (e.defs & (1u << j))) continue;
                if (reg(ins.args[j]) == dstReg) {
                  if (!ins.args[j].virt || (rmw && j == 0)) return false;
                }
              }
            }
            if ((access[m].write & dstBit) && !(access[m].read & dstBit)) return true;
            if (!(liveAfter(m) & dstBit)) return true;
          }
          return false;
        };

        struct HoistKey {
          uint8_t kind = 0; // 1=Const, 2=Addi, 3=AddiShli, 4=LdIo
          uint64_t v1 = 0;  // Const value (1), base reg 1..29 (2/3), or base 0/29 (4)
          int64_t v2 = 0;   // ADDI imm (2/3) or LD_IO offset (4)
          int64_t v3 = 0;   // SHLI amount (3) or LD_IO width (4)
          bool operator<(const HoistKey& o) const {
            return std::tie(kind, v1, v2, v3) < std::tie(o.kind, o.v1, o.v2, o.v3);
          }
        };
        struct HoistOcc {
          size_t start = 0, end = 0; // [start, end)
          unsigned chainLen = 1;
          bool forwardable = false;
        };

        std::vector<uint32_t> reserved(n, 0);
        std::vector<bool> replacedIdx(n, false);
        std::map<size_t, std::pair<int64_t, std::vector<Instruction>>> preheaderInserts;
        std::map<size_t, std::pair<size_t, Operand>> replacements; // start -> (end, freeRegVirtOp)
        std::map<int64_t, std::tuple<size_t, size_t, int64_t>> redirectHdr;
        int64_t nextLabel = maxLabelId + 1;

        for (const auto& L : loops) {
          uint32_t loopLiveOrTouched = 0;
          uint32_t loopWritten = 0;
          for (size_t i = L.hIdx; i < L.endIdx; ++i) {
            loopLiveOrTouched |= liveIn[i] | liveAfter(i) | access[i].read | access[i].write | reserved[i];
            loopWritten |= access[i].write;
          }
          std::vector<unsigned> freeRegs;
          for (unsigned r = 1; r <= 28; ++r) {
            if (physToVirt[r] >= 0 && !(loopLiveOrTouched & (1u << r))) freeRegs.push_back(r);
          }
          if (freeRegs.empty()) continue;

          // Summarize memory stores inside the loop so we know which X29 stack/spill
          // slots are provably read-only throughout the loop.
          bool loopHasNonX29Store = false;
          std::vector<std::pair<int64_t, int64_t>> x29Stores;
          for (size_t i = L.hIdx; i < L.endIdx; ++i) {
            const auto& ins = code[i];
            const auto& op = ins.opcode;
            const auto& a = ins.args;
            if (op == "ST_IO" && a.size() >= 4 && !a[1].virt && a[1].value == 29 &&
                !a[2].virt && !a[3].virt && a[3].value >= 0 && a[3].value <= 3) {
              x29Stores.push_back({a[2].value, a[2].value + (1LL << a[3].value)});
            } else if (op == "ST" || op == "ST_IO" || op == "ST_DEV" || op == "STI_IO_B32") {
              loopHasNonX29Store = true;
            }
          }
          auto x29SlotReadOnly = [&](int64_t off, int64_t width) -> bool {
            if (width < 0 || width > 3) return false;
            int64_t endOff = off + (1LL << width);
            for (const auto& [sOff, sEnd] : x29Stores) {
              if (off < sEnd && sOff < endOff) return false;
            }
            bool isSpillSlot = isDirectSpillOff(off, spillBase);
            return isSpillSlot || !loopHasNonX29Store;
          };

          std::map<HoistKey, std::vector<HoistOcc>> candsMap;
          std::map<HoistKey, std::vector<Operand>> shliExtraArgs;
          for (size_t i = L.hIdx; i < L.endIdx; ++i) {
            if (replacedIdx[i] || access[i].barrier || access[i].fixedDef || !g.reachable[i]) continue;
            const auto& ins = code[i];
            const auto& op = ins.opcode;
            const auto& a = ins.args;
            if (op == "LD_IO" && a.size() == 4 && a[0].virt && !a[1].virt &&
                !a[2].virt && !a[3].virt) {
              if (ins.frameArgument && a[1].value == 0 && !(loopWritten & (1u << 0))) {
                candsMap[HoistKey{4, 0, a[2].value, a[3].value}].push_back({i, i + 1, 1, true});
              } else if (!ins.frameArgument && a[1].value == 29 && !(loopWritten & (1u << 29)) &&
                         x29SlotReadOnly(a[2].value, a[3].value)) {
                candsMap[HoistKey{4, 29, a[2].value, a[3].value}].push_back({i, i + 1, 1, true});
              }
            } else if (op == "MOVI" && a.size() == 2 && a[0].virt && !a[1].virt) {
              unsigned dst = reg(a[0]);
              uint64_t val = uint64_t(a[1].value) & 0xffffULL;
              size_t end = i + 1;
              while (end < L.endIdx && !replacedIdx[end] && !access[end].barrier &&
                     code[end].opcode == "MOVK" && code[end].args.size() == 3 &&
                     code[end].args[0].virt && reg(code[end].args[0]) == dst &&
                     !code[end].args[1].virt && !code[end].args[2].virt &&
                     code[end].args[2].value >= 0 && code[end].args[2].value <= 3) {
                unsigned sh = 16u * unsigned(code[end].args[2].value);
                val = (val & ~(0xffffULL << sh)) |
                      ((uint64_t(code[end].args[1].value) & 0xffffULL) << sh);
                ++end;
              }
              unsigned len = unsigned(end - i);
              bool fwd = (len == 1) ? isCleanlyForwardable(end, L.endIdx, dst) : true;
              candsMap[HoistKey{1, val, 0, 0}].push_back({i, end, len, fwd});
              i = end - 1;
            } else if (op == "ADDI" && a.size() == 3 && a[0].virt && !a[2].virt) {
              unsigned dst = reg(a[0]);
              unsigned base = 0;
              bool invBase = false;
              if (!a[1].virt && a[1].value == 29) {
                base = 29;
                invBase = !(loopWritten & (1u << 29));
              } else if (a[1].virt) {
                base = reg(a[1]);
                invBase = (base >= 1 && base <= 28 && physToVirt[base] >= 0 &&
                           !(loopWritten & (1u << base)));
              }
              if (!invBase) continue;
              // Check for immediately following SHLI Xd, #k (2-inst loop-invariant chain).
              if (i + 1 < L.endIdx && !replacedIdx[i + 1] && !access[i + 1].barrier &&
                  code[i + 1].opcode == "SHLI" && code[i + 1].args.size() >= 2 &&
                  code[i + 1].args[0].virt && reg(code[i + 1].args[0]) == dst &&
                  !code[i + 1].args[1].virt &&
                  (code[i + 1].args.size() == 2 || code[i + 1].args[2].value == 3) &&
                  code[i + 1].args[1].value > 0 && code[i + 1].args[1].value < 64) {
                HoistKey k{3, base, a[2].value, code[i + 1].args[1].value};
                candsMap[k].push_back({i, i + 2, 2, true});
                if (!shliExtraArgs.count(k)) shliExtraArgs[k] = code[i + 1].args;
                ++i;
              } else if (a[2].value != 0) {
                bool fwd = isCleanlyForwardable(i + 1, L.endIdx, dst);
                candsMap[HoistKey{2, base, a[2].value, 0}].push_back({i, i + 1, 1, fwd});
              }
            }
          }

          struct RankedCand {
            int score;
            HoistKey key;
          };
          std::vector<RankedCand> ranked;
          for (const auto& [key, occs] : candsMap) {
            int score = 0;
            bool anyProfitable = false;
            for (const auto& o : occs) {
              if (key.kind == 4) {
                score += 5;
                anyProfitable = true;
              } else if (o.chainLen >= 2) {
                score += int(o.chainLen) * 3;
                anyProfitable = true;
              } else if (o.forwardable) {
                score += (key.kind == 2 && key.v1 == 29) ? 3 : 2;
                anyProfitable = true;
              }
            }
            if (!anyProfitable) continue;
            ranked.push_back({score, key});
          }
          if (ranked.empty()) continue;
          std::sort(ranked.begin(), ranked.end(), [](const RankedCand& a, const RankedCand& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.key < b.key;
          });

          size_t freeIdx = 0;
          unsigned ldIoHoisted = 0;
          int64_t preLabel = nextLabel++;
          auto& pEntry = preheaderInserts[L.hIdx];
          pEntry.first = preLabel;
          redirectHdr[L.hdrLabel] = {L.hIdx, L.endIdx, preLabel};
          for (size_t k = 0; k < ranked.size() && freeIdx < freeRegs.size(); ++k) {
            const auto& key = ranked[k].key;
            if (key.kind == 4 && ldIoHoisted >= 4) continue;
            unsigned r = freeRegs[freeIdx++];
            Operand freeOp = Operand::reg(physToVirt[r]);
            if (key.kind == 1) {
              uint64_t val = key.v1;
              pEntry.second.push_back({"MOVI", {freeOp, int64_t(val & 0xffffULL)}, ++fn.group});
              for (int hw = 1; hw <= 3; ++hw) {
                uint64_t part = (val >> (16 * hw)) & 0xffffULL;
                if (part) pEntry.second.push_back({"MOVK", {freeOp, int64_t(part), int64_t(hw)}, ++fn.group});
              }
            } else if (key.kind == 2) {
              Operand srcOp = (key.v1 == 29) ? Operand(29) : Operand::reg(physToVirt[key.v1]);
              pEntry.second.push_back({"ADDI", {freeOp, srcOp, key.v2}, ++fn.group});
            } else if (key.kind == 3) {
              Operand srcOp = (key.v1 == 29) ? Operand(29) : Operand::reg(physToVirt[key.v1]);
              pEntry.second.push_back({"ADDI", {freeOp, srcOp, key.v2}, ++fn.group});
              auto sArgs = shliExtraArgs[key];
              sArgs[0] = freeOp;
              pEntry.second.push_back({"SHLI", std::move(sArgs), ++fn.group});
            } else if (key.kind == 4) {
              Instruction ld{"LD_IO", {freeOp, Operand(int64_t(key.v1)), key.v2, key.v3}, ++fn.group};
              ld.frameArgument = (key.v1 == 0);
              pEntry.second.push_back(std::move(ld));
              ++ldIoHoisted;
            }
            for (const auto& occ : candsMap[key]) {
              if (occ.chainLen == 1 && !occ.forwardable) continue;
              replacements.emplace(occ.start, std::make_pair(occ.end, freeOp));
              for (size_t idx = occ.start; idx < occ.end; ++idx) replacedIdx[idx] = true;
            }
            for (size_t idx = L.hIdx; idx < L.endIdx; ++idx) reserved[idx] |= (1u << r);
          }
        }

        if (!replacements.empty()) {
          std::vector<Instruction> newBody;
          newBody.reserve(n + preheaderInserts.size() * 6);
          for (size_t i = 0; i < n; ++i) {
            auto pit = preheaderInserts.find(i);
            if (pit != preheaderInserts.end()) {
              newBody.push_back({"LABEL", {pit->second.first}, ++fn.group});
              for (auto& hins : pit->second.second) newBody.push_back(std::move(hins));
            }
            auto rit = replacements.find(i);
            if (rit != replacements.end()) {
              Instruction mv{"ADDI", {code[i].args[0], rit->second.second, Operand(0)}, code[i].group};
              newBody.push_back(std::move(mv));
              i = rit->second.first - 1;
              continue;
            }
            Instruction ins = std::move(code[i]);
            if (ins.symbolic && !ins.args.empty()) {
              auto rhit = redirectHdr.find(ins.args[0].value);
              if (rhit != redirectHdr.end()) {
                size_t hIdx = std::get<0>(rhit->second);
                size_t endIdx = std::get<1>(rhit->second);
                if (i < hIdx || i >= endIdx) ins.args[0].value = std::get<2>(rhit->second);
              }
            }
            newBody.push_back(std::move(ins));
          }
          code.swap(newBody);
        }
      }
    }
  }

  // --- Sub-pass 2c: Loop-invariant MOV_X2SPR hoisting & global redundant MOV_X2SPR elimination ---
  {
    auto configSprSlot = [](int64_t spr) -> int {
      switch (spr) {
        case 13:  return 0;  // PADDING
        case 15:  return 1;  // L0_SET_VALUE
        case 65:  return 2;  // QUANT_PRE
        case 70:  return 3;  // MOV_PAD_VAL
        case 90:  return 4;  // ST_ATOMIC_CFG
        case 97:  return 5;  // LOOP3_PARA / ND_PARA
        case 105: return 6;  // LOOP_SIZE_OUTTOUB
        case 112: return 7;  // LOOP_SIZE_UBTOOUT
        case 118: return 8;  // NDDMA PAD_CNT
        case 119: return 9;  // NDDMA PAD_VAL
        case 120: return 10; // NDDMA LOOP0
        case 121: return 11; // NDDMA LOOP1
        case 122: return 12; // NDDMA LOOP2
        case 123: return 13; // NDDMA LOOP3
        case 124: return 14; // NDDMA LOOP4
        case 127: return 15; // MTE2_NZ_PARA
        default:  return -1;
      }
    };
    constexpr size_t kNumConfigSprs = 16;

    // Step 1: Hoist loop-invariant MOV_X2SPR into loop preheaders when the SPR
    // is written unconditionally in the header block (so 0-trip clobber is impossible)
    // and every write to that SPR in the loop uses the exact same invariant register.
    if (code.size() >= 6) {
      auto g = buildCFG();
      const size_t n = code.size();
      int64_t maxLabelId = 0;
      std::vector<uint32_t> writeMask(n, 0);
      for (size_t i = 0; i < n; ++i) {
        const auto& ins = code[i];
        const auto& op = ins.opcode;
        const auto& a = ins.args;
        if (op == "LABEL" && !a.empty() && a[0].value > maxLabelId) maxLabelId = a[0].value;
        if (ins.symbolic || op == "LABEL" || op == "END" || op == "PC_TABLE") continue;
        auto e = effects(op);
        for (unsigned j = 0; j < a.size(); ++j) {
          if ((e.defs & (1u << j)) || (j == 0 && isRMW(op))) {
            writeMask[i] |= 1u << reg(a[j]);
          }
        }
      }

      std::map<size_t, size_t> loopSpan;
      for (size_t i = 0; i < n; ++i) {
        if (g.branch[i] < i) {
          auto it = loopSpan.find(g.branch[i]);
          if (it == loopSpan.end() || i + 1 > it->second) loopSpan[g.branch[i]] = i + 1;
        }
      }
      struct SprLoop { size_t hIdx, endIdx; int64_t hdrLabel; };
      std::vector<SprLoop> loops;
      for (const auto& [hIdx, endIdx] : loopSpan) {
        if (hIdx < 2 || code[hIdx].opcode != "LABEL" || g.inCall[hIdx] || !g.reachable[hIdx]) continue;
        bool valid = true;
        for (size_t i = hIdx; i < endIdx; ++i) {
          if (code[i].opcode == "PC_TABLE" || code[i].opcode == "VF" || g.inCall[i]) {
            valid = false;
            break;
          }
        }
        if (!valid) continue;
        for (size_t i = 0; i < n; ++i) {
          if (i >= hIdx && i < endIdx) continue;
          size_t br = g.branch[i];
          if (br > hIdx && br < endIdx) { valid = false; break; }
        }
        if (!valid) continue;
        loops.push_back({hIdx, endIdx, code[hIdx].args[0].value});
      }

      std::map<size_t, std::pair<int64_t, std::vector<Instruction>>> preInserts;
      std::map<int64_t, std::tuple<size_t, size_t, int64_t>> redirectHdr;
      std::vector<bool> eraseIdx(n, false);
      int64_t nextLabel = maxLabelId + 1;

      for (const auto& L : loops) {
        uint32_t loopWritten = 0;
        for (size_t i = L.hIdx; i < L.endIdx; ++i) loopWritten |= writeMask[i];

        // Find end of loop header block (before first branch/end/label after hIdx).
        size_t hdrEnd = L.endIdx;
        for (size_t i = L.hIdx + 1; i < L.endIdx; ++i) {
          if (code[i].symbolic || code[i].opcode == "END" || code[i].opcode == "LABEL") {
            hdrEnd = i;
            break;
          }
        }

        // For each whitelisted SPR: track consistent source reg & whether seen in header.
        std::array<int, kNumConfigSprs> sprReg{};
        sprReg.fill(-1); // -1=unseen, 1..28=unique phys reg, -2=conflict
        std::array<bool, kNumConfigSprs> inHeader{};
        std::array<int64_t, kNumConfigSprs> sprId{};
        std::array<std::vector<size_t>, kNumConfigSprs> sites;

        for (size_t i = L.hIdx; i < L.endIdx; ++i) {
          if (eraseIdx[i]) continue;
          const auto& ins = code[i];
          if (ins.opcode != "MOV_X2SPR" || ins.args.size() != 2 || ins.args[0].virt) continue;
          int slot = configSprSlot(ins.args[0].value);
          if (slot < 0) continue;
          sprId[slot] = ins.args[0].value;
          if (!ins.args[1].virt) {
            sprReg[slot] = -2;
            continue;
          }
          unsigned r = reg(ins.args[1]);
          if (r < 1 || r > 28 || (loopWritten & (1u << r)) || physToVirt[r] < 0) {
            sprReg[slot] = -2;
            continue;
          }
          if (sprReg[slot] == -1) sprReg[slot] = int(r);
          else if (sprReg[slot] != int(r)) sprReg[slot] = -2;
          if (i < hdrEnd) inHeader[slot] = true;
          sites[slot].push_back(i);
        }

        std::vector<Instruction> toHoist;
        for (size_t s = 0; s < kNumConfigSprs; ++s) {
          if (sprReg[s] >= 1 && inHeader[s] && !sites[s].empty()) {
            toHoist.push_back({"MOV_X2SPR", {Operand(sprId[s]), Operand::reg(physToVirt[sprReg[s]])}, ++fn.group});
            for (size_t idx : sites[s]) eraseIdx[idx] = true;
          }
        }
        if (!toHoist.empty()) {
          int64_t preLabel = nextLabel++;
          auto& pEntry = preInserts[L.hIdx];
          pEntry.first = preLabel;
          for (auto& hins : toHoist) pEntry.second.push_back(std::move(hins));
          redirectHdr[L.hdrLabel] = {L.hIdx, L.endIdx, preLabel};
        }
      }

      if (!preInserts.empty()) {
        std::vector<Instruction> newBody;
        newBody.reserve(n + preInserts.size() * 4);
        for (size_t i = 0; i < n; ++i) {
          auto pit = preInserts.find(i);
          if (pit != preInserts.end()) {
            newBody.push_back({"LABEL", {pit->second.first}, ++fn.group});
            for (auto& hins : pit->second.second) newBody.push_back(std::move(hins));
          }
          if (eraseIdx[i]) continue;
          Instruction ins = std::move(code[i]);
          if (ins.symbolic && !ins.args.empty()) {
            auto rhit = redirectHdr.find(ins.args[0].value);
            if (rhit != redirectHdr.end()) {
              size_t hIdx = std::get<0>(rhit->second);
              size_t endIdx = std::get<1>(rhit->second);
              if (i < hIdx || i >= endIdx) ins.args[0].value = std::get<2>(rhit->second);
            }
          }
          newBody.push_back(std::move(ins));
        }
        code.swap(newBody);
      }
    }

    // Step 2: Global CFG forward redundant MOV_X2SPR elimination (tracks both
    // physical register identity and constant values from MOVI/MOVK chains).
    {
      auto g = buildCFG();
      const size_t n = code.size();
      struct SprVal {
        uint8_t kind = 0; // 0=Top, 1=Reg, 2=Const, 3=Bottom
        uint64_t val = 0; // phys reg (kind 1) or 64-bit const (kind 2)
        bool operator==(const SprVal& o) const { return kind == o.kind && val == o.val; }
        bool operator!=(const SprVal& o) const { return !(*this == o); }
      };
      constexpr SprVal kTop{0, 0}, kBot{3, 0};
      struct FullSprState {
        std::array<SprVal, kNumConfigSprs> spr{};
        std::array<SprVal, 32> regConst{}; // 0=Top, 2=Const, 3=Bottom
        bool operator==(const FullSprState& o) const { return spr == o.spr && regConst == o.regConst; }
        bool operator!=(const FullSprState& o) const { return !(*this == o); }
      };
      auto makeFull = [&](SprVal v) {
        FullSprState st;
        st.spr.fill(v);
        st.regConst.fill(v);
        return st;
      };
      auto meetSV = [&](SprVal a, SprVal b) -> SprVal {
        if (a.kind == 0) return b;
        if (b.kind == 0) return a;
        return (a == b) ? a : kBot;
      };
      FullSprState topS = makeFull(kTop), botS = makeFull(kBot);
      std::vector<FullSprState> sprIn(n, topS), sprOut(n, topS);
      for (size_t i = 0; i < n; ++i) {
        if (i == 0 || !g.reachable[i]) {
          sprIn[i] = botS;
          if (!g.reachable[i]) sprOut[i] = botS;
        }
      }
      auto transferS = [&](size_t i, const FullSprState& in) -> FullSprState {
        const auto& ins = code[i];
        const auto& op = ins.opcode;
        const auto& a = ins.args;
        if (op == "PC_TABLE" || op == "END" || op == "VF" || g.inCall[i]) return botS;
        if (op == "LABEL" || ins.symbolic) return in;
        FullSprState out = in;
        Effects e = effects(op);
        for (unsigned j = 0; j < a.size(); ++j) {
          if ((e.defs & (1u << j)) || (j == 0 && isRMW(op))) {
            unsigned wr = reg(a[j]);
            out.regConst[wr] = kBot;
            for (size_t s = 0; s < kNumConfigSprs; ++s)
              if (out.spr[s].kind == 1 && out.spr[s].val == wr) out.spr[s] = kBot;
          }
        }
        if (!a.empty() && a[0].virt) {
          unsigned dst = reg(a[0]);
          if (op == "MOVI" && a.size() == 2 && !a[1].virt) {
            out.regConst[dst] = SprVal{2, uint64_t(a[1].value) & 0xffffULL};
          } else if (op == "MOVK" && a.size() == 3 && !a[1].virt && !a[2].virt &&
                     in.regConst[dst].kind == 2 && a[2].value >= 0 && a[2].value <= 3) {
            unsigned sh = 16u * unsigned(a[2].value);
            uint64_t nv = (in.regConst[dst].val & ~(0xffffULL << sh)) |
                          ((uint64_t(a[1].value) & 0xffffULL) << sh);
            out.regConst[dst] = SprVal{2, nv};
          } else if (op == "ADDI" && a.size() == 3 && a[1].virt && !a[2].virt && a[2].value == 0) {
            out.regConst[dst] = in.regConst[reg(a[1])];
          }
        }
        if (op == "MOV_X2SPR" && a.size() == 2 && !a[0].virt) {
          int slot = configSprSlot(a[0].value);
          if (slot >= 0) {
            if (a[1].virt) {
              unsigned r = reg(a[1]);
              if (r >= 1 && r <= 28) {
                if (in.regConst[r].kind == 2) out.spr[slot] = in.regConst[r];
                else out.spr[slot] = SprVal{1, r};
              } else {
                out.spr[slot] = kBot;
              }
            } else {
              out.spr[slot] = kBot;
            }
          }
        }
        return out;
      };
      bool dfChanged = true;
      while (dfChanged) {
        dfChanged = false;
        for (size_t i = 0; i < n; ++i) {
          if (!g.reachable[i]) continue;
          FullSprState in = (i == 0) ? botS : topS;
          if (i != 0) {
            bool anyPred = false;
            for (size_t p : g.preds[i]) {
              if (!g.reachable[p]) continue;
              for (size_t s = 0; s < kNumConfigSprs; ++s)
                in.spr[s] = meetSV(in.spr[s], sprOut[p].spr[s]);
              for (unsigned r = 1; r <= 28; ++r)
                in.regConst[r] = meetSV(in.regConst[r], sprOut[p].regConst[r]);
              anyPred = true;
            }
            if (!anyPred) in = botS;
          }
          FullSprState out = transferS(i, in);
          if (in != sprIn[i] || out != sprOut[i]) {
            sprIn[i] = in;
            sprOut[i] = out;
            dfChanged = true;
          }
        }
      }
      std::vector<Instruction> out;
      out.reserve(n);
      for (size_t i = 0; i < n; ++i) {
        auto& ins = code[i];
        if (g.reachable[i] && !g.inCall[i] && ins.opcode == "MOV_X2SPR" &&
            ins.args.size() == 2 && !ins.args[0].virt && ins.args[1].virt) {
          int slot = configSprSlot(ins.args[0].value);
          unsigned r = reg(ins.args[1]);
          if (slot >= 0 && r >= 1 && r <= 28) {
            const auto& curSpr = sprIn[i].spr[slot];
            const auto& curReg = sprIn[i].regConst[r];
            bool sameReg = (curSpr.kind == 1 && curSpr.val == r);
            bool sameConst = (curSpr.kind == 2 && curReg.kind == 2 && curSpr.val == curReg.val);
            if (sameReg || sameConst) continue;
          }
        }
        out.push_back(std::move(ins));
      }
      code.swap(out);
    }
  }

  // --- Sub-pass 2d: Indexed LD/ST formation (ADD tmp, base, idx; LD_IO/ST_IO [tmp], #0 -> LD/ST [base], idx)
  //     and post-RA INSERT folding (SHRI#32+SHLI#32+OR -> INSERT, SHLI+OR -> INSERT) ---
  {
    auto g = buildCFG();
    auto knownIn2d = computeKnownMask(g);
    const size_t n = code.size();
    struct AddInfo {
      bool valid = false;
      bool scaled = false;
      unsigned shift = 0;
      Operand baseOp{0}, idxOp{0};
      unsigned baseReg = 0, idxReg = 0;
    };
    struct AddiInfo {
      bool valid = false;
      Operand baseOp{0};
      unsigned baseReg = 0;
      int64_t imm = 0;
    };
    struct ShliInfo {
      bool valid = false;
      Operand srcOp{0};
      unsigned srcReg = 0;
      unsigned pos = 0;
      size_t defIdx = 0;
    };
    std::array<AddInfo, 32> addMap{};
    std::array<AddiInfo, 32> addiMap{};
    std::array<ShliInfo, 32> shliMap{};
    std::vector<bool> erase2d(n, false);
    bool anyErase2d = false;
    auto clearAll = [&]() {
      for (auto& e : addMap) e.valid = false;
      for (auto& e : addiMap) e.valid = false;
      for (auto& e : shliMap) e.valid = false;
    };
    auto killReg = [&](unsigned w) {
      if (w >= 32) return;
      addMap[w].valid = false;
      addiMap[w].valid = false;
      shliMap[w].valid = false;
      for (unsigned r = 0; r < 32; ++r) {
        if (addMap[r].valid && (addMap[r].baseReg == w || addMap[r].idxReg == w))
          addMap[r].valid = false;
        if (addiMap[r].valid && addiMap[r].baseReg == w)
          addiMap[r].valid = false;
        if (shliMap[r].valid && shliMap[r].srcReg == w)
          shliMap[r].valid = false;
      }
    };
    for (size_t i = 0; i < n; ++i) {
      auto& ins = code[i];
      const auto& op = ins.opcode;
      auto& a = ins.args;
      if (g.inCall[i] || ins.symbolic || op == "LABEL" || op == "END" ||
          op == "PC_TABLE" || op == "VF") {
        clearAll();
        continue;
      }
      // 0. Fold ADDI tmp, base, #imm; LD_IO/ST_IO [tmp], #off -> LD_IO/ST_IO [base], #(off + imm)
      if ((op == "LD_IO" || op == "ST_IO") && !ins.frameArgument &&
          a.size() >= 4 && a[1].virt && !a[2].virt && !a[3].virt &&
          (a.size() < 5 || (!a[4].virt && a[4].value == 0))) {
        unsigned addrR = reg(a[1]);
        if (addrR < 32 && addiMap[addrR].valid) {
          int64_t newOff = a[2].value + addiMap[addrR].imm;
          if (newOff >= -2048 && newOff <= 2047) {
            a[1] = addiMap[addrR].baseOp;
            a[2] = Operand(newOff);
          }
        }
      }
      // 1. Fold LD_IO/ST_IO [tmp], #0 -> LD/ST [base], idx
      //    Note: A5 LD/ST scales the index register by (1 << btype) bytes:
      //    - btype == 0 (b8):  unscaled byte offset -> use ADD's idx directly.
      //    - btype in {1,2,3}: scaled by 2/4/8 -> only fold when ADD's operand
      //      was shifted left by exactly btype from a still-live unshifted register.
      if ((op == "LD_IO" || op == "ST_IO") && !ins.frameArgument &&
          a.size() >= 4 && a[1].virt && !a[2].virt && a[2].value == 0 && !a[3].virt &&
          (a.size() < 5 || (!a[4].virt && a[4].value == 0))) {
        unsigned addrR = reg(a[1]);
        int64_t btype = a[3].value;
        if (addrR < 32 && addMap[addrR].valid) {
          const auto& ai = addMap[addrR];
          bool canFold = false;
          Operand ldBase{0}, ldIdx{0};
          if (ai.scaled) {
            if (btype >= 1 && btype <= 3 && ai.shift == unsigned(btype)) {
              canFold = true;
              ldBase = ai.baseOp;
              ldIdx = ai.idxOp;
            }
          } else if (btype == 0) {
            canFold = true;
            ldBase = ai.baseOp;
            ldIdx = ai.idxOp;
          } else if (btype >= 1 && btype <= 3) {
            if (ai.idxReg < 32 && shliMap[ai.idxReg].valid &&
                shliMap[ai.idxReg].pos == unsigned(btype)) {
              canFold = true;
              ldBase = ai.baseOp;
              ldIdx = shliMap[ai.idxReg].srcOp;
            } else if (ai.baseReg < 32 && shliMap[ai.baseReg].valid &&
                       shliMap[ai.baseReg].pos == unsigned(btype)) {
              canFold = true;
              ldBase = ai.idxOp;
              ldIdx = shliMap[ai.baseReg].srcOp;
            }
          }
          if (canFold) {
            ins.opcode = (op == "LD_IO") ? "LD" : "ST";
            ins.frameArgument = false;
            std::vector<Operand> na;
            na.reserve(a.size());
            na.push_back(a[0]);
            na.push_back(ldBase);
            na.push_back(ldIdx);
            na.push_back(a[3]);
            if (a.size() >= 5) na.push_back(a[4]);
            if (op == "LD_IO" && a.size() >= 6) na.push_back(a[5]);
            a = std::move(na);
          }
        }
      }
      // 2. Fold SHRI #32; SHLI #32; OR dst, tmp, lo -> INSERT dst, lo, #0, #31
      if (i >= 2 && op == "OR" && a.size() == 3 && a[0].virt && a[1].virt && a[2].virt &&
          !erase2d[i - 1] && !erase2d[i - 2]) {
        const auto& s1 = code[i - 2];
        const auto& s2 = code[i - 1];
        if (!g.inCall[i - 1] && !g.inCall[i - 2] &&
            s1.opcode == "SHRI" && s1.args.size() == 3 && s1.args[0].virt &&
            !s1.args[1].virt && s1.args[1].value == 32 && !s1.args[2].virt && s1.args[2].value == 1 &&
            s2.opcode == "SHLI" && s2.args.size() >= 2 && s2.args[0].virt &&
            !s2.args[1].virt && s2.args[1].value == 32 && (s2.args.size() == 2 || s2.args[2].value == 3) &&
            reg(s1.args[0]) == reg(s2.args[0])) {
          unsigned tmpR = reg(s1.args[0]);
          unsigned dstR = reg(a[0]), r1 = reg(a[1]), r2 = reg(a[2]);
          if (dstR == tmpR && ((r1 == tmpR && r2 != tmpR) || (r2 == tmpR && r1 != tmpR))) {
            Operand loOp = (r1 == tmpR) ? a[2] : a[1];
            unsigned loR = reg(loOp);
            if ((knownIn2d[i][loR] >> 32) == 0) {
              erase2d[i - 2] = true;
              erase2d[i - 1] = true;
              anyErase2d = true;
              ins.opcode = "INSERT";
              ins.args = {a[0], loOp, Operand(0), Operand(31)};
            }
          }
        }
      }
      // 3. Fold SHLI tmp, #pos; OR base, base, tmp -> INSERT base, src, #pos, #(w-1)
      if (op == "OR" && a.size() == 3 && a[0].virt && a[1].virt && a[2].virt) {
        unsigned dstR = reg(a[0]), r1 = reg(a[1]), r2 = reg(a[2]);
        auto tryFoldOr = [&](unsigned baseR, unsigned tmpR) -> bool {
          if (dstR != baseR || baseR == tmpR || !shliMap[tmpR].valid) return false;
          const auto& si = shliMap[tmpR];
          unsigned pos = si.pos;
          if (pos < 1 || pos >= 64) return false;
          unsigned w = unsigned(std::min<unsigned>(32, 64 - pos));
          uint64_t lowM = (w >= 64) ? ~uint64_t{0} : ((uint64_t{1} << w) - 1);
          uint64_t fm = lowM << pos;
          if ((knownIn2d[i][baseR] & fm) != 0) return false;
          if (pos + w < 64 && (knownIn2d[si.defIdx][si.srcReg] & ~lowM) != 0) return false;
          ins.opcode = "INSERT";
          ins.args = {a[0], si.srcOp, Operand(int64_t(pos)), Operand(int64_t(w - 1))};
          return true;
        };
        if (!tryFoldOr(r1, r2)) tryFoldOr(r2, r1);
      }

      // Record SHLI from preceding ADDI copy (or self) before updating kills.
      // Check if this instruction is ADDI tmp, src, #0 -> record in shliMap? No, track SHLI directly!
      bool isAdd = (op == "ADD" && a.size() == 3 && a[0].virt && a[1].virt && a[2].virt);
      bool isAddi = (op == "ADDI" && a.size() == 3 && a[0].virt && a[1].virt && !a[2].virt && a[2].value != 0);
      bool isShli = (op == "SHLI" && a.size() >= 2 && a[0].virt && !a[1].virt &&
                     a[1].value >= 1 && a[1].value < 64 &&
                     (a.size() == 2 || (!a[2].virt && a[2].value == 3)));
      Operand addB{0}, addI{0};
      unsigned addD = 0, addBR = 0, addIR = 0;
      AddInfo preScaledAdd{};
      if (isAdd) {
        addD = reg(a[0]);
        addB = a[1]; addI = a[2];
        addBR = reg(a[1]); addIR = reg(a[2]);
        if (addD < 32) {
          if (addIR < 32 && shliMap[addIR].valid && shliMap[addIR].pos >= 1 && shliMap[addIR].pos <= 3 &&
              addD != addBR && addD != shliMap[addIR].srcReg) {
            preScaledAdd = AddInfo{true, true, shliMap[addIR].pos, addB, shliMap[addIR].srcOp, addBR, shliMap[addIR].srcReg};
          } else if (addBR < 32 && shliMap[addBR].valid && shliMap[addBR].pos >= 1 && shliMap[addBR].pos <= 3 &&
                     addD != addIR && addD != shliMap[addBR].srcReg) {
            preScaledAdd = AddInfo{true, true, shliMap[addBR].pos, addI, shliMap[addBR].srcOp, addIR, shliMap[addBR].srcReg};
          }
        }
      }
      unsigned addiD = 0, addiBR = 0;
      Operand addiB{0};
      int64_t addiImm = 0;
      if (isAddi) {
        addiD = reg(a[0]);
        addiB = a[1];
        addiBR = reg(a[1]);
        addiImm = a[2].value;
      }
      bool shliFromCopy = false;
      Operand shliSrc{0};
      unsigned shliDstR = 0, shliSrcR = 0, shliPos = 0;
      if (isShli && i >= 1 && !g.inCall[i - 1] && !erase2d[i - 1] &&
          code[i - 1].opcode == "ADDI" && code[i - 1].args.size() == 3 &&
          code[i - 1].args[0].virt && code[i - 1].args[1].virt &&
          !code[i - 1].args[2].virt && code[i - 1].args[2].value == 0 &&
          reg(code[i - 1].args[0]) == reg(a[0]) &&
          reg(code[i - 1].args[1]) != reg(a[0])) {
        shliFromCopy = true;
        shliDstR = reg(a[0]);
        shliSrc = code[i - 1].args[1];
        shliSrcR = reg(shliSrc);
        shliPos = unsigned(a[1].value);
      }

      Effects e = effects(ins.opcode);
      for (unsigned j = 0; j < a.size(); ++j) {
        if ((e.defs & (1u << j)) || (j == 0 && isRMW(ins.opcode)))
          killReg(reg(a[j]));
      }
      if (isAdd && addD < 32) {
        if (preScaledAdd.valid) {
          addMap[addD] = preScaledAdd;
        } else if (addD != addBR && addD != addIR) {
          addMap[addD] = AddInfo{true, false, 0, addB, addI, addBR, addIR};
        }
      }
      if (isAddi && addiD < 32 && addiD != addiBR && addiBR >= 1 && addiBR <= 28) {
        addiMap[addiD] = AddiInfo{true, addiB, addiBR, addiImm};
      }
      if (shliFromCopy && shliDstR < 32) {
        shliMap[shliDstR] = ShliInfo{true, shliSrc, shliSrcR, shliPos, i - 1};
      }
    }
    if (anyErase2d) {
      std::vector<Instruction> out;
      out.reserve(n);
      for (size_t i = 0; i < n; ++i)
        if (!erase2d[i]) out.push_back(std::move(code[i]));
      code.swap(out);
    }
  }

  // --- Sub-pass 3: Global copy prop, reverse copy prop, forward/backward coalescing & global DCE ---
  for (unsigned iter = 0; iter < 12; ++iter) {
    struct Access { uint32_t read = 0, write = 0; bool barrier = false; bool fixedDef = false; size_t branch = 0; bool fall = true; };
    const size_t n = code.size();
    std::vector<Access> access(n);
    std::map<int64_t, size_t> labels;
    for (size_t i = 0; i < n; ++i)
      if (code[i].opcode == "LABEL") labels[code[i].args[0].value] = i;
    bool call = false;
    for (size_t i = 0; i < n; ++i) {
      const auto& ins = code[i];
      const auto& op = ins.opcode;
      const auto& a = ins.args;
      if (ins.helper >= 0) call = true;
      auto& x = access[i];
      x.branch = n;
      x.fall = op != "END";
      if (ins.symbolic) {
        x.branch = labels.at(a[0].value);
        x.fall = op == "JUMPCI";
      }
      if (ins.symbolic || op == "LABEL" || op == "END" || op == "PC_TABLE") {
        x.barrier = true;
        if (op == "PC_TABLE") x.read = ~0u;
        continue;
      }
      auto e = effects(op);
      for (unsigned j = 0; j < a.size(); ++j) {
        if (!(e.regs & (1u << j))) continue;
        unsigned r = reg(a[j]);
        if (e.defs & (1u << j)) {
          x.write |= 1u << r;
          if (!a[j].virt && r >= 1 && r <= 28) x.fixedDef = true;
        } else {
          x.read |= 1u << r;
          if (j == 0 && isRMW(op)) {
            x.write |= 1u << r;
            if (!a[j].virt && r >= 1 && r <= 28) x.fixedDef = true;
          }
        }
      }
      if (call || op == "VF") {
        x.barrier = true;
        if (op == "VF") call = false;
      }
    }

    bool changed = false;
    // 0. Global CFG forward copy propagation for ADDI Xd, Xs, #0.
    using CopyState = std::array<uint8_t, 32>; // 0=Top, 1..28=source phys reg, 255=Bottom
    CopyState topState{}, botState{};
    topState.fill(0);
    botState.fill(255);
    std::vector<CopyState> copyIn(n, topState), copyOut(n, topState);
    bool anyCopyProp = false;
    {
      auto g = buildCFG();
      auto meetCopy = [](uint8_t a, uint8_t b) -> uint8_t {
        if (a == 0) return b;
        if (b == 0) return a;
        return (a == b) ? a : 255;
      };
      for (size_t i = 0; i < n; ++i) {
        if (i == 0 || !g.reachable[i]) {
          copyIn[i] = botState;
          if (!g.reachable[i]) copyOut[i] = botState;
        }
      }
      auto transferCopy = [&](size_t i, const CopyState& in) -> CopyState {
        const auto& ins = code[i];
        const auto& op = ins.opcode;
        if (op == "PC_TABLE" || op == "END") return botState;
        if (op == "LABEL" || ins.symbolic) return in;
        CopyState out = in;
        uint32_t wMask = access[i].write;
        if (wMask) {
          for (unsigned w = 1; w <= 28; ++w) {
            if (wMask & (1u << w)) {
              out[w] = 255;
              for (unsigned r = 1; r <= 28; ++r)
                if (out[r] == w) out[r] = 255;
            }
          }
        }
        if (!access[i].barrier && !access[i].fixedDef && op == "ADDI" &&
            pure(ins) && ins.args[2].value == 0) {
          unsigned dst = reg(ins.args[0]), src = reg(ins.args[1]);
          if (dst != src && dst >= 1 && dst <= 28 && src >= 1 && src <= 28) {
            uint8_t root = (in[src] >= 1 && in[src] <= 28 && in[src] != dst)
                               ? in[src]
                               : uint8_t(src);
            out[dst] = root;
          }
        }
        return out;
      };
      bool dfChanged = true;
      while (dfChanged) {
        dfChanged = false;
        for (size_t i = 0; i < n; ++i) {
          if (!g.reachable[i]) continue;
          CopyState in = (i == 0) ? botState : topState;
          if (i != 0) {
            bool anyPred = false;
            for (size_t p : g.preds[i]) {
              if (!g.reachable[p]) continue;
              for (unsigned r = 1; r <= 28; ++r) in[r] = meetCopy(in[r], copyOut[p][r]);
              anyPred = true;
            }
            if (!anyPred) in = botState;
          }
          CopyState out = transferCopy(i, in);
          if (in != copyIn[i] || out != copyOut[i]) {
            copyIn[i] = in;
            copyOut[i] = out;
            dfChanged = true;
          }
        }
      }
      for (size_t i = 0; i < n; ++i) {
        if (!g.reachable[i] || access[i].barrier || access[i].fixedDef) continue;
        auto& ins = code[i];
        const auto& mop = ins.opcode;
        auto& ma = ins.args;
        bool rmw = isRMW(mop);
        auto e = effects(mop);
        bool rewrote = false;
        for (unsigned j = 0; j < ma.size(); ++j) {
          if (!(e.regs & (1u << j)) || (e.defs & (1u << j))) continue;
          if (rmw && j == 0) continue;
          if (!ma[j].virt) continue;
          unsigned r = reg(ma[j]);
          uint8_t k = copyIn[i][r];
          if (k >= 1 && k <= 28 && k != r && physToVirt[k] >= 0) {
            if (e.defs && !pure(ins) && (access[i].write & (1u << k))) continue;
            ma[j] = Operand::reg(physToVirt[k]);
            rewrote = true;
          }
        }
        if (rewrote) {
          changed = true;
          anyCopyProp = true;
          uint32_t newRead = 0;
          for (unsigned j = 0; j < ma.size(); ++j) {
            if (!(e.regs & (1u << j)) || (e.defs & (1u << j))) continue;
            newRead |= 1u << reg(ma[j]);
          }
          access[i].read = newRead;
        }
      }
    }

    // Exact CFG backward liveness.
    std::vector<uint32_t> liveIn(n, 0);
    auto liveAfter = [&](size_t i) {
      uint32_t live = 0;
      if (access[i].fall) live = (i + 1 < n) ? liveIn[i + 1] : ~0u;
      else if (access[i].branch == n) live = liveOutMask;
      if (access[i].branch != n) live |= liveIn[access[i].branch];
      return live;
    };
    auto recomputeLiveness = [&]() {
      std::fill(liveIn.begin(), liveIn.end(), 0u);
      bool lvChanged;
      do {
        lvChanged = false;
        for (size_t i = n; i--;) {
          uint32_t live = (liveAfter(i) & ~access[i].write) | access[i].read;
          if (live != liveIn[i]) { liveIn[i] = live; lvChanged = true; }
        }
      } while (lvChanged);
    };
    recomputeLiveness();

    // 0b. Intra-BB constant register forwarding for single-instruction MOVI:
    // If MOVI dst, #val duplicates a constant already held in another register k,
    // and dst's entire live range is within the BB with all uses safely forwardable
    // to k, rewrite all uses to k so DCE immediately deletes the MOVI (1 -> 0 insns).
    {
      struct LocalConst { bool valid = false; uint64_t val = 0; };
      std::array<LocalConst, 32> lc{};
      bool anyConstFwd = false;
      auto isBBEnd = [&](size_t idx) -> bool {
        const auto& ins = code[idx];
        const auto& op = ins.opcode;
        return ins.symbolic || access[idx].barrier || op == "LABEL" || op == "END" ||
               op == "PC_TABLE" || op == "VF" || op.rfind("JUMP", 0) == 0;
      };
      for (size_t i = 0; i < n; ++i) {
        if (isBBEnd(i)) {
          for (auto& e : lc) e.valid = false;
          continue;
        }
        const auto& ins = code[i];
        const auto& op = ins.opcode;
        const auto& a = ins.args;
        if (op == "MOVI" && pure(ins) && !access[i].fixedDef &&
            a.size() == 2 && a[0].virt && !a[1].virt) {
          unsigned dst = reg(a[0]);
          uint64_t val = uint64_t(a[1].value) & 0xffffULL;
          if (dst >= 1 && dst <= 28 && ((liveAfter(i) >> dst) & 1u)) {
            bool forwarded = false;
            for (unsigned k = 1; k <= 28; ++k) {
              if (k == dst || !lc[k].valid || lc[k].val != val || physToVirt[k] < 0) continue;
              std::vector<std::pair<size_t, unsigned>> rewrites;
              bool kClobbered = false;
              bool ok = true;
              bool ended = false;
              for (size_t j = i + 1; j < n; ++j) {
                if (isBBEnd(j) || access[j].fixedDef) { ok = false; break; }
                const auto& cj = code[j];
                const auto& cop = cj.opcode;
                const auto& ca = cj.args;
                bool postIncDst = ((cop == "LD" || cop == "ST" || cop == "LD_IO" || cop == "ST_IO") &&
                                   ca.size() > 4 && ca[4].value != 0 &&
                                   ca.size() > 1 && reg(ca[1]) == dst);
                if (postIncDst) { ok = false; break; }
                if (access[j].read & (1u << dst)) {
                  if (kClobbered) { ok = false; break; }
                  if ((access[j].write & (1u << k)) && !pure(cj)) { ok = false; break; }
                  Effects ej = effects(cop);
                  bool rmw = isRMW(cop);
                  for (unsigned u = 0; u < ca.size(); ++u) {
                    if (!(ej.regs & (1u << u))) continue;
                    if (reg(ca[u]) != dst) continue;
                    if ((ej.defs & (1u << u)) || (rmw && u == 0) || !ca[u].virt) {
                      ok = false;
                      break;
                    }
                    rewrites.push_back({j, u});
                  }
                  if (!ok) break;
                }
                if (access[j].write & (1u << k)) kClobbered = true;
                if ((access[j].write & (1u << dst)) || !((liveAfter(j) >> dst) & 1u)) {
                  ended = true;
                  break;
                }
              }
              if (ok && ended && !rewrites.empty()) {
                for (auto [j, u] : rewrites) {
                  code[j].args[u] = Operand::reg(physToVirt[k]);
                  Effects ej = effects(code[j].opcode);
                  uint32_t newRead = 0;
                  bool rmw = isRMW(code[j].opcode);
                  for (unsigned idx = 0; idx < code[j].args.size(); ++idx) {
                    if (!(ej.regs & (1u << idx))) continue;
                    if (!(ej.defs & (1u << idx)) || (rmw && idx == 0))
                      newRead |= 1u << reg(code[j].args[idx]);
                  }
                  access[j].read = newRead;
                }
                lc[dst].valid = false;
                anyConstFwd = true;
                forwarded = true;
                break;
              }
            }
            if (forwarded) continue;
          }
        }
        // Update local constant map after instruction i.
        auto prevLc = lc;
        uint32_t wm = access[i].write;
        for (unsigned w = 1; w <= 28; ++w)
          if (wm & (1u << w)) lc[w].valid = false;
        if (!access[i].fixedDef && a.size() >= 2 && a[0].virt) {
          unsigned dst = reg(a[0]);
          if (dst >= 1 && dst <= 28) {
            if (op == "MOVI" && a.size() == 2 && !a[1].virt) {
              lc[dst] = {true, uint64_t(a[1].value) & 0xffffULL};
            } else if (op == "MOVK" && a.size() == 3 && !a[1].virt && !a[2].virt &&
                       a[2].value >= 0 && a[2].value <= 3 && prevLc[dst].valid) {
              unsigned sh = 16u * unsigned(a[2].value);
              uint64_t nv = (prevLc[dst].val & ~(0xffffULL << sh)) |
                            ((uint64_t(a[1].value) & 0xffffULL) << sh);
              lc[dst] = {true, nv};
            } else if (op == "ADDI" && a.size() == 3 && a[1].virt && !a[2].virt) {
              unsigned src = reg(a[1]);
              if (src >= 1 && src <= 28 && prevLc[src].valid)
                lc[dst] = {true, prevLc[src].val + uint64_t(a[2].value)};
            } else if (op == "SUBI" && a.size() == 3 && a[1].virt && !a[2].virt) {
              unsigned src = reg(a[1]);
              if (src >= 1 && src <= 28 && prevLc[src].valid)
                lc[dst] = {true, prevLc[src].val - uint64_t(a[2].value)};
            }
          }
        }
      }
      if (anyConstFwd) {
        changed = true;
        recomputeLiveness();
      }
    }

    // 1. Global DCE FIRST (using fresh exact liveness) + Global CFG dead spill-store elimination:
    // delete dead pure ops, dead MOVK/SHLI/SHRI/SBITSET/INSERT, dead frame/X29 loads,
    // dead ADDI X29, dead direct spill-slot ST_IO [X29], #off, and identity copies.
    std::vector<bool> erased(n, false);
    bool anyDCE = false;
    {
      bool safeSpill = true;
      std::map<int64_t, unsigned> slotIdx;
      for (size_t i = 0; i < n && safeSpill; ++i) {
        const auto& ins = code[i];
        if ((access[i].write & (1u << 29)) != 0) { safeSpill = false; break; }
        if ((ins.opcode == "LDP" || ins.opcode == "STP") && ins.args.size() >= 3 &&
            !ins.args[2].virt && ins.args[2].value == 29) {
          safeSpill = false;
          break;
        }
        if ((ins.opcode == "ST_IO" || ins.opcode == "LD_IO") && !ins.frameArgument &&
            ins.args.size() >= 4 && !ins.args[1].virt && ins.args[1].value == 29 &&
            !ins.args[2].virt && !ins.args[3].virt) {
          int64_t off = ins.args[2].value;
          if (isDirectSpillOff(off, spillBase)) {
            if (ins.args[3].value != 3) { safeSpill = false; break; }
            slotIdx.emplace(off, unsigned(slotIdx.size()));
          }
        }
      }
      const unsigned numSlots = unsigned(slotIdx.size());
      if (safeSpill && numSlots > 0 && numSlots <= 512) {
        const unsigned words = (numSlots + 63u) / 64u;
        std::vector<uint64_t> sLive(n * words, 0ULL);
        std::vector<int> instSlot(n, -1);
        std::vector<uint8_t> instKind(n, 0); // 1=LD, 2=ST
        for (size_t i = 0; i < n; ++i) {
          const auto& ins = code[i];
          if ((ins.opcode == "ST_IO" || ins.opcode == "LD_IO") && !ins.frameArgument &&
              ins.args.size() >= 4 && !ins.args[1].virt && ins.args[1].value == 29 &&
              !ins.args[2].virt && !ins.args[3].virt && ins.args[3].value == 3) {
            auto it = slotIdx.find(ins.args[2].value);
            if (it != slotIdx.end()) {
              instSlot[i] = int(it->second);
              instKind[i] = (ins.opcode == "LD_IO") ? 1 : 2;
            }
          }
        }
        std::vector<uint64_t> tmp(words, 0ULL);
        bool sChanged = true;
        while (sChanged) {
          sChanged = false;
          for (size_t i = n; i--;) {
            std::fill(tmp.begin(), tmp.end(), 0ULL);
            if (access[i].fall && i + 1 < n) {
              const uint64_t* src = &sLive[(i + 1) * words];
              for (unsigned w = 0; w < words; ++w) tmp[w] |= src[w];
            }
            if (access[i].branch < n) {
              const uint64_t* src = &sLive[access[i].branch * words];
              for (unsigned w = 0; w < words; ++w) tmp[w] |= src[w];
            }
            if (instKind[i] == 2) {
              unsigned s = unsigned(instSlot[i]);
              tmp[s >> 6] &= ~(uint64_t{1} << (s & 63u));
            } else if (instKind[i] == 1) {
              unsigned s = unsigned(instSlot[i]);
              tmp[s >> 6] |= (uint64_t{1} << (s & 63u));
            }
            uint64_t* dst = &sLive[i * words];
            for (unsigned w = 0; w < words; ++w) {
              if (dst[w] != tmp[w]) {
                dst[w] = tmp[w];
                sChanged = true;
              }
            }
          }
        }
        for (size_t i = 0; i < n; ++i) {
          if (instKind[i] != 2) continue;
          unsigned s = unsigned(instSlot[i]);
          uint64_t mask = uint64_t{1} << (s & 63u);
          bool liveAfterSlot = false;
          if (access[i].fall && i + 1 < n && (sLive[(i + 1) * words + (s >> 6)] & mask))
            liveAfterSlot = true;
          if (access[i].branch < n && (sLive[access[i].branch * words + (s >> 6)] & mask))
            liveAfterSlot = true;
          if (!liveAfterSlot) {
            erased[i] = true;
            anyDCE = true;
          }
        }
      }
      // Intra-BB exact dead [X29] store overwrite elimination:
      // If ST_IO [X29], #off, width is followed in the same BB by another ST_IO to the
      // exact same [X29], #off, width with only pure register ALU ops in between, the
      // earlier store is provably dead.
      std::map<std::pair<int64_t, int64_t>, size_t> lastX29Store;
      for (size_t i = 0; i < n; ++i) {
        if (erased[i]) continue;
        const auto& ins = code[i];
        const auto& op = ins.opcode;
        const auto& a = ins.args;
        if (access[i].barrier || (access[i].write & (1u << 29))) {
          lastX29Store.clear();
          continue;
        }
        if (op == "ST_IO" && !ins.frameArgument && a.size() >= 4 &&
            !a[1].virt && a[1].value == 29 && !a[2].virt && !a[3].virt) {
          auto key = std::make_pair(a[2].value, a[3].value);
          auto it = lastX29Store.find(key);
          if (it != lastX29Store.end()) {
            erased[it->second] = true;
            anyDCE = true;
          }
          // Invalidate any overlapping narrower/wider tracked store on X29.
          int64_t sOff = a[2].value, sEnd = sOff + (1LL << a[3].value);
          for (auto mit = lastX29Store.begin(); mit != lastX29Store.end(); ) {
            int64_t oOff = mit->first.first, oEnd = oOff + (1LL << mit->first.second);
            if (oOff < sEnd && sOff < oEnd) mit = lastX29Store.erase(mit);
            else ++mit;
          }
          lastX29Store[key] = i;
          continue;
        }
        if (!pure(ins) && !isRMW(op) && op != "CMP" && op != "CMPI" && op != "SEL") {
          lastX29Store.clear();
        }
      }
    }
    // 1a. Delete identity and forward-redundant copies FIRST (before backward liveness DCE).
    //     Never combine forward copyIn deletion and backward liveAfter dead-def deletion in
    //     the same sweep: for `ADDI X9, X11, #0; ...; ADDI X9, X11, #0; SHLI X9, #3`,
    //     liveAfter marks the first ADDI dead (redefined by the second) while copyIn marks
    //     the second ADDI redundant (already defined by the first), which would delete BOTH!
    bool anyRedundantCopy = false;
    for (size_t i = 0; i < n; ++i) {
      if (erased[i] || access[i].barrier || access[i].fixedDef) continue;
      const auto& ins = code[i];
      const auto& op = ins.opcode;
      const auto& a = ins.args;
      if (op == "ADDI" && pure(ins) && !a[2].value) {
        unsigned d = reg(a[0]), s = reg(a[1]);
        uint8_t cd = copyIn[i][d], cs = copyIn[i][s];
        if (d == s || (!anyCopyProp && (cd == s || (cd >= 1 && cd <= 28 && cd == cs)))) {
          erased[i] = true;
          anyRedundantCopy = true;
          anyDCE = true;
        }
      }
    }
    if (!anyRedundantCopy) {
      for (size_t i = 0; i < n; ++i) {
        if (erased[i] || access[i].barrier || access[i].fixedDef) continue;
        const auto& ins = code[i];
        const auto& op = ins.opcode;
        const auto& a = ins.args;
        bool deadable = pure(ins) ||
                        (op == "ADDI" && a.size() == 3 && a[0].virt && !a[1].virt && a[1].value == 29 && !a[2].virt) ||
                        ((op == "MOVK" || op == "SHLI" || op == "SHRI" || op == "SHL" || op == "SHR" ||
                          op == "SBITSET0" || op == "SBITSET1" || op == "INSERT" || op == "INSERTI") &&
                         !a.empty() && a[0].virt) ||
                        (op == "LD_IO" && a.size() == 4 && a[0].virt && !a[1].virt &&
                         ((ins.frameArgument && a[1].value == 0) || (!ins.frameArgument && a[1].value == 29)));
        if (deadable && !(liveAfter(i) & (1u << reg(a[0])))) {
          erased[i] = true;
          anyDCE = true;
        }
      }
    }
    if (anyDCE) {
      std::vector<Instruction> out;
      out.reserve(n);
      for (size_t i = 0; i < n; ++i)
        if (!erased[i]) out.push_back(std::move(code[i]));
      code.swap(out);
      changed = true;
      continue;
    }

    // 1b. Reverse-direction copy propagation (src -> dst for dying src in same BB).
    // Unlocks backward coalescing of loop-counter patterns:
    //   ADDI Xtmp, Xiv, #1; ADDI Xiv, Xtmp, #0; CMPI.NE Xtmp, #N -> CMPI.NE Xiv, #N.
    {
      uint32_t revDirty = 0;
      bool anyRev = false;
      for (size_t i = 0; i < n; ++i) {
        if (access[i].barrier) { revDirty = 0; continue; }
        const auto& mv = code[i];
        if (mv.opcode != "ADDI" || !pure(mv) || mv.args[2].value) continue;
        unsigned dst = reg(mv.args[0]), src = reg(mv.args[1]);
        if (dst == src) continue;
        uint32_t dstBit = 1u << dst, srcBit = 1u << src;
        if (revDirty & (dstBit | srcBit)) continue;
        if (!(liveAfter(i) & srcBit)) continue;
        size_t endIdx = n;
        bool ok = false;
        bool hasRead = false;
        for (size_t m = i + 1; m < n; ++m) {
          if (access[m].barrier || access[m].fixedDef) break;
          if (access[m].write & dstBit) break;
          if (access[m].read & srcBit) {
            const auto& ins = code[m];
            auto e = effects(ins.opcode);
            bool rmw = isRMW(ins.opcode);
            bool badUse = false;
            for (unsigned j = 0; j < ins.args.size(); ++j) {
              if (!(e.regs & (1u << j)) || (e.defs & (1u << j))) continue;
              if (reg(ins.args[j]) == src) {
                if (!ins.args[j].virt || (rmw && j == 0)) { badUse = true; break; }
              }
            }
            if (badUse) break;
            hasRead = true;
          }
          if (access[m].write & srcBit) {
            endIdx = (access[m].read & srcBit) ? (m + 1) : m;
            ok = true;
            break;
          }
          if (!(liveAfter(m) & srcBit)) {
            endIdx = m + 1;
            ok = true;
            break;
          }
        }
        if (ok && hasRead) {
          for (size_t m = i + 1; m < endIdx; ++m) {
            if (!(access[m].read & srcBit)) continue;
            auto& ins = code[m];
            auto e = effects(ins.opcode);
            bool rmw = isRMW(ins.opcode);
            for (unsigned j = 0; j < ins.args.size(); ++j) {
              if (!(e.regs & (1u << j)) || (e.defs & (1u << j))) continue;
              if (rmw && j == 0) continue;
              if (ins.args[j].virt && reg(ins.args[j]) == src) ins.args[j] = mv.args[0];
            }
            uint32_t newRead = 0;
            for (unsigned j = 0; j < ins.args.size(); ++j) {
              if (!(e.regs & (1u << j)) || (e.defs & (1u << j))) continue;
              newRead |= 1u << reg(ins.args[j]);
            }
            access[m].read = newRead;
          }
          revDirty |= dstBit | srcBit;
          anyRev = true;
          changed = true;
        }
      }
      if (anyRev) recomputeLiveness();
    }

    // 2. Forward dead-src copy coalescing + enhanced backward coalescing (per-BB dirtyRegs).
    uint32_t dirtyRegs = 0;
    for (size_t i = 0; i < n; ++i) {
      if (access[i].barrier) { dirtyRegs = 0; continue; }
      if (erased[i]) continue;
      const auto& mv = code[i];
      if (mv.opcode != "ADDI" || !pure(mv) || mv.args[2].value) continue;
      unsigned dst = reg(mv.args[0]), src = reg(mv.args[1]);
      uint32_t dstBit = 1u << dst, srcBit = 1u << src;
      if ((dirtyRegs & (dstBit | srcBit)) || dst == src) continue;
      if (liveAfter(i) & srcBit) continue;

      // Try backward coalescing into a single-def producer (pure or LD_IO/LD/MOV_SPR2X),
      // safely renaming intermediate reads and RMW chains (e.g. MOVI+MOVK, SHLI, INSERT, ST_IO)
      // of src to dst whenever dst is untouched in (k, i).
      bool didCoalesce = false;
      for (size_t k = i; k--;) {
        if (erased[k]) continue;
        const auto& x = access[k];
        if (x.barrier || x.fixedDef) break;
        const auto& cand = code[k];
        auto ce = effects(cand.opcode);
        bool candRmwSrc = isRMW(cand.opcode) && !cand.args.empty() &&
                          cand.args[0].virt && reg(cand.args[0]) == src;
        if ((x.write & srcBit) && !candRmwSrc) {
          if (ce.defs == 1 && !isRMW(cand.opcode) && !cand.args.empty() && cand.args[0].virt &&
              !(x.write & dstBit) && (pure(cand) || !(x.read & dstBit))) {
            // Verify all intermediate uses/RMWs of src in (k, i) have virtual operands.
            bool canRenameAll = true;
            for (size_t m = k + 1; m < i; ++m) {
              if (erased[m]) continue;
              if (!((access[m].read | access[m].write) & srcBit)) continue;
              const auto& ins = code[m];
              auto e = effects(ins.opcode);
              for (unsigned j = 0; j < ins.args.size(); ++j) {
                if ((e.regs & (1u << j)) && reg(ins.args[j]) == src && !ins.args[j].virt) {
                  canRenameAll = false;
                  break;
                }
              }
              if (!canRenameAll) break;
            }
            if (canRenameAll) {
              code[k].args[0] = mv.args[0];
              access[k].write = (access[k].write & ~srcBit) | dstBit;
              for (size_t m = k + 1; m < i; ++m) {
                if (erased[m]) continue;
                if (!((access[m].read | access[m].write) & srcBit)) continue;
                auto& ins = code[m];
                auto e = effects(ins.opcode);
                for (unsigned j = 0; j < ins.args.size(); ++j) {
                  if ((e.regs & (1u << j)) && ins.args[j].virt && reg(ins.args[j]) == src)
                    ins.args[j] = mv.args[0];
                }
                if (access[m].read & srcBit) access[m].read = (access[m].read & ~srcBit) | dstBit;
                if (access[m].write & srcBit) access[m].write = (access[m].write & ~srcBit) | dstBit;
              }
              erased[i] = true;
              dirtyRegs |= dstBit | srcBit;
              didCoalesce = true;
              changed = true;
            }
          }
          break;
        }
        if ((x.read | x.write) & dstBit) break;
        if (x.write & srcBit) {
          // candRmwSrc is true here; continue scanning back for the initial def of src.
          continue;
        }
      }
      if (didCoalesce) continue;

      // Try forward dead-src coalescing within basic block:
      // rename dst -> src up to the point where dst dies or is overwritten.
      // Also handles terminal read-only renames when the final instruction `m`:
      //   (a) redefines `dst` (non-RMW) while reading `dst` (e.g. ADD Xd, Xx, Xd), or
      //   (b) purely defines `src` while reading `dst` and `dst` dies at `m` (e.g. ZEROEXT Xs, Xd).
      size_t endIdx = n;
      bool renameReadAtEnd = false;
      bool canForward = true;
      for (size_t m = i + 1; m < n; ++m) {
        if (erased[m]) continue;
        if (access[m].barrier || access[m].fixedDef) { canForward = false; break; }
        const auto& ins = code[m];
        auto e = effects(ins.opcode);
        bool rmwM = isRMW(ins.opcode);
        bool readsSrc = (access[m].read & srcBit) != 0;
        bool writesSrc = (access[m].write & srcBit) != 0;
        bool readsDst = (access[m].read & dstBit) != 0;
        bool writesDst = (access[m].write & dstBit) != 0;
        if (readsSrc) { canForward = false; break; }
        if (writesSrc) {
          // Pure def of src (not touching dst's def) where dst dies right here:
          // e.g. ADDI X9, X8, #0; SHLI X9, #9; ZEROEXT X8, X9 -> SHLI X8, #9; ZEROEXT X8, X8.
          if (!writesDst && !rmwM && !(liveAfter(m) & dstBit)) {
            bool readOpsVirt = true;
            for (unsigned j = 0; j < ins.args.size(); ++j) {
              if ((e.regs & (1u << j)) && !(e.defs & (1u << j)) &&
                  reg(ins.args[j]) == dst && !ins.args[j].virt) {
                readOpsVirt = false;
                break;
              }
            }
            if (readOpsVirt) {
              endIdx = m;
              renameReadAtEnd = readsDst;
              break;
            }
          }
          canForward = false;
          break;
        }
        // Check if m redefines dst (non-RMW) while also reading dst:
        // e.g. ADDI X15, X17, #0; SHLI X15, #1; ADD X15, X8, X15 -> SHLI X17, #1; ADD X15, X8, X17.
        if (writesDst && !rmwM) {
          if (!readsDst) {
            endIdx = m;
            break;
          }
          bool readOpsVirt = true;
          for (unsigned j = 0; j < ins.args.size(); ++j) {
            if ((e.regs & (1u << j)) && !(e.defs & (1u << j)) &&
                reg(ins.args[j]) == dst && !ins.args[j].virt) {
              readOpsVirt = false;
              break;
            }
          }
          if (readOpsVirt) {
            endIdx = m;
            renameReadAtEnd = true;
            break;
          }
          canForward = false;
          break;
        }
        for (unsigned j = 0; j < ins.args.size(); ++j) {
          if ((e.regs & (1u << j)) && reg(ins.args[j]) == dst && !ins.args[j].virt) {
            canForward = false;
            break;
          }
        }
        if (!canForward) break;
        if (!(liveAfter(m) & dstBit)) { endIdx = m + 1; break; }
      }
      if (canForward && (endIdx > i + 1 || renameReadAtEnd) && endIdx <= n) {
        for (size_t m = i + 1; m < endIdx; ++m) {
          if (erased[m]) continue;
          auto& ins = code[m];
          auto e = effects(ins.opcode);
          for (unsigned j = 0; j < ins.args.size(); ++j) {
            if ((e.regs & (1u << j)) && ins.args[j].virt && reg(ins.args[j]) == dst)
              ins.args[j] = mv.args[1];
          }
          if (access[m].read & dstBit) access[m].read = (access[m].read & ~dstBit) | srcBit;
          if (access[m].write & dstBit) access[m].write = (access[m].write & ~dstBit) | srcBit;
        }
        if (renameReadAtEnd && endIdx < n && !erased[endIdx]) {
          auto& ins = code[endIdx];
          auto e = effects(ins.opcode);
          for (unsigned j = 0; j < ins.args.size(); ++j) {
            if ((e.regs & (1u << j)) && !(e.defs & (1u << j)) &&
                ins.args[j].virt && reg(ins.args[j]) == dst)
              ins.args[j] = mv.args[1];
          }
          if (access[endIdx].read & dstBit)
            access[endIdx].read = (access[endIdx].read & ~dstBit) | srcBit;
        }
        erased[i] = true;
        dirtyRegs |= dstBit | srcBit;
        changed = true;
      }
    }

    // 2b. Same-register SHLI+SHLI and SHRI+SHRI chain folding within basic blocks.
    // After ZEROEXT elision and copy coalescing, SHLI X, #a; SHLI X, #b folds to SHLI X, #(a+b).
    for (size_t i = 0; i < n; ++i) {
      if (erased[i] || access[i].barrier || access[i].fixedDef) continue;
      auto& ins = code[i];
      const auto& op = ins.opcode;
      const auto& a = ins.args;
      bool isShl = (op == "SHLI" && a.size() >= 2 && a[0].virt && !a[1].virt &&
                    (a.size() == 2 || a[2].value == 3) && a[1].value >= 0 && a[1].value < 64);
      bool isShr = (op == "SHRI" && a.size() == 3 && a[0].virt && !a[1].virt &&
                    a[2].value == 1 && a[1].value >= 0 && a[1].value < 64);
      if (!isShl && !isShr) continue;
      unsigned r = reg(a[0]);
      uint32_t rBit = 1u << r;
      for (size_t j = i + 1; j < n; ++j) {
        if (erased[j]) continue;
        if (access[j].barrier || access[j].fixedDef) break;
        const auto& nxt = code[j];
        if (nxt.opcode == op && nxt.args.size() >= 2 && nxt.args[0].virt &&
            reg(nxt.args[0]) == r && !nxt.args[1].virt &&
            nxt.args[1].value >= 0 && nxt.args[1].value < 64 &&
            ((isShl && (nxt.args.size() == 2 || nxt.args[2].value == 3)) ||
             (isShr && nxt.args.size() == 3 && nxt.args[2].value == 1))) {
          int64_t sum = a[1].value + nxt.args[1].value;
          if (sum < 64) {
            ins.args[1] = Operand(sum);
            erased[j] = true;
          } else {
            code[j].opcode = "MOVI";
            code[j].args = {nxt.args[0], Operand(0)};
            erased[i] = true;
          }
          changed = true;
          break;
        }
        if ((access[j].read | access[j].write) & rBit) break;
      }
    }

    // 2b2. Fold ADDI Xd, Xs, #0; SHLI.b64 Xd, #1 -> ADD.s64 Xd, Xs, Xs (2 insns/2 cyc -> 1 insn/1 cyc).
    for (size_t i = 0; i < n; ++i) {
      if (erased[i] || access[i].barrier || access[i].fixedDef) continue;
      const auto& mv = code[i];
      if (mv.opcode != "ADDI" || !pure(mv) || mv.args[2].value != 0) continue;
      unsigned dst = reg(mv.args[0]), src = reg(mv.args[1]);
      if (dst == src || dst < 1 || dst > 28 || src < 1 || src > 28) continue;
      uint32_t dstBit = 1u << dst, srcBit = 1u << src;
      for (size_t j = i + 1; j < n; ++j) {
        if (erased[j]) continue;
        if (access[j].barrier || access[j].fixedDef) break;
        const auto& nxt = code[j];
        if (nxt.opcode == "SHLI" && nxt.args.size() >= 2 && nxt.args[0].virt &&
            reg(nxt.args[0]) == dst && !nxt.args[1].virt && nxt.args[1].value == 1 &&
            (nxt.args.size() == 2 || nxt.args[2].value == 3)) {
          code[j].opcode = "ADD";
          code[j].args = {nxt.args[0], mv.args[1], mv.args[1]};
          access[j].read = srcBit;
          access[j].write = dstBit;
          erased[i] = true;
          changed = true;
          break;
        }
        if ((access[j].read | access[j].write) & dstBit) break;
        if (access[j].write & srcBit) break;
      }
    }

    // 2c. Local redundant CMP/CMPI CSE within basic blocks:
    // If an identical CMP/CMPI already set CONDITION_FLAG and neither CC nor its
    // source register(s) were modified in between, the second CMP/CMPI is a no-op.
    {
      int cmpKind = 0; // 0=none, 1=CMPI, 2=CMP
      unsigned cmpR0 = 0, cmpR1 = 0;
      int64_t cmpImm = 0, cmpCond = 0, cmpType = 0;
      uint32_t cmpUseMask = 0;
      for (size_t i = 0; i < n; ++i) {
        if (erased[i]) continue;
        if (access[i].barrier) { cmpKind = 0; continue; }
        const auto& ins = code[i];
        const auto& op = ins.opcode;
        const auto& a = ins.args;
        if (op == "CMPI" && a.size() == 3 && a[0].virt && !a[1].virt && !a[2].virt) {
          unsigned r0 = reg(a[0]);
          if (cmpKind == 1 && cmpR0 == r0 && cmpImm == a[1].value && cmpCond == a[2].value) {
            erased[i] = true;
            changed = true;
            continue;
          }
          cmpKind = 1;
          cmpR0 = r0;
          cmpImm = a[1].value;
          cmpCond = a[2].value;
          cmpUseMask = 1u << r0;
        } else if (op == "CMP" && a.size() == 4 && a[0].virt && a[1].virt &&
                   !a[2].virt && !a[3].virt) {
          unsigned r0 = reg(a[0]), r1 = reg(a[1]);
          if (cmpKind == 2 && cmpR0 == r0 && cmpR1 == r1 &&
              cmpCond == a[2].value && cmpType == a[3].value) {
            erased[i] = true;
            changed = true;
            continue;
          }
          cmpKind = 2;
          cmpR0 = r0;
          cmpR1 = r1;
          cmpCond = a[2].value;
          cmpType = a[3].value;
          cmpUseMask = (1u << r0) | (1u << r1);
        } else if (op.find("CMP") != std::string::npos) {
          cmpKind = 0;
        } else if (cmpKind != 0 && (access[i].write & cmpUseMask)) {
          cmpKind = 0;
        }
      }
    }

    std::vector<Instruction> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i)
      if (!erased[i]) out.push_back(std::move(code[i]));
    code.swap(out);

    size_t beforeCoalesce = code.size();
    coalesceScalarCopies(fn, regs);
    if (code.size() != beforeCoalesce) changed = true;
    if (!changed) break;
  }
}

std::vector<unsigned> rematerializeScalars(MachineFunction& fn) {
  try { return rebuildGroups(fn,1,0,false); }
  catch (const std::runtime_error&) {
    // Nested Cube tiles may keep whole address chains live across a loop.
    // Cap total code growth even when several rebuilds are necessary.
    try { return rebuildGroups(fn,6,2*fn.body.size(),true); }
    catch (const std::runtime_error&) {
      // When the same narrow loop bounds feed many DMA descriptors,
      // keep heavily reused intermediates and recompute the bounds.
      // Allow more division sites only under a tighter overall budget.
      return rebuildGroups(fn,8,fn.body.size()+fn.body.size()/2,true,true);
    }
  }
}

std::vector<unsigned> allocate(const MachineFunction& fn, bool optRegalloc) {
  // X0 holds the launch frame. Reserve X29..31 for the device ABI.
  std::vector<unsigned> first(fn.registers, ~0u), last(fn.registers), phys(fn.registers);
  std::map<int64_t, size_t> labels;
  std::vector<size_t> start(fn.registers, fn.body.size()), end(fn.registers);
  for (size_t i = 0; i < fn.body.size(); ++i) {
    const auto& ins = fn.body[i];
    if (ins.opcode == "LABEL") {
      labels.emplace(ins.args.at(0).value, i);
      continue;
    }
    if (ins.symbolic) {
      // Preheader values used inside the loop remain live for the next
      // iteration. Use positions since labels may share a group with a PHI.
      auto target = labels.find(ins.args.at(0).value);
      if (target != labels.end()) {
        for (unsigned v = 0; v < fn.registers; ++v) {
          if (start[v] < target->second && end[v] >= target->second) {
            end[v] = i;
            last[v] = ins.group;
          }
        }
      }
      continue;
    }
    for (auto a : ins.args) {
      if (!a.virt) continue;
      first.at(a.value) = std::min(first.at(a.value), ins.group);
      last.at(a.value) = ins.group;
      start[a.value] = std::min(start[a.value], i);
      end[a.value] = i;
    }
  }
  // A rematerialized group can be inserted between two members of
  // another group. Only CFG coloring supports non-monotonic group IDs.
  if (fn.rebuiltGroups || optRegalloc) return color(fn, labels, optRegalloc);
  for (auto r : fn.liveOut) if (r.virt) last.at(r.value) = fn.group;
  std::vector<unsigned> order;
  for (unsigned i = 0; i < fn.registers; ++i)
    if (first[i] != ~0u) order.push_back(i);
  std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) {
    return first[a] < first[b];
  });
  std::array<unsigned,29> available{};
  for (unsigned v : order) {
    unsigned r = 1;
    while (r < available.size() && available[r] > first[v]) ++r;
    if (r == available.size())
      return color(fn,labels);
    phys[v] = r;
    available[r] = last[v] + 1;
  }
  return phys;
}

Bytes assemble(const MachineFunction& fn, const std::vector<unsigned>& regs, bool relaxLongBranches) {
  // General-purpose branch trampoline relaxation for megakernels whose scalar
  // body exceeds the 16-bit signed JUMPI/JUMPCI word displacement ([-32768, 32767]).
  // Fast-path: zero-copy when disabled or all branches fit in 16-bit signed word range.
  std::vector<Instruction> relaxedStorage;
  const std::vector<Instruction>* bodyPtr = &fn.body;
  if (relaxLongBranches) {
    auto needsRelax = [&](const std::vector<Instruction>& body,
                          std::vector<size_t>& pcs,
                          std::map<int64_t, size_t>& lblPc) -> bool {
      pcs.resize(body.size());
      lblPc.clear();
      size_t cur = 0;
      for (size_t i = 0; i < body.size(); ++i) {
        const auto& ins = body[i];
        pcs[i] = cur;
        if (ins.opcode == "LABEL") {
          lblPc[ins.args.at(0).value] = cur;
          continue;
        }
        if (ins.symbolic) { cur += 4; continue; }
        if (ins.opcode == "PC_TABLE") { cur += 8; continue; }
        if (ins.helper >= 0 && (cur % 8)) cur += 4;
        pcs[i] = cur;
        cur += (ins.opcode == "VF") ? 8 : 4;
      }
      for (size_t i = 0; i < body.size(); ++i) {
        const auto& ins = body[i];
        if (!ins.symbolic) continue;
        auto it = lblPc.find(ins.args.at(0).value);
        if (it == lblPc.end()) continue;
        int64_t words = (int64_t(it->second) - int64_t(pcs[i])) / 4;
        if (words < -32768 || words > 32767) return true;
      }
      return false;
    };

    std::vector<size_t> pcs;
    std::map<int64_t, size_t> lblPc;
    if (needsRelax(fn.body, pcs, lblPc)) {
      relaxedStorage = fn.body;
      int64_t nextTrampLbl = -1000000;
      for (const auto& ins : relaxedStorage) {
        if (ins.opcode == "LABEL" && !ins.args.empty() && ins.args[0].value <= nextTrampLbl)
          nextTrampLbl = ins.args[0].value - 1;
      }
      for (unsigned iter = 0; iter < 64 && needsRelax(relaxedStorage, pcs, lblPc); ++iter) {
        const size_t n = relaxedStorage.size();
        std::vector<bool> inCall(n, false);
        bool call = false;
        for (size_t i = 0; i < n; ++i) {
          if (relaxedStorage[i].helper >= 0) call = true;
          inCall[i] = call;
          if (relaxedStorage[i].opcode == "VF") call = false;
        }
        // Find the first out-of-range branch and insert a trampoline island ~24000 words away.
        bool fixedOne = false;
        for (size_t i = 0; i < n; ++i) {
          const auto& ins = relaxedStorage[i];
          if (!ins.symbolic) continue;
          auto it = lblPc.find(ins.args.at(0).value);
          if (it == lblPc.end()) continue;
          int64_t words = (int64_t(it->second) - int64_t(pcs[i])) / 4;
          if (words >= -32768 && words <= 32767) continue;

          int64_t stepBytes = (words > 0 ? 24000 : -24000) * 4;
          int64_t desiredPc = int64_t(pcs[i]) + stepBytes;
          size_t bestIdx = n;
          int64_t bestDist = INT64_MAX;
          // Prefer placing right after an unconditional JUMPI or END (zero fallthrough overhead).
          for (size_t k = 1; k < n; ++k) {
            if (inCall[k] || inCall[k - 1] || relaxedStorage[k].opcode == "PC_TABLE") continue;
            int64_t dFromBr = (int64_t(pcs[k]) - int64_t(pcs[i])) / 4;
            if (dFromBr < -30000 || dFromBr > 30000) continue;
            if ((words > 0 && dFromBr <= 0) || (words < 0 && dFromBr >= 0)) continue;
            bool afterUncond = (relaxedStorage[k - 1].opcode == "JUMPI" || relaxedStorage[k - 1].opcode == "END");
            int64_t dist = std::llabs(int64_t(pcs[k]) - desiredPc) + (afterUncond ? 0 : 8192);
            if (dist < bestDist) {
              bestDist = dist;
              bestIdx = k;
            }
          }
          if (bestIdx == n)
            throw std::runtime_error("branch displacement out of range");

          int64_t origTarget = relaxedStorage[i].args[0].value;
          int64_t trampLbl = nextTrampLbl--;
          bool afterUncond = (relaxedStorage[bestIdx - 1].opcode == "JUMPI" ||
                              relaxedStorage[bestIdx - 1].opcode == "END");
          relaxedStorage[i].args[0] = Operand(trampLbl);
          std::vector<Instruction> island;
          if (!afterUncond) {
            int64_t skipLbl = nextTrampLbl--;
            island.push_back({"JUMPI", {skipLbl}, 0, -1, true});
            island.push_back({"LABEL", {trampLbl}, 0, -1, false});
            island.push_back({"JUMPI", {origTarget}, 0, -1, true});
            island.push_back({"LABEL", {skipLbl}, 0, -1, false});
          } else {
            island.push_back({"LABEL", {trampLbl}, 0, -1, false});
            island.push_back({"JUMPI", {origTarget}, 0, -1, true});
          }
          relaxedStorage.insert(relaxedStorage.begin() + bestIdx, island.begin(), island.end());
          fixedOne = true;
          break;
        }
        if (!fixedOne) break;
      }
      bodyPtr = &relaxedStorage;
    }
  }
  const auto& body = *bodyPtr;

  Bytes code;
  std::vector<std::pair<size_t, size_t>> calls, branches, tables;
  std::map<int64_t, size_t> labels;
  for (size_t i = 0; i < body.size(); ++i) {
    const auto& ins = body[i];
    if (ins.opcode == "LABEL") {
      if (!labels.emplace(ins.args.at(0).value, code.size()).second)
        throw std::runtime_error("duplicate branch label");
      continue;
    }
    if (ins.symbolic) {
      branches.emplace_back(code.size(), i);
      code.resize(code.size()+4);
      continue;
    }
    if (ins.opcode == "PC_TABLE") {
      tables.emplace_back(code.size(), i);
      code.resize(code.size()+8);
      continue;
    }
    if (ins.helper >= 0) {
      if (code.size() % 8) {
        auto nop = encode("NOP", {});
        code.insert(code.end(), nop.begin(), nop.end());
      }
      calls.emplace_back(code.size(), i);
    }
    std::vector<int64_t> args;
    for (auto a : ins.args)
      args.push_back(a.virt ? regs.at(a.value) : a.value);
    auto bytes = encode(ins.opcode, args);
    code.insert(code.end(), bytes.begin(), bytes.end());
  }
  // Offsets are signed word displacements from the jump itself. Resolve
  // after emitting variable-width instructions and VF alignment NOPs.
  for (auto [pc, i] : branches) {
    const auto& jump = body[i];
    auto target = labels.find(jump.args.at(0).value);
    if (target == labels.end()) throw std::runtime_error("undefined branch label");
    int64_t words = (int64_t(target->second) - int64_t(pc)) / 4;
    if (words < -32768 || words > 32767)
      throw std::runtime_error("branch displacement out of range");
    auto word = encode(jump.opcode, {words});
    std::copy(word.begin(), word.end(), code.begin() + pc);
  }
  size_t end = code.size();
  std::vector<size_t> offsets;
  for (const auto& helper : fn.helpers) {
    end = (end + 255) & ~size_t(255);
    offsets.push_back(end);
    end += helper.second.size();
  }
  // PC points at the MOV, not at the following ADDI. The pool is laid
  // out by emitElf after all VF bodies so no flow can enter constant data.
  for (auto [pc, i] : tables) {
    auto dst = regs.at(body[i].args.at(0).value);
    auto delta = ((end+31) & ~size_t(31)) - pc;
    if (fn.pool.empty() || delta > 4095)
      throw std::invalid_argument("constant table outside ADDI range");
    auto mov = encode("MOV_SPR2X", {dst,0});
    auto add = encode("ADDI", {dst,dst,int64_t(delta)});
    std::copy(mov.begin(),mov.end(),code.begin()+pc);
    std::copy(add.begin(),add.end(),code.begin()+pc+4);
  }
  for (auto [pc, i] : calls) {
    const auto& fix = body.at(i + 1);
    int64_t delta = offsets.at(body[i].helper) - pc;
    int64_t r = regs.at(fix.args.at(0).value);
    if (fix.opcode == "ADDI") {
      if (delta > 4095) throw std::runtime_error("VF address out of range");
      auto word = encode("ADDI", {r,r,delta});
      std::copy(word.begin(), word.end(), code.begin() + pc + 4);
    } else if (delta / 4 <= 32767) {
      auto word = encode("MOVI", {r,delta / 4});
      std::copy(word.begin(), word.end(), code.begin() + pc + 4);
    } else if (delta >= 0 && delta <= 0xffffffffLL) {
      // Replace MOVI(delta/4) + SHLI(#2) with MOVI(lo16) + MOVK(hi16, #1):
      // same 2 instructions (8 bytes), exact 32-bit reach (up to 4 GB) with no
      // alignment restriction on pc.
      size_t shliIdx = i + 2;
      size_t shliOff = pc + 8;
      while (shliIdx < body.size() && body[shliIdx].opcode == "NOP") {
        ++shliIdx;
        shliOff += 4;
      }
      if (shliIdx >= body.size() || body[shliIdx].opcode != "SHLI" ||
          regs.at(body[shliIdx].args.at(0).value) != uint64_t(r))
        throw std::runtime_error("VF address out of range");
      auto mov = encode("MOVI", {r, int64_t(uint16_t(delta & 0xFFFF))});
      auto movk = encode("MOVK", {r, int64_t(uint16_t((delta >> 16) & 0xFFFF)), 1});
      std::copy(mov.begin(), mov.end(), code.begin() + pc + 4);
      std::copy(movk.begin(), movk.end(), code.begin() + shliOff);
    } else {
      throw std::runtime_error("VF address out of range");
    }
  }
  return code;
}

void prunePrologue(MachineFunction& fn) {
  auto isReadOnlySpr = [](int64_t spr) {
    return spr == 1 || spr == 3 || spr == 4 || spr == 9 ||
           spr == 16 || spr == 67 || spr == 96;
  };
  auto isInPlace = [](const std::string& op) {
    return op == "MOVK" || op == "SHLI" || op == "SHRI" || op == "SHL" ||
           op == "SHR" || op == "SBITSET0" || op == "SBITSET1" ||
           op == "INSERT" || op == "INSERTI";
  };
  auto emitConst64 = [&](std::vector<Instruction>& out, Operand dst, uint64_t val, unsigned group) {
    out.push_back({"MOVI", {dst, int64_t(val & 0xffffULL)}, group});
    for (int shift = 1; shift <= 3; ++shift) {
      uint64_t part = (val >> (16 * shift)) & 0xffffULL;
      if (part) out.push_back({"MOVK", {dst, int64_t(part), shift}, group});
    }
  };
  auto isPureScalarOp = [&](const Instruction& ins) {
    if (ins.symbolic || ins.helper >= 0) return false;
    const auto& op = ins.opcode;
    if (op == "MOV_SPR2X")
      return ins.args.size() >= 2 && ins.args[0].virt && !ins.args[1].virt &&
             isReadOnlySpr(ins.args[1].value);
    return op == "MOVI" || op == "MOVK" || op == "ADDI" || op == "AND" ||
           op == "OR" || op == "XOR" || op == "SHLI" || op == "SHRI" ||
           op == "ZEROEXT" || op == "SIGNEXT" || op == "SBITSET0" || op == "SBITSET1";
  };

  // Pass 1: Fold consecutive straight-line CTRL (SPR 3) read-modify-write chains
  // within each basic block into a single GET.CTRL -> AND/OR -> SET.CTRL sequence.
  struct CtrlExpr { uint64_t keep, set; };
  struct PendingFold {
    std::vector<size_t> writeIndices;
    uint64_t keep, set;
    unsigned group;
  };
  std::vector<PendingFold> folds;
  std::unordered_map<unsigned, uint64_t> consts;
  std::unordered_map<unsigned, CtrlExpr> ctrlVals;
  bool hasPendingCtrl = false;
  uint64_t curKeep = ~0ULL, curSet = 0;
  std::vector<size_t> ctrlWriteIndices;
  unsigned lastGroup = 0;

  auto flushChain = [&]() {
    if (ctrlWriteIndices.size() >= 2)
      folds.push_back({ctrlWriteIndices, curKeep, curSet, lastGroup});
    consts.clear();
    ctrlVals.clear();
    hasPendingCtrl = false;
    curKeep = ~0ULL;
    curSet = 0;
    ctrlWriteIndices.clear();
  };

  for (size_t i = 0; i < fn.body.size(); ++i) {
    const auto& ins = fn.body[i];
    const auto& op = ins.opcode;
    const auto& a = ins.args;
    if (op == "LABEL" || op.rfind("JUMP", 0) == 0 || op == "VF" || op == "END" ||
        op == "BAR" || op == "DSB" || op == "DCCI" || ins.helper >= 0 ||
        op.rfind("MMAD", 0) == 0 || op.rfind("MOV_OUT", 0) == 0 ||
        op.rfind("MOV_L1", 0) == 0 || op.rfind("MOV_L0", 0) == 0 ||
        op.rfind("MOV_UB", 0) == 0 || op.rfind("ST", 0) == 0 ||
        op.rfind("SET_FLAG", 0) == 0 || op.rfind("WAIT_FLAG", 0) == 0) {
      flushChain();
      continue;
    }
    if (op == "MOVI" && a.size() >= 2 && a[0].virt && !a[1].virt) {
      unsigned v = unsigned(a[0].value);
      consts[v] = uint64_t(a[1].value) & 0xffffULL;
      ctrlVals.erase(v);
    } else if (op == "MOVK" && a.size() >= 3 && a[0].virt && !a[1].virt && !a[2].virt) {
      unsigned v = unsigned(a[0].value);
      auto it = consts.find(v);
      if (it != consts.end() && a[2].value >= 0 && a[2].value <= 3) {
        uint64_t sh = 16ULL * uint64_t(a[2].value);
        it->second = (it->second & ~(0xffffULL << sh)) | ((uint64_t(a[1].value) & 0xffffULL) << sh);
      } else {
        consts.erase(v);
      }
      ctrlVals.erase(v);
    } else if (op == "ADDI" && a.size() >= 3 && a[0].virt && a[1].virt && !a[2].virt && a[2].value == 0) {
      unsigned d = unsigned(a[0].value), s = unsigned(a[1].value);
      if (auto it = consts.find(s); it != consts.end()) consts[d] = it->second;
      else consts.erase(d);
      if (auto it = ctrlVals.find(s); it != ctrlVals.end()) ctrlVals[d] = it->second;
      else ctrlVals.erase(d);
    } else if (op == "MOV_SPR2X" && a.size() >= 2 && a[0].virt && !a[1].virt) {
      unsigned d = unsigned(a[0].value);
      consts.erase(d);
      if (a[1].value == 3) {
        ctrlVals[d] = hasPendingCtrl ? CtrlExpr{curKeep, curSet} : CtrlExpr{~0ULL, 0ULL};
      } else {
        ctrlVals.erase(d);
      }
    } else if ((op == "SBITSET0" || op == "SBITSET1") && a.size() >= 2 && a[0].virt && a[1].virt) {
      unsigned d = unsigned(a[0].value), b = unsigned(a[1].value);
      auto cit = ctrlVals.find(d);
      auto bit = consts.find(b);
      if (cit != ctrlVals.end() && bit != consts.end() && bit->second < 64) {
        uint64_t m = 1ULL << bit->second;
        cit->second.keep &= ~m;
        if (op == "SBITSET0") cit->second.set &= ~m;
        else cit->second.set |= m;
      } else {
        ctrlVals.erase(d);
      }
      consts.erase(d);
    } else if ((op == "AND" || op == "OR") && a.size() >= 3 && a[0].virt && a[1].virt && a[2].virt) {
      unsigned d = unsigned(a[0].value), s1 = unsigned(a[1].value), s2 = unsigned(a[2].value);
      bool matched = false;
      for (int swap = 0; swap < 2 && !matched; ++swap) {
        unsigned cv = swap ? s2 : s1, mv = swap ? s1 : s2;
        auto cit = ctrlVals.find(cv);
        auto mit = consts.find(mv);
        if (cit != ctrlVals.end() && mit != consts.end()) {
          uint64_t m = mit->second;
          if (op == "AND") ctrlVals[d] = {cit->second.keep & m, cit->second.set & m};
          else ctrlVals[d] = {cit->second.keep & ~m, cit->second.set | m};
          matched = true;
        }
      }
      if (!matched) ctrlVals.erase(d);
      consts.erase(d);
    } else if (op == "MOV_X2SPR" && a.size() >= 2 && !a[0].virt && a[0].value == 3) {
      if (a[1].virt) {
        auto cit = ctrlVals.find(unsigned(a[1].value));
        if (cit != ctrlVals.end()) {
          hasPendingCtrl = true;
          curKeep = cit->second.keep;
          curSet = cit->second.set;
          ctrlWriteIndices.push_back(i);
          lastGroup = ins.group;
          continue;
        }
      }
      flushChain();
      continue;
    } else {
      // Any other instruction defining a virtual register invalidates its tracked value.
      auto e = effects(op);
      for (unsigned j = 0; j < a.size(); ++j) {
        if (a[j].virt && ((e.defs & (1u << j)) || (!j && isInPlace(op)))) {
          consts.erase(unsigned(a[j].value));
          ctrlVals.erase(unsigned(a[j].value));
        }
      }
    }
  }
  flushChain();

  if (!folds.empty()) {
    std::set<size_t> drop;
    std::unordered_map<size_t, const PendingFold*> replaceMap;
    for (const auto& f : folds) {
      for (size_t k = 0; k + 1 < f.writeIndices.size(); ++k)
        drop.insert(f.writeIndices[k]);
      replaceMap[f.writeIndices.back()] = &f;
    }
    std::vector<Instruction> out;
    out.reserve(fn.body.size());
    for (size_t i = 0; i < fn.body.size(); ++i) {
      if (drop.count(i)) continue;
      if (auto it = replaceMap.find(i); it != replaceMap.end()) {
        const auto& f = *it->second;
        auto vDst = fn.temp();
        if (f.keep == 0) {
          emitConst64(out, vDst, f.set, f.group);
        } else {
          out.push_back({"MOV_SPR2X", {vDst, 3}, f.group});
          if (f.keep != ~0ULL) {
            auto vMask = fn.temp();
            emitConst64(out, vMask, f.keep, f.group);
            out.push_back({"AND", {vDst, vDst, vMask, 3}, f.group});
          }
          if (f.set != 0ULL) {
            auto vOr = fn.temp();
            emitConst64(out, vOr, f.set, f.group);
            out.push_back({"OR", {vDst, vDst, vOr, 3}, f.group});
          }
        }
        out.push_back({"MOV_X2SPR", {3, vDst}, f.group});
      } else {
        out.push_back(std::move(fn.body[i]));
      }
    }
    fn.body.swap(out);
  }

  // Pass 2: Fold ADDI base+imm into LD_IO/ST_IO immediate offset
  // when 0 <= off + imm <= 2047 (and no intervening def of base).
  // Supports both single-use virtual bases (within 16 insns) and multi-use
  // read-only X29 stack-frame base pointers anywhere after X29 initialization.
  {
    std::vector<unsigned> uses(fn.registers, 0);
    std::vector<int> defIdx(fn.registers, -1);
    bool hasX29Def = false;
    size_t lastX29DefIdx = 0;
    std::map<int64_t, size_t> lblPos;
    for (size_t i = 0; i < fn.body.size(); ++i) {
      const auto& ins = fn.body[i];
      if (ins.opcode == "LABEL") {
        lblPos[ins.args.at(0).value] = i;
        continue;
      }
      auto e = effects(ins.opcode);
      bool mod = isInPlace(ins.opcode);
      for (unsigned j = 0; j < ins.args.size(); ++j) {
        bool isDefOnly = (e.defs & (1u << j)) && !(j == 0 && mod);
        bool isAnyDef = (e.defs & (1u << j)) || (j == 0 && mod);
        if (!ins.args[j].virt) {
          if ((e.regs & (1u << j)) && isAnyDef && ins.args[j].value == 29) {
            hasX29Def = true;
            lastX29DefIdx = i;
          }
          continue;
        }
        unsigned v = unsigned(ins.args[j].value);
        if (v >= uses.size()) continue;
        if (isDefOnly) {
          defIdx[v] = (defIdx[v] == -1) ? int(i) : -2;
        } else {
          uses[v]++;
        }
      }
    }
    bool x29SafeAfterInit = true;
    if (hasX29Def) {
      for (size_t i = 0; i < fn.body.size(); ++i) {
        const auto& ins = fn.body[i];
        if (ins.symbolic) {
          auto it = lblPos.find(ins.args.at(0).value);
          if (it != lblPos.end() && it->second < i && it->second <= lastX29DefIdx) {
            x29SafeAfterInit = false;
            break;
          }
        }
      }
    }
    for (size_t i = 0; i < fn.body.size(); ++i) {
      auto& ins = fn.body[i];
      if ((ins.opcode != "LD_IO" && ins.opcode != "ST_IO") || ins.args.size() < 4) continue;
      if (ins.args.size() > 4 && ins.args[4].value) continue;
      if (!ins.args[1].virt || ins.args[2].virt) continue;
      unsigned ptrV = unsigned(ins.args[1].value);
      if (ptrV >= uses.size() || defIdx[ptrV] < 0) continue;
      size_t di = size_t(defIdx[ptrV]);
      if (di >= i) continue;
      const auto& def = fn.body[di];
      if (def.opcode != "ADDI" || def.args.size() < 3 || def.args[2].virt) continue;
      int64_t newOff = ins.args[2].value + def.args[2].value;
      if (newOff < 0 || newOff > 2047) continue;
      // Case A: Multi-use read-only X29 stack-frame address folding.
      if (!def.args[1].virt && def.args[1].value == 29) {
        if (x29SafeAfterInit && (!hasX29Def || di > lastX29DefIdx)) {
          ins.args[1] = def.args[1];
          ins.args[2].value = newOff;
        }
        continue;
      }
      // Case B: Single-use virtual base folding within the same basic block (<= 16 insns).
      if (uses[ptrV] != 1 || i - di > 16 || !def.args[1].virt) continue;
      unsigned baseV = unsigned(def.args[1].value);
      bool clobbered = false;
      for (size_t k = di + 1; k < i; ++k) {
        const auto& mid = fn.body[k];
        if (mid.opcode == "LABEL" || mid.opcode.rfind("JUMP", 0) == 0) { clobbered = true; break; }
        auto me = effects(mid.opcode);
        bool mmod = isInPlace(mid.opcode);
        for (unsigned j = 0; j < mid.args.size(); ++j) {
          if (mid.args[j].virt && unsigned(mid.args[j].value) == baseV &&
              ((me.defs & (1u << j)) || (j == 0 && mmod))) {
            clobbered = true; break;
          }
        }
        if (clobbered) break;
      }
      if (clobbered) continue;
      ins.args[1] = def.args[1];
      ins.args[2].value = newOff;
    }
  }

  // Pass 3: Iterative dead pure instruction elimination (cleans up eliminated
  // CTRL RMW chains, folded ADDI address temps, and dead read-only SPR loads).
  for (unsigned iter = 0; iter < 8; ++iter) {
    std::vector<unsigned> uses(fn.registers, 0);
    for (const auto& ins : fn.body) {
      if (ins.opcode == "LABEL") continue;
      auto e = effects(ins.opcode);
      bool mod = isInPlace(ins.opcode);
      for (unsigned j = 0; j < ins.args.size(); ++j) {
        if (!ins.args[j].virt) continue;
        unsigned v = unsigned(ins.args[j].value);
        if (v >= uses.size()) continue;
        bool isDefOnly = (e.defs & (1u << j)) && !(j == 0 && mod);
        if (!isDefOnly && !(j == 0 && mod && isPureScalarOp(ins))) {
          uses[v]++;
        }
      }
    }
    bool changed = false;
    std::vector<Instruction> out;
    out.reserve(fn.body.size());
    for (auto& ins : fn.body) {
      if (isPureScalarOp(ins) && !ins.args.empty() && ins.args[0].virt) {
        unsigned v = unsigned(ins.args[0].value);
        if (v < uses.size() && uses[v] == 0) {
          changed = true;
          continue;
        }
      }
      out.push_back(std::move(ins));
    }
    fn.body.swap(out);
    if (!changed) break;
  }
}

// Post-RA LDP / STP pairing pass (gated behind --opt-ldp-stp).
// Pairs adjacent or nearby LD_IO.{b32,b64} and ST_IO.{b32,b64} instructions
// within the same basic block that share the same base register and have
// consecutive offsets (+4 for b32, +8 for b64) with the lower offset inside
// the 6-bit signed byte immediate range [-32, 31], when no intervening
// register or memory dependency conflicts.
void pairLdpStp(MachineFunction& fn, const std::vector<unsigned>& regs) {
  auto& code = fn.body;
  if (code.size() < 2) return;
  auto reg = [&](Operand x) -> unsigned {
    return x.virt ? regs.at(x.value) : unsigned(x.value);
  };
  auto isRMW = [](const std::string& op) {
    return op == "MOVK" || op == "SHLI" || op == "SHRI" ||
           op == "SHL" || op == "SHR" || op == "SBITSET0" || op == "SBITSET1" ||
           op == "INSERT" || op == "INSERTI";
  };
  auto isBlockBoundary = [](const Instruction& ins) -> bool {
    const auto& op = ins.opcode;
    if (ins.symbolic || ins.helper >= 0) return true;
    if (op == "LABEL" || op == "END" || op == "PC_TABLE" || op == "VF" ||
        op == "BAR" || op == "DSB" || op.rfind("JUMP", 0) == 0)
      return true;
    return false;
  };
  auto isMemWriteOrSync = [](const Instruction& ins) -> bool {
    const auto& op = ins.opcode;
    if (op == "ST" || op == "ST_IO" || op == "ST_DEV" || op == "STP" ||
        op == "STI_IO_B32" || op == "DCCI" || op == "BAR" || op == "DSB" ||
        op == "VF" || op == "PUSH_PB" || op == "MOV_X2SPR" ||
        op.rfind("SET_", 0) == 0 || op.rfind("WAIT_", 0) == 0 ||
        op.rfind("MOV_", 0) == 0 || op.rfind("ND_DMA", 0) == 0 ||
        op.rfind("LOAD_L1", 0) == 0 || op.rfind("MMAD", 0) == 0 ||
        op.rfind("FIX_L0C", 0) == 0)
      return true;
    return false;
  };
  auto isMemRead = [](const Instruction& ins) -> bool {
    const auto& op = ins.opcode;
    return op == "LD" || op == "LD_IO" || op == "LD_DEV" || op == "LDP" ||
           op == "DC_PRELOADI" || op == "PRELOAD";
  };

  auto regReadWrite = [&](const Instruction& ins, uint32_t& rMask, uint32_t& wMask) -> bool {
    rMask = 0;
    wMask = 0;
    Effects e;
    try { e = effects(ins.opcode); } catch (const std::runtime_error&) { return false; }
    bool rmw = isRMW(ins.opcode);
    for (unsigned j = 0; j < ins.args.size(); ++j) {
      if (!(e.regs & (1u << j))) continue;
      unsigned r = reg(ins.args[j]);
      if (r >= 32) return false;
      bool isDef = (e.defs & (1u << j)) != 0;
      if (isDef || (j == 0 && rmw)) wMask |= (1u << r);
      if (!isDef || (j == 0 && rmw)) rMask |= (1u << r);
    }
    if ((ins.opcode == "LD" || ins.opcode == "ST" || ins.opcode == "LD_IO" ||
         ins.opcode == "ST_IO") && ins.args.size() > 4 && ins.args[4].value) {
      // Post-increment modifies base register (arg 1).
      unsigned base = reg(ins.args[1]);
      if (base < 32) wMask |= (1u << base);
    }
    return true;
  };

  auto isPairableLd = [&](const Instruction& ins, unsigned& dst, unsigned& base,
                          int64_t& off, int64_t& btype, int64_t& ext) -> bool {
    if (ins.opcode != "LD_IO" || ins.args.size() < 4 || ins.helper >= 0) return false;
    if (ins.args.size() >= 5 && ins.args[4].value != 0) return false; // post-inc
    if (ins.args[2].virt || ins.args[3].virt) return false;
    btype = ins.args[3].value;
    if (btype != 2 && btype != 3) return false; // b32 or b64
    ext = (ins.args.size() >= 6 && !ins.args[5].virt) ? ins.args[5].value : 0;
    if (ext != 0 && ext != 1) return false;
    dst = reg(ins.args[0]);
    base = reg(ins.args[1]);
    off = ins.args[2].value;
    return dst < 32 && base < 32;
  };

  auto isPairableSt = [&](const Instruction& ins, unsigned& src, unsigned& base,
                          int64_t& off, int64_t& btype) -> bool {
    if (ins.opcode != "ST_IO" || ins.args.size() < 4 || ins.helper >= 0) return false;
    if (ins.args.size() >= 5 && ins.args[4].value != 0) return false; // post-inc
    if (ins.args[2].virt || ins.args[3].virt) return false;
    btype = ins.args[3].value;
    if (btype != 2 && btype != 3) return false; // b32 or b64
    src = reg(ins.args[0]);
    base = reg(ins.args[1]);
    off = ins.args[2].value;
    return src < 32 && base < 32;
  };

  constexpr size_t kWindow = 16;
  const size_t n = code.size();
  std::vector<bool> erased(n, false);

  size_t bbStart = 0;
  while (bbStart < n) {
    if (isBlockBoundary(code[bbStart])) {
      ++bbStart;
      continue;
    }
    size_t bbEnd = bbStart + 1;
    while (bbEnd < n && !isBlockBoundary(code[bbEnd])) ++bbEnd;

    for (size_t i = bbStart; i < bbEnd; ++i) {
      if (erased[i]) continue;
      unsigned d1 = 0, b1 = 0;
      int64_t off1 = 0, bt1 = 0, ext1 = 0;

      if (isPairableLd(code[i], d1, b1, off1, bt1, ext1)) {
        // Cannot pair if first load overwrites base register.
        if (d1 == b1) continue;
        int64_t width = (bt1 == 3) ? 8 : 4;
        size_t limit = std::min(bbEnd, i + 1 + kWindow);
        uint32_t midRead = 0, midWrite = 0;
        bool memBarrier = false;
        for (size_t j = i + 1; j < limit; ++j) {
          if (erased[j]) continue;
          unsigned d2 = 0, b2 = 0;
          int64_t off2 = 0, bt2 = 0, ext2 = 0;
          bool match = !memBarrier &&
                       isPairableLd(code[j], d2, b2, off2, bt2, ext2) &&
                       b2 == b1 && bt2 == bt1 && ext2 == ext1 && d2 != d1 &&
                       !((midWrite >> b1) & 1u);
          if (match) {
            int64_t lo = std::min(off1, off2);
            if (std::abs(off2 - off1) == width && lo >= -32 && lo <= 31) {
              bool canHoistJ = !(((midRead | midWrite) >> d2) & 1u);
              bool canSinkI = !(((midRead | midWrite) >> d1) & 1u);
              if (canHoistJ || canSinkI) {
                Instruction ldp;
                ldp.opcode = "LDP";
                Operand opLo = (off1 < off2) ? code[i].args[0] : code[j].args[0];
                Operand opHi = (off1 < off2) ? code[j].args[0] : code[i].args[0];
                ldp.args = {opLo, opHi, code[i].args[1], Operand(lo), Operand(bt1), Operand(ext1)};
                ldp.group = canHoistJ ? code[i].group : code[j].group;
                ldp.frameArgument = code[i].frameArgument && code[j].frameArgument;
                if (canHoistJ) {
                  code[i] = std::move(ldp);
                  erased[j] = true;
                } else {
                  code[j] = std::move(ldp);
                  erased[i] = true;
                }
                break;
              }
            }
          }
          if (isMemWriteOrSync(code[j])) {
            memBarrier = true;
            break;
          }
          uint32_t rm = 0, wm = 0;
          if (!regReadWrite(code[j], rm, wm)) break;
          midRead |= rm;
          midWrite |= wm;
          if ((midWrite >> b1) & 1u) break;
        }
      } else if (isPairableSt(code[i], d1, b1, off1, bt1)) {
        int64_t width = (bt1 == 3) ? 8 : 4;
        size_t limit = std::min(bbEnd, i + 1 + kWindow);
        uint32_t midWrite = 0;
        for (size_t j = i + 1; j < limit; ++j) {
          if (erased[j]) continue;
          unsigned d2 = 0, b2 = 0;
          int64_t off2 = 0, bt2 = 0;
          bool match = isPairableSt(code[j], d2, b2, off2, bt2) &&
                       b2 == b1 && bt2 == bt1 && !((midWrite >> b1) & 1u);
          if (match) {
            int64_t lo = std::min(off1, off2);
            if (std::abs(off2 - off1) == width && lo >= -32 && lo <= 31) {
              bool canHoistJ = !((midWrite >> d2) & 1u);
              bool canSinkI = !((midWrite >> d1) & 1u);
              if (canHoistJ || canSinkI) {
                Instruction stp;
                stp.opcode = "STP";
                Operand opLo = (off1 < off2) ? code[i].args[0] : code[j].args[0];
                Operand opHi = (off1 < off2) ? code[j].args[0] : code[i].args[0];
                stp.args = {opLo, opHi, code[i].args[1], Operand(lo), Operand(bt1)};
                stp.group = canHoistJ ? code[i].group : code[j].group;
                if (canHoistJ) {
                  code[i] = std::move(stp);
                  erased[j] = true;
                } else {
                  code[j] = std::move(stp);
                  erased[i] = true;
                }
                break;
              }
            }
          }
          // Conservatively stop at any memory op or sync between two stores.
          if (isMemWriteOrSync(code[j]) || isMemRead(code[j])) break;
          uint32_t rm = 0, wm = 0;
          if (!regReadWrite(code[j], rm, wm)) break;
          midWrite |= wm;
          if ((midWrite >> b1) & 1u) break;
        }
      }
    }
    bbStart = bbEnd;
  }

  std::vector<Instruction> out;
  out.reserve(n);
  for (size_t i = 0; i < n; ++i)
    if (!erased[i]) out.push_back(std::move(code[i]));
  code.swap(out);
}
}
