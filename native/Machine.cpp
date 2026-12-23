#include "Machine.h"
#include "Isa.h"
#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <stdexcept>

namespace a5 {
namespace {
// Only integer instructions with a write-only destination may be commoned.
// Unknown operations conservatively clobber all their virtual operands.
bool pure(const Instruction& ins) {
  static const std::set<std::string> allowed = {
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

void simplify(MachineFunction& fn, bool reuseCubeDescriptors) {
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
  fn.body.swap(out);
  // Reusing an earlier result can extend its interval over a pressure peak.
  // Keep the original lowering if the target cannot allocate the new one.
  try { (void)allocate(fn); }
  catch (const std::runtime_error&) { fn.body.swap(out); }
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
  static const std::map<std::string,Effects> table = {
    {"MOVI",{1,1}}, {"MOV_SPR2X",{1,1}}, {"PC_TABLE",{1,1}},
    {"ADDI",{3,1}}, {"SUBI",{3,1}}, {"MULI",{3,1}}, {"SIGNEXT",{3,1}},
    {"ZEROEXT",{3,1}}, {"NOT",{3,1}}, {"NEG",{3,1}}, {"CONV",{3,1}},
    {"SBCNT1",{3,1}}, {"CLZ",{3,1}}, {"LD_IO",{3,1}}, {"LD_DEV",{3,1}},
    {"ADD",{7,1}}, {"SUB",{7,1}}, {"MUL",{7,1}}, {"DIV",{7,1}},
    {"REM",{7,1}}, {"AND",{7,1}}, {"OR",{7,1}}, {"XOR",{7,1}},
    {"MAX",{7,1}}, {"MIN",{7,1}}, {"LD",{7,1}}, {"LDP",{7,3}},
    {"MOVK",{1,0}}, {"SHLI",{1,0}}, {"SHRI",{1,0}}, {"SHL",{3,0}},
    {"SHR",{3,0}}, {"SBITSET0",{3,0}}, {"SBITSET1",{3,0}},
    {"CMP",{3,0}}, {"CMPI",{1,0}}, {"SEL",{7,1}}, {"ST",{7,0}}, {"ST_IO",{3,0}},
    {"ST_DEV",{3,0}}, {"STI_IO_B32",{2,0}}, {"PUSH_PB",{15,0}},
    {"MOV_X2SPR",{2,0}}, {"VF",{1,0}}, {"DCCI",{1,0}}, {"DC_PRELOADI",{1,0}},
    {"SET_FLAG",{4,0}}, {"WAIT_FLAG",{4,0}}, {"SET_FLAG_V",{2,0}},
    {"WAIT_FLAG_V",{2,0}}, {"SET_CROSS_CORE",{2,0}},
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
    {"LABEL",{}}, {"END",{}}, {"BAR",{}}, {"NOP",{}},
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

std::vector<unsigned> color(const MachineFunction& fn, const std::map<int64_t,size_t>& labels) {
  using Set = std::set<unsigned>;
  struct Node { Set use, def, in; size_t branch; bool fall; };
  size_t n = fn.body.size();
  std::vector<Node> nodes(n);
  // Precolor explicit X1..X28 operands. X0 and X29..31 never participate.
  const unsigned count = fn.registers;
  std::vector<Set> graph(count+28);
  std::map<unsigned,Set> groups;
  Set outputs, active;
  auto vertex = [&](Operand a) { return unsigned(a.virt ? a.value : count+a.value-1); };
  for (auto a : fn.liveOut) {
    if (a.virt) active.insert(vertex(a));
    if (a.virt || (a.value>=1 && a.value<=28)) outputs.insert(vertex(a));
  }
  for (size_t i=0; i<n; ++i) {
    const auto& ins = fn.body[i];
    auto& node = nodes[i];
    node.branch = n;
    node.fall = ins.opcode!="END";
    if (ins.symbolic) {
      auto target = labels.find(ins.args.at(0).value);
      if (target==labels.end() || (ins.opcode!="JUMPI" && ins.opcode!="JUMPCI")) pressure();
      node.branch = target->second;
      node.fall = ins.opcode=="JUMPCI";
    } else if (ins.opcode.rfind("JUMP",0)==0) pressure();
    auto mask = effects(ins.opcode);
    if (ins.args.size()>32) pressure();
    for (size_t j=0; j<ins.args.size(); ++j) {
      auto a = ins.args[j];
      if (!a.virt && (!(mask.regs & (1u<<j)) || a.value<1 || a.value>28)) continue;
      auto v = vertex(a);
      (mask.defs & (1u<<j) ? node.def : node.use).insert(v);
      groups[ins.group].insert(v);
      if (a.virt) active.insert(v);
    }
  }
  auto liveAfter = [&](size_t i) {
    const auto& node = nodes[i];
    Set live;
    if (node.fall && i+1<n) live = nodes[i+1].in;
    else if (node.fall || node.branch==n) live = outputs;
    if (node.branch!=n) {
      const auto& target = nodes[node.branch].in;
      live.insert(target.begin(),target.end());
    }
    return live;
  };
  bool changed;
  do {
    changed = false;
    for (size_t i=n; i--;) {
      auto& node = nodes[i];
      auto live = liveAfter(i);
      for (auto d : node.def) live.erase(d);
      live.insert(node.use.begin(),node.use.end());
      if (live.size()>28) pressure();
      if (live!=node.in) {
        node.in.swap(live);
        changed = true;
      }
    }
  } while (changed);

  auto clique = [&](const Set& live) {
    if (live.size()>28) pressure();
    for (auto a : live)
      for (auto b : live) if (a!=b) graph[a].insert(b);
  };
  // A group may include labels or conditional copies. Preserve all
  // intra-group exclusions, even on mutually exclusive CFG paths.
  for (const auto& group : groups) clique(group.second);
  for (size_t i=0; i<n; ++i) {
    // Include dead destinations: a write must not clobber an unrelated
    // live-through value even when its own result is unused.
    auto live = liveAfter(i);
    live.insert(nodes[i].use.begin(),nodes[i].use.end());
    live.insert(nodes[i].def.begin(),nodes[i].def.end());
    clique(live);
  }

  // Saturation degree first, breaking ties by degree and virtual number.
  std::vector<unsigned> phys(count), forbidden(count);
  auto assign = [&](unsigned v, unsigned r) {
    for (auto w : graph[v])
      if (w<count) forbidden[w] |= 1u << r;
  };
  for (unsigned i=0; i<28; ++i) assign(count+i,i+1);
  while (!active.empty()) {
    auto score = [&](unsigned v) {
      return std::make_pair(__builtin_popcount(forbidden[v]),graph[v].size());
    };
    auto best = std::max_element(active.begin(),active.end(),
      [&](unsigned a,unsigned b){return score(a)<score(b);});
    unsigned v = *best, r = 1;
    while (r<=28 && (forbidden[v] & (1u<<r))) ++r;
    if (r>28) pressure();
    phys[v] = r;
    assign(v,r);
    active.erase(best);
  }
  return phys;
}
} // namespace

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
  std::vector<Set> preds(n), writes(n), uses(fn.registers), defs(fn.registers);
  std::map<int64_t,size_t> labels;
  std::map<unsigned,std::vector<unsigned>> groups;
  Set pinned;
  bool helper = false;
  // Only loads from the ABI launch frame are immutable. Other LD_IO
  // instructions may read a UB buffer or an address overwritten by DMA.
  auto fixed = [](Operand a,int64_t v) { return !a.virt && a.value==v; };
  bool frameABI = n>=2 && fn.body[0].opcode=="MOV_SPR2X" && fn.body[1].opcode=="MOVK" &&
                  fn.body[0].args.size()==2 && fn.body[1].args.size()==3 &&
                  fixed(fn.body[0].args[0],0) && fixed(fn.body[0].args[1],4) &&
                  fixed(fn.body[1].args[0],0) && fixed(fn.body[1].args[1],0) &&
                  fixed(fn.body[1].args[2],3);
  for (auto a : fn.liveOut) if (a.virt) pinned.insert(a.value);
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
      if (helper) pinned.insert(v);
      if (mask.defs & 1u<<j) {
        writes[i].insert(v);
        defs[v].insert(ins.group);
      } else {
        uses[v].insert(i);
        if (!j && (ins.opcode=="MOVK" || ins.opcode=="SHLI" || ins.opcode=="SHRI" ||
                   ins.opcode=="SHL" || ins.opcode=="SHR" ||
                   ins.opcode=="SBITSET0" || ins.opcode=="SBITSET1")) {
          writes[i].insert(v);
          defs[v].insert(ins.group);
        }
      }
    }
    if (ins.opcode=="VF") helper = false;
  }
  for (unsigned i=0; i<n; ++i) {
    const auto& ins = fn.body[i];
    if (ins.symbolic) {
      auto it = labels.find(ins.args[0].value);
      if (it==labels.end() || (ins.opcode!="JUMPI" && ins.opcode!="JUMPCI")) pressure();
      preds[it->second].insert(i);
    }
    else if (ins.opcode.rfind("JUMP",0)==0) pressure();
    if (i+1<n && ins.opcode!="JUMPI" && ins.opcode!="END") preds[i+1].insert(i);
  }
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
          defs[a[0].value].size()!=1 || pinned.count(a[0].value)) {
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
    if (sites.size()>(compact ? 8u : 16u) || *sites.rbegin()<=indices.back()+8) continue;
    Set work, seen;
    for (unsigned u : sites) if (fn.body[u].group!=group) work.insert(u);
    if (expensive && work.size()>(compact ? 5u : 2u)) continue;
    while (valid && !work.empty()) {
      unsigned i = *work.begin();
      work.erase(work.begin());
      if (!seen.insert(i).second) continue;
      if (!i || preds[i].empty()) valid=false;
      for (auto p : preds[i]) {
        if (p==indices.back()) continue;
        for (unsigned v : inputs) if (writes[p].count(v)) valid=false;
        work.insert(p);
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
    } else if (pure(ins)) {
      known.at(regs.at(a[0].value))=false;
    } else if (op=="MOVK" || op=="SHLI" || op=="SHRI") {
      if (a[0].virt) known.at(regs.at(a[0].value))=false;
      else known.fill(false);
    } else if ((!readOnly(ins,true) || op=="ST" || op=="ST_IO" || op=="STI_IO_B32") &&
               op!="SET_FLAGI" && op!="WAIT_FLAGI" && op!="SET_FLAGI_V" &&
               op!="WAIT_FLAGI_V" && op!="BAR" && op!="NOP" &&
               op!="SET_INTRA_BLOCKI" && op!="WAIT_INTRA_BLOCKI" &&
               op!="SET_INTRA_BLOCKI_V" && op!="WAIT_INTRA_BLOCKI_V" && op!="MOV_UB_TO_L1") {
      known.fill(false);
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
// Prove the old source dead by finding its next full overwrite locally.
void coalesceScalarCopies(MachineFunction& fn, const std::vector<unsigned>& regs) {
  auto& code = fn.body;
  struct Access { uint32_t read=0, write=0; bool barrier=false; };
  std::vector<Access> access(code.size());
  auto reg = [&](Operand x) { return x.virt ? regs.at(x.value) : unsigned(x.value); };
  bool inCall = false;
  for (size_t i=0; i<code.size(); ++i) {
    const auto& ins = code[i];
    const auto& op = ins.opcode;
    const auto& a = ins.args;
    if ((op.rfind("JUMP",0)==0 && !ins.symbolic) ||
        (op=="MOV_SPR2X" && ins.helper<0 && !a.at(1).value)) return;
    if (ins.helper>=0) inCall = true;
    auto& x = access[i];
    if (inCall || ins.symbolic || op=="LABEL" || op=="END" || op=="PC_TABLE" || op=="VF") {
      x.barrier = true;
      if (op=="VF") inCall = false;
      continue;
    }
    // In-place operations and writeback addresses count as uses, never
    // as proof that the original value dies.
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
  std::vector<bool> deleted(code.size());
  for (size_t i=1; i<code.size(); ++i) {
    const auto& move = code[i];
    if (access[i].barrier || move.opcode!="ADDI" || !pure(move) || move.args[2].value) continue;
    uint32_t src = access[i].read, dst = access[i].write;
    if (src==dst) { deleted[i]=true; access[i]={}; continue; }
    bool dead = false;
    for (size_t k=i+1; k<code.size() && !access[k].barrier; ++k) {
      if (access[k].read & src) break;
      if (access[k].write & src) { dead=true; break; }
    }
    if (!dead) continue;
    for (size_t k=i; k--;) {
      auto& x = access[k];
      if (x.barrier || ((x.read|x.write)&dst) || (x.read&src)) break;
      if (!(x.write&src)) continue;
      if (pure(code[k])) {
        code[k].args[0] = move.args[0];
        x.write = dst;
        deleted[i] = true;
        access[i] = {};
      }
      break;
    }
  }
  size_t end=0;
  for (size_t i=0; i<code.size(); ++i) if (!deleted[i]) {
    if (end!=i) code[end]=std::move(code[i]);
    ++end;
  }
  code.resize(end);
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
        op=="SBITSET0" || op=="SBITSET1") {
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
      "BAR","NOP","SET_FLAGI","WAIT_FLAGI","SET_FLAGI_V","WAIT_FLAGI_V","WAIT_FLAG_DEVI",
      "SET_INTRA_BLOCKI","WAIT_INTRA_BLOCKI","SET_INTRA_BLOCKI_V","WAIT_INTRA_BLOCKI_V",
      "CMPI","ST_DEV","DCCI","DC_PRELOADI","SET_CROSS_CORE",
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

std::vector<unsigned> allocate(const MachineFunction& fn) {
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
  if (fn.rebuiltGroups) return color(fn,labels);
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

Bytes assemble(const MachineFunction& fn, const std::vector<unsigned>& regs) {
  Bytes code;
  std::vector<std::pair<size_t, size_t>> calls, branches, tables;
  std::map<int64_t, size_t> labels;
  for (size_t i = 0; i < fn.body.size(); ++i) {
    const auto& ins = fn.body[i];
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
    const auto& jump = fn.body[i];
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
    auto dst = regs.at(fn.body[i].args.at(0).value);
    auto delta = ((end+31) & ~size_t(31)) - pc;
    if (fn.pool.empty() || delta > 4095)
      throw std::invalid_argument("constant table outside ADDI range");
    auto mov = encode("MOV_SPR2X", {dst,0});
    auto add = encode("ADDI", {dst,dst,int64_t(delta)});
    std::copy(mov.begin(),mov.end(),code.begin()+pc);
    std::copy(add.begin(),add.end(),code.begin()+pc+4);
  }
  for (auto [pc, i] : calls) {
    const auto& fix = fn.body.at(i + 1);
    int64_t delta = offsets.at(fn.body[i].helper) - pc;
    int64_t r = regs.at(fix.args.at(0).value);
    if (delta / 4 > 32767) throw std::runtime_error("VF address out of range");
    auto word = fix.opcode == "ADDI" ? encode("ADDI", {r,r,delta})
                                     : encode("MOVI", {r,delta / 4});
    std::copy(word.begin(), word.end(), code.begin() + pc + 4);
  }
  return code;
}
}
