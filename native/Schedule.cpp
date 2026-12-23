#include "Machine.h"
#include <algorithm>
#include <cstdint>
#include <set>

namespace a5 {
namespace {
struct Node {
  uint32_t read = 0, write = 0;
  unsigned height = 1;
  std::vector<size_t> successors;
  unsigned incoming = 0;
};

// Schedule only side-effect-free integer operations. Control flow, memory,
// events, SPR accesses and the entire PC-relative call group stay pinned.
Node effects(const Instruction& inst, const std::vector<unsigned>& regs) {
  static const std::set<std::string> pure = {
    "MOVI","MOVK","ADD","SUB","MUL","AND","OR","XOR","ADDI","NEG","SBCNT1","CLZ","NOT","ZEROEXT","SIGNEXT"
  };
  Node node;
  if (!pure.count(inst.opcode) || !inst.args[0].virt || inst.args.size() > 3)
    return node;
  auto bit = [&](Operand op) { return uint32_t(1) << regs.at(op.value); };
  node.write = bit(inst.args[0]);
  if (inst.opcode == "MOVK") node.read = node.write;
  for (size_t i = 1; i < inst.args.size(); ++i)
    if (inst.args[i].virt) node.read |= bit(inst.args[i]);
  return node;
}

// An immediate MTE2 -> V wait neither reads nor writes any X register.
// Move only constant formation across that wait, after allocation. Keep the
// signal, PUSH_PB, PC fixup, and all memory operations in their original order.
void overlapParameters(MachineFunction& fn) {
  auto& code = fn.body;
  for (size_t i = 1; i + 2 < code.size(); ++i) {
    const auto& set = code[i-1];
    const auto& wait = code[i];
    if (set.opcode != "SET_FLAGI" || wait.opcode != "WAIT_FLAGI_V" ||
        set.args.size() != 3 || wait.args.size() != 2 ||
        set.args[0].value != 4 || set.args[1].value != 1 ||
        wait.args[0].value != 4 || wait.args[1].value != set.args[2].value)
      continue;
    size_t end = i + 1;
    while (end < code.size()) {
      const auto& op = code[end];
      if (op.symbolic || op.helper >= 0 ||
          (op.opcode != "MOVI" && op.opcode != "MOVK")) break;
      ++end;
    }
    if (end == i + 1 || end == code.size() || code[end].opcode != "PUSH_PB") continue;
    std::rotate(code.begin()+i, code.begin()+i+1, code.begin()+end);
    i = end;
  }
}

// After VF launch, form the GM address and DMA descriptor while the
// vector pipe is still running. Keep the event and PAD write in order
// before the actual store. Only move scalar arithmetic, never a memory
// access or any part of a PC-relative fixup.
void overlapWriteback(MachineFunction& fn, const std::vector<unsigned>& regs) {
  auto& code = fn.body;
  for (size_t i=2; i+1<code.size(); ++i) {
    const auto& set = code[i-1];
    const auto& wait = code[i];
    if (code[i-2].opcode!="VF" || set.opcode!="SET_FLAGI_V" ||
        wait.opcode!="WAIT_FLAGI" || set.args.size()!=2 || wait.args.size()!=3 ||
        set.args[0].value!=5 || wait.args[0].value!=1 || wait.args[1].value!=5 ||
        wait.args[2].value!=set.args[1].value) continue;
    size_t end = i+1, pad = code.size();
    uint32_t protect = 0;
    for (; end<code.size(); ++end) {
      const auto& op = code[end];
      if (op.helper>=0 || op.symbolic) break;
      if (op.opcode=="MOV_X2SPR" && op.args.size()==2 && op.args[0].value==70 &&
          op.args[1].virt && !protect) {
        pad = end;
        protect = uint32_t(1) << regs.at(op.args[1].value);
        continue;
      }
      auto writes = effects(op,regs).write;
      if (op.opcode=="SHLI" && op.args.at(0).virt)
        writes = uint32_t(1) << regs.at(op.args[0].value);
      if (!writes || (writes & protect)) break;
    }
    if (end==code.size() || code[end].opcode!="MOV_UB_TO_OUT_ALIGN_V2") continue;
    if (pad<end) std::rotate(code.begin()+pad,code.begin()+pad+1,code.begin()+end);
    std::rotate(code.begin()+i,code.begin()+i+1,code.begin()+end-(pad<end));
    i = end;
  }
}

void scheduleRange(MachineFunction& fn, size_t begin, std::vector<Node>& nodes) {
  if (nodes.size() < 2) return;
  for (size_t i = nodes.size(); i-- > 0;) {
    auto& a = nodes[i];
    for (size_t j = i + 1; j < nodes.size(); ++j) {
      auto& b = nodes[j];
      if (!(a.write & (b.read | b.write)) && !(a.read & b.write)) continue;
      a.successors.push_back(j);
      ++b.incoming;
      a.height = std::max(a.height, 1 + b.height);
    }
  }
  std::vector<Instruction> out;
  uint32_t previous = 0;
  while (out.size() < nodes.size()) {
    size_t best = nodes.size();
    unsigned score = 0;
    for (size_t i = 0; i < nodes.size(); ++i) {
      const auto& n = nodes[i];
      if (n.incoming) continue;
      unsigned rank = n.height + ((previous & n.read) ? 0 : 2);
      if (rank > score) { score = rank; best = i; }
    }
    auto& chosen = nodes.at(best);
    ++chosen.incoming;
    previous = chosen.write;
    out.push_back(std::move(fn.body[begin+best]));
    for (auto s : chosen.successors) --nodes[s].incoming;
  }
  std::move(out.begin(), out.end(), fn.body.begin()+begin);
}
}

void schedule(MachineFunction& fn, const std::vector<unsigned>& regs, bool overlapParams) {
  std::vector<Node> nodes;
  bool inCall = false;
  for (size_t i = 0; i < fn.body.size(); ++i) {
    const auto& inst = fn.body[i];
    if (inst.helper >= 0) inCall = true;
    // Zero-width labels split scheduling regions like physical branches.
    bool barrier = inst.opcode == "LABEL" || inst.symbolic;
    Node node = (inCall || barrier) ? Node{} : effects(inst, regs);
    if (inst.opcode == "VF") inCall = false;
    if (!node.write || nodes.size() == 64) {
      scheduleRange(fn, i - nodes.size(), nodes);
      nodes.clear();
    }
    if (node.write) nodes.push_back(node);
  }
  scheduleRange(fn, fn.body.size() - nodes.size(), nodes);
  if (overlapParams) overlapParameters(fn);
  overlapWriteback(fn,regs);
}
}
