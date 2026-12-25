#pragma once
#include "Schedule.h"
#include <cstdint>
#include <string>
#include <vector>
#include <utility>

namespace a5 {
using Bytes = std::vector<uint8_t>;
using Helpers = std::vector<std::pair<std::string, Bytes>>;

struct Operand {
  int64_t value;
  bool virt;
  Operand(int64_t field) : value(field), virt(false) {}
  static Operand reg(unsigned id) { Operand r(id); r.virt = true; return r; }
};

struct Instruction {
  std::string opcode;
  std::vector<Operand> args;
  unsigned group;
  int helper = -1;
  bool symbolic = false;
  bool frameArgument = false; // Read-only launch argument, selected from the ABI.
};

// All operations belonging to one selection group have overlapping lifetimes.
// This permits two-address instructions without early clobbering their inputs.
struct MachineFunction {
  std::vector<Instruction> body;
  Helpers helpers;
  Bytes pool; // read-only DMA constants, aligned after the last helper
  std::vector<Operand> liveOut;
  unsigned registers = 0, group = 0;
  bool rebuiltGroups = false; // Synthetic groups can interrupt an original group.
  void label(unsigned id) { emit("LABEL", {id}); }
  void jump(unsigned id, bool conditional) {
    emit(conditional ? "JUMPCI" : "JUMPI", {id});
    body.back().symbolic = true;
  }
  Operand temp() { return Operand::reg(registers++); }
  void emit(std::string op, std::vector<Operand> args = {}, int helper = -1) {
    body.push_back({std::move(op), std::move(args), group, helper});
  }
};

void simplify(MachineFunction&, bool reuseCubeDescriptors = false, bool spillSafe = false);
void prunePrologue(MachineFunction&);
std::vector<unsigned> rematerializeScalars(MachineFunction&);
std::vector<unsigned> allocate(const MachineFunction&, bool optRegalloc = false);
std::vector<unsigned> spillAndAllocate(MachineFunction&, uint64_t& stackFrameSize, bool optRegalloc = false, bool optRegallocSplit = false, uint64_t* spillBelowOut = nullptr);
void patchLiterals(MachineFunction&, const std::vector<unsigned>&);
void prefetchFrameLoads(MachineFunction&, const std::vector<unsigned>&);
void reuseFrameLoads(MachineFunction&, std::vector<unsigned>&);
void coalesceScalarCopies(MachineFunction&, const std::vector<unsigned>&);
void forwardRebuilt(MachineFunction&,const std::vector<unsigned>&);
void pruneWordExtensions(MachineFunction&, const std::vector<unsigned>&);
void optimizeScalarPostRA(MachineFunction&, const std::vector<unsigned>&, bool optConstReuse = false, uint64_t spillBase = ~uint64_t(0));
void pairLdpStp(MachineFunction&, const std::vector<unsigned>&);
void schedule(MachineFunction&, const std::vector<unsigned>&, bool overlapParams = false);
Bytes assemble(const MachineFunction&, const std::vector<unsigned>&, bool relaxLongBranches = false);
}
