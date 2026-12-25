#pragma once
#include <cstdint>
#include <vector>

namespace a5 {
struct MachineFunction;

struct ScheduleOptions {
  // Legacy VF parameter overlap (MOVI/MOVK across MTE2->V WAIT_FLAGI_V before PUSH_PB).
  bool overlapParams = false;
  // Generalized scalar-wait overlap: hoist independent pure scalar ALU / constant
  // formation / read-only frame-argument loads ahead of WAIT_FLAG* / WAIT_FLAG_DEV* /
  // WAIT_INTRA_BLOCK* instructions.
  bool overlapScalarWaits = false;
  // Cube & cross-core pipe scheduler: DAG list scheduling across scalar ALU,
  // read-only frame loads, independent pipe commands (MTE2/MTE1/M/FIX/MTE3),
  // and early SET_FLAG* / SET_CROSS_CORE / SET_INTRA_BLOCK* wakeups.
  bool earlyPipeSignals = false;
  // Pipe-aware single-pipe BAR scheduling: treat single-pipe BAR <p> (p != PIPE_ALL/PIPE_S)
  // as a PipeOp on pipe p instead of a hard region wall.
  bool pipeAwareBar = false;
  // Aggressive pipe scheduling: prioritize Cube (M), FIX, and MTE3 pipe launches,
  // enlarge scheduling window (64 -> 128) and scalar-wait hoist lookahead (32 -> 64).
  bool optPipeSched = false;
  // Compiler-private positive-offset X29 register spill base (offsets >= spillBase
  // are disjoint from user allocas and all GM/L1/L0/UB PipeOps).
  uint64_t spillBase = ~uint64_t(0);
};

struct ScheduleStats {
  unsigned regionsScheduled = 0;
  unsigned scalarWaitHoists = 0;
  unsigned earlySignalHoists = 0;
  unsigned pipeReorders = 0;
};

void schedule(MachineFunction& fn, const std::vector<unsigned>& regs,
              const ScheduleOptions& options, ScheduleStats* stats = nullptr);
} // namespace a5
