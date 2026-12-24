#pragma once
#include "Machine.h"
#include <cstddef>
#include <vector>

namespace a5 {

struct BlockLayoutOptions {
  bool alignHotLoopHeaders = true;
  unsigned maxAlignPadBytes = 32; // <= 32B (8 scalar NOPs)
  size_t alignMaxCodeBytes = 28672; // Skip NOP padding above 28 KiB to avoid L1 ICache cliff bloat
  bool sinkColdLoopBranches = true;
  bool invertCondBranches = true;
  bool emitStats = false;
};

struct BlockLayoutStats {
  unsigned totalBlocks = 0;
  unsigned hotBlocks = 0;
  unsigned coldBlocks = 0;
  unsigned loopCount = 0;
  unsigned alignedHeaders = 0;
  unsigned paddingNops = 0;
  unsigned invertedBranches = 0;
  unsigned eliminatedJumps = 0;
  unsigned insertedJumps = 0;
  size_t hotSpanBeforeBytes = 0;
  size_t hotSpanAfterBytes = 0;
  size_t totalBytesBefore = 0;
  size_t totalBytesAfter = 0;
  bool applied = false;
};

// Reorder basic blocks so hot loops are 100% contiguous and 64B cache-line
// aligned while sinking cold/early-exit blocks to the function tail.
// Must run post-RA / post-schedule and BEFORE assemble() trampoline relaxation.
BlockLayoutStats layoutBlocks(MachineFunction& fn,
                              const std::vector<unsigned>& regs,
                              const BlockLayoutOptions& opts = {});

} // namespace a5
