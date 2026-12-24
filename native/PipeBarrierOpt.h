#pragma once
#include <cstdint>

namespace a5 {
struct MachineFunction;

struct BarDowngradeStats {
  unsigned barAllTotal = 0;
  unsigned barAllElided = 0;
  unsigned barAllToSinglePipe = 0;
  unsigned barAllToPipeFlag = 0;    // SET_FLAGI(P->Q) + WAIT_FLAGI(P->Q)
  unsigned barAllToScalarFlag = 0;  // SET_FLAGI(P->S) + WAIT_FLAGI(P->S)
  unsigned barAllKept = 0;
};

// Conservative CFG dataflow pass that elides redundant BAR.ALL instructions
// and downgrades single-pipe BAR.ALL instructions into single-pipe BAR <P>
// or fine-grained SET_FLAGI/WAIT_FLAGI pairs when provably sound.
void downgradeBarAll(MachineFunction& fn, BarDowngradeStats* stats = nullptr);

} // namespace a5
