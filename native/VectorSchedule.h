#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>

namespace a5 {

struct VectorScheduleStats {
  size_t regionsVisited = 0;
  size_t regionsReordered = 0;
  size_t instructionsScheduled = 0;
  size_t instructionsMoved = 0;
  size_t unknownFences = 0;
};

void scheduleVector(std::vector<uint8_t>& code);
void scheduleVectorLoopBody(std::vector<uint8_t>& body,
                            VectorScheduleStats* stats = nullptr);
void scheduleVectorBlocks(std::vector<uint8_t>& code,
                          VectorScheduleStats* stats = nullptr);

} // namespace a5
