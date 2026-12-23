#pragma once

#include <cstdint>
#include <utility>
#include <vector>

namespace llvm {
class Function;
}

namespace a5 {

// Lower an outlined FP32 VF with static UB byte offsets in argument order.
// Returns unpadded vector-thread code and the caller's PUSH_PB slots 1..7.
// Unsupported control flow, dataflow or address ranges throw invalid_argument.
std::pair<std::vector<uint8_t>, std::vector<uint32_t>>
lowerVector(const llvm::Function& fn, const std::vector<uint32_t>& args, bool parameterBase = false);

}  // namespace a5
