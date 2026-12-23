#pragma once

#include "VectorSSA.h"
namespace llvm { class CallInst; }

namespace a5 {
// ABI classification is only a dispatch hint. Lowering independently
// validates control flow, data dependencies and memory footprints.
enum class StreamABI { Other, MaskedCopy, TileCopy, IndexedReduction };
StreamABI streamABI(const llvm::Function& fn);
std::pair<std::vector<uint8_t>, std::vector<VFWord>> lowerTileCopy(const llvm::CallInst& call);

// For a dynamic copy the caller proves count in [0, copyUpper] at the call site.
std::pair<std::vector<uint8_t>, std::vector<VFWord>>
lowerWrapper(const llvm::Function& fn, const std::vector<VFWord>& args,
             unsigned copyUpper, bool useLoop);

}  // namespace a5
