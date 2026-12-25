#pragma once

#include <cstdint>
#include <utility>
#include <stdexcept>
#include <string>
#include <optional>
#include <variant>
#include <vector>

namespace llvm {
class CallInst;
class Function;
class Value;
}

namespace a5 {

struct ParameterBlockOverflow : std::invalid_argument {
  explicit ParameterBlockOverflow(unsigned words=7)
      : std::invalid_argument("VF SSA: PUSH_PB exceeds " + std::to_string(words) + " slots") {}
};

// UB byte offsets and literal bits are words. FP32 caller SSA operands
// remain references until the scalar caller materializes the parameter block.
using VFWord = std::variant<uint32_t, const llvm::Value*>;

// Inclusive unsigned bounds, independent of the parameter ABI.
struct StreamRange { uint64_t min, max; };
StreamRange streamRange(const llvm::Value* value);

using StreamBody = std::pair<std::vector<uint8_t>, std::vector<VFWord>>;
// Only the caller that proves a private two-DMA lifetime may permit
// full-width accesses to unused UB padding.
enum class StreamMode { Exact, Masked, PrivatePadding, Prefetch, FoldShape, HostTrips, LocalPB };
inline bool hostTrips(StreamMode mode) {
  return mode==StreamMode::HostTrips || mode==StreamMode::LocalPB;
}
StreamBody lowerDynamicCopy(const llvm::Function& fn, uint32_t src, uint32_t dst,
                            const llvm::Value* count, StreamMode mode = StreamMode::Exact,
                            bool* identity = nullptr);
std::optional<StreamBody> joinStreams(const llvm::Function& first, const std::vector<VFWord>& a,
                                      const llvm::Function& second, const std::vector<VFWord>& b);

struct VFOptions {
  bool reuseMac = false;
  bool strideFold = true;
  bool forwardReloads = false;
  bool reuseWidened = false;
  bool foldStreams = false;
  bool reuseSelects = false;
  bool reuseBroadcasts = false;
  bool scheduleLoops = false;
  bool scheduleBlocks = false;
  bool nestedLoops = false;
  bool foldMemOffsets = false;
  bool optVfCfg = false;
  bool optVfVag = false;
  unsigned flattenLimit = 65536;
};

// Keep literal and UB slots distinct when sharing code between two buffers.
std::pair<std::vector<uint8_t>, std::vector<VFWord>>
lowerVectorSSAMixed(const llvm::Function& fn, const std::vector<VFWord>& args,
                    bool separateSlots = false, bool multiPB = false, VFOptions options = {});

// Lower a single-block HIVM helper. Arguments are static UB byte offsets.
// The result contains unpadded VF code and the ordered PUSH_PB words.
std::pair<std::vector<uint8_t>, std::vector<uint32_t>>
lowerVectorSSA(const llvm::Function& fn, const std::vector<uint32_t>& args);

// Lower a multi-block or dynamic-pointer HIVM VF helper. Uses hardware VLOOPV2
// for innermost counted loops and SCMP/SCBZI/SJUMPI for general control flow.
std::pair<std::vector<uint8_t>, std::vector<VFWord>>
lowerVectorCFG(const llvm::Function& fn, const std::vector<VFWord>& args,
               const llvm::CallInst* call = nullptr, VFOptions options = {});

}  // namespace a5
