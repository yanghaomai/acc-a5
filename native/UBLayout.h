#pragma once

#include <cstdint>

namespace a5 {
// dav-c310 SIMD, including the AIV side of Cube + AIV kernels. Keep the
// VF stack and compiler workspace above the user-visible UB allocation.
// A concurrent SIMT kernel would need a separate, runtime-dependent limit.
inline constexpr uint32_t ubReservedBytes = 8 * 1024;
inline constexpr uint32_t ubCapacity = 256 * 1024 - ubReservedBytes;
} // namespace a5
