#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace a5 {

std::vector<unsigned> argumentOffsets(const std::vector<std::string>& argTypes);

// The caller resolves all PC-relative references. Each vector helper begins
// at the next 256-byte boundary, in the order supplied.
std::vector<uint8_t> emitElf(
    const std::string& name, const std::vector<uint8_t>& code,
    const std::vector<std::string>& argTypes,
    const std::vector<std::pair<std::string, std::vector<uint8_t>>>& helpers,
    bool relocatable, const std::vector<uint8_t>& pool = {}, bool cube = false,
    uint32_t stackSize = 0, uint32_t schedMode = 0);

// Combine two standalone, position-independent native EXEC images.
std::vector<uint8_t> emitMixedElf(const std::string& base,
    const std::vector<uint8_t>& aicElf, const std::vector<uint8_t>& aivElf);

} // namespace a5
