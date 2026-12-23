#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace a5 {

// Entry and vector-thread instructions use overlapping bit patterns.
enum class Domain { Auto, Scalar, Vector };

struct Decoded {
  std::string opcode;
  std::vector<int64_t> operands;
  Domain domain;
};

// Field values use the same ordering and units as acc_a5.isa. A signed field
// also accepts its unsigned bit pattern. The byte order is little endian.
std::vector<uint8_t> encode(const std::string& opcode,
                            const std::vector<int64_t>& operands);

// Decode exactly one 4- or 8-byte instruction. Optional fields are included,
// signed immediates sign-extended. Auto rejects ambiguous encodings.
// Both functions throw std::invalid_argument on malformed input.
Decoded decode(const std::vector<uint8_t>& bytes, Domain domain = Domain::Auto);

}  // namespace a5
