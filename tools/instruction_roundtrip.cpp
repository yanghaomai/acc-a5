// Read scalar/vector words as printed by llvm-objdump and check every byte.
#include "Isa.h"
#include <iostream>
#include <stdexcept>

int main() {
  char domain;
  std::string word;
  while (std::cin >> domain >> word) {
    if ((domain != 's' && domain != 'v') || (word.size()!=8 && word.size()!=16))
      return 2;
    std::vector<uint8_t> bytes;
    for (size_t i = word.size(); i; i -= 2)
      bytes.push_back(uint8_t(std::stoul(word.substr(i-2,2), nullptr,16)));
    try {
      auto decoded = a5::decode(bytes, domain=='v' ? a5::Domain::Vector : a5::Domain::Scalar);
      if (a5::encode(decoded.opcode,decoded.operands) != bytes)
        throw std::runtime_error("non-reversible encoding");
      std::cout << decoded.opcode << '\n';
    } catch (const std::invalid_argument&) {
      std::cout << "?\n";
    }
  }
}
