#include "Isa.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    std::exit(1);
  }
}

void requireThrows(const std::string& op, const std::vector<int64_t>& args, const std::string& label) {
  bool threw = false;
  try {
    (void)a5::encode(op, args);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, label + " should throw std::invalid_argument");
}

void requireOk(const std::string& op, const std::vector<int64_t>& args, const std::string& label) {
  auto bytes = a5::encode(op, args);
  require(!bytes.empty(), label + " should encode non-empty bytes");
}

}  // namespace

int main() {
  // CMP / CMPI / CMPN / JUMPCMP*: cond must be in 0..5
  for (int64_t c = 0; c <= 5; ++c) {
    requireOk("CMP", {1, 2, c, 0}, "CMP legal cond");
    requireOk("CMPI", {1, 0, c}, "CMPI legal cond");
    requireOk("CMPN", {0, 1, 2, c, 0}, "CMPN legal cond");
    requireOk("JUMPCMP", {0, 1, 2, c, 0}, "JUMPCMP legal cond");
    requireOk("JUMPCMPI", {0, 1, 0, c, 0}, "JUMPCMPI legal cond");
    requireOk("JUMPCMP_IO", {0, 1, 2, c, 0}, "JUMPCMP_IO legal cond");
    requireOk("JUMPCMPI_IO", {0, 1, 0, c, 0}, "JUMPCMPI_IO legal cond");
  }
  for (int64_t bad : {6, 7}) {
    requireThrows("CMP", {1, 2, bad, 0}, "CMP illegal cond");
    requireThrows("CMPI", {1, 0, bad}, "CMPI illegal cond");
    requireThrows("CMPN", {0, 1, 2, bad, 0}, "CMPN illegal cond");
    requireThrows("JUMPCMP", {0, 1, 2, bad, 0}, "JUMPCMP illegal cond");
    requireThrows("JUMPCMPI", {0, 1, 0, bad, 0}, "JUMPCMPI illegal cond");
    requireThrows("JUMPCMP_IO", {0, 1, 2, bad, 0}, "JUMPCMP_IO illegal cond");
    requireThrows("JUMPCMPI_IO", {0, 1, 0, bad, 0}, "JUMPCMPI_IO illegal cond");
  }

  // SHRI / SHR: type must be in {0, 1}
  for (int64_t t : {0, 1}) {
    requireOk("SHRI", {1, 4, t}, "SHRI legal type");
    requireOk("SHR", {1, 2, t}, "SHR legal type");
  }
  requireOk("SHRI", {1, 4}, "SHRI default type=0");
  requireOk("SHR", {1, 2}, "SHR default type=0");
  for (int64_t bad : {2, 3}) {
    requireThrows("SHRI", {1, 4, bad}, "SHRI illegal type");
    requireThrows("SHR", {1, 2, bad}, "SHR illegal type");
  }

  // SHLI / SHL: btype must be 3
  requireOk("SHLI", {1, 4}, "SHLI default btype=3");
  requireOk("SHLI", {1, 4, 3}, "SHLI explicit btype=3");
  requireOk("SHL", {1, 2}, "SHL default btype=3");
  requireOk("SHL", {1, 2, 3}, "SHL explicit btype=3");
  for (int64_t bad : {0, 1, 2}) {
    requireThrows("SHLI", {1, 4, bad}, "SHLI illegal btype");
    requireThrows("SHL", {1, 2, bad}, "SHL illegal btype");
  }

  // MIN / MAX: type != 1 (0, 2, 3 legal; 1 illegal)
  for (int64_t t : {0, 2, 3}) {
    requireOk("MIN", {0, 1, 2, t}, "MIN legal type");
    requireOk("MAX", {0, 1, 2, t}, "MAX legal type");
  }
  requireOk("MIN", {0, 1, 2}, "MIN default type=0");
  requireOk("MAX", {0, 1, 2}, "MAX default type=0");
  requireThrows("MIN", {0, 1, 2, 1}, "MIN illegal type=1");
  requireThrows("MAX", {0, 1, 2, 1}, "MAX illegal type=1");

  return 0;
}
