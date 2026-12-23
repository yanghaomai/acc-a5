#include "Isa.h"
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>
#include <string>
#include <iostream>

uint64_t run(const std::vector<uint8_t>& elf, int count) {
  uint64_t frame[] = {77, 999, uint32_t(count)};
  uint64_t x[32]{};
  bool cond = false;
  // Device ET_EXEC starts with one ELF64 header and two program headers.
  size_t pc = 64 + 2*56;
  for (unsigned step=0; step<2000 && pc+4<=elf.size(); ++step) {
    auto ins = a5::decode({elf.begin()+pc,elf.begin()+pc+4},a5::Domain::Scalar);
    auto& op = ins.opcode;
    ins.operands.resize(3);
    int d = ins.operands[0], n = ins.operands[1], m = ins.operands[2];
    pc += 4;
    if (op=="MOV_SPR2X" || op=="NOP") continue;
    if (op=="MOVK") x[d]=(x[d] & ~(0xffffULL<<(16*m))) | (uint64_t(n)<<(16*m));
    else if (op=="MOVI") x[d]=n;
    else if (op=="LD_IO" && n==0 && m>=0 && m<=8) x[d]=frame[m/4];
    else if (op=="ADD") x[d]=x[n]+x[m];
    else if (op=="ADDI") x[d]=x[n]+m;
    else if (op=="SIGNEXT") x[d]=int32_t(x[n]);
    else if (op=="ZEROEXT") x[d]=uint32_t(x[n]);
    else if (op=="CMP") cond=m==2 ? int64_t(x[d])<int64_t(x[n]) : int64_t(x[d])>=int64_t(x[n]);
    else if (op=="JUMPI" || op=="JUMPCI") {
      if (op=="JUMPI" || cond) pc += 4*(d-1);
    } else if (op=="MOV_X2SPR" && d==70) return x[n];
    else throw std::runtime_error("unexpected instruction: "+op);
  }
  throw std::runtime_error("missing result or loop did not terminate");
}

int main(int argc,char** argv) {
  if (argc!=2) return 1;
  std::ifstream in(argv[1],std::ios::binary);
  std::vector<uint8_t> bytes(std::istreambuf_iterator<char>(in),{});
  for (int n=-1;n<=50;++n)
    if (run(bytes,n) != (n>0 && n%2 ? 999 : 77)) throw std::runtime_error("PHI mismatch");
  std::cout << "52 loop cases passed\n";
}
