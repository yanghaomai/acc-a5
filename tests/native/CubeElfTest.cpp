#include "Elf.h"
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

using Bytes = std::vector<uint8_t>;

static void require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(what);
}

// Inspect the serialized object without assuming the native writer's section
// order. The compiler reference may have additional data and debug sections.
struct Image {
  Bytes data;
  uint64_t field(size_t pos, unsigned size) const {
    uint64_t value = 0;
    for (unsigned i = 0; i < size; ++i) value |= uint64_t(data.at(pos+i)) << (8*i);
    return value;
  }
  std::string name(size_t pos) const {
    std::string s;
    while (data.at(pos)) s += char(data.at(pos++));
    return s;
  }
  size_t section(const std::string& target) const {
    size_t tab = field(40,8), count = field(60,2), stride = field(58,2);
    auto strings = field(tab + stride*field(62,2) + 24,8);
    for (size_t i = 0; i < count; ++i) {
      auto p = tab+i*stride;
      if (name(strings+field(p,4)) == target) return p;
    }
    throw std::runtime_error("missing section: "+target);
  }
  void check(const std::string& entry, bool reloc, bool cube) const {
    require(field(16,2)==(reloc ? 1 : 2) && field(18,2)==0x1029,"bad device header");
    require(field(48,4)==((cube || reloc) ? 0x9a0000 : 0x990000),"target flags");
    auto args = section("__CCE_KernelArgSize");
    require(field(args+32,8)==4 && field(field(args+24,8),4)==56,"argument ABI");
    auto meta = section(".ascend.meta."+entry);
    size_t offset = reloc ? 32+8*40 : 0;
    require(field(meta+4,4)==7 && field(meta+32,8)==offset+40,"metadata shape");
    size_t p = field(meta+24,8)+offset;
    for (unsigned tag : {12,7,8,9,10}) {
      unsigned expected = tag==12 ? 1 : tag==8 && cube ? 384 : 0;
      require(field(p,2)==tag && field(p+2,2)==4 && field(p+4,4)==expected,"resource note");
      p+=8;
    }
    auto sym = section(".symtab"); auto strings = field(section(".strtab")+24,8);
    bool resource = false, kernel = false, argSize = false;
    for (size_t i = 0; i < field(sym+32,8); i+=24) {
      auto pos = field(sym+24,8)+i;
      auto s = name(strings+field(pos,4));
      auto target = field(40,8)+field(pos+6,2)*field(58,2);
      if (s==".AIV_Kernel_Type_"+entry)
        resource = target==meta && field(pos+4,1)==1 && field(pos+8,8)==offset && field(pos+16,8)==40;
      if (s==entry) kernel = target==section(".text") && field(pos+4,1)==0x12;
      if (s==entry+"__") argSize = target==args && field(pos+4,1)==0x21;
    }
    require(resource && kernel && argSize,"device symbols");
  }
};

int main(int argc, char** argv) {
  const Bytes code{0,0,0x60,0x41};
  const std::vector<std::string> types{"ptr","ptr","ptr","ptr","ptr","i32","i32","i32"};
  for (auto n : {16,32,64}) {
    auto entry = "cube_mm"+std::to_string(n);
    for (bool reloc : {false,true}) {
      Image{a5::emitElf(entry,code,types,{},reloc,{},true)}.check(entry,reloc,true);
      Image{a5::emitElf(entry,code,types,{},reloc)}.check(entry,reloc,false);
    }
    if (argc>1) {
      std::ifstream input(std::string(argv[1])+"/"+entry+"/kernel.o",std::ios::binary);
      require(input.good(),"missing reference");
      Image{Bytes(std::istreambuf_iterator<char>(input),{})}.check(entry,false,true);
    }
  }
  try {
    a5::emitElf("mixed",code,types,{{"v",code}},false,{},true);
    throw std::runtime_error("accepted a vector helper for a cube-only kernel");
  } catch (const std::invalid_argument&) {}
  std::cout << "Cube ELF checks passed\n";
}
