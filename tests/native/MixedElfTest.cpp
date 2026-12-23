#include "Elf.h"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

using Bytes = std::vector<uint8_t>;
using namespace a5;

static void check(bool ok) {
  if (!ok) throw std::runtime_error("mixed ELF mismatch");
}

struct Image {
  Bytes b;
  size_t get(size_t off, unsigned n) const {
    size_t v = 0;
    for (unsigned i=0;i<n;++i) v |= size_t(b.at(off+i)) << (8*i);
    return v;
  }
  std::string stringAt(size_t off) const {
    std::string s;
    while (b.at(off)) s += char(b.at(off++));
    return s;
  }
  size_t header(size_t id) const { return get(40,8)+64*id; }
  size_t section(const std::string& name) const {
    size_t strings=get(header(get(62,2))+24,8);
    for (size_t i=1;i<get(60,2);++i)
      if (stringAt(strings+get(header(i),4))==name) return header(i);
    throw std::runtime_error("missing section "+name);
  }
  size_t data(const std::string& name) const { return get(section(name)+24,8); }
  size_t symbol(const std::string& name, unsigned info, const std::string& target, size_t size) const {
    size_t table=data(".symtab"), strings=data(".strtab");
    for (size_t i=0;i<get(section(".symtab")+32,8);i+=24) {
      size_t p=table+i;
      if (stringAt(strings+get(p,4))!=name) continue;
      check(get(p+4,1)==info && header(get(p+6,2))==section(target));
      check(get(p+16,8)==size);
      return get(p+8,8);
    }
    throw std::runtime_error("missing symbol "+name);
  }
  void verify(const std::string& base, size_t cubeSize, size_t vecSize) const {
    check(get(16,2)==2 && get(18,2)==0x1029 && get(48,4)==0x9a0000);
    check(get(section(".text")+48,8)==256 && get(72,8)==data(".text"));
    check(get(96,8)==get(section(".text")+32,8));
    const std::string args="__CCE_KernelArgSize", policy="__CCE_KernelMetaData";
    check(get(section(args)+32,8)==8 && get(data(args),8)==0x3800000038ULL);
    check(get(section(policy)+32,8)==8 && get(data(policy),8)==0x100000001ULL);
    check(symbol("__CCE_Mix_Kernel_Policy",0x21,policy,4)==0);
    for (bool vec : {false,true}) {
      auto name=base+(vec ? "_mix_aiv" : "_mix_aic");
      auto meta=".ascend.meta."+name;
      check(get(section(meta)+32,8)==56);
      size_t p=data(meta);
      check(get(p,8)==0x400040001ULL && get(p+8,8)==0x2000100040003ULL);
      check(get(p+16,4)==0x4000c && get(p+20,4)==(vec ? 2u : 1u));
      check(get(p+24,4)==0x40007 && get(p+28,4)==(vec ? 8192u : 0u));
      check(symbol(".Mix_Kernel_Type_"+name,1,meta,16)==0);
      check(symbol(".AIV_Kernel_Type_"+name,1,meta,40)==16);
      check(symbol(name+"__",0x21,args,4)==(vec ? 4u : 0u));
      check(symbol(name,0x12,".text",vec ? vecSize : cubeSize)==(vec ? 1024u : 0u));
    }
  }
};

int main(int argc,char** argv) {
  const std::vector<std::string> types{"ptr","ptr","ptr","ptr","ptr","i32","i32","i32","i32"};
  for (int n : {32,64}) {
    auto base="cube_mm"+std::to_string(n)+"_dynk";
    auto cubeName=base+"_mix_aic",vecName=base+"_mix_aiv";
    auto vfName=vecName+"_outlined_vf_0";
    Bytes cube(n==32 ? 836 : 916,0x51), vec(264,0x42), vf(n==32 ? 28 : 24,0x33);
    Image c{emitElf(cubeName,cube,types,{},false,{},true)};
    Image v{emitElf(vecName,vec,types,{{vfName,vf}},false)};
    Image image{emitMixedElf(base,c.b,v.b)};
    image.verify(base,cube.size(),vec.size());
    check(image.symbol(vfName+".vector.thread",2,".text",vf.size())==1536);
    for (auto part : {&c,&v}) {
      auto start=part->data(".text"), len=part->get(part->section(".text")+32,8);
      check(std::equal(part->b.begin()+start,part->b.begin()+start+len,
                       image.b.begin()+image.data(".text")+(part==&v ? 1024 : 0)));
    }
    if (argc>1) {
      std::ifstream f(std::string(argv[1])+"/"+base+"/kernel.o",std::ios::binary);
      check(f.good());
      Image{Bytes(std::istreambuf_iterator<char>(f),{})}.verify(base,cube.size(),vec.size());
    }
    auto reject=[&](const Bytes& x,const Bytes& y) {
      try { emitMixedElf(base,x,y); }
      catch (const std::invalid_argument&) { return; }
      throw std::runtime_error("malformed mixed input accepted");
    };
    reject(v.b,c.b);
    reject(c.b,{});
    reject(c.b,emitElf(vecName,vec,{"ptr"},{},false));
    reject(c.b,emitElf(vecName,vec,types,{},true));
    reject(c.b,emitElf("other",vec,types,{},false));
    for (size_t off : {size_t(40),size_t(48),v.data(".ascend.meta."+vecName)+4,
                       v.section(".text")+39,v.section(".strtab")+31,v.section(".symtab")+39}) {
      auto bad=v.b;
      bad.at(off)^=0x80;
      reject(c.b,bad);
    }
    auto pool=emitElf(vecName,vec,types,{{vfName,vf}},false,Bytes(32,0xff));
    Image pooled{emitMixedElf(base,c.b,pool)};
    check(pooled.symbol(".Lacc_a5_constants",1,".text",32)==1568);
  }
  std::cout<<"Mixed ELF checks passed\n";
}
