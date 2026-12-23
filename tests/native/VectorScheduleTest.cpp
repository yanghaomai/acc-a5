#include "VectorSchedule.h"
#include "Isa.h"
#include <algorithm>
#include <iostream>
#include <stdexcept>

using namespace a5;
using Code = std::vector<uint8_t>;

static void require(bool condition, const char* msg) {
  if (!condition) throw std::runtime_error(msg);
}

static Code pack(const std::vector<uint32_t>& words) {
  Code result;
  for (auto x : words)
    for (int bit = 0; bit < 32; bit += 8) result.push_back(uint8_t(x>>bit));
  return result;
}
static void unchanged(Code bytes) {
  auto before = bytes;
  scheduleVector(bytes);
  require(bytes==before,"unsafe reorder");
}

int main() {
  // Two dependent integer chains sharing V2 and a predicate. Raw words
  // come from the Liger reduction helper in the A5 device disassembly.
  std::vector<uint32_t> words = {
    0x82040155,0x801a2550,0x82282550,0x842a2550,0x060800d8,0x081000d8,0x84140155,
    0x8a404950,0x8a518aa8,0x8a51caaa,0x8a510aa9,0x86542a81,0x88008d52,
    0x84304950,0x84218aa8,0x8421caaa,0x84210aa9,0x88242a81,0x80007152,
    0x80088b82,0x40100216,0xc0000017};
  auto code = pack(words);
  scheduleVector(code);
  std::vector<uint32_t> expected;
  for (unsigned i : {4,5,0,1,2,3,6,7,13,8,14,9,15,10,16,11,17,12,18,19,20,21})
    expected.push_back(words[i]);
  require(code==pack(expected),"missing load hoist or integer chain interleaving");
  unchanged(code);
  unchanged(pack({words[0],words[1],words[4]|32u,words.back()})); // post-increment
  unchanged(pack({words[0],words[1],words[20],words[4],words.back()})); // store
  unchanged(pack({words[0],words[1],0x00080018,words.back()})); // V0 write after write
  unchanged(pack({words[0],words[1],words[4]})); // missing SEND
  unchanged(pack({words[0],words[1],words[4],0xffffffff,words.back()}));
  unchanged(pack({words[0],words[1],words[4],words.back(),words.back()}));
  unchanged(pack({0xc000001e,words[0],words[1],words[4],words.back()}));
  unchanged({1,2,3});
  // A later compare defines a predicate read by the pending adds.
  Code hazards;
  auto emit = [&](const char* opcode, std::vector<int64_t> args) {
    auto op = encode(opcode,args);
    hazards.insert(hazards.end(),op.begin(),op.end());
  };
  emit("VAND",{0,1,2,1});
  emit("VADDS_I32",{0,0,8,1});
  emit("VCMP_NE_I32",{1,3,4,2});
  emit("SEND",{});
  unchanged(hazards);
  // 04 typed_fp16_max. A masked VMOV is a VSEL whose false input
  // aliases its destination. It must still read the old V4 and P2.
  const std::vector<uint32_t> half = {
    0x820400d5,0x801a24d0,0x820a24d0,0x842824d0,0x06080018,0x08100018,
    0x8a4044d0,0x8a5145a8,0x8a5185aa,0x8a5045a9,0x84542581,0x880088d2,
    0x843044d0,0x842145a8,0x842185aa,0x842045a9,0x86242581,0x80006cd2,
    0x80088702,0x40080106,0xc0000017};
  code = pack(half);
  scheduleVector(code);
  expected.clear();
  for (unsigned i : {4,5,0,1,2,3,6,12,7,13,8,14,9,15,10,16,11,17,18,19,20})
    expected.push_back(half[i]);
  require(code==pack(expected),"missing half-width interleaving");
  unchanged(code);
  unchanged(pack({half[0],half[1],half[4]|32u,half.back()}));
  unchanged(pack({half[0],half[1],half[19],half[4],half.back()}));
  hazards.clear();
  emit("VAND_B16",{0,1,2,1});
  emit("VADDS_I16",{0,0,8,1});
  emit("VCMP_NE_I16",{1,3,4,2});
  emit("SEND",{});
  unchanged(hazards);
  // Independent divisions in a flat hardware loop may be issued before
  // the first result's conversion. No load/store or divide changes order.
  for (int base : {0,12}) {
    auto loop=encode("VLOOPV2",{64,6,1,1});
    auto div=encode("VDIV",{base+3,base+3,base+4,1,7});
    auto next=encode("VDIV",{base+6,base,base+4,1,7});
    auto last=encode("VDIV",{base+4,base+1,base+4,1,7});
    auto convert=encode("VCVT_F32_BF16",{base+5,base+3,1,0,0,0});
    auto store=encode("VSTI",{base+5,36,4,1,7,1});
    auto load=encode("VLDI",{base+5,37,4,14,1});
    auto send=encode("SEND",{});
    auto join=[](std::initializer_list<Code> parts) {
      Code result;
      for (auto& part:parts) result.insert(result.end(),part.begin(),part.end());
      return result;
    };
    auto body=join({loop,div,convert,store,load,next,last,send});
    scheduleVector(body);
    require(body==join({loop,div,next,last,convert,store,load,send}),"missing loop divide grouping");
    unchanged(body);
    auto three=encode("VLOOPV2",{64,3,1,1});
    // Moving a division cannot overwrite an input, read a stale result
    // or clobber a write. Include the predicate and a hard fence.
    for (auto& blocked : {
        encode("VDIV",{base+6,base+5,base+4,1,7}),
        encode("VDIV",{base+5,base,base+4,1,7}),
        encode("VDIV",{base+6,base+3,base+4,1,7})})
      unchanged(join({three,div,convert,blocked,send}));
    auto four=encode("VLOOPV2",{64,4,1,1});
    for (auto& gap : {
        encode("VADD",{base+2,base+6,base+1,1,7}),
        encode("VLDI",{base,34,4,14,1}),
        encode("VSTI",{base+6,36,4,1,7,1}),
        encode("PSET",{1,1,2}),encode("SMEM_BAR_VST_VLD",{})})
      unchanged(join({four,div,convert,gap,next,send}));
    unchanged(join({three,div,convert,store,next,send})); // after body
    unchanged(join({four,div,convert,three,next,last,store,send})); // nested
    unchanged(join({loop,div,convert,next,send})); // truncated
    unchanged(join({div,convert,next,send})); // no loop
  }
  std::cout << "VF scheduling checks passed\n";
}
