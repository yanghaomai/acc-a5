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

  // ---- Wave-B B1: Full-ISA scheduleVectorLoopBody + scheduleVectorBlocks ----
  auto join = [](std::initializer_list<Code> parts) {
    Code result;
    for (auto& part : parts) result.insert(result.end(), part.begin(), part.end());
    return result;
  };

  // 1. scheduleVector (groupDivides) no longer treats VEXP/VSUB/VMAX/VMADD/VCVT as Barriers.
  {
    auto loop = encode("VLOOPV2", {64, 5, 1, 1});
    auto div1 = encode("VDIV", {3, 3, 4, 1, 7});
    auto exp1 = encode("VEXP", {5, 3, 1});
    auto sub1 = encode("VSUB", {7, 5, 8, 1, 7});
    auto max1 = encode("VMAX", {9, 7, 10, 1, 7});
    auto div2 = encode("VDIV", {6, 0, 4, 1, 7});
    auto send = encode("SEND", {});
    auto body = join({loop, div1, exp1, sub1, max1, div2, send});
    scheduleVector(body);
    require(body == join({loop, div1, div2, exp1, sub1, max1, send}),
            "VDIV should pass independent VEXP/VSUB/VMAX without false barrier");
  }

  // 2. Full-ISA list scheduling interleaves independent VLD + VEXP/VSQRT/VMADD/VCVT chains.
  {
    auto ld0  = encode("VLDI", {0, 32, 0, 0, 0});
    auto exp0 = encode("VEXP", {1, 0, 1});
    auto sub0 = encode("VSUB", {2, 1, 10, 1, 7});
    auto cvt0 = encode("VCVT_F32_BF16", {3, 2, 1, 0, 0, 0});
    auto ld1  = encode("VLDI", {4, 33, 0, 0, 0});
    auto sq1  = encode("VSQRT", {5, 4, 1});
    auto max1 = encode("VMAX", {6, 5, 11, 1, 7});
    auto cvt1 = encode("VCVT_F32_BF16", {7, 6, 1, 0, 0, 0});
    auto body = join({ld0, exp0, sub0, cvt0, ld1, sq1, max1, cvt1});
    VectorScheduleStats stats;
    scheduleVectorLoopBody(body, &stats);
    require(stats.unknownFences == 0, "unexpected unknown fences on full-ISA chain");
    require(stats.regionsReordered == 1 && stats.instructionsMoved > 0,
            "expected VLD/VEXP/VSQRT/VSUB/VMAX/VCVT chains to interleave");
    // Both loads must be hoisted before their respective transcendentals,
    // and ld1 must be issued before exp0 finishes (at index 1).
    auto first = decode({body.begin(), body.begin() + 4}, Domain::Vector);
    auto second = decode({body.begin() + 4, body.begin() + 8}, Domain::Vector);
    require(first.opcode == "VLDI" && second.opcode == "VLDI",
            "expected both independent VLDIs to issue back-to-back first");
  }

  // 3. Read-modify-write safety for VMADD_F32 / VMULA_F32 / VAXPY_F32 (vd is read & written).
  {
    auto ld0  = encode("VLDI", {0, 32, 0, 0, 0});
    auto mad  = encode("VMADD_F32", {0, 1, 2, 1}); // reads & writes V0
    auto mov0 = encode("VMOV", {3, 0});            // reads V0 after VMADD
    auto body = join({ld0, mad, mov0});
    auto orig = body;
    scheduleVectorLoopBody(body);
    require(body == orig, "VMADD_F32 RMW dependency on vd must be preserved");

    // WAR on vd: earlier reader of V4 must stay before VMULA_F32 writing V4.
    auto use4 = encode("VADD", {5, 4, 6, 1, 7});
    auto mula = encode("VMULA_F32", {4, 7, 8, 1});
    auto body2 = join({use4, mula});
    auto orig2 = body2;
    scheduleVectorLoopBody(body2);
    require(body2 == orig2, "VMULA_F32 WAR on vd must be preserved");
  }

  // 4. Pair-write safety for VINTLV_B32 / VMULL_U32 (writes vd and vd+1).
  {
    auto intlv = encode("VINTLV_B32", {4, 1, 2});    // writes V4, V5
    auto use5  = encode("VADD", {6, 5, 3, 1, 7});    // reads V5
    auto body = join({intlv, use5});
    auto orig = body;
    scheduleVectorLoopBody(body);
    require(body == orig, "VINTLV_B32 pair write (vd+1) RAW must be preserved");

    auto mull = encode("VMULL_U32", {8, 1, 2, 1});   // writes V8, V9
    auto use9 = encode("VSHL_I32", {10, 9, 3, 1});   // reads V9
    auto body2 = join({mull, use9});
    auto orig2 = body2;
    scheduleVectorLoopBody(body2);
    require(body2 == orig2, "VMULL_U32 pair write (vd+1) RAW must be preserved");
  }

  // 5. UB load/store aliasing safety: never reorder load across store or store across store.
  {
    auto st0 = encode("VSTI", {0, 32, 0, 1, 0, 0});
    auto ld1 = encode("VLDI", {4, 33, 0, 0, 0}); // distinct base reg, still conservatively ordered
    auto body = join({st0, ld1});
    auto orig = body;
    scheduleVectorLoopBody(body);
    require(body == orig, "VLDI must not hoist across earlier VSTI");

    auto ld0 = encode("VLDI", {0, 32, 0, 0, 0});
    auto st1 = encode("VSTI", {4, 33, 0, 1, 0, 0});
    auto body2 = join({ld0, st1});
    auto orig2 = body2;
    scheduleVectorLoopBody(body2);
    require(body2 == orig2, "VSTI must not move before earlier VLDI");
  }

  // 6. Per-BB scheduling (scheduleVectorBlocks) schedules within BBs and never crosses CF.
  {
    // BB0: two independent VLDI->VEXP chains, then SCBZI_U32_NE +5 (to BB2),
    // BB1: two independent VLDI->VSQRT chains, then SJUMPI +2 (to SEND),
    // BB2: VADD + SEND.
    auto ld0  = encode("VLDI", {0, 32, 0, 0, 0});
    auto exp0 = encode("VEXP", {1, 0, 1});
    auto ld1  = encode("VLDI", {2, 33, 0, 0, 0});
    auto exp1 = encode("VEXP", {3, 2, 1});
    auto br   = encode("SCBZI_U32_NE", {64, 6}); // skips BB1 (5 words) to BB2
    auto ld2  = encode("VLDI", {4, 34, 0, 0, 0});
    auto sq2  = encode("VSQRT", {5, 4, 1});
    auto ld3  = encode("VLDI", {6, 35, 0, 0, 0});
    auto sq3  = encode("VSQRT", {7, 6, 1});
    auto jmp  = encode("SJUMPI", {2});           // skips BB2 (1 word) to SEND
    auto add2 = encode("VADD", {8, 1, 3, 1, 7});
    auto send = encode("SEND", {});

    auto prog = join({ld0, exp0, ld1, exp1, br, ld2, sq2, ld3, sq3, jmp, add2, send});
    VectorScheduleStats stats;
    scheduleVectorBlocks(prog, &stats);
    require(stats.regionsReordered == 2, "expected both BB0 and BB1 to be reordered");
    require(prog == join({ld0, ld1, exp0, exp1, br, ld2, ld3, sq2, sq3, jmp, add2, send}),
            "per-BB scheduling must interleave within BBs and never cross branches");
  }

  // 7. CHISTV2 is a read-modify-write on vd: dependent CHISTV2 + VSTI must not reorder.
  {
    auto ch0 = encode("CHISTV2", {0, 2, 0, 0});
    auto ch1 = encode("CHISTV2", {0, 3, 0, 0});
    auto st0 = encode("VSTI", {0, 32, 0, 1, 1, 0});
    auto send = encode("SEND", {});
    unchanged(join({ch0, ch1, st0, send}));
  }

  // 8. Direction #2: Realistic Ascend 950DT Vector latencies prioritize longer
  //    VEXP/VSQRT (16c) + VGATHER (14c) chains over short VADD (4c) chains,
  //    while strictly preserving UB load/store and SCBZI boundaries.
  {
    auto add0 = encode("VADD", {10, 11, 12, 1, 7});
    auto add1 = encode("VADD", {13, 10, 14, 1, 7});
    auto gath = encode("VGATHERB", {0, 32, 1, 1});
    auto exp0 = encode("VEXP", {2, 0, 1});
    auto br   = encode("SCBZI_U32_NE", {64, 2});
    auto st0  = encode("VSTI", {2, 33, 0, 1, 0, 0});
    auto send = encode("SEND", {});
    auto prog = join({add0, add1, gath, exp0, br, st0, send});
    scheduleVectorBlocks(prog);
    auto first = decode({prog.begin(), prog.begin() + 4}, Domain::Vector);
    auto atBr  = decode({prog.begin() + 16, prog.begin() + 20}, Domain::Vector);
    auto atSt  = decode({prog.begin() + 20, prog.begin() + 24}, Domain::Vector);
    require(first.opcode == "VGATHERB",
            "high-latency VGATHERB->VEXP chain must fire before short independent VADD chain");
    require(atBr.opcode == "SCBZI_U32_NE" && atSt.opcode == "VSTI",
            "SCBZI branch and post-branch VSTI must stay strictly in place");
  }

  std::cout << "VF scheduling checks passed\n";
}
