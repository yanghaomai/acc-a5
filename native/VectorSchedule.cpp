#include "VectorSchedule.h"
#include "Isa.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace a5 {
namespace {

bool startsWith(std::string_view s, std::string_view prefix) {
  return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

enum class Unit : uint8_t {
  Other = 0,
  Scalar = 1,
  Pred = 2,
  Load = 3,
  Store = 4,
  Valu = 5,
  Vsfu = 6,
};

struct Node {
  uint32_t vRead = 0, vWrite = 0;
  uint8_t pRead = 0, pWrite = 0;
  uint32_t sRead = 0, sWrite = 0;
  bool isLoad = false, isStore = false, isBarrier = false;
  Unit unit = Unit::Valu;
  int latency = 4;
};

enum class ClassifyResult { Ok, ControlFlow, Unknown };

void addV(uint32_t& m, int64_t r) {
  if (r >= 0 && r < 32) m |= (1u << r);
}
void addVPair(uint32_t& m, int64_t r) {
  addV(m, r);
  addV(m, r + 1);
}
void addP(uint8_t& m, int64_t r) {
  if (r >= 0 && r < 8) m |= static_cast<uint8_t>(1u << r);
}
void addPPair(uint8_t& m, int64_t r) {
  addP(m, r);
  addP(m, r + 1);
}
void addSD(uint32_t& m, int64_t r) {
  if (r >= 0 && r < 32) m |= (1u << r);
}
void addSN(uint32_t& m, int64_t sn) {
  if (sn >= 64) {
    int64_t r = (sn - 64) / 2;
    if (r >= 0 && r < 32) m |= (1u << r);
  }
}
void addBase(uint32_t& m, int64_t b) {
  if (b >= 32 && b < 64) m |= (1u << (b - 32));
}

// Full-ISA Vector-domain instruction effect & latency model.
// Models RAW/WAR/WAW on V0..V31, P0..P7, S0..S31, UB load/store ordering,
// and hardware memory/unaligned-state barriers.
ClassifyResult classifyVectorOp(const Decoded& op, Node& nd) {
  const std::string_view s = op.opcode;
  const auto& a = op.operands;

  // Control flow: never schedule across.
  if (startsWith(s, "SJUMP") || startsWith(s, "SCBZ") ||
      startsWith(s, "VLOOP") || s == "SEND")
    return ClassifyResult::ControlFlow;

  // Explicit memory barriers & NOPs.
  if (startsWith(s, "SMEM_BAR_") || s == "SNOP") {
    nd.isBarrier = true;
    nd.latency = 1;
    return ClassifyResult::Ok;
  }

  // ---- Scalar instructions ----
  if (s == "SMOVI" && a.size() >= 2) {
    addSD(nd.sWrite, a[0]);
    nd.latency = 1;
    return ClassifyResult::Ok;
  }
  if (s == "SMOVK" && a.size() >= 3) {
    addSD(nd.sRead, a[0]);
    addSD(nd.sWrite, a[0]);
    nd.latency = 1;
    return ClassifyResult::Ok;
  }
  if (s == "SMOV" && a.size() >= 2) {
    addSD(nd.sWrite, a[0]);
    addSN(nd.sRead, a[1]);
    nd.latency = 1;
    return ClassifyResult::Ok;
  }
  if ((startsWith(s, "SABS_") || startsWith(s, "SNOT_") ||
       s == "SSIGNEXT" || s == "SZEROEXT") && a.size() >= 2) {
    addSD(nd.sWrite, a[0]);
    addSN(nd.sRead, a[1]);
    nd.latency = 1;
    return ClassifyResult::Ok;
  }
  if ((startsWith(s, "SADDI_") || startsWith(s, "SSUBI_") ||
       startsWith(s, "SMULI_") || startsWith(s, "SMULLI_") ||
       startsWith(s, "SSHLI_") || startsWith(s, "SSHRI_")) && a.size() >= 3) {
    addSD(nd.sWrite, a[0]);
    addSN(nd.sRead, a[1]);
    nd.latency = 1;
    return ClassifyResult::Ok;
  }
  if ((startsWith(s, "SADD_") || startsWith(s, "SSUB_") ||
       startsWith(s, "SMUL_") || startsWith(s, "SMULL_") ||
       startsWith(s, "SSHL_") || startsWith(s, "SSHR_") ||
       startsWith(s, "SAND_") || startsWith(s, "SOR_") ||
       startsWith(s, "SXOR_") || startsWith(s, "SCMP_") ||
       startsWith(s, "SEXT_")) && a.size() >= 3) {
    addSD(nd.sWrite, a[0]);
    addSN(nd.sRead, a[1]);
    addSN(nd.sRead, a[2]);
    nd.latency = 1;
    return ClassifyResult::Ok;
  }
  if (startsWith(s, "SLDI_") && a.size() >= 4) {
    addSD(nd.sWrite, a[0]);
    addBase(nd.sRead, a[1]);
    if (a[3] != 0) addBase(nd.sWrite, a[1]);
    nd.isLoad = true;
    nd.latency = 6;
    return ClassifyResult::Ok;
  }
  if (startsWith(s, "SLD_") && a.size() >= 4) {
    addSD(nd.sWrite, a[0]);
    addBase(nd.sRead, a[1]);
    addBase(nd.sRead, a[2]);
    if (a[3] != 0) addBase(nd.sWrite, a[1]);
    nd.isLoad = true;
    nd.latency = 6;
    return ClassifyResult::Ok;
  }
  if (startsWith(s, "SSTI_") && a.size() >= 4) {
    addSD(nd.sRead, a[0]);
    addBase(nd.sRead, a[1]);
    if (a[3] != 0) addBase(nd.sWrite, a[1]);
    nd.isStore = true;
    nd.latency = 2;
    return ClassifyResult::Ok;
  }
  if (startsWith(s, "SST_") && a.size() >= 4) {
    addSD(nd.sRead, a[0]);
    addBase(nd.sRead, a[1]);
    addBase(nd.sRead, a[2]);
    if (a[3] != 0) addBase(nd.sWrite, a[1]);
    nd.isStore = true;
    nd.latency = 2;
    return ClassifyResult::Ok;
  }

  // ---- Predicate instructions ----
  if (s == "PSET" && a.size() >= 3) {
    addP(nd.pWrite, a[0]);
    nd.latency = 2;
    return ClassifyResult::Ok;
  }
  if (s == "PLT" && a.size() >= 3) {
    addP(nd.pWrite, a[0]);
    addSN(nd.sRead, a[1]);
    nd.latency = 2;
    return ClassifyResult::Ok;
  }
  if (s == "PNOT" && a.size() >= 3) {
    addP(nd.pWrite, a[0]);
    addP(nd.pRead, a[1]);
    addP(nd.pRead, a[2]);
    nd.latency = 2;
    return ClassifyResult::Ok;
  }
  if ((s == "PAND" || s == "POR" || s == "PXOR") && a.size() >= 4) {
    addP(nd.pWrite, a[0]);
    addP(nd.pRead, a[1]);
    addP(nd.pRead, a[2]);
    addP(nd.pRead, a[3]);
    nd.latency = 2;
    return ClassifyResult::Ok;
  }
  if ((startsWith(s, "PINTLV_") || startsWith(s, "PDINTLV_")) && a.size() >= 3) {
    addPPair(nd.pWrite, a[0]);
    addP(nd.pRead, a[1]);
    addP(nd.pRead, a[2]);
    nd.latency = 4;
    return ClassifyResult::Ok;
  }
  if ((s == "PPACK" || s == "PUNPACK") && a.size() >= 3) {
    addP(nd.pWrite, a[0]);
    addP(nd.pRead, a[1]);
    nd.latency = 2;
    return ClassifyResult::Ok;
  }
  if (s == "PLDI" && a.size() >= 5) {
    addP(nd.pWrite, a[0]);
    addBase(nd.sRead, a[1]);
    if (a[4] != 0) addBase(nd.sWrite, a[1]);
    nd.isLoad = true;
    nd.unit = Unit::Load;
    nd.latency = 10;
    return ClassifyResult::Ok;
  }
  if (s == "PLDS" && a.size() >= 5) {
    addP(nd.pWrite, a[0]);
    addBase(nd.sRead, a[1]);
    addBase(nd.sRead, a[2]);
    if (a[4] != 0) addBase(nd.sWrite, a[1]);
    nd.isLoad = true;
    nd.unit = Unit::Load;
    nd.latency = 10;
    return ClassifyResult::Ok;
  }
  if (s == "PSTI" && a.size() >= 5) {
    addP(nd.pRead, a[0]);
    addBase(nd.sRead, a[1]);
    if (a[4] != 0) addBase(nd.sWrite, a[1]);
    nd.isStore = true;
    nd.latency = 2;
    return ClassifyResult::Ok;
  }
  if (s == "PSTS" && a.size() >= 5) {
    addP(nd.pRead, a[0]);
    addBase(nd.sRead, a[1]);
    addBase(nd.sRead, a[2]);
    if (a[4] != 0) addBase(nd.sWrite, a[1]);
    nd.isStore = true;
    nd.latency = 2;
    return ClassifyResult::Ok;
  }
  if (s == "PLD" && a.size() >= 4) {
    addP(nd.pWrite, a[0]);
    addBase(nd.sRead, a[1]);
    nd.isLoad = true;
    nd.isBarrier = true;
    nd.latency = 8;
    return ClassifyResult::Ok;
  }
  if ((s == "PST" || startsWith(s, "PSTU_")) && a.size() >= 3) {
    addP(nd.pRead, a[0]);
    addBase(nd.sRead, a[1]);
    nd.isStore = true;
    nd.isBarrier = true;
    nd.latency = 2;
    return ClassifyResult::Ok;
  }

  // ---- Vector memory instructions ----
  if (s == "VLDI" && a.size() >= 5) {
    addV(nd.vWrite, a[0]);
    if (a[3] == 19 || a[3] == 1) addV(nd.vWrite, a[0] + 1);
    addBase(nd.sRead, a[1]);
    if (a[4] != 0) addBase(nd.sWrite, a[1]);
    nd.isLoad = true;
    nd.unit = Unit::Load;
    nd.latency = 10;
    return ClassifyResult::Ok;
  }
  if (s == "VLDS" && a.size() >= 5) {
    addV(nd.vWrite, a[0]);
    if (a[3] == 19 || a[3] == 1) addV(nd.vWrite, a[0] + 1);
    addBase(nd.sRead, a[1]);
    addBase(nd.sRead, a[2]);
    if (a[4] != 0) addBase(nd.sWrite, a[1]);
    nd.isLoad = true;
    nd.unit = Unit::Load;
    nd.latency = 10;
    return ClassifyResult::Ok;
  }
  if (s == "VSTI" && a.size() >= 6) {
    addV(nd.vRead, a[0]);
    if (a[4] == 19 || a[4] == 1) addV(nd.vRead, a[0] + 1);
    addBase(nd.sRead, a[1]);
    addP(nd.pRead, a[3]);
    if (a[5] != 0) addBase(nd.sWrite, a[1]);
    nd.isStore = true;
    nd.unit = Unit::Store;
    nd.latency = 2;
    return ClassifyResult::Ok;
  }
  if (s == "VSTS" && a.size() >= 6) {
    addV(nd.vRead, a[0]);
    if (a[3] == 19 || a[3] == 1) addV(nd.vRead, a[0] + 1);
    addBase(nd.sRead, a[1]);
    addBase(nd.sRead, a[2]);
    addP(nd.pRead, a[4]);
    if (a[5] != 0) addBase(nd.sWrite, a[1]);
    nd.isStore = true;
    nd.unit = Unit::Store;
    nd.latency = 2;
    return ClassifyResult::Ok;
  }
  if ((startsWith(s, "VGATHER2_") || s == "VGATHERB") && a.size() >= 4) {
    addV(nd.vWrite, a[0]);
    addBase(nd.sRead, a[1]);
    addV(nd.vRead, a[2]);
    addP(nd.pRead, a[3]);
    nd.isLoad = true;
    nd.unit = Unit::Load;
    nd.latency = 14;
    return ClassifyResult::Ok;
  }
  if (startsWith(s, "VSCATTER_") && a.size() >= 4) {
    addV(nd.vRead, a[0]);
    addBase(nd.sRead, a[1]);
    addV(nd.vRead, a[2]);
    addP(nd.pRead, a[3]);
    nd.isStore = true;
    nd.latency = 2;
    return ClassifyResult::Ok;
  }
  if (startsWith(s, "VSSTB_") && a.size() >= 5) {
    addV(nd.vRead, a[0]);
    addBase(nd.sRead, a[1]);
    addBase(nd.sRead, a[2]);
    addP(nd.pRead, a[3]);
    if (a[4] != 0) addBase(nd.sWrite, a[1]);
    nd.isStore = true;
    nd.latency = 2;
    return ClassifyResult::Ok;
  }
  // VAG configures hardware address generators A0..A7 (barrier for VLD/VST).
  if (s == "VAG") {
    nd.isBarrier = true;
    nd.latency = 1;
    return ClassifyResult::Ok;
  }
  // Hardware address-generator vector loads & stores (VLD/VST with A0..A7):
  // do not mutate base scalar reg or A0..A7; ordered against VAG via VAG's
  // isBarrier and against each other via isLoad/isStore.
  if (s == "VLD" && a.size() >= 4) {
    addV(nd.vWrite, a[0]);
    if (a[3] == 19 || a[3] == 1) addV(nd.vWrite, a[0] + 1);
    addSN(nd.sRead, a[1]);
    nd.isLoad = true;
    nd.unit = Unit::Load;
    nd.latency = 10;
    return ClassifyResult::Ok;
  }
  if (s == "VST" && a.size() >= 5) {
    addV(nd.vRead, a[0]);
    if (a[4] == 19 || a[4] == 1) addV(nd.vRead, a[0] + 1);
    addSN(nd.sRead, a[1]);
    addP(nd.pRead, a[3]);
    nd.isStore = true;
    nd.unit = Unit::Store;
    nd.latency = 2;
    return ClassifyResult::Ok;
  }
  if (s == "VSST" && a.size() >= 4) {
    addV(nd.vRead, a[0]);
    addBase(nd.sRead, a[1]);
    nd.isStore = true;
    nd.isBarrier = true;
    nd.latency = 2;
    return ClassifyResult::Ok;
  }
  if (s == "VLDUI" && a.size() >= 4) {
    addV(nd.vWrite, a[0]);
    addBase(nd.sRead, a[2]);
    if (a[3] != 0) addBase(nd.sWrite, a[2]);
    nd.isLoad = true;
    nd.isBarrier = true;
    nd.latency = 8;
    return ClassifyResult::Ok;
  }
  if (s == "VLDUS" && a.size() >= 4) {
    addV(nd.vWrite, a[0]);
    addBase(nd.sRead, a[2]);
    addBase(nd.sRead, a[3]);
    nd.isLoad = true;
    nd.isBarrier = true;
    nd.latency = 8;
    return ClassifyResult::Ok;
  }
  if (s == "VLDU" && a.size() >= 5) {
    addV(nd.vWrite, a[0]);
    addBase(nd.sRead, a[1]);
    addBase(nd.sRead, a[4]);
    nd.isLoad = true;
    nd.isBarrier = true;
    nd.latency = 8;
    return ClassifyResult::Ok;
  }
  if ((s == "VLDA" || s == "VLDAS") && a.size() >= 2) {
    addBase(nd.sRead, a[1]);
    nd.isLoad = true;
    nd.isBarrier = true;
    nd.latency = 4;
    return ClassifyResult::Ok;
  }
  if (s == "VSTUI" && a.size() >= 4) {
    addV(nd.vRead, a[0]);
    addBase(nd.sRead, a[1]);
    if (a[2] != 0) addBase(nd.sWrite, a[1]);
    nd.isStore = true;
    nd.isBarrier = true;
    nd.latency = 2;
    return ClassifyResult::Ok;
  }
  if (s == "VSTUS" && a.size() >= 4) {
    addV(nd.vRead, a[0]);
    addBase(nd.sRead, a[1]);
    addBase(nd.sRead, a[2]);
    nd.isStore = true;
    nd.isBarrier = true;
    nd.latency = 2;
    return ClassifyResult::Ok;
  }
  if (s == "VSTU" && a.size() >= 4) {
    addV(nd.vRead, a[0]);
    addBase(nd.sRead, a[1]);
    nd.isStore = true;
    nd.isBarrier = true;
    nd.latency = 2;
    return ClassifyResult::Ok;
  }
  if ((s == "VSTA" || s == "VSTAI" || s == "VSTAS") && a.size() >= 3) {
    addBase(nd.sRead, a[1]);
    if (s == "VSTAI" && a.size() >= 4 && a[3] != 0) addBase(nd.sWrite, a[1]);
    if (s == "VSTAS" && a.size() >= 4) {
      addBase(nd.sRead, a[2]);
      if (a[3] != 0) addBase(nd.sWrite, a[1]);
    }
    nd.isStore = true;
    nd.isBarrier = true;
    nd.latency = 2;
    return ClassifyResult::Ok;
  }

  // ---- Vector move / broadcast / permute / interleave ----
  if (s == "VMOV" && a.size() >= 2) {
    addV(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    nd.latency = 4;
    return ClassifyResult::Ok;
  }
  if ((startsWith(s, "VCI_") || s == "VBR") && a.size() >= 2) {
    addV(nd.vWrite, a[0]);
    addSN(nd.sRead, a[1]);
    nd.latency = 4;
    return ClassifyResult::Ok;
  }
  if ((s == "VDUPS" || s == "VDUPS_B16" || s == "VDUPS_B8") && a.size() >= 3) {
    addV(nd.vWrite, a[0]);
    addSN(nd.sRead, a[1]);
    addP(nd.pRead, a[2]);
    nd.latency = 4;
    return ClassifyResult::Ok;
  }
  if ((startsWith(s, "VDUP_") || startsWith(s, "VDUPM_")) && a.size() >= 4) {
    addV(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    addP(nd.pRead, a[2]);
    addP(nd.pRead, a[3]);
    nd.latency = 4;
    return ClassifyResult::Ok;
  }
  if ((startsWith(s, "VPACK_") || startsWith(s, "VZUNPACK_")) && a.size() >= 3) {
    addV(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    nd.latency = 6;
    return ClassifyResult::Ok;
  }
  if ((startsWith(s, "VSELR_") || s == "VSELRV2") && a.size() >= 3) {
    addV(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    addV(nd.vRead, a[2]);
    nd.latency = 6;
    return ClassifyResult::Ok;
  }
  if ((startsWith(s, "VINTLV_") || startsWith(s, "VDINTLV_")) && a.size() >= 3) {
    addVPair(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    addV(nd.vRead, a[2]);
    nd.latency = 6;
    return ClassifyResult::Ok;
  }

  // ---- Vector compares ----
  if (startsWith(s, "VCMP_") && a.size() >= 4) {
    addP(nd.pWrite, a[0]);
    addV(nd.vRead, a[1]);
    addV(nd.vRead, a[2]);
    addP(nd.pRead, a[3]);
    nd.latency = 4;
    return ClassifyResult::Ok;
  }
  if (startsWith(s, "VCMPS_") && a.size() >= 4) {
    addP(nd.pWrite, a[0]);
    addV(nd.vRead, a[1]);
    addSN(nd.sRead, a[2]);
    addP(nd.pRead, a[3]);
    nd.latency = 4;
    return ClassifyResult::Ok;
  }

  // ---- Vector reductions with predicate output ----
  if ((startsWith(s, "VCBMAX_") || startsWith(s, "VCBMIN_")) && a.size() >= 4) {
    addV(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    addP(nd.pWrite, a[2]);
    addP(nd.pRead, a[3]);
    nd.unit = Unit::Vsfu;
    nd.latency = 10;
    return ClassifyResult::Ok;
  }

  // ---- Vector carry add/sub ----
  if ((s == "VADDC" || s == "VADDCS" || s == "VSUBC_U32" || s == "VSUBCS_U32") &&
      a.size() >= 5) {
    addV(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    addV(nd.vRead, a[2]);
    addP(nd.pRead, a[3]);
    addP(nd.pWrite, a[4]);
    if (s == "VADDCS" || s == "VSUBCS_U32") addP(nd.pRead, a[4]);
    nd.latency = 4;
    return ClassifyResult::Ok;
  }

  // ---- Vector widening multiply (writes vd, vd+1) ----
  if ((s == "VMULL_I32" || s == "VMULL_U32") && a.size() >= 4) {
    addVPair(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    addV(nd.vRead, a[2]);
    addP(nd.pRead, a[3]);
    nd.latency = 4;
    return ClassifyResult::Ok;
  }

  // ---- Vector read-modify-write ternary (reads and writes vd) ----
  if ((startsWith(s, "VMADD_") || startsWith(s, "VMULA_") ||
       startsWith(s, "VADD3_") || startsWith(s, "VSAD_")) && a.size() >= 4) {
    addV(nd.vRead, a[0]);
    addV(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    addV(nd.vRead, a[2]);
    addP(nd.pRead, a[3]);
    nd.latency = 4;
    return ClassifyResult::Ok;
  }
  if (startsWith(s, "VAXPY_") && a.size() >= 4) {
    addV(nd.vRead, a[0]);
    addV(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    addSN(nd.sRead, a[2]);
    addP(nd.pRead, a[3]);
    nd.latency = 4;
    return ClassifyResult::Ok;
  }
  if (s == "CHISTV2" && a.size() >= 4) {
    addV(nd.vRead, a[0]);
    addV(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    addP(nd.pRead, a[2]);
    nd.latency = 4;
    return ClassifyResult::Ok;
  }

  // ---- Vector immediate shifts / rounds / truncate ----
  if ((startsWith(s, "VSHLI_") || startsWith(s, "VSHRI_") ||
       startsWith(s, "VRNDI_") || s == "VTRC" ||
       s == "VTRC_BF16" || s == "VTRC_F16") && a.size() >= 4) {
    addV(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    addP(nd.pRead, a[3]);
    nd.latency = 4;
    return ClassifyResult::Ok;
  }

  // ---- Vector conversions (all VCVT* have vd=a[0], vn=a[1], pg=a[2]) ----
  if (startsWith(s, "VCVT") && a.size() >= 3) {
    addV(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    addP(nd.pRead, a[2]);
    nd.latency = 4;
    return ClassifyResult::Ok;
  }

  // ---- Vector-scalar binary (vd, vn, sm, pg) ----
  if ((s == "VADDS" || startsWith(s, "VADDS_") ||
       s == "VMULS" || startsWith(s, "VMULS_") ||
       startsWith(s, "VMAXS_") || startsWith(s, "VMINS_") ||
       startsWith(s, "VLRELU_") || startsWith(s, "VRNDS_") ||
       startsWith(s, "VSADDS_") || startsWith(s, "VSHLS_") ||
       startsWith(s, "VSHRS_")) && a.size() >= 4) {
    addV(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    addSN(nd.sRead, a[2]);
    addP(nd.pRead, a[3]);
    nd.latency = 4;
    return ClassifyResult::Ok;
  }

  // ---- Vector binary (vd, vn, vm, pg [, type/round/part]) ----
  if ((s == "VDIV" || startsWith(s, "VDIVF_") || startsWith(s, "VMOD_") ||
       s == "VEXPDIF" || startsWith(s, "VEXPDIF_")) && a.size() >= 4) {
    addV(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    addV(nd.vRead, a[2]);
    addP(nd.pRead, a[3]);
    nd.unit = Unit::Vsfu;
    nd.latency = 16;
    return ClassifyResult::Ok;
  }
  if ((s == "VADD" || s == "VSUB" || s == "VMUL" || s == "VMAX" || s == "VMIN" ||
       s == "VSEL" || startsWith(s, "VSEL_") ||
       s == "VAND" || startsWith(s, "VAND_") ||
       startsWith(s, "VOR_") || startsWith(s, "VXOR_") ||
       startsWith(s, "VSHL_") || startsWith(s, "VSHR_") ||
       startsWith(s, "VABSDIF_") || startsWith(s, "VADIF_") ||
       startsWith(s, "VAVG_") || startsWith(s, "VPRELU_") ||
       startsWith(s, "VRND_") || startsWith(s, "VSADD_") ||
       startsWith(s, "VSSUB_")) && a.size() >= 4) {
    addV(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    addV(nd.vRead, a[2]);
    addP(nd.pRead, a[3]);
    nd.latency = 4;
    return ClassifyResult::Ok;
  }

  // ---- Vector unary / reductions / transcendentals (vd, vn, pg) ----
  if ((s == "VEXP" || startsWith(s, "VEXP_") ||
       s == "VLN" || startsWith(s, "VLN_") ||
       s == "VSQRT" || startsWith(s, "VSQRT_") ||
       startsWith(s, "VREC_")) && a.size() >= 3) {
    addV(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    addP(nd.pRead, a[2]);
    nd.unit = Unit::Vsfu;
    nd.latency = 16;
    return ClassifyResult::Ok;
  }
  if ((s == "VCADD" || startsWith(s, "VCADD_") ||
       s == "VCMAX" || startsWith(s, "VCMAX_") ||
       startsWith(s, "VCMIN_") ||
       startsWith(s, "VCGADD_") || startsWith(s, "VCGMAX_") ||
       startsWith(s, "VCGMIN_") || startsWith(s, "VCPADD_")) && a.size() >= 3) {
    addV(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    addP(nd.pRead, a[2]);
    nd.unit = Unit::Vsfu;
    nd.latency = 10;
    return ClassifyResult::Ok;
  }
  if ((s == "VABS" || startsWith(s, "VABS_") ||
       startsWith(s, "VNEG_") || startsWith(s, "VNOT_") ||
       startsWith(s, "VBCNT_") || startsWith(s, "VCLS_") ||
       s == "VSQZ_B32") && a.size() >= 3) {
    addV(nd.vWrite, a[0]);
    addV(nd.vRead, a[1]);
    addP(nd.pRead, a[2]);
    nd.latency = 4;
    return ClassifyResult::Ok;
  }

  return ClassifyResult::Unknown;
}

// ---- Legacy / -O2 scheduleVector helper (groupDivides + load hoist + int interleave) ----
enum class Kind { Setup, Load, Integer, Divide, Data, Barrier };
struct Word {
  size_t offset;
  Kind kind = Kind::Barrier;
  uint64_t read = 0, write = 0;
};

Word effects(size_t offset, const Decoded& op) {
  const auto& a = op.operands;
  const auto& s = op.opcode;
  auto v = [&](unsigned i) { return uint64_t{1} << a[i]; };
  auto p = [&](unsigned i) { return uint64_t{1} << (32 + a[i]); };
  // No scalar register writes within these regions. Post-increment loads
  // and every store are barriers for non-loop passes, so memory accesses
  // retain program order.
  if (s == "VLDI" && (a[3] == 0 || a[3] == 3) && !a[4])
    return {offset, Kind::Load, 0, v(0)};
  if (s == "PSET" && (a[2] == 1 || a[2] == 2)) return {offset, Kind::Setup, 0, p(0)};
  if ((s == "VDUPS" || s == "VDUPS_B16") && a[3] == 1) return {offset, Kind::Setup, p(2), v(0)};
  if (s == "VAND" || s == "VSEL" || s == "VAND_B16" || s == "VSEL_B16")
    return {offset, Kind::Integer, v(1) | v(2) | p(3), v(0)};
  if (s == "VADDS_I32" || s == "VMINS_I32" || s == "VMAXS_I32" ||
      s == "VADDS_I16" || s == "VMINS_I16" || s == "VMAXS_I16")
    return {offset, Kind::Integer, v(1) | p(3), v(0)};
  if (s == "VCMP_NE_I32" || s == "VCMP_NE_I16")
    return {offset, Kind::Integer, v(1) | v(2) | p(3), p(0)};
  // Only a pure vector divide is allowed to pass Kind::Data instructions.
  // It neither reads nor updates scalar cursors, so post-increments and
  // all UB accesses remain in their original order.
  if (s == "VDIV") return {offset, Kind::Divide, v(1) | v(2) | p(3), v(0)};
  if (s == "VLDI" && (a[3] == 0 || a[3] == 14))
    return {offset, Kind::Data, 0, v(0)};
  if (s == "VSTI" && (a[4] == 2 || a[4] == 7))
    return {offset, Kind::Data, v(0) | p(3), 0};

  // Use the full-ISA classifier so pure vector ops (VEXP, VSQRT, VSUB, VMAX,
  // VMADD, VCVT*, VGATHER2*, etc.) are Kind::Data instead of false Barriers.
  Node nd;
  if (classifyVectorOp(op, nd) == ClassifyResult::Ok &&
      !nd.isBarrier && !nd.isStore && nd.sWrite == 0 &&
      (!nd.isLoad || startsWith(s, "VGATHER2_") || s == "VGATHERB")) {
    uint64_t r = uint64_t(nd.vRead) | (uint64_t(nd.pRead) << 32);
    uint64_t w = uint64_t(nd.vWrite) | (uint64_t(nd.pWrite) << 32);
    return {offset, Kind::Data, r, w};
  }
  return {offset};
}

bool conflict(const Word& a, const Word& b) {
  return (a.write & (b.read | b.write)) || (a.read & b.write);
}

// Issue independent divisions together, leaving the first result's
// consumer chain to fill the latency of the later divisions. Never move
// the first divide earlier towards its own producer. Bound a search by
// the preceding divide and preserve RAW, WAR and WAW dependencies.
void groupDivides(std::vector<Word>& words, size_t begin, size_t end) {
  for (size_t i = begin; i < end; ++i) {
    if (words[i].kind != Kind::Divide) continue;
    size_t j = i;
    while (j > begin) {
      auto& prev = words[j - 1];
      if (prev.kind == Kind::Divide) {
        // The final divide may overwrite an earlier source: it stays
        // after the whole group. Only crossed instructions need WAR checks.
        uint64_t produced = prev.write;
        for (size_t k = j - 1; k > begin && words[k - 1].kind == Kind::Divide; --k)
          produced |= words[k - 1].write;
        if (j < i && (produced & words[j].read) &&
            !(produced & (words[i].read | words[i].write)))
          std::rotate(words.begin() + j, words.begin() + i, words.begin() + i + 1);
        break;
      }
      if (prev.kind == Kind::Barrier || conflict(prev, words[i])) break;
      --j;
    }
  }
}

// Keep the existing order unless an independent instruction can separate
// a producer and its immediate consumer. Never speculate across a barrier.
void interleave(std::vector<Word>& words, size_t begin, size_t end) {
  for (size_t i = begin + 1; i < end; ++i) {
    if (!(words[i - 1].write & words[i].read)) continue;
    for (size_t j = i + 1; j < end; ++j) {
      if (words[i - 1].write & words[j].read) continue;
      bool ready = true;
      for (size_t k = i; k < j; ++k)
        if (conflict(words[k], words[j])) { ready = false; break; }
      if (!ready) continue;
      std::rotate(words.begin() + i, words.begin() + j, words.begin() + j + 1);
      break;
    }
  }
}

// Schedule a single straight-line window of 4-byte Vector instructions [beginWord, endWord).
void scheduleWindow(std::vector<uint8_t>& code, size_t beginWord, size_t endWord,
                    const std::vector<Node>& allNodes, VectorScheduleStats* stats) {
  const size_t n = endWord - beginWord;
  if (n < 2) return;

  std::vector<std::vector<std::pair<size_t, int>>> adj(n);
  std::vector<unsigned> inDeg(n, 0);
  for (size_t i = 0; i < n; ++i) {
    const Node& ni = allNodes[beginWord + i];
    for (size_t j = i + 1; j < n; ++j) {
      const Node& nj = allNodes[beginWord + j];
      bool raw = (ni.vWrite & nj.vRead) ||
                 (ni.pWrite & nj.pRead) ||
                 (ni.sWrite & nj.sRead);
      bool war = (ni.vRead & nj.vWrite) ||
                 (ni.pRead & nj.pWrite) ||
                 (ni.sRead & nj.sWrite);
      bool waw = (ni.vWrite & nj.vWrite) ||
                 (ni.pWrite & nj.pWrite) ||
                 (ni.sWrite & nj.sWrite);
      bool mem = (ni.isStore && (nj.isStore || nj.isLoad)) ||
                 (ni.isLoad && nj.isStore) ||
                 (ni.isBarrier && (nj.isLoad || nj.isStore || nj.isBarrier)) ||
                 ((ni.isLoad || ni.isStore) && nj.isBarrier);
      if (raw || war || waw || mem) {
        int w = raw ? ni.latency : 1;
        adj[i].push_back({j, w});
        ++inDeg[j];
      }
    }
  }

  std::vector<int> height(n, 0);
  for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
    int h = allNodes[beginWord + i].latency;
    for (auto [j, w] : adj[i]) h = std::max(h, w + height[j]);
    height[i] = h;
  }

  std::vector<int> readyCycle(n, 0);
  std::vector<bool> done(n, false);
  std::vector<size_t> order;
  order.reserve(n);
  int cycle = 0;
  Unit lastUnit = Unit::Other;
  for (size_t step = 0; step < n; ++step) {
    size_t best = n;
    int bestStart = 0;
    bool bestDiffUnit = false;
    for (size_t i = 0; i < n; ++i) {
      if (done[i] || inDeg[i] != 0) continue;
      int st = std::max(cycle, readyCycle[i]);
      bool diffUnit = (lastUnit != Unit::Other) &&
                      (allNodes[beginWord + i].unit != lastUnit);
      bool better = false;
      if (best == n || st < bestStart) {
        better = true;
      } else if (st == bestStart) {
        if (height[i] > height[best]) {
          better = true;
        } else if (height[i] == height[best]) {
          if (diffUnit != bestDiffUnit) better = diffUnit;
          else if (i < best) better = true;
        }
      }
      if (better) {
        best = i;
        bestStart = st;
        bestDiffUnit = diffUnit;
      }
    }
    if (best == n) return;
    done[best] = true;
    order.push_back(best);
    lastUnit = allNodes[beginWord + best].unit;
    cycle = bestStart + 1;
    for (auto [j, w] : adj[best]) {
      readyCycle[j] = std::max(readyCycle[j], bestStart + w);
      --inDeg[j];
    }
  }

  size_t moved = 0;
  for (size_t i = 0; i < n; ++i) {
    if (order[i] != i) ++moved;
  }
  if (stats) {
    ++stats->regionsVisited;
    stats->instructionsScheduled += n;
    if (moved > 0) {
      ++stats->regionsReordered;
      stats->instructionsMoved += moved;
    }
  }
  if (moved == 0) return;

  std::vector<uint8_t> original(code.begin() + 4 * beginWord,
                                code.begin() + 4 * endWord);
  for (size_t i = 0; i < n; ++i)
    std::copy_n(original.begin() + 4 * order[i], 4,
                code.begin() + 4 * (beginWord + i));
}

struct EnvStatsReporter {
  bool enabled = false;
  VectorScheduleStats stats;
  EnvStatsReporter() {
    const char* env = std::getenv("A5_VF_SCHED_STATS");
    enabled = (env && env[0] != '\0' && env[0] != '0');
  }
  ~EnvStatsReporter() {
    if (enabled && stats.regionsVisited > 0) {
      std::cerr << "[A5_VF_SCHED_STATS] regions=" << stats.regionsVisited
                << " reordered=" << stats.regionsReordered
                << " insts=" << stats.instructionsScheduled
                << " moved=" << stats.instructionsMoved
                << " unknown_fences=" << stats.unknownFences << "\n";
    }
  }
};

EnvStatsReporter& envStats() {
  static EnvStatsReporter reporter;
  return reporter;
}

void scheduleStraightLineRange(std::vector<uint8_t>& code,
                               size_t beginWord, size_t endWord,
                               const std::vector<Node>& allNodes,
                               VectorScheduleStats* stats) {
  constexpr size_t kMaxWindow = 384;
  for (size_t pos = beginWord; pos < endWord; pos += kMaxWindow) {
    size_t stop = std::min(endWord, pos + kMaxWindow);
    if (stop - pos >= 2)
      scheduleWindow(code, pos, stop, allNodes, stats);
  }
}

} // namespace

void scheduleVector(std::vector<uint8_t>& code) {
  if (code.empty() || code.size() % 4) return;
  std::vector<Word> words;
  std::vector<std::pair<size_t, size_t>> loops;
  words.reserve(code.size() / 4);
  try {
    for (size_t i = 0; i < code.size(); i += 4) {
      auto op = decode({code.begin() + i, code.begin() + i + 4}, Domain::Vector);
      if (op.opcode.rfind("SJUMP", 0) == 0 || op.opcode.rfind("SCBZ", 0) == 0) return;
      if (op.opcode == "VLOOPV2") {
        // Only single-level, explicitly sized bodies. Leave malformed
        // spans, enclosing loops and partial last iterations untouched.
        auto& a = op.operands;
        size_t begin = words.size() + 1;
        if (a[2] != 1 || a[3] != 1 || a[1] <= 0 ||
            (!loops.empty() && words.size() < loops.back().second) ||
            begin + size_t(a[1]) >= code.size() / 4) return;
        loops.emplace_back(begin, begin + size_t(a[1]));
      }
      if ((op.opcode == "SEND") != (i + 4 == code.size())) return;
      words.push_back(effects(i, op));
    }
  } catch (const std::invalid_argument&) {
    return; // Unrecognized encodings might be wider than one word.
  }
  for (auto [begin, end] : loops) groupDivides(words, begin, end);
  for (size_t i = 0; loops.empty() && i < words.size();) {
    if (words[i].kind == Kind::Integer) {
      size_t begin = i++;
      while (i < words.size() && i - begin < 32 && words[i].kind == Kind::Integer) ++i;
      interleave(words, begin, i);
      continue;
    }
    if (words[i].kind == Kind::Load) {
      // Hide UB load latency behind independent mask/constant setup.
      size_t j = i;
      while (j > 0 && words[j - 1].kind == Kind::Setup && !conflict(words[j - 1], words[j])) {
        std::swap(words[j - 1], words[j]);
        --j;
      }
    }
    ++i;
  }
  const auto original = code;
  for (size_t i = 0; i < words.size(); ++i)
    std::copy_n(original.begin() + words[i].offset, 4, code.begin() + 4 * i);
}

void scheduleVectorLoopBody(std::vector<uint8_t>& body,
                            VectorScheduleStats* stats) {
  if (body.size() < 8 || body.size() % 4 != 0) return;
  const size_t n = body.size() / 4;
  std::vector<Node> nodes(n);
  size_t unknownFences = 0;
  try {
    for (size_t i = 0; i < n; ++i) {
      auto op = decode({body.begin() + 4 * i, body.begin() + 4 * i + 4}, Domain::Vector);
      auto res = classifyVectorOp(op, nodes[i]);
      if (res == ClassifyResult::ControlFlow) return;
      if (res == ClassifyResult::Unknown) {
        // Treat unknown non-control-flow instruction as a full fence so
        // surrounding instructions can still be scheduled safely.
        nodes[i].vRead = nodes[i].vWrite = ~0u;
        nodes[i].pRead = nodes[i].pWrite = 0xffu;
        nodes[i].sRead = nodes[i].sWrite = ~0u;
        nodes[i].isBarrier = true;
        nodes[i].latency = 1;
        ++unknownFences;
      }
    }
  } catch (const std::invalid_argument&) {
    return;
  }

  VectorScheduleStats local;
  local.unknownFences = unknownFences;
  scheduleStraightLineRange(body, 0, n, nodes, &local);
  if (stats) {
    stats->regionsVisited += local.regionsVisited;
    stats->regionsReordered += local.regionsReordered;
    stats->instructionsScheduled += local.instructionsScheduled;
    stats->instructionsMoved += local.instructionsMoved;
    stats->unknownFences += local.unknownFences;
  }
  auto& env = envStats();
  if (env.enabled) {
    env.stats.regionsVisited += local.regionsVisited;
    env.stats.regionsReordered += local.regionsReordered;
    env.stats.instructionsScheduled += local.instructionsScheduled;
    env.stats.instructionsMoved += local.instructionsMoved;
    env.stats.unknownFences += local.unknownFences;
  }
}

void scheduleVectorBlocks(std::vector<uint8_t>& code,
                          VectorScheduleStats* stats) {
  if (code.size() < 8 || code.size() % 4 != 0) return;
  const size_t n = code.size() / 4;
  std::vector<Node> nodes(n);
  std::vector<bool> isLeader(n + 1, false);
  std::vector<bool> isCF(n, false);
  isLeader[0] = true;
  isLeader[n] = true;
  size_t unknownFences = 0;

  try {
    for (size_t i = 0; i < n; ++i) {
      auto op = decode({code.begin() + 4 * i, code.begin() + 4 * i + 4}, Domain::Vector);
      const std::string_view s = op.opcode;
      const auto& a = op.operands;
      auto res = classifyVectorOp(op, nodes[i]);
      if (res == ClassifyResult::ControlFlow) {
        isCF[i] = true;
        isLeader[i] = true;
        isLeader[i + 1] = true;
        if (s == "SJUMPI" && !a.empty()) {
          int64_t dst = static_cast<int64_t>(i) + a[0];
          if (dst < 0 || dst > static_cast<int64_t>(n)) return;
          isLeader[static_cast<size_t>(dst)] = true;
        } else if (startsWith(s, "SCBZI_") && a.size() >= 2) {
          int64_t dst = static_cast<int64_t>(i) + a[1];
          if (dst < 0 || dst > static_cast<int64_t>(n)) return;
          isLeader[static_cast<size_t>(dst)] = true;
        } else if (s == "VLOOPV2" && a.size() >= 2) {
          int64_t end = static_cast<int64_t>(i) + 1 + a[1];
          if (a[1] <= 0 || end > static_cast<int64_t>(n)) return;
          isLeader[static_cast<size_t>(end)] = true;
        } else if (s == "SEND") {
          // End of VF thread; already marked as CF boundary.
        } else {
          // Indirect jump (SJUMP) or register-offset branch (SCBZ_*):
          // targets are not statically known, so bail out conservatively.
          return;
        }
      } else if (res == ClassifyResult::Unknown) {
        nodes[i].vRead = nodes[i].vWrite = ~0u;
        nodes[i].pRead = nodes[i].pWrite = 0xffu;
        nodes[i].sRead = nodes[i].sWrite = ~0u;
        nodes[i].isBarrier = true;
        nodes[i].latency = 1;
        ++unknownFences;
      }
    }
  } catch (const std::invalid_argument&) {
    return;
  }

  VectorScheduleStats local;
  local.unknownFences = unknownFences;
  size_t i = 0;
  while (i < n) {
    if (isCF[i]) {
      ++i;
      continue;
    }
    size_t begin = i++;
    while (i < n && !isLeader[i] && !isCF[i]) ++i;
    if (i - begin >= 2)
      scheduleStraightLineRange(code, begin, i, nodes, &local);
  }

  if (stats) {
    stats->regionsVisited += local.regionsVisited;
    stats->regionsReordered += local.regionsReordered;
    stats->instructionsScheduled += local.instructionsScheduled;
    stats->instructionsMoved += local.instructionsMoved;
    stats->unknownFences += local.unknownFences;
  }
  auto& env = envStats();
  if (env.enabled) {
    env.stats.regionsVisited += local.regionsVisited;
    env.stats.regionsReordered += local.regionsReordered;
    env.stats.instructionsScheduled += local.instructionsScheduled;
    env.stats.instructionsMoved += local.instructionsMoved;
    env.stats.unknownFences += local.unknownFences;
  }
}

} // namespace a5
