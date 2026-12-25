#include "Machine.h"
#include "Schedule.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace a5 {
namespace {

enum class Pipe : uint8_t {
  None = 0,
  S = 1,
  V = 2,
  M = 3,
  MTE1 = 4,
  MTE2 = 5,
  MTE3 = 6,
  FIX = 7,
  All = 8,
};

enum class Kind : uint8_t {
  Barrier,
  PureScalar,
  FrameLoad,
  SpillLoad,
  SpillStore,
  MemLoad,
  MemStore,
  PipeOp,
  SetSync,
  WaitSync,
};

constexpr uint64_t kCondBit = uint64_t(1) << 32;

struct OpDesc {
  Kind kind = Kind::Barrier;
  Pipe pipe = Pipe::None;     // For PipeOp
  Pipe srcPipe = Pipe::None;  // For SetSync / WaitSync
  Pipe dstPipe = Pipe::None;  // For SetSync / WaitSync
  uint64_t read = 0;
  uint64_t write = 0;
  unsigned latency = 1;
  bool knownRegs = false;
  bool isSinglePipeBar = false;
  int64_t spillOff = 0;
  int64_t spillWidth = 0;
};

struct Node {
  OpDesc desc;
  size_t origIndex = 0;
  unsigned height = 1;
  std::vector<std::pair<size_t, unsigned>> successors;
  unsigned incoming = 0;
};

Pipe pipeFromId(int64_t id) {
  switch (id) {
    case 0: return Pipe::S;
    case 1: return Pipe::V;
    case 2: return Pipe::M;
    case 3: return Pipe::MTE1;
    case 4: return Pipe::MTE2;
    case 5: return Pipe::MTE3;
    case 10: return Pipe::FIX;
    default: return Pipe::All;
  }
}

bool regBit(Operand op, const std::vector<unsigned>& regs, uint64_t& out) {
  int64_t phys = -1;
  if (op.virt) {
    if (op.value < 0 || size_t(op.value) >= regs.size()) return false;
    phys = regs[size_t(op.value)];
  } else {
    phys = op.value;
  }
  if (phys < 0 || phys >= 32) return false;
  out |= uint64_t(1) << unsigned(phys);
  return true;
}

// Compute physical register read/write bitmasks from operand-slot masks.
// regMask: bits for operand positions that are X registers (even when non-virtual).
// writeOnlyMask: subset of regMask that are pure defs (not read).
// rmwMask: subset of regMask that are both read and written.
bool fillRegs(const Instruction& inst, const std::vector<unsigned>& regs,
              unsigned regMask, unsigned writeOnlyMask, unsigned rmwMask,
              OpDesc& desc) {
  desc.read = 0;
  desc.write = 0;
  for (size_t j = 0; j < inst.args.size(); ++j) {
    const auto& a = inst.args[j];
    const unsigned bit = (j < 32) ? (1u << j) : 0u;
    if (!a.virt && !(regMask & bit)) continue;
    if (writeOnlyMask & bit) {
      if (!regBit(a, regs, desc.write)) return false;
    } else if (rmwMask & bit) {
      if (!regBit(a, regs, desc.read)) return false;
      if (!regBit(a, regs, desc.write)) return false;
    } else {
      if (!regBit(a, regs, desc.read)) return false;
    }
  }
  desc.knownRegs = true;
  return true;
}

// Legacy pure scalar ALU effect classifier (used by default scheduler and overlapWriteback).
OpDesc legacyPureEffects(const Instruction& inst, const std::vector<unsigned>& regs) {
  static const std::set<std::string> pure = {
    "MOVI","MOVK","ADD","SUB","MUL","AND","OR","XOR","ADDI","NEG","SBCNT1","CLZ","NOT","ZEROEXT","SIGNEXT"
  };
  OpDesc d;
  if (inst.symbolic || inst.helper >= 0 || !pure.count(inst.opcode) ||
      inst.args.empty() || !inst.args[0].virt || inst.args.size() > 3)
    return d;
  unsigned rmw = (inst.opcode == "MOVK") ? 1u : 0u;
  unsigned writeOnly = rmw ? 0u : 1u;
  unsigned regMask = (inst.opcode == "MOVI" || inst.opcode == "MOVK") ? 1u : 7u;
  if (!fillRegs(inst, regs, regMask, writeOnly, rmw, d)) return OpDesc{};
  d.kind = Kind::PureScalar;
  d.latency = (inst.opcode == "MUL") ? 3u : 1u;
  return d;
}

// Full ISA-level instruction classification for A5 scalar/Cube/DMA/sync scheduling.
// Unknown opcodes conservatively return Kind::Barrier with knownRegs=false.
OpDesc analyze(const Instruction& inst, const std::vector<unsigned>& regs,
               bool inCall, bool pipeAwareBar = false,
               uint64_t spillBase = ~uint64_t(0)) {
  OpDesc d;
  if (inCall || inst.symbolic || inst.helper >= 0) return d;
  const auto& op = inst.opcode;
  const auto& a = inst.args;

  // 0. Pipe-aware single-pipe BAR <p> (p != PIPE_ALL and p != PIPE_S).
  if (pipeAwareBar && op == "BAR" && a.size() == 1 && !a[0].virt && a[0].value != 6) {
    Pipe p = pipeFromId(a[0].value);
    if (p != Pipe::All && p != Pipe::S && p != Pipe::None) {
      d.kind = Kind::PipeOp;
      d.pipe = p;
      d.read = 0;
      d.write = 0;
      d.latency = 1;
      d.knownRegs = true;
      d.isSinglePipeBar = true;
      return d;
    }
  }

  // 1. Read-only ABI launch argument load (X0 frame slot, tagged by selector).
  if (inst.frameArgument && op == "LD_IO" && a.size() >= 4 &&
      a[0].virt && !a[1].virt && a[1].value == 0) {
    if (fillRegs(inst, regs, 3u, 1u, 0u, d)) {
      d.kind = Kind::FrameLoad;
      d.latency = 10;
      return d;
    }
    return OpDesc{};
  }

  // 2. Pure side-effect-free scalar ALU / constant formation (no flags, no mem, no traps).
  struct PureInfo { unsigned regMask, writeOnly, rmw, latency; };
  static const std::map<std::string, PureInfo> pureTable = {
    {"MOVI",     {1u, 1u, 0u, 1u}},
    {"MOVK",     {1u, 0u, 1u, 1u}},
    {"SHLI",     {1u, 0u, 1u, 1u}},
    {"SHRI",     {1u, 0u, 1u, 1u}},
    {"SHL",      {3u, 0u, 1u, 1u}},
    {"SHR",      {3u, 0u, 1u, 1u}},
    {"SBITSET0", {3u, 0u, 1u, 1u}},
    {"SBITSET1", {3u, 0u, 1u, 1u}},
    {"INSERT",   {3u, 0u, 1u, 1u}},
    {"INSERTI",  {1u, 0u, 1u, 1u}},
    {"ADDI",     {3u, 1u, 0u, 1u}},
    {"SUBI",     {3u, 1u, 0u, 1u}},
    {"MULI",     {3u, 1u, 0u, 4u}},
    {"SIGNEXT",  {3u, 1u, 0u, 1u}},
    {"ZEROEXT",  {3u, 1u, 0u, 1u}},
    {"NOT",      {3u, 1u, 0u, 1u}},
    {"NEG",      {3u, 1u, 0u, 1u}},
    {"ABS",      {3u, 1u, 0u, 1u}},
    {"CONV",     {3u, 1u, 0u, 2u}},
    {"SBCNT0",   {3u, 1u, 0u, 1u}},
    {"SBCNT1",   {3u, 1u, 0u, 1u}},
    {"CLZ",      {3u, 1u, 0u, 1u}},
    {"ADD",      {7u, 1u, 0u, 1u}},
    {"SUB",      {7u, 1u, 0u, 1u}},
    {"MUL",      {7u, 1u, 0u, 4u}},
    {"AND",      {7u, 1u, 0u, 1u}},
    {"OR",       {7u, 1u, 0u, 1u}},
    {"XOR",      {7u, 1u, 0u, 1u}},
    {"MAX",      {7u, 1u, 0u, 1u}},
    {"MIN",      {7u, 1u, 0u, 1u}},
  };
  if (auto it = pureTable.find(op); it != pureTable.end()) {
    if (!a.empty() && a[0].virt && a.size() <= 4) {
      const auto& p = it->second;
      if (fillRegs(inst, regs, p.regMask, p.writeOnly, p.rmw, d)) {
        d.kind = Kind::PureScalar;
        d.latency = p.latency;
        return d;
      }
    }
    return OpDesc{};
  }
  // 2b. Condition-flag writers/readers (CMP/CMPI/SEL): model CONDITION_FLAG via
  //     kCondBit so CMP/SEL chains stay inside the unified Pipe/Scalar DAG
  //     without splitting scheduling windows (JUMPCI remains a hard barrier).
  if (op == "CMP" && a.size() >= 2) {
    if (fillRegs(inst, regs, 3u, 0u, 0u, d)) {
      d.kind = Kind::PureScalar;
      d.write |= kCondBit;
      d.latency = 1;
      return d;
    }
    return OpDesc{};
  }
  if (op == "CMPI" && a.size() >= 1) {
    if (fillRegs(inst, regs, 1u, 0u, 0u, d)) {
      d.kind = Kind::PureScalar;
      d.write |= kCondBit;
      d.latency = 1;
      return d;
    }
    return OpDesc{};
  }
  if (op == "SEL" && a.size() >= 3 && a[0].virt) {
    if (fillRegs(inst, regs, 7u, 1u, 0u, d)) {
      d.kind = Kind::PureScalar;
      d.read |= kCondBit;
      d.latency = 1;
      return d;
    }
    return OpDesc{};
  }

  // 3. Async pipe operations (MTE2, MTE1, M, FIX, MTE3).
  // Realistic Ascend 950DT (dav-c310) multi-pipe latencies so long-latency
  // DMA/Cube issues (and their scalar descriptor setup chains) fire earliest.
  struct PipeInfo { Pipe pipe; unsigned regMask; unsigned latency; };
  static const std::map<std::string, PipeInfo> pipeTable = {
    // MTE2: GM / HCCS -> L1 / UB (highest latency; fire earliest)
    {"MOV_OUT_TO_L1_MULTI_ND2NZ", {Pipe::MTE2, 15u, 48u}},
    {"MOV_OUT_TO_L1_MULTI_DN2NZ", {Pipe::MTE2, 15u, 48u}},
    {"MOV_OUT_TO_L1_ALIGN",       {Pipe::MTE2, 15u, 48u}},
    {"MOV_OUT_TO_L1_ALIGN_V2",    {Pipe::MTE2, 15u, 48u}},
    {"MOV_OUT_TO_L1_V2",          {Pipe::MTE2, 15u, 48u}},
    {"LOAD_OUT_TO_L1_2DV2",       {Pipe::MTE2, 15u, 48u}},
    {"MOV_OUT_TO_UB",             {Pipe::MTE2, 15u, 48u}},
    {"MOV_OUT_TO_UB_ALIGN",       {Pipe::MTE2, 15u, 48u}},
    {"MOV_OUT_TO_UB_ALIGN_V2",    {Pipe::MTE2, 15u, 48u}},
    {"ND_DMA_OUT_TO_UB_B8",       {Pipe::MTE2, 15u, 48u}},
    {"ND_DMA_OUT_TO_UB_B16",      {Pipe::MTE2, 15u, 48u}},
    {"ND_DMA_OUT_TO_UB_B32",      {Pipe::MTE2, 15u, 48u}},
    {"GATHER_OUT_TO_UB_U16",      {Pipe::MTE2, 15u, 52u}},
    {"GATHER_OUT_TO_UB_U32",      {Pipe::MTE2, 15u, 52u}},
    {"GATHER_OUT_TO_UB_U64",      {Pipe::MTE2, 15u, 52u}},
    // MTE1: L1 -> L0A / L0B / BT / FB
    {"LOAD_L1_TO_L0A_2D",           {Pipe::MTE1, 15u, 18u}},
    {"LOAD_L1_TO_L0A_2DV2",         {Pipe::MTE1, 15u, 18u}},
    {"LOAD_L1_TO_L0A_2D_TRANSPOSE", {Pipe::MTE1, 15u, 18u}},
    {"LOAD_L1_TO_L0A_3DV2",         {Pipe::MTE1, 15u, 18u}},
    {"LOAD_L1_TO_L0A_MX_2DV2",      {Pipe::MTE1, 15u, 18u}},
    {"LOAD_L1_TO_L0B_2D",           {Pipe::MTE1, 15u, 18u}},
    {"LOAD_L1_TO_L0B_2DV2",         {Pipe::MTE1, 15u, 18u}},
    {"LOAD_L1_TO_L0B_2D_SP",        {Pipe::MTE1, 15u, 18u}},
    {"LOAD_L1_TO_L0B_2D_TRANSPOSE", {Pipe::MTE1, 15u, 18u}},
    {"LOAD_L1_TO_L0B_3DV2",         {Pipe::MTE1, 15u, 18u}},
    {"LOAD_L1_TO_L0B_MX_2DV2",      {Pipe::MTE1, 15u, 18u}},
    {"MOV_L1_TO_BT",                {Pipe::MTE1, 15u, 16u}},
    {"MOV_L1_TO_FB",                {Pipe::MTE1, 15u, 16u}},
    {"MOV_L1_TO_FB_V2",             {Pipe::MTE1, 15u, 16u}},
    // M: Cube matrix multiply
    {"MMAD",    {Pipe::M, 15u, 28u}},
    {"MMAD_MX", {Pipe::M, 15u, 32u}},
    // FIX: L0C -> GM / UB / L1
    {"FIX_L0C_TO_OUT", {Pipe::FIX, 15u, 28u}},
    {"FIX_L0C_TO_UB",  {Pipe::FIX, 15u, 20u}},
    {"FIX_L0C_TO_L1",  {Pipe::FIX, 15u, 20u}},
    // MTE3: UB / L1 -> GM / L1 / UB
    {"MOV_UB_TO_OUT",          {Pipe::MTE3, 15u, 24u}},
    {"MOV_UB_TO_OUT_ALIGN",    {Pipe::MTE3, 15u, 24u}},
    {"MOV_UB_TO_OUT_ALIGN_V2", {Pipe::MTE3, 15u, 24u}},
    {"MOV_L1_TO_OUT_ALIGN",    {Pipe::MTE3, 15u, 24u}},
    {"MOV_L1_TO_OUT_ALIGN_V2", {Pipe::MTE3, 15u, 24u}},
    {"MOV_UB_TO_L1",           {Pipe::MTE3, 7u,  14u}},
    {"MOV_UB_TO_UB",           {Pipe::MTE3, 7u,  14u}},
    {"SCATTER_UB_TO_OUT_U16",  {Pipe::MTE3, 15u, 24u}},
    {"SCATTER_UB_TO_OUT_U32",  {Pipe::MTE3, 15u, 24u}},
    {"SCATTER_UB_TO_OUT_U64",  {Pipe::MTE3, 15u, 24u}},
  };
  if (auto it = pipeTable.find(op); it != pipeTable.end()) {
    if (fillRegs(inst, regs, it->second.regMask, 0u, 0u, d)) {
      d.kind = Kind::PipeOp;
      d.pipe = it->second.pipe;
      d.latency = it->second.latency;
      return d;
    }
    return OpDesc{};
  }

  // 4. Signal (SET) instructions.
  if (op == "SET_FLAGI" && a.size() == 3 && !a[0].virt && !a[1].virt) {
    d.kind = Kind::SetSync;
    d.srcPipe = pipeFromId(a[0].value);
    d.dstPipe = pipeFromId(a[1].value);
    d.knownRegs = true;
    return d;
  }
  if (op == "SET_FLAG" && a.size() == 3 && !a[0].virt && !a[1].virt) {
    if (fillRegs(inst, regs, 4u, 0u, 0u, d)) {
      d.kind = Kind::SetSync;
      d.srcPipe = pipeFromId(a[0].value);
      d.dstPipe = pipeFromId(a[1].value);
      return d;
    }
    return OpDesc{};
  }
  if (op == "SET_FLAGI_V" && a.size() == 2 && !a[0].virt) {
    d.kind = Kind::SetSync;
    d.srcPipe = Pipe::V;
    d.dstPipe = pipeFromId(a[0].value);
    d.knownRegs = true;
    return d;
  }
  if (op == "SET_FLAG_V" && a.size() == 2 && !a[0].virt) {
    if (fillRegs(inst, regs, 2u, 0u, 0u, d)) {
      d.kind = Kind::SetSync;
      d.srcPipe = Pipe::V;
      d.dstPipe = pipeFromId(a[0].value);
      return d;
    }
    return OpDesc{};
  }
  if (op == "SET_CROSS_CORE" && a.size() == 2 && !a[0].virt) {
    if (fillRegs(inst, regs, 2u, 0u, 0u, d)) {
      d.kind = Kind::SetSync;
      d.srcPipe = pipeFromId(a[0].value);
      d.dstPipe = Pipe::All;
      return d;
    }
    return OpDesc{};
  }
  if (op == "SET_CROSS_CORE_V" && a.size() == 1) {
    if (fillRegs(inst, regs, 1u, 0u, 0u, d)) {
      d.kind = Kind::SetSync;
      d.srcPipe = Pipe::V;
      d.dstPipe = Pipe::All;
      return d;
    }
    return OpDesc{};
  }
  if (op == "SET_INTRA_BLOCKI" && a.size() == 2 && !a[0].virt) {
    d.kind = Kind::SetSync;
    d.srcPipe = pipeFromId(a[0].value);
    d.dstPipe = Pipe::All;
    d.knownRegs = true;
    return d;
  }
  if (op == "SET_INTRA_BLOCK" && a.size() == 2 && !a[0].virt) {
    if (fillRegs(inst, regs, 2u, 0u, 0u, d)) {
      d.kind = Kind::SetSync;
      d.srcPipe = pipeFromId(a[0].value);
      d.dstPipe = Pipe::All;
      return d;
    }
    return OpDesc{};
  }
  if (op == "SET_INTRA_BLOCKI_V" && a.size() == 1) {
    d.kind = Kind::SetSync;
    d.srcPipe = Pipe::V;
    d.dstPipe = Pipe::All;
    d.knownRegs = true;
    return d;
  }
  if (op == "SET_INTRA_BLOCK_V" && a.size() == 1) {
    if (fillRegs(inst, regs, 1u, 0u, 0u, d)) {
      d.kind = Kind::SetSync;
      d.srcPipe = Pipe::V;
      d.dstPipe = Pipe::All;
      return d;
    }
    return OpDesc{};
  }

  // 5. Wait (WAIT) instructions.
  if (op == "WAIT_FLAGI" && a.size() == 3 && !a[0].virt && !a[1].virt) {
    d.kind = Kind::WaitSync;
    d.srcPipe = pipeFromId(a[0].value);
    d.dstPipe = pipeFromId(a[1].value);
    d.knownRegs = true;
    return d;
  }
  if (op == "WAIT_FLAG" && a.size() == 3 && !a[0].virt && !a[1].virt) {
    if (fillRegs(inst, regs, 4u, 0u, 0u, d)) {
      d.kind = Kind::WaitSync;
      d.srcPipe = pipeFromId(a[0].value);
      d.dstPipe = pipeFromId(a[1].value);
      return d;
    }
    return OpDesc{};
  }
  if (op == "WAIT_FLAGI_V" && a.size() == 2 && !a[0].virt) {
    d.kind = Kind::WaitSync;
    d.srcPipe = pipeFromId(a[0].value);
    d.dstPipe = Pipe::V;
    d.knownRegs = true;
    return d;
  }
  if (op == "WAIT_FLAG_V" && a.size() == 2 && !a[0].virt) {
    if (fillRegs(inst, regs, 2u, 0u, 0u, d)) {
      d.kind = Kind::WaitSync;
      d.srcPipe = pipeFromId(a[0].value);
      d.dstPipe = Pipe::V;
      return d;
    }
    return OpDesc{};
  }
  if (op == "WAIT_FLAG_DEVI" && a.size() == 2 && !a[0].virt) {
    d.kind = Kind::WaitSync;
    d.srcPipe = Pipe::All;
    d.dstPipe = pipeFromId(a[0].value);
    d.knownRegs = true;
    return d;
  }
  if (op == "WAIT_FLAG_DEV" && a.size() == 2 && !a[0].virt) {
    if (fillRegs(inst, regs, 2u, 0u, 0u, d)) {
      d.kind = Kind::WaitSync;
      d.srcPipe = Pipe::All;
      d.dstPipe = pipeFromId(a[0].value);
      return d;
    }
    return OpDesc{};
  }
  if (op == "WAIT_FLAG_DEVI_V" && a.size() == 1) {
    d.kind = Kind::WaitSync;
    d.srcPipe = Pipe::All;
    d.dstPipe = Pipe::V;
    d.knownRegs = true;
    return d;
  }
  if (op == "WAIT_FLAG_DEV_V" && a.size() == 1) {
    if (fillRegs(inst, regs, 1u, 0u, 0u, d)) {
      d.kind = Kind::WaitSync;
      d.srcPipe = Pipe::All;
      d.dstPipe = Pipe::V;
      return d;
    }
    return OpDesc{};
  }
  if (op == "WAIT_INTRA_BLOCKI" && a.size() == 2 && !a[0].virt) {
    d.kind = Kind::WaitSync;
    d.srcPipe = Pipe::All;
    d.dstPipe = pipeFromId(a[0].value);
    d.knownRegs = true;
    return d;
  }
  if (op == "WAIT_INTRA_BLOCK" && a.size() == 2 && !a[0].virt) {
    if (fillRegs(inst, regs, 2u, 0u, 0u, d)) {
      d.kind = Kind::WaitSync;
      d.srcPipe = Pipe::All;
      d.dstPipe = pipeFromId(a[0].value);
      return d;
    }
    return OpDesc{};
  }
  if (op == "WAIT_INTRA_BLOCKI_V" && a.size() == 1) {
    d.kind = Kind::WaitSync;
    d.srcPipe = Pipe::All;
    d.dstPipe = Pipe::V;
    d.knownRegs = true;
    return d;
  }
  if (op == "WAIT_INTRA_BLOCK_V" && a.size() == 1) {
    if (fillRegs(inst, regs, 1u, 0u, 0u, d)) {
      d.kind = Kind::WaitSync;
      d.srcPipe = Pipe::All;
      d.dstPipe = Pipe::V;
      return d;
    }
    return OpDesc{};
  }

  // 5a. Compiler-private X29 register spill slots (negative offsets OR positive
  //     offsets >= spillBase). Disjoint from user allocas and all GM/L1/L0/UB PipeOps.
  auto isPrivateSpillOff = [&](int64_t off) -> bool {
    if (off < 0) return true;
    return spillBase != ~uint64_t(0) && static_cast<uint64_t>(off) >= spillBase;
  };
  if (!inst.frameArgument && (op == "LD_IO" || op == "ST_IO") && a.size() >= 4 &&
      !a[1].virt && a[1].value == 29 && !a[2].virt && isPrivateSpillOff(a[2].value) &&
      !a[3].virt && a[3].value >= 0 && a[3].value <= 3 &&
      (a.size() < 5 || !a[4].value)) {
    unsigned writeMask = (op == "LD_IO") ? 1u : 0u;
    if (fillRegs(inst, regs, 3u, writeMask, 0u, d)) {
      d.kind = (op == "LD_IO") ? Kind::SpillLoad : Kind::SpillStore;
      d.latency = (op == "LD_IO") ? 10u : 1u;
      d.spillOff = a[2].value;
      d.spillWidth = int64_t(1) << a[3].value;
      return d;
    }
    return OpDesc{};
  }

  // 5b. Conservative mutable scalar loads & stores (strictly ordered against
  //     all stores, PipeOps, BARs, and syncs; free to overlap with independent
  //     PureScalar, FrameLoad, and other MemLoads to hide 10-cycle load-to-use).
  if (op == "LD_IO" && fillRegs(inst, regs, 3u, 1u, 0u, d)) {
    d.kind = Kind::MemLoad;
    d.latency = 10;
    return d;
  }
  if (op == "LD" && fillRegs(inst, regs, 7u, 1u, 0u, d)) {
    d.kind = Kind::MemLoad;
    d.latency = 10;
    return d;
  }
  if (op == "LDP" && fillRegs(inst, regs, 7u, 3u, 0u, d)) {
    d.kind = Kind::MemLoad;
    d.latency = 10;
    return d;
  }
  if (op == "ST_IO" && fillRegs(inst, regs, 3u, 0u, 0u, d)) {
    d.kind = Kind::MemStore;
    d.latency = 1;
    return d;
  }
  if (op == "ST" && fillRegs(inst, regs, 7u, 0u, 0u, d)) {
    d.kind = Kind::MemStore;
    d.latency = 1;
    return d;
  }
  if (op == "STI_IO_B32" && fillRegs(inst, regs, 2u, 0u, 0u, d)) {
    d.kind = Kind::MemStore;
    d.latency = 1;
    return d;
  }

  // 6. Known Barrier instructions (accurate register masks for scalar-wait lookahead).
  struct BarrierRegs { unsigned regMask, writeOnly, rmw; };
  static const std::map<std::string, BarrierRegs> barrierTable = {
    {"DIV",         {7u, 1u, 0u}},
    {"REM",         {7u, 1u, 0u}},
    {"SEL",         {7u, 1u, 0u}},
    {"CMP",         {3u, 0u, 0u}},
    {"CMPI",        {1u, 0u, 0u}},
    {"LD_IO",       {3u, 1u, 0u}},
    {"LD_DEV",      {3u, 1u, 0u}},
    {"LD",          {7u, 1u, 0u}},
    {"LDP",         {7u, 3u, 0u}},
    {"ST",          {7u, 0u, 0u}},
    {"ST_IO",       {3u, 0u, 0u}},
    {"ST_DEV",      {3u, 0u, 0u}},
    {"STI_IO_B32",  {2u, 0u, 0u}},
    {"MOV_X2SPR",   {2u, 0u, 0u}},
    {"MOV_SPR2X",   {1u, 1u, 0u}},
    {"MOVEMASK",    {2u, 0u, 0u}},
    {"PUSH_PB",     {15u, 0u, 0u}},
    {"SET_L1_2D",   {3u, 0u, 0u}},
    {"DCCI",        {1u, 0u, 0u}},
    {"DC_PRELOADI", {1u, 0u, 0u}},
    {"PRELOAD",     {3u, 0u, 0u}},
    {"NOP",         {0u, 0u, 0u}},
  };
  if (auto it = barrierTable.find(op); it != barrierTable.end()) {
    fillRegs(inst, regs, it->second.regMask, it->second.writeOnly, it->second.rmw, d);
    d.kind = Kind::Barrier;
    return d;
  }

  return d;
}

bool isControlOrHardBarrier(const Instruction& inst, bool pipeAwareBar = false) {
  if (inst.symbolic || inst.helper >= 0) return true;
  const auto& op = inst.opcode;
  if (op == "BAR") {
    if (!pipeAwareBar || inst.args.size() != 1 || inst.args[0].virt || inst.args[0].value == 6)
      return true;
    Pipe p = pipeFromId(inst.args[0].value);
    return p == Pipe::All || p == Pipe::S || p == Pipe::None;
  }
  return op == "LABEL" || op == "DSB" || op == "END" ||
         op == "PC_TABLE" || op == "VF" || op == "RET" || op == "TRAP" ||
         op == "BREAK" || op.rfind("JUMP", 0) == 0 || op.rfind("CALL", 0) == 0;
}

Pipe activePipe(const OpDesc& d) {
  switch (d.kind) {
    case Kind::PipeOp: return d.pipe;
    case Kind::SetSync: return d.srcPipe;
    case Kind::WaitSync: return d.dstPipe;
    default: return Pipe::None;
  }
}

bool canEnterPipeRegion(const OpDesc& d) {
  switch (d.kind) {
    case Kind::PureScalar:
    case Kind::FrameLoad:
    case Kind::SpillLoad:
    case Kind::SpillStore:
    case Kind::MemLoad:
    case Kind::MemStore:
    case Kind::PipeOp:
      return true;
    case Kind::SetSync:
      // Keep scalar-sourced signals as region barriers (may order scalar stores).
      return d.srcPipe != Pipe::S && d.srcPipe != Pipe::All;
    case Kind::WaitSync:
      // Keep scalar-stalling waits and cross-core/intra-block waits as region
      // barriers in the pipe DAG (overlapScalarWaits handles hoisting pure
      // scalar setup ahead of them separately).
      return d.dstPipe != Pipe::S && d.dstPipe != Pipe::All && d.srcPipe != Pipe::All;
    default:
      return false;
  }
}

bool hasDependency(const OpDesc& a, const OpDesc& b, bool allowScalarWaitOverlap) {
  // 1. Physical register RAW, WAR, WAW.
  if ((a.write & (b.read | b.write)) || (a.read & b.write)) return true;

  // 1a. Exact byte-range ordering for private negative-offset X29 spill slots.
  const bool aSpill = (a.kind == Kind::SpillLoad || a.kind == Kind::SpillStore);
  const bool bSpill = (b.kind == Kind::SpillLoad || b.kind == Kind::SpillStore);
  if (aSpill && bSpill) {
    if (a.kind == Kind::SpillStore || b.kind == Kind::SpillStore) {
      if (a.spillOff < b.spillOff + b.spillWidth &&
          b.spillOff < a.spillOff + a.spillWidth)
        return true;
    }
  }

  // 1b. Strict conservative memory ordering for mutable scalar loads/stores:
  //     - Never reorder any MemLoad/MemStore across any PipeOp, BAR, SetSync, or WaitSync.
  //     - Never reorder any MemLoad across MemStore or MemStore across MemStore.
  const bool aMem = (a.kind == Kind::MemLoad || a.kind == Kind::MemStore);
  const bool bMem = (b.kind == Kind::MemLoad || b.kind == Kind::MemStore);
  if (aMem || bMem) {
    const bool aPipeSync = (a.kind == Kind::PipeOp || a.kind == Kind::SetSync || a.kind == Kind::WaitSync);
    const bool bPipeSync = (b.kind == Kind::PipeOp || b.kind == Kind::SetSync || b.kind == Kind::WaitSync);
    if ((aMem && bPipeSync) || (aPipeSync && bMem)) return true;
    if ((a.kind == Kind::MemStore && bMem) || (aMem && b.kind == Kind::MemStore)) return true;
  }

  // 2. Same-pipe FIFO ordering.
  Pipe pa = activePipe(a);
  Pipe pb = activePipe(b);
  if (pa != Pipe::None && pb != Pipe::None) {
    if (pa == pb || pa == Pipe::All || pb == Pipe::All) return true;
  }

  // 3. Cross-pipe event & sync ordering (deadlock and event-reuse prevention).
  if (a.kind == Kind::SetSync && b.kind == Kind::WaitSync) {
    if ((a.srcPipe == b.srcPipe && a.dstPipe == b.dstPipe) ||
        a.dstPipe == Pipe::All || b.srcPipe == Pipe::All)
      return true;
  }
  if (a.kind == Kind::WaitSync && b.kind == Kind::SetSync) {
    if ((a.srcPipe == b.srcPipe && a.dstPipe == b.dstPipe) ||
        a.dstPipe == b.srcPipe || a.srcPipe == b.dstPipe ||
        a.srcPipe == Pipe::All || b.dstPipe == Pipe::All)
      return true;
  }
  if (a.kind == Kind::SetSync && b.kind == Kind::SetSync) {
    if (a.dstPipe == Pipe::All || b.dstPipe == Pipe::All) return true;
  }

  // 4. Gate scalar hoisting ahead of WAIT_FLAG* when overlapScalarWaits is off.
  if (!allowScalarWaitOverlap && a.kind == Kind::WaitSync &&
      (b.kind == Kind::PureScalar || b.kind == Kind::FrameLoad ||
       b.kind == Kind::SpillLoad || b.kind == Kind::SpillStore))
    return true;

  return false;
}

// An immediate MTE2 -> V wait neither reads nor writes any X register.
// Move only constant formation across that wait, after allocation. Keep the
// signal, PUSH_PB, PC fixup, and all memory operations in their original order.
void overlapParameters(MachineFunction& fn) {
  auto& code = fn.body;
  for (size_t i = 1; i + 2 < code.size(); ++i) {
    const auto& set = code[i-1];
    const auto& wait = code[i];
    if (set.opcode != "SET_FLAGI" || wait.opcode != "WAIT_FLAGI_V" ||
        set.args.size() != 3 || wait.args.size() != 2 ||
        set.args[0].value != 4 || set.args[1].value != 1 ||
        wait.args[0].value != 4 || wait.args[1].value != set.args[2].value)
      continue;
    size_t end = i + 1;
    while (end < code.size()) {
      const auto& op = code[end];
      if (op.symbolic || op.helper >= 0 ||
          (op.opcode != "MOVI" && op.opcode != "MOVK")) break;
      ++end;
    }
    if (end == i + 1 || end == code.size() || code[end].opcode != "PUSH_PB") continue;
    std::rotate(code.begin()+i, code.begin()+i+1, code.begin()+end);
    i = end;
  }
}

// After VF launch, form the GM address and DMA descriptor while the
// vector pipe is still running. Keep the event and PAD write in order
// before the actual store. Only move scalar arithmetic, never a memory
// access or any part of a PC-relative fixup.
void overlapWriteback(MachineFunction& fn, const std::vector<unsigned>& regs) {
  auto& code = fn.body;
  for (size_t i=2; i+1<code.size(); ++i) {
    const auto& set = code[i-1];
    const auto& wait = code[i];
    if (code[i-2].opcode!="VF" || set.opcode!="SET_FLAGI_V" ||
        wait.opcode!="WAIT_FLAGI" || set.args.size()!=2 || wait.args.size()!=3 ||
        set.args[0].value!=5 || wait.args[0].value!=1 || wait.args[1].value!=5 ||
        wait.args[2].value!=set.args[1].value) continue;
    size_t end = i+1, pad = code.size();
    uint32_t protect = 0;
    for (; end<code.size(); ++end) {
      const auto& op = code[end];
      if (op.helper>=0 || op.symbolic) break;
      if (op.opcode=="MOV_X2SPR" && op.args.size()==2 && op.args[0].value==70 &&
          op.args[1].virt && !protect) {
        pad = end;
        protect = uint32_t(1) << regs.at(op.args[1].value);
        continue;
      }
      auto writes = legacyPureEffects(op,regs).write;
      if (op.opcode=="SHLI" && op.args.at(0).virt)
        writes = uint32_t(1) << regs.at(op.args[0].value);
      if (!writes || (writes & protect)) break;
    }
    if (end==code.size() || code[end].opcode!="MOV_UB_TO_OUT_ALIGN_V2") continue;
    if (pad<end) std::rotate(code.begin()+pad,code.begin()+pad+1,code.begin()+end);
    std::rotate(code.begin()+i,code.begin()+i+1,code.begin()+end-(pad<end));
    i = end;
  }
}

// Generalized scalar-wait overlap: hoist independent pure scalar ALU, constant
// formation, and read-only frame-argument LD_IO instructions ahead of any
// WAIT_FLAG* / WAIT_FLAG_DEV* / WAIT_INTRA_BLOCK* instruction.
// Never moves any instruction that touches a pipe, modifies flags/SPRs,
// accesses mutable memory, crosses control flow/BAR/DSB, or violates physical
// register RAW/WAR/WAW dependencies.
void overlapScalarWaits(MachineFunction& fn, const std::vector<unsigned>& regs,
                        ScheduleStats* stats, bool pipeAwareBar = false,
                        size_t maxLookahead = 32, uint64_t spillBase = ~uint64_t(0)) {
  auto& code = fn.body;
  if (code.size() < 2) return;

  // Precompute PC-relative call-group membership.
  std::vector<bool> inCall(code.size(), false);
  bool call = false;
  for (size_t i = 0; i < code.size(); ++i) {
    if (code[i].helper >= 0) call = true;
    inCall[i] = call;
    if (code[i].opcode == "VF") call = false;
  }

  // Scan right-to-left so scalar setup can hoist across back-to-back waits
  // and (when pipeAwareBar is enabled) single-pipe BAR <p> drain points.
  for (size_t w = code.size(); w-- > 0;) {
    if (inCall[w]) continue;
    OpDesc wd = analyze(code[w], regs, false, pipeAwareBar, spillBase);
    bool isWaitWindow = (wd.kind == Kind::WaitSync) ||
                        (pipeAwareBar && wd.isSinglePipeBar);
    if (!isWaitWindow || !wd.knownRegs) continue;

    uint64_t blockedRead = wd.read | kCondBit;
    uint64_t blockedWrite = wd.write;
    std::vector<std::pair<int64_t, int64_t>> blockedSpillStores;
    size_t waitPos = w;
    size_t limit = std::min(code.size(), w + 1 + maxLookahead);

    for (size_t k = w + 1; k < limit; ++k) {
      if (inCall[k] || isControlOrHardBarrier(code[k], pipeAwareBar)) break;
      OpDesc kd = analyze(code[k], regs, false, pipeAwareBar, spillBase);
      if (!kd.knownRegs) break;

      bool spillOverlap = false;
      if (kd.kind == Kind::SpillLoad) {
        for (const auto& [sOff, sEnd] : blockedSpillStores) {
          if (kd.spillOff < sEnd && sOff < kd.spillOff + kd.spillWidth) {
            spillOverlap = true;
            break;
          }
        }
      }
      bool hoistable = ((kd.kind == Kind::PureScalar && !((kd.read | kd.write) & kCondBit)) ||
                        kd.kind == Kind::FrameLoad ||
                        (kd.kind == Kind::SpillLoad && !spillOverlap));
      bool conflict = (kd.read & blockedWrite) ||
                      (kd.write & (blockedRead | blockedWrite));
      if (hoistable && !conflict) {
        // Rotate code[k] to immediately before waitPos.
        std::rotate(code.begin() + waitPos, code.begin() + k, code.begin() + k + 1);
        ++waitPos;
        if (stats) ++stats->scalarWaitHoists;
      } else {
        blockedRead |= kd.read;
        blockedWrite |= kd.write;
        if (kd.kind == Kind::SpillStore)
          blockedSpillStores.push_back({kd.spillOff, kd.spillOff + kd.spillWidth});
      }
    }
  }
}

void scheduleScalarRange(MachineFunction& fn, size_t begin, std::vector<Node>& nodes,
                         ScheduleStats* stats) {
  if (nodes.size() < 2) return;
  if (stats) ++stats->regionsScheduled;
  for (size_t i = nodes.size(); i-- > 0;) {
    auto& a = nodes[i];
    for (size_t j = i + 1; j < nodes.size(); ++j) {
      auto& b = nodes[j];
      bool raw = (a.desc.write & b.desc.read) != 0;
      if (!raw && !(a.desc.write & b.desc.write) && !(a.desc.read & b.desc.write))
        continue;
      unsigned w = raw ? a.desc.latency : 1u;
      a.successors.push_back({j, w});
      ++b.incoming;
      a.height = std::max(a.height, w + b.height);
    }
  }
  std::vector<Instruction> out;
  out.reserve(nodes.size());
  uint64_t previous = 0;
  while (out.size() < nodes.size()) {
    size_t best = nodes.size();
    unsigned score = 0;
    for (size_t i = 0; i < nodes.size(); ++i) {
      const auto& n = nodes[i];
      if (n.incoming) continue;
      unsigned rank = n.height + ((previous & n.desc.read) ? 0 : 2);
      if (rank > score) { score = rank; best = i; }
    }
    auto& chosen = nodes.at(best);
    ++chosen.incoming;
    previous = chosen.desc.write;
    out.push_back(std::move(fn.body[begin+best]));
    for (auto [s, w] : chosen.successors) --nodes[s].incoming;
  }
  std::move(out.begin(), out.end(), fn.body.begin()+begin);
}

void schedulePipeRange(MachineFunction& fn, size_t begin, std::vector<Node>& nodes,
                       const ScheduleOptions& options, ScheduleStats* stats) {
  if (nodes.size() < 2) return;
  if (stats) ++stats->regionsScheduled;

  for (size_t i = nodes.size(); i-- > 0;) {
    auto& a = nodes[i];
    a.height = a.desc.latency;
    for (size_t j = i + 1; j < nodes.size(); ++j) {
      auto& b = nodes[j];
      if (!hasDependency(a.desc, b.desc, options.overlapScalarWaits)) continue;
      // Only true scalar register RAW imposes full producer scalar latency on
      // Pipe S; WAR/WAW/same-pipe FIFO/sync edges only require 1-cycle issue spacing.
      bool scalarRaw = (a.desc.write & b.desc.read) != 0;
      unsigned w = scalarRaw ? a.desc.latency : 1u;
      a.successors.push_back({j, w});
      ++b.incoming;
      a.height = std::max(a.height, w + b.height);
    }
  }

  std::vector<Instruction> out;
  out.reserve(nodes.size());
  std::vector<size_t> emittedScalarOrig;
  std::vector<int> readyCycle(nodes.size(), 0);
  int cycle = 0;

  while (out.size() < nodes.size()) {
    size_t best = nodes.size();
    int bestScore = INT32_MIN;
    for (size_t i = 0; i < nodes.size(); ++i) {
      const auto& n = nodes[i];
      if (n.incoming) continue;
      int stall = std::max(0, readyCycle[i] - cycle);
      int score = int(n.height) * 4 - stall * 16;
      if (n.desc.kind == Kind::SetSync) {
        // Wake downstream pipes / peer cores as early as possible.
        score += 96;
      } else if (n.desc.kind == Kind::FrameLoad || n.desc.kind == Kind::MemLoad ||
                 n.desc.kind == Kind::SpillLoad) {
        // Launch long-latency scalar loads early to maximize MLP and hide load-to-use.
        score += 32;
      } else if (n.desc.kind == Kind::PipeOp && !n.desc.isSinglePipeBar) {
        if (n.desc.pipe == Pipe::MTE2) {
          score += 40;
        } else if (n.desc.pipe == Pipe::M) {
          score += options.optPipeSched ? 32 : 20;
        } else if (n.desc.pipe == Pipe::FIX) {
          score += options.optPipeSched ? 28 : 16;
        } else if (n.desc.pipe == Pipe::MTE3) {
          score += options.optPipeSched ? 24 : 14;
        } else if (n.desc.pipe == Pipe::MTE1) {
          score += 24;
        }
      } else if (n.desc.kind == Kind::PipeOp && n.desc.isSinglePipeBar) {
        // Defer single-pipe BAR behind ready independent work on other pipes/scalar.
        if (options.overlapScalarWaits) score -= 48;
      } else if (n.desc.kind == Kind::WaitSync && options.overlapScalarWaits) {
        // Defer waits behind ready independent scalar/load/signal work.
        score -= 48;
      }
      if (score > bestScore) {
        bestScore = score;
        best = i;
      }
    }
    auto& chosen = nodes.at(best);
    ++chosen.incoming;
    int issueCycle = std::max(cycle, readyCycle[best]);
    cycle = issueCycle + 1;
    if (stats) {
      size_t newPos = out.size();
      if (chosen.desc.kind == Kind::SetSync && newPos < chosen.origIndex)
        ++stats->earlySignalHoists;
      if (chosen.desc.kind == Kind::PipeOp && newPos != chosen.origIndex)
        ++stats->pipeReorders;
      if (chosen.desc.kind == Kind::PureScalar || chosen.desc.kind == Kind::FrameLoad) {
        emittedScalarOrig.push_back(chosen.origIndex);
      } else if (chosen.desc.kind == Kind::WaitSync) {
        for (size_t orig : emittedScalarOrig) {
          if (orig > chosen.origIndex) ++stats->scalarWaitHoists;
        }
      }
    }
    out.push_back(std::move(fn.body[begin + best]));
    for (auto [s, w] : chosen.successors) {
      readyCycle[s] = std::max(readyCycle[s], issueCycle + int(w));
      --nodes[s].incoming;
    }
  }
  std::move(out.begin(), out.end(), fn.body.begin() + begin);
}

struct PipeEnvStatsReporter {
  bool enabled = false;
  ScheduleStats stats;
  PipeEnvStatsReporter() {
    const char* env = std::getenv("A5_PIPE_SCHED_STATS");
    enabled = (env && env[0] != '\0' && env[0] != '0');
  }
  ~PipeEnvStatsReporter() {
    if (enabled && (stats.regionsScheduled > 0 || stats.scalarWaitHoists > 0)) {
      std::cerr << "[A5_PIPE_SCHED_STATS] regions=" << stats.regionsScheduled
                << " scalar_wait_hoists=" << stats.scalarWaitHoists
                << " early_signal_hoists=" << stats.earlySignalHoists
                << " pipe_reorders=" << stats.pipeReorders << "\n";
    }
  }
};

PipeEnvStatsReporter& pipeEnvStats() {
  static PipeEnvStatsReporter reporter;
  return reporter;
}

// Collapse consecutive BAR.ALL (bar 6) instructions within a basic block when
// there are zero intervening pipe, memory, sync, SPR, branch, or call ops
// (only pure side-effect-free scalar ALU / NOP or nothing between them).
void mergeAdjacentBarAll(MachineFunction& fn, const std::vector<unsigned>& regs) {
  auto& code = fn.body;
  if (code.size() < 2) return;
  auto isBarAll = [](const Instruction& inst) {
    return !inst.symbolic && inst.helper < 0 && inst.opcode == "BAR" &&
           inst.args.size() == 1 && !inst.args[0].virt && inst.args[0].value == 6;
  };
  std::vector<Instruction> out;
  out.reserve(code.size());
  bool inCall = false;
  bool seenBarAll = false;
  for (size_t i = 0; i < code.size(); ++i) {
    auto& inst = code[i];
    if (inst.helper >= 0) inCall = true;
    if (inCall) {
      seenBarAll = false;
      bool endCall = (inst.opcode == "VF");
      out.push_back(std::move(inst));
      if (endCall) inCall = false;
      continue;
    }
    if (isBarAll(inst)) {
      if (seenBarAll) continue;
      seenBarAll = true;
      out.push_back(std::move(inst));
      continue;
    }
    if (isControlOrHardBarrier(inst, false)) {
      seenBarAll = false;
      out.push_back(std::move(inst));
      continue;
    }
    OpDesc d = analyze(inst, regs, false, false);
    if (d.kind != Kind::PureScalar && inst.opcode != "NOP") {
      seenBarAll = false;
    }
    out.push_back(std::move(inst));
  }
  code.swap(out);
}

} // namespace

void schedule(MachineFunction& fn, const std::vector<unsigned>& regs,
              const ScheduleOptions& options, ScheduleStats* stats) {
  ScheduleStats local;
  auto& env = pipeEnvStats();
  ScheduleStats* sink = (stats || env.enabled) ? &local : nullptr;

  mergeAdjacentBarAll(fn, regs);

  const size_t waitLookahead = options.optPipeSched ? 96 : 32;
  // Pre-DAG wait-window hoist: pull independent pure scalar & frame-load prep
  // ahead of hard-wall waits (WAIT_FLAG_DEV*, WAIT_INTRA_BLOCK*, WAIT_FLAG*(..,S))
  // so schedulePipeRange can co-schedule them with the preceding pipe region.
  if (options.earlyPipeSignals && options.overlapScalarWaits)
    overlapScalarWaits(fn, regs, sink, options.pipeAwareBar, waitLookahead, options.spillBase);

  std::vector<Node> nodes;
  bool inCall = false;

  if (options.earlyPipeSignals) {
    const size_t maxWindow = options.optPipeSched ? 192 : 64;
    for (size_t i = 0; i < fn.body.size(); ++i) {
      const auto& inst = fn.body[i];
      if (inst.helper >= 0) inCall = true;
      bool barrier = isControlOrHardBarrier(inst, options.pipeAwareBar);
      OpDesc desc = (inCall || barrier) ? OpDesc{} : analyze(inst, regs, false, options.pipeAwareBar, options.spillBase);
      if (inst.opcode == "VF") inCall = false;
      bool include = canEnterPipeRegion(desc);
      if (!include || nodes.size() == maxWindow) {
        schedulePipeRange(fn, i - nodes.size(), nodes, options, sink);
        nodes.clear();
      }
      if (include) {
        Node node;
        node.desc = desc;
        node.origIndex = nodes.size();
        node.height = desc.latency;
        nodes.push_back(std::move(node));
      }
    }
    schedulePipeRange(fn, fn.body.size() - nodes.size(), nodes, options, sink);
  } else {
    for (size_t i = 0; i < fn.body.size(); ++i) {
      const auto& inst = fn.body[i];
      if (inst.helper >= 0) inCall = true;
      // Zero-width labels split scheduling regions like physical branches.
      bool barrier = inst.opcode == "LABEL" || inst.symbolic;
      OpDesc desc = (inCall || barrier) ? OpDesc{} : legacyPureEffects(inst, regs);
      if (inst.opcode == "VF") inCall = false;
      if (!desc.write || nodes.size() == 64) {
        scheduleScalarRange(fn, i - nodes.size(), nodes, sink);
        nodes.clear();
      }
      if (desc.write) {
        Node node;
        node.desc = desc;
        node.origIndex = nodes.size();
        node.height = desc.latency;
        nodes.push_back(std::move(node));
      }
    }
    scheduleScalarRange(fn, fn.body.size() - nodes.size(), nodes, sink);
  }

  if (options.overlapParams) overlapParameters(fn);
  overlapWriteback(fn, regs);
  if (options.overlapScalarWaits)
    overlapScalarWaits(fn, regs, sink, options.pipeAwareBar, waitLookahead, options.spillBase);

  mergeAdjacentBarAll(fn, regs);

  if (stats) {
    stats->regionsScheduled += local.regionsScheduled;
    stats->scalarWaitHoists += local.scalarWaitHoists;
    stats->earlySignalHoists += local.earlySignalHoists;
    stats->pipeReorders += local.pipeReorders;
  }
  if (env.enabled) {
    env.stats.regionsScheduled += local.regionsScheduled;
    env.stats.scalarWaitHoists += local.scalarWaitHoists;
    env.stats.earlySignalHoists += local.earlySignalHoists;
    env.stats.pipeReorders += local.pipeReorders;
  }
}

void schedule(MachineFunction& fn, const std::vector<unsigned>& regs, bool overlapParams) {
  ScheduleOptions options;
  options.overlapParams = overlapParams;
  schedule(fn, regs, options);
}

} // namespace a5
