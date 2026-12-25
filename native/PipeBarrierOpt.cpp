#include "PipeBarrierOpt.h"
#include "Machine.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace a5 {
namespace {

// Pipe/effect bitmask for forward inFlight and backward nextUsed dataflow.
constexpr uint32_t kPipeV     = 1u << 0; // ISA pipe 1: Vector / VF
constexpr uint32_t kPipeM     = 1u << 1; // ISA pipe 2: Cube MMAD
constexpr uint32_t kPipeMTE1  = 1u << 2; // ISA pipe 3: L1 -> L0A/L0B/BT/FB
constexpr uint32_t kPipeMTE2  = 1u << 3; // ISA pipe 4: GM -> L1/UB
constexpr uint32_t kPipeMTE3  = 1u << 4; // ISA pipe 5: UB/L1 -> GM/L1/UB
constexpr uint32_t kPipeFIX   = 1u << 5; // ISA pipe 10: L0C -> GM/UB/L1
constexpr uint32_t kPipeSMem  = 1u << 6; // Mutable scalar store (ST/STP/ST_IO/STI_IO)
constexpr uint32_t kPipeDev   = 1u << 7; // Cross-rank/device boundary (ST_DEV/LD_DEV/DCCI/END/SET_*.S)
constexpr uint32_t kPipeSync  = 1u << 8; // Scalar-side sync wait or opaque/unknown instruction
constexpr uint32_t kPipeSRead = 1u << 9; // Mutable scalar load (backward-only)
constexpr uint32_t kPipeExit  = 1u << 10; // Kernel exit (END/RET): requires full drain if inFlight != 0

constexpr uint32_t kAsyncPipes =
    kPipeV | kPipeM | kPipeMTE1 | kPipeMTE2 | kPipeMTE3 | kPipeFIX;

// Dense pipe index for 7 pipes: 0=S, 1=V, 2=M, 3=MTE1, 4=MTE2, 5=MTE3, 6=FIX.
constexpr int kNumDensePipes = 7;

int denseFromIsaPipe(int64_t isaPipe) {
  switch (isaPipe) {
    case 0: return 0;  // S
    case 1: return 1;  // V
    case 2: return 2;  // M
    case 3: return 3;  // MTE1
    case 4: return 4;  // MTE2
    case 5: return 5;  // MTE3
    case 10: return 6; // FIX
    default: return -1;
  }
}

int64_t isaPipeFromDense(int dense) {
  switch (dense) {
    case 0: return 0;
    case 1: return 1;
    case 2: return 2;
    case 3: return 3;
    case 4: return 4;
    case 5: return 5;
    case 6: return 10;
    default: return 6; // PIPE_ALL fallback
  }
}

uint32_t bitFromDense(int dense) {
  switch (dense) {
    case 1: return kPipeV;
    case 2: return kPipeM;
    case 3: return kPipeMTE1;
    case 4: return kPipeMTE2;
    case 5: return kPipeMTE3;
    case 6: return kPipeFIX;
    default: return 0;
  }
}

int denseFromSingleAsyncBit(uint32_t mask) {
  switch (mask) {
    case kPipeV:    return 1;
    case kPipeM:    return 2;
    case kPipeMTE1: return 3;
    case kPipeMTE2: return 4;
    case kPipeMTE3: return 5;
    case kPipeFIX:  return 6;
    default: return -1;
  }
}

bool isBarAll(const Instruction& inst) {
  return !inst.symbolic && inst.helper < 0 && inst.opcode == "BAR" &&
         inst.args.size() == 1 && !inst.args[0].virt && inst.args[0].value == 6;
}

bool isSinglePipeBar(const Instruction& inst, int& denseOut) {
  if (inst.symbolic || inst.helper >= 0 || inst.opcode != "BAR" ||
      inst.args.size() != 1 || inst.args[0].virt)
    return false;
  int d = denseFromIsaPipe(inst.args[0].value);
  if (d >= 2 && d <= 6) { // M, MTE1, MTE2, MTE3, FIX
    denseOut = d;
    return true;
  }
  return false;
}

// Classify an async pipe op (returns dense pipe 2..6, or -1 if not a known async PipeOp).
int classifyAsyncPipeOp(const std::string& op) {
  static const std::unordered_map<std::string, int> table = {
    // MTE2 (4)
    {"MOV_OUT_TO_L1_MULTI_ND2NZ", 4},
    {"MOV_OUT_TO_L1_MULTI_DN2NZ", 4},
    {"MOV_OUT_TO_L1_ALIGN",       4},
    {"MOV_OUT_TO_L1_ALIGN_V2",    4},
    {"MOV_OUT_TO_L1_V2",          4},
    {"LOAD_OUT_TO_L1_2DV2",       4},
    {"MOV_OUT_TO_UB",             4},
    {"MOV_OUT_TO_UB_ALIGN",       4},
    {"MOV_OUT_TO_UB_ALIGN_V2",    4},
    {"ND_DMA_OUT_TO_UB_B8",       4},
    {"ND_DMA_OUT_TO_UB_B16",      4},
    {"ND_DMA_OUT_TO_UB_B32",      4},
    {"GATHER_OUT_TO_UB_U16",      4},
    {"GATHER_OUT_TO_UB_U32",      4},
    {"GATHER_OUT_TO_UB_U64",      4},
    {"SET_L1_2D",                 4},
    // MTE1 (3)
    {"LOAD_L1_TO_L0A_2D",           3},
    {"LOAD_L1_TO_L0A_2DV2",         3},
    {"LOAD_L1_TO_L0A_2D_TRANSPOSE", 3},
    {"LOAD_L1_TO_L0A_3DV2",         3},
    {"LOAD_L1_TO_L0A_MX_2DV2",      3},
    {"LOAD_L1_TO_L0B_2D",           3},
    {"LOAD_L1_TO_L0B_2DV2",         3},
    {"LOAD_L1_TO_L0B_2D_SP",        3},
    {"LOAD_L1_TO_L0B_2D_TRANSPOSE", 3},
    {"LOAD_L1_TO_L0B_3DV2",         3},
    {"LOAD_L1_TO_L0B_MX_2DV2",      3},
    {"MOV_L1_TO_BT",                3},
    {"MOV_L1_TO_FB",                3},
    {"MOV_L1_TO_FB_V2",             3},
    // M (2)
    {"MMAD",    2},
    {"MMAD_MX", 2},
    // FIX (6)
    {"FIX_L0C_TO_OUT", 6},
    {"FIX_L0C_TO_UB",  6},
    {"FIX_L0C_TO_L1",  6},
    // MTE3 (5)
    {"MOV_UB_TO_OUT",          5},
    {"MOV_UB_TO_OUT_ALIGN",    5},
    {"MOV_UB_TO_OUT_ALIGN_V2", 5},
    {"MOV_L1_TO_OUT_ALIGN",    5},
    {"MOV_L1_TO_OUT_ALIGN_V2", 5},
    {"MOV_UB_TO_L1",           5},
    {"MOV_UB_TO_UB",           5},
    {"SCATTER_UB_TO_OUT_U16",  5},
    {"SCATTER_UB_TO_OUT_U32",  5},
    {"SCATTER_UB_TO_OUT_U64",  5},
  };
  auto it = table.find(op);
  return it != table.end() ? it->second : -1;
}

bool isPureScalarOrControl(const Instruction& inst) {
  if (inst.helper >= 0) return false;
  const auto& op = inst.opcode;
  if (inst.frameArgument && op == "LD_IO") return true;
  if (op == "LABEL" || op == "NOP" ||
      (inst.symbolic && (op == "JUMPI" || op == "JUMPCI")))
    return true;
  static const std::set<std::string> pure = {
    "MOVI", "MOVK", "SHLI", "SHRI", "SHL", "SHR", "SBITSET0", "SBITSET1",
    "INSERT", "INSERTI",
    "ADDI", "SUBI", "MULI", "SIGNEXT", "ZEROEXT", "NOT", "NEG", "ABS",
    "CONV", "SBCNT0", "SBCNT1", "CLZ", "ADD", "SUB", "MUL", "AND", "OR",
    "XOR", "MAX", "MIN", "SEL", "CMP", "CMPI", "MOV_SPR2X", "MOVEMASK",
    "DC_PRELOADI", "DC_PRELOAD", "PRELOAD", "SADD", "SSUB", "SMUL", "DIV", "REM", "UDIV",
    "UREM", "SDIV", "SREM", "FADD", "FSUB", "FMUL", "FDIV", "FMAX", "FMIN",
    "FABS", "FNEG", "FCMP", "FCVT", "FSQRT"
  };
  if (pure.count(op)) return true;
  if (op.rfind("CMP", 0) == 0) return true;
  return false;
}

// Parse SET_FLAG* / WAIT_FLAG* into (isSet, isImm, srcDense, dstDense, immId).
struct FlagOp {
  bool valid = false;
  bool isSet = false;
  bool isImm = false;
  int src = -1;
  int dst = -1;
  int id = -1;
  int regKey = 0; // non-zero encoded register key for register-based flags
};

int encodeRegKey(Operand op) {
  // Positive for virt reg (value + 1), negative for phys reg (-value - 1).
  if (op.value < 0) return 0;
  return op.virt ? int(op.value + 1) : -int(op.value + 1);
}

FlagOp parseFlagOp(const Instruction& inst) {
  FlagOp f;
  if (inst.symbolic || inst.helper >= 0) return f;
  const auto& op = inst.opcode;
  const auto& a = inst.args;
  if (op == "SET_FLAGI" && a.size() == 3 && !a[0].virt && !a[1].virt && !a[2].virt) {
    f.valid = true; f.isSet = true; f.isImm = true;
    f.src = denseFromIsaPipe(a[0].value);
    f.dst = denseFromIsaPipe(a[1].value);
    f.id = int(a[2].value);
  } else if (op == "SET_FLAG" && a.size() == 3 && !a[0].virt && !a[1].virt) {
    f.valid = true; f.isSet = true; f.isImm = false;
    f.src = denseFromIsaPipe(a[0].value);
    f.dst = denseFromIsaPipe(a[1].value);
    f.regKey = encodeRegKey(a[2]);
  } else if (op == "SET_FLAGI_V" && a.size() == 2 && !a[0].virt && !a[1].virt) {
    f.valid = true; f.isSet = true; f.isImm = true;
    f.src = 1; // V
    f.dst = denseFromIsaPipe(a[0].value);
    f.id = int(a[1].value);
  } else if (op == "SET_FLAG_V" && a.size() == 2 && !a[0].virt) {
    f.valid = true; f.isSet = true; f.isImm = false;
    f.src = 1; // V
    f.dst = denseFromIsaPipe(a[0].value);
    f.regKey = encodeRegKey(a[1]);
  } else if (op == "WAIT_FLAGI" && a.size() == 3 && !a[0].virt && !a[1].virt && !a[2].virt) {
    f.valid = true; f.isSet = false; f.isImm = true;
    f.src = denseFromIsaPipe(a[0].value);
    f.dst = denseFromIsaPipe(a[1].value);
    f.id = int(a[2].value);
  } else if (op == "WAIT_FLAG" && a.size() == 3 && !a[0].virt && !a[1].virt) {
    f.valid = true; f.isSet = false; f.isImm = false;
    f.src = denseFromIsaPipe(a[0].value);
    f.dst = denseFromIsaPipe(a[1].value);
    f.regKey = encodeRegKey(a[2]);
  } else if (op == "WAIT_FLAGI_V" && a.size() == 2 && !a[0].virt && !a[1].virt) {
    f.valid = true; f.isSet = false; f.isImm = true;
    f.src = denseFromIsaPipe(a[0].value);
    f.dst = 1; // V
    f.id = int(a[1].value);
  } else if (op == "WAIT_FLAG_V" && a.size() == 2 && !a[0].virt) {
    f.valid = true; f.isSet = false; f.isImm = false;
    f.src = denseFromIsaPipe(a[0].value);
    f.dst = 1; // V
    f.regKey = encodeRegKey(a[1]);
  }
  return f;
}

// Parse inter-core / intra-block sync ops.
// Returns: 0 = not inter-core sync, 1 = SET (with srcPipe in pipeOut), 2 = WAIT (with dstPipe in pipeOut).
int parseInterCoreSync(const Instruction& inst, int& pipeOut) {
  pipeOut = -1;
  if (inst.symbolic || inst.helper >= 0) return 0;
  const auto& op = inst.opcode;
  const auto& a = inst.args;
  if ((op == "SET_INTRA_BLOCK" || op == "SET_INTRA_BLOCKI" || op == "SET_CROSS_CORE") &&
      a.size() >= 1 && !a[0].virt) {
    pipeOut = denseFromIsaPipe(a[0].value);
    return 1;
  }
  if (op == "SET_INTRA_BLOCK_V" || op == "SET_INTRA_BLOCKI_V" || op == "SET_CROSS_CORE_V") {
    pipeOut = 1;
    return 1;
  }
  if ((op == "WAIT_INTRA_BLOCK" || op == "WAIT_INTRA_BLOCKI" ||
       op == "WAIT_FLAG_DEV" || op == "WAIT_FLAG_DEVI") &&
      a.size() >= 1 && !a[0].virt) {
    pipeOut = denseFromIsaPipe(a[0].value);
    return 2;
  }
  if (op == "WAIT_INTRA_BLOCK_V" || op == "WAIT_INTRA_BLOCKI_V" ||
      op == "WAIT_FLAG_DEV_V" || op == "WAIT_FLAG_DEVI_V") {
    pipeOut = 1;
    return 2;
  }
  return 0;
}

// Forward dataflow lattice state:
// - inFlight: may-be-in-flight pipes (join = bitwise OR)
// - signaled[p][q]: 8-bit mask of immediate flag IDs must-have-been-signaled on (p->q)
//   with no intervening op on pipe p (join = bitwise AND)
// - regSignaled[p][q]: encoded register key if register-based SET_FLAG(p->q, r) was
//   issued with no intervening op on p and no intervening def of r (0 = none; join = equal)
struct FwdState {
  uint32_t inFlight = 0;
  std::array<std::array<uint8_t, kNumDensePipes>, kNumDensePipes> signaled{};
  std::array<std::array<int, kNumDensePipes>, kNumDensePipes> regSignaled{};

  bool operator==(const FwdState& o) const {
    return inFlight == o.inFlight && signaled == o.signaled &&
           regSignaled == o.regSignaled;
  }
  bool operator!=(const FwdState& o) const { return !(*this == o); }
};

void clearSignaledFrom(FwdState& s, int p) {
  if (p >= 0 && p < kNumDensePipes) {
    for (int q = 0; q < kNumDensePipes; ++q) {
      s.signaled[p][q] = 0;
      s.regSignaled[p][q] = 0;
    }
  }
}

void invalidateRegKey(FwdState& s, int key) {
  if (key == 0) return;
  for (int p = 0; p < kNumDensePipes; ++p)
    for (int q = 0; q < kNumDensePipes; ++q)
      if (s.regSignaled[p][q] == key) s.regSignaled[p][q] = 0;
}

void stepForward(const Instruction& inst, bool inCall, FwdState& s) {
  if (inCall || inst.helper >= 0 || inst.opcode == "VF" ||
      inst.opcode == "PUSH_PB" || inst.opcode == "CALL_VF") {
    s.inFlight |= kPipeV;
    clearSignaledFrom(s, 1);
    return;
  }
  if (isBarAll(inst)) {
    s.inFlight = 0;
    for (auto& row : s.signaled) row.fill(0);
    for (auto& row : s.regSignaled) row.fill(0);
    return;
  }
  int barPipe = -1;
  if (isSinglePipeBar(inst, barPipe)) {
    // Single-pipe BAR <p> orders p->p but does NOT drain p to PIPE_S.
    return;
  }
  const auto& op = inst.opcode;
  if (isPureScalarOrControl(inst)) {
    // Invalidate regSignaled if this scalar op defines args[0].
    if (!inst.args.empty() && op != "LABEL" && op != "NOP" &&
        op != "JUMPI" && op != "JUMPCI" && op != "DC_PRELOADI" &&
        op != "DC_PRELOAD" && op != "PRELOAD" && op.rfind("CMP", 0) != 0) {
      invalidateRegKey(s, encodeRegKey(inst.args[0]));
    }
    return;
  }
  if (op == "END" || op == "MOV_X2SPR" || op == "DSB") {
    // MOV_X2SPR writes a scalar SPR synchronously; DSB orders scalar memory.
    // Neither launches an async pipe.
    return;
  }
  if (op == "ST_DEV" || op == "LD_DEV" || op == "DCCI") {
    s.inFlight |= kPipeDev;
    return;
  }
  int asyncP = classifyAsyncPipeOp(op);
  if (asyncP >= 2 && asyncP <= 6) {
    s.inFlight |= bitFromDense(asyncP);
    clearSignaledFrom(s, asyncP);
    return;
  }
  FlagOp fl = parseFlagOp(inst);
  if (fl.valid) {
    if (fl.isSet) {
      if (fl.src >= 1 && fl.src < kNumDensePipes &&
          fl.dst >= 0 && fl.dst < kNumDensePipes) {
        if (fl.isImm && fl.id >= 0 && fl.id < 8) {
          s.signaled[fl.src][fl.dst] |= uint8_t(1u << fl.id);
        } else if (!fl.isImm && fl.regKey != 0) {
          s.regSignaled[fl.src][fl.dst] = fl.regKey;
        }
      }
    } else {
      if (fl.src >= 1 && fl.src < kNumDensePipes &&
          fl.dst >= 0 && fl.dst < kNumDensePipes) {
        bool matched = false;
        if (fl.isImm && fl.id >= 0 && fl.id < 8) {
          uint8_t bit = uint8_t(1u << fl.id);
          if (s.signaled[fl.src][fl.dst] & bit) {
            s.signaled[fl.src][fl.dst] &= uint8_t(~bit);
            matched = true;
          }
        } else if (!fl.isImm && fl.regKey != 0 &&
                   s.regSignaled[fl.src][fl.dst] == fl.regKey) {
          s.regSignaled[fl.src][fl.dst] = 0;
          matched = true;
        }
        if (matched) {
          uint32_t srcBit = bitFromDense(fl.src);
          if (fl.dst == 0) {
            // WAIT_FLAG*(P -> S): P is provably drained to PIPE_S.
            s.inFlight &= ~srcBit;
          } else {
            // WAIT_FLAG*(P -> Q): P is transitively subsumed by Q.
            if (s.inFlight & srcBit) {
              s.inFlight &= ~srcBit;
              s.inFlight |= bitFromDense(fl.dst);
              clearSignaledFrom(s, fl.dst);
            }
          }
        }
      }
    }
    return;
  }
  int syncPipe = -1;
  int syncKind = parseInterCoreSync(inst, syncPipe);
  if (syncKind != 0) {
    // Inter-core / intra-block syncs do not drain local pipes.
    return;
  }
  // Mutable scalar loads (complete in-order on PIPE_S; may write args[0] / args[1]).
  if (op == "LD" || op == "LDP" || op == "LD_IO" || op.rfind("LD_", 0) == 0) {
    if (!inst.args.empty()) invalidateRegKey(s, encodeRegKey(inst.args[0]));
    if (op == "LDP" && inst.args.size() >= 2)
      invalidateRegKey(s, encodeRegKey(inst.args[1]));
    return;
  }
  // Mutable scalar stores (exclude private stack-frame spills to X29).
  if (op == "ST" || op == "STP" || op == "ST_IO" || op.rfind("ST_", 0) == 0 ||
      op.rfind("STI_", 0) == 0) {
    bool isStackSpill = (op == "ST_IO" && inst.args.size() >= 2 &&
                         !inst.args[1].virt && inst.args[1].value == 29);
    if (!isStackSpill) s.inFlight |= kPipeSMem;
    return;
  }
  // Unknown / opaque instruction (e.g., SET_CTRL, etc.).
  if (const char* dbg = std::getenv("ACC_A5_BAR_DEBUG"); dbg && dbg[0] == '2') {
    std::cerr << "[bar-unk-fwd] " << op << "\n";
  }
  s.inFlight |= kPipeSync;
}

// Backward dataflow step: computes nextUsed before `inst` given `nextUsed` after `inst`.
void stepBackward(const Instruction& inst, bool inCall, uint32_t& nextUsed) {
  if (inCall || inst.helper >= 0 || inst.opcode == "VF" ||
      inst.opcode == "PUSH_PB" || inst.opcode == "CALL_VF") {
    nextUsed |= kPipeV;
    return;
  }
  if (isBarAll(inst)) {
    nextUsed = 0;
    return;
  }
  int barPipe = -1;
  if (isSinglePipeBar(inst, barPipe)) {
    nextUsed |= bitFromDense(barPipe);
    return;
  }
  if (isPureScalarOrControl(inst)) {
    return;
  }
  const auto& op = inst.opcode;
  if (op == "END" || op == "RET") {
    // Kernel exit: require drain to PIPE_S if anything is in-flight
    // (blocks BAR <P> and P->Q, allows elision when in==0 and P->S drain).
    nextUsed = kPipeExit;
    return;
  }
  if (op == "MOV_X2SPR" || op == "DSB") {
    nextUsed |= kPipeSync;
    return;
  }
  if (op == "ST_DEV" || op == "LD_DEV" || op == "DCCI") {
    nextUsed |= kPipeDev;
    return;
  }
  int asyncP = classifyAsyncPipeOp(op);
  if (asyncP >= 2 && asyncP <= 6) {
    nextUsed |= bitFromDense(asyncP);
    return;
  }
  FlagOp fl = parseFlagOp(inst);
  if (fl.valid) {
    if (fl.isSet) {
      if (fl.src >= 1 && fl.src < kNumDensePipes) nextUsed |= bitFromDense(fl.src);
      else nextUsed |= kPipeSync;
    } else {
      if (fl.dst >= 1 && fl.dst < kNumDensePipes) nextUsed |= bitFromDense(fl.dst);
      else nextUsed |= kPipeSync;
    }
    return;
  }
  int syncPipe = -1;
  int syncKind = parseInterCoreSync(inst, syncPipe);
  if (syncKind == 1) {
    // SET_INTRA_BLOCK / SET_CROSS_CORE:
    // If sourced from an async pipe P (e.g. MTE3, FIX), it executes on pipe P.
    // If sourced from PIPE_S (0), it requires draining to PIPE_S (blocks BAR <P>
    // and P->Q via kPipeExit, but allows P->S drain which stalls PIPE_S).
    if (syncPipe >= 1 && syncPipe < kNumDensePipes) nextUsed |= bitFromDense(syncPipe);
    else if (syncPipe == 0) nextUsed |= kPipeExit;
    else nextUsed |= kPipeDev;
    return;
  }
  if (syncKind == 2) {
    // WAIT_INTRA_BLOCK / WAIT_FLAG_DEV:
    if (syncPipe >= 1 && syncPipe < kNumDensePipes) nextUsed |= bitFromDense(syncPipe);
    else nextUsed |= kPipeSync;
    return;
  }
  if (op == "LD" || op == "LDP" || op == "LD_IO" || op.rfind("LD_", 0) == 0) {
    bool isStackReload = (op == "LD_IO" && inst.args.size() >= 2 &&
                          !inst.args[1].virt && inst.args[1].value == 29);
    if (!isStackReload) nextUsed |= kPipeSRead;
    return;
  }
  if (op == "ST" || op == "STP" || op == "ST_IO" || op.rfind("ST_", 0) == 0 ||
      op.rfind("STI_", 0) == 0) {
    bool isStackSpill = (op == "ST_IO" && inst.args.size() >= 2 &&
                         !inst.args[1].virt && inst.args[1].value == 29);
    if (!isStackSpill) nextUsed |= kPipeSMem;
    return;
  }
  // Unknown / opaque instruction.
  nextUsed |= kPipeDev;
}

struct CFG {
  struct Block {
    size_t begin = 0;
    size_t end = 0; // exclusive
    std::vector<size_t> preds;
    std::vector<size_t> succs;
  };
  std::vector<Block> blocks;
  std::vector<bool> inCall;
  bool valid = false;
};

CFG buildCFG(const MachineFunction& fn) {
  CFG cfg;
  const auto& code = fn.body;
  const size_t n = code.size();
  if (n == 0) return cfg;

  cfg.inCall.assign(n, false);
  bool call = false;
  std::unordered_map<int64_t, size_t> labelToInst;
  for (size_t i = 0; i < n; ++i) {
    const auto& ins = code[i];
    if (ins.helper >= 0) call = true;
    cfg.inCall[i] = call;
    if (ins.opcode == "VF") call = false;

    const auto& op = ins.opcode;
    if (op == "PC_TABLE" || op == "RET" || op.rfind("CALL", 0) == 0)
      return cfg; // bail out conservatively
    if (op.rfind("JUMP", 0) == 0 && !ins.symbolic)
      return cfg; // indirect / non-symbolic jump: bail out conservatively
    if (op == "LABEL") {
      if (ins.args.empty() || ins.args[0].virt) return cfg;
      labelToInst[ins.args[0].value] = i;
    }
  }

  std::vector<bool> isLeader(n, false);
  isLeader[0] = true;
  for (size_t i = 0; i < n; ++i) {
    const auto& ins = code[i];
    if (ins.opcode == "LABEL") isLeader[i] = true;
    if (ins.symbolic && (ins.opcode == "JUMPI" || ins.opcode == "JUMPCI")) {
      if (ins.args.empty() || ins.args[0].virt) return cfg;
      auto it = labelToInst.find(ins.args[0].value);
      if (it == labelToInst.end()) return cfg;
      isLeader[it->second] = true;
      if (i + 1 < n) isLeader[i + 1] = true;
    } else if (ins.opcode == "END") {
      if (i + 1 < n) isLeader[i + 1] = true;
    }
  }

  std::vector<size_t> instToBlock(n, 0);
  for (size_t i = 0; i < n; ++i) {
    if (isLeader[i]) {
      if (!cfg.blocks.empty()) cfg.blocks.back().end = i;
      CFG::Block b;
      b.begin = i;
      cfg.blocks.push_back(std::move(b));
    }
    instToBlock[i] = cfg.blocks.size() - 1;
  }
  if (!cfg.blocks.empty()) cfg.blocks.back().end = n;

  for (size_t bi = 0; bi < cfg.blocks.size(); ++bi) {
    auto& b = cfg.blocks[bi];
    const auto& last = code[b.end - 1];
    auto addEdge = [&](size_t dstBlock) {
      if (std::find(b.succs.begin(), b.succs.end(), dstBlock) == b.succs.end()) {
        b.succs.push_back(dstBlock);
        cfg.blocks[dstBlock].preds.push_back(bi);
      }
    };
    if (last.symbolic && last.opcode == "JUMPI") {
      addEdge(instToBlock[labelToInst[last.args[0].value]]);
    } else if (last.symbolic && last.opcode == "JUMPCI") {
      addEdge(instToBlock[labelToInst[last.args[0].value]]);
      if (bi + 1 < cfg.blocks.size()) addEdge(bi + 1);
    } else if (last.opcode != "END") {
      if (bi + 1 < cfg.blocks.size()) addEdge(bi + 1);
    }
  }

  cfg.valid = true;
  return cfg;
}

struct DataflowResult {
  std::vector<uint32_t> inFlightBefore;
  std::vector<uint32_t> nextUsedAfter;
};

DataflowResult solveDataflow(const MachineFunction& fn, const CFG& cfg) {
  const size_t n = fn.body.size();
  const size_t nb = cfg.blocks.size();
  DataflowResult res;
  res.inFlightBefore.assign(n, 0);
  res.nextUsedAfter.assign(n, 0);

  // 1. Forward dataflow: reachability + inFlight/signaled fixed point.
  std::vector<bool> reachable(nb, false);
  {
    std::vector<size_t> stack = {0};
    reachable[0] = true;
    while (!stack.empty()) {
      size_t u = stack.back();
      stack.pop_back();
      for (size_t v : cfg.blocks[u].succs) {
        if (!reachable[v]) {
          reachable[v] = true;
          stack.push_back(v);
        }
      }
    }
  }

  std::vector<FwdState> blkIn(nb), blkOut(nb);
  std::vector<bool> initialized(nb, false);
  bool changed = true;
  unsigned iters = 0;
  while (changed && iters < 64) {
    changed = false;
    ++iters;
    for (size_t bi = 0; bi < nb; ++bi) {
      if (!reachable[bi]) continue;
      FwdState inState;
      if (bi == 0) {
        // Function entry: all pipes idle, nothing signaled.
      } else {
        bool first = true;
        for (size_t p : cfg.blocks[bi].preds) {
          if (!reachable[p] || !initialized[p]) continue;
          if (first) {
            inState = blkOut[p];
            first = false;
          } else {
            inState.inFlight |= blkOut[p].inFlight;
            for (int r = 0; r < kNumDensePipes; ++r)
              for (int c = 0; c < kNumDensePipes; ++c) {
                inState.signaled[r][c] &= blkOut[p].signaled[r][c];
                if (inState.regSignaled[r][c] != blkOut[p].regSignaled[r][c])
                  inState.regSignaled[r][c] = 0;
              }
          }
        }
        if (first) continue;
      }
      FwdState cur = inState;
      for (size_t i = cfg.blocks[bi].begin; i < cfg.blocks[bi].end; ++i) {
        stepForward(fn.body[i], cfg.inCall[i], cur);
      }
      if (!initialized[bi] || inState != blkIn[bi] || cur != blkOut[bi]) {
        blkIn[bi] = inState;
        blkOut[bi] = cur;
        initialized[bi] = true;
        changed = true;
      }
    }
  }

  for (size_t bi = 0; bi < nb; ++bi) {
    FwdState cur = reachable[bi] ? blkIn[bi] : FwdState{kPipeSync, {}};
    for (size_t i = cfg.blocks[bi].begin; i < cfg.blocks[bi].end; ++i) {
      res.inFlightBefore[i] = cur.inFlight;
      stepForward(fn.body[i], cfg.inCall[i], cur);
    }
  }

  // 2. Backward dataflow: nextUsed fixed point (join = bitwise OR).
  std::vector<uint32_t> bIn(nb, 0), bOut(nb, 0);
  changed = true;
  iters = 0;
  while (changed && iters < 64) {
    changed = false;
    ++iters;
    for (size_t bi = nb; bi-- > 0;) {
      uint32_t outMask = 0;
      if (cfg.blocks[bi].succs.empty()) {
        // Exit block: if it doesn't end in END, conservatively assume kPipeDev.
        const auto& last = fn.body[cfg.blocks[bi].end - 1];
        if (last.opcode != "END") outMask = kPipeDev;
      } else {
        for (size_t s : cfg.blocks[bi].succs) outMask |= bIn[s];
      }
      uint32_t cur = outMask;
      for (size_t i = cfg.blocks[bi].end; i-- > cfg.blocks[bi].begin;) {
        stepBackward(fn.body[i], cfg.inCall[i], cur);
      }
      if (outMask != bOut[bi] || cur != bIn[bi]) {
        bOut[bi] = outMask;
        bIn[bi] = cur;
        changed = true;
      }
    }
  }

  for (size_t bi = 0; bi < nb; ++bi) {
    uint32_t cur = bOut[bi];
    for (size_t i = cfg.blocks[bi].end; i-- > cfg.blocks[bi].begin;) {
      res.nextUsedAfter[i] = cur;
      stepBackward(fn.body[i], cfg.inCall[i], cur);
    }
  }

  return res;
}

using UsedFlags = std::array<std::array<uint8_t, kNumDensePipes>, kNumDensePipes>;

UsedFlags scanUsedFlags(const MachineFunction& fn) {
  UsedFlags used{};
  for (const auto& inst : fn.body) {
    FlagOp fl = parseFlagOp(inst);
    if (!fl.valid) continue;
    if (fl.src < 0 || fl.src >= kNumDensePipes || fl.dst < 0 || fl.dst >= kNumDensePipes) {
      // Unknown pipe: conservatively mark all pairs as used.
      for (auto& row : used) row.fill(0xFF);
      return used;
    }
    if (!fl.isImm || fl.id < 0 || fl.id >= 8) {
      used[fl.src][fl.dst] = 0xFF;
    } else {
      used[fl.src][fl.dst] |= uint8_t(1u << fl.id);
    }
  }
  return used;
}

int findFreeFlagId(const UsedFlags& used, int srcDense, int dstDense) {
  if (srcDense < 0 || srcDense >= kNumDensePipes ||
      dstDense < 0 || dstDense >= kNumDensePipes)
    return -1;
  uint8_t mask = used[srcDense][dstDense];
  for (int id = 0; id < 8; ++id) {
    if ((mask & (1u << id)) == 0) return id;
  }
  return -1;
}

void emitFlagPair(std::vector<Instruction>& out, unsigned group,
                  int srcDense, int dstDense, int id) {
  int64_t srcIsa = isaPipeFromDense(srcDense);
  int64_t dstIsa = isaPipeFromDense(dstDense);
  if (srcDense == 1) {
    out.push_back({"SET_FLAGI_V", {dstIsa, int64_t(id)}, group, -1});
  } else {
    out.push_back({"SET_FLAGI", {srcIsa, dstIsa, int64_t(id)}, group, -1});
  }
  if (dstDense == 1) {
    out.push_back({"WAIT_FLAGI_V", {srcIsa, int64_t(id)}, group, -1});
  } else {
    out.push_back({"WAIT_FLAGI", {srcIsa, dstIsa, int64_t(id)}, group, -1});
  }
}

struct EnvStatsReporter {
  bool enabled = false;
  BarDowngradeStats stats;
  EnvStatsReporter() {
    const char* v = std::getenv("ACC_A5_BAR_STATS");
    enabled = v && v[0] != '\0' && v[0] != '0';
  }
  ~EnvStatsReporter() {
    if (!enabled) return;
    std::cerr << "[acc-a5-bar] total=" << stats.barAllTotal
              << " elided=" << stats.barAllElided
              << " single_pipe=" << stats.barAllToSinglePipe
              << " pipe_flag=" << stats.barAllToPipeFlag
              << " scalar_flag=" << stats.barAllToScalarFlag
              << " kept=" << stats.barAllKept << "\n";
  }
};

EnvStatsReporter& envStats() {
  static EnvStatsReporter reporter;
  return reporter;
}

} // namespace

void downgradeBarAll(MachineFunction& fn, BarDowngradeStats* stats,
                     bool narrowMte3Bar) {
  BarDowngradeStats local;
  for (const auto& inst : fn.body) {
    if (isBarAll(inst)) ++local.barAllTotal;
  }
  if (local.barAllTotal == 0) {
    if (stats) *stats = local;
    return;
  }

  // Phase 1: Exact elision of provably redundant BAR.ALL (inFlight == 0,
  // and not guarding a ST_DEV/LD_DEV/DCCI/END/SET_*.S boundary).
  {
    CFG cfg = buildCFG(fn);
    if (!cfg.valid) {
      local.barAllKept = local.barAllTotal;
      if (stats) *stats = local;
      auto& env = envStats();
      if (env.enabled) {
        env.stats.barAllTotal += local.barAllTotal;
        env.stats.barAllKept += local.barAllKept;
      }
      return;
    }
    DataflowResult df = solveDataflow(fn, cfg);
    std::vector<Instruction> out;
    out.reserve(fn.body.size());
    for (size_t i = 0; i < fn.body.size(); ++i) {
      if (isBarAll(fn.body[i]) && !cfg.inCall[i] &&
          df.inFlightBefore[i] == 0 && (df.nextUsedAfter[i] & kPipeDev) == 0) {
        ++local.barAllElided;
        continue;
      }
      out.push_back(std::move(fn.body[i]));
    }
    fn.body.swap(out);
  }

  // Phase 2: Iterative single-pipe BAR <P> and cross-pipe SET_FLAGI/WAIT_FLAGI
  // downgrades. Recomputing CFG dataflow after each BAR <P> / P->Q downgrade
  // guarantees 100% soundness for downstream BAR.ALL sites.
  UsedFlags usedFlags = scanUsedFlags(fn);
  const unsigned maxIters = local.barAllTotal + 2;
  for (unsigned iter = 0; iter < maxIters; ++iter) {
    CFG cfg = buildCFG(fn);
    if (!cfg.valid) break;
    DataflowResult df = solveDataflow(fn, cfg);

    // First look for one Rule 2 (BAR <P>) or Rule 3 (SET/WAIT P->Q) downgrade.
    bool didNonDraining = false;
    for (size_t i = 0; i < fn.body.size(); ++i) {
      if (!isBarAll(fn.body[i]) || cfg.inCall[i]) continue;
      uint32_t in = df.inFlightBefore[i];
      uint32_t out = df.nextUsedAfter[i];
      if ((in & ~kAsyncPipes) != 0) continue;
      if ((out & kPipeDev) != 0) continue;

      int p = denseFromSingleAsyncBit(in);
      if (p < 0) continue;

      // Rule 2: Single non-V pipe P, and nextUsed is strictly {P}.
      // Never emit BAR 1 (BAR.V) because dav-c310 AIV faults on scalar BAR.V.
      if (p >= 2 && p <= 6 && out == in) {
        fn.body[i].args[0] = Operand(isaPipeFromDense(p));
        ++local.barAllToSinglePipe;
        didNonDraining = true;
        break;
      }

      // Rule 3: Single async pipe P -> single distinct async pipe Q (no scalar mem/sync).
      if ((out & ~kAsyncPipes) == 0) {
        int q = denseFromSingleAsyncBit(out);
        if (q >= 1 && q <= 6 && q != p) {
          // Avoid invalid cross-core-domain pairs (V with M/MTE1/FIX).
          bool pIsV = (p == 1), qIsV = (q == 1);
          bool pIsCubeOnly = (p == 2 || p == 3 || p == 6);
          bool qIsCubeOnly = (q == 2 || q == 3 || q == 6);
          if (!(pIsV && qIsCubeOnly) && !(qIsV && pIsCubeOnly)) {
            int freeId = findFreeFlagId(usedFlags, p, q);
            if (freeId >= 0) {
              unsigned grp = fn.body[i].group;
              std::vector<Instruction> rebuilt;
              rebuilt.reserve(fn.body.size() + 1);
              for (size_t j = 0; j < i; ++j) rebuilt.push_back(std::move(fn.body[j]));
              emitFlagPair(rebuilt, grp, p, q, freeId);
              for (size_t j = i + 1; j < fn.body.size(); ++j)
                rebuilt.push_back(std::move(fn.body[j]));
              fn.body.swap(rebuilt);
              ++local.barAllToPipeFlag;
              didNonDraining = true;
              break;
            }
          }
        }
      }
    }
    if (didNonDraining) continue;

    // No more Rule 2 / Rule 3 downgrades. Now apply Rule 4 (SET/WAIT P->S)
    // in a single batch — since P->S still drains inFlight to 0, these do not
    // weaken downstream BAR.ALL preconditions.
    // Restrict to hardware-proven P->S pairs: V(1), M(2), MTE1(3), MTE2(4), MTE3(5).
    // (Keep FIX(10) as BAR.ALL when draining to S/multiple pipes for conservative safety.)
    std::vector<Instruction> rebuilt;
    rebuilt.reserve(fn.body.size() + 16);
    for (size_t i = 0; i < fn.body.size(); ++i) {
      if (isBarAll(fn.body[i]) && !cfg.inCall[i]) {
        uint32_t in = df.inFlightBefore[i];
        uint32_t out = df.nextUsedAfter[i];
        if (const char* dbg = std::getenv("ACC_A5_BAR_DEBUG"); dbg && dbg[0] != '0') {
          std::cerr << "[bar-kept] idx=" << i << " in=0x" << std::hex << in
                    << " out=0x" << out << std::dec << "\n";
        }
        if ((in & ~kAsyncPipes) == 0 && (out & kPipeDev) == 0) {
          int p = denseFromSingleAsyncBit(in);
          if (p >= 1 && p <= 5) {
            int freeId = findFreeFlagId(usedFlags, p, 0);
            if (freeId >= 0) {
              emitFlagPair(rebuilt, fn.body[i].group, p, 0, freeId);
              ++local.barAllToScalarFlag;
              continue;
            }
          }
        }
      }
      rebuilt.push_back(std::move(fn.body[i]));
    }
    fn.body.swap(rebuilt);
    break;
  }

  // Phase 3 (opt-in via --opt-narrow-mte3-bar):
  //   a) If BAR.ALL is immediately followed (skipping pure scalar ops) by
  //      BAR.MTE3 in the same basic block:
  //        - if only MTE3 is in-flight before BAR.ALL, downgrade BAR.ALL -> BAR.MTE3
  //          and elide the duplicate BAR.MTE3;
  //        - otherwise keep BAR.ALL and elide the redundant trailing BAR.MTE3.
  //   b) If only MTE3 is in-flight before BAR.ALL (inFlight == kPipeMTE3) and
  //      the next non-pure-scalar op in the same basic block is
  //      SET_INTRA_BLOCK*.MTE3 or SET_CROSS_CORE.MTE3, downgrade BAR.ALL -> BAR.MTE3.
  if (narrowMte3Bar) {
    CFG cfg = buildCFG(fn);
    if (cfg.valid) {
      DataflowResult df = solveDataflow(fn, cfg);
      const size_t n = fn.body.size();
      std::vector<bool> erase(n, false);
      for (const auto& blk : cfg.blocks) {
        for (size_t i = blk.begin; i < blk.end; ++i) {
          if (erase[i] || !isBarAll(fn.body[i]) || cfg.inCall[i]) continue;
          // Scan forward in the same basic block past pure scalar ops.
          size_t nextIdx = blk.end;
          for (size_t j = i + 1; j < blk.end; ++j) {
            if (erase[j]) continue;
            if (cfg.inCall[j]) break;
            const auto& nj = fn.body[j];
            if (isPureScalarOrControl(nj) && !nj.symbolic && nj.opcode != "LABEL")
              continue;
            nextIdx = j;
            break;
          }
          if (nextIdx >= blk.end) continue;
          const auto& nextInst = fn.body[nextIdx];
          int barPipe = -1;
          bool onlyMte3Async =
              (df.inFlightBefore[i] & (kAsyncPipes | kPipeDev | kPipeSync)) == kPipeMTE3;
          if (isSinglePipeBar(nextInst, barPipe) && barPipe == 5) {
            // BAR.ALL ... BAR.MTE3 in same BB with no intervening MTE3 op.
            if (onlyMte3Async) {
              fn.body[i].args[0] = Operand(isaPipeFromDense(5));
              erase[nextIdx] = true;
              ++local.barAllToSinglePipe;
            } else {
              // BAR.ALL already drains MTE3; trailing BAR.MTE3 is redundant.
              erase[nextIdx] = true;
            }
            continue;
          }
          int syncPipe = -1;
          int syncKind = parseInterCoreSync(nextInst, syncPipe);
          if (syncKind == 1 && syncPipe == 5 && onlyMte3Async) {
            fn.body[i].args[0] = Operand(isaPipeFromDense(5));
            ++local.barAllToSinglePipe;
          }
        }
      }
      bool anyErased = false;
      for (bool e : erase) if (e) { anyErased = true; break; }
      if (anyErased) {
        std::vector<Instruction> out;
        out.reserve(n);
        for (size_t i = 0; i < n; ++i)
          if (!erase[i]) out.push_back(std::move(fn.body[i]));
        fn.body.swap(out);
      }
    }
  }

  for (const auto& inst : fn.body) {
    if (isBarAll(inst)) ++local.barAllKept;
  }
  if (stats) *stats = local;

  auto& env = envStats();
  if (env.enabled) {
    env.stats.barAllTotal += local.barAllTotal;
    env.stats.barAllElided += local.barAllElided;
    env.stats.barAllToSinglePipe += local.barAllToSinglePipe;
    env.stats.barAllToPipeFlag += local.barAllToPipeFlag;
    env.stats.barAllToScalarFlag += local.barAllToScalarFlag;
    env.stats.barAllKept += local.barAllKept;
  }
}

} // namespace a5
