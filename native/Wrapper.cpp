#include "UBLayout.h"
#include "Wrapper.h"

#include "Isa.h"
#include "UBAnalysis.h"

#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace a5 {
namespace {

void require(bool ok, const char* message) {
  if (!ok) throw std::invalid_argument(std::string("VF wrapper: ") + message);
}

using V = const llvm::Value*;
using T = llvm::Type*;

// Keep scalar constants distinct from symbolic vector results and tuple fields.
struct Sym {
  uint64_t value;
  int field;  // -2: scalar, -1: call result, nonnegative: extractvalue index
  Sym(uint64_t v, int f = -2) : value(v), field(f) {}
  bool operator==(const Sym& other) const { return value == other.value && field == other.field; }
};

struct Effect {
  std::string op;
  std::vector<Sym> inputs;
  bool operator==(const Effect& other) const { return op == other.op && inputs == other.inputs; }
};

using Trace = std::vector<Effect>;

bool ub(T type) { return type->isPointerTy() && type->getPointerAddressSpace() == 6; }

// LLVM does not check prototypes for CCE-specific intrinsic names.
char typeCode(T type) {
  if (type->isVoidTy()) return 'v';
  if (type->isFloatTy()) return 'f';
  if (type->isIntegerTy(32)) return 'i';
  if (ub(type)) return 'p';
  if (auto* vec = llvm::dyn_cast<llvm::FixedVectorType>(type)) {
    auto* elt = vec->getElementType();
    auto n = vec->getNumElements();
    if (n == 256 && elt->isIntegerTy(1)) return 'P';
    if (n == 128 && elt->isBFloatTy()) return 'B';
    if (n == 64 && elt->isFloatTy()) return 'F';
    if (n == 64 && elt->isIntegerTy(32)) return 'I';
    if (n == 32 && elt->isIntegerTy(8)) return 'A';
  }
  if (auto* s = llvm::dyn_cast<llvm::StructType>(type)) {
    if (s->isOpaque() || s->isPacked()) return '?';
    std::string fields;
    for (auto* field : s->elements()) fields += typeCode(field);
    if (fields == "Pi") return 'M';
    if (fields == "BAp") return 'H';
    if (fields == "FAp") return 'L';
    if (fields == "Ap") return 'S';
  }
  return '?';
}

void checkSignature(const llvm::CallInst& call, const std::string& op) {
  // The first character denotes the result. Uppercase codes denote vectors
  // and aggregates, lowercase codes denote scalar and address operands.
  static const std::unordered_map<std::string, std::string> signatures = {
      {"plt.b16.v300","Mi"}, {"vldsx1.v128bf16","Bpiii"}, {"vstsx1.v128bf16","vBpiiiP"},
      {"plt.b32.v300","Mi"}, {"pset.b32","Pi"}, {"vci.v64i32","Iii"},
      {"vbr.signed.v64i32","Ii"}, {"vdups.m.v64i32","IIiPi"}, {"vbr.v64f32","Ff"},
      {"init.vector.align.data","A"}, {"vldas","Ap"}, {"vldus.v64f32","LpA"},
      {"vldus.post.v128bf16","HpAi"}, {"vstus.post.v128bf16","SBpiA"},
      {"vldus.post.v64f32","LpAi"}, {"vstus.post.v64f32","SFpiA"}, {"vstas","vApii"},
      {"vldsx1.v64f32","Fpiii"}, {"vldsx1.v64i32","Ipiii"}, {"vstsx1.v64f32","vFpiiiP"}, {"vstsx1.v64i32","vIpiiiP"},
      {"vcmp.gt.s.z.v64f32","PFFP"}, {"vsel.v64f32","FFFP"}, {"vsel.v64i32","IIIP"},
      {"vcmax.s.x.v64f32","FFP"}, {"vdup.z.v64f32","FFPi"}, {"vcmp.eq.s.z.v64f32","PFFP"},
      {"vmul.s.x.v64i32","IIIP"}, {"vadd.s.x.v64i32","IIIP"},
      {"vcmin.s.x.v64i32","IIP"}, {"vcadd.s.x.v64i32.v64i32","IIP"}};
  auto it = signatures.find(op);
  std::string actual(1, typeCode(call.getType()));
  for (const auto& arg : call.args()) actual += typeCode(arg->getType());
  require(it != signatures.end() && actual == it->second, "unsupported intrinsic or signature");
}

// Evaluate only the scalar control path. The vector expressions are retained
// symbolically so that matching the call names alone cannot authorize a rewrite.
class Evaluator {
  std::unordered_map<V, Sym> env;
  Trace effects;
  bool bf16Tile = false;

  Sym get(V v) const {
    if (auto* n = llvm::dyn_cast<llvm::ConstantInt>(v)) {
      require(n->getBitWidth() <= 64, "unsupported integer width");
      return n->getZExtValue();
    }
    auto it = env.find(v);
    require(it != env.end(), "unresolved value");
    return it->second;
  }

  uint64_t integer(V v) const {
    auto x = get(v);
    require(x.field == -2, "dynamic scalar control");
    return x.value;
  }

  Sym evaluate(const llvm::Instruction& inst, const llvm::BasicBlock* previous) {
    if (auto* phi = llvm::dyn_cast<llvm::PHINode>(&inst)) {
      require(previous && phi->getBasicBlockIndex(previous) >= 0, "invalid PHI");
      return get(phi->getIncomingValueForBlock(previous));
    }
    if (auto* call = llvm::dyn_cast<llvm::CallInst>(&inst)) {
      auto* fn = call->getCalledFunction();
      require(fn && fn->isDeclaration() && !fn->isVarArg() && !call->hasOperandBundles(),
              "unsupported function call");
      auto name = fn->getName();
      require(name.consume_front("llvm.hivm."), "expected HIVM intrinsic");
      checkSignature(*call, name.str());
      Effect effect{name.str(), {}};
      for (const auto& arg : call->args()) effect.inputs.push_back(get(arg.get()));
      effects.push_back(std::move(effect));
      return Sym(effects.size()-1, -1);
    }
    if (auto* e = llvm::dyn_cast<llvm::ExtractValueInst>(&inst)) {
      auto tuple = get(e->getAggregateOperand());
      require(tuple.field == -1 && e->getNumIndices() == 1, "unexpected aggregate");
      return Sym(tuple.value, static_cast<int>(e->getIndices()[0]));
    }
    if (auto* g = llvm::dyn_cast<llvm::GetElementPtrInst>(&inst)) {
      auto* elem = g->getSourceElementType();
      require(ub(g->getType()) && (bf16Tile ? elem->isBFloatTy() : elem->isFloatTy()) &&
              g->getNumIndices() == 1 && g->getOperand(1)->getType()->isIntegerTy(64),
              "unexpected vector address");
      uint64_t idx = integer(g->getOperand(1)), base = integer(g->getPointerOperand());
      require(idx < ubCapacity && base < ubCapacity, "address overflow");
      return base + (bf16Tile ? 2 : 4)*idx;
    }
    if (auto* cast = llvm::dyn_cast<llvm::CastInst>(&inst)) {
      require(cast->getDestTy()->isIntegerTy() &&
              llvm::isa<llvm::ZExtInst, llvm::TruncInst, llvm::PtrToIntInst>(cast),
              "unexpected cast");
      unsigned width = cast->getDestTy()->getIntegerBitWidth();
      require(width == 16 || width == 32 || width == 64, "unsupported integer cast");
      return integer(cast->getOperand(0)) & (UINT64_MAX >> (64-width));
    }
    if (auto* cmp = llvm::dyn_cast<llvm::ICmpInst>(&inst)) {
      auto x = integer(cmp->getOperand(0)), y = integer(cmp->getOperand(1));
      if (cmp->getPredicate() == llvm::ICmpInst::ICMP_EQ) return x == y;
      if (cmp->getPredicate() == llvm::ICmpInst::ICMP_ULT) return x < y;
    }
    if (auto* select = llvm::dyn_cast<llvm::SelectInst>(&inst)) {
      require(select->getType()->isIntegerTy(1), "expected scalar predicate select");
      return get(integer(select->getCondition()) ? select->getTrueValue() : select->getFalseValue());
    }
    if (auto* bin = llvm::dyn_cast<llvm::BinaryOperator>(&inst)) {
      auto* type = llvm::dyn_cast<llvm::IntegerType>(bin->getType());
      require(type && (type->getBitWidth() == 16 || type->getBitWidth() == 32 ||
                       type->getBitWidth() == 64), "unsupported binary type");
      auto width = type->getBitWidth();
      auto x = integer(bin->getOperand(0)), y = integer(bin->getOperand(1));
      auto max = UINT64_MAX >> (64-width);
      switch (bin->getOpcode()) {
      case llvm::Instruction::Add:
        require(x <= max-y, "addition overflow");
        return x+y;
      case llvm::Instruction::Mul:
        require(!y || x <= max/y, "multiplication overflow");
        return x*y;
      case llvm::Instruction::Shl:
        require(y < width && x <= (max >> y), "shift overflow");
        return x << y;
      case llvm::Instruction::And: return x & y;
      case llvm::Instruction::Or: return x | y;
      case llvm::Instruction::LShr:
        require(y < width, "shift overflow");
        return x >> y;
      case llvm::Instruction::SDiv:
        require(y && x <= max/2 && y <= max/2, "expected nonnegative division");
        return x/y;
      default: break;
      }
    }
    throw std::invalid_argument("VF wrapper: unexpected instruction or side effect");
  }

public:
  explicit Evaluator(bool bf16 = false) : bf16Tile(bf16) {}
  Trace run(const llvm::Function& fn, const std::vector<uint32_t>& words, unsigned visits = 1) {
    for (const auto& arg : fn.args()) env.emplace(&arg, words.at(arg.getArgNo()));
    std::unordered_map<const llvm::BasicBlock*,unsigned> visited;
    const llvm::BasicBlock* previous = nullptr;
    auto* block = &fn.getEntryBlock();
    for (;;) {
      require(++visited[block] <= visits, "too many wrapper iterations");
      // PHIs on the backedge read the previous iteration simultaneously.
      std::vector<std::pair<V,Sym>> phis;
      for (const auto& phi : block->phis()) phis.emplace_back(&phi, evaluate(phi, previous));
      for (const auto& phi : phis) env.insert_or_assign(phi.first, phi.second);
      for (const auto& inst : *block) {
        if (inst.isTerminator()) break;
        if (!llvm::isa<llvm::PHINode>(inst)) env.insert_or_assign(&inst, evaluate(inst, previous));
      }
      auto* term = block->getTerminator();
      if (llvm::isa<llvm::ReturnInst>(term)) return std::move(effects);
      auto* br = llvm::dyn_cast<llvm::BranchInst>(term);
      require(br, "unsupported terminator");
      previous = block;
      block = br->getSuccessor(br->isUnconditional() || integer(br->getCondition()) ? 0 : 1);
    }
  }
};

Sym call(unsigned i) { return Sym(i, -1); }
Sym extract(unsigned i) { return Sym(i, 0); }

// Canonicalize independent vector expressions by their operands. Memory
// operations retain their sequence numbers, so two reads of one address
// cannot silently exchange consumers across an intervening store.
bool equivalent(const Trace& actual, const Trace& expected) {
  if (actual.size()!=expected.size()) return false;
  if (actual==expected) return true;
  using Node = std::pair<Effect, size_t>;
  std::vector<Node> nodes;
  auto graph = [&](const Trace& trace) {
    std::vector<size_t> ids;
    size_t memory = 0;
    for (auto op : trace) {
      for (auto& input : op.inputs) {
        if (input.field==-2) continue;
        require(input.value<ids.size(), "invalid expression dependency");
        input.value = ids[input.value];
      }
      bool ordered = op.op.rfind("vld",0)==0 || op.op.rfind("vst",0)==0;
      Node key{std::move(op), ordered ? ++memory : 0};
      auto it = std::find(nodes.begin(),nodes.end(),key);
      ids.push_back(it-nodes.begin());
      if (it==nodes.end()) nodes.push_back(std::move(key));
    }
    std::sort(ids.begin(),ids.end());
    return ids;
  };
  auto reference = graph(expected);
  return graph(actual)==reference;
}

bool hasIntrinsic(const llvm::Function& fn, llvm::StringRef name) {
  for (const auto& bb:fn) for (const auto& inst:bb)
    if (auto* call=llvm::dyn_cast<llvm::CallInst>(&inst); call && call->getCalledFunction() &&
        call->getCalledFunction()->getName()==name) return true;
  return false;
}

void validateCopy(const llvm::Function& fn, uint32_t src, uint32_t dst, unsigned limit, bool bf16) {
  const unsigned lanes=bf16 ? 128 : 64;
  require(fn.getArg(0)->getType()->isIntegerTy(64) && ub(fn.getArg(1)->getType()) &&
          fn.getArg(2)->getType()->isPointerTy() && !fn.getArg(2)->getType()->getPointerAddressSpace() &&
          fn.getArg(2)->use_empty() && ub(fn.getArg(3)->getType()), "invalid copy ABI or live aggregate");
  // Each permitted length must use exactly the same predicate as the store.
  for (uint32_t n = 0; n <= limit; ++n) {
    Trace want;
    for (unsigned i = 0; i*lanes < n; ++i) {
      // Retain the symbolic PLT count dependency, not merely a matching
      // sequence of intrinsic names. Offsets are expressed in bytes.
      const unsigned pos = 3*i;
      want.push_back({bf16 ? "plt.b16.v300" : "plt.b32.v300", {i ? Sym(pos-3,1) : Sym(n)}});
      want.push_back({bf16 ? "vldsx1.v128bf16" : "vldsx1.v64f32", {src,256*i,0,0}});
      want.push_back({bf16 ? "vstsx1.v128bf16" : "vstsx1.v64f32",
                      {call(pos+1),dst,256*i,bf16 ? 1u : 2u,0,extract(pos)}});
    }
    auto actual=Evaluator().run(fn, {n,src,0,dst}, limit/lanes);
    // Both signatures transfer unmodified 32-bit lanes, including NaN bits.
    for (auto& op:actual) {
      if (op.op=="vldsx1.v64i32") op.op="vldsx1.v64f32";
      if (op.op=="vstsx1.v64i32") op.op="vstsx1.v64f32";
    }
    require(equivalent(actual,want), "unrecognized masked copy");
  }
}

void validateArgmax(const llvm::Function& fn, const std::vector<uint32_t>& w) {
  for (const auto& arg : fn.args()) {
    unsigned i = arg.getArgNo();
    auto* t = arg.getType();
    require(i >= 1 && i <= 3 ? ub(t) : i == 8 ? t->isFloatTy() : t->isIntegerTy(16),
            "invalid reduction ABI");
  }
  // Evaluate strides, iteration bounds and the initial scalar at the
  // actual call site. An unused stride need not be one. The full-width
  // predicate and the two output addresses are proved by the trace.
  // One chunk, strict GT initialization, equality with the maximum, then
  // minimum lane number to select the first occurrence of a tied maximum.
  Trace want = {
      {"pset.b32",{0}}, {"pset.b32",{1}}, {"vci.v64i32",{0,0}},
      {"vbr.signed.v64i32",{1}}, {"vdups.m.v64i32",{call(3),64,call(0),0}},
      {"vbr.v64f32",{w[8]}}, {"vbr.signed.v64i32",{0}}, {"plt.b32.v300",{64}},
      {"init.vector.align.data",{}}, {"vldas",{w[1]}}, {"vldus.v64f32",{w[1],call(9)}},
      {"vbr.signed.v64i32",{0}}, {"vcmp.gt.s.z.v64f32",{extract(10),call(5),extract(7)}},
      {"vsel.v64f32",{extract(10),call(5),call(12)}},
      {"vsel.v64i32",{call(11),call(6),call(12)}},
      {"vcmax.s.x.v64f32",{call(13),call(0)}},
      {"vstsx1.v64f32",{call(15),w[2],0,5,0,call(0)}},
      {"vdup.z.v64f32",{call(15),call(0),1}},
      {"vcmp.eq.s.z.v64f32",{call(17),call(13),call(0)}},
      {"vmul.s.x.v64i32",{call(14),call(4),call(18)}},
      {"vadd.s.x.v64i32",{call(19),call(2),call(18)}},
      {"vcmin.s.x.v64i32",{call(20),call(18)}},
      {"vcadd.s.x.v64i32.v64i32",{call(21),call(1)}},
      {"vstsx1.v64i32",{call(22),w[3],0,5,0,call(0)}}};
  require(equivalent(Evaluator().run(fn, w), want), "unrecognized first-index argmax");
}

// Interpret the postincrement address and alignment tuples of a tile
// stream. All reads must be stored exactly once at the same row and column.
void checkTileTrace(const Trace& trace, unsigned rows, unsigned n, uint32_t src, uint32_t dst,
                    unsigned srcStride, unsigned dstStride, bool bf16 = false) {
  const unsigned elementBytes = bf16 ? 2 : 4;
  const auto loadOp = bf16 ? "vldus.post.v128bf16" : "vldus.post.v64f32";
  const auto storeOp = bf16 ? "vstus.post.v128bf16" : "vstus.post.v64f32";
  struct State {
    enum Kind { Empty, Read, Write, Flushed, Consumed } kind = Empty;
    unsigned address = 0, next = 0;
    bool stored = false;
  };
  std::vector<State> states(trace.size());
  std::vector<unsigned> written(rows);
  for (unsigned i=0;i<trace.size();++i) {
    const auto& effect = trace[i];
    const auto& a = effect.inputs;
    auto& out = states[i];
    auto ptr = [&](Sym p, State::Kind k) {
      if (p.field == -2) {
        require(p.value < ub_analysis::capacity,"tile address overflow");
        return unsigned(p.value);
      }
      require(p.value<i && p.field==(k==State::Read ? 2 : 1), "invalid postincrement address");
      const auto& base = states[p.value];
      require(base.kind==k, "unrelated postincrement address");
      return base.next;
    };
    if (effect.op=="init.vector.align.data") continue;
    if (effect.op=="vldas") {
      out.kind=State::Read;
      out.next=ptr(a[0],State::Read);
      out.stored=true;
      continue;
    }
    if (effect.op=="vstas") {
      require(a[0].field==0 && a[0].value<i && a[1]==Sym(a[0].value,1) &&
              a[2]==Sym(0) && a[3]==Sym(0) && states[a[0].value].kind==State::Write,
              "unmatched tile flush");
      states[a[0].value].kind=State::Flushed;
      out.kind=State::Consumed;
      continue;
    }
    bool load=effect.op==loadOp;
    require(load || effect.op==storeOp,"unexpected tile effect");
    out.kind=load ? State::Read : State::Write;
    out.address=ptr(a[load ? 0 : 1],out.kind);
    require(a[2].field==-2 && a[2].value>0 && a[2].value<=256 && a[2].value%elementBytes==0,
            "invalid tile transfer size");
    out.next=out.address+a[2].value;
    auto align=a[load ? 1 : 3];
    require(align.value<i,"invalid tile alignment token");
    auto& prior=states[align.value];
    if (load) {
      require(prior.kind==State::Read && prior.next==out.address &&
              align.field==(trace[align.value].op=="vldas" ? -1 : 1),"invalid tile read cursor");
    } else {
      require((prior.kind==State::Empty && align.field==-1) ||
              (prior.kind==State::Flushed && align.field==0) ||
              (prior.kind==State::Write && prior.next==out.address && align.field==0),
              "invalid tile store cursor");
      auto data=a[0];
      require(data.field==0 && data.value<i &&
              trace[data.value].op==loadOp,"unrelated tile data");
      auto& read=states[data.value];
      require(out.address>=dst,"invalid tile destination");
      unsigned row=(out.address-dst)/dstStride, col=(out.address-dst)%dstStride;
      require(row<rows && !read.stored && read.address==src+row*srcStride+col &&
              read.next-read.address==a[2].value && col+a[2].value<=n*elementBytes,"mismatched tile data");
      require(col==written[row],"noncontiguous tile copy");
      read.stored=true;
      written[row]+=a[2].value;
    }
    prior.kind=State::Consumed;
  }
  for (unsigned i=0;i<trace.size();++i)
    require(states[i].kind!=State::Write &&
            (trace[i].op!="vldas" || states[i].kind==State::Consumed) &&
            (trace[i].op!=loadOp || states[i].stored),"unfinished tile stream");
  for (unsigned i=0;i<rows;++i) require(written[i]==elementBytes*n,"incomplete tile row");
}

// Copy BF16 rows with independent source and destination pitches.
// Evaluate each address variant independently, including
// combinations of selected bases that may overlap only on one edge.
std::pair<std::vector<uint8_t>,std::vector<VFWord>>
packRows(const llvm::CallInst& site) {
  using namespace llvm;
  auto scalar=[&](unsigned i) {
    auto* n=dyn_cast<ConstantInt>(site.getArgOperand(i));
    require(n && n->getZExtValue() && n->getZExtValue()<=ubCapacity,"invalid packed tile extent");
    return unsigned(n->getZExtValue());
  };
  auto rows=scalar(0), width=scalar(1), pitch=scalar(2), outPitch=scalar(4);
  const unsigned bytes=2*width, stride=2*pitch, outStride=2*outPitch;
  require(width<=pitch && width<=outPitch && !(pitch%16) &&
          (outPitch==width || !(outPitch%16)) &&
          rows<=ubCapacity/std::max(stride,outStride),"invalid packed tile stride");
  auto bases=[&](unsigned i, unsigned span, unsigned alignment) {
    auto* p=site.getArgOperand(i);
    require(ub(p->getType()),"invalid packed tile pointer");
    auto base=[&](V addr) {
      if (isa<ConstantPointerNull>(addr)) return 0u;
      auto* c=dyn_cast<ConstantExpr>(addr);
      auto* n=c && c->getOpcode()==llvm::Instruction::IntToPtr ?
          dyn_cast<ConstantInt>(c->getOperand(0)) : nullptr;
      require(n && n->getBitWidth()==64 && n->getZExtValue()<=ubCapacity-span &&
              !(n->getZExtValue()%alignment),"invalid packed tile base");
      return unsigned(n->getZExtValue());
    };
    if (auto* sel=dyn_cast<SelectInst>(p))
      return std::vector<unsigned>{base(sel->getTrueValue()),base(sel->getFalseValue())};
    return std::vector<unsigned>{base(p)};
  };
  auto srcs=bases(3,rows*stride,32), dsts=bases(5,rows*outStride,2);
  for (auto src : srcs) for (auto dst : dsts) {
    require(src+rows*stride<=dst || dst+rows*outStride<=src,"overlapping packed tile");
    auto trace=Evaluator(true).run(*site.getCalledFunction(),
                                  {rows,width,pitch,src,outPitch,dst,0,0,0},rows*(1+(bytes+255)/256)+1);
    checkTileTrace(trace,rows,width,src,dst,stride,outStride,true);
  }
  std::vector<uint8_t> code;
  auto emit=[&](const char* op,const std::vector<int64_t>& args) {
    auto data=encode(op,args);
    code.insert(code.end(),data.begin(),data.end());
  };
  auto word=[&](unsigned i,const std::vector<unsigned>& values)->VFWord {
    if (values.size()==1) return values[0];
    return site.getArgOperand(i);
  };
  std::vector<VFWord> payload{word(3,srcs),word(5,dsts),rows};
  emit("SMEM_BAR_VST_VLD",{});
  if (bytes==outStride && stride<=256 && stride!=bytes) {
    // One continuous store stream suffices for short packed rows.
    emit("SMOV",{0,2,1});
    emit("SMOV",{1,4,1});
    emit("VLOOPV2",{6,4,1,1});
    emit("VLDAS",{0,32});
    emit("VLDUI",{0,0,32,bytes});
    emit("VSTUI",{0,33,bytes,0});
    emit("SADDI_B32",{0,64,stride-bytes});
    emit("VSTAI",{0,33,0,0});
  } else {
    // Keep the two row bases in S66/S67, apart from the postincrement
    // cursors S64/S65. A flush per row leaves both padding regions intact,
    // including when the first output element is not 32-byte aligned.
    unsigned body=6+2*((bytes+255)/256);
    require(body<8192,"packed tile row exceeds VLOOPV2");
    payload.emplace_back(stride);
    payload.emplace_back(outStride);
    emit("SMOV",{2,2,1});
    emit("SMOV",{3,4,1});
    emit("VLOOPV2",{6,body,1,1});
    emit("SMOV",{0,68,1});
    emit("SMOV",{1,70,1});
    emit("VLDAS",{0,32});
    for (unsigned at=0;at<bytes;at+=256) {
      unsigned length=std::min(256u,bytes-at);
      emit("VLDUI",{0,0,32,length});
      emit("VSTUI",{0,33,length,0});
    }
    emit("VSTAI",{0,33,0,0});
    emit("SADD_B32",{2,68,8});
    emit("SADD_B32",{3,70,10});
  }
  emit("SEND",{});
  return {code,payload};
}
}  // namespace

StreamABI streamABI(const llvm::Function& fn) {
  if (!fn.hasInternalLinkage() || fn.getCallingConv()!=999 || fn.isVarArg() ||
      !fn.getReturnType()->isVoidTy() || fn.empty()) return StreamABI::Other;
  auto type = [&](unsigned i) { return fn.getArg(i)->getType(); };
  auto scratch = [&](unsigned i) {
    return type(i)->isPointerTy() && type(i)->getPointerAddressSpace()==0;
  };
  switch (fn.arg_size()) {
    case 4:
      if (type(0)->isIntegerTy(64) && ub(type(1)) && scratch(2) && ub(type(3)))
        return StreamABI::MaskedCopy;
      break;
    case 9:
      for (unsigned i : {0u,1u,2u,4u})
        if (!type(i)->isIntegerTy(64)) return StreamABI::Other;
      if (ub(type(3)) && ub(type(5)) && scratch(6) && scratch(7) && scratch(8))
        return StreamABI::TileCopy;
      break;
    case 10:
      for (unsigned i : {0u,4u,5u,6u,7u,9u})
        if (!type(i)->isIntegerTy(16)) return StreamABI::Other;
      if (ub(type(1)) && ub(type(2)) && ub(type(3)) && type(8)->isFloatTy())
        return StreamABI::IndexedReduction;
      break;
  }
  return StreamABI::Other;
}

std::pair<std::vector<uint8_t>, std::vector<VFWord>> lowerTileCopy(const llvm::CallInst& site) {
  using namespace ub_analysis;
  const auto& fn=*site.getCalledFunction();
  require(fn.hasInternalLinkage() && fn.getCallingConv()==999 && !fn.empty() &&
          !fn.isVarArg() && site.arg_size()==9 && fn.arg_size()==9 && fn.getReturnType()->isVoidTy() &&
          !site.hasOperandBundles(), "invalid tile copy signature");
  auto arg=[&](unsigned i) { return site.getArgOperand(i); };
  for (unsigned i:{0u,1u,2u,4u})
    require(arg(i)->getType()->isIntegerTy(64),"invalid tile scalar type");
  for (unsigned i=6;i<9;++i)
    require(isa<ConstantPointerNull>(arg(i)) && fn.getArg(i)->use_empty(),"live tile alignment slot");
  if (isa<ConstantInt>(arg(0)) && isa<ConstantInt>(arg(1)) &&
      hasIntrinsic(fn,"llvm.hivm.vldus.post.v128bf16")) return packRows(site);
  DominatorTree dt(*const_cast<Function*>(site.getFunction()));
  unsigned height=limit(arg(0),site.getParent(),dt), width=limit(arg(1),site.getParent(),dt);
  auto* pitch = dyn_cast<ConstantInt>(arg(2));
  // SCBZI carries a signed 10-bit displacement in instruction words.
  // Derive the maximum row count from the emitted loop, and the maximum
  // pitch from the signed 16-bit byte offsets used for row starts.
  constexpr unsigned rowWords=12, branchReach=(1u<<9)-1;
  require(height && height<=branchReach/rowWords && width && pitch &&
          pitch->getZExtValue()<=32768/sizeof(float) &&
          pitch->getZExtValue()>=width && pitch->getZExtValue()%64==0 && arg(2)==arg(4),
          "unsupported tile extent or stride");
  unsigned pitchWords=pitch->getZExtValue(), stride=pitchWords*4;
  require((height-1)*stride<32768, "tile offsets exceed signed 16-bit immediates");
  auto address=[&](unsigned i) {
    auto* ptr=dyn_cast<ConstantExpr>(arg(i));
    require(ub(arg(i)->getType()) && ptr && ptr->getOpcode()==llvm::Instruction::IntToPtr,
            "expected a static tile base");
    auto* value=dyn_cast<ConstantInt>(ptr->getOperand(0));
    require(value && value->getBitWidth()==64 && !(value->getZExtValue()%32) &&
            value->getZExtValue()<=capacity-height*stride,"invalid tile base");
    return unsigned(value->getZExtValue());
  };
  unsigned src=address(3), dst=address(5);
  require(src+height*stride<=dst || dst+height*stride<=src,"overlapping tile copy");
  auto edge=[&](unsigned bits,bool zero) {
    return guarded(site.getParent(),dt,[&](auto pred,auto* a,auto* b) {
      auto* mask=op(a,llvm::Instruction::And);
      return pred==(zero ? ICmpInst::ICMP_EQ : ICmpInst::ICMP_NE) && is(b,0) && mask &&
             mask->getOperand(0)==arg(1) && is(mask->getOperand(1),bits);
    });
  };
  bool odd=edge(64,false);
  require(edge(7,false) && (odd ? width>64 : edge(64,true)),"unknown tile remainder");
  for (unsigned r=1;r<=height;++r) for (unsigned c=1;c<=width;++c) {
    if (!(c&7) || bool(c&64)!=odd) continue;
    auto trace=Evaluator().run(fn,{r,c,pitchWords,src,pitchWords,dst,0,0,0},height*(pitchWords/64));
    checkTileTrace(trace,r,c,src,dst,stride,stride);
  }
  std::vector<uint8_t> code;
  auto emit=[&](const char* op,const std::vector<int64_t>& args) {
    auto data=encode(op,args);
    code.insert(code.end(),data.begin(),data.end());
  };
  // PB S2/S4/S6/S8 = rows, cols, source and destination. S68 and S70
  // are reinitialized for the PLT loop on each row. Stop before row N.
  emit("SMEM_BAR_VST_VLD",{});
  emit("SMOV",{4,2,1});
  for (unsigned r=0;r<height;++r) {
    emit("SCBZI_U32_EQ",{72,rowWords*(height-r)});
    emit("SSUBI_B32",{4,72,1});
    emit("SMOVI",{5,r*stride});
    emit("SADD_B32",{0,6,74});
    emit("SADD_B32",{1,8,74});
    emit("SADDI_B32",{2,4,63});
    emit("SMOV",{3,4,1});
    emit("SSHRI_U32",{2,68,6});
    emit("VLOOPV2",{68,3,1,1});
    emit("VLDI",{0,32,8,0,1});
    emit("PLT",{1,70,2});
    emit("VSTI",{0,33,8,1,2,1});
  }
  emit("SEND",{});
  return {code,{arg(0),arg(1),src,dst}};
}

std::pair<std::vector<uint8_t>, std::vector<VFWord>>
lowerWrapper(const llvm::Function& fn, const std::vector<VFWord>& args,
             unsigned copyUpper, bool useLoop) {
  require(fn.hasInternalLinkage() && fn.getCallingConv() == 999 && !fn.empty() &&
          !fn.isVarArg() && fn.getReturnType()->isVoidTy() && fn.arg_size() == args.size(),
          "invalid wrapper definition");
  std::vector<uint8_t> code;
  auto emit = [&](const char* op, const std::vector<int64_t>& fields = {}) {
    auto bytes = encode(op, fields);
    code.insert(code.end(), bytes.begin(), bytes.end());
  };
  auto address = [&](unsigned i, unsigned size) {
    auto* value = std::get_if<uint32_t>(&args[i]);
    require(value && !(*value % 32) && *value <= ubCapacity-size, "invalid UB address");
    return *value;
  };
  if (streamABI(fn) == StreamABI::MaskedCopy && args.size() == 4) {
    if (auto* n = std::get_if<uint32_t>(&args[0])) copyUpper = *n;
    else {
      auto* value = std::get<V>(args[0]);
      require(value && value->getType()->isIntegerTy(64) && !llvm::isa<llvm::Constant>(value),
              "expected a bounded i64 count");
    }
    require(args[2] == VFWord{uint32_t(0)}, "expected dead slot");
    // Round up to the full 256-byte vector touched by the last load. The
    // unrolled path issues one load even if its store predicate is empty.
    const bool bf16=hasIntrinsic(fn,"llvm.hivm.vldsx1.v128bf16");
    const unsigned elementBytes=bf16 ? 2 : 4, lanes=256/elementBytes;
    const int width=bf16 ? 1 : 2;
    require(copyUpper <= ubCapacity/elementBytes, "copy length exceeds UB");
    const unsigned vectors = copyUpper ? (copyUpper+lanes-1)/lanes : 1;
    const unsigned limit = vectors*lanes;
    const unsigned bytes = limit*elementBytes;
    auto src = address(1,bytes), dst = address(3,bytes);
    // Even a masked load occupies a vector. For a single vector the
    // source is completely read before the masked store. Only the live
    // prefix must be disjoint. Keep full footprints inside the UB.
    unsigned live = vectors == 1 ? copyUpper*elementBytes : bytes;
    require(src+live <= dst || dst+live <= src, "overlapping UB copy");
    validateCopy(fn, src, dst, limit, bf16);
    emit("SMEM_BAR_VST_VLD");
    if (useLoop || vectors > 1) {
      // PB words S2/S4/S6 contain source, destination and count. Mirror the
      // masked stream loop: post-increment addresses, PLT writes back S67.
      constexpr int trips = 64+2*2, tail = 64+2*3;
      emit("SMOV",{0,2,1});
      emit("SMOV",{1,4,1});
      emit("SADDI_B32",{2,6,lanes-1});
      emit("SMOV",{3,6,1});
      emit("SSHRI_U32",{2,trips,bf16 ? 7 : 6});
      emit("SCBZI_U32_EQ",{trips,5}); // zero trips jump directly to SEND
      emit("VLOOPV2",{trips,3,1,1});
      emit("VLDI",{0,32,8,0,1});
      emit("PLT",{1,tail,width});
      emit("VSTI",{0,33,8,1,width,1});
      emit("SEND");
      return {code, {args[1],args[3],args[0]}};
    }
    emit("SMOV",{0,2,1});
    emit("VLDI",{0,2,0,0});
    emit("PLT",{1,64,width});
    emit("VSTI",{0,3,0,1,width});
    emit("SEND");
    return {code, {args[0],args[1],args[3]}};
  }
  require(streamABI(fn) == StreamABI::IndexedReduction && args.size() == 10, "unknown wrapper");
  std::vector<uint32_t> w;
  for (const auto& arg : args) {
    auto* value = std::get_if<uint32_t>(&arg);
    require(value, "expected static argmax arguments");
    w.push_back(*value);
  }
  auto src = address(1,256), value = address(2,4), index = address(3,4);
  require(value != index && (value < src || value >= src+256) && (index < src || index >= src+256),
          "overlapping reduction operands");
  validateArgmax(fn, w);
  emit("VLDI",{0,1,0,0});
  emit("PSET",{1,0,2});
  emit("VBR",{1,8,2});
  emit("VCI_I32",{2,10});
  emit("VCMP_GT",{2,0,1,1});
  emit("VSEL",{0,0,1,2});
  emit("VCMAX",{1,0,1});
  emit("VSTI",{1,2,0,1,5});
  emit("VDUP_F32",{1,1,1});
  emit("VCMP_EQ",{2,1,0,1});
  emit("VCMIN_I32",{2,2,2});
  emit("VSTI",{2,3,0,1,5});
  emit("SEND");
  return {code, {args[1],args[2],args[3],args[8],uint32_t(0)}};
}

}  // namespace a5
