#include "UBLayout.h"
#include "VectorSSA.h"
#include "Isa.h"

#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Intrinsics.h>
#include <algorithm>
#include <array>
#include <map>
#include <stdexcept>
#include <string>

namespace a5 {
namespace {
using namespace llvm;
using V = const Value*;
using Block = const BasicBlock*;

void require(bool ok, const char* why) {
  if (!ok) throw std::invalid_argument(std::string("dynamic VF copy: ")+why);
}

bool number(V v, uint32_t n) {
  auto* k = dyn_cast<ConstantInt>(v);
  return k && k->getType()->isIntegerTy(32) && k->equalsInt(n);
}

V left(V v, unsigned opcode, uint32_t rhs) {
  auto* op = dyn_cast<BinaryOperator>(v);
  require(op && op->getOpcode()==opcode && number(op->getOperand(1),rhs), "invalid length arithmetic");
  return op->getOperand(0);
}

V incoming(V v, Block src) {
  auto* phi = dyn_cast<PHINode>(v);
  require(phi && phi->getNumIncomingValues()==2 && phi->getBasicBlockIndex(src)>=0,
          "expected stream phi edge");
  return phi->getIncomingValueForBlock(src);
}

bool extract(V v, V aggregate, unsigned index) {
  auto* e = dyn_cast<ExtractValueInst>(v);
  return e && e->getNumIndices()==1 && e->getIndices()[0]==index &&
         e->getAggregateOperand()==aggregate;
}

const BranchInst* branch(Block b) {
  auto* br = dyn_cast<BranchInst>(b->getTerminator());
  require(br && br->isConditional(), "expected conditional branch");
  return br;
}

const ICmpInst* equal(const BranchInst* br) {
  auto* c = dyn_cast<ICmpInst>(br->getCondition());
  require(c && c->getPredicate()==ICmpInst::ICMP_EQ, "expected equality test");
  return c;
}

// Return the tested quantity, accepting either ordering of an equality.
V zeroTest(const BranchInst* br) {
  auto* c = equal(br);
  unsigned pos = number(c->getOperand(0),0) ? 0 : 1;
  require(number(c->getOperand(pos),0), "expected a zero test");
  return c->getOperand(1-pos);
}

using Calls = std::vector<const CallInst*>;
Calls effects(Block b) {
  Calls calls;
  for (auto& inst : *b) {
    if (auto* call = dyn_cast<CallInst>(&inst)) {
      auto* f = call->getCalledFunction();
      require(f && f->isDeclaration() && !f->isVarArg() && !call->hasOperandBundles() &&
              f->getFunctionType()==call->getFunctionType(), "indirect call");
      calls.push_back(call);
    } else {
      require(isa<PHINode,ICmpInst,ExtractValueInst,BinaryOperator,BranchInst,ReturnInst>(inst),
              "unexpected instruction");
    }
  }
  return calls;
}

void match(const CallInst* c, StringRef name, Type* type, unsigned n) {
  require(c->getCalledFunction()->getName()==name && c->getType()==type && c->arg_size()==n,
          "invalid stream intrinsic");
}

// Arithmetic is lane-local. An all-lane predicate is safe on a partial
// load because only the matching byte count is written by VSTUS.
struct Arithmetic {
  std::string opcode;
  int dst, x, y;
};
struct StreamPath {
  std::vector<Arithmetic> ops;
  int result = 0;
};
struct StreamPlan { StreamPath full, tail; };

bool allLanes(const CallInst* c) {
  if (c->getCalledFunction()->getName()!="llvm.hivm.pge.b32") return false;
  match(c,"llvm.hivm.pge.b32",FixedVectorType::get(Type::getInt1Ty(c->getContext()),256),2);
  require(number(c->getArgOperand(0),0) && number(c->getArgOperand(1),0),
          "expected full FP32 predicate");
  return true;
}

StreamPath arithmetic(const Calls& calls, const Calls& masks, Type* vec) {
  // Number the load and each arithmetic result in definition order.
  // No dependence on an undef lane, an earlier iteration or an unrelated load.
  auto* load = calls.front();
  auto* store = calls.back();
  struct Node { std::string opcode; int x,y; };
  std::vector<Node> nodes;
  std::map<V,int> ids;
  std::vector<int> uses(1);
  auto source = [&](V v) {
    int id = 0;
    if (!extract(v,load,0)) {
      auto it = ids.find(v);
      require(it!=ids.end(),"external arithmetic operand");
      id = it->second;
    }
    ++uses[id];
    return id;
  };
  static const std::map<std::string,std::string> opcodes = {
    {"llvm.hivm.vabs.x.v64f32","VABS"}, {"llvm.hivm.vadd.s.x.v64f32","VADD"},
    {"llvm.hivm.vsub.s.x.v64f32","VSUB"}, {"llvm.hivm.vmul.s.x.v64f32","VMUL"},
    {"llvm.hivm.vmin.s.x.v64f32","VMIN"}, {"llvm.hivm.vmax.s.x.v64f32","VMAX"}};
  for (size_t i=1;i+1<calls.size();++i) {
    auto* c = calls[i];
    auto it = opcodes.find(c->getCalledFunction()->getName().str());
    require(it!=opcodes.end(),"unsupported stream operation");
    bool unary = it->second=="VABS";
    match(c,it->first,vec,unary ? 2 : 3);
    V mask = c->getArgOperand(unary ? 1 : 2);
    require(std::find(masks.begin(),masks.end(),mask)!=masks.end(),"unknown predicate");
    int x = source(c->getArgOperand(0));
    int y = unary ? -1 : source(c->getArgOperand(1));
    nodes.push_back({it->second,x,y});
    ids.emplace(c,uses.size());
    uses.push_back(0);
  }
  int output = source(store->getArgOperand(0));
  require(nodes.size()<=507,"stream exceeds conditional branch range");
  StreamPath path;
  std::vector<int> regs{0};
  std::array<bool,32> live{};
  live[0] = true;
  // Release both inputs before selecting the destination. A value used
  // twice in the same operation consumes two entries in the use count.
  for (auto& node : nodes) {
    auto consume = [&](int id) {
      if (id<0) return -1;
      int r = regs[id];
      if (!--uses[id]) live[r] = false;
      return r;
    };
    int x = consume(node.x), y = consume(node.y);
    auto slot = std::find(live.begin(),live.end(),false);
    require(slot!=live.end(),"stream register pressure exceeds V0..V31");
    int dst = slot-live.begin();
    *slot = uses[regs.size()]!=0;
    regs.push_back(dst);
    path.ops.push_back({node.opcode,dst,x,y});
  }
  path.result = regs[output];
  return path;
}

// Follow the CFG and tuple sources. No dependence on helper names, temporary
// names, basic block layout, PHI ordering, or order of pure instructions.
StreamPlan verifyStreamLoop(const Function& fn) {
  auto& ctx = fn.getContext();
  auto* ptr = PointerType::get(ctx,6);
  auto* align = FixedVectorType::get(Type::getInt8Ty(ctx),32);
  auto* vec = FixedVectorType::get(Type::getFloatTy(ctx),64);
  auto* loadTy = StructType::get(ctx,{vec,align,ptr});
  auto* storeTy = StructType::get(ctx,{align,ptr});
  require(fn.size()==5 && fn.arg_size()==3 && fn.getReturnType()->isVoidTy() &&
          !fn.isVarArg() && fn.getArg(0)->getType()==ptr && fn.getArg(1)->getType()==ptr &&
          fn.getArg(2)->getType()->isIntegerTy(32), "invalid signature");
  Block entry = &fn.front();
  auto* test = branch(entry);
  Block loop = test->getSuccessor(1), tail = test->getSuccessor(0);
  auto* latch = branch(loop);
  require(latch->getSuccessor(0)==tail && latch->getSuccessor(1)==loop, "bad loop exit");
  auto* remainder = branch(tail);
  Block partial = remainder->getSuccessor(1), exit = remainder->getSuccessor(0);
  auto* join = dyn_cast<BranchInst>(partial->getTerminator());
  require(join && !join->isConditional() && join->getSuccessor(0)==exit &&
          isa<ReturnInst>(exit->getTerminator()) && loop!=tail && loop!=entry && tail!=entry,
          "invalid tail edges");

  V n = fn.getArg(2), trips = zeroTest(test), rem = zeroTest(remainder);
  require(left(trips,Instruction::LShr,6)==n && left(rem,Instruction::And,63)==n,
          "invalid vector partition");
  auto* done = equal(latch);
  unsigned pos = done->getOperand(0)==trips ? 0 : 1;
  require(done->getOperand(pos)==trips, "bad trip count");
  V next = done->getOperand(1-pos), index = left(next,Instruction::Add,1);
  require(number(incoming(index,entry),0) && incoming(index,loop)==next, "bad induction");

  auto setup = effects(entry), full = effects(loop), last = effects(partial), finish = effects(exit);
  Calls masks;
  for (auto* block : {&setup, &full, &last}) {
    block->erase(std::remove_if(block->begin(),block->end(),[&](const CallInst* c) {
      if (!allLanes(c)) return false;
      masks.push_back(c);
      return true;
    }),block->end());
  }
  StreamPlan plan;
  require(setup.size()==2 && full.size()>=2 && effects(tail).empty() &&
          last.size()>=2 && finish.size()==1, "unexpected effects");
  match(setup[0],"llvm.hivm.init.vector.align.data",align,0);
  match(setup[1],"llvm.hivm.vldas",align,1);
  require(setup[1]->getArgOperand(0)==fn.getArg(0), "wrong load base");
  for (const auto* pair : {&full,&last}) {
    auto* load = pair->at(0);
    auto* store = pair->back();
    match(load,"llvm.hivm.vldus.post.v64f32",loadTy,3);
    match(store,"llvm.hivm.vstus.post.v64f32",storeTy,4);
    (pair==&full ? plan.full : plan.tail) = arithmetic(*pair,masks,vec);
    require(store->getArgOperand(2)==load->getArgOperand(2), "mismatched transfer");
    V width = load->getArgOperand(2);
    require(pair==&full ? number(width,256) : left(width,Instruction::Shl,2)==rem,
            "invalid byte count");
    auto state = [&](V v, V initial, V producer, unsigned field) {
      require(isa<PHINode>(v) && cast<Instruction>(v)->getParent()==(pair==&full ? loop : tail) &&
              incoming(v,entry)==initial && extract(incoming(v,loop),producer,field),
              "broken address or state");
    };
    state(load->getArgOperand(0), fn.getArg(0),full[0],2);
    state(load->getArgOperand(1), setup[1],full[0],1);
    state(store->getArgOperand(1), fn.getArg(1),full.back(),1);
    state(store->getArgOperand(3), setup[0],full.back(),0);
  }
  auto* flush = finish[0];
  match(flush,"llvm.hivm.vstas",Type::getVoidTy(ctx),4);
  for (unsigned i : {0u,1u}) {
    V phi = flush->getArgOperand(i);
    require(incoming(phi,tail)==last.back()->getArgOperand(i ? 1 : 3) &&
            extract(incoming(phi,partial),last.back(),i), "incorrect final state");
  }
  require(number(flush->getArgOperand(2),0) && number(flush->getArgOperand(3),0),
          "invalid flush mode");
  return plan;
}

// Follow a short chain of non-wrapping length operations. An AND can
// lower the maximum but cannot preserve a positive minimum unless all
// possible input bits survive. Stop on unknown producers and on overflow.
StreamRange rangeOf(V v, unsigned depth) {
  auto* type = dyn_cast<IntegerType>(v->getType());
  if (!type || type->getBitWidth()>64) return {0,UINT64_MAX};
  uint64_t top = type->getBitMask();
  if (!depth) return {0,top};
  if (auto* k = dyn_cast<ConstantInt>(v))
    return {k->getZExtValue(),k->getZExtValue()};
  if (auto* call = dyn_cast<CallInst>(v); call &&
      (call->getIntrinsicID()==Intrinsic::ctpop || call->getIntrinsicID()==Intrinsic::ctlz ||
       call->getIntrinsicID()==Intrinsic::cttz))
    return {0,type->getBitWidth()};
  if (isa<TruncInst,ZExtInst>(v)) {
    auto r = rangeOf(cast<CastInst>(v)->getOperand(0),depth-1);
    if (r.max<=top) return r;
  }
  if (auto* op = dyn_cast<BinaryOperator>(v)) {
    auto* k = dyn_cast<ConstantInt>(op->getOperand(1));
    if (!k) return {0,top};
    auto n = k->getZExtValue();
    auto r = rangeOf(op->getOperand(0),depth-1);
    switch (op->getOpcode()) {
    case Instruction::And:
      if (!(n & (n+1)) && r.max<=n) return r;
      return {0,std::min(n,r.max)};
    case Instruction::Add:
      if (r.max<=top-n) return {r.min+n,r.max+n};
      break;
    case Instruction::LShr:
      if (n<type->getBitWidth()) return {r.min>>n,r.max>>n};
      break;
    default:
      break;
    }
  }
  return {0,top};
}
} // namespace

StreamRange streamRange(const llvm::Value* value) { return rangeOf(value,8); }

StreamBody lowerDynamicCopy(const llvm::Function& fn, uint32_t src, uint32_t dst,
                            const llvm::Value* count, StreamMode mode, bool* identity) {
  auto plan = verifyStreamLoop(fn);
  bool copy = plan.full.ops.empty() && plan.tail.ops.empty();
  if (identity) *identity = copy;
  require(count->getType()->isIntegerTy(32), "expected i32 element count");
  auto range = streamRange(count);
  require(range.max<=49152, "unbounded UB span");
  auto bytes = range.max*4;
  require(!(src%4 || dst%4) && std::max(src,dst)+bytes<=ubCapacity &&
          bytes<=std::max(src,dst)-std::min(src,dst), "UB overlap or overflow");

  std::vector<uint8_t> code;
  auto emit = [&](const char* op, std::vector<int64_t> args) {
    auto data = encode(op,args);
    code.insert(code.end(),data.begin(),data.end());
  };
  // PB holds src/dst/count at S2/S4/S6. S64 and S65 are post-incremented.
  // 04 prints S(64+d) for a local scalar destination d, a seven-bit
  // arithmetic source 64+2*d and a six-bit memory operand 32+d.
  constexpr int trips = 64+2*2, tail = 64+2*3;
  auto compute = [&](const StreamPath& path) {
    for (const auto& op : path.ops) {
      if (op.y<0) emit(op.opcode.c_str(),{op.dst,op.x,1});
      else emit(op.opcode.c_str(),{op.dst,op.x,op.y,1,7});
    }
  };
  int full = plan.full.ops.size(), partial = plan.tail.ops.size();
  // For a private, aligned GM -> UB -> VF -> UB -> GM stream the last
  // source vector may extend into unused UB padding. Never widen a GM
  // access. PLT updates the remaining element count and masks both the
  // arithmetic and store. Fold the tail only for identical dataflow.
  auto same = [](const Arithmetic& a, const Arithmetic& b) {
    return a.opcode==b.opcode && a.dst==b.dst && a.x==b.x && a.y==b.y;
  };
  auto padded = (bytes+255)/256*256;
  if (mode!=StreamMode::Exact && !copy && !(src%32 || dst%32) &&
      src+padded<=ubCapacity && padded<=std::max(src,dst)-std::min(src,dst) &&
      full==partial && full<=506 && plan.full.result==plan.tail.result &&
      std::equal(plan.full.ops.begin(),plan.full.ops.end(),plan.tail.ops.begin(),same)) {
    // Both UB ranges are exclusively owned until kernel exit. The GM
    // descriptors transfer exactly n floats. Only for lane-local arithmetic
    // with no externally visible FP exceptions may we also pad the store.
    bool pad = mode!=StreamMode::Masked &&
               dst+padded<=ubCapacity &&
               std::all_of(plan.full.ops.begin(),plan.full.ops.end(),[](const Arithmetic& op) {
                 return op.opcode=="VABS" || op.opcode=="VADD" || op.opcode=="VMUL";
               });
    // Put the count in the low half of the second PB pair. This avoids
    // shifting a dynamic register and OR-ing it with a literal.
    int dstPB = pad ? 6 : 4, countPB = pad ? 4 : 6;
    bool precomputed = pad && hostTrips(mode);
    bool single = precomputed && range.max<=64;
    // Two independent register banks let the second load run before
    // either computation. Only pad private UB, never either GM transfer.
    if (mode==StreamMode::HostTrips && pad && range.min && range.max>64 &&
        range.max<=128 && full<=2 && std::all_of(plan.full.ops.begin(), plan.full.ops.end(),
            [](const Arithmetic& op) { return std::max({op.dst,op.x,op.y}) < 16; })) {
      emit("VLDI",{0,1,0,0});
      emit("VLDI",{16,1,8,0});
      emit("PSET",{1,0,2});
      for (const auto& op : plan.full.ops) {
        for (int base : {0,16}) {
          if (op.y<0) emit(op.opcode.c_str(),{base+op.dst,base+op.x,1});
          else emit(op.opcode.c_str(),{base+op.dst,base+op.x,base+op.y,1,7});
        }
      }
      emit("VSTI",{plan.full.result,3,0,1,2});
      emit("VSTI",{16+plan.full.result,3,8,1,2});
      emit("SEND",{});
      return {std::move(code),{src,uint32_t(0),dst}};
    }
    if (single && mode==StreamMode::HostTrips) {
      // No induction state. Non-post-indexed memory operands read the
      // parameter block directly (slot 1 = S2, slot 3 = S6).
      if (!range.min) emit("SCBZI_U32_EQ",{countPB,4+full});
      emit("VLDI",{0,1,0,0});
      emit("PSET",{1,0,2});
      compute(plan.full);
      emit("VSTI",{plan.full.result,3,0,1,2});
      emit("SEND",{});
      return {std::move(code),{src,count,dst}};
    }
    int body = (pad ? 2 : 3)+full;
    emit("SMOV",{0,2,1});
    emit("SMOV",{1,dstPB,1});
    // In the private padded path the scalar caller packs ceil(n/64)
    // directly in S4 while the input DMA is running.
    if (!precomputed) emit("SADDI_B32",{2,countPB,63});
    if (pad) emit("PSET",{1,0,2});
    else emit("SMOV",{3,countPB,1});
    if (!precomputed) emit("SSHRI_U32",{2,trips,6});
    int iterations = precomputed ? countPB : trips;
    if (!single || !range.min)
      emit("SCBZI_U32_EQ",{iterations,(single ? 1 : 2)+body});
    if (!single) emit("VLOOPV2",{iterations,body,1,1});
    emit("VLDI",{0,32,8,0,1});
    if (!pad) emit("PLT",{1,tail,2});
    compute(plan.full);
    emit("VSTI",{plan.full.result,33,8,1,2,1});
    emit("SEND",{});
    if (pad) return {std::move(code),{src,count,dst}};
    return {std::move(code),{src,dst,count}};
  }
  if (!copy) emit("PSET",{1,0,2});
  emit("SMOV",{0,2,1});
  emit("VLDAS",{0,1});
  emit("SMOV",{1,4,1});
  emit("SSHRI_U32",{2,6,6});
  emit("SMOVI",{3,63});
  emit("SAND_B32",{3,6,tail});
  emit("SSHLI_B32",{3,tail,2});
  emit("SCBZI_U32_EQ",{trips,4+full});
  emit("VLOOPV2",{trips,2+full,1,1});
  emit("VLDUI",{0,0,32,256});
  compute(plan.full);
  emit("VSTUI",{plan.full.result,33,256,0});
  emit("SCBZI_U32_EQ",{tail,3+partial});
  emit("VLDUS",{0,0,32,35});
  compute(plan.tail);
  emit("VSTUS",{plan.tail.result,33,35,0});
  emit("VSTAI",{0,33,0,0});
  emit("SEND",{});
  return {std::move(code),{src,dst,count}};
}
} // namespace a5
