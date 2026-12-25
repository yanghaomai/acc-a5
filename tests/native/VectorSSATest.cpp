#include "VectorSSA.h"
#include "Normalize.h"
#include "Isa.h"

#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/SourceMgr.h>

#include <iostream>
#include <stdexcept>

namespace {
void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

template <class F>
void rejects(F fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("invalid argument accepted");
}

void testForwardReloads(llvm::LLVMContext& context) {
  // The store uses PB base 1024 + 256. The reload uses an independently
  // supplied pointer. Equal offsets alone do not establish equal addresses.
  auto lower = [&](const std::string& body, unsigned read, bool enable) {
    llvm::SMDiagnostic diag;
    auto module = llvm::parseAssemblyString(R"(
      declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
      declare <64 x float> @llvm.hivm.vbr.v64f32(float)
      declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
      declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)
      declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
      define void @reload(ptr addrspace(6) %x, ptr addrspace(6) %base,
                          ptr addrspace(6) %read, ptr addrspace(6) %out) {
        %p = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
        %part = call <256 x i1> @llvm.hivm.pge.b32(i32 12, i32 0)
        %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %x, i32 0, i32 0, i32 0)
        %slot = getelementptr i8, ptr addrspace(6) %base, i64 256
    )" + body + "ret void\n}", diag, context);
    check(bool(module), "invalid reload fixture");
    a5::VFOptions options;
    options.forwardReloads = enable;
    return a5::lowerVectorSSAMixed(*module->getFunction("reload"), {0u, 1024u, read, 4096u},
                                   false, false, options);
  };
  auto store = [](std::string value, std::string ptr, std::string mask = "p") {
    return "call void @llvm.hivm.vstsx1.v64f32(<64 x float> %"+value+", ptr addrspace(6) %"+
           ptr+", i32 0, i32 2, i32 0, <256 x i1> %"+mask+")\n";
  };
  auto load = [](std::string name, unsigned dist = 0) {
    return "%"+name+" = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %read, i32 0, i32 "+
           std::to_string(dist)+", i32 0)\n";
  };
  auto add = [](std::string name, std::string x, std::string y, std::string mask = "p") {
    return "%"+name+" = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %"+x+
           ", <64 x float> %"+y+", <256 x i1> %"+mask+")\n";
  };
  auto unchanged = [&](const std::string& body, unsigned read = 1280) {
    check(lower(body,read,false)==lower(body,read,true), "unsafe reload forwarding");
  };
  auto save = store("v","slot");
  auto twice = save + "%other = call <64 x float> @llvm.hivm.vbr.v64f32(float 1.0)\n" +
               load("a") + load("b") + add("sum","a","other") + add("z","sum","b") + store("z","out");
  auto before = lower(twice,1280,false), after = lower(twice,1280,true);
  check(before.second==after.second && before.first.size()==after.first.size()+12,
        "two reloads and one fence should disappear without changing PB");
  std::vector<a5::Decoded> code;
  for (auto it=after.first.begin(); it!=after.first.end(); it+=4)
    code.push_back(a5::decode({it,it+4},a5::Domain::Vector));
  check(code.size()==8 && code[0].opcode=="VLDI" && code[1].opcode=="PSET" &&
        code[2].opcode=="VSTI" && code[3].opcode=="VBR" && code[4].opcode=="VADD" &&
        code[5].opcode=="VADD" && code[6].opcode=="VSTI" && code[7].opcode=="SEND",
        "incorrect forwarded transfer sequence");
  auto address = [&](unsigned i) {
    const auto& fields=code[i].operands;
    return std::get<uint32_t>(after.second.at(fields.at(1)-1)) + 32*fields.at(2);
  };
  check(address(0)==0 && address(2)==1280 && address(6)==4096, "changed observable UB address");
  auto source=code[0].operands.at(0);
  check(code[2].operands.at(0)==source && code[3].operands.at(0)!=source &&
        code[4].operands.at(1)==source && code[4].operands.at(0)!=source &&
        code[5].operands.at(1)==code[4].operands.at(0) && code[5].operands.at(2)==source &&
        code[6].operands.at(0)==code[5].operands.at(0), "clobbered a live reload alias");

  unchanged(twice,1536);
  auto convergent=load("r");
  convergent.insert(convergent.size()-1," convergent");
  unchanged(save + convergent + store("r","out"));
  unchanged(store("v","slot","part") + load("r") + add("z","r","v","part") + store("z","out","part"));
  unchanged(save + load("a") + add("z","a","v") + store("z","slot") + load("b") + store("b","out"));
  auto broadcast = save + load("r",3) + store("r","out");
  unchanged(broadcast,1536);
  for (bool enable : {false,true}) {
    rejects([&] { lower(broadcast,1280,enable); });
    rejects([&] { lower(save+save,1280,enable); });
    rejects([&] { lower(twice,1312,enable); });
  }

  // Both programs fit 32 registers without forwarding. Pinning %v
  // requires one more, so the second case must fall back losslessly.
  for (unsigned count : {31u,32u}) {
    std::string body=save;
    for (unsigned i=0;i<count;++i)
      body+="%c"+std::to_string(i)+" = call <64 x float> @llvm.hivm.vbr.v64f32(float 1.0)\n";
    std::string sum="c0";
    for (unsigned i=1;i<count;++i) {
      auto next="s"+std::to_string(i);
      body+=add(next,sum,"c"+std::to_string(i));
      sum=next;
    }
    body+=load("r")+add("z",sum,"r")+store("z","out");
    if (count==32) unchanged(body);
    else check(lower(body,1280,true).first.size()+8==lower(body,1280,false).first.size(),
               "missed forwarding at exact register capacity");
  }
}
void testWidenedLoads(llvm::LLVMContext& context) {
  // Same effective address reached via a GEP and an independent PB base.
  auto lower = [&](bool enable, bool bf, bool other, unsigned read, unsigned dst,
                   unsigned mask=0, bool convergent=false, unsigned rows=1, bool reverse=false) {
    std::string ir=R"(
      declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
      declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)
      declare <128 x half> @llvm.hivm.vldsx1.v128f16(ptr addrspace(6), i32, i32, i32)
      declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)
      declare <64 x float> @llvm.hivm.vcvtff.f162f32.x(<128 x half>, <256 x i1>, i32)
      declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
      define void @widen(ptr addrspace(6) %x, ptr addrspace(6) %y, ptr addrspace(6) %out) {
    )";
    ir+="%m = call <256 x i1> @llvm.hivm.pge.b32(i32 "+std::to_string(mask)+", i32 0)\n";
    for (unsigned pass=0; pass<2; ++pass) {
      bool b=pass ? other : bf;
      std::string ty=b ? "<128 x bfloat>" : "<128 x half>";
      std::string suffix=b ? "bf16" : "f16";
      for (unsigned i=0; i<rows; ++i) {
        auto id=std::to_string(pass*rows+i);
        std::string base=pass ? "%y" : "%x";
        auto off=std::to_string(128*(i+1-pass));
        ir+="%p"+id+" = getelementptr i8, ptr addrspace(6) "+base+", i64 "+off+"\n";
        ir+="%x"+id+" = call "+ty+" @llvm.hivm.vldsx1.v128"+suffix+
            "(ptr addrspace(6) %p"+id+", i32 0, i32 14, i32 0)"+
            (convergent && pass ? " convergent\n" : "\n");
        ir+="%v"+id+" = call <64 x float> @llvm.hivm.vcvtff."+suffix+"2f32.x("+ty+
            " %x"+id+", <256 x i1> %m, i32 0)\n";
        ir+="%o"+id+" = getelementptr i8, ptr addrspace(6) %out, i64 "+
            std::to_string(256*((reverse ? 1-pass : pass)*rows+i))+"\n";
        ir+="call void @llvm.hivm.vstsx1.v64f32(<64 x float> %v"+id+
            ", ptr addrspace(6) %o"+id+", i32 0, i32 2, i32 0, <256 x i1> %m)\n";
      }
    }
    llvm::SMDiagnostic diag;
    auto module=llvm::parseAssemblyString(ir+"ret void\n}",diag,context);
    check(bool(module),"invalid widening fixture");
    a5::VFOptions options;
    options.reuseWidened=enable;
    return a5::lowerVectorSSAMixed(*module->getFunction("widen"),{0u,read,dst},false,true,options);
  };
  for (bool bf : {false,true}) {
    auto old=lower(false,bf,bf,128,8192);
    auto now=lower(true,bf,bf,128,8192);
    check(old.second==now.second && now.first.size()+8==old.first.size(),"expected one saved load and conversion");
    unsigned loads=0, converts=0, stores=0;
    int64_t source=-1;
    for (auto it=now.first.begin();it<now.first.end();it+=4) {
      auto op=a5::decode({it,it+4},a5::Domain::Vector);
      if (op.opcode=="VLDI") ++loads;
      if (op.opcode==(bf ? "VCVT_BF16_F32" : "VCVT_F16_F32")) {
        ++converts;
        source=op.operands.at(0);
      }
      if (op.opcode=="VSTI") {
        auto base=std::get<uint32_t>(now.second.at(op.operands.at(1)-1));
        check(op.operands.at(0)==source && base+32*op.operands.at(2)==8192+256*stores,
              "bad widened source or store");
        ++stores;
      }
    }
    check(loads==1 && converts==1 && stores==2,"missing widened operations");
    auto unchanged=[&](bool other,unsigned read,unsigned dst,unsigned mask=0,bool convergent=false,unsigned rows=1) {
      check(lower(true,bf,other,read,dst,mask,convergent,rows)==
            lower(false,bf,other,read,dst,mask,convergent,rows),"unsafe widened reuse");
    };
    // The final store overlaps the input, but only after both loads.
    // Conservatively keep the validated, legal in-place program.
    check(lower(true,bf,bf,128,128,0,false,1,true)==lower(false,bf,bf,128,128,0,false,1,true),
          "reused a non-read-only vector");
    unchanged(!bf,128,8192);
    unchanged(bf,160,8192);
    unchanged(bf,128,8192,12);
    unchanged(bf,128,8192,0,true);
    // Spanning both passes would need 33 live vector registers.
    unchanged(bf,128,8192,0,false,33);
    for (bool enable : {false,true}) {
      rejects([&] { lower(enable,bf,bf,128,128); });
      rejects([&] { lower(enable,bf,bf,248*1024-32,8192); });
    }
  }
}

void testPeriodicStreams(llvm::LLVMContext& context) {
  auto lower = [&](unsigned stride, bool irregular, bool enable, bool fold=true) {
    // Two reads per row in reverse order, leaving a gap after both.
    std::string ir=R"(
      declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
      declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
      declare <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)
      declare <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float>, <256 x i1>)
      declare <32 x i8> @llvm.hivm.init.vector.align.data()
      declare { <32 x i8>, ptr addrspace(6) } @llvm.hivm.vstus.post.v64f32(<64 x float>, ptr addrspace(6), i32, <32 x i8>)
      declare void @llvm.hivm.vstas(<32 x i8>, ptr addrspace(6), i32, i32)
      define void @rows(ptr addrspace(6) %src, ptr addrspace(6) %dst) {
        %p = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
        %a0 = call <32 x i8> @llvm.hivm.init.vector.align.data()
    )";
    for (unsigned i=0; i<10; ++i) {
      auto row=std::to_string(i),next=std::to_string(i+1);
      for (int j=0;j<2;++j) {
        auto n=row+"_"+std::to_string(j);
        auto off=i*stride+(1-j)*256+(irregular && i==6 && j ? 32 : 0);
        ir+="%ptr"+n+" = getelementptr i8, ptr addrspace(6) %src, i64 "+std::to_string(off)+"\n";
        ir+="%v"+n+" = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %ptr"+n+", i32 0, i32 0, i32 0)\n";
      }
      ir+="%max"+row+" = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %v"+row+"_0, <64 x float> %v"+row+"_1, <256 x i1> %p)\n";
      ir+="%out"+row+" = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %max"+row+", <256 x i1> %p)\n";
      ir+="%d"+row+" = getelementptr float, ptr addrspace(6) %dst, i64 "+row+"\n";
      ir+="%st"+row+" = call { <32 x i8>, ptr addrspace(6) } @llvm.hivm.vstus.post.v64f32(<64 x float> %out"+row+", ptr addrspace(6) %d"+row+", i32 4, <32 x i8> %a"+row+")\n";
      ir+="%a"+next+" = extractvalue { <32 x i8>, ptr addrspace(6) } %st"+row+", 0\n";
    }
    ir+=R"(
      %end = extractvalue { <32 x i8>, ptr addrspace(6) } %st9, 1
      call void @llvm.hivm.vstas(<32 x i8> %a10, ptr addrspace(6) %end, i32 0, i32 0)
      ret void
    })";
    llvm::SMDiagnostic diag;
    auto module=llvm::parseAssemblyString(ir,diag,context);
    check(bool(module),"periodic test did not parse");
    a5::VFOptions o;
    o.foldStreams=enable;
    o.strideFold=fold;
    return a5::lowerVectorSSAMixed(*module->getFunction("rows"),{0u,65536u},false,true,o);
  };
  auto baseline=lower(768,false,false);
  auto trial=lower(768,false,true);
  check(trial.first.size()<baseline.first.size(),"periodic trace not folded");
  unsigned lanes=0,loops=0;
  for (auto p=trial.first.begin();p<trial.first.end();p+=4) {
    auto d=a5::decode({p,p+4},a5::Domain::Vector);
    if (d.opcode=="VLDI") {
      check(d.operands[2]==24 && d.operands[4]==1,"bad stride or post bit");
      check(d.operands[1]==33 || d.operands[1]==34,"unexpected lane");
      lanes|=1u<<(d.operands[1]-33);
    }
    if (d.opcode=="VLOOPV2") ++loops;
  }
  check(loops && lanes==3,"missing periodic cursors");
  check(lower(768,false,true,false)==baseline,"stride opt-out ignored");
  check(lower(768,true,true)==lower(768,true,false),"irregular trace folded");
  check(lower(4096,false,true)==lower(4096,false,false),"out-of-range stride truncated");
  rejects([&]{lower(777,false,true);});
}

}  // namespace

int main() try {
  llvm::LLVMContext context;
  testForwardReloads(context);
  testPeriodicStreams(context);
  testWidenedLoads(context);
  llvm::SMDiagnostic diag;
  auto module = llvm::parseAssemblyString(R"(
    declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
    declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
    declare <64 x float> @llvm.hivm.vbr.v64f32(float)
    declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)
    declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)
    declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)
    declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
    declare <256 x i1> @llvm.hivm.pge.b16(i32, i32)
    declare <128 x half> @llvm.hivm.vdups.z.v128f16(half, <256 x i1>, i32)
    declare <128 x half> @llvm.hivm.vldsx1.v128f16(ptr addrspace(6), i32, i32, i32)
    declare <128 x half> @llvm.hivm.vmax.s.x.v128f16(<128 x half>, <128 x half>, <256 x i1>)
    declare void @llvm.hivm.vstsx1.v128f16(<128 x half>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
    define void @halfmax(ptr addrspace(6) %x) {
      %all = call <256 x i1> @llvm.hivm.pge.b16(i32 0, i32 0)
      %a = call <128 x half> @llvm.hivm.vldsx1.v128f16(ptr addrspace(6) %x, i32 0, i32 0, i32 0)
      %b = call <128 x half> @llvm.hivm.vdups.z.v128f16(half 0xHFC00, <256 x i1> %all, i32 1)
      %r = call <128 x half> @llvm.hivm.vmax.s.x.v128f16(<128 x half> %a, <128 x half> %b, <256 x i1> %all)
      call void @llvm.hivm.vstsx1.v128f16(<128 x half> %r, ptr addrspace(6) %x, i32 0, i32 1, i32 0, <256 x i1> %all)
      ret void
    }
    define void @badwidth(ptr addrspace(6) %x) {
      %all = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
      %a = call <128 x half> @llvm.hivm.vldsx1.v128f16(ptr addrspace(6) %x, i32 0, i32 0, i32 0)
      call void @llvm.hivm.vstsx1.v128f16(<128 x half> %a, ptr addrspace(6) %x, i32 0, i32 1, i32 0, <256 x i1> %all)
      ret void
    }
    declare void @caller(float, float, i32)
    define void @mixed(ptr addrspace(6) %x, float %scale, float %denom, ptr addrspace(6) %out) {
      %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %x, i32 0, i32 0, i32 0)
      %all = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
      %w = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %v, float %scale, <256 x i1> %all)
      %d = call <64 x float> @llvm.hivm.vbr.v64f32(float %denom)
      %q = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %w, <64 x float> %d, <256 x i1> %all)
      %z = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %q, float 0.0, <256 x i1> %all)
      call void @llvm.hivm.vstsx1.v64f32(<64 x float> %z, ptr addrspace(6) %out, i32 0, i32 2, i32 0, <256 x i1> %all)
      ret void
    }
    define void @copy(ptr addrspace(6) %x, ptr addrspace(6) %out) {
      %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %x, i32 0, i32 0, i32 0)
      %all = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
      call void @llvm.hivm.vstsx1.v64f32(<64 x float> %v, ptr addrspace(6) %out, i32 0, i32 2, i32 0, <256 x i1> %all)
      ret void
    }
  )", diag, context);
  check(bool(module), "invalid fixture");
  const auto& vf = *module->getFunction("mixed");
  const auto& caller = *module->getFunction("caller");
  auto* a = caller.getArg(0);
  auto* b = caller.getArg(1);
  using Words = std::vector<a5::VFWord>;
  auto [left, pb] = a5::lowerVectorSSAMixed(vf, {0u, a, b, 512u}, true);
  auto [right, shifted] = a5::lowerVectorSSAMixed(vf, {768u, a, b, 1280u}, true);
  check(left == right && left.size() == 32, "address-dependent helper");
  check(pb == Words{0u, a, b, 512u, 0u}, "zero address collided with literal");
  check(shifted == Words{768u, a, b, 1280u, 0u}, "incorrect relocated slots");
  check(a5::lowerVectorSSAMixed(vf, {0u, a, a, 512u}).second == Words{0u, a, 512u},
        "failed to share repeated SSA operands");
  rejects([&] { a5::lowerVectorSSAMixed(vf, {a, a, b, 512u}); });
  rejects([&] { a5::lowerVectorSSAMixed(vf, {0u, caller.getArg(2), b, 512u}); });
  rejects([&] { a5::lowerVectorSSA(vf, {0, 1, 2, 512}); });
  auto pack = [&](unsigned part, unsigned mode, unsigned dst) {
    std::string program = R"(
      declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
      declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
      declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)
      declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
      define void @pack(ptr addrspace(6) %x, ptr addrspace(6) %dst) {
        %m = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
        %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %x, i32 0, i32 0, i32 0)
        %b = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %v, <256 x i1> %m, i32 0, i32 0, i32 )";
    program += std::to_string(part)+R"()
        %w = bitcast <128 x bfloat> %b to <64 x i32>
        call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %w, ptr addrspace(6) %dst, i32 0, i32 )";
    program += std::to_string(mode)+", i32 0, <256 x i1> %m)\nret void\n}";
    auto m = llvm::parseAssemblyString(program,diag,context);
    check(bool(m), "invalid pack fixture");
    auto data = a5::lowerVectorSSA(*m->getFunction("pack"),{0,dst}).first;
    auto store = a5::decode({data.end()-8,data.end()-4},a5::Domain::Vector);
    check(store.opcode=="VSTI" && store.operands[4]==7,"wrong packed BF16 store");
  };
  pack(0,7,248*1024-128);
  rejects([&] { pack(1,7,256); });
  rejects([&] { pack(0,2,256); });
  rejects([&] { pack(0,7,248*1024-96); });
  // A separate literal for each offset would exceed even a three-block PB.
  std::string ir = R"(
    declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
    declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
    declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
    define void @far(ptr addrspace(6) %x, ptr addrspace(6) %out) {
      %all = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  )";
  for (int i=0;i<32;i++) {
    auto off = std::to_string(4096+256*i);
    auto name = "%v"+std::to_string(i);
    ir += name+" = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %x, i32 "+off+", i32 0, i32 0)\n";
    ir += "call void @llvm.hivm.vstsx1.v64f32(<64 x float> "+name+", ptr addrspace(6) %out, i32 "+off+", i32 2, i32 0, <256 x i1> %all)\n";
  }
  auto distant = llvm::parseAssemblyString(ir+"ret void\n}",diag,context);
  check(bool(distant), "invalid rebase fixture");
  auto& far = *distant->getFunction("far");
  auto [program, bases] = a5::lowerVectorSSAMixed(far,{0u,16384u},false,true);
  check(bases==Words{0u,16384u,4096u,20480u,8192u,24576u},"incorrect page bases");
  unsigned loads=0, stores=0;
  for (auto it=program.begin();it!=program.end();it+=4) {
    auto insn = a5::decode({it,it+4},a5::Domain::Vector);
    if (insn.opcode!="VLDI" && insn.opcode!="VSTI") continue;
    auto addr = std::get<uint32_t>(bases.at(insn.operands[1]-1))+32*insn.operands[2];
    auto expected = insn.opcode=="VLDI" ? 4096+256*loads++ : 20480+256*stores++;
    check(addr==expected, "rebased address mismatch");
  }
  check(loads==32 && stores==32, "missing page accesses");
  // Decode every access in the highest legal 4 KiB pages. A truncated
  // page address or displacement cannot reproduce the original byte offset.
  auto [topCode, topBases] = a5::lowerVectorSSAMixed(far,{220u*1024,236u*1024},false,true);
  loads=stores=0;
  for (auto it=topCode.begin();it!=topCode.end();it+=4) {
    auto insn=a5::decode({it,it+4},a5::Domain::Vector);
    if (insn.opcode!="VLDI" && insn.opcode!="VSTI") continue;
    auto offset=insn.operands.at(2);
    check(offset>=-128 && offset<=127, "incorrect displacement width");
    auto addr=std::get<uint32_t>(topBases.at(insn.operands.at(1)-1))+32*offset;
    auto expected=insn.opcode=="VLDI" ? 224*1024+256*loads++ : 240*1024+256*stores++;
    check(addr==expected, "high UB page address mismatch");
  }
  check(loads==32 && stores==32, "missing high page accesses");
  rejects([&] { a5::lowerVectorSSAMixed(far,{236u*1024+32,0u},false,true); });
  const auto& copy = *module->getFunction("copy");
  auto legacy = a5::lowerVectorSSA(copy, {0, 256});
  auto mixed = a5::lowerVectorSSAMixed(copy, {0u, 256u});
  check(legacy.first == mixed.first && legacy.second == std::vector<uint32_t>{0, 256}
        && mixed.second == Words{0u, 256u}, "static API mismatch");
  auto half = a5::lowerVectorSSA(*module->getFunction("halfmax"), {256});
  const auto& body = half.first;
  const auto& slots = half.second;
  check(slots == std::vector<uint32_t>{256, 0xfc00} && body.size()==24, "half PB layout");
  auto word = [&](unsigned i) {
    return a5::decode({body.begin()+4*i, body.begin()+4*i+4}, a5::Domain::Vector);
  };
  check(word(2).opcode=="VDUPS_B16" && word(2).operands.at(1)==4, "half literal index");
  check(word(3).opcode=="VMAX" && word(3).operands.at(4)==6, "half arithmetic type");
  check(word(4).opcode=="VSTI" && word(4).operands.at(4)==1, "half store width");
  rejects([&] { a5::lowerVectorSSA(*module->getFunction("badwidth"), {256}); });

  // Wave-C: float4e2m1x2 / float4e1m2x2 IR normalization preserves intrinsic names.
  {
    std::string raw = R"(
      %p = getelementptr inbounds float4e2m1x2, ptr addrspace(3) null, i64 %idx
      %q = getelementptr inbounds float4e1m2x2, ptr addrspace(4) null, i64 %idx
      tail call void @llvm.hivm.LOAD.L1.TO.L0A.2Dv2.e2m1x2(ptr addrspace(3) %p, ptr addrspace(2) null, i64 0, i64 0, i64 0)
      tail call void @llvm.hivm.MMAD.MX.e2m1x2e2m1x2(ptr addrspace(5) null, ptr addrspace(3) %p, ptr addrspace(4) %q, i64 0)
    )";
    std::string norm = a5::normalizeIR(raw);
    check(norm.find("float4e2m1x2") == std::string::npos, "float4e2m1x2 not normalized");
    check(norm.find("float4e1m2x2") == std::string::npos, "float4e1m2x2 not normalized");
    check(norm.find("getelementptr inbounds i8, ptr addrspace(3)") != std::string::npos, "missing i8 GEP");
    check(norm.find("@llvm.hivm.LOAD.L1.TO.L0A.2Dv2.e2m1x2") != std::string::npos, "mangled L0A intrinsic");
    check(norm.find("@llvm.hivm.MMAD.MX.e2m1x2e2m1x2") != std::string::npos, "mangled MMAD intrinsic");
  }

  // Wave-C: CHISTV2 exact dav-c310 ISA encode/decode + straight-line & CFG VF lowering.
  {
    auto encWord = [](const std::string& op, const std::vector<int64_t>& ops) -> uint32_t {
      auto b = a5::encode(op, ops);
      check(b.size() == 4, "expected 4-byte instruction");
      return uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
    };
    check(encWord("CHISTV2", {0, 2, 0, 0}) == 0x8024005eU, "CHISTV2 V0,V2,P0,#0 encoding mismatch");
    check(encWord("CHISTV2", {1, 2, 0, 1}) == 0x8224205eU, "CHISTV2 V1,V2,P0,#1 encoding mismatch");
    check(encWord("CHISTV2", {0, 3, 2, 0}) == 0x8034085eU, "CHISTV2 V0,V3,P2,#0 encoding mismatch");
    check(encWord("CHISTV2", {1, 3, 2, 1}) == 0x8234285eU, "CHISTV2 V1,V3,P2,#1 encoding mismatch");
    auto dec = a5::decode(a5::encode("CHISTV2", {1, 3, 2, 1}), a5::Domain::Vector);
    check(dec.opcode == "CHISTV2" && dec.operands == std::vector<int64_t>({1, 3, 2, 1}), "CHISTV2 decode mismatch");

    auto chistMod = llvm::parseAssemblyString(R"(
      declare <256 x i1> @llvm.hivm.pset.b8(i32)
      declare <256 x i1> @llvm.hivm.pset.b16(i32)
      declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)
      declare <256 x i8> @llvm.hivm.vldsx1.v256i8(ptr addrspace(6), i32, i32, i32)
      declare <128 x i16> @llvm.hivm.chistv2.m(<128 x i16>, <256 x i8>, <256 x i1>, i32)
      declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
      define void @chist_fn(ptr addrspace(6) %h, ptr addrspace(6) %m) {
        %p8 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
        %p16 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
        %h0 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %h, i32 0, i32 0, i32 0)
        %d = call <256 x i8> @llvm.hivm.vldsx1.v256i8(ptr addrspace(6) %m, i32 0, i32 0, i32 0)
        %r = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %h0, <256 x i8> %d, <256 x i1> %p8, i32 1)
        call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %r, ptr addrspace(6) %h, i32 0, i32 1, i32 0, <256 x i1> %p16)
        ret void
      }
    )", diag, context);
    check(bool(chistMod), "invalid chist fixture");
    auto [c1, _s1] = a5::lowerVectorSSA(*chistMod->getFunction("chist_fn"), {0, 1024});
    auto [c2, _s2] = a5::lowerVectorCFG(*chistMod->getFunction("chist_fn"), {0u, 1024u});
    auto hasChist = [](const std::vector<uint8_t>& code) {
      for (size_t i = 0; i + 4 <= code.size(); i += 4) {
        auto d = a5::decode({code.begin() + i, code.begin() + i + 4}, a5::Domain::Vector);
        if (d.opcode == "CHISTV2" && d.operands.at(3) == 1) return true;
      }
      return false;
    };
    check(hasChist(c1), "straight-line VF missing CHISTV2");
    check(hasChist(c2), "CFG VF missing CHISTV2");
  }

  // Wave-C: vcvtff.f322f8e4m3.x + byte shifts/logic + vector shift right.
  {
    auto wavecMod = llvm::parseAssemblyString(a5::normalizeIR(R"(
      declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
      declare <256 x i1> @llvm.hivm.pset.b8(i32)
      declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
      declare <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float>, <256 x i1>, i32, i32, i32)
      declare <128 x i16> @llvm.hivm.vpack.x.v64i32(<64 x i32>, i32)
      declare <256 x i8> @llvm.hivm.vpack.x.v128i16(<128 x i16>, i32)
      declare <256 x i8> @llvm.hivm.vshls.u.x.v256i8(<256 x i8>, i16, <256 x i1>)
      declare <256 x i8> @llvm.hivm.vor.x.v256i8(<256 x i8>, <256 x i8>, <256 x i1>)
      declare void @llvm.hivm.vstsx1.v256i8(<256 x i8>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
      define void @fp8_pack(ptr addrspace(6) %in, ptr addrspace(6) %out) {
        %p32 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
        %p8 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
        %p64 = call <256 x i1> @llvm.hivm.pset.b8(i32 8)
        %x = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %in, i32 0, i32 0, i32 0)
        %q = call <256 x float8e4m3> @llvm.hivm.vcvtff.f322f8e4m3.x(<64 x float> %x, <256 x i1> %p32, i32 0, i32 1, i32 0)
        %qi = bitcast <256 x float8e4m3> %q to <64 x i32>
        %p1 = call <128 x i16> @llvm.hivm.vpack.x.v64i32(<64 x i32> %qi, i32 0)
        %p2 = call <256 x i8> @llvm.hivm.vpack.x.v128i16(<128 x i16> %p1, i32 0)
        %sh = call <256 x i8> @llvm.hivm.vshls.u.x.v256i8(<256 x i8> %p2, i16 4, <256 x i1> %p8)
        %or = call <256 x i8> @llvm.hivm.vor.x.v256i8(<256 x i8> %p2, <256 x i8> %sh, <256 x i1> %p8)
        call void @llvm.hivm.vstsx1.v256i8(<256 x i8> %or, ptr addrspace(6) %out, i32 0, i32 0, i32 0, <256 x i1> %p64)
        ret void
      }
    )"), diag, context);
    check(bool(wavecMod), "invalid fp8_pack fixture");
    auto [code, _slots] = a5::lowerVectorSSA(*wavecMod->getFunction("fp8_pack"), {0, 1024});
    bool sawCvt = false, sawShl = false, sawOr = false;
    for (size_t i = 0; i + 4 <= code.size(); i += 4) {
      auto d = a5::decode({code.begin() + i, code.begin() + i + 4}, a5::Domain::Vector);
      if (d.opcode == "VCVT_F32_E4M3") sawCvt = true;
      if (d.opcode == "VSHLI_B8") sawShl = true;
      if (d.opcode == "VOR_B8") sawOr = true;
    }
    check(sawCvt && sawShl && sawOr, "missing VCVT_F32_E4M3 / VSHLI_B8 / VOR_B8");
  }

  // Wave-C: CFG VF must emit SMEM_BAR_VST_VST between overlapping static UB stores (WAW).
  {
    auto wawMod = llvm::parseAssemblyString(R"(
      declare <256 x i1> @llvm.hivm.pset.b8(i32)
      declare <256 x i8> @llvm.hivm.vldsx1.v256i8(ptr addrspace(6), i32, i32, i32)
      declare void @llvm.hivm.vstsx1.v256i8(<256 x i8>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
      define void @waw_stores(ptr addrspace(6) %dst, ptr addrspace(6) %src) {
        %p = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
        %a = call <256 x i8> @llvm.hivm.vldsx1.v256i8(ptr addrspace(6) %src, i32 0, i32 0, i32 0)
        %b = call <256 x i8> @llvm.hivm.vldsx1.v256i8(ptr addrspace(6) %src, i32 256, i32 0, i32 0)
        call void @llvm.hivm.vstsx1.v256i8(<256 x i8> %a, ptr addrspace(6) %dst, i32 0, i32 0, i32 0, <256 x i1> %p)
        %dst2 = getelementptr inbounds i8, ptr addrspace(6) %dst, i64 192
        call void @llvm.hivm.vstsx1.v256i8(<256 x i8> %b, ptr addrspace(6) %dst2, i32 0, i32 0, i32 0, <256 x i1> %p)
        ret void
      }
    )", diag, context);
    check(bool(wawMod), "invalid waw_stores fixture");
    auto [code, _slots] = a5::lowerVectorCFG(*wawMod->getFunction("waw_stores"), {4608u, 7680u});
    bool sawBar = false;
    for (size_t i = 0; i + 4 <= code.size(); i += 4) {
      auto d = a5::decode({code.begin() + i, code.begin() + i + 4}, a5::Domain::Vector);
      if (d.opcode == "SMEM_BAR_VST_VST") sawBar = true;
    }
    check(sawBar, "CFG VF missing SMEM_BAR_VST_VST for overlapping UB stores");
  }

  // Round-6: CFG VF must NOT wrap a loop containing scalar branches (SelectInst -> SCBZI)
  // in a hardware VLOOPV2 loop, because dav-c310 VLOOPV2 does not allow SCBZI inside its body.
  {
    auto selLoopMod = llvm::parseAssemblyString(R"(
      declare <256 x i1> @llvm.hivm.pset.b8(i32)
      declare <256 x i8> @llvm.hivm.vdups.z.v256i8(i8, <256 x i1>, i32)
      declare void @llvm.hivm.vstsx1.v256i8(<256 x i8>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
      define void @select_in_loop(ptr addrspace(6) %a0, ptr addrspace(6) %a1) {
      entry:
        %p = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
        %v = call <256 x i8> @llvm.hivm.vdups.z.v256i8(i8 7, <256 x i1> %p, i32 1)
        br label %loop
      loop:
        %k = phi i32 [ 0, %entry ], [ %kn, %loop ]
        %cond = icmp ult i32 %k, 3
        %base = select i1 %cond, ptr addrspace(6) %a0, ptr addrspace(6) %a1
        %off = shl i32 %k, 5
        %off64 = zext i32 %off to i64
        %dst = getelementptr inbounds i8, ptr addrspace(6) %base, i64 %off64
        call void @llvm.hivm.vstsx1.v256i8(<256 x i8> %v, ptr addrspace(6) %dst, i32 0, i32 0, i32 0, <256 x i1> %p)
        %kn = add nuw nsw i32 %k, 1
        %done = icmp eq i32 %kn, 5
        br i1 %done, label %exit, label %loop
      exit:
        ret void
      }
    )", diag, context);
    check(bool(selLoopMod), "invalid select_in_loop fixture");
    auto [code, _slots] = a5::lowerVectorCFG(*selLoopMod->getFunction("select_in_loop"), {0u, 1024u});
    bool sawVloop = false;
    bool sawScbzi = false;
    for (size_t i = 0; i + 4 <= code.size(); i += 4) {
      auto d = a5::decode({code.begin() + i, code.begin() + i + 4}, a5::Domain::Vector);
      if (d.opcode == "VLOOPV2") sawVloop = true;
      if (d.opcode.rfind("SCBZ", 0) == 0) sawScbzi = true;
    }
    check(!sawVloop, "CFG VF must not emit VLOOPV2 around a loop body containing SCBZI/SelectInst");
    check(sawScbzi, "expected SCBZI in select_in_loop");
  }

  // Round-6: optVfCfg must specialize constant bool args and simplify dead diamond branches
  // inside loops so single-block VLOOPV2 + post-inc VLDI/VSTI can trigger.
  {
    auto specMod = llvm::parseAssemblyString(R"(
      declare <256 x i1> @llvm.hivm.pset.b32(i32)
      declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)
      declare <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)
      declare <64 x i32> @llvm.hivm.vsub.u.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)
      declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
      define internal void @branch_in_loop(ptr addrspace(6) %dst, ptr addrspace(6) %src, i32 %n, i1 %use_sub) {
      entry:
        %p = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
        br label %loop
      loop:
        %i = phi i32 [ 0, %entry ], [ %in, %merge ]
        %off = shl i32 %i, 6
        %off64 = zext i32 %off to i64
        %sp = getelementptr inbounds i32, ptr addrspace(6) %src, i64 %off64
        %v = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %sp, i32 0, i32 0, i32 0)
        br i1 %use_sub, label %do_sub, label %do_add
      do_sub:
        %s = call <64 x i32> @llvm.hivm.vsub.u.x.v64i32(<64 x i32> %v, <64 x i32> %v, <256 x i1> %p)
        br label %merge
      do_add:
        %a = call <64 x i32> @llvm.hivm.vadd.u.x.v64i32(<64 x i32> %v, <64 x i32> %v, <256 x i1> %p)
        br label %merge
      merge:
        %res = phi <64 x i32> [ %s, %do_sub ], [ %a, %do_add ]
        %dp = getelementptr inbounds i32, ptr addrspace(6) %dst, i64 %off64
        call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %res, ptr addrspace(6) %dp, i32 0, i32 0, i32 0, <256 x i1> %p)
        %in = add nuw i32 %i, 1
        %done = icmp eq i32 %in, %n
        br i1 %done, label %exit, label %loop
      exit:
        ret void
      }
      define void @caller(ptr addrspace(6) %dst, ptr addrspace(6) %src, i32 %n) {
        call void @branch_in_loop(ptr addrspace(6) %dst, ptr addrspace(6) %src, i32 %n, i1 false)
        ret void
      }
    )", diag, context);
    check(bool(specMod), "invalid branch_in_loop fixture");
    auto* callerFn = specMod->getFunction("caller");
    auto* callInst = llvm::cast<llvm::CallInst>(&callerFn->getEntryBlock().front());
    a5::VFOptions opts;
    opts.optVfCfg = true;
    auto [code, _slots] = a5::lowerVectorCFG(*specMod->getFunction("branch_in_loop"),
                                             {0u, 4096u, static_cast<const llvm::Value*>(callerFn->getArg(2)), 0u},
                                             callInst, opts);
    bool sawVloop = false;
    bool sawSjump = false;
    for (size_t i = 0; i + 4 <= code.size(); i += 4) {
      auto d = a5::decode({code.begin() + i, code.begin() + i + 4}, a5::Domain::Vector);
      if (d.opcode == "VLOOPV2") sawVloop = true;
      if (d.opcode.rfind("SJUMP", 0) == 0) sawSjump = true;
    }
    check(sawVloop && !sawSjump, "optVfCfg should collapse constant-bool diamond into VLOOPV2");
  }

  // Direction #3: Compact scalar FP32 VF lowering (reuse entry PSET, fold fsub const -> VADDS,
  // dead-reg reuse for fdiv without global v30/v31 reservation, VNEG_F32 on vec-promoted fneg,
  // and coalesced vdups.z.v64f32 on all-true predicate).
  {
    auto fpMod = llvm::parseAssemblyString(R"(
      declare <256 x i1> @llvm.hivm.pset.b32(i32)
      declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
      declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)
      declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)
      declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
      define internal void @scalar_fp_compact(ptr addrspace(6) %dst, ptr addrspace(6) %src, float %a, float %b) {
      entry:
        %p = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
        %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %src, i32 0, i32 0, i32 0)
        %s0 = fsub float %a, 3.200000e+01
        %s1 = fneg float %s0
        %s2 = fdiv float %s1, %b
        %bcast = call <64 x float> @llvm.hivm.vdups.z.v64f32(float %s2, <256 x i1> %p, i32 1)
        %out = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %v, float %s2, <256 x i1> %p)
        call void @llvm.hivm.vstsx1.v64f32(<64 x float> %out, ptr addrspace(6) %dst, i32 0, i32 2, i32 0, <256 x i1> %p)
        call void @llvm.hivm.vstsx1.v64f32(<64 x float> %bcast, ptr addrspace(6) %dst, i32 256, i32 2, i32 0, <256 x i1> %p)
        ret void
      }
    )", diag, context);
    check(bool(fpMod), "invalid scalar_fp_compact fixture");
    a5::VFOptions opts;
    opts.optVfCfg = true;
    auto* fn = fpMod->getFunction("scalar_fp_compact");
    auto [code, _slots] = a5::lowerVectorCFG(*fn, {0u, 1024u, static_cast<const llvm::Value*>(fn->getArg(2)),
                                                   static_cast<const llvm::Value*>(fn->getArg(3))}, nullptr, opts);
    unsigned psetCount = 0, vsubCount = 0, vaddsCount = 0, vnegCount = 0, vdivCount = 0, vdupCount = 0;
    for (size_t i = 0; i + 4 <= code.size(); i += 4) {
      auto d = a5::decode({code.begin() + i, code.begin() + i + 4}, a5::Domain::Vector);
      if (d.opcode == "PSET") ++psetCount;
      if (d.opcode == "VSUB") ++vsubCount;
      if (d.opcode == "VADDS") ++vaddsCount;
      if (d.opcode == "VNEG_F32") ++vnegCount;
      if (d.opcode == "VDIV") ++vdivCount;
      if (d.opcode == "VDUP_F32") ++vdupCount;
    }
    check(psetCount == 1, "scalar_fp_compact should reuse entry PSET without emitting extra PSET");
    check(vsubCount == 0 && vaddsCount >= 1, "fsub with const RHS should fold to VADDS");
    check(vnegCount == 1, "vec-promoted fneg should lower to VNEG_F32");
    check(vdivCount == 1, "scalar fdiv should lower to VDIV");
    check(vdupCount == 0, "all-true vdups of vec-promoted scalar should not emit VDUP_F32");
  }

  // Direction #3: Selective small-loop unrolling (VF pure loop unrolls, VF BAR loop stays rolled,
  // entry pure scalar loop unrolls in simplifyFrame, entry sync loop stays rolled).
  {
    auto vfUnrollMod = llvm::parseAssemblyString(R"(
      declare <256 x i1> @llvm.hivm.pset.b32(i32)
      declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
      declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
      declare void @llvm.hivm.mem.bar.vv.all()
      define internal void @pure_small_vf(ptr addrspace(6) %dst, ptr addrspace(6) %src) {
      entry:
        %p = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
        br label %loop
      loop:
        %i = phi i16 [ 0, %entry ], [ %in, %loop ]
        %i64 = zext i16 %i to i64
        %off = shl nuw nsw i64 %i64, 6
        %sp = getelementptr inbounds float, ptr addrspace(6) %src, i64 %off
        %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %sp, i32 0, i32 0, i32 0)
        %dp = getelementptr inbounds float, ptr addrspace(6) %dst, i64 %off
        call void @llvm.hivm.vstsx1.v64f32(<64 x float> %v, ptr addrspace(6) %dp, i32 0, i32 2, i32 0, <256 x i1> %p)
        %in = add nuw nsw i16 %i, 1
        %done = icmp eq i16 %in, 4
        br i1 %done, label %exit, label %loop
      exit:
        ret void
      }
      define internal void @bar_small_vf(ptr addrspace(6) %dst, ptr addrspace(6) %src) {
      entry:
        %p = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
        br label %loop
      loop:
        %i = phi i16 [ 0, %entry ], [ %in, %loop ]
        %i64 = zext i16 %i to i64
        %off = shl nuw nsw i64 %i64, 6
        %sp = getelementptr inbounds float, ptr addrspace(6) %src, i64 %off
        %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %sp, i32 0, i32 0, i32 0)
        call void @llvm.hivm.mem.bar.vv.all()
        %dp = getelementptr inbounds float, ptr addrspace(6) %dst, i64 %off
        call void @llvm.hivm.vstsx1.v64f32(<64 x float> %v, ptr addrspace(6) %dp, i32 0, i32 2, i32 0, <256 x i1> %p)
        %in = add nuw nsw i16 %i, 1
        %done = icmp eq i16 %in, 4
        br i1 %done, label %exit, label %loop
      exit:
        ret void
      }
    )", diag, context);
    check(bool(vfUnrollMod), "invalid vfUnrollMod fixture");
    a5::VFOptions opts;
    opts.optVfCfg = true;
    auto [pureCode, _s1] = a5::lowerVectorCFG(*vfUnrollMod->getFunction("pure_small_vf"), {0u, 1024u}, nullptr, opts);
    unsigned pureVloop = 0, pureVldi = 0, pureVsti = 0;
    for (size_t i = 0; i + 4 <= pureCode.size(); i += 4) {
      auto d = a5::decode({pureCode.begin() + i, pureCode.begin() + i + 4}, a5::Domain::Vector);
      if (d.opcode == "VLOOPV2") ++pureVloop;
      if (d.opcode == "VLDI") ++pureVldi;
      if (d.opcode == "VSTI") ++pureVsti;
    }
    check(pureVloop == 0 && pureVldi == 4 && pureVsti == 4,
          "pure_small_vf (tc=4) should unroll into 4 straight-line VLDI/VSTI");

    auto [barCode, _s2] = a5::lowerVectorCFG(*vfUnrollMod->getFunction("bar_small_vf"), {0u, 1024u}, nullptr, opts);
    unsigned barVloop = 0, barBranch = 0;
    for (size_t i = 0; i + 4 <= barCode.size(); i += 4) {
      auto d = a5::decode({barCode.begin() + i, barCode.begin() + i + 4}, a5::Domain::Vector);
      if (d.opcode == "VLOOPV2") ++barVloop;
      if (d.opcode.rfind("SCBZ", 0) == 0) ++barBranch;
    }
    check(barVloop > 0 || barBranch > 0, "bar_small_vf containing BAR must stay rolled");
  }

  {
    auto normMod = llvm::parseAssemblyString(R"(
      target datalayout = "e-m:e-p:64:64"
      declare void @llvm.hivm.SET.FLAG.IMM(i64, i64, i64)
      define void @pure_entry_loop(ptr addrspace(1) %src, ptr addrspace(6) %dst) {
      entry:
        br label %loop
      loop:
        %i = phi i64 [ 0, %entry ], [ %in, %loop ]
        %sp = getelementptr inbounds i64, ptr addrspace(1) %src, i64 %i
        %v = load i64, ptr addrspace(1) %sp, align 8
        %dp = getelementptr inbounds i64, ptr addrspace(6) %dst, i64 %i
        store i64 %v, ptr addrspace(6) %dp, align 8
        %in = add nuw nsw i64 %i, 1
        %done = icmp eq i64 %in, 3
        br i1 %done, label %exit, label %loop
      exit:
        ret void
      }
      define void @sync_entry_loop(ptr addrspace(1) %src, ptr addrspace(6) %dst) {
      entry:
        br label %loop
      loop:
        %i = phi i64 [ 0, %entry ], [ %in, %loop ]
        call void @llvm.hivm.SET.FLAG.IMM(i64 0, i64 1, i64 0)
        %in = add nuw nsw i64 %i, 1
        %done = icmp eq i64 %in, 3
        br i1 %done, label %exit, label %loop
      exit:
        ret void
      }
    )", diag, context);
    check(bool(normMod), "invalid normMod fixture");
    auto* pureFn = normMod->getFunction("pure_entry_loop");
    auto* syncFn = normMod->getFunction("sync_entry_loop");
    a5::simplifyFrame(*pureFn);
    a5::simplifyFrame(*syncFn);
    check(pureFn->size() == 1, "pure_entry_loop (tc=3) should unroll and merge into 1 block");
    check(syncFn->size() == 3, "sync_entry_loop containing SET.FLAG.IMM must stay rolled");
  }

  // Round-12B: VF scalar setup cleanup (dead SMOVI DCE, redundant SMOVK #0,#1 elision)
  // and VLOOPV2 loop-invariant scalar stride hoisting (VF LICM).
  {
    // 1. Dead SMOVI DCE + redundant SMOVK #0,#1 elision (ag_sum8_bf16_to_fp32 pattern).
    auto sum8Mod = llvm::parseAssemblyString(R"(
      declare <256 x i1> @llvm.hivm.pset.b32(i32)
      declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)
      declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)
      declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)
      declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
      define internal void @sum2_bf16(ptr addrspace(6) %dst, ptr addrspace(6) %src) {
      entry:
        %p = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
        br label %loop
      loop:
        %iv64 = phi i64 [ 0, %entry ], [ %iv64n, %loop ]
        %iv16 = phi i16 [ 0, %entry ], [ %iv16n, %loop ]
        %off = shl nuw nsw i64 %iv64, 6
        %p0 = getelementptr inbounds bfloat, ptr addrspace(6) %src, i64 %off
        %v0 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %p0, i32 0, i32 14, i32 0)
        %f0 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %v0, <256 x i1> %p, i32 0)
        %p1 = getelementptr inbounds bfloat, ptr addrspace(6) %p0, i64 1920
        %v1 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %p1, i32 0, i32 14, i32 0)
        %f1 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %v1, <256 x i1> %p, i32 0)
        %sum = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %f0, <64 x float> %f1, <256 x i1> %p)
        %dp = getelementptr inbounds float, ptr addrspace(6) %dst, i64 %off
        call void @llvm.hivm.vstsx1.v64f32(<64 x float> %sum, ptr addrspace(6) %dp, i32 0, i32 2, i32 0, <256 x i1> %p)
        %iv16n = add nuw i16 %iv16, 1
        %iv64n = zext i16 %iv16n to i64
        %cond = icmp ult i16 %iv16n, 30
        br i1 %cond, label %loop, label %exit
      exit:
        ret void
      }
    )", diag, context);
    check(bool(sum8Mod), "invalid sum2_bf16 fixture");
    a5::VFOptions opts;
    opts.optVfCfg = true;
    opts.foldMemOffsets = true;
    // dst=46080 (0xb400 > 0x7fff, <= 0xffff), src=0 -> previously emitted SMOVK Sd,#0,#1 and 2 dead SMOVI #0s!
    auto [code, _slots] = a5::lowerVectorCFG(*sum8Mod->getFunction("sum2_bf16"), {46080u, 0u}, nullptr, opts);
    unsigned smovkZero = 0, smoviZero = 0, vloopCnt = 0;
    for (size_t i = 0; i + 4 <= code.size(); i += 4) {
      auto d = a5::decode({code.begin() + i, code.begin() + i + 4}, a5::Domain::Vector);
      if (d.opcode == "SMOVK" && d.operands[1] == 0 && d.operands[2] == 1) ++smovkZero;
      if (d.opcode == "SMOVI" && d.operands[1] == 0) ++smoviZero;
      if (d.opcode == "VLOOPV2") ++vloopCnt;
    }
    check(vloopCnt == 1, "sum2_bf16 should emit VLOOPV2");
    check(smovkZero == 0, "sum2_bf16 must elide redundant SMOVK Sd, #0, #1 for 46080");
    // Only 1 SMOVI #0 should remain (for src=0 post-inc cursor); dead IV/shadowIV SMOVI #0s must be DCE'd.
    check(smoviZero == 1, "sum2_bf16 must DCE dead IV-init SMOVI #0 instructions");
  }

  {
    // 2. VLOOPV2 loop-invariant scalar stride hoisting (draft_sum5_routed_to_bf16_vf pattern).
    auto licmMod = llvm::parseAssemblyString(R"(
      declare <256 x i1> @llvm.hivm.pset.b32(i32)
      declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
      declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)
      declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)
      declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
      define internal void @sum5_licm(ptr addrspace(6) %out, ptr addrspace(6) %buf, ptr addrspace(6) %base, i32 %n) {
      entry:
        %p = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
        %trips = lshr i32 %n, 6
        %zero = icmp eq i32 %trips, 0
        br i1 %zero, label %exit, label %outer
      outer:
        %i = phi i32 [ %in, %outer_latch ], [ 0, %entry ]
        %off = shl i32 %i, 6
        %off64 = zext i32 %off to i64
        %bp = getelementptr inbounds float, ptr addrspace(6) %base, i64 %off64
        %v0 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %bp, i32 0, i32 0, i32 0)
        %rp = getelementptr inbounds float, ptr addrspace(6) %buf, i64 %off64
        %v1 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %rp, i32 0, i32 0, i32 0)
        %acc0 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %v0, <64 x float> %v1, <256 x i1> %p)
        br label %inner
      inner:
        %acc = phi <64 x float> [ %acc0, %outer ], [ %accn, %inner ]
        %k = phi i32 [ 0, %outer ], [ %kn, %inner ]
        %kn = add nuw nsw i32 %k, 1
        %stride = mul i32 %kn, %n
        %s64 = zext i32 %stride to i64
        %sp = getelementptr inbounds float, ptr addrspace(6) %rp, i64 %s64
        %vk = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %sp, i32 0, i32 0, i32 0)
        %accn = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %acc, <64 x float> %vk, <256 x i1> %p)
        %done_in = icmp eq i32 %kn, 4
        br i1 %done_in, label %outer_latch, label %inner
      outer_latch:
        %bf = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %accn, <256 x i1> %p, i32 0, i32 0, i32 0)
        %bc = bitcast <128 x bfloat> %bf to <64 x i32>
        %op = getelementptr inbounds bfloat, ptr addrspace(6) %out, i64 %off64
        call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %bc, ptr addrspace(6) %op, i32 0, i32 7, i32 0, <256 x i1> %p)
        %in = add nuw nsw i32 %i, 1
        %done = icmp eq i32 %in, %trips
        br i1 %done, label %exit, label %outer
      exit:
        ret void
      }
    )", diag, context);
    check(bool(licmMod), "invalid sum5_licm fixture");
    a5::VFOptions opts;
    opts.optVfCfg = true;
    opts.foldMemOffsets = true;
    auto* fn = licmMod->getFunction("sum5_licm");
    auto [code, _slots] = a5::lowerVectorCFG(*fn, {static_cast<const llvm::Value*>(fn->getArg(0)),
                                                   32768u, 18432u,
                                                   static_cast<const llvm::Value*>(fn->getArg(3))}, nullptr, opts);
    bool sawVloop = false;
    int64_t vloopLen = -1;
    unsigned scalarInLoop = 0;
    unsigned smovkZero = 0;
    for (size_t i = 0; i + 4 <= code.size(); i += 4) {
      auto d = a5::decode({code.begin() + i, code.begin() + i + 4}, a5::Domain::Vector);
      if (d.opcode == "SMOVK" && d.operands[1] == 0 && d.operands[2] == 1) ++smovkZero;
      if (d.opcode == "VLOOPV2") {
        sawVloop = true;
        vloopLen = d.operands[1];
        for (int64_t k = 1; k <= vloopLen && (i + 4 * k + 4) <= code.size(); ++k) {
          auto b = a5::decode({code.begin() + i + 4 * k, code.begin() + i + 4 * k + 4}, a5::Domain::Vector);
          if (!b.opcode.empty() && b.opcode[0] == 'S') ++scalarInLoop;
        }
      }
    }
    check(sawVloop, "sum5_licm should emit VLOOPV2");
    check(scalarInLoop == 0, "sum5_licm VLOOPV2 body must have 0 loop-invariant scalar ops");
    check(vloopLen == 13, "sum5_licm VLOOPV2 body should be exactly 13 vector ops (6 VLDI + 5 VADD + 1 VCVT + 1 VSTI)");
    check(smovkZero == 0, "sum5_licm must elide redundant SMOVK #0, #1 for 32768");
  }

  {
    // 3. Branchless vector select i1 inside a loop -> VLOOPV2 with 0 branches.
    auto selMod = llvm::parseAssemblyString(R"(
      declare <256 x i1> @llvm.hivm.pset.b32(i32)
      declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
      declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)
      declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
      define internal void @loop_vsel(ptr addrspace(6) %dst, ptr addrspace(6) %src, ptr addrspace(6) %w) {
      entry:
        %p = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
        %w0 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %w, i32 0, i32 0, i32 0)
        %w1p = getelementptr inbounds float, ptr addrspace(6) %w, i64 64
        %w1 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %w1p, i32 0, i32 0, i32 0)
        br label %loop
      loop:
        %iv = phi i16 [ 0, %entry ], [ %ivn, %loop ]
        %is0 = icmp eq i16 %iv, 0
        %wv = select i1 %is0, <64 x float> %w0, <64 x float> %w1
        %iv64 = zext i16 %iv to i64
        %off = shl nuw nsw i64 %iv64, 6
        %sp = getelementptr inbounds float, ptr addrspace(6) %src, i64 %off
        %x = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %sp, i32 0, i32 0, i32 0)
        %y = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %x, <64 x float> %wv, <256 x i1> %p)
        %dp = getelementptr inbounds float, ptr addrspace(6) %dst, i64 %off
        call void @llvm.hivm.vstsx1.v64f32(<64 x float> %y, ptr addrspace(6) %dp, i32 0, i32 0, i32 0, <256 x i1> %p)
        %ivn = add nuw nsw i16 %iv, 1
        %done = icmp eq i16 %ivn, 8
        br i1 %done, label %exit, label %loop
      exit:
        ret void
      }
    )", diag, context);
    check(bool(selMod), "invalid loop_vsel fixture");
    a5::VFOptions opts;
    opts.optVfCfg = true;
    opts.foldMemOffsets = true;
    auto* fn = selMod->getFunction("loop_vsel");
    auto [code, _slots] = a5::lowerVectorCFG(*fn, {0u, 4096u, 8192u}, nullptr, opts);
    unsigned vloopCnt = 0, brCnt = 0, vselCnt = 0;
    for (size_t i = 0; i + 4 <= code.size(); i += 4) {
      auto d = a5::decode({code.begin() + i, code.begin() + i + 4}, a5::Domain::Vector);
      if (d.opcode == "VLOOPV2") ++vloopCnt;
      if (d.opcode.rfind("SCBZ", 0) == 0 || d.opcode.rfind("SJUMP", 0) == 0) ++brCnt;
      if (d.opcode == "VSEL") ++vselCnt;
    }
    check(vloopCnt == 1, "loop_vsel should lower branchless select loop to VLOOPV2");
    check(brCnt == 0, "loop_vsel must emit 0 branches");
    check(vselCnt >= 1, "loop_vsel should emit VSEL");
  }

  {
    // 4. 3-level nested VLOOPV2 (Layer 0 -> Layer 2 -> Layer 1) + direct & top-level zero-trip guards.
    auto nest3Mod = llvm::parseAssemblyString(R"(
      declare <256 x i1> @llvm.hivm.pset.b32(i32)
      declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)
      declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
      declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)
      declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
      define internal void @nest3_guarded(ptr addrspace(6) %out, ptr addrspace(6) %src, i32 %nOuter, i32 %nInner2) {
      entry:
        %p = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
        %z = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.0, <256 x i1> %p, i32 1)
        %g0 = icmp eq i32 %nOuter, 0
        br i1 %g0, label %exit, label %pre
      pre:
        %g2 = icmp eq i32 %nInner2, 0
        br label %outer
      outer:
        %oAcc = phi <64 x float> [ %z, %pre ], [ %mAccFinal, %outer_latch ]
        %oi = phi i32 [ 0, %pre ], [ %oin, %outer_latch ]
        br label %mid
      mid:
        %mAcc = phi <64 x float> [ %oAcc, %outer ], [ %mAccFinal, %mid_latch ]
        %mi = phi i32 [ 0, %outer ], [ %min, %mid_latch ]
        br label %in1
      in1:
        %a1 = phi <64 x float> [ %mAcc, %mid ], [ %a1n, %in1 ]
        %k1 = phi i32 [ 0, %mid ], [ %k1n, %in1 ]
        %off1 = shl i32 %k1, 6
        %off1_64 = zext i32 %off1 to i64
        %p1 = getelementptr inbounds float, ptr addrspace(6) %src, i64 %off1_64
        %v1 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %p1, i32 0, i32 0, i32 0)
        %a1n = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %a1, <64 x float> %v1, <256 x i1> %p)
        %k1n = add nuw nsw i32 %k1, 1
        %d1 = icmp eq i32 %k1n, 16
        br i1 %d1, label %mid_latch, label %in1
      mid_latch:
        %mAccFinal = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %a1n, <64 x float> %z, <256 x i1> %p)
        %min = add nuw nsw i32 %mi, 1
        %dm = icmp eq i32 %min, 2
        br i1 %dm, label %between, label %mid
      between:
        br i1 %g2, label %outer_latch, label %in2
      in2:
        %a2 = phi <64 x float> [ %mAccFinal, %between ], [ %a2n, %in2 ]
        %k2 = phi i32 [ 0, %between ], [ %k2n, %in2 ]
        %a2n = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %a2, <64 x float> %z, <256 x i1> %p)
        %k2n = add nuw nsw i32 %k2, 1
        %d2 = icmp eq i32 %k2n, %nInner2
        br i1 %d2, label %outer_latch, label %in2
      outer_latch:
        %res = phi <64 x float> [ %mAccFinal, %between ], [ %a2n, %in2 ]
        call void @llvm.hivm.vstsx1.v64f32(<64 x float> %res, ptr addrspace(6) %out, i32 0, i32 0, i32 0, <256 x i1> %p)
        %oin = add nuw nsw i32 %oi, 1
        %do = icmp eq i32 %oin, %nOuter
        br i1 %do, label %exit, label %outer
      exit:
        %finalAcc = phi <64 x float> [ %z, %entry ], [ %mAccFinal, %outer_latch ]
        call void @llvm.hivm.vstsx1.v64f32(<64 x float> %finalAcc, ptr addrspace(6) %out, i32 256, i32 0, i32 0, <256 x i1> %p)
        ret void
      }
    )", diag, context);
    check(bool(nest3Mod), "invalid nest3_guarded fixture");
    a5::VFOptions opts;
    opts.nestedLoops = true;
    opts.optVfCfg = true;
    opts.foldMemOffsets = true;
    auto* fn = nest3Mod->getFunction("nest3_guarded");
    auto [code, _slots] = a5::lowerVectorCFG(
        *fn, {0u, 4096u, static_cast<const llvm::Value*>(fn->getArg(2)),
              static_cast<const llvm::Value*>(fn->getArg(3))},
        nullptr, opts);
    std::vector<int64_t> layers;
    unsigned brCnt = 0;
    for (size_t i = 0; i + 4 <= code.size(); i += 4) {
      auto d = a5::decode({code.begin() + i, code.begin() + i + 4}, a5::Domain::Vector);
      if (d.opcode == "VLOOPV2") layers.push_back(d.operands[2]);
      if (d.opcode.rfind("SCBZ", 0) == 0 || d.opcode.rfind("SJUMP", 0) == 0) ++brCnt;
    }
    check(layers.size() == 4 && layers[0] == 0 && layers[1] == 2 && layers[2] == 1 && layers[3] == 1,
          "nest3_guarded should emit 4 VLOOPV2 with layers 0, 2, 1, 1");
    check(brCnt == 0, "nest3_guarded must elide both top-level and inner zero-trip guard branches");
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
