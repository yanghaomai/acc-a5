#include "Isa.h"
#include "VectorSSA.h"

#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/SourceMgr.h>

#include <iostream>
#include <stdexcept>

namespace {
void check(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

auto lower(uint32_t base, unsigned shift, bool bounded, bool nearby = false) {
  llvm::LLVMContext context;
  llvm::SMDiagnostic diag;
  std::string ir = R"(
    declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
    declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)
    declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)
    declare <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32>, i16, <256 x i1>)
    declare <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32>, i16, <256 x i1>)
    declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)
    declare <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32>, i32, <256 x i1>)
    declare <64 x i32> @llvm.hivm.vgather2.v300.v64s32(ptr addrspace(6), <64 x i32>, <256 x i1>)
    declare <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)
    declare <256 x i1> @llvm.hivm.vcmp.eq.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)
    declare <64 x float> @llvm.hivm.vcvtif.s322f32.x(<64 x i32>, <256 x i1>, i32)
    declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
    define void @probe(ptr addrspace(6) %x, ptr addrspace(6) %tbl, ptr addrspace(6) %y,
                       ptr addrspace(6) %a, ptr addrspace(6) %b, ptr addrspace(6) %c,
                       ptr addrspace(6) %d) {
      %p = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
      %v = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %x, i32 0, i32 0, i32 0)
      %m = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 65535, <256 x i1> %p, i32 1)
      %s = call <64 x i32> @llvm.hivm.vshrs.u.x.v64i32(<64 x i32> %v, i16 SHIFT, <256 x i1> %p)
      %a1 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %s, <64 x i32> %m, <256 x i1> %p)
      %i = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> INDEX, i32 8, <256 x i1> %p)
      %r = call <64 x i32> @llvm.hivm.vgather2.v300.v64s32(ptr addrspace(6) %tbl, <64 x i32> %i, <256 x i1> %p)
      %l = call <64 x i32> @llvm.hivm.vshls.u.x.v64i32(<64 x i32> %r, i16 16, <256 x i1> %p)
      %z = call <64 x i32> @llvm.hivm.vxor.x.v64i32(<64 x i32> %l, <64 x i32> %m, <256 x i1> %p)
      %eq = call <256 x i1> @llvm.hivm.vcmp.eq.s.z.v64i32(<64 x i32> %z, <64 x i32> %m, <256 x i1> %p)
      %f = call <64 x float> @llvm.hivm.vcvtif.s322f32.x(<64 x i32> %z, <256 x i1> %p, i32 0)
      call void @llvm.hivm.vstsx1.v64f32(<64 x float> %f, ptr addrspace(6) %y, i32 0, i32 2, i32 0, <256 x i1> %p)
      ret void
    }
  )";
  ir.replace(ir.find("SHIFT"), 5, std::to_string(shift));
  ir.replace(ir.find("INDEX"), 5, bounded ? "%a1" : "%v");
  auto module = llvm::parseAssemblyString(ir, diag, context);
  check(bool(module), "invalid fixture");
  const auto& fn = *module->getFunction("probe");
  if (bounded && shift==23 && base==4096 && !nearby) {
    std::vector<a5::VFWord> args;
    for (uint32_t off : {0,4096,8192,12288,16384,20480,24576}) args.emplace_back(off);
    auto [wide, payload] = a5::lowerVectorSSAMixed(fn,args,false,true);
    check(payload.size()==9 && std::get<uint32_t>(payload[7])==65535 &&
          std::get<uint32_t>(payload[8])==8, "extended parameter block");
    for (auto i=wide.begin();i!=wide.end();i+=4) {
      auto d = a5::decode({i,i+4},a5::Domain::Vector);
      check(d.opcode!="SMOVI" && d.opcode!="SMOVK", "unexpected local literal");
      if (d.opcode=="VDUPS") check(d.operands[1]==16, "second block first operand");
      if (d.opcode=="VADDS_I32") check(d.operands[2]==18, "second block second operand");
    }
  }
  if (nearby) return a5::lowerVectorSSA(fn, {0,base,256,512,768,1024,1280});
  return a5::lowerVectorSSA(fn, {0,base,8192,12288,16384,20480,24576});
}
}  // namespace

int main() try {
  auto [compact, words] = lower(4096, 23, true, true);
  check(words == std::vector<uint32_t>{0,4096,65535,8}, "must compact before spilling");
  auto [code, pb] = lower(4096, 23, true);
  check(pb.size() == 7, "PB size");
  std::vector<std::string> names;
  for (auto it = code.begin(); it != code.end(); it += 4) {
    auto d = a5::decode({it, it+4}, a5::Domain::Vector);
    names.push_back(d.opcode);
    using Args = std::vector<int64_t>;
    if (names.size() == 2) check(d.operands == Args{1,-1}, "SMOVI low bits");
    if (d.opcode == "SMOVK") check(d.operands == Args{1,0,1}, "SMOVK upper half");
    if (d.opcode == "VDUPS") check(d.operands.at(1) == 66, "encoded S65");
    if (d.opcode == "VADDS_I32") check(d.operands.at(2) == 68, "encoded S66");
    if (d.opcode == "VGATHER2_B32") check(d.operands.at(1) == 2, "gather base");
  }
  check(names == std::vector<std::string>{"VLDI","SMOVI","SMOVK","PSET","VDUPS",
        "VSHRI_U32","VAND","SMOVI","VADDS_I32","VGATHER2_B32","VSHLI_B32","VXOR_B32",
        "VCMP_EQ_I32","VCVTIF_S32_F32","VSTI","SEND"}, "unexpected lowering");
  for (int i = 0; i < 3; ++i) {
    try {
      lower(i == 0 ? 248*1024 - 32 : 4096, i == 1 ? 32 : 23, i != 2);
      throw std::runtime_error("invalid gather or shift accepted");
    } catch (const std::invalid_argument&) {}
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
