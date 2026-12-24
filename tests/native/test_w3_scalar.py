"""Verify Wave-3A scalar features: usub.sat, fmuladd, uitofp, fneg, volatile store,
dynamic UB/L1 GEPs, dynamic intra-block event IDs, L1 pointer load from alloca,
scalar helper inlining, and X29 scalar register spilling (> 28 live values)."""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HEADER = """\
target datalayout = "e-i1:8:32-i8:8:32-i16:16:32-i64:64-f16:16:32-v16:16-v32:32-n8:16:32:64-S64"
target triple = "hiipu64-hisilicon-cce"
"""

SCALAR_OPS_IR = HEADER + """
define internal void @scalar_helper(ptr addrspace(1) %dst, i32 %val) {
  store volatile i32 %val, ptr addrspace(1) %dst, align 4
  ret void
}

define dso_local cc73 void @w3_scalar_ops(
    ptr addrspace(1) %gm, ptr addrspace(1) %out_f, i32 %a, i32 %b,
    i64 %x64, i64 %y64, float %fa, float %fb, float %fc, i64 %idx, i64 %ev) #0 {
entry:
  ; 1. usub.sat i32 & i64
  %s32 = call i32 @llvm.usub.sat.i32(i32 %a, i32 %b)
  %s64 = call i64 @llvm.usub.sat.i64(i64 %x64, i64 %y64)

  ; 2. fmuladd, uitofp, fneg
  %uf = uitofp i32 %s32 to float
  %fma = call float @llvm.fmuladd.f32(float %fa, float %fb, float %fc)
  %sum = fadd float %uf, %fma
  %neg = fneg float %sum
  store float %neg, ptr addrspace(1) %out_f, align 4

  ; 3. General dynamic UB GEP with GET.SYS.VA.BASE() and without mask
  %sys = call i64 @llvm.hivm.GET.SYS.VA.BASE()
  %ub_va = add i64 %sys, 524288
  %ub_i32 = lshr i64 %ub_va, 2
  %p0 = getelementptr inbounds i32, ptr addrspace(6) inttoptr (i64 4096 to ptr addrspace(6)), i64 %ub_i32
  %p1 = getelementptr inbounds i32, ptr addrspace(6) %p0, i64 %idx
  store i32 %s32, ptr addrspace(6) %p1, align 4
  %v1 = load i32, ptr addrspace(6) %p1, align 4

  ; 4. General dynamic intra-block event id
  call void @llvm.hivm.SET.INTRA.BLOCK.mode(i64 0, i64 %ev)
  call void @llvm.hivm.WAIT.INTRA.BLOCK.mode(i64 0, i64 %ev)

  ; 5. Scalar helper inlining + volatile store
  %t32 = trunc i64 %s64 to i32
  %res = add i32 %v1, %t32
  call void @scalar_helper(ptr addrspace(1) %gm, i32 %res)
  call void @llvm.hivm.BARRIER(i64 6)
  ret void
}

declare i32 @llvm.usub.sat.i32(i32, i32)
declare i64 @llvm.usub.sat.i64(i64, i64)
declare float @llvm.fmuladd.f32(float, float, float)
declare i64 @llvm.hivm.GET.SYS.VA.BASE()
declare void @llvm.hivm.SET.INTRA.BLOCK.mode(i64, i64)
declare void @llvm.hivm.WAIT.INTRA.BLOCK.mode(i64, i64)
declare void @llvm.hivm.BARRIER(i64)

attributes #0 = { "target-cpu"="dav-c310-vec" }
"""

CUBE_L1_IR = HEADER + """
define dso_local ptc_kernel void @w3_cube_l1(
    ptr addrspace(1) %gm, i64 %idx, i64 %off, i64 %ev) #0 {
entry:
  ; 1. L1 pointer loaded from alloca table
  %tbl = alloca [2 x ptr addrspace(2)], align 8
  store ptr addrspace(2) inttoptr (i64 65536 to ptr addrspace(2)), ptr %tbl, align 8
  %slot1 = getelementptr inbounds [2 x ptr addrspace(2)], ptr %tbl, i64 0, i64 1
  store ptr addrspace(2) inttoptr (i64 131072 to ptr addrspace(2)), ptr %slot1, align 8
  %sel = and i64 %idx, 1
  %ep = getelementptr inbounds [2 x ptr addrspace(2)], ptr %tbl, i64 0, i64 %sel
  %l1p = load ptr addrspace(2), ptr %ep, align 8

  ; 2. Multi-use L1 bfloat GEP feeding ND2NZ and another GEP
  %g0 = getelementptr inbounds bfloat, ptr addrspace(2) %l1p, i64 %off
  call void @llvm.hivm.MOV.OUT.TO.L1.MULTI.ND2NZ.BF16.V310(ptr addrspace(2) %g0, ptr addrspace(1) %gm, i64 45035996273778688, i64 512)
  %g1 = getelementptr inbounds bfloat, ptr addrspace(2) %g0, i64 16
  call void @llvm.hivm.MOV.OUT.TO.L1.ALIGN.V2.u8.DV(ptr addrspace(2) %g1, ptr addrspace(1) %gm, i64 1024, i64 0)

  ; 3. Dynamic intra-block event on Cube
  call void @llvm.hivm.SET.INTRA.BLOCK.mode(i64 10, i64 %ev)
  call void @llvm.hivm.WAIT.INTRA.BLOCK.mode(i64 10, i64 %ev)
  call void @llvm.hivm.BARRIER(i64 6)
  ret void
}

declare void @llvm.hivm.MOV.OUT.TO.L1.MULTI.ND2NZ.BF16.V310(ptr addrspace(2), ptr addrspace(1), i64, i64)
declare void @llvm.hivm.MOV.OUT.TO.L1.ALIGN.V2.u8.DV(ptr addrspace(2), ptr addrspace(1), i64, i64)
declare void @llvm.hivm.SET.INTRA.BLOCK.mode(i64, i64)
declare void @llvm.hivm.WAIT.INTRA.BLOCK.mode(i64, i64)
declare void @llvm.hivm.BARRIER(i64)

attributes #0 = { "target-cpu"="dav-c310-cube" }
"""


def make_spill_ir(n_live: int = 36) -> str:
    """Build a kernel with n_live > 28 simultaneously live scalar values across a loop."""
    lines = [
        HEADER,
        "define dso_local cc73 void @w3_scalar_spill(ptr addrspace(1) %in, ptr addrspace(1) %out, i64 %n) #0 {",
        "entry:",
    ]
    for i in range(n_live):
        lines.append(f"  %p{i} = getelementptr inbounds i64, ptr addrspace(1) %in, i64 {i}")
        lines.append(f"  %v{i} = load i64, ptr addrspace(1) %p{i}, align 8")
    lines += [
        "  br label %loop",
        "loop:",
        "  %i = phi i64 [ 0, %entry ], [ %ni, %loop ]",
        "  %acc = phi i64 [ 0, %entry ], [ %s_last, %loop ]",
    ]
    prev = "%acc"
    for i in range(n_live):
        nxt = f"%s{i}" if i + 1 < n_live else "%s_last"
        lines.append(f"  %m{i} = mul i64 %v{i}, %i")
        lines.append(f"  {nxt} = add i64 {prev}, %m{i}")
        prev = nxt
    lines += [
        "  %ni = add i64 %i, 1",
        "  %cond = icmp ult i64 %ni, %n",
        "  br i1 %cond, label %loop, label %done",
        "done:",
        "  store i64 %s_last, ptr addrspace(1) %out, align 8",
        "  call void @llvm.hivm.BARRIER(i64 6)",
        "  ret void",
        "}",
        "declare void @llvm.hivm.BARRIER(i64)",
        'attributes #0 = { "target-cpu"="dav-c310-vec" }',
    ]
    return "\n".join(lines) + "\n"


def text_words(elf_path: Path):
    data = elf_path.read_bytes()
    shoff = struct.unpack_from("<Q", data, 40)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 58)
    str_off = struct.unpack_from("<Q", data, shoff + shstrndx * shentsize + 24)[0]
    for i in range(shnum):
        off = shoff + i * shentsize
        name_off = struct.unpack_from("<I", data, off)[0]
        end = data.index(b"\0", str_off + name_off)
        name = data[str_off + name_off : end].decode()
        if name == ".text":
            foff, size = struct.unpack_from("<QQ", data, off + 24)
            return list(struct.unpack_from(f"<{size // 4}I", data, foff))
    raise AssertionError(".text not found")


def main(compiler: str):
    spill_ir = make_spill_ir(36)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cases = [
            ("scalar_ops", "w3_scalar_ops", SCALAR_OPS_IR),
            ("cube_l1", "w3_cube_l1", CUBE_L1_IR),
            ("scalar_spill", "w3_scalar_spill", spill_ir),
        ]
        for name, kernel, ir in cases:
            src = tmp_path / f"{name}.ll"
            src.write_text(ir)
            for level in ("-O0", "-O2"):
                out = tmp_path / f"{name}_{level}.elf"
                r = subprocess.run(
                    [compiler, level, str(src), "--kernel", kernel, "-o", str(out)],
                    capture_output=True,
                    text=True,
                )
                assert r.returncode == 0, f"{name} {level} failed: {r.stderr}"
                words = text_words(out)
                assert len(words) > 0, f"{name} {level} produced empty .text"
                if name == "scalar_spill":
                    # Verify ST_IO / LD_IO with base X29 (bits 16..12 == 29)
                    has_sp_st = any((w & 0xEF000000) == 0x03000000 and ((w >> 12) & 0x1F) == 29 for w in words)
                    has_sp_ld = any((w & 0xFC000000) == 0x1C000000 and ((w >> 12) & 0x1F) == 29 for w in words)
                    assert has_sp_st and has_sp_ld, f"expected X29 spill ST_IO/LD_IO in {name} {level}"
    print("w3-scalar: PASS")


if __name__ == "__main__":
    main(sys.argv[1])
