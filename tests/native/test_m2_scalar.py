"""Verify M2 scalar lowering: FP8 IR normalization, extended ABI types, alloca/stack,
local pointer PHIs, general i1/boolean PHIs, narrow int ops, fptosi, umax/umin, and urem i64."""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HEADER = """\
target datalayout = "e-i1:8:32-i8:8:32-i16:16:32-i64:64-f16:16:32-v16:16-v32:32-n8:16:32:64-S64"
target triple = "hiipu64-hisilicon-cce"
"""

VEC_IR = HEADER + """
define dso_local ptc_kernel void @m2_vec_scalar(
    ptr addrspace(1) %gm, ptr %unused_as0, i16 %h16, bfloat %bf, double %dbl,
    i32 %a, i32 %b, float %fv, i64 %u64, i64 %mod64,
    ptr addrspace(1) %p0, ptr addrspace(1) %p1) #0 {
entry:
  ; 1. Promotable alloca and lifetime-only dead alloca
  %prom = alloca i32, align 4
  store i32 %a, ptr %prom, align 4
  %dead = alloca i64, align 8
  call void @llvm.lifetime.start.p0(ptr %dead)
  call void @llvm.lifetime.end.p0(ptr %dead)

  ; 2. Non-promotable static array alloca with dynamic GEP + pointer store/load
  %peers = alloca [2 x ptr addrspace(1)], align 8
  store ptr addrspace(1) %p0, ptr %peers, align 8
  %slot1 = getelementptr inbounds ptr addrspace(1), ptr %peers, i64 1
  store ptr addrspace(1) %p1, ptr %slot1, align 8
  %idx = and i64 %u64, 1
  %pelem = getelementptr inbounds [2 x ptr addrspace(1)], ptr %peers, i64 0, i64 %idx
  %chosen_peer = load ptr addrspace(1), ptr %pelem, align 8

  ; 3. FP8 GEP normalization (float8e4m3 -> i8)
  %fp8p = getelementptr inbounds float8e4m3, ptr addrspace(1) %chosen_peer, i64 %idx
  %byte = load i8, ptr addrspace(1) %fp8p, align 1
  %b_inc = add i8 %byte, 1
  %b_wide = zext i8 %b_inc to i32

  ; 4. Bitcast bfloat <-> i16, i16 arithmetic, annotation passthrough
  %bf_bits = bitcast bfloat %bf to i16
  %h_sum = add i16 %h16, %bf_bits
  %h_wide = sext i16 %h_sum to i32
  %ann = call i64 @llvm.annotation.i64.p0(i64 %u64, ptr null, ptr null, i32 0)

  ; 5. fptosi float -> i32, umax/umin, urem i64
  %fi = fptosi float %fv to i32
  %umx32 = call i32 @llvm.umax.i32(i32 %a, i32 %b)
  %umn32 = call i32 @llvm.umin.i32(i32 %fi, i32 %umx32)
  %umx64 = call i64 @llvm.umax.i64(i64 %ann, i64 16)
  %rem64 = urem i64 %umx64, %mod64

  ; 6. General i1 ops: xor i1, and i1 feeding both branch and zext, icmp on i1
  %c0 = icmp sgt i32 %a, %b
  %c1 = icmp ne i32 %b, 0
  %both = and i1 %c0, %c1
  %not_both = xor i1 %both, true
  %z32 = zext i1 %both to i32
  %s32 = sext i1 %not_both to i32
  %same_bool = icmp eq i1 %both, %not_both
  %t1 = trunc i64 %rem64 to i1
  %sel_b = select i1 %same_bool, i1 %t1, i1 %not_both
  br i1 %sel_b, label %left, label %right

left:
  store i32 %b_wide, ptr %prom, align 4
  br label %join

right:
  store i32 %h_wide, ptr %prom, align 4
  br label %join

join:
  %bphi = phi i1 [ %not_both, %left ], [ %both, %right ]
  %ubphi = phi ptr addrspace(6) [ null, %left ], [ inttoptr (i64 32 to ptr addrspace(6)), %right ]
  %loaded = load i32, ptr %prom, align 4
  %flag = zext i1 %bphi to i32
  %t0 = add i32 %loaded, %z32
  %t2 = add i32 %t0, %s32
  %t3 = add i32 %t2, %umn32
  %res = add i32 %t3, %flag
  store i32 %res, ptr addrspace(6) %ubphi, align 4
  store i64 %rem64, ptr addrspace(1) %gm, align 8
  ret void
}

declare void @llvm.lifetime.start.p0(ptr)
declare void @llvm.lifetime.end.p0(ptr)
declare i64 @llvm.annotation.i64.p0(i64, ptr, ptr, i32)
declare i32 @llvm.umax.i32(i32, i32)
declare i32 @llvm.umin.i32(i32, i32)
declare i64 @llvm.umax.i64(i64, i64)

attributes #0 = { "target-cpu"="dav-c310-vec" }
"""

CUBE_LOCAL_PHI_IR = HEADER + """
define dso_local ptc_kernel void @m2_cube_local_phi(
    ptr addrspace(1) %gm, i32 %k) #0 {
entry:
  %c = icmp sgt i32 %k, 0
  br i1 %c, label %b1, label %b2

b1:
  br label %join

b2:
  br label %join

join:
  %l0a = phi ptr addrspace(3) [ null, %b1 ], [ inttoptr (i64 8192 to ptr addrspace(3)), %b2 ]
  %l0b = phi ptr addrspace(4) [ null, %b1 ], [ inttoptr (i64 16384 to ptr addrspace(4)), %b2 ]
  %l0c = phi ptr addrspace(5) [ null, %b1 ], [ inttoptr (i64 32768 to ptr addrspace(5)), %b2 ]
  call void @llvm.hivm.MAD.bf162f32.c310(ptr addrspace(5) %l0c, ptr addrspace(3) %l0a, ptr addrspace(4) %l0b, i64 65536)
  call void @llvm.hivm.BARRIER(i64 6)
  ret void
}

declare void @llvm.hivm.MAD.bf162f32.c310(ptr addrspace(5), ptr addrspace(3), ptr addrspace(4), i64)
declare void @llvm.hivm.BARRIER(i64)

attributes #0 = { "target-cpu"="dav-c310-cube" }
"""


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
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for name, ir, check_ops in [
            ("vec", VEC_IR, True),
            ("cube", CUBE_LOCAL_PHI_IR, False),
        ]:
            src = tmp_path / f"{name}.ll"
            out = tmp_path / f"{name}.elf"
            src.write_text(ir)
            for level in ("-O0", "-O2"):
                r = subprocess.run(
                    [compiler, level, str(src), "-o", str(out)],
                    capture_output=True,
                    text=True,
                )
                assert r.returncode == 0, f"{name} {level} failed: {r.stderr}"
                words = text_words(out)
                if check_ops:
                    # CONV.f322s32z: opcode 0x02000583 (mask 0xffc00fff)
                    assert any((w & 0xFFC00FFF) == 0x02000583 for w in words), (
                        f"missing CONV.f322s32z in {level}"
                    )
                    # REM.u64: opcode 0x00400006 (mask 0xffc0007f)
                    assert any((w & 0xFFC0007F) == 0x00400006 for w in words), (
                        f"missing REM.u64 in {level}"
                    )
                    # Stack SP X29 init uses COREID (spr=16 -> 0x02010880, mask 0xffc1ffff)
                    assert any((w & 0xFFC1FFFF) == 0x02010880 for w in words), (
                        f"missing COREID read for X29 stack init in {level}"
                    )


if __name__ == "__main__":
    main(sys.argv[1])
