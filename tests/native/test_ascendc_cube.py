"""Ascend C Cube intrinsics, MXFP4 loads, dynamic tile addresses, and register events."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def text_words(elf):
    shoff, = struct.unpack_from('<Q', elf, 40)
    base, size = struct.unpack_from('<QQ', elf, shoff + 64 + 24)
    return struct.unpack_from(f'<{size // 4}I', elf, base)


def compile_cube(compiler, ir, level='-O2'):
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / 'cube.ll', Path(tmp) / 'cube.elf'
        src.write_text(ir)
        subprocess.run([compiler, level, src, '-o', out], check=True)
        return text_words(out.read_bytes())


def check_cbuf_matrix_ui(compiler):
    ir = """target triple = "hiipu64-hisilicon-cce"
define void @cbuf_ui(i64 %off, i64 %desc, i64 %fill) #0 {
  call void @llvm.hivm.CREATE.CBUF.MATRIX.bf16.ui(ptr addrspace(2) inttoptr (i64 256 to ptr addrspace(2)), i64 34360262688, i64 0)
  %dyn = getelementptr inbounds bfloat, ptr addrspace(2) null, i64 %off
  call void @llvm.hivm.CREATE.CBUF.MATRIX.bf16.ui(ptr addrspace(2) %dyn, i64 %desc, i64 %fill)
  call void @llvm.hivm.BARRIER(i64 4)
  ret void
}
declare void @llvm.hivm.CREATE.CBUF.MATRIX.bf16.ui(ptr addrspace(2), i64, i64)
declare void @llvm.hivm.BARRIER(i64)
attributes #0 = { "cube-only-kernel" "target-cpu"="dav-c310" }
"""
    for level in ('-O0', '-O2'):
        words = compile_cube(compiler, ir, level)
        # Two SET_L1_2D.b16 instructions, each preceded by MOV L0_SET_VALUE (SPR 15), Xn.
        set_l1 = [i for i, w in enumerate(words) if (w & 0xffc1f07f) == 0x60400002]
        assert len(set_l1) == 2, (level, [hex(w) for w in words])
        for idx in set_l1:
            assert (words[idx - 1] & 0xfffe0fff) == 0x021e0900, (level, hex(words[idx - 1]))


def check_mxfp4_and_dynamic_addrs(compiler):
    ir = """target triple = "hiipu64-hisilicon-cce"
define void @mxfp4(ptr addrspace(1) %gm_a, ptr addrspace(1) %gm_b, ptr addrspace(1) %out,
                   i64 %l1_off, i64 %l0a_off, i64 %l0b_off, i64 %l0c_off, i64 %ev) #0 {
  %l1_a = inttoptr i64 %l1_off to ptr addrspace(2)
  %l1_b_raw = add i64 %l1_off, 16384
  %l1_b = inttoptr i64 %l1_b_raw to ptr addrspace(2)
  %l0a = inttoptr i64 %l0a_off to ptr addrspace(3)
  %l0b = inttoptr i64 %l0b_off to ptr addrspace(4)
  %l0c = inttoptr i64 %l0c_off to ptr addrspace(5)
  call void @llvm.hivm.MOV.OUT.TO.L1.ALIGN.V2.u8.DV(ptr addrspace(2) %l1_a, ptr addrspace(1) %gm_a, i64 65536, i64 65536)
  call void @llvm.hivm.SET.FLAG.REG(i64 4, i64 3, i64 %ev)
  call void @llvm.hivm.WAIT.FLAG.REG(i64 4, i64 3, i64 %ev)
  call void @llvm.hivm.LOAD.L1.TO.L0A.2Dv2.e2m1x2(ptr addrspace(3) %l0a, ptr addrspace(2) %l1_a, i64 8800387989504, i64 65537, i64 0)
  call void @llvm.hivm.LOAD.L1.TO.L0B.2Dv2.e2m1x2(ptr addrspace(4) %l0b, ptr addrspace(2) %l1_b, i64 8813272891392, i64 262148, i64 1)
  call void @llvm.hivm.LOAD.L1.TO.L0A.MX.2Dv2.v(i64 0, ptr addrspace(2) %l1_a, i64 65537, i64 65537)
  call void @llvm.hivm.LOAD.L1.TO.L0B.MX.2Dv2.v(i64 0, ptr addrspace(2) %l1_b, i64 65537, i64 65537)
  call void @llvm.hivm.SET.FLAG.REG(i64 3, i64 2, i64 %ev)
  call void @llvm.hivm.WAIT.FLAG.REG(i64 3, i64 2, i64 %ev)
  call void @llvm.hivm.MMAD.MX.e2m1x2e2m1x2(ptr addrspace(5) %l0c, ptr addrspace(3) %l0a, ptr addrspace(4) %l0b, i64 -6917529026565242864)
  call void @llvm.hivm.BARRIER(i64 2)
  call void @llvm.hivm.FIX.L0C.TO.OUT.f32.EXT(ptr addrspace(1) %out, ptr addrspace(5) %l0c, i64 68720525568, i64 8808977924112)
  call void @llvm.hivm.BARRIER(i64 6)
  ret void
}
declare void @llvm.hivm.MOV.OUT.TO.L1.ALIGN.V2.u8.DV(ptr addrspace(2), ptr addrspace(1), i64, i64)
declare void @llvm.hivm.LOAD.L1.TO.L0A.2Dv2.e2m1x2(ptr addrspace(3), ptr addrspace(2), i64, i64, i64)
declare void @llvm.hivm.LOAD.L1.TO.L0B.2Dv2.e2m1x2(ptr addrspace(4), ptr addrspace(2), i64, i64, i64)
declare void @llvm.hivm.LOAD.L1.TO.L0A.MX.2Dv2.v(i64, ptr addrspace(2), i64, i64)
declare void @llvm.hivm.LOAD.L1.TO.L0B.MX.2Dv2.v(i64, ptr addrspace(2), i64, i64)
declare void @llvm.hivm.MMAD.MX.e2m1x2e2m1x2(ptr addrspace(5), ptr addrspace(3), ptr addrspace(4), i64)
declare void @llvm.hivm.FIX.L0C.TO.OUT.f32.EXT(ptr addrspace(1), ptr addrspace(5), i64, i64)
declare void @llvm.hivm.SET.FLAG.REG(i64, i64, i64)
declare void @llvm.hivm.WAIT.FLAG.REG(i64, i64, i64)
declare void @llvm.hivm.BARRIER(i64)
attributes #0 = { "cube-only-kernel" "target-cpu"="dav-c310" }
"""
    for level in ('-O0', '-O2'):
        words = compile_cube(compiler, ir, level)
        # MOV_OUT_TO_L1_ALIGN_V2.b8: 0x74000000
        assert any((w & 0xffc00003) == 0x74000000 for w in words), level
        # LOAD_L1_TO_L0A_2DV2.b4 (transpose=0): 0x6c800000
        assert any((w & 0xffc00003) == 0x6c800000 for w in words), level
        # LOAD_L1_TO_L0B_2DV2.b4 (transpose=1): 0x6c800003
        assert any((w & 0xffc00003) == 0x6c800003 for w in words), level
        # LOAD_L1_TO_L0A_MX_2DV2 / LOAD_L1_TO_L0B_MX_2DV2
        assert any((w & 0xffc00003) == 0x76000000 for w in words), level
        assert any((w & 0xffc00003) == 0x76000001 for w in words), level
        # MMAD_MX.e2m1e2m1 (type=3 -> bits[24:22]=3, bit[0]=0 -> 0xf2c00000)
        assert any((w & 0xffc00003) == 0xf2c00000 for w in words), level
        # Register SET_FLAG / WAIT_FLAG for MTE2->MTE1 (4,3) and MTE1->M (3,2)
        assert any((w & 0xffffff83) == 0x40a21180 for w in words), level
        assert any((w & 0xffffff83) == 0x40c21180 for w in words), level
        assert any((w & 0xffffff83) == 0x40a20d00 for w in words), level
        assert any((w & 0xffffff83) == 0x40c20d00 for w in words), level


def check_general_local_select(compiler):
    ir = """target triple = "hiipu64-hisilicon-cce"
define void @sel_local(i64 %k) #0 {
  %zero = icmp eq i64 %k, 0
  %l1 = select i1 %zero, ptr addrspace(2) inttoptr (i64 32768 to ptr addrspace(2)), ptr addrspace(2) inttoptr (i64 65536 to ptr addrspace(2))
  %l0a = select i1 %zero, ptr addrspace(3) null, ptr addrspace(3) inttoptr (i64 4096 to ptr addrspace(3))
  %l0b = select i1 %zero, ptr addrspace(4) null, ptr addrspace(4) inttoptr (i64 32768 to ptr addrspace(4))
  %l0c = select i1 %zero, ptr addrspace(5) null, ptr addrspace(5) inttoptr (i64 8192 to ptr addrspace(5))
  call void @llvm.hivm.LOAD.L1.TO.L0A.2Dv2.e2m1x2(ptr addrspace(3) %l0a, ptr addrspace(2) %l1, i64 8800387989504, i64 65537, i64 0)
  call void @llvm.hivm.LOAD.L1.TO.L0B.2Dv2.e2m1x2(ptr addrspace(4) %l0b, ptr addrspace(2) %l1, i64 8813272891392, i64 262148, i64 0)
  call void @llvm.hivm.MMAD.MX.e2m1x2e2m1x2(ptr addrspace(5) %l0c, ptr addrspace(3) %l0a, ptr addrspace(4) %l0b, i64 -6917529026565242864)
  ret void
}
declare void @llvm.hivm.LOAD.L1.TO.L0A.2Dv2.e2m1x2(ptr addrspace(3), ptr addrspace(2), i64, i64, i64)
declare void @llvm.hivm.LOAD.L1.TO.L0B.2Dv2.e2m1x2(ptr addrspace(4), ptr addrspace(2), i64, i64, i64)
declare void @llvm.hivm.MMAD.MX.e2m1x2e2m1x2(ptr addrspace(5), ptr addrspace(3), ptr addrspace(4), i64)
attributes #0 = { "cube-only-kernel" "target-cpu"="dav-c310" }
"""
    for level in ('-O0', '-O2'):
        words = compile_cube(compiler, ir, level)
        if level == '-O2':
            # Four local pointer selects lower to SEL instructions.
            assert sum((w & 0xffc0007f) == 0x00c00009 for w in words) == 4


if __name__ == '__main__':
    compiler = sys.argv[1]
    check_cbuf_matrix_ui(compiler)
    check_mxfp4_and_dynamic_addrs(compiler)
    check_general_local_select(compiler)
