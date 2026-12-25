"""Verify dav-c310 ISA-legal scalar lowerings:
1. uitofp i32 -> float (exact IEEE-754 via CONV.s322f32 + CMP/SEL high-bit path)
2. llvm.fshl.i32 / llvm.fshr.i32 (const & dynamic shift; SHLI/SHL btype=3, SHRI/SHR type=1)
3. llvm.umin.i64 / llvm.umax.i64 (CMP.LT.u64 + SEL.b64, never illegal u64 MIN/MAX)
"""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

IR = """\
target datalayout = "e-i1:8:32-i8:8:32-i16:16:32-i64:64-f16:16:32-v16:16-v32:32-n8:16:32:64-S64"
target triple = "hiipu64-hisilicon-cce"

define dso_local cc73 void @isa_lowering_probe(
    ptr addrspace(1) %out_f, ptr addrspace(1) %out_i32, ptr addrspace(1) %out_i64,
    i32 %a, i32 %b, i32 %sh, i64 %x64, i64 %y64) #0 {
entry:
  ; 1. uitofp i32 -> float
  %uf = uitofp i32 %a to float
  store float %uf, ptr addrspace(1) %out_f, align 4

  ; 2. fshl.i32 and fshr.i32 (constant and dynamic shifts)
  %l_const = call i32 @llvm.fshl.i32(i32 %a, i32 %b, i32 7)
  %r_const = call i32 @llvm.fshr.i32(i32 %a, i32 %b, i32 13)
  %l_dyn = call i32 @llvm.fshl.i32(i32 %l_const, i32 %r_const, i32 %sh)
  %r_dyn = call i32 @llvm.fshr.i32(i32 %l_dyn, i32 %a, i32 %sh)
  store i32 %r_dyn, ptr addrspace(1) %out_i32, align 4

  ; 3. umin.i64 and umax.i64
  %mn = call i64 @llvm.umin.i64(i64 %x64, i64 %y64)
  %mx = call i64 @llvm.umax.i64(i64 %x64, i64 %y64)
  %sum = add i64 %mn, %mx
  store i64 %sum, ptr addrspace(1) %out_i64, align 8

  ; 4. LD.DEV.{u8,u64}.GM, ST.DEV.{u8,u32,u64}, PRELOAD.V300, and INSERT bitfield packing
  %ld8 = call i64 @llvm.hivm.LD.DEV.u8.GM(ptr addrspace(1) %out_i64, i64 8)
  %ld64 = call i64 @llvm.hivm.LD.DEV.u64.GM(ptr addrspace(1) %out_i64, i64 16)
  %lo32 = zext i32 %a to i64
  %hi_shl = shl i64 %ld64, 32
  %packed = or i64 %lo32, %hi_shl
  call void @llvm.hivm.ST.DEV.u8(i64 %ld8, ptr addrspace(1) %out_i64, i64 24)
  call void @llvm.hivm.ST.DEV.u32(i64 %lo32, ptr addrspace(1) %out_i64, i64 32)
  call void @llvm.hivm.ST.DEV.u64(i64 %packed, ptr addrspace(1) %out_i64, i64 40)
  call void @llvm.hivm.PRELOAD.V300(ptr addrspace(1) %out_i64, i64 2)

  call void @llvm.hivm.BARRIER(i64 6)
  ret void
}

declare i32 @llvm.fshl.i32(i32, i32, i32)
declare i32 @llvm.fshr.i32(i32, i32, i32)
declare i64 @llvm.umin.i64(i64, i64)
declare i64 @llvm.umax.i64(i64, i64)
declare i64 @llvm.hivm.LD.DEV.u8.GM(ptr addrspace(1), i64)
declare i64 @llvm.hivm.LD.DEV.u64.GM(ptr addrspace(1), i64)
declare void @llvm.hivm.ST.DEV.u8(i64, ptr addrspace(1), i64)
declare void @llvm.hivm.ST.DEV.u32(i64, ptr addrspace(1), i64)
declare void @llvm.hivm.ST.DEV.u64(i64, ptr addrspace(1), i64)
declare void @llvm.hivm.PRELOAD.V300(ptr addrspace(1), i64)
declare void @llvm.hivm.BARRIER(i64)

attributes #0 = { "target-cpu"="dav-c310-vec" }
"""


def extract_text_words(elf_path: Path) -> list[int]:
    data = elf_path.read_bytes()
    e_shoff = struct.unpack_from("<Q", data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    str_off = struct.unpack_from("<Q", data, e_shoff + e_shstrndx * e_shentsize + 24)[0]
    for i in range(e_shnum):
        hdr = e_shoff + i * e_shentsize
        sh_name = struct.unpack_from("<I", data, hdr)[0]
        end = data.index(b"\x00", str_off + sh_name)
        name = data[str_off + sh_name : end].decode("ascii", errors="ignore")
        if name == ".text":
            sh_offset, sh_size = struct.unpack_from("<QQ", data, hdr + 24)
            return list(struct.unpack(f"<{sh_size // 4}I", data[sh_offset : sh_offset + sh_size]))
    raise AssertionError(".text section not found in ELF")


def main() -> None:
    compiler = Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as td:
        ll = Path(td) / "probe.ll"
        elf = Path(td) / "probe.elf"
        ll.write_text(IR, encoding="utf-8")
        subprocess.run([str(compiler), "-O2", str(ll), "-o", str(elf)], check=True)
        words = extract_text_words(elf)
        assert len(words) > 0, "empty .text section"

        conv_s322f32 = 0
        cmp_u64 = 0
        ld_dev_u8 = 0
        ld_dev_u64 = 0
        st_dev_u8 = 0
        st_dev_u32 = 0
        st_dev_u64 = 0
        preload = 0
        insert_op = 0
        for w in words:
            if (w & 0xFE000000) == 0x1A000000:
                bty = (w >> 22) & 0x3
                if bty == 0:
                    ld_dev_u8 += 1
                elif bty == 3:
                    ld_dev_u64 += 1
            if (w & 0xFF000000) == 0x18000000:
                bty = (w >> 22) & 0x3
                if bty == 0:
                    st_dev_u8 += 1
                elif bty == 2:
                    st_dev_u32 += 1
                elif bty == 3:
                    st_dev_u64 += 1
            if (w & 0xFFFE007F) == 0x40280000:
                preload += 1
            if (w & 0xFF000E00) == 0x02000C00:
                insert_op += 1
            # Verify no illegal MIN/MAX with type=1 (bits[23:22]==1)
            if (w & 0xFF00007F) in (0x00000007, 0x00000008):
                ty = (w >> 22) & 0x3
                assert ty != 1, f"illegal u64 MIN/MAX word 0x{w:08x}"
            # Verify no illegal CMP cond >= 6
            if (w & 0xFF3E000F) == 0x0000000E:
                cond = (w >> 4) & 0x7
                assert cond <= 5, f"illegal CMP cond={cond} word 0x{w:08x}"
                if ((w >> 22) & 0x3) == 1:
                    cmp_u64 += 1
            # Verify no illegal SHRI/SHR type >= 2
            if (w & 0xFF01FFC0) == 0x02000280 or (w & 0xFF000FFF) == 0x020002C0:
                ty = (w >> 22) & 0x3
                assert ty in (0, 1), f"illegal SHR/SHRI type={ty} word 0x{w:08x}"
            # Verify no illegal SHLI/SHL btype != 3
            if (w & 0xFF01FFC0) == 0x02000200 or (w & 0xFF000FFF) == 0x02000240:
                bty = (w >> 22) & 0x3
                assert bty == 3, f"illegal SHL/SHLI btype={bty} word 0x{w:08x}"
            # Count CONV.s322f32 (conversion == 5)
            if (w & 0xFFC00FE0) == 0x02000580:
                conv = w & 0x1F
                if conv == 5:
                    conv_s322f32 += 1

        assert conv_s322f32 >= 2, f"expected >=2 CONV.s322f32 for uitofp i32->f32, got {conv_s322f32}"
        assert cmp_u64 >= 2, f"expected >=2 u64 CMP for umin/umax.i64, got {cmp_u64}"
        assert ld_dev_u8 >= 1 and ld_dev_u64 >= 1, f"missing LD_DEV u8/u64: {ld_dev_u8}, {ld_dev_u64}"
        assert st_dev_u8 >= 1 and st_dev_u32 >= 1 and st_dev_u64 >= 1, (
            f"missing ST_DEV u8/u32/u64: {st_dev_u8}, {st_dev_u32}, {st_dev_u64}"
        )
        assert preload >= 1, f"missing PRELOAD instruction: {preload}"
        assert insert_op >= 1, f"missing INSERT instruction: {insert_op}"


if __name__ == "__main__":
    main()
