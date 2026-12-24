"""Verify Ascend C --mixed pairing, stack metadata, dynamic L1/UB offsets, and scalar FP casts."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

AIC_IR = '''target triple = "hiipu64-hisilicon-cce"

define dso_local void @my_ascendc_mix(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %n, float %scale) "target-cpu"="dav-c310-cube" {
entry:
  %slot = alloca [16 x i64], align 8
  %idx = zext i32 %n to i64
  %idxm = and i64 %idx, 15
  %p = getelementptr inbounds [16 x i64], ptr %slot, i64 0, i64 %idxm
  store i64 %idx, ptr %p, align 8
  %v = load i64, ptr %p, align 8
  store i64 %v, ptr addrspace(1) %out, align 8
  ret void
}
'''

AIV_IR = '''target triple = "hiipu64-hisilicon-cce"

declare i64 @llvm.hivm.GET.SUBBLOCKID()
declare void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f32.DV(ptr addrspace(6), ptr addrspace(1), i64, i64)
declare void @llvm.hivm.MOV.UB.TO.L1.v310(ptr addrspace(2), ptr addrspace(6), i64)

define dso_local void @my_ascendc_mix(ptr addrspace(1) %in, ptr addrspace(1) %out, i32 %n, float %scale) "target-cpu"="dav-c310-vec" {
entry:
  ; Dynamic UB pointer table in stack alloca (tests ubOperand with LoadInst)
  %bufs = alloca [2 x ptr addrspace(6)], align 8
  %b0 = getelementptr inbounds [2 x ptr addrspace(6)], ptr %bufs, i64 0, i64 0
  %b1 = getelementptr inbounds [2 x ptr addrspace(6)], ptr %bufs, i64 0, i64 1
  store ptr addrspace(6) inttoptr (i64 4096 to ptr addrspace(6)), ptr %b0, align 8
  store ptr addrspace(6) inttoptr (i64 8192 to ptr addrspace(6)), ptr %b1, align 8
  %sub = call i64 @llvm.hivm.GET.SUBBLOCKID()
  %idx = and i64 %sub, 1
  %slot = getelementptr inbounds [2 x ptr addrspace(6)], ptr %bufs, i64 0, i64 %idx
  %ub_dyn = load ptr addrspace(6), ptr %slot, align 8

  ; Dynamic UB PHI in --mixed Ascend C mode
  %cmp = icmp eq i32 %n, 0
  br i1 %cmp, label %left, label %right
left:
  br label %join
right:
  %ub_off = getelementptr inbounds i8, ptr addrspace(6) %ub_dyn, i64 256
  br label %join
join:
  %ub_phi = phi ptr addrspace(6) [ %ub_dyn, %left ], [ %ub_off, %right ]
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f32.DV(ptr addrspace(6) %ub_phi, ptr addrspace(1) %in, i64 16777232, i64 0)

  ; General dynamic L1 GEP + MOV.UB.TO.L1.v310 in AIV Ascend C mode
  %l1_off = mul i64 %idx, 4096
  %l1_base = getelementptr inbounds i8, ptr addrspace(2) inttoptr (i64 98304 to ptr addrspace(2)), i64 %l1_off
  %l1_dst = getelementptr inbounds i8, ptr addrspace(2) %l1_base, i64 512
  call void @llvm.hivm.MOV.UB.TO.L1.v310(ptr addrspace(2) %l1_dst, ptr addrspace(6) %ub_phi, i64 67108880)

  ; Scalar FP casts: fptoui float -> i32/i16/i8, fptosi float -> i16, sitofp i16 -> float
  %u32 = fptoui float %scale to i32
  %u16 = fptoui float %scale to i16
  %u8 = fptoui float %scale to i8
  %s16 = fptosi float %scale to i16
  %fback = sitofp i16 %s16 to float
  %fbits = bitcast float %fback to i32
  %z16 = zext i16 %u16 to i32
  %z8 = zext i8 %u8 to i32
  %acc0 = add i32 %u32, %z16
  %acc1 = add i32 %acc0, %z8
  %acc2 = add i32 %acc1, %fbits
  store i32 %acc2, ptr addrspace(1) %out, align 4
  ret void
}
'''


def parse_elf_symbols_and_sections(data: bytes):
    assert data[:4] == b'\x7fELF', 'not an ELF image'
    e_shoff, = struct.unpack_from('<Q', data, 40)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from('<HHH', data, 58)
    sections = []
    for i in range(e_shnum):
        sh_name, sh_type, _, _, sh_off, sh_size, sh_link = struct.unpack_from(
            '<IIQQQQI', data, e_shoff + i * e_shentsize)
        sections.append((sh_name, sh_type, sh_off, sh_size, sh_link))
    shstr_off = sections[e_shstrndx][2]

    def read_cstr(base: int, off: int) -> str:
        end = data.index(b'\x00', base + off)
        return data[base + off:end].decode('utf-8')

    sec_names = {read_cstr(shstr_off, s[0]) for s in sections}
    sym_names = set()
    for _, sh_type, sh_off, sh_size, sh_link in sections:
        if sh_type == 2:  # SHT_SYMTAB
            str_off = sections[sh_link][2]
            for pos in range(sh_off, sh_off + sh_size, 24):
                st_name, = struct.unpack_from('<I', data, pos)
                sym_names.add(read_cstr(str_off, st_name))
    return sec_names, sym_names


def main(compiler: str):
    with tempfile.TemporaryDirectory() as tmp:
        aic = Path(tmp) / 'aic.ll'
        aiv = Path(tmp) / 'aiv.ll'
        out = Path(tmp) / 'mix.elf'
        aic.write_text(AIC_IR)
        aiv.write_text(AIV_IR)
        for opt in ('-O0', '-O2'):
            out.unlink(missing_ok=True)
            proc = subprocess.run(
                [compiler, opt, '--mixed', str(aic), str(aiv), '--kernel', 'my_ascendc_mix', '-o', str(out)],
                capture_output=True, text=True)
            assert proc.returncode == 0, f'mixed {opt} failed: {proc.stderr}'
            sec_names, sym_names = parse_elf_symbols_and_sections(out.read_bytes())
            assert '.ascend.meta.my_ascendc_mix_mix_aic' in sec_names, sec_names
            assert '.ascend.meta.my_ascendc_mix_mix_aiv' in sec_names, sec_names
            assert 'my_ascendc_mix_mix_aic' in sym_names, sym_names
            assert 'my_ascendc_mix_mix_aiv' in sym_names, sym_names
            assert '__CCE_KernelArgSize' in sec_names, sec_names
            assert '__CCE_KernelMetaData' in sec_names, sec_names


if __name__ == '__main__':
    main(sys.argv[1])
