"""Check signed VF displacement selection and effective UB ranges."""
from pathlib import Path
import subprocess
import sys
import tempfile


def module(base, gep, load, store, reload=False):
    later = """  %again = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %base, i32 0, i32 0, i32 0)
""" if reload else ''
    return f"""target triple = "hiipu64-hisilicon-cce"
define void @probe() #0 {{
  call ptc_simdvf void @vf(ptr addrspace(6) inttoptr (i64 {base} to ptr addrspace(6)))
  ret void
}}
define internal ptc_simdvf void @vf(ptr addrspace(6) %base) {{
  %ptr = getelementptr i32, ptr addrspace(6) %base, i64 {gep}
  %value = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %ptr, i32 {load}, i32 0, i32 0)
  %p = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %value, ptr addrspace(6) %base, i32 {store}, i32 2, i32 0, <256 x i1> %p)
{later}  ret void
}}
declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)
declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
attributes #0 = {{ "target-cpu"="dav-c310" "vec-only-kernel" }}
"""


with tempfile.TemporaryDirectory() as tmp:
    src, out = Path(tmp)/'offset.ll', Path(tmp)/'offset.elf'
    def compile_case(ir, error=None):
        src.write_text(ir)
        out.unlink(missing_ok=True)
        run = subprocess.run([sys.argv[1], level, src, '-o', out], capture_output=True)
        if error:
            assert run.returncode == 1 and error in run.stderr and not out.exists(), run
        else:
            assert run.returncode == 0, run.stderr
            return out.read_bytes()

    for level in ('-O0','-O2'):
        # 04 llvm-objdump: VLDI #-128, VSTI #127. GEP is in elements.
        for gep, offset in [(0,-4096),(-8,-4064),(-1024,0),(8,-4128)]:
            elf = compile_case(module(4096,gep,offset,4064))
            for word in (0x000c0018,0x400bf90a):
                assert word.to_bytes(4,'little') in elf, hex(word)
        for load, store in [(-4128,4096),(-16384,-8192),(8192,12288)]:
            elf = compile_case(module(16384,0,load,store))
            for word in (0x00081010,0x40081909):
                assert word.to_bytes(4,'little') in elf, hex(word)
        # The register containing the load displacement already holds
        # the store address, so a second offset slot is unnecessary.
        elf = compile_case(module(4096,0,8192,4096))
        assert bytes.fromhex('0a011040') in elf
        compile_case(module(4096,0,249600,249600))
        for bad in (-4128,-2147483648,249632,2147483616):
            compile_case(module(4096,0,bad,0), b'access exceeds UB')
            compile_case(module(4096,0,0,bad), b'access exceeds UB')
        compile_case(module(4096,-1,-4096,0), b'invalid UB displacement')
        compile_case(module(4096,0,-32,16), b'invalid UB displacement')
        for store in (-224,224):
            compile_case(module(4096,0,-4096,store,True), b'unordered overlap after store')
        for store in (-256,256):
            compile_case(module(4096,0,-4096,store,True))

        # A GEP in units of pairs of words preserves the same byte address.
        def pairs(index):
            return module(4096,index,0,0).replace('getelementptr i32', 'getelementptr i64')
        assert compile_case(pairs(64)) == compile_case(module(4096,128,0,0))
        compile_case(pairs(31200))
        compile_case(pairs(31204), b'access exceeds UB')
        compile_case(pairs(-516), b'access exceeds UB')
        compile_case(pairs(1), b'invalid UB displacement')
        compile_case(pairs(2**62), b'GEP out of range')

    # Thirty-two sparse accesses need more than twenty independent 4 KiB
    # base addresses. Pair adjacent pages using negative and positive offsets.
    level = '-O2'
    sparse = module(0,0,0,0)
    begin = sparse.index('  %value =')
    end = sparse.index('  ret void',begin)
    block = sparse[begin:end]
    def at(offset):
        return block.replace('%value',f'%value{offset}').replace('%p =',f'%mask{offset} =').replace(
            'i1> %p)',f'i1> %mask{offset})').replace('%ptr, i32 0,',f'%ptr, i32 {offset},').replace(
            '%base, i32 0,',f'%base, i32 {offset},')
    program = sparse[:begin]+''.join(at(4096*i+256) for i in range(32))+sparse[end:]
    compile_case(program)
    compile_case(program.replace('i32 127232,', 'i32 253952,'), b'access exceeds UB')

    # A first reload requires the same fence on both paths. The second
    # aliases the store on only one path, so the optimized bodies diverge.
    # Retry both selections without forwarding and retain the original ABI.
    selected = """target triple = "hiipu64-hisilicon-cce"
define void @selected(i32 %k) #0 {
  %cond = icmp eq i32 %k, 0
  %src = select i1 %cond, ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 2048 to ptr addrspace(6))
  call ptc_simdvf void @vf(ptr addrspace(6) null, ptr addrspace(6) %src)
  ret void
}
define internal ptc_simdvf void @vf(ptr addrspace(6) %base, ptr addrspace(6) %src) {
  %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %base, i32 0, i32 0, i32 0)
  %p = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %v, ptr addrspace(6) %base, i32 256, i32 2, i32 0, <256 x i1> %p)
  %first = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %base, i32 256, i32 0, i32 0)
  %again = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %src, i32 0, i32 0, i32 0)
  %sum = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %again, <64 x float> %first, <256 x i1> %p)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %sum, ptr addrspace(6) %base, i32 512, i32 2, i32 0, <256 x i1> %p)
  ret void
}
declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)
declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
attributes #0 = { "target-cpu"="dav-c310" "vec-only-kernel" }
"""
    original = compile_case(selected)
    subprocess.run([sys.argv[1], '-O2', '--forward-vf-reloads', src, '-o', out], check=True)
    assert out.read_bytes() == original
    rejected = subprocess.run([sys.argv[1], '-O0', '--forward-vf-reloads', src, '-o', out],
                              capture_output=True)
    assert rejected.returncode and b'requires O2' in rejected.stderr
