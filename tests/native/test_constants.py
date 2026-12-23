"""Check PC-relative read-only tables against ELF bytes in both output modes."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

IR = """target triple = "hiipu64-hisilicon-cce"
@data = private addrspace(1) constant [8 x i32] [i32 0,i32 1,i32 2,i32 3,i32 4,i32 5,i32 -1,i32 7], align 32
define void @table() #0 {
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.s32.DV(ptr addrspace(6) null, ptr addrspace(1) @data, i64 288230377225453584, i64 35184372088864)
  call void @llvm.hivm.BARRIER(i64 6)
  ret void
}
declare void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.s32.DV(ptr addrspace(6), ptr addrspace(1), i64, i64)
declare void @llvm.hivm.BARRIER(i64)
attributes #0 = { "target-cpu"="dav-c310" "vec-only-kernel" }
"""


def check(compiler):
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp)/'input.ll', Path(tmp)/'out.elf'
        src.write_text(IR)
        for level in ('-O0','-O2'):
            for flags in ([],['-c']):
                subprocess.run([compiler,level,*flags,src,'-o',out],check=True)
                elf = out.read_bytes()
                shoff, = struct.unpack_from('<Q',elf,40)
                base, size = struct.unpack_from('<QQ',elf,shoff+64+24)
                text = elf[base:base+size]
                table = text.index(struct.pack('<8i',0,1,2,3,4,5,-1,7))
                assert table%32 == 0
                pcs = []
                for pc in range(0,table-4,4):
                    mov, add = struct.unpack_from('<II',text,pc)
                    if (mov & ~(31<<17)) == 0x02000880:
                        r = mov>>17 & 31
                        assert add == 0x08000000 | r<<17 | r<<12 | (table-pc)
                        pcs.append(pc)
                assert len(pcs) == 1
        for bad in [IR.replace('private','external').replace('external ',''),
                    IR.replace('constant','global'), IR.replace('35184372088864','0'),
                    IR.replace('align 32','align 64')]:
            src.write_text(bad)
            result = subprocess.run([compiler,'-O2',src,'-o',out],capture_output=True)
            assert result.returncode==1 and b'constant' in result.stderr, result.stderr


if __name__=='__main__':
    check(sys.argv[1])
