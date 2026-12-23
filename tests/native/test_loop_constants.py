"""Inspect generated scalar code, independent of the A5 scheduler."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

IR = """target triple = "hiipu64-hisilicon-cce"
define void @loop(ptr addrspace(1) %p, i32 %n) #0 {
entry:
  %x = load i32, ptr addrspace(1) %p, align 4
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi i32 [ %x, %entry ], [ %next, %loop ]
  %next = add i32 %acc, 305419896
  %inc = add i32 %i, 1
  %again = icmp slt i32 %inc, %n
  br i1 %again, label %loop, label %exit
exit:
  %out = zext i32 %next to i64
  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 %out)
  ret void
}
declare void @llvm.hivm.SET.MOV.PAD.VAL(i64)
attributes #0 = { "target-cpu"="dav-c310" "vec-only-kernel" }
"""


def check(compiler):
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp)/'test.ll',Path(tmp)/'out.elf'
        src.write_text(IR)
        for level in ('-O0','-O2'):
            subprocess.run([compiler,level,src,'-o',out],check=True)
            elf = out.read_bytes()
            shoff, = struct.unpack_from('<Q',elf,40)
            start,size = struct.unpack_from('<QQ',elf,shoff+64+24)
            code = struct.unpack_from('<'+'I'*(size//4),elf,start)
            # LD.b32, MOVK #0x1234 at position 1, signed word backedge.
            assert any(w & 0xffc0007f == 0x01800000 for w in code)
            const, = [i for i,w in enumerate(code) if w & 0xffc1ffff==0x07411234]
            target, = [i+(w & 65535)-65536 for i,w in enumerate(code)
                       if w>>16 in (0x4000,0x4020) and w&32768]
            assert (const < target) == (level=='-O2'), (level,const,target)
        # The score and token pair uses one aligned 64-bit GM transfer each way.
        pair = IR.replace('  %x =', """  %pair = load i64, ptr addrspace(1) %p, align 8
  store i64 %pair, ptr addrspace(1) %p, align 8
  %x =""")
        src.write_text(pair)
        subprocess.run([compiler,'-O2',src,'-o',out],check=True)
        elf = out.read_bytes()
        shoff, = struct.unpack_from('<Q',elf,40)
        start,size = struct.unpack_from('<QQ',elf,shoff+64+24)
        code = struct.unpack_from('<'+'I'*(size//4),elf,start)
        assert {0x01c00000,0x01c00020} <= {w & 0xffc0007f for w in code}
        for op in ('load','store'):
            src.write_text('\n'.join(line.replace('align 8','align 4') if op in line
                                     else line for line in pair.splitlines()))
            r = subprocess.run([compiler,'-O2',src,'-o',out],capture_output=True)
            assert r.returncode==1 and ('unaligned GM '+op).encode() in r.stderr
        src.write_text(IR.replace('align 4','align 1'))
        r = subprocess.run([compiler,'-O2',src,'-o',out],capture_output=True)
        assert r.returncode==1 and b'unaligned GM load' in r.stderr


if __name__=='__main__':
    check(sys.argv[1])
