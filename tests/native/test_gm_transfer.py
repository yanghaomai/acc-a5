"""Check aligned word reconstruction, raw BF16 transfers and padding."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def compile_ir(body, level, reject=False):
    ir = '''target triple = "hiipu64-hisilicon-cce"
define void @probe(ptr addrspace(1) %p, i64 %index) #0 {
''' + body + '''
  ret void
}
declare void @llvm.hivm.SET.MOV.PAD.VAL(i64)
declare void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.bf16.DV(ptr addrspace(6),ptr addrspace(1),i64,i64)
declare void @llvm.lifetime.start.p0(ptr nocapture)
declare void @llvm.lifetime.end.p0(ptr nocapture)
declare i64 @llvm.hivm.LD.DEV.u16.GM(ptr addrspace(1),i64)
attributes #0 = { "target-cpu"="dav-c310" "vec-only-kernel" }
'''
    with tempfile.TemporaryDirectory() as tmp:
        src, elf = Path(tmp)/'probe.ll', Path(tmp)/'probe.elf'
        src.write_text(ir)
        proc = subprocess.run([sys.argv[1],level,src,'-o',elf], capture_output=True)
        if reject:
            assert proc.returncode==1 and b'acc-a5-native:' in proc.stderr, proc.stderr
            return
        assert proc.returncode==0, proc.stderr
        data = elf.read_bytes()
        table, = struct.unpack_from('<Q',data,40)
        start,length = struct.unpack_from('<QQ',data,table+64+24)
        return struct.unpack_from('<'+'I'*(length//4),data,start)


def check(level):
    load = '''  %a = getelementptr i64, ptr addrspace(1) %p, i64 %index
  %w = load i64, ptr addrspace(1) %a, align 4
  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 %w)'''
    words = compile_ir(load,level)
    codes = [word & 0xffc0007f for word in words]
    assert codes.count(0x01800000)==2 and 0x01c00000 not in codes
    assert any(w & 0xffc1ffff==0x02c00220 for w in words)  # SHLI 32
    assert sum(w & 0xffc0007f==0x01c00000 for w in
               compile_ir(load.replace('align 4','align 8'),level))==1
    compile_ir(load.replace('align 4','align 2'),level,True)
    compile_ir(load.replace('load i64','load volatile i64'),level,True)
    compile_ir(load.replace('load i64','load atomic i64').replace('%a, align','%a monotonic, align'),level,True)

    device = '''  %w = call i64 @llvm.hivm.LD.DEV.u16.GM(ptr addrspace(1) %p, i64 0)
  %x = trunc i64 %w to i16
  store i16 %x, ptr addrspace(6) null, align 2'''
    assert any(w & 0xffc00fff==0x1a400000 for w in compile_ir(device,level))
    compile_ir(device.replace('i64 0)','i64 2)'),level,True)
    compile_ir(device+'\n  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 %w)',level,True)

    copy = '''  %w = load bfloat, ptr addrspace(1) %p, align 2
  store bfloat %w, ptr addrspace(6) null, align 2'''
    assert compile_ir(copy,level)==compile_ir(copy.replace('bfloat','i16'),level)
    compile_ir(copy.replace('align 2','align 1'),level,True)
    compile_ir(copy.replace('store bfloat','store volatile bfloat'),level,True)

    dma = '  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.bf16.DV(ptr addrspace(6) null,ptr addrspace(1) %p,i64 1073741840,i64 32)'
    pad = '''  %slot = alloca bfloat, align 8
  call void @llvm.lifetime.start.p0(ptr %slot)
  store bfloat 0xRFF80, ptr %slot, align 8
  %bits = load i64, ptr %slot, align 8
  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 %bits)
''' + dma + '''
  call void @llvm.lifetime.end.p0(ptr %slot)'''
    explicit = '  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 65408)\n'+dma
    assert compile_ir(pad,level)==compile_ir(explicit,level)
    compile_ir(pad.replace(dma,''),level,True)
    compile_ir(pad.replace('load i64','load volatile i64'),level,True)


if __name__=='__main__':
    for mode in ('-O0','-O2'):
        check(mode)
