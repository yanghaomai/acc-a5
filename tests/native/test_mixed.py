"""Verify paired LLVM entry checks and the zero-trip optimization without CANN."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HEADER = '''target triple = "hiipu64-hisilicon-cce"
define void @mat_mix_CORE(ptr addrspace(1) %out, i32 %k) "target-cpu"="dav-c310" {
entry:
'''
CUBE = HEADER.replace('CORE','aic') + '  ret void\n}\n'
VECTOR = HEADER.replace('CORE','aiv') + '''  %id = call i64 @llvm.hivm.GET.SUBBLOCKID()
  br label %head
head:
  %iv = phi i32 [0, %entry], [%next, %body]
  %count = phi i32 [0, %entry], [%inc, %body]
  %lt = icmp slt i32 %iv, %k
  br i1 %lt, label %body, label %exit
body:
  %next = add nsw i32 %iv, 32
  %inc = add i32 %count, 1
  br label %head
exit:
  %empty = icmp eq i32 %count, 0
  br i1 %empty, label %write, label %done
write:
  call void @llvm.hivm.SET.CTRL(i64 %id)
  br label %done
done:
  ret void
}
declare i64 @llvm.hivm.GET.SUBBLOCKID()
declare void @llvm.hivm.SET.CTRL(i64)
'''


def check_pair(compiler):
    with tempfile.TemporaryDirectory() as tmp:
        a, b, output = [Path(tmp)/x for x in ('a.ll','b.ll','out.elf')]

        def run(cube=CUBE, vector=VECTOR, options=('-O2',), error=None):
            a.write_text(cube)
            b.write_text(vector)
            output.unlink(missing_ok=True)
            proc = subprocess.run([compiler,*options,'--mixed',a,b,'-o',output],
                                  capture_output=True,text=True)
            if error:
                assert proc.returncode and error in proc.stderr and not output.exists(), proc.stderr
                return
            assert proc.returncode == 0, proc.stderr
            return output.read_bytes()

        counter = CUBE.replace('  ret void', """  store volatile i32 0, ptr addrspace(11) null, align 4
  %v = load i32, ptr addrspace(11) null, align 4
  store volatile i32 %v, ptr addrspace(11) inttoptr (i64 1060 to ptr addrspace(11)), align 4
  ret void""")
        def counter_code(image):
            table, = struct.unpack_from('<Q',image,40)
            offset, size = struct.unpack_from('<QQ',image,table+64+24)
            code = [w for w, in struct.iter_unpack('<I',image[offset:offset+size])]
            reads = [i for i,w in enumerate(code) if w & 0xffc1ffff == 0x02803880]
            # Filter frame loads from X0. Record the effective address
            # register and byte displacement of the actual volatile IO.
            accesses = [('load' if w & 0x10000000 else 'store', w>>12 & 31, w & 4095)
                        for w in code if w & 0xffc00000 in (0x03800000,0x1c800000) and w>>12 & 31]
            return reads, accesses

        reads, ops = counter_code(run(cube=counter))
        assert len(reads)==1 and len(ops)==3, (reads,ops)
        base = ops[0][1]
        assert ops==[('store',base,0),('load',base,0),('store',base,1060)]
        assert len(counter_code(run(cube=counter, options=('-O0',)))[0])==3
        # Rebuild the base at the join, as it cannot rely on either arm.
        fork = counter.replace('  %v = load', """  %cmp = icmp eq i32 %k, 0
  br i1 %cmp, label %left, label %join
left:
  store volatile i32 1, ptr addrspace(11) null, align 4
  br label %join
join:
  %v = load""")
        reads, ops = counter_code(run(cube=fork))
        assert len(reads)==3 and len(ops)==4, (reads,ops)
        dynamic = HEADER.replace('CORE','aiv') + """  %id = call i64 @llvm.hivm.GET.SUBBLOCKID()
  %bank = shl i64 %id, 10
  %slot = or i64 %bank, 8
  %p = inttoptr i64 %slot to ptr addrspace(11)
  store volatile i32 0, ptr addrspace(11) null, align 4
  store volatile i32 1, ptr addrspace(11) %p, align 4
  store volatile i32 2, ptr addrspace(11) inttoptr (i64 1024 to ptr addrspace(11)), align 4
  ret void
}
declare i64 @llvm.hivm.GET.SUBBLOCKID()
"""
        reads, ops = counter_code(run(vector=dynamic))
        assert len(reads)==1 and len(ops)==3, (reads,ops)
        assert ops[0][1]==ops[2][1]!=ops[1][1] and [o[2] for o in ops]==[0,0,1024]
        run(vector=dynamic.replace('%bank, 8','%bank, 40'), error='unproven mixed counter address')
        # Keep the bank and mask literals live across 24 volatile GM
        # loads. An extra live base exceeds the current register budget.
        # Selection must succeed even if it needs to rebuild that base.
        pressure = [HEADER.replace('CORE','aiv'), 'store volatile i32 0, ptr addrspace(11) null, align 4']
        for i in range(24):
            pressure.append(f'%w{i} = load volatile i32, ptr addrspace(1) %out, align 4')
        for i in range(24):
            pressure.extend([f'%v{i} = zext i32 %w{i} to i64',
                             f'call void @llvm.hivm.SET.MOV.PAD.VAL(i64 %v{i})'])
        pressure.extend(['call void @llvm.hivm.SET.MOV.PAD.VAL(i64 262144)',
                         'call void @llvm.hivm.SET.MOV.PAD.VAL(i64 4)',
                         'store volatile i32 1, ptr addrspace(11) null, align 4',
                         'ret void', '}', 'declare void @llvm.hivm.SET.MOV.PAD.VAL(i64)'])
        reads, ops = counter_code(run(vector='\n'.join(pressure)))
        assert 1<=len(reads)<=2 and [x[0] for x in ops]==['store','store'], (reads,ops)
        for off in (2, 40, 1064, 2048):
            run(cube=counter.replace('1060', str(off)), error='invalid mixed counter offset')
        run(cube=counter.replace('align 4', 'align 1'), error='invalid mixed counter store')
        optimized = run()
        for flags in [('--reuse-frame-loads',), ('--prefetch-frame-loads',),
                      ('--reuse-frame-loads', '--prefetch-frame-loads')]:
            assert run(options=('-O2', *flags)) == optimized
            run(options=('-O0', *flags), error='requires O2 binary output')
            reads, ops = counter_code(run(vector='\n'.join(pressure), options=('-O2', *flags)))
            assert 1 <= len(reads) <= 2 and [x[0] for x in ops] == ['store', 'store']
        forward = '--forward-rebuilt-scalars'
        assert run(options=('-O2', forward)) == optimized
        run(options=('-O0', forward), error='requires O2 binary output')
        reads, ops = counter_code(run(vector='\n'.join(pressure), options=('-O2', forward)))
        assert 1 <= len(reads) <= 2 and [x[0] for x in ops] == ['store', 'store']
        assert b'mat_mix_aic\0' in optimized and b'mat_mix_aiv\0' in optimized
        assert optimized != run(options=('-O0',))
        assert optimized != run(vector=VECTOR.replace('add nsw','add'))
        run(vector=VECTOR.replace('mat_mix','other_mix'), error='names or parameter')
        run(cube=CUBE.replace('i32 %k','float %k'), error='names or parameter')
        run(cube=CUBE.replace('"target-cpu"', '"cube-only-kernel" "target-cpu"'), error='single-core')
        run(VECTOR, CUBE, error='expected paired')
        for opts in [('-c',),('--emit-cube-ir',),('--cube-grid-x','1')]:
            run(options=opts,error='mixed EXEC')


if __name__ == '__main__':
    check_pair(sys.argv[1])
