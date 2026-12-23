"""Check that nested Cube loops carry the actual bank across skipped trips."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from test_cube import with_state


def nested():
    ir = with_state().replace('%out) #0 {', '%out, i32 %rows, i32 %k) #0 {')
    ir = ir.replace('  %old =', '''  call void @llvm.hivm.SET.FLAG.IMM(i64 2, i64 3, i64 0)
  call void @llvm.hivm.SET.FLAG.IMM(i64 2, i64 3, i64 1)
  br label %outer
outer:
  %row = phi i32 [0, %work], [%r, %latch]
  %more = icmp slt i32 %row, %rows
  br i1 %more, label %init, label %done
init:
  %slot2 = alloca i32
  store i32 0, ptr %slot2
  br label %inner
inner:
  %step = load i32, ptr %slot2
  %run = icmp slt i32 %step, %k
  br i1 %run, label %dot, label %latch
dot:
  %old =''')
    ir = ir.replace('  call void @llvm.hivm.SET.FLAG.IMM(i64 2, i64 3, i64 0)\n  call void @llvm.hivm.WAIT.FLAG.REG',
                    '  call void @llvm.hivm.WAIT.FLAG.REG')
    return ir.replace('  call void @llvm.hivm.WAIT.FLAG.REG(i64 2, i64 3, i64 0)', '''  %n = add i32 %step, 1
  store i32 %n, ptr %slot2
  br label %inner
latch:
  %r = add i32 %row, 1
  br label %outer
done:
  call void @llvm.hivm.WAIT.FLAG.REG(i64 2, i64 3, i64 0)
  call void @llvm.hivm.WAIT.FLAG.REG(i64 2, i64 3, i64 1)''')


def check(compiler):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src, normalized = root/'nested.ll', root/'ssa.ll'
        src.write_text(nested())
        subprocess.run([compiler, '--emit-cube-ir', src, '-o', normalized], check=True)
        text = normalized.read_text()
        assert 'pingPongId' not in text and 'alloca' not in text
        assert re.search(r'%bank\.\d+ = phi i32 .*\[ 1,', text)
        assert re.search(r'%bank\.\d+ = phi i32 .*%dot', text)
        for op in ('SET','WAIT'):
            assert f'@llvm.hivm.{op}.FLAG.REG(i64 2, i64 3, i64 %bank.bit)' in text
        for space in (3,4):
            assert f'ptr addrspace({space}) null, ptr addrspace({space}) inttoptr (i64 32768' in text
        for level in ('-O0','-O2'):
            a, b = root/'direct.o', root/'normalized.o'
            subprocess.run([compiler, level, src, '-o', a], check=True)
            subprocess.run([compiler, level, normalized, '-o', b], check=True)
            assert a.read_bytes()==b.read_bytes()
        # The tail variant duplicates both MAD and the corresponding
        # release on two mutually exclusive successors, never in sequence.
        ir = nested()
        mad = next(line for line in ir.splitlines() if 'call void @llvm.hivm.MAD.' in line)
        release = '  call void @llvm.hivm.SET.FLAG.REG(i64 2, i64 3, i64 %id)'
        pair = mad+'\n'+release
        tail = ir.replace(mad, f"""  br i1 %run, label %yes, label %no
yes:
{pair}
  br label %join
no:
{pair}
  br label %join
join:""").replace(release+'\n  %n', '  %n')
        src.write_text(tail)
        subprocess.run([compiler,'--emit-cube-ir',src,'-o',normalized],check=True)
        assert normalized.read_text().count('call void @llvm.hivm.MAD.')==2
        src.write_text(tail.replace('br label %join', 'br label %no',1))
        result = subprocess.run([compiler,'--emit-cube-ir',src,'-o',normalized],capture_output=True)
        assert result.returncode and b'unsupported Cube template state' in result.stderr
        choices = ir.replace('  br i1 %run,', """  %positive = icmp sgt i32 %k, 0
  %condition = select i1 %positive, i1 %run, i1 false
  br i1 %condition,""").replace('  %old =',"""  %p = zext i32 %row to i64
  %low = and i64 %p, 1
  %base = shl i64 %low, 17
  %accum = inttoptr i64 %base to ptr addrspace(5)
  %alt = icmp eq i64 %low, 0
  %offset1 = select i1 %alt, i64 0, i64 65536
  %l1 = inttoptr i64 %offset1 to ptr addrspace(2)
  %old =""").replace('addrspace(5) null','addrspace(5) %accum').replace(
            'ptr addrspace(2) null','ptr addrspace(2) %l1')
        src.write_text(choices)
        subprocess.run([compiler,'--emit-cube-ir',src,'-o',normalized],check=True)
        text = normalized.read_text()
        assert 'ptr addrspace(5) inttoptr (i64 131072' in text
        assert 'ptr addrspace(2) inttoptr (i64 65536' in text
        assert 'i1 true, i1' in text and 'label %latch, label %dot' in text
        for old,new in [('shl i32 %next, 15','shl i32 %next, 14'),
                        ('1, %old','2, %old'),('load i32, ptr @_ZZ','load volatile i32, ptr @_ZZ'),
                        ('%n = add i32 %step, 1','%n = add i32 %step, %next'),
                        ('SET.FLAG.REG(i64 2, i64 3, i64 %id','WAIT.FLAG.REG(i64 2, i64 3, i64 %id')]:
            assert old in nested()
            src.write_text(nested().replace(old,new))
            result = subprocess.run([compiler,'--emit-cube-ir',src,'-o',normalized],capture_output=True)
            assert result.returncode and b'unsupported Cube template state' in result.stderr, result.stderr


if __name__=='__main__':
    check(sys.argv[1])
