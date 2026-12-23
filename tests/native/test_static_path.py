"""A fixed UB loop must match its straight-line equivalent, including stores."""
from pathlib import Path
import subprocess
import sys
import tempfile

HEAD = '''target triple = "hiipu64-hisilicon-cce"
define void @walk(i32 %arg) #0 {
entry:
'''
TAIL = '''  ret void
}
define internal simt_entry void @unused() {
  ret void
}
attributes #0 = { "target-cpu"="dav-c310" "vec-only-kernel" }
'''
LOOP = '''  br label %body
body:
  %p = phi ptr addrspace(6) [ null, %entry ], [ %q, %body ]
  %n = phi i32 [ 3, %entry ], [ %next, %body ]
  %carry = phi float [ 0.0, %entry ], [ %sum, %body ]
  %x = load float, ptr addrspace(6) %p, align 4
  %sum = fadd float %carry, %x
  store float %sum, ptr addrspace(6) %p, align 4
  %q = getelementptr i8, ptr addrspace(6) %p, i64 4
  %next = add nsw i32 %n, -1
  %again = icmp ugt i32 %n, 1
  br i1 %again, label %body, label %exit
exit:
'''


def check(compiler):
    expanded = ''
    carry = '0.0'
    for i in range(3):
        ptr = 'null' if not i else f'inttoptr (i64 {4*i} to ptr addrspace(6))'
        expanded += (f'  %x{i} = load float, ptr addrspace(6) {ptr}, align 4\n'
                     f'  %sum{i} = fadd float {carry}, %x{i}\n'
                     f'  store float %sum{i}, ptr addrspace(6) {ptr}, align 4\n')
        carry = f'%sum{i}'
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp)/'walk.ll', Path(tmp)/'walk.elf'
        for level in ('-O0','-O2'):
            def compile_body(body, success=True):
                src.write_text(HEAD+body+TAIL)
                r = subprocess.run([compiler,level,src,'-o',out],capture_output=True,timeout=10)
                assert r.returncode == (0 if success else 1), r.stderr
                if 'call simt_entry' in body:
                    assert b'unsupported live SIMT entry reference' in r.stderr, r.stderr
                return out.read_bytes() if success else None
            assert compile_body(LOOP) == compile_body(expanded)
            for bad in [LOOP.replace('[ 3,','[ %arg,'), LOOP.replace('i64 4','i64 253952'),
                        LOOP.replace('i64 4','i64 2'),LOOP.replace('%n, -1','%n, 0'),
                        LOOP.replace('3, %entry','2147483647, %entry').replace('%n, -1','%n, 1'),
                        '  call simt_entry void @unused()\n'+LOOP]:
                compile_body(bad,False)


if __name__=='__main__':
    check(sys.argv[1])
