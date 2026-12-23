"""Compile generated two-level scans and reject observable dataflow changes."""
from pathlib import Path
import subprocess
import sys
import tempfile


def scan(warps):
    n = 32 * warps
    shape = 1 << 32 | warps << 16 | 32
    ir = [f'''target triple = "hiipu64-hisilicon-cce"
declare void @llvm.hivm.store.vfsimt.info(i64)
declare i32 @llvm.hivm.get.TID.X()
declare i32 @llvm.hivm.get.TID.Y()
declare i32 @llvm.hivm.shfl.idx.i32(i32,i32)
declare void @llvm.hivm.sync.workitems()
define void @prefix(i32 %bank) "target-cpu"="dav-c310" "vec-only-kernel" {{
  %phase = icmp eq i32 %bank, 0
  %source = select i1 %phase, ptr addrspace(6) null, ptr addrspace(6) inttoptr (i64 12288 to ptr addrspace(6))
  call void @llvm.hivm.store.vfsimt.info(i64 {shape})
  call simt_entry void @custom(ptr addrspace(6) %source, ptr addrspace(6) inttoptr (i64 4096 to ptr addrspace(6)), i32 {n}, i32 0, ptr addrspace(6) inttoptr (i64 8192 to ptr addrspace(6)))
  ret void
}}
define internal simt_entry void @custom(ptr addrspace(6) %input, ptr addrspace(6) %output, i32 %len, i32 %rev, ptr addrspace(6) %tmp) {{
entry:
  %x = call i32 @llvm.hivm.get.TID.X()
  %y = call i32 @llvm.hivm.get.TID.Y()
  %base = shl i32 %y, 5
  %id = or i32 %base, %x
  %idx = sext i32 %id to i64
  %src = getelementptr float, ptr addrspace(6) %input, i64 %idx
  %data0 = load float, ptr addrspace(6) %src, align 4''']

    def stage(d, name):
        axis = 'y' if name == 'carry' else 'x'
        source = 'total' if name == 'carry' else name
        text = f'''
  %{name}head{d} = and i32 %{axis}, {-2*d}
  %{name}index{d} = or i32 %{name}head{d}, {7935+d}
  %{name}bits{d} = bitcast float %{source}{d//2} to i32
  %{name}raw{d} = call i32 @llvm.hivm.shfl.idx.i32(i32 %{name}bits{d}, i32 %{name}index{d})
  %{name}peer{d} = bitcast i32 %{name}raw{d} to float
  %{name}bit{d} = and i32 %{axis}, {d}
  %{name}on{d} = icmp eq i32 %{name}bit{d}, {d}'''
        if name == 'carry':
            text += f'''
  %plus{d} = fadd float %carry{d//2}, %carrypeer{d}
  %carry{d} = select i1 %carryon{d}, float %plus{d}, float %carry{d//2}'''
        else:
            text += f'''
  %{name}rhs{d} = select i1 %{name}on{d}, float %{name}peer{d}, float -0.0
  %{name}{d} = fadd float %{name}{d//2}, %{name}rhs{d}'''
        ir.append(text)

    for d in (1, 2, 4, 8, 16):
        stage(d, 'data')
    ir.append(f'''
  %final = icmp eq i32 %x, 31
  br i1 %final, label %publish, label %join
publish:
  %yi = sext i32 %y to i64
  %dest = getelementptr float, ptr addrspace(6) %tmp, i64 %yi
  store float %data16, ptr addrspace(6) %dest, align 4
  br label %join
join:
  call void @llvm.hivm.sync.workitems()
  %read = icmp slt i32 %x, {warps}
  br i1 %read, label %load, label %combine
load:
  %xi = sext i32 %x to i64
  %addr = getelementptr float, ptr addrspace(6) %tmp, i64 %xi
  %sum = load float, ptr addrspace(6) %addr, align 4
  br label %combine
combine:
  %total0 = phi float [ %sum, %load ], [ 0.0, %join ]
  %carry0 = select i1 true, float %data16, float %data16''')
    for d in (1, 2, 4, 8, 16):
        if d < warps:
            stage(d, 'carry')
        if 2*d < warps:
            stage(d, 'total')
    ir.append(f'''
  %out = getelementptr float, ptr addrspace(6) %output, i64 %idx
  store float %carry{warps//2}, ptr addrspace(6) %out, align 4
  ret void
}}''')
    return '\n'.join(ir)


def run(compiler):
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp)/'scan.ll', Path(tmp)/'scan.o'

        def compile_ir(text, accepted):
            src.write_text(text)
            result = subprocess.run([compiler, '-O2', src, '-o', out], capture_output=True, text=True)
            if accepted:
                assert result.returncode == 0, result.stderr
                return out.read_bytes()
            assert result.returncode == 1 and 'unsupported SIMT' in result.stderr, result.stderr

        for count in (2, 4, 8, 16, 32):
            source = scan(count)
            binary = compile_ir(source, True)
            assert binary == compile_ir(source.replace('@custom', '@renamed'), True)
        # The old launch fixture has two unused integer parameters. Merely
        # changing the fourth argument cannot turn that body into a reverse
        # scan. A body that actually consumes the flag must reject reversal.
        reverse = source.replace('  %idx = sext i32 %id to i64', '''
  %isForward = icmp eq i32 %rev, 0
  %last = sub nuw i32 %len, 1
  %back = sub nuw i32 %last, %id
  %pos = select i1 %isForward, i32 %id, i32 %back
  %idx = zext nneg i32 %pos to i64''')
        assert binary == compile_ir(reverse, True)
        flag = ('i32 1024, i32 0', 'i32 1024, i32 1')
        assert binary == compile_ir(source.replace(*flag), True)
        compile_ir(reverse.replace(*flag), False)
        compile_ir(reverse.replace('i32 1024, i32 0', 'i32 512, i32 0'), False)
        compile_ir(reverse.replace('i32 1024, i32 0', 'i32 1024, i32 %bank'), False)

        # Internal SIMT helpers can omit dead arguments or permute their
        # formals. Keep the call and definition in lockstep.
        short = source.replace(', i32 1024, i32 0', '').replace(', i32 %len, i32 %rev', '')
        swapped = short.replace('%source, ptr addrspace(6) inttoptr (i64 4096 to ptr addrspace(6))',
                                'inttoptr (i64 4096 to ptr addrspace(6)), ptr addrspace(6) %source')
        swapped = swapped.replace('%input, ptr addrspace(6) %output', '%output, ptr addrspace(6) %input')
        assert binary == compile_ir(swapped, True)

        byte_addr = source.replace('  %src = getelementptr float, ptr addrspace(6) %input, i64 %idx', '''
  %bytes = mul nuw nsw i32 4, %id
  %src = getelementptr i8, ptr addrspace(6) %input, i32 %bytes''')
        assert binary == compile_ir(byte_addr, True)
        compile_ir(byte_addr.replace('i32 4, %id', 'i32 3, %id'), False)
        compile_ir(byte_addr.replace('i32 4, %id', 'i32 8, %id'), False)
        bits = source.replace('%data0 = load float, ptr addrspace(6) %src, align 4',
                              '%raw = load i32, ptr addrspace(6) %src, align 4\n  %data0 = bitcast i32 %raw to float')
        assert binary == compile_ir(bits, True)
        arithmetic = source.replace('shl i32 %y, 5', 'mul nuw i32 32, %y').replace(
            'or i32 %base, %x', 'add nsw i32 %x, %base')
        assert binary == compile_ir(arithmetic, True)
        # Same selected index when the wrap flags are ignored, but a poison
        # producer on at least one executed lane.
        for bad in ('mul nuw i32 %y, -1', 'mul nsw i32 %y, 2147483647',
                    'sub nuw i32 0, %y', 'urem i32 %x, 0', 'or disjoint i32 %x, 1'):
            compile_ir(source.replace('  %idx = sext i32 %id to i64',
                                      f'  %bad = {bad}\n  %masked = and i32 %bad, 0\n'
                                      '  %off = add i32 %masked, %id\n  %idx = sext i32 %off to i64'), False)
        for old, new in [
            ('%datahead2, 7937', '%datahead2, 7936'),
            ('%data0, %datarhs1', '%datarhs1, %data0'),
            ('float -0.0', 'float 0.0'),
            ('icmp eq i32 %x, 31', 'icmp eq i32 %x, 30'),
            ('call void @llvm.hivm.sync.workitems()', ''),
            ('%carryhead4, 7939', '%carryhead4, 7938'),
            ('%carry16, ptr', '%carry8, ptr'),
            ('ptr addrspace(6) %input, i64 %idx', 'ptr addrspace(6) %input'),
            ('ptr addrspace(6) %tmp, i64 %xi', 'ptr addrspace(6) %output, i64 %xi'),
            ('ptr addrspace(6) %output, i64 %idx', 'ptr addrspace(6) %input, i64 %idx'),
            ('i64 12288 to', 'i64 4096 to'),
            ('i64 8192 to', 'i64 253920 to'),
            ('i64 4297064480', 'i64 4297064479'),
            ('store float %data16', 'store volatile float %data16'),
            ('store float %data16', 'store i32 0, ptr addrspace(6) %dest, align 4\n  store float %data16'),
        ]:
            assert old in source
            compile_ir(source.replace(old, new, 1), False)


if __name__ == '__main__':
    run(sys.argv[1])
