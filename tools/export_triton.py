"""AOT export on Ascend. Run only on reviewed local kernels, never import a corpus."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

TARGET = 'Ascend950DT_9582'


def template_library(kernel):
    kinds = {core for flag, core in [('"cube-only-kernel"', 'aic'), ('"vec-only-kernel"', 'aiv')]
             if flag in kernel}
    if len(kinds) != 1:
        raise ValueError("expected a single vector-only or Cube-only kernel")
    return f'meta_op.{kinds.pop()}.c310.O2.bc'


def _link_inline(source, lib, linked, result):
    subprocess.run(['llvm-link', '--only-needed', '-S', source, lib, '-o', linked], check=True)
    subprocess.run([sys.executable, Path(__file__).with_name('inline.py'), '--compact',
                    linked, result], check=True)


def _finish_export(name, out, libdir, *, mixed, prepare_kernel):
    if mixed:
        # Preserve the original mixed entry points before the optional hook
        # specializes a separate standalone kernel.ll.
        pair = [(core, out/f'kernel_mix_{core}.ll') for core in ('aic', 'aiv')]
        for _, source in pair:
            if not source.is_file():
                raise FileNotFoundError(source)
        for core, source in pair:
            _link_inline(source, libdir/f'meta_op.{core}.c310.O2.bc',
                         out/f'linked-{core}.ll', out/f'{core}.ll')
        if prepare_kernel is None:
            return
    if prepare_kernel is not None:
        prepare_kernel(name, out)
    source = out/'kernel.ll'
    _link_inline(source, libdir/template_library(source.read_text()),
                 out/'linked.ll', out/(name+'.ll'))


def export(source, name, signature, constants, out, *, prepare_kernel=None, mixed=False):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    import triton.backends.ascend.compiler as backend
    spec = importlib.util.spec_from_file_location('probe_module', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, name)
    src = ASTSource(fn, signature=signature, constexprs=constants)
    out.mkdir(parents=True, exist_ok=False)
    compiler = Path(backend.__file__).parent / 'bishengir'
    # The backend calls bishengir-compile with architecture-dependent options.
    # Capture that invocation before the temporary MLIR is unlinked.
    command = []
    active = True

    def capture(event, args):
        if not active or command or event != 'subprocess.Popen' or Path(args[0]).name != 'bishengir-compile':
            return
        cmd = list(map(str,args[1]))
        if len(cmd) > 2 and cmd[1].endswith('.mlir') and '-o' in cmd:
            shutil.copyfile(cmd[1], out / 'source.mlir')
            command[:] = cmd[:cmd.index('-o')]
            command[1] = str(out / 'source.mlir')

    sys.addaudithook(capture)
    try:
        triton.compile(src, target=GPUTarget('npu', TARGET, 0))
    finally:
        active = False
    if not command:
        raise ValueError('missing Triton MLIR invocation, check backend and cache')
    subprocess.run(command + ['--enable-lib-call-no-inline=false', '--save-temps='+str(out),
                              '-o', str(out/'kernel')], check=True)
    _finish_export(name, out, compiler/'lib', mixed=mixed, prepare_kernel=prepare_kernel)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('name')
    parser.add_argument('signature', type=json.loads)
    parser.add_argument('constants', type=json.loads)
    parser.add_argument('output', type=Path)
    parser.add_argument('--mixed', action='store_true',
                        help='link and inline the AIC and AIV modules separately')
    args = parser.parse_args()
    os.environ['TRITON_ALWAYS_COMPILE'] = '1'
    os.environ['TRITON_CACHE_DIR'] = str(args.output.resolve()/'cache')
    failed = False
    if args.name == 'library':
        import traceback
        tasks = json.loads(args.source.with_suffix('.json').read_text())
        for name, (signature, constants) in tasks.items():
            folder = args.output.resolve()/name
            try:
                export(args.source,name,signature,constants,folder,mixed=args.mixed)
                print('OK',name,flush=True)
            except Exception:
                failed = True
                traceback.print_exc()
                print('FAIL',name,flush=True)
    elif args.name == 'probes':
        from triton_cases import CASES, PROBES
        import traceback
        for key in [*CASES,*PROBES]:
            name = 'probe_'+key
            folder = args.output.resolve()/key
            try:
                export(args.source,name,args.signature,args.constants,folder,mixed=args.mixed)
                print('OK',key,flush=True)
            except Exception:
                failed = True
                traceback.print_exc()
                print('FAIL',key,flush=True)
    else:
        export(args.source,args.name,args.signature,args.constants,args.output.resolve(),mixed=args.mixed)
    if failed:
        sys.exit(1)
