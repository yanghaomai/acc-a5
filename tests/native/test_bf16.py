"""Check both conversion encodings and reject incompatible modes and lanes."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

from conversion_ir import IR as FP16_IR

IR = FP16_IR.replace('half', 'bfloat').replace('f16', 'bf16')
BOTH = IR.replace('pge.b32', 'pge.b16', 2) + "declare <256 x i1> @llvm.hivm.pge.b16(i32, i32)\n"
HIGH = BOTH.replace('%4, i32 0, i32 0, i32 0', '%4, i32 0, i32 0, i32 1').replace('%6, i32 0', '%6, i32 1')

with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp)/'bf16.ll'
    out = src.with_suffix('.elf')
    for level in ('-O0', '-O2'):
        for text, error in [
            (IR, None),
            (IR.replace('bfloat', 'half'), b'invalid result'),
            (IR.replace('pge.b32', 'pge.b16'), b'incompatible mask'),
            (IR.replace('%4, i32 0', '%4, i32 5'), b'invalid conversion mode'),
            (IR.replace('%6, i32 0', '%6, i32 1'), b'inactive conversion part'),
            (IR.replace('%6, i32 0', '%6, i32 2'), b'invalid conversion mode'),
            (IR.replace('%4, i32 0, i32 0', '%4, i32 0, i32 2'), b'invalid conversion mode'),
        ]:
            src.write_text(text)
            out.unlink(missing_ok=True)
            run = subprocess.run([sys.argv[1], level, src, '-o', out], capture_output=True)
            if error:
                assert run.returncode == 1 and error in run.stderr and not out.exists(), run
            else:
                assert run.returncode == 0, run.stderr
                assert bytes.fromhex('11 44 08 80 11 04 09 80') in out.read_bytes()

        src.write_text(HIGH)
        subprocess.run([sys.argv[1], level, src, '-o', out], check=True)
        assert bytes.fromhex('11 45 08 80 11 05 09 80') in out.read_bytes()

        # Exact pairs from 04 Bisheng O2, decoded with llvm-objdump.
        table = Path(__file__).resolve().parents[2]/'docs/isa-cvt-modes.tsv'
        with table.open() as file:
            rows = list(csv.DictReader(file, delimiter='\t'))
        assert len({(r['type'], r['round'], r['sat'], r['part']) for r in rows}) == 40
        for row in rows:
            mode, sat, part = row['round'], row['sat'], row['part']
            text = IR.replace('%4, i32 0, i32 0, i32 0', f'%4, i32 {mode}, i32 {sat}, i32 {part}')
            if row['type'] == 'f16':
                text = text.replace('bfloat', 'half').replace('bf16', 'f16')
            src.write_text(text.replace('%6, i32 0', f'%6, i32 {part}'))
            subprocess.run([sys.argv[1], level, src, '-o', out], check=True)
            pair = b''.join(int(row[k], 16).to_bytes(4, 'little') for k in ('narrow', 'widen'))
            assert pair in out.read_bytes(), row
