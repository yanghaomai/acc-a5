"""Check constant fills, including element and nested row-column loops."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


IR = """target triple = "hiipu64-hisilicon-cce"
define void @fill() #0 {
  call ptc_simdvf void @do_fill(ptr addrspace(6) null)
  ret void
}
define internal ptc_simdvf void @do_fill(ptr addrspace(6) %base) {
entry:
  %all = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %v = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.0, <256 x i1> %all, i32 1)
  br label %test
test:
  %row = phi i32 [0, %entry], [%next, %body]
  %active = icmp ult i32 %row, 16
  br i1 %active, label %body, label %done
body:
  %mask = call <256 x i1> @llvm.hivm.pge.b32(i32 12, i32 0)
  %off = shl i32 %row, 5
  %idx = zext i32 %off to i64
  %dst = getelementptr float, ptr addrspace(6) %base, i64 %idx
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %v, ptr addrspace(6) %dst, i32 0, i32 2, i32 0, <256 x i1> %mask)
  %next = add i32 %row, 1
  br label %test
done:
  ret void
}
declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)
declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
attributes #0 = { "target-cpu"="dav-c310" "vec-only-kernel" }
"""


def int_fill(text):
    return text.replace("v64f32", "v64i32").replace("float 0.0", "i32 0").replace("float", "i32")


def byte_fill(pattern, shift, selected=False):
    ir = (IR.replace("v64f32", "v256i8").replace("<64 x", "<256 x")
          .replace("float 0.0", "i8 0").replace("float", "i8")
          .replace("pge.b32", "pge.b8").replace("i32 2,", "i32 0,")
          .replace("i32 12,", f"i32 {pattern},").replace("%row, 5", f"%row, {shift}"))
    if selected:
        ir = ir.replace("@fill() #0 {", """@fill(i64 %i) #0 {
  %bit = and i64 %i, 1
  %odd = icmp eq i64 %bit, 0
  %addr = select i1 %odd, ptr addrspace(6) null, ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6))""")
        ir = ir.replace("call ptc_simdvf void @do_fill(ptr addrspace(6) null)",
                        "call ptc_simdvf void @do_fill(ptr addrspace(6) %addr)")
    return ir


def element_fill(ty):
    ir = (IR.replace("  %off = shl i32 %row, 5\n", "")
          .replace("zext i32 %off", "zext i32 %row")
          .replace("ult i32 %row, 16", "ult i32 %row, 512")
          .replace("i32 12,", "i32 0,"))
    if ty == "float":
        return ir.replace("add i32 %row, 1", "add i32 %row, 64")
    suffix, zero = ("v128bf16", "0xR0000") if ty == "bfloat" else ("v128f16", "0xH0000")
    return (ir.replace("add i32 %row, 1", "add i32 %row, 128")
            .replace("float", ty).replace("0.0", zero)
            .replace("<64 x", "<128 x").replace("v64f32", suffix)
            .replace("pge.b32", "pge.b16").replace("i32 2,", "i32 1,"))


def packed_rows(ir):
    pair = "{<32 x i8>, ptr addrspace(6)}"
    prefix, rest = ir.split("  call void @llvm.hivm.vstsx1.v128bf16", 1)
    return prefix.replace("%row, 4\n", "%row, 2\n") + f"""  %init = call <32 x i8> @llvm.hivm.init.vector.align.data()
  %out = call {pair} @llvm.hivm.vstus.post.v128bf16(<128 x bfloat> %v, ptr addrspace(6) %dst, i32 8, <32 x i8> %init)
  %state = extractvalue {pair} %out, 0
  %end = extractvalue {pair} %out, 1
  call void @llvm.hivm.vstas(<32 x i8> %state, ptr addrspace(6) %end, i32 0, i32 0)
""" + rest.split("\n",1)[1] + f"""
declare <32 x i8> @llvm.hivm.init.vector.align.data()
declare {pair} @llvm.hivm.vstus.post.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, <32 x i8>)
declare void @llvm.hivm.vstas(<32 x i8>, ptr addrspace(6), i32, i32)
"""


def indices():
    ir = int_fill(element_fill("float"))
    return (ir[:ir.index("  %all =")] + """
  %origin = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
""" + ir[ir.index("  br label %test"):ir.index("body:")] + """body:
  %idx = zext i32 %row to i64
  %scalar = call <64 x i32> @llvm.hivm.vbr.v64i32(i32 %row)
  %all = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %v = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %scalar, <64 x i32> %origin, <256 x i1> %all)
  %mask = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
""" + ir[ir.index("  %dst ="):] + """
declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)
declare <64 x i32> @llvm.hivm.vbr.v64i32(i32)
declare <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)
""")


def nested_fill(ty):
    step = 64 if ty == "float" else 128
    return (element_fill(ty)
            .replace("[%next, %body]", "[%row_next, %latch]")
            .replace("ult i32 %row, 512", "ult i32 %row, 256")
            .replace("label %body, label %done", """label %inner, label %done
inner:
  %col = phi i32 [0, %test], [%next, %body]
  %more = icmp ult i32 %col, 256
  br i1 %more, label %body, label %latch""")
            .replace("%idx = zext i32 %row", """%start = shl i32 %row, 8
  %offset = or i32 %start, %col
  %idx = zext i32 %offset""")
            .replace(f"%next = add i32 %row, {step}", f"""%next = add i32 %col, {step}
  br label %inner
latch:
  %row_next = add i32 %row, 1"""))


def check(compiler):
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp)/'fill.ll', Path(tmp)/'fill.elf'

        def compile_ir(ir, level='-O2', reject=False):
            src.write_text(ir)
            result = subprocess.run([compiler, level, src, '-o', dst], capture_output=True)
            if reject:
                assert result.returncode == 1 and b'VF:' in result.stderr, result.stderr
                return
            assert result.returncode == 0, result.stderr
            data = dst.read_bytes()
            sections, = struct.unpack_from('<Q', data, 40)
            offset, size = struct.unpack_from('<QQ', data, sections + 64 + 24)
            return data[offset:offset+size]

        wide = (IR.replace('ult i32 %row, 16', 'ult i32 %row, 32')
                .replace('i32 12,', 'i32 0,').replace('shl i32 %row, 5', 'shl i32 %row, 6'))
        # Both row masks are loop invariant. The half store has a second PSET.
        common = [0x82040155, 0xC200004D, 0x80082550]
        for level in ('-O0', '-O2'):
            sequence = indices()
            code = compile_ir(sequence, level)
            assert struct.pack("<5I", 0x800002AC, 0x82180151, 0xC1000B1E,
                               0x4108418A, 0x80082680) in code, code.hex()
            compile_ir(sequence.replace("vci.v64i32(i32 0,", "vci.v64i32(i32 1,"), level, True)
            compile_ir(sequence.replace("pge.b32(i32 0,", "pge.b32(i32 12,"), level, True)
            compile_ir(sequence.replace("vbr.v64i32(i32 %row)", "vbr.v64i32(i32 0)"), level, True)
            for pattern, shift, store in [(8, 6, 0x41081182), (12, 7, 0x41082182)]:
                for selected in (True, False):
                    tile = byte_fill(pattern, shift, selected)
                    code = compile_ir(tile, level)
                    assert struct.pack("<4I", 0x80082450, 0x82040055 | pattern << 20,
                                       0xC100071E, store) in code, code.hex()
                    compile_ir(byte_fill(pattern, shift+1, selected), level, True)
                    if selected:
                        compile_ir(tile.replace("65536", "253920"), level, True)
                    assert struct.pack("<I", 0x80182450) in compile_ir(tile.replace("i8 0,", "i8 -1,"), level)
            for ty in ("float", "bfloat", "half"):
                direct = element_fill(ty)
                code = compile_ir(direct, level)
                trips = 8 if ty == "float" else 4
                assert any(w & 0xffc1ffff == 0x07810000 | trips
                           for w, in struct.iter_unpack('<I', code))
                words = ([0x82040155, 0xC200004D, 0x80082550, 0xC100071E, 0x4108418A]
                         if ty == "float" else
                         [0x820400D5, 0xC200004D, 0x800824D0, 0xC100071E, 0x41084186])
                assert struct.pack("<5I", *words) in code
                compile_ir(direct.replace("i32 %row, 512", "i32 %row, 513"), level, True)
                compile_ir(direct.replace("i32 %row, 128", "i32 %row, 64") if ty != "float"
                           else direct.replace("i32 %row, 64", "i32 %row, 128"), level, True)
                compile_ir(direct.replace("zext i32 %row", "zext i32 0"), level, True)
                tile = nested_fill(ty)
                if ty == "float":
                    compile_ir(tile, level, True)  # 256 KiB exceeds UB
                    tile = tile.replace("ult i32 %row, 256", "ult i32 %row, 128")
                bound = 32768 if ty == "float" else 65536
                assert compile_ir(tile, level) == compile_ir(direct.replace("%row, 512", f"%row, {bound}"), level)
                for wrong in (tile.replace("shl i32 %row, 8", "shl i32 %row, 7"),
                              tile.replace("ult i32 %col, 256", "ult i32 %col, 255"),
                              tile.replace("or i32 %start, %col", "or i32 %start, %row"),
                              tile.replace("add i32 %row, 1", "add i32 %row, 2")):
                    compile_ir(wrong, level, True)
                if ty != "float":
                    partial = (direct.replace("add i32 %row, 128", "add i32 %row, 1")
                               .replace("%row, 512", "%row, 64")
                               .replace("%idx = zext i32 %row", "%off = shl i32 %row, 6\n  %idx = zext i32 %off")
                               .replace("%mask = call <256 x i1> @llvm.hivm.pge.b16(i32 0,",
                                        "%mask = call <256 x i1> @llvm.hivm.pge.b16(i32 12,"))
                    assert struct.pack("<3I", 0x82C400D5, 0xC100071E, 0x41082186) in compile_ir(partial, level)
                    if ty == "bfloat":
                        short = partial.replace("i32 12,", "i32 4,").replace("%row, 6\n", "%row, 4\n")
                        assert struct.pack("<3I", 0x824400D5, 0xC100071E, 0x41080986) in compile_ir(short, level)
                        packed = packed_rows(short)
                        assert compile_ir(packed, level) == compile_ir(direct.replace("%row, 512", "%row, 256"), level)
                        for bad in (short.replace("%row, 4\n", "%row, 3\n"),
                                    packed.replace("i32 8,", "i32 6,"),
                                    packed.replace("%row, 2\n", "%row, 3\n"),
                                    packed.replace("%row, 64", "%row, 63"),
                                    packed.replace("%state, ptr", "%init, ptr"),
                                    packed.replace("ptr addrspace(6) null", "ptr addrspace(6) inttoptr (i64 253472 to ptr addrspace(6))")):
                            compile_ir(bad, level, True)
                    full = partial.replace("i32 12,", "i32 0,")
                    compile_ir(full, level, True)
                    assert compile_ir(full.replace("%row, 6\n", "%row, 7\n"), level) == compile_ir(
                        direct.replace("%row, 512", "%row, 8192"), level)
            for ir, trips, ops in [
                (IR, 16, common + [0x82C40155, 0xC100071E, 0x4108218A, 0xC0000017]),
                (wide, 32, common + [0xC100071E, 0x4108418A, 0xC0000017]),
            ]:
                code = compile_ir(ir, level)
                # 04 cube_mm{32,64}_i8_tail emits identical vector words.
                assert compile_ir(int_fill(ir), level) == code
                assert struct.pack(f'<{len(ops)}I', *ops) in code
                # PB packs S2 in the upper word of the first register.
                assert any(w & 0xffc1ffff == 0x07810000 | trips
                           for w, in struct.iter_unpack('<I', code))
        nonzero = compile_ir(IR.replace('float 0.0', 'float -0.0'))
        assert struct.pack('<I', 0x80182550) in nonzero  # VDUPS V0, S4, P1, #1
        assert compile_ir(int_fill(IR).replace("v64i32(i32 0,", "v64i32(i32 -2147483648,")) == nonzero
        for bad in [
            int_fill(IR).replace("getelementptr i32", "getelementptr float"),
            int_fill(IR).replace("vdups.z.v64i32", "vdups.z.v64f32"),
            int_fill(IR).replace("vstsx1.v64i32", "vstsx1.v64f32"),
            int_fill(wide).replace("ult i32 %row, 32", "ult i32 %row, 993"),
            int_fill(wide).replace("shl i32 %row, 6", "shl i32 %row, 5"),
            IR.replace('i32 12,', 'i32 11,'),
            IR.replace('shl i32 %row, 5', 'shl i32 %row, 6'),
            IR.replace('ult i32 %row, 16', 'ult i32 %row, 1985'),
            IR.replace('add i32 %row, 1', 'add i32 %row, 2'),
            IR.replace('ptr addrspace(6) null', 'ptr addrspace(6) inttoptr (i64 253920 to ptr addrspace(6))'),
            IR.replace('  %next =', '  %unused = add i32 %row, 2\n  %next ='),
        ]:
            compile_ir(bad, reject=True)


if __name__ == '__main__':
    check(sys.argv[1])
