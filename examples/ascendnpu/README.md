# AscendNPU-IR handoff examples

These are compiler dumps from CANN 9.2.1, bishengir-compile 2.0.0
(efb7141581c0) and LLVM 19.1.7, using the Ascend950DT_950x target.
The inputs are static HIVM kernels. The MLIR and LLVM files were captured
with the commands below and have not been edited.

```sh
mkdir -p copy stages
bishengir-compile copy.mlir --enable-hivm-compile --target=Ascend950DT_950x --save-temps=copy -o copy.o
bishengir-compile add.mlir --enable-hivm-compile --target=Ascend950DT_950x --save-temps=stages -o add.o
```

* [Copy](copy/copy.ll) transfers 64 floats through UB. The reference
  toolchain linked an ELF64 executable (machine 0x1029). The intermediate
  [optimized MLIR](copy/module.hivm.opt.mlir) still uses memref descriptors.
* [Addition](stages/add.ll) exposes the MTE2 to V and V to MTE3 events.
  This installation emitted LLVM IR but its linker reported an unresolved
  `_mlir_ciface_vadd_1d_float`. This fixture is not a passing device test.

The LLVM files include private wrappers and external template declarations,
not just the public kernel and the llvm.hivm intrinsics. They are not fully
inlined LLVM modules. The .o files are reference outputs, not acc-a5 outputs.

Pointer types in these captures use LLVM address space 1 for
global memory and 6 for UB.
