<p align="center">
  <img src="docs/logo.png" alt="acc-a5 logo" width="240">
</p>

# acc-a5

**许可待定，目前未授予开源许可。** 参见 [许可状态](LICENSE)、[第三方来源](THIRD_PARTY.md)、[贡献指南](CONTRIBUTING.md) 和 [安全报告](SECURITY.md)。

面向 Ascend A5 向量核与 Cube 核的实验性 C++17 CCE 编译器。输入为面向 `hiipu64-hisilicon-cce`（CPU `dav-c310`）的内联 LLVM IR，直接生成 A5 机器码与设备可加载的 ELF，不依赖外部汇编器。

## 架构概览

- **前端输入**：通过 LLVM IRReader 解析内联后的 `.ll`（单核 AIV/AIC 或 `--mixed aic.ll aiv.ll` 混合核）。
- **中后端管线（`native/`）**：自研主核 MIR、寄存器分配、局部指令调度、Cube 展开与描述符优化、向量 SSA 与 `VLOOPV2` 循环折叠/调度、SIMT 标量化、A5 指令编码与 ELF64 直接发射。
- **详细文档**：构建选项与编译器开关见 [docs/native.md](docs/native.md)，指令编码覆盖说明见 [docs/isa.md](docs/isa.md)。

## 构建与测试

依赖 CMake 3.20+、C++17 编译器、LLVM 20（开发包）和 Python 3.9+（用于运行 CTest 回归脚本）：

```sh
cmake -S . -B build/cmake
cmake --build build/cmake --parallel
ctest --test-dir build/cmake --output-on-failure
```

## 快速开始

### 1. 直接编译 LLVM IR 样例

```sh
# 编译单核 LLVM IR
build/cmake/acc-a5-native -O2 examples/inlined/addf.ll -o build/addf.elf

# 编译混合核（AIC + AIV）
build/cmake/acc-a5-native -O2 --mixed aic.ll aiv.ll -o build/mixed.elf
```

### 2. 从 Triton 代码编译（需在 CANN + Triton-Ascend 环境导出 IR）

使用 [tools/export_triton.py](tools/export_triton.py) 自动捕获 Triton 生成的 MLIR、调用 `bishengir-compile` 导出 LLVM IR、链接模板库并用 [tools/inline.py](tools/inline.py) 完成内联与精简，随后交给 `acc-a5-native`：

```sh
# 单核 Triton 算子（AIV 或 AIC）
python3 tools/export_triton.py kernel.py kernel_fn \
    '{"x": "*fp32", "y": "*fp32", "n": "i32"}' '{"BLOCK": 64}' build/triton_out
build/cmake/acc-a5-native -O2 build/triton_out/kernel_fn.ll -o build/triton_out/kernel.elf

# 混合核 Triton 算子（AIC + AIV）
python3 tools/export_triton.py --mixed matmul.py matmul_fn \
    '{"a": "*fp16", "b": "*fp16", "c": "*fp32", "k": "i32"}' '{}' build/triton_mix
build/cmake/acc-a5-native -O2 --mixed \
    build/triton_mix/aic.ll build/triton_mix/aiv.ll -o build/triton_mix/matmul.elf
```

如果已有 Triton/AscendNPU-IR 导出的 `source.mlir`，也可分步执行：

```sh
bishengir-compile source.mlir --enable-hivm-compile --target=Ascend950DT_9582 \
    --enable-lib-call-no-inline=false --save-temps=build/ir -o build/ir/kernel
llvm-link --only-needed -S build/ir/kernel.ll \
    "$TRITON_BISHENGIR_LIB/meta_op.aiv.c310.O2.bc" -o build/ir/linked.ll
python3 tools/inline.py --compact build/ir/linked.ll build/ir/inlined.ll
build/cmake/acc-a5-native -O2 build/ir/inlined.ll -o build/ir/kernel.elf
```

### 3. 从 AscendC 代码编译（需在 CANN 环境导出设备端 LLVM IR）

使用 CANN 提供的 `ccec` 将 AscendC 核函数导出为面向 A5（`dav-c310`）的设备端 LLVM IR，清理后交给 `acc-a5-native`：

```sh
# 单核 AscendC（AIV 使用 dav-c310-vec，AIC 使用 dav-c310-cube）
ccec -xcce -O2 -S -emit-llvm --cce-aicore-only --cce-aicore-arch=dav-c310-vec \
    -I"$ASCEND_HOME_PATH/include" -I"$ASCEND_HOME_PATH/tikcpp/tikcfw" \
    kernel.cpp -o build/ascendc.ll
python3 tools/inline.py --compact build/ascendc.ll build/ascendc.inlined.ll
build/cmake/acc-a5-native -O2 build/ascendc.inlined.ll -o build/ascendc.elf

# 混合核 AscendC（分别导出 AIC 与 AIV 两侧 IR）
ccec -xcce -O2 -S -emit-llvm --cce-aicore-only --cce-aicore-arch=dav-c310-cube \
    -I"$ASCEND_HOME_PATH/include" -I"$ASCEND_HOME_PATH/tikcpp/tikcfw" \
    kernel.cpp -o build/ascendc_aic.ll
ccec -xcce -O2 -S -emit-llvm --cce-aicore-only --cce-aicore-arch=dav-c310-vec \
    -I"$ASCEND_HOME_PATH/include" -I"$ASCEND_HOME_PATH/tikcpp/tikcfw" \
    kernel.cpp -o build/ascendc_aiv.ll
python3 tools/inline.py --compact build/ascendc_aic.ll build/ascendc_aic.inlined.ll
python3 tools/inline.py --compact build/ascendc_aiv.ll build/ascendc_aiv.inlined.ll
build/cmake/acc-a5-native -O2 --mixed \
    build/ascendc_aic.inlined.ll build/ascendc_aiv.inlined.ll -o build/ascendc_mix.elf
```

> 注：支持的 LLVM IR / HIVM 内建子集见 [docs/native.md](docs/native.md) 与 [docs/isa.md](docs/isa.md)。

## 设备校验

- [examples/inlined/](examples/inlined/copy64.ll) 提供可直接编译的内联 LLVM IR 示例；[examples/ascendnpu/README.md](examples/ascendnpu/README.md) 说明从 MLIR 到 LLVM IR 的导出样例。
- 在已配置 CANN 的设备环境中，可使用 [tools/run_device.cpp](tools/run_device.cpp) 加载生成的 ELF 并校验输出：

```sh
g++ -std=c++17 -O2 -I"$ASCEND_HOME_PATH/include" tools/run_device.cpp \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -o build/run_device
build/run_device build/addf.elf addf addf 64
```
