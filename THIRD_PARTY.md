# 第三方材料与来源

本仓库的自研代码[尚未授予开源许可](LICENSE)。贡献、存档和发布时应分别审查下列材料。仓库未包含外部算子库、厂商工具链、运行库或预编译模板库。

| 来源 | 用途及边界 |
|---|---|
| [AscendNPU-IR](https://github.com/Ascend/AscendNPU-IR) 与 [CANN](https://www.hiascend.com/cann) | examples/ascendnpu 中的编译阶段示例，examples/inlined 中由工具链内联得到的 IR，docs 中的反汇编数据。样例生成见 tools/prepare_examples.sh。公开发布前需确认样例、工具链输出和模板展开内容的再分发权限。 |
| [Triton-Ascend](https://github.com/Ascend/triton-ascend) | 04 环境的外部编译前端，供开发者导出测试 IR。目标编译器运行时无需该依赖。 |
| [FlagGems](https://github.com/flagos-ai/FlagGems) 与 [Liger-Kernel](https://github.com/linkedin/Liger-Kernel) | 仅在本地开发缓存中分析固定版本的公开源码。摘要、函数定位和基础数学表达式用于构造独立测试。获取和使用原项目须遵守其各自许可。 |
| [LLVM](https://llvm.org/) 与 [llvmlite](https://github.com/numba/llvmlite) | 原生后端依赖 LLVM 的 IRReader、Core、TransformUtils、Analysis 和 Support，构建时可静态链接。分发二进制前需核查所链接版本的 LLVM 许可和随附声明。llvmlite 仅用于样例准备。 |

版本、环境和覆盖结果以各验证报告为准。缓存中的源文件和生成物不属于本仓库的发布内容。
