# 04 反汇编指令清单

逐项结果按执行域和完整助记符计数，保留类型、条件、流水线后缀。相同域的同一机器字只计一次。样本来自 04 的 CANN 9.2.1 llvm-objdump，均在 CPU 侧解析。范围为已观测的标量、64 位启动和向量线程编码。

- 位域扫描包含 1,646,621 个候选字中可按原 PC、原位宽反汇编的 441,229 个字，共 1,574 种形式。排除 FAKEISA 的 4 种占位形式和 84,806 个字后，留下 1,570 种、356,423 个字。未知、缺失和被解成其他位宽的候选不计入。位域扫描使用 157 个初始编码模板，固定种子 165。后续增加模板会改变样本集。
- OPP 样本已遍历 04 上 ascend950 目录中的 11,075 个 .o 文件，共 462 批。最后 59 个文件加入后，汇总表的符号组、助记符和代表编码与前 11,016 个文件一致。按每批 24 个文件流式扫描，保留每个符号分组和助记符最先出现的至多四个不同编码，跨批次再次取前四个。普通符号按主核、以 .vector.thread 标注的符号按向量域核对。每个候选字再放入独立 ET_REL 反汇编，要求域、位宽、机器字和助记符一致。排除显式 simt_entry、未知和占位形式。未标明域的代码、内嵌数据和填充可能影响结果。
- 37 份 Triton 探针按原始函数逐条读取，END 或 SEND 后的填充不计入。独立统计时保留所有重复出现的指令。
- 15 个库内核来自 04 上参考 kernel.o 的反汇编，保留机器字频次，覆盖 9 个原有和 6 个新增特化。识别带数字后缀的向量符号，例如 .vector.thread.1。库与探针单独给出逐实例结果，合并到总表时按执行域和机器字去重。
- 扩展样本另含 12 个激活函数入口和 14 个独立类型探针。
- Cube 样本来自十四份矩阵乘参考 ELF，其中两份为正 K 独立 AIC 参考。所有套件分别统计实例，重复编码在总表只计一次。
- FP16 和 BF16 各取两份原始混合 ELF。每种类型包含 AIC 438 条、AIV 主核 130 条和 VF 13 条，共 370 个不同编码。
- 尾块混合样本来自四份带掩码矩阵乘，包含 1,018 条 AIC、260 条 AIV 主核和 26 条 VF 指令，共 407 种不同编码。反汇编歧义说明记录了 VAG_V310 的原始观测。
- INT8 混合样本来自两份带掩码矩阵乘，包含 512 条 AIC、130 条 AIV 主核和 13 条 VF 指令，共 381 种不同编码。

full 表示该形式的所有观测样本均能由原生后端解码再编码，且与原字逐字节相同。partial 表示部分成功，missing 表示没有成功样本。助记符取自反汇编器，后端可能使用别名。该指标不能证明语义正确、硬件可执行或可从 LLVM IR 选择生成。合成字可能包含未定义操作数或保留位，即使反汇编器为其打印了合法助记符。禁止在设备上执行这些探针。没有完整 ISA 清单可供逐项校验，覆盖率仅代表上述观测集。

## 为什么全量与 OPP 覆盖率不同

为隔离合成位域扫描的影响，报告另计 OPP 代表编码与参考内核反汇编的并集，按执行域和机器字去重。该并集有 647 / 712 种形式完整通过，8,933 / 9,120 个编码往返一致。加入合成扫描后新增 355,301 个编码，其中 97,890 个未通过，占全部失败编码的 99.81%。这只表示这些字没有出现在当前保留的参考样本中。OPP 取样有上限，不能判断它们在实际程序中的出现频率。

并集里失败的 187 个编码都在 OPP 标量样本中。按助记符前缀汇总，NOP_PIPE 有 41 个，JUMPCMP 有 28 个，CMPI 有 21 个，BAR 和 JUMPCMPI 各有 18 个。优先核实原始反汇编上下文、操作数字段和保留位，避免通过放宽固定掩码误识别其他指令。

按域和指令族拆分的结果由 `python3 -B tools/instruction_coverage.py` 生成。两套集合分别判定，OPP 中通过的形式在加入合成字后可能变为部分通过。按机器字去重的比例不反映动态执行频次。

| 观测集 | 执行域 | 完整 | 部分 | 无成功样本 | 未往返编码 / 编码数 |
|---|---|---:|---:|---:|---:|
| 全部 | 标量 | 678 | 119 | 8 | 84,829 / 274,118 |
| 全部 | 64 位启动 | 6 | 5 | 0 | 2,364 / 4,502 |
| 全部 | 向量 | 675 | 48 | 125 | 10,884 / 85,801 |
| OPP 代表样本 | 标量 | 414 | 21 | 44 | 187 / 1,745 |
| OPP 代表样本 | 64 位启动 | 6 | 0 | 0 | 0 / 24 |
| OPP 代表样本 | 向量 | 179 | 0 | 0 | 0 / 593 |

全量观测中，133 种无成功样本的形式都没有 OPP 见证。其中 125 种属于向量域，82 种的助记符以 W 开头，包括 WMULS、WPACK 和 WADD 等。现有 OPP 样本不足以证明这些形式在其他程序中不会出现。

全量的 98,077 个未往返编码中，标量 NOP_PIPE、BAR、BREAK、NOP、END、ENDLOOP 六族占 50,341 个。反汇编器可以把多个不同机器字显示为同一条无操作数指令。例如 OPP 里 0x41400000 和 0x414c01ce 都显示为 NOP。后端只接受已验证的 0x41400000，目前没有依据把其他位视为无效位。即使可以保留原始机器字，也不能由此推断可以安全生成任意变体。

## SIMT 函数体

SIMT 指令统计统计了 5 份目标文件中的 9 个 SIMT 函数体，共有 795 条指令，包含 614 条 64 位指令、181 条 128 位指令。按助记符计有 31 种，区分位宽后有 34 种，去重后有 187 个编码。统计包含文件中保留的未调用函数。

用 `python3 tools/simt_inventory.py *.asm` 读取 `llvm-objdump -d` 输出。工具从 SIMT 符号开始按地址连续读取到 `END`，跳过后续填充。表中只统计观察次数，未计入下表的机器码往返率。标量启动指令 `VF_SIMT` 仍按标量域统计。

## 如何解读缺口

缺口统计分别按合并观测集和 OPP 代表集判定每种形式的状态。同一种形式在两个集合中的状态可能不同。

| 合并观测集 | 部分支持的形式 | 其中失败编码 | 无通过样本的形式 | 其中失败编码 |
|---|---:|---:|---:|---:|
| 标量 | 119 | 84,758 | 8 | 71 |
| 64 位启动 | 5 | 2,364 | 0 | 0 |
| 向量 | 48 | 3,497 | 125 | 7,387 |
| 合计 | 172 | 90,619 | 133 | 7,458 |

逐编码失败中有 92.4% 来自部分支持的形式。例如标量 END 有 8,304 个不同编码，只有一个能精确往返。位域扫描会产生反汇编文本相同但原始位不同的编码，需要验证字段含义和保留位约束。仅凭助记符无法判断其合法性。

完全缺失的形式集中于向量域，其中 82 种以 W 开头，包括 WMULS 和 WPACK 系列。OPP 代表集单独统计时，显式向量域 593 个编码全部通过，187 个失败编码都归在标量域。核对这些失败编码时需要保留原始符号、段和偏移，同一位串在不同执行域可能对应不同操作。

## 04 反汇编覆盖率

| 反汇编来源 | 完全往返的形式 | 编码或实例 |
|---|---:|---:|
| 全部观测集合并去重 | 1,359 / 1,664（81.67%） | 266,344 / 364,421 个不同编码（73.09%） |
| OPP 代表样本 | 599 / 664（90.21%） | 每批、每组按上述规则取样 |
| 37 个表达式 | 83 / 83 | 3,285 / 3,285 条实例 |
| 15 个库入口 | 130 / 130 | 5,856 / 5,856 条实例 |
| 26 个扩展入口 | 105 / 105 | 5,829 / 5,829 条实例 |
| 14 个 Cube 入口 | 68 / 68 | 4,473 / 4,473 条实例 |
| 2 个 FP16 混合入口对 | 72 / 72 | 581 / 581 条实例 |
| 2 个 BF16 混合入口对 | 72 / 72 | 581 / 581 条实例 |
| 4 个尾块混合入口对 | 75 / 75 | 1,304 / 1,304 条实例 |
| 2 个 INT8 混合入口对 | 73 / 73 | 655 / 655 条实例 |
| 21 个非对齐补充探针 | 32 / 32 | 1,889 / 1,889 条实例 |
| 1 个动态复制补充探针 | 44 / 44 | 102 / 102 条实例 |
| 4 个动态计算补充探针 | 48 / 48 | 422 / 422 条实例 |
| 1 个多向量拷贝补充探针 | 39 / 39 | 96 / 96 条实例 |
| 2 个位计数补充探针 | 50 / 50 | 247 / 247 条实例 |
| 4 个前导零与尾随零计数探针 | 54 / 54 | 425 / 425 条实例 |
| 2 个原生 i64 零计数探针 | 54 / 54 | 227 / 227 条实例 |
| 2 个短向量补充探针 | 48 / 48 | 190 / 190 条实例 |
| 4 个双向量展开探针 | 49 / 49 | 434 / 434 条实例 |
| 3 个 VF 偏移补充探针 | 38 / 38 | 234 / 234 条实例 |
| 2 个 Scatter 补充探针 | 37 / 37 | 159 / 159 条实例 |
| 1 个 16 位 Gather 补充探针 | 34 / 34 | 80 / 80 条实例 |
| 1 个 BF16 往返补充探针 | 32 / 32 | 70 / 70 条实例 |
| 1 个 INT32 往返补充探针 | 32 / 32 | 70 / 70 条实例 |
| FP32 和 FP16 乘加共 4 个探针 | 41 / 41 | 302 / 302 条实例 |
| 20 个整数逻辑及比较算子 | 55 / 55 | 1,456 / 1,456 条实例 |

122 组样本全部通过 O2 编译。沿导出入口的函数引用递归追踪，包括作为指针参数传递的 VF 函数，可到达 135 / 143 种 HIVM 内建调用和 6,008 / 6,064 个静态调用点。该统计不分析基础块是否可达，也不代表实际执行次数。

旧口径只排除了未引用的 SIMT 函数，得到 138 / 143 种。其中 vldus.post.v64f32、vstus.post.v64f32 和 vstas 仅出现在两个未引用的 VF 函数中。另外五种仅出现在未引用的 SIMT 函数中，分别是 get.BLOCK.DIM.Y、get.TID.X、get.TID.Y、shfl.idx.i32 和 sync.workitems。

非对齐读写另用 21 组构造的内联 IR 激活 vldus.post.v64f32、vstus.post.v64f32 和 vstas。另有 1 组动态拷贝、4 组动态计算、1 组多向量拷贝、2 组位计数、6 组零计数、2 组短向量、4 组双向量展开、3 组 VF 偏移、2 组 Scatter、1 组 16 位 Gather、1 组 BF16 往返、1 组 INT32 往返、2 组 FP16 乘加 和 2 组 FP32 乘加 构造样本。53 组补充探针全部通过 O2 编译。与原始样本合并后入口可达 138 / 143 种，原始 122 组样本单独统计仍为 135 / 143。两者都只说明实际覆盖的静态调用形式。

浮点转换登记了 22 个 VCVTFF 编码模板。04 观测集里，E8M0 转 FP32 仍有一个编码未往返，FP32 或 FP16 转 E8M0 的部分模式与反向转换共享编码，暂未登记这两个方向。FP8 的字段验证只覆盖编解码。原生 FP16 和 BF16 往返另有 [40 组毕昇指令对照](isa-cvt-modes.tsv)，独立于上表分母。

## 事件、数据搬运与归约

新增 44 个编码模板，在固定的 364,373 个不同编码中多通过 12,897 个。完整往返的指令形式增加 167 种，其中 128 种来自 HSET_FLAG、HWAIT_FLAG 及其立即数版本的流水线后缀组合。每个模板的多个后缀共用同一套编码逻辑。OPP 代表样本中增加 23 种完整往返的形式，仍有 65 种至少一个代表编码未通过。OPP 剩余 187 个未通过的代表编码中包含反汇编未显示的非零位，例如 BAR.ALL 的 40e01a14。

- HSET_FLAG 与 HWAIT_FLAG 从位 10～13 取第一条流水线，从位 7～9 和 14 取第二条。立即数事件号为两位，寄存器事件号使用五位 X 寄存器编号。MIR 将同步操作视作调度屏障。
- ND_DMA_OUT_TO_UB、GATHER_OUT_TO_UB 和 SCATTER_UB_TO_OUT 读取四个 X 寄存器。VNCHWCONV 使用两个 VA 寄存器和一个 X 寄存器，仅 b8 可设置两个高半区选择位。VTRANSPOSE.b16 仅 6/289 个编码通过，保留位非零的样本继续拒绝。
- VBS32 和 VMS4V2 的第四个寄存器在第二个字中。RED 的 ADD、MIN、MAX 各覆盖 u32、s32、f16、f32 和 bf16。
- VF 新增 VLDS、VSTS、VSST 和 VSCATTER 的 b8、b16、b32 形式。VLDS 和 VSTS 的寄存器偏移与基址独立编码，后递增才写回基址。VSTS 的谓词是第五个操作数。
- 回归用例独立检查 OPP 机器字、依赖与越界拒绝。覆盖率脚本也逐条核对字段探针的 04 反汇编、原生解码名称与重新编码的字节。合成探针只用于离线验证。其中 VSCATTER.b16 和 VSCATTER.b32、VLDS 和 VSTS 另有 LLVM 选指及设备实测。其余新增形式仅验证编解码和依赖。

## RU 和 BC 启动指令

04 单位翻转探针显示 VF_RU 读取两个 X 寄存器，VFI_RU 和 VF_BC 各读取一个，VFI_BC 不读取 X 寄存器。立即数目标为当前启动指令的字节地址加上有符号 16 位偏移量的四倍。BC 两个附加字段的宽度分别为 2 位和 1 位，寄存器形式从位 11 和 13 开始，立即数形式从位 16 和 18 开始。

四种形式新增 134 条独立字段探针。原扫描中 VFI_RU 往返 512/512，VFI_BC 为 128/512，VF_RU 与 VF_BC 各为 16/512。其余样本含未建模位，继续拒绝。这里只验证启动字的编解码及 MIR 依赖，尚未启用 LLVM 自动选指或设备执行。

## 标量寄存器与控制指令

04 上有 10 个 MOVEMASK、264 个 MOVEVA、1,064 个 MOVX8 和 33 个 TRY_WAITI 不同编码，现均能往返。LOOP、LOOPI、ENDLOOP、BREAK、PRELOAD 和 NOP_PIPE 只登记操作数可解释的编码。未把反汇编器忽略的非零位作为可填写的操作数，故这些形式仍为部分支持。此处仅核对编解码，未从任意 LLVM 循环生成硬件循环。

## 操作数字段校验

原生编码表有 910 个模板。相同模板可以根据位域生成多个助记符。加入动态复制的 04 毕昇反汇编和两个跳转模板后，观测集增加 35 个不同编码，成功往返数增加 147。动态计算参考又增加 8 个不同编码，多向量拷贝参考增加 27 个，位计数参考增加 60 个，短向量参考增加 14 个，16 位 Gather 参考增加 10 个，BF16 和 INT32 往返参考各增加 1 个，双向量展开参考增加 2 个，FP32 乘加参考增加 3 个，零计数参考增加 28 个，原生 i64 零计数参考再增加 6 个，Scatter 参考增加 8 个，VF 偏移参考增加 21 个，均可成功往返。SJUMP 为 72/875，SJUMPI 为 43/231。两者均为部分支持，未放宽未知位。还有 171 种形式部分往返，137 种形式没有成功样本。

04 向量寄存器与跳转探针独立于上表。包含 128 个 SJUMP 寄存器编码、100 个运算与循环寄存器探针，以及 92 条位域探索记录。前两组按 04 操作数核对机器字和 MIR 的源寄存器集合。末组只对 SJUMPI 核对相对 PC 的目标，不将 FORK 等探索记录算作支持。

04 字段反汇编记录包含 1,662 条标量、271 条 64 位双字指令和 2,176 条向量探针。按字段分别改变单个位并检查边界值，流水线字段测试 0 至 10。核对 PC、位宽、机器字、助记符、寄存器类别和操作数顺序。全部 4,109 条通过 04 的 llvm-objdump 和本地原生往返校验。该组独立回归数据未加入上表分母。

- VF 新增谓词、标量访存和 Gather 的寄存器或立即数形式。PLDI 和 PSTI 的有符号偏移宽 8 位，SLDI 和 SSTI 的有符号偏移宽 10 位。寄存器偏移的位域与地址基址一样压缩编码。16 种 SMEM_BAR 方向仅接受规范编码，反汇编未显示的非零位仍不支持。SNOP 和新增的 21 种访存形式在当前采样集上完整往返。
- 新增 ADRP、INSERTI、SBCNT0/1、SFF0/1、SFLBITS、STI_IO 的 8、16 和 64 位形式、TRAP 和 MARK_NOP。ADRP 使用有符号 16 位页偏移，反汇编器将其乘以 4096。INSERTI 的位置字段由位 12～16 和位 22 拼接。ADRP 和 INSERTI 分别通过 8,304 和 4,121 个采样编码。对未打印的非零位继续保守拒绝。
- 标量模板增加原子算术与存储、跨核与块内同步、缓冲区获取和释放。同步模板名称中的 _V 仍由主核发射。
- 向量模板增加谓词逻辑、交织和打包。部分 PAND 被打印为 PMOV。04 能解出 VDINTLV.b64，但拒绝 VINTLV.b64，后者没有注册。
- VF_SIMT 的 516 个已观测启动字全部往返成功。部分活跃调用通过[语义转换](native.md#simt-调用)生成向量或标量指令。SIMT 函数体的原生编码仍未支持。

用以下命令在 04 离线复核字段。探针仅供反汇编，禁止上卡执行。

```sh
python3 -B tools/check_isa_fields.py --emit build/fields
for d in scalar scalar64 vector; do
  llvm-objdump -d "build/fields/$d.o" >"build/fields/$d.asm" || exit 1
done
python3 -B tools/check_isa_fields.py --check build/fields --report build/fields.tsv
cmp docs/isa-fields.tsv build/fields.tsv
```

## 复现

在已加载 CANN 的 04 环境中运行。下列流程只调用离线工具，完整 OPP 扫描可能耗时较长。采用新目录保存每轮结果。

```sh
python3 -B tools/isa_sweep.py --profile wide --rows --out build/wide
cut -f1-4 build/wide/mnemonics.tsv > docs/isa-wide.tsv
gzip -dc build/wide/rows.tsv.gz | awk -F '\t' 'BEGIN{OFS="\t"} $4=="decoded"{print $1,$5,$3}' | gzip -n > build/isa-words.tsv.gz
nice -n 12 bash tools/opp_scan.sh "$ASCEND_HOME_PATH/opp" build/opp-scan
python3 tools/opp_summary.py build/opp-scan > build/opp.tsv
python3 -B tools/opp_verify.py build/opp.tsv > docs/isa-opp.tsv
```

更新库内核清单时，在 04 的测试目录内对指定入口执行下列命令。脚本拒绝重复、缺失及未登记的内核。常规统计直接使用已汇总的清单。

```sh
llvm-objdump -d build/full/*/kernel.o build/extra-full/*/kernel.o > build/library.asm
python3 -B tools/library_inventory.py build/library.asm > build/library.tsv && cp build/library.tsv docs/isa-library.tsv
python3 -B tools/library_inventory.py --extended build/activation-full/*/ref.asm build/typed-full/*/ref.asm > build/extended.tsv && cp build/extended.tsv docs/isa-extended.tsv
python3 -B tools/library_inventory.py --cube build/cube-full/*/ref.asm build/cubes-full/*/ref.asm build/cubet-full/*/ref.asm build/cubed-full/*/ref.asm build/cube12/*/ref.asm > build/cube.tsv && cp build/cube.tsv docs/isa-cube.tsv
python3 -B tools/library_inventory.py --mixed build/cubek2-full/*/ref.asm > build/mix.tsv && cp build/mix.tsv docs/isa-mixed.tsv
python3 -B tools/library_inventory.py --bf16-mixed build/cubeb-full/*/ref.asm > build/bf16.tsv && cp build/bf16.tsv docs/isa-bf16-mixed.tsv
python3 -B tools/library_inventory.py --tail-mixed build/cubetail-full/*/ref.asm > build/tail.tsv && cp build/tail.tsv docs/isa-tail-mixed.tsv
python3 -B tools/library_inventory.py --int8-mixed build/cubei8-full/*/ref.asm > build/int8.tsv && cp build/int8.tsv docs/isa-int8-mixed.tsv
```

非对齐探针按复现步骤生成 docs/isa-unaligned.tsv。

本地按[原生构建](native.md)生成编译器和 instruction-roundtrip，按库测试说明准备 build/survey 的探针和参考反汇编，另准备 build/{full,extra-full,activation-full,typed-full,integer-full} 的内联 IR 和 Cube 样本。每次重新编译 92 个单入口样本和 10 对混合模块（FP16、BF16 各两对，另有四对浮点尾块和两对 INT8 尾块），其中三个固定网格入口使用与启动配置一致的 `--cube-grid-x`，内建种类按成功样本中出现的调用去重并排除未引用 SIMT 函数。该项仅描述样本中的调用，不能证明所有参数组合均可选择。在同一版清单与机器字缓存上执行下列命令。结果写入 docs/isa-status.tsv，时间和上次测量保存在 build/instruction-coverage.json。清单或缓存不匹配时统计会中止。

```sh
python3 -B tools/instruction_coverage.py
```
