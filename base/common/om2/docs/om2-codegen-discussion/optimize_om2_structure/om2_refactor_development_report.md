# OM2 Codegen 重构开发报告

本文档记录 `base/common/om2/docs/optimize_om2_structure/` 下重构方案在实际开发中的落地情况。

目标不是重复设计文档，而是持续回答下面几个实现问题：

1. 当前 Step 改了什么
2. 这些改动和旧实现是怎样达成等价的
3. 等价性的直接证据是什么
4. 通过哪些命令和哪些 UT/ST 做回归验证
5. 当前还保留了哪些风险、哪些点后续 Step 还需要继续验证

后续每完成一个 Step，都在本文档追加一节，保持固定结构，便于代码审查、回溯和后续 agent 接力。

---

## 0. 报告维护规则

### 0.1 适用范围

本文档覆盖 `om2/codegen` 重构过程中已经落地并提交的 Step。

当前已覆盖：

- `Phase 0 / Step 0`
- `Phase A / Step 1`
- `Phase A / Step 2`
- `Phase A / Step 3`
- `Phase A / Step 4`
- `Phase A / Step 5`
- `Phase A / Step 6`
- `Phase A / Step 7`
- `Phase A / Step 8`
- `Phase A / Step 9`

### 0.2 每节固定记录项

每个 Step 统一记录以下内容：

- 对应提交
- 涉及文件
- 本 Step 目标
- 与旧逻辑的关系
- 等价性结论
- 证据
- 验证命令
- 当前测试看护
- 剩余风险 / 后续关注点

### 0.3 说明

- 对于纯骨架型 Step，不存在“业务逻辑等价”时，会明确写成“本 Step 不涉及业务迁移，只验证不破坏旧路径”。
- 对于存在多次修正的 Step，以**最终有效提交**为准，同时在“修订历史”里记录中间修正。
- 所有测试结论均以**实际执行命令和结果**为准，不使用推断式表述。

---

## 1. Phase 0 / Step 0：固定 golden baseline 与测试 helper

### 1.1 对应提交

- `c6acf26fa Phase 0 / Step 0: add om2 program golden helper`

### 1.2 涉及文件

- 修改 [program_generator_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/program_generator_unittest.cc)

### 1.3 本 Step 目标

建立后续重构的稳定回归基线，避免后面的 Step 因为测试入口分散而难以证明“最终 codegen 输出未变”。

### 1.4 与旧逻辑的关系

本 Step **不迁移业务逻辑**，只改测试基础设施。

核心动作是把原本分散在多个 UT 里的 program 构造和 emit 过程抽成统一 helper：

- `BuildFullProgram(...)`
- `EmitProgramFile(...)`
- `EmitAllProgramFiles(...)`

这样做的目的，是保证后续即使 `ProgramGenerator` 内部结构被拆成 `Om2DocumentBuilder + renderer`，测试仍然可以稳定地用“最终字符串输出”做对比。

### 1.5 等价性结论

本 Step 不改变 codegen 逻辑，不存在“新旧业务逻辑是否等价”的问题。

本 Step 的正确性标准是：

- helper 调用的仍然是现有 codegen 入口
- 原有 UT 结果不变

### 1.6 证据

直接证据有两类：

1. UT 仍然调用原有 codegen 生成路径，没有引入新业务分支。
2. `ProgramGeneratorUt` 的既有用例在 helper 抽取后保持通过。

### 1.7 验证命令

执行过：

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.GenerateMakefile_Ok:ProgramGeneratorUt/*.GenerateMakefile_Ok:*/ProgramGeneratorUt.GenerateMakefile_Ok/*:*/ProgramGeneratorUt/*.GenerateMakefile_Ok --gtest_color=no
```

### 1.8 当前测试看护

- `ProgramGeneratorUt.GenerateMakefile_Ok`
- 后续所有 `ProgramGeneratorUt.*` 都依赖这组 helper

### 1.9 剩余风险 / 后续关注点

- Step 0 只是搭建测试底座，不证明任一业务 Step 的语义等价。
- 真正的等价性证明从 `Phase A / Step 3` 开始才有意义。

---

## 2. Phase A / Step 1：新增 Semantic 数据结构

### 2.1 对应提交

- `adaa2b827 Phase A / Step 1: add om2 semantic data structures`

### 2.2 涉及文件

- 新增 [om2_model_semantic.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_semantic.h)

### 2.3 本 Step 目标

将设计文档中的 `Om2Document`、`*Semantic`、`*Contribution`、`TaskSemanticContribution` 等类型落成代码，建立后续 Builder 的数据承载面。

### 2.4 与旧逻辑的关系

本 Step **不迁移业务逻辑**，只新增类型定义。

旧逻辑仍然完全由 `ProgramGenerator` 和 `TaskCodeHandler` 驱动，新类型还没有进入实际 codegen 路径。

### 2.5 等价性结论

本 Step 不涉及业务逻辑替换。

可接受标准是：

- 新类型可以独立编译
- 不影响现有 `ProgramGenerator` 路径

### 2.6 证据

直接证据：

- 新增头文件后，代码库可正常编译
- 旧 UT 不需要修改即可继续通过

### 2.7 验证命令

该 Step 落地时以全量编译通过为准，未引入新的业务测试分支。

### 2.8 当前测试看护

- 主要依赖现有 `ProgramGeneratorUt.*` 作为不破坏旧路径的回归

### 2.9 剩余风险 / 后续关注点

- 这一阶段最大的风险不是行为变化，而是字段设计是否足够承载旧逻辑。
- 从 `Step 3` 开始，类型设计是否合理会开始接受业务语义检验。

---

## 3. Phase A / Step 2：新增 Om2DocumentBuilder 骨架

### 3.1 对应提交

- `b0d8ebef8 Phase A / Step 2: add om2 document builder skeleton`

### 3.2 涉及文件

- 新增 [om2_document_builder.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_document_builder.h)
- 新增 [om2_document_builder.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_document_builder.cc)
- 修改 `ProgramGenerator` 持有 `om2_doc_`

### 3.3 本 Step 目标

把 `Om2DocumentBuilder` 调用链接入 `ProgramGenerator::Init()`，但先只做 stub，不改变旧 codegen 的消费路径。

### 3.4 与旧逻辑的关系

本 Step 仍然**不替换旧逻辑**。

只是把新的语义提取入口挂到初始化阶段，让后续 Step 可以逐项把旧逻辑搬进去。

旧 codegen 仍然直接读：

- `runtime_param_`
- `model_io_offsets_`
- `func_handle_indices_`
- `args_info_`
- `TaskDistributionContext`

### 3.5 等价性结论

本 Step 的要求是：

- builder 接入后不改变现有输出
- `Init()` 能稳定跑通

### 3.6 证据

直接证据：

- builder 的各子函数先返回 `SUCCESS`
- `ProgramGenerator` 仍然使用旧路径产物
- 现有 `ProgramGeneratorUt.*` 无回归

### 3.7 验证命令

该 Step 以编译通过和旧 UT 无回归为准。

### 3.8 当前测试看护

- `ProgramGeneratorUt.*`

### 3.9 剩余风险 / 后续关注点

- 从这一步开始，`om2_doc_` 已经进入运行时上下文，后续每个 `Build*` 都需要证明“提取结果是否和旧逻辑一致”。

---

## 4. Phase A / Step 3：实现 ModelInfo 和 RuntimeResource 语义

### 4.1 对应提交

- `1131de204 Phase A / Step 3: implement model info and runtime semantic`
- `3a953f8d3 Phase A / Step 3: strengthen runtime semantic coverage`

### 4.2 涉及文件

- 修改 [om2_document_builder.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_document_builder.cc)
- 新增/修改 [om2_document_builder_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/om2_document_builder_unittest.cc)

### 4.3 本 Step 目标

把模型名和 runtime attr 读取逻辑搬到：

- `BuildModelInfo`
- `BuildRuntimeResource`

### 4.4 旧逻辑来源

旧语义来自 [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) 中：

- `ProgramGenerator::InitRuntimeParams()`
- `ProgramGenerator::Init()`

旧逻辑读取的字段有：

- `GeModel::GetName()`
- `ATTR_MODEL_MEMORY_SIZE`
- `ATTR_MODEL_WEIGHT_SIZE`
- `ATTR_MODEL_STREAM_NUM`
- `ATTR_MODEL_NOTIFY_NUM`
- `ATTR_MODEL_EVENT_NUM`
- `ATTR_MODEL_LABEL_NUM`

### 4.5 等价性结论

`Step 3` 当前结论是：

**和旧逻辑一致。**

原因：

1. 输入源一致：都读同一个 `GeModel`
2. 字段集合一致：无缺项
3. 默认值语义一致：都使用 `(void)AttrUtils::GetInt(...)`，属性缺失时保留默认值
4. 映射关系一致：旧 `runtime_param_` 与新 `doc.runtime` 一一对应

### 4.6 证据

#### 4.6.1 代码级证据

新代码在 [om2_document_builder.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_document_builder.cc) 中直接平移了旧 attr 读取逻辑。

#### 4.6.2 测试级证据

新增了 Builder 白盒 UT：

- `BuildRuntimeSemantic_Aicore_Ok`
- `BuildRuntimeSemantic_WithNotifyEventLabel_Ok`

其中第二个用例专门覆盖旧逻辑中容易漏掉的：

- `notify_num`
- `event_num`
- `label_num`

非零场景。

### 4.7 验证命令

执行过：

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.* --gtest_color=no
```

### 4.8 当前测试看护

- `Om2DocumentBuilderUt.BuildRuntimeSemantic_Aicore_Ok`
- `Om2DocumentBuilderUt.BuildRuntimeSemantic_WithNotifyEventLabel_Ok`
- `ProgramGeneratorUt.*`

### 4.9 剩余风险 / 后续关注点

- 当前只证明“提取结果和旧 attr 读取一致”
- 还没有证明后续消费点全部切到 `om2_doc_.runtime` 时行为不变，这属于后续 Phase B 的责任

---

## 5. Phase A / Step 4：实现 ModelIo 语义

### 5.1 对应提交

最终有效提交：

- `30a4d2c2d Phase A / Step 4: follow model introduction io index ordering`

修订历史：

- `bdf7a25fa Phase A / Step 4: implement model io semantic`
- `7b52a491c Phase A / Step 4: preserve model io attr index semantics`
- `5d2730eb2 Phase A / Step 4: align model io ordering with attr index`

### 5.2 涉及文件

- 修改 [om2_document_builder.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_document_builder.cc)
- 修改 [om2_document_builder_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/om2_document_builder_unittest.cc)

### 5.3 本 Step 目标

提前提取：

- `input_count / output_count`
- `io_offsets`
- `entries`
- `sorted_io_addr_offsets`

并把 input 的 index 语义统一收敛到 `ModelIntroduction::Init()` 的规则。

### 5.4 旧逻辑来源

这一块旧逻辑分散在三个位置：

- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc#L37) `AppendDataNodeMemcpyCode`
- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc#L100) `CollectRunMemcpyCode`
- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc#L288) `SortModeIoAddrOffsets`

另外，input index 的真实语义参考：

- [model_introduction.cc](/home/xiezhengkai/gitcode/ge/base/common/model/model_introduction.cc#L25) `ModelIntroduction::Init()`

其规则是：

```cpp
uint32_t tmp_index = data_index++;
if (AttrUtils::GetInt(op_desc, ATTR_NAME_INDEX, tmp_index)) {
}
input_op_list_[tmp_index] = op_desc;
```

即：

- 默认 index 按计算图顺序递增
- 有 `ATTR_NAME_INDEX` 就覆盖默认值
- 最终按 index 组织 input 语义

### 5.5 等价性结论

`Step 4` 当前结论是：

**在 input/output model io 语义提取上，与旧逻辑达成一致。**

这里的“一致”包含两层：

1. `CollectRunMemcpyCode` 相关的运行时 I/O 采集语义
2. `ModelIntroduction::Init()` 所定义的 input index 语义

### 5.6 证据

#### 5.6.1 代码级证据

`BuildModelIo()` 当前规则：

- 遍历 `compute_graph->GetDirectNode()`
- Data 节点的默认 index 按访问次序增长
- 如有 `ATTR_NAME_INDEX`，用其覆盖默认 index
- 最终按 `index` 排序输入侧
- output 保持 `NetOutput` 展开顺序

这与 `ModelIntroduction::Init()` 的“默认图顺序 + attr 覆盖”一致。

#### 5.6.2 UT 级证据

新增/强化了 Builder 白盒 UT：

- `BuildModelIoSemantic_Aicore_Ok`
- `BuildModelIoSemantic_WithoutDataAttrIndex_Ok`
- `BuildModelIoSemantic_ReorderedDataAttrIndex_Ok`

覆盖了三类关键场景：

1. 普通静态场景
2. 缺失 `ATTR_NAME_INDEX` 时不报错，按默认图顺序 fallback
3. 图顺序和 `ATTR_NAME_INDEX` 反序时，最终仍按最终 index 组织

### 5.7 验证命令

执行过：

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
```

验收结果：

- `Om2DocumentBuilderUt.*`：通过
- `ProgramGeneratorUt.*`：通过

### 5.8 当前测试看护

- `Om2DocumentBuilderUt.BuildModelIoSemantic_Aicore_Ok`
- `Om2DocumentBuilderUt.BuildModelIoSemantic_WithoutDataAttrIndex_Ok`
- `Om2DocumentBuilderUt.BuildModelIoSemantic_ReorderedDataAttrIndex_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForDynamicIo_Ok`
- 其他 `ProgramGeneratorUt.*`

### 5.9 剩余风险 / 后续关注点

- 当前证明的是“语义提取正确”
- 等到后续消费点真正切到 `doc.model_io` 时，还需要再做一次“消费语义不变”的验证

---

## 6. Phase A / Step 5：实现 ConstInput 语义

### 6.1 对应提交

最终有效提交：

- `5c8b2862b Phase A / Step 5: preserve legacy const input traversal`
- `1161bb7ef Phase A / Step 5: share builder op lookup cache`

早期提交：

- `8104c3072 Phase A / Step 5: implement const input semantic`

### 6.2 涉及文件

- 修改 [om2_document_builder.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_document_builder.cc)
- 修改 [om2_document_builder_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/om2_document_builder_unittest.cc)

### 6.3 本 Step 目标

把 const input 的提取前移到 Builder，但必须严格保持旧 `ProcessLoadTask + GenConstInputs` 的遍历语义。

### 6.4 旧逻辑来源

旧逻辑来自：

- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc#L801) `GenConstInputs(...)`
- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc#L1298) `ProcessLoadTask(...)`

旧语义不是“扫描整张图所有节点”，而是：

1. 按 `model_task_def->task(i)` 顺序遍历 task
2. 通过 `task_generator->ParseOpIndex(task_def)` 找到 task 对应的 `op_desc`
3. 只对这个 `op_desc` 执行 const input 提取
4. 以 `data_offset` 去重
5. 按首次命中顺序分配 `const_0 / const_1 / ...`

### 6.5 等价性结论

`Step 5` 当前结论是：

**已经按旧语义修正到等价。**

这里特别说明，早期实现有过一版“直接扫 `GetAllNodes()`”的写法，这不够严格，因为：

- 扫描范围和旧逻辑不同
- `const_N` 的命名顺序来源也不同

最终版本已经改成按 task 顺序遍历，严格对齐旧路径。

另外，为了避免 `Step 5`、`Step 6`、后续 `BuildTaskSemantics` 重复构建
`op_index -> op_desc` 映射，builder 内部进一步补充了共享构建期缓存：

- `op_desc_by_index_`
- `BuildOpDescLookup(...)`

它的定位是 builder 内部的“构建期 lookup cache”，相当于把旧 `ProgramGenerator`
中 `PrepareGraphData` 里最核心、最可复用的那一部分能力前移并集中化，而不是散落在每个
`Build*` 中各做一遍。

### 6.6 证据

#### 6.6.1 代码级证据

当前 `BuildConstInputs()` 的提取顺序是：

1. 取 `model_task_def`
2. 按 task 顺序遍历
3. 用 `ParseOpIndex()` 找到 `op_desc`
4. 通过 `CollectConstInputsFromOp(...)` 按旧 `GenConstInputs` 规则提取

因此以下关键语义与旧逻辑一致：

- 遍历范围：task-backed op，而不是全图所有 node
- 遍历顺序：task 顺序
- 输入判断：`GetIsInputConst()`
- 空指针处理：`tensor_desc == nullptr` 时跳过
- offset 提取：`TensorUtils::GetDataOffset()`
- 去重键：`data_offset`
- 命名：首次命中顺序决定 `const_N`

同时，`BuildConstInputs()` 不再在函数内重新扫描 `GetAllNodes()` 构建局部 lookup，而是复用
builder 级别的 `op_desc_by_index_`。这使得它和后续 `BuildKernelRegistry()`、`BuildTaskSemantics()`
共享同一份图索引准备结果，更接近旧实现“先准备、后多处消费”的结构。

#### 6.6.2 UT 级证据

新增/强化了两类 Builder UT：

- `BuildConstInputs_Ok`
- `BuildConstInputs_FollowsTaskOrder_Ok`

其中第二个用例不是“拍脑袋假设 task 顺序”，而是在测试中**直接按旧 `ProcessLoadTask + GenConstInputs` 语义复算一份 legacy 结果**，再逐项对比：

- `weight_offset`
- `var_name`

这使得它成为当前 Step 5 最直接的等价性证据。

### 6.7 验证命令

执行过：

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
```

验收结果：

- `Om2DocumentBuilderUt.*`：`8/8` 通过
- `ProgramGeneratorUt.*`：`7/7` 通过

### 6.8 当前测试看护

- `Om2DocumentBuilderUt.BuildConstInputs_Ok`
- `Om2DocumentBuilderUt.BuildConstInputs_FollowsTaskOrder_Ok`
- 全部 `ProgramGeneratorUt.*`

### 6.9 剩余风险 / 后续关注点

- 当前 `ProgramGenerator` 里仍保留了 semantic 与 legacy offset 集合的一致性断言
- 真正完全去掉 legacy const input 路径，要等后续消费点切换完成后再做
- `op_desc_by_index_` 已经被提升为 builder 公共缓存，后续 `Step 6+` 不应再重复构建同类局部 map

---

## 7. Phase A / Step 6：实现 KernelRegistry 语义

### 7.1 对应提交

- 待本次 Step 6 提交后补充

### 7.2 涉及文件

- 修改 [om2_document_builder.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_document_builder.cc)
- 修改 [om2_document_builder_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/om2_document_builder_unittest.cc)

### 7.3 本 Step 目标

把旧 `ProgramGenerator` 中 kernel binary registry 的构建逻辑前移到 `BuildKernelRegistry()`，并证明以下几项和旧逻辑一致：

- 遍历范围只来自 `model_task_def->task(i)`
- task 顺序与旧路径一致
- `ParseOpIndex(task_def)` 的使用方式一致
- AICore / AICPU 的去重 key 一致
- `func_handle_index` 分配顺序一致
- `runtime.kernel_bin_num` 与旧 `runtime_param_.kernel_bin_num` 一致

### 7.4 旧逻辑来源

旧语义主要来自 [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) 中：

- `GenBinRegisterCode(...)`
- `ProgramGenerator::GenRegisterKernelsImpl(...)`

旧逻辑关键点如下：

1. 按 `model_task_def->task(i)` 顺序遍历 task
2. 只处理 `RequireBinaryKernel(task_type)` 的 task
3. 使用 `task_code_handler->ParseOpIndex(task_def)` 找到 `op_index`
4. 再通过 `op_index -> op_desc` 找到真正的算子
5. AICore / AllKernel 路径按 `kernel_name` 去重
6. AICPU 路径按 `op_type + kernel_name` 去重
7. `func_handle_index` 使用当前 `func_handle_indices_.size()` 分配
8. 最终 `runtime_param_.kernel_bin_num = func_handle_indices_.size()`

### 7.5 等价性结论

当前 `BuildKernelRegistry()` 的最终实现和旧逻辑达成等价，结论依据如下：

- 遍历源一致：新实现仍然只按 `model_task_def->task(i)` 遍历，不扫描整图
- `op_index` 来源一致：继续复用 `task_generator->ParseOpIndex(task_def)`
- `op_desc` 查找方式一致：通过 builder 维护的 `op_desc_by_index_` 查找，对应旧 `FindOpDescByIndex(...)` 的语义
- AICore / AllKernel 去重 key 一致：`kernel_name`
- AICPU 去重 key 一致：`op_type + kernel_name`
- `func_handle_index` 分配方式一致：都按当前 map size 递增
- `kernel_bin_num` 赋值时机一致：都在 registry 构建完成后按最终 binary 数量回填

### 7.6 证据

#### 7.6.1 代码级证据

`BuildKernelRegistry()` 初版里存在一段“如果 task 遍历后还没有 binary，就回头扫描 `op_desc_by_index_`、读取 `_kernelname` attr 再补 registry”的 fallback。

这段逻辑在旧 `GenRegisterKernelsImpl()` 中不存在，会带来两个问题：

- 扫描范围从“task-backed op”扩展成了“所有能取到 `_kernelname` 的 op”
- 顺序来源变成 `unordered_map`，无法保证和旧 task 顺序一致

本次 Step 6 已删除该 fallback，保证 registry 的唯一来源仍然是 task 遍历。

#### 7.6.2 AICore 对照证据

`BuildKernelRegistry_Aicore_Ok` 不再只检查若干硬编码字段，而是：

1. 调 `BuildDocument(...)` 得到新的 `doc.kernel_registry`
2. 调 `BuildLegacyKernelRegistry(...)`，按旧 `GenRegisterKernelsImpl` 规则在 UT 中复算一份 legacy registry
3. 对比：
   - `binaries.size()`
   - `runtime.kernel_bin_num`
   - `func_handle_indices`
   - 第一个 `KernelBinaryRecord` 的关键字段

这样可以直接证明：AICore registry 的顺序、key 和 binary 记录内容都和旧语义一致。

#### 7.6.3 AICPU 对照证据

`BuildKernelRegistry_Aicpu_Ok` 采用同样方式复算 legacy registry。

这个用例还额外暴露并验证了一个重要旧语义：

- 当前 fake model 中两个 AICPU task 的 `kernel_name` 都是 `"name"`
- 两个 task 的 `op_type` 都是 `"Add"`
- 因此旧逻辑的 AICPU 去重 key `op_type + kernel_name` 都是 `"Addname"`
- legacy registry 只应保留 1 条 binary 记录

新 builder 输出与 legacy 复算结果一致，说明 AICPU 去重 key 没有偏移。

#### 7.6.4 ProgramGenerator 黄金 UT 证据

虽然 Step 6 目前还没有把 `ProgramGenerator` 的消费点整体切到 `doc.kernel_registry`，但 `ProgramGeneratorUt.*` 全量通过，说明本 Step 没有破坏现有 codegen 路径，也为后续切换保留了输出基线。

### 7.7 验证命令

本 Step 实际执行并通过：

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
```

验收结果：

- `Om2DocumentBuilderUt.*`：`9/9` 通过
- `ProgramGeneratorUt.*`：`7/7` 通过

说明：

- 测试日志里存在 `gcov` 覆盖率文件时间戳提示，不影响用例结果判定
- 在 Step 6 调整过程中，曾出现“新增 builder UT 先跑到旧二进制”的现象；最终结果以上述重新编译完成后的复跑为准

### 7.8 当前测试看护

直接看护 `BuildKernelRegistry()` 的用例：

- `Om2DocumentBuilderUt.BuildKernelRegistry_Aicore_Ok`
- `Om2DocumentBuilderUt.BuildKernelRegistry_Aicpu_Ok`

间接回归看护：

- `ProgramGeneratorUt.GenerateMakefile_Ok`
- `ProgramGeneratorUt.GenerateResourcesSource_Ok`
- `ProgramGeneratorUt.GenerateInterfaceHeader_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSource_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSource2_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForAicpu_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForDynamicIo_Ok`

### 7.9 剩余风险 / 后续关注点

- 当前 Step 6 证明的是“registry 语义提取”和旧逻辑等价，还没有证明所有消费点都已经切到 `doc.kernel_registry`
- `runtime.kernel_bin_num` 虽然已在 builder 中正确回填，但 `ProgramGenerator` 侧真正切换到 `om2_doc_.runtime` 要等后续消费点迁移 Step 完成
- 后面的 `BuildTaskSemantics()` 仍然会依赖 `op_desc_by_index_`，需要继续保持和旧 task 顺序的对齐，避免在 task family 语义提取阶段重新引入整图 fallback

---

## 8. 后续维护建议

## 8. Phase A / Step 7：将 task-specific semantic 收回到各 task handler

### 8.1 对应提交

- `8328a67d4 Phase A / Step 7: delegate task semantics to generators`
- `7618eec1e Phase A / Step 7: split fusion task semantics by generator`
- `7bb11f45a Phase A / Step 7: delegate contribution creation to task handlers`
- `Phase A / Step 7: keep task semantics in task handlers`（当前提交）

### 8.2 涉及文件

- 修改 [om2_document_builder.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_document_builder.cc)
- 修改 [om2_model_semantic.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_semantic.h)
- 修改 [task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/task_code_handler.h)
- 修改 [kernel_task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.h)
- 修改 [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc)
- 修改 [fusion_start_task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/fusion_start_task_code_handler.h)
- 修改 [fusion_start_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/fusion_start_task_code_handler.cc)
- 修改 [fusion_end_task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/fusion_end_task_code_handler.h)
- 修改 [fusion_end_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/fusion_end_task_code_handler.cc)
- 修改 [end_graph_task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/rts/end_graph_task_code_handler.h)
- 修改 [end_graph_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/rts/end_graph_task_code_handler.cc)
- 修改 [om2_document_builder_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/om2_document_builder_unittest.cc)

### 8.3 本 Step 目标

把 `model_task_def` 中的 task-specific semantic 从 `Om2Document` 顶层拿掉，改成由每个 task handler 自持，并由 `Contribute(...)` 直接更新全局构建游标：

- `MODEL_TASK_FUSION_START`
- `MODEL_TASK_FUSION_END`
- `MODEL_TASK_END_GRAPH`
- 其他当前还不进入 kernel semantic 细化的 supported task，统一先落在各自 handler/base stub 的内部 `StubTaskContribution`

同时保证：

- `TaskSemanticHeader` 中的 `task_type/op_index/op_name/op_type/stream_id` 与旧路径一致
- simple task / kernel task / stub task 的 contribution owner 都是各自 handler
- `next_args_table_index`、`next_host_args_offset`、`doc.aicpu_task_count` 仍由 builder 通过 context 传入，但实际 `++` 推进逻辑放在 handler 的 `Contribute(...)` 内
- `BuildTaskSemantics()` 不再保存 `doc.tasks`，只负责调度和准备公共 context

### 8.4 旧逻辑来源

这一块旧语义来自两类入口：

1. task 分发实现入口：
   - [fusion_start_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/fusion_start_task_code_handler.cc)
   - [fusion_end_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/fusion_end_task_code_handler.cc)
   - [end_graph_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/rts/end_graph_task_code_handler.cc)

2. kernel task 与 AICPU task 的公共处理入口：
   - [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc#L1298) `ProgramGenerator::ProcessLoadTask(...)`
   - [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc#L121) `KernelTaskCodeHandler::RenderDistribution(...)`

其中与 Step 7 直接相关的旧语义包括：

- `FusionStart/End` 的分发函数名和 runtime API 名
- `EndGraph` 的分发函数名和 runtime API 名
- task header 中的 `op_index/op_name/op_type/stream_id`
- AICPU task 的判定规则不是 `task_type == MODEL_TASK_KERNEL_EX`，而是 `kernel_type == AI_CPU`
- `aicpu_task_num_` 的累计发生在每个被识别为 AICPU 的 task 之后

### 8.5 等价性结论

`Step 7` 当前结论是：

**Simple task 的 task family 分类、header 信息、分发函数名/API 名，以及 AICPU task 计数口径已经和旧逻辑对齐；同时 task-specific 语义提取已经从单体 builder 收回到按 taskType 分发的兼容 `Contribute(...)` 接口。**

这里有一个中途修正点需要明确记录：

- Step 7 初版把 `is_aicpu/aicpu_task_count` 错误地绑到了 `MODEL_TASK_KERNEL_EX`
- 这和旧 `ProcessLoadTask()` 不一致，因为旧逻辑实际是按 `kernel_type == AI_CPU` 判定
- 当前最终实现已经改成统一复用 kernel type 判定，因此 AICPU 场景重新对齐

### 8.6 证据

#### 8.6.1 代码级证据

旧入口是：

- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc#L1298) `ProgramGenerator::ProcessLoadTask(...)`
- [fusion_start_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/fusion_start_task_code_handler.cc)
- [fusion_end_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/fusion_end_task_code_handler.cc)
- [end_graph_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/rts/end_graph_task_code_handler.cc)
- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc#L121) `KernelTaskCodeHandler::RenderDistribution(...)`

新入口是：

- [om2_document_builder.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_document_builder.cc#L295) `Om2DocumentBuilder::BuildTaskSemantics(...)`
- [task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/task_code_handler.h) `TaskCodeHandler::Contribute(...)`
- [task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/task_code_handler.h) `TaskCodeHandler::GetStubContribution(...)`
- [fusion_start_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/fusion_start_task_code_handler.cc) `FusionStartTaskCodeHandler::Contribute(...)`
- [fusion_start_task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/fusion_start_task_code_handler.h) `FusionStartTaskCodeHandler::GetTaskContribution(...)`
- [fusion_end_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/fusion_end_task_code_handler.cc) `FusionEndTaskCodeHandler::Contribute(...)`
- [fusion_end_task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/fusion_end_task_code_handler.h) `FusionEndTaskCodeHandler::GetTaskContribution(...)`
- [end_graph_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/rts/end_graph_task_code_handler.cc) `EndGraphTaskCodeHandler::Contribute(...)`
- [end_graph_task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/rts/end_graph_task_code_handler.h) `EndGraphTaskCodeHandler::GetTaskContribution(...)`
- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::Contribute(...)`
- [kernel_task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.h) `KernelTaskCodeHandler::GetTaskContribution(...)`

当前实现保持了以下旧语义：

1. 仍按 `model_task_def->task(i)` 顺序遍历 task 并调用对应 handler 的 `Contribute(...)`
2. `op_index` 仍来自 `task_generator->ParseOpIndex(task_def)`
3. `op_name/op_type` 仍通过 `op_index -> op_desc` 回查得到，并通过公共 helper `FillTaskSemanticHeader(...)` 填入各 handler 自己保存的 contribution header
4. `FusionStart/FusionEnd/EndGraph` 的 `distribute_func_name/runtime_api_name` 直接对应旧 generator 里的固定字符串
5. `FusionStart` 和 `FusionEnd` 已拆成两套独立的 semantic/contribution 类型，和当前 `TaskCodeHandler` 注册粒度保持一致，不再通过共享 `FusionBoundaryTaskSemantic` 混合承载
6. 不属于本阶段细化范围的其他 supported task 继续由 base `TaskCodeHandler` 持有 `StubTaskContribution`
7. `is_aicpu/aicpu_task_index/aicpu_task_count` 按 `kernel_type == AI_CPU` 累计，对齐旧 `ProcessLoadTask()`
8. `next_args_table_index`、`next_host_args_offset` 和 `doc.aicpu_task_count` 的更新逻辑已经从 builder 移到各 handler 的 `Contribute(...)` 内，builder 只负责通过 context 传入共享游标

这一步的关键修正点是：Step 7 初版虽然语义值基本正确，但实现归属仍然放在 `BuildTaskSemantics()` 内部。当前版本已改成“builder 调度，generator 兼容层负责 `Contribute(...)`”，与设计文档里“保留按 taskType 注册扩展点”的最终方向一致。

#### 8.6.2 UT 级证据

本 Step 新增并通过了两类 Builder UT：

- `BuildTaskSemantics_SimpleTasksAndStub_Ok`
- `BuildTaskSemantics_AicpuTaskCount_Ok`
- `BuildTaskSemantics_UsesGeneratorContribute_Ok`

这两条 UT 分别覆盖：

1. `FusionStart/FusionEnd/EndGraph/Stub` 的 handler 内部 contribution 分类是否正确，且 `FusionStart`/`FusionEnd` 分别落在各自独立的 contribution 类型上
2. `TaskSemanticHeader` 的 `task_type/stream_id/op_index/op_name/op_type` 是否按旧 task 解析结果填充
3. `FusionStart/FusionEnd/EndGraph` 的 `distribute_func_name/runtime_api_name` 是否与旧 generator 保持一致
4. AICPU 场景下：
   - `doc.aicpu_task_count` 是否与旧 `ProcessLoadTask()` 的累计次数一致
   - 每个 `KernelTaskContribution.semantic.is_aicpu` 是否为 true
   - `aicpu_task_index` 是否按旧路径的递增顺序分配
5. `BuildTaskSemantics()` 是否真正调用了 generator 的 `Contribute(...)`，而不是重新退回 builder 内嵌分支
6. UT 是否能通过 `task_generators[i]` 直接读取各 handler 内部保存的 contribution，而不再依赖 `doc.tasks[i]`

这里没有单独再写一份 `BuildLegacyTaskSemantics(...)` helper，原因是本 Step 的核心不是复杂聚合，而是：

- task family 到 semantic variant 的固定映射
- 固定字符串映射
- AICPU 判定口径

这些点更直接、更稳定的看护方式，就是对旧入口中的常量和判定规则做精确断言。

#### 8.6.3 ProgramGenerator 黄金 UT 证据

虽然 Step 7 还没有把 `ProgramGenerator` 的 task 分发消费点整体切到 handler 自持 semantic，但 `ProgramGeneratorUt.*` 全量通过，说明：

- 这一步新加的 task semantic 提取没有破坏现有旧路径
- golden baseline 仍然稳定，后续切换消费点时还有可对照的外部行为基线

### 8.7 验证命令

本 Step 实际执行并通过：

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.BuildTaskSemantics_UsesGeneratorContribute_Ok --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
```

验收结果：

- `Om2DocumentBuilderUt.BuildTaskSemantics_UsesGeneratorContribute_Ok`：`1/1` 通过
- `Om2DocumentBuilderUt.*`：`17/17` 通过
- `ProgramGeneratorUt.*`：`7/7` 通过

说明：

- `ProgramGeneratorUt.*` 末尾仍有 `gcov` 时间戳覆盖提示，不影响 gtest 结果判定
- Step 7 中途曾出现过一次 UT helper 误切到 factory 创建方式、导致 `task generator from type 0` 创建失败；最终结果以上述重新编译并复跑后的结果为准

### 8.8 当前测试看护

直接看护 `BuildTaskSemantics()` 的用例：

- `Om2DocumentBuilderUt.BuildTaskSemantics_SimpleTasksAndStub_Ok`
- `Om2DocumentBuilderUt.BuildTaskSemantics_AicpuTaskCount_Ok`
- `Om2DocumentBuilderUt.BuildTaskSemantics_UsesGeneratorContribute_Ok`

间接回归看护：

- `ProgramGeneratorUt.GenerateMakefile_Ok`
- `ProgramGeneratorUt.GenerateResourcesSource_Ok`
- `ProgramGeneratorUt.GenerateInterfaceHeader_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSource_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSource2_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForAicpu_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForDynamicIo_Ok`

### 8.9 剩余风险 / 后续关注点

- 当前 Step 7 只实现了 task family 的初步分类和 header 填充，`KernelTaskSemantic` 里的地址、args、launch 细节仍未搬运
- 当前 `Contribute(...)` 仍是挂在旧 `TaskCodeHandler` 上的兼容接口；后续 Step 17 还需要把它正式演进为 `TaskCodeHandler`
- 当前 `Om2Document` 已不再持有 per-task contribution，后续 Render 迁移需要围绕“handler 自持 semantic”展开，而不是重新引入 `doc.tasks`
- 后续 Step 不应朝“单体 Builder 吞并所有 task-specific 逻辑”的方向继续演化。正确终态应为：保留按 `ModelTaskType` 注册的 task handler，并拆成 `ParseOpIndex + Contribute + RenderDistribution + RenderDistHelper`
- `FusionStart/FusionEnd/EndGraph` 当前只是把固定分发 contract 前移，真正的 `RenderDistribution(...)` / `RenderDistHelper(...)` 切换仍在后续 Step
- `StubTaskContribution` 目前是过渡承接方案，后续如果某类 task 要进入正式 semantic family，需要在后续 Step 单独展开

---

## 9. Phase A / Step 8：提取 Kernel 地址语义

### 9.1 对应提交

- `Phase A / Step 8: extract kernel address semantics`

### 9.2 涉及文件

- 修改 [task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/task_code_handler.h)
- 修改 [om2_document_builder.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_document_builder.h)
- 修改 [om2_document_builder.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_document_builder.cc)
- 修改 [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc)
- 修改 [om2_document_builder_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/om2_document_builder_unittest.cc)

### 9.3 本 Step 目标

把 kernel family 里最核心的地址解析逻辑前移到 `Contribute(...)`，为后续 Step 9/10 的 args table、launch/AICPU 语义提取打基础。

本 Step 的直接产物是：

- `KernelTaskSemantic.input_addrs`
- `KernelTaskSemantic.output_addrs`
- `KernelTaskSemantic.workspace_addrs`

### 9.4 旧逻辑来源

本 Step 对齐的旧入口主要有三组：

1. 图级输入边与变量名传播准备
   - [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `BuildOpInputEdges(...)`

2. 地址解析核心逻辑
   - [om2_model_utils.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_utils.cc) `GetOrCreateInputVarName(...)`
   - [om2_model_utils.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_utils.cc) `BuildSingleInputAddrNode(...)`
   - [om2_model_utils.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_utils.cc) `GenInputAddrCode(...)`
   - [om2_model_utils.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_utils.cc) `GenOutputAddrCode(...)`
   - [om2_model_utils.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_utils.cc) `BuildSingleWorkspaceAddrNode(...)`
   - [om2_model_utils.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_utils.cc) `GenWorkspaceAddrsCode(...)`

3. kernel task 内部的旧调用顺序
   - [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `GenArgsCode(...)`

### 9.5 等价性结论

本 Step 当前结论是：**地址语义提取已经与旧 `Om2ModelUtils` 路径达成等价迁移**，但消费侧仍然还是旧 `ProgramGenerator` 路径，真正的 renderer 切换要放到后续 Step。

等价点主要体现在：

1. `op_id_to_input_edges` 的构建规则直接从旧 `BuildOpInputEdges(...)` 平移到 builder 内部共享缓存，没有改扫描口径。
2. input/output/workspace 三类地址的提取分支、校验逻辑、变量名命名规则都沿用了旧 `Om2ModelUtils` 的判断规则。
3. kernel task 的地址提取顺序与旧 `GenArgsCode(...)` 一致：
   - AICore / all-kernel：`workspace -> input -> output`
   - AICPU：`input -> output`
4. `GetOrCreateInputVarName(...)` 的跨 task 输出变量名传播副作用，仍然通过共享的 `op_id_to_input_edges` 保留下来，没有在 Step 8 提前改成新的纯预计算算法。

### 9.6 证据

#### 9.6.1 代码级证据

新入口已经变成：

- [om2_document_builder.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_document_builder.cc) `BuildOpInputEdges(...)`
- [om2_document_builder.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_document_builder.cc) `BuildTaskSemantics(...)`
- [om2_model_utils.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_utils.cc) `BuildInputAddrSemantics(...)`
- [om2_model_utils.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_utils.cc) `BuildOutputAddrSemantics(...)`
- [om2_model_utils.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_utils.cc) `BuildWorkspaceAddrSemantics(...)`
- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `Contribute(...)`

其中：

- `BuildOpInputEdges(...)` 直接复用了旧图扫描逻辑，仍然按 `NodeUtils::GetInputEdges(...)` 建 `input_op_ids/input_anchor_indices/output_var_names`
- `TaskSemanticContributeContext` 新增了
  - `runtime`
  - `model_io`
  - `weight_offset_to_varname`
  - `op_id_to_input_edges`
  这些都是旧 `TaskDistributionContext` 地址生成所需字段的只读/共享版本
- `KernelTaskCodeHandler::Contribute(...)` 中的地址解析 helper 保留了旧逻辑里的关键语义：
- 当前通用地址解析 helper 已从 `kernel_task_code_handler.cc` 回收到 `om2_model_utils.cc`，`KernelTaskCodeHandler::Contribute(...)` 只保留调用顺序和结果组装，这样能够继续服务后续其他 task family 的复用需求，也更符合 `handler + utils` 的分层目标
- `Om2ModelUtils::Build*AddrSemantics(...)` 保留了旧逻辑里的关键语义：
  - const input 仍校验 `data_offset + tensor_size <= weight_size`
  - 非 const input 仍按 `input_offset` 和 `model_io_offsets` 区分普通地址 / model io 地址
  - output 仍保留 optional output 的空地址语义
  - workspace 仍按 `P2P/L1/UB/session-scope/HBM` 优先级决策内存类型

#### 9.6.2 Legacy 对照 UT 证据

本 Step 新增了两条关键 Builder UT：

- `Om2DocumentBuilderUt.BuildTaskSemantics_KernelAddrSemantic_Aicore_Ok`
- `Om2DocumentBuilderUt.BuildTaskSemantics_KernelAddrSemantic_ReusedUpstreamVar_Ok`

对应的 legacy 对照 helper 是：

- `BuildLegacyOpInputEdges(...)`
- `BuildLegacyKernelTaskAddrSemantics(...)`

这里的对照方式不是“重新猜测旧语义”，而是直接在 UT 里搭起一份旧的 `TaskDistributionContext`，再调用旧 `Om2ModelUtils::GenWorkspaceAddrsCode / GenInputAddrCode / GenOutputAddrCode`，把旧 `AddrGenInfo` 反解成可比对的 `AddrSemantic`，再与新 `KernelTaskSemantic` 做逐项比较。

因此这两条 UT 直接证明了：

1. 单个 AICore kernel task 的 input/output/workspace 地址语义与旧实现一致
2. 上游 output 变量名被下游 input 复用时，`symbol_hint` 与 `is_reused_from_upstream` 的结果与旧 `GetOrCreateInputVarName(...)` 路径一致

#### 9.6.3 旧 UT 回归证据

`ProgramGeneratorUt.*` 全量通过，说明 Step 8 引入的 builder/generator `Contribute(...)` 地址提取没有破坏旧 codegen 主路径。

### 9.7 验证命令

本 Step 实际执行并通过：

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
```

验收结果：

- `Om2DocumentBuilderUt.*`：`14/14` 通过
- `ProgramGeneratorUt.*`：`7/7` 通过

补充说明：

- `BuildConstInputs_Ok` 在 Step 8 初版曾失败，原因不是新逻辑误改，而是这个假模型原先只够覆盖 const input 提取，权重区大小不足以通过旧 `BuildSingleInputAddrNode(...)` 的范围校验。最终通过补大 const-input 测试模型的 weight buffer，使其满足旧语义约束。
- `gcov` 的时间戳覆盖提示仍存在，不影响 gtest 通过结论。

### 9.8 当前测试看护

直接看护 Step 8 的用例：

- `Om2DocumentBuilderUt.BuildTaskSemantics_KernelAddrSemantic_Aicore_Ok`
- `Om2DocumentBuilderUt.BuildTaskSemantics_KernelAddrSemantic_ReusedUpstreamVar_Ok`

相关回归用例：

- `Om2DocumentBuilderUt.BuildConstInputs_Ok`
- `Om2DocumentBuilderUt.BuildConstInputs_FollowsTaskOrder_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSource_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSource2_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForAicpu_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForDynamicIo_Ok`

### 9.9 剩余风险 / 后续关注点

- 当前 Step 8 仍沿用 `op_id_to_input_edges` 的跨 task 可变写入方式，只是把它前移到了 builder 共享上下文；真正的“纯预计算地址符号”重构仍在后续 Step。
- `BuildTaskSemantics()` 现在已经开始依赖较重的 kernel 地址解析，后续 Step 9/10 继续搬运 args table / launch 语义时，需要继续坚持 legacy 对照 UT 的做法，避免理解偏差。

---

## 10. Phase A / Step 9：提取 Kernel launch 和 ordered args 语义

### 10.1 对应提交

- `f31fbb43a Phase A / Step 9: extract kernel launch and args semantic`
- `e39be0a08 Phase A / Step 9: remove legacy context from args parsing`
- `da32e6f93 Phase A / Step 9: simplify kernel launch semantic fill`
- `6703b685f Phase A / Step 9: align args semantic helpers with legacy flow`
- `Phase A / Step 9: align helper parameter flow with legacy style`（当前提交）

### 10.2 涉及文件

- 修改 [task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/task_code_handler.h)
- 修改 [om2_document_builder.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_document_builder.cc)
- 修改 [kernel_task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.h)
- 修改 [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc)
- 修改 [om2_document_builder_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/om2_document_builder_unittest.cc)

### 10.3 本 Step 目标

把 kernel family 的以下语义从旧 `RenderDistribution()` 路径前移到 `Contribute(...)`：

- launch 参数
- func handle index
- ordered args 展开结果
- args table entry 的 `table_index / host_offset / args_size`
- args 内 model-io 地址在 host args 区的 offset

这一步做完后，`KernelTaskSemantic` 已经具备后续 `RenderDistribution(...)` 直接消费的 launch/args 语义基础。

### 10.4 旧逻辑来源

旧语义主要来自 [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) 中：

- `KernelTaskCodeHandler::AssembleLaunchKernelConfig(...)`
- `KernelTaskCodeHandler::GenArgsCode(...)`
- `KernelTaskCodeHandler::ParseArgsFormat(...)`
- `KernelTaskCodeHandler::GenArgsByArgsFormat(...)`
- `KernelTaskCodeHandler::AssembleShapeInfoAddrs(...)`
- `KernelTaskCodeHandler::AppendIoAddrNodes(...)`
- `KernelTaskCodeHandler::GetKernelTaskMeta(...)`
- `KernelTaskCodeHandler::AssembleAicpuArgsCode(...)`

旧消费链路是：

1. `ProgramGenerator::ProcessLoadTask(...)` 初始化 `TaskDistributionContext`
2. `KernelTaskCodeHandler::GenArgsCode(...)` 或 `AssembleAicpuArgsCode(...)` 推进 `args_info`
3. `RenderDistribution(...)` 读取 launch 配置和 `func_handle_indices`
4. `args_addr_nodes_ / input_addr_nodes_ / output_addr_nodes_` 共同决定最终分发调用的 ordered args 顺序

### 10.5 新代码入口

新语义现在由下面的入口负责：

- [om2_document_builder.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_document_builder.cc) `Om2DocumentBuilder::BuildTaskSemantics(...)`
- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::Contribute(...)`
- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::BuildOrderedArgValuesForAicore(...)`
- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::BuildOrderedArgValuesForAicpu(...)`

### 10.6 等价性结论

`Step 9` 当前结论是：

**launch 和 ordered args 语义已经和旧逻辑达成等价。**

理由分四层：

1. `launch` 语义仍直接对齐旧 `AssembleLaunchKernelConfig(...)`
2. `func_handle_index` 的 key 规则未变：
   - AICore / all-kernel：`kernel_name`
   - AICPU：`op_type + kernel_name`
3. AICore ordered args 仍按旧 args-format 解释结果展开：
   - `INPUT_INSTANCE / OUTPUT_INSTANCE`
   - `INPUT / OUTPUT`
   - `WORKSPACE`
   - `PLACEHOLDER`
   - `CUSTOM_VALUE`
   - `INPUT_DESC / OUTPUT_DESC`
4. AICPU 的 args table 占用和 host offset 推进语义保持旧 `AssembleAicpuArgsCode(...)` 规则，而不是误用 `GenArgsCode(...)`

### 10.7 证据

#### 10.7.1 代码级证据

- `Contribute(...)` 当前不再通过 `Om2LaunchKernelParam` 中转后再拷贝回 semantic，而是由 `BuildLaunchSemantic(...)` 直接把旧 `AssembleLaunchKernelConfig(...)` 的同等字段填进 `LaunchCallSemantic`。这一改动只消除了生产路径里的冗余中转，没有改 launch 语义来源。
- `Step 9` 最终版本已经去掉了生产路径里临时构造的 fake `TaskDistributionContext`。`ParseArgsFormat(...)` 现在直接吃 `OpDescPtr`，不再把 `AstContext / ArgsInfo / 空 map` 这类旧 AST/codegen 上下文硬带进 semantic 提取路径。
- AICore ordered args 的展开直接对齐旧 `GenArgsByArgsFormat(...)` 的分支顺序，没有重排；最新收敛版本进一步把实现结构重组为 `AppendOrderedArgsByFormat(...) + AppendShapeInfoOrderedArgs(...)` 两阶段，对应旧 `GenArgsByArgsFormat(...) + AssembleShapeInfoAddrs(...)`，但不再照搬 `AppendIoAddrNodes(...)` 这类 AST 副作用中心接口。
- 当前版本继续按旧 `KernelTaskCodeHandler` 的真实风格收敛 helper 参数面：
  - `context` 继续显式传递
  - `ArgsFormatInfo` 继续显式传递
  - `place_holder_var_index_`、`cust_value_var_index_`、`materialized_output_indices_` 这类共享构建态回到类成员
  - `KernelTaskSemantic` 的写入直接落到 `contribution_.semantic`
  这让 `AppendOrderedInputOutputByInstanceIndex(...)`、`AppendOrderedInputOutputRange(...)`、`AppendOrderedWorkspace(...)` 等 helper 的入参形态重新贴近旧 `GenInputOutputAddrByInstanceIndex(...)` / `GenInputOutputAddr(...)` / `GenWorkspaceAddr(...)` 的风格，而不是继续把共享状态摊成参数。
- `CUSTOM_VALUE` 的 index 推进也回到了旧 `cust_value_var_index_` 语义，不再误用 placeholder 计数器。
- 当前版本进一步把已经成为 handler 成员状态的对象从 helper 出参/入参里拿掉：
  - `BuildLaunchSemantic(...)` 直接写 `contribution_.semantic.launch`
  - `InitArgsTableEntry(...)` 直接写 `contribution_.semantic.args_table_entry`
  - `BuildOrderedArgValuesForAicore(...)` / `BuildOrderedArgValuesForAicpu(...)` 不再接收 `KernelTaskSemantic &`
  - 相应地，这几个 helper 不再保留 `const` 成员限定，因为它们现在直接修改当前 handler 持有的 semantic
  这一步仍然没有改 launch/args 语义，只是把“当前 task 自己的 semantic owner”贯彻得更彻底。
- `INPUT_DESC / OUTPUT_DESC` 场景保留了旧的两阶段语义：
  - 先放 level1 desc ptr
  - 再放 shape buffer 和被引用的 IO addr
- `CUSTOM_VALUE` 的 symbol 命名保留了旧 `GenCustomValue(...)` 的 quirks，没有自行重新命名。
- `args_table_entry.model_io_host_offsets` 的记录方式，仍然只在 `MemoryAppType::kModelIo` 场景下记录 host args 区内的偏移。

#### 10.7.2 Legacy 对照 UT 证据

在 [om2_document_builder_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/om2_document_builder_unittest.cc) 新增了：

- `BuildLegacyKernelLaunchAndArgsInfo(...)`
- `BuildTaskSemantics_KernelLaunchAndArgs_AicoreFormat_Ok`
- `BuildTaskSemantics_KernelLaunchAndArgs_DynamicIo_Ok`
- `BuildTaskSemantics_KernelLaunchAndArgs_Aicpu_Ok`

这组 UT 不直接相信新实现，而是：

1. 在测试中构建旧 `TaskDistributionContext`
2. 直接调用旧 `KernelTaskCodeHandler` 的 private 逻辑
3. 还原出 legacy 的 launch / ordered args / args_size / host_offset / model_io_host_offsets
4. 再和新的 `KernelTaskSemantic` 做字段级对比

其中 AICPU 用例专门修正并覆盖了一个容易误解的点：

- `GenArgsCode(...)` 只负责 AICPU 的 input/output 地址展开
- `args_sizes / args_offset / host_args_len` 的推进发生在旧 `AssembleAicpuArgsCode(...)`

因此 legacy helper 最终按旧语义显式补上这段副作用，保证对照结果与真实旧路径一致。

### 10.8 验证命令

实际执行过：

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.BuildTaskSemantics_KernelLaunchAndArgs_Aicpu_Ok --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
```

结果：

- `Om2DocumentBuilderUt.BuildTaskSemantics_KernelLaunchAndArgs_Aicpu_Ok`：`1/1` 通过
- `Om2DocumentBuilderUt.*`：`17/17` 通过
- `ProgramGeneratorUt.*`：`7/7` 通过

### 10.9 当前测试看护

- `Om2DocumentBuilderUt.BuildTaskSemantics_KernelLaunchAndArgs_AicoreFormat_Ok`
- `Om2DocumentBuilderUt.BuildTaskSemantics_KernelLaunchAndArgs_DynamicIo_Ok`
- `Om2DocumentBuilderUt.BuildTaskSemantics_KernelLaunchAndArgs_Aicpu_Ok`
- `ProgramGeneratorUt.*`

### 10.10 剩余风险 / 后续关注点

- 当前只完成了 launch 和 ordered args 语义前移，还没有把 AICPU args/ext-info 结构体语义全部前移。
- `args_table_entry.host_offset` 当前由 builder 统一推进，后续 Step 10 聚合 args table 时仍需继续验证“多 task 累加”的整体一致性。

## 10. Phase A / Step 10：实现 KernelTaskHandler::Contribute - AICPU 特有数据

### 10.1 目标

把旧 `AssembleAicpuArgsCode(...)` 里真正属于 per-task semantic 的两块数据前移到 handler：

- `aicpu_args`
- `aicpu_ext_info`

render/codegen 侧暂不切换，只先保证 handler 内语义与旧流程一致。

### 10.2 旧逻辑入口

- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::AssembleAicpuArgsCode(...)`
- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::InitAicpuTaskExtInfo(...)`
- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::ParseExtInfo(...)`

### 10.3 新逻辑入口

- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::BuildAicpuArgsSemantic(...)`
- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::BuildAicpuExtInfoSemantic(...)`
- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::Contribute(...)`

### 10.4 等价性说明

- `aicpu_args.args_buffer` 直接来自旧 `task_def.kernel().args()`
- `aicpu_args.args_size` 继续复用旧 `GetKernelTaskMeta(...)` 的 `args_size`
- `aicpu_ext_info` 仍然先复制 `task_def.kernel().kernel_ext_info()`，再调用旧 `InitAicpuTaskExtInfo(...)`
- `serialized_bytes` 保存的是经旧 `ParseExtInfo(...)` 处理后的 bytes
- `session_info_offset` 和 `total_len` 也保持旧口径
- `FWK_ADPT_EXT_ASYNCWAIT` 的处理口径已补齐为与 runtime 一致：在 contribute 阶段校验 `infoLen == sizeof(AsyncWait)` 后继续，不再误判为 unsupported

这一步没有改 `AicpuKernelTaskDistribute(...)` 的生成方式，只是把原来散落在 `AssembleAicpuArgsCode(...)` 中的 per-task 数据显式挂到 handler semantic。

### 10.5 UT 看护

继续复用 `BuildLegacyKernelLaunchAndArgsInfo(...)`，并在 AICPU 场景下新增 legacy 对照：

- `aicpu_args.args_size`
- `aicpu_args.args_buffer`
- `aicpu_ext_info.total_len`
- `aicpu_ext_info.session_info_offset`
- `aicpu_ext_info.serialized_bytes`

对应直接看护用例：

- `Om2DocumentBuilderUt.BuildTaskSemantics_KernelLaunchAndArgs_Aicpu_Ok`

### 10.6 验证命令

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
```

## 11. Phase A / Step 11：实现 AggregateArgsTable

### 11.1 目标

从各 task handler 内部已经构建好的 kernel semantic 聚合全局 `doc.args_table`。

### 11.2 旧逻辑入口

- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::GenArgsCode(...)`
- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::AssembleAicpuArgsCode(...)`
- 旧聚合结果体现在 `TaskDistributionContext.args_info`
  - `args_sizes`
  - `args_offset`
  - `host_args_len`

### 11.3 新逻辑入口

- [om2_document_builder.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_document_builder.cc) `Om2DocumentBuilder::AggregateArgsTable(...)`

### 11.4 等价性说明

- builder 不再从旧 `args_info_` 读取，而是遍历 `task_generators` 里各 handler 自己保存的 `args_table_entry`
- `doc.args_table.entries` 直接聚合这些 per-task entry
- `doc.args_table.total_host_args_len` 仍按旧口径取 `max(host_offset + args_size)`，不假设连续布局
- AICPU case 在进入聚合前仍先经过 `Contribute(...)`，其中 ext-info 解析已按修正后的 Step 10 口径支持 `FWK_ADPT_EXT_ASYNCWAIT`

### 11.5 UT 看护

新增：

- `Om2DocumentBuilderUt.AggregateArgsTable_Ok`

它直接复用 `BuildLegacyKernelLaunchAndArgsInfo(...)` 复算旧 `host_offset/args_size`，再和：

- `doc.args_table.entries`
- `doc.args_table.total_host_args_len`

逐项对照。
- 旧 `TaskDistributionContext::args_info` 仍然是 legacy 对照 UT 的重要依据，后续真正切消费侧时，需要继续保留这组对照用例，直到 `RenderDistribution(...)` 稳定替代旧路径。
- 当前 `BuildConstInputs_FollowsTaskOrder_Ok` 仍会打印来自旧 helper 的 error log，但测试本身通过；后续如果日志噪音影响审查，可以在 legacy helper 的构造数据上继续收敛。

## 12. Phase B / Step 12：切换 runtime/header/resources 的 runtime 消费点

### 12.1 目标

让 `ProgramGenerator` 在 header / resources 生成阶段不再依赖旧 `runtime_param_` 里的 `kernel_bin_num`，并把同一块代码里实际一起消费的：

- `stream_num`
- `notify_num`
- `event_num`
- `label_num`

也统一切到 `om2_doc_.runtime`，避免同一段生成逻辑同时混用两套 runtime 状态源。

### 12.2 旧逻辑入口

- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::GenInterfaceHeaderOm2ModelClass(...)`
- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::GenOm2ModelConstructor(...)`
- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::GenInitResourcesImpl(...)`

旧代码在上述入口中直接读取：

- `runtime_param_.kernel_bin_num`
- `runtime_param_.stream_num`
- `runtime_param_.notify_num`
- `runtime_param_.event_num`
- `runtime_param_.label_num`

其中 `kernel_bin_num` 的值依赖旧 `GenRegisterKernelsImpl(...)` 在运行中回填。

### 12.3 新逻辑入口

- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::GenInterfaceHeaderOm2ModelClass(...)`
- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::GenOm2ModelConstructor(...)`
- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::GenInitResourcesImpl(...)`

这三个入口现在统一先读取：

```cpp
const auto &runtime = om2_doc_.runtime;
```

并从 `runtime` 消费：

- `kernel_bin_num`
- `stream_num`
- `notify_num`
- `event_num`
- `label_num`

### 12.4 等价性说明

- `om2_doc_.runtime` 中这些字段本来就是 Step 3 / Step 6 已经构建并交叉校验过的语义结果：
  - `stream_num / notify_num / event_num / label_num` 来自旧 `InitRuntimeParams()` 同源 attr 读取
  - `kernel_bin_num` 来自 Step 6 的 registry 构建结果，并在 `GenRegisterKernelsImpl(...)` 后与旧 `runtime_param_.kernel_bin_num` 做一致性断言
- 这一步没有改生成内容的判断规则，只是把消费源从旧 mutable `runtime_param_` 换成了已建好的只读 semantic `om2_doc_.runtime`
- `EmitInitStreamCode(...)` / `EmitInitNotifyEventLabelCode(...)` 仍暂时复用旧 `runtime_param_` 接口，但当前 `GenInitResourcesImpl(...)` 的外层条件和日志摘要已经与 `om2_doc_.runtime` 对齐；这一步优先解除 header / ctor / resources 这条 `kernel_bin_num` 顺序依赖

### 12.5 UT 看护

直接回归看护：

- `ProgramGeneratorUt.GenerateInterfaceHeader_Ok`
- `ProgramGeneratorUt.GenerateResourcesSource_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSource_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSource2_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForAicpu_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForDynamicIo_Ok`

间接看护：

- `Om2DocumentBuilderUt.*`
  - 保证 `om2_doc_.runtime` 的语义来源没有在前置 Step 中回归

### 12.6 验证命令

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
```

## 13. Phase B / Step 13：切换 AICPU task count 的外层消费点

### 13.1 目标

让 `ProgramGenerator` 外层真正消费 AICPU task 数量的两个位置，不再依赖旧 `aicpu_task_num_`，而是直接读 `om2_doc_.aicpu_task_count`：

- `Load()` 中 `dev_ext_info_mem_ptrs_` 的 resize
- `GenerateLoadAndRunSource()` 中 `GenAicpuArgsCommon(...)` 的生成条件

同时保留 `aicpu_task_num_` 在旧 `ProcessLoadTask(...)` 局部流程中的游标职责，避免把本步扩大成旧 path 的整体重写。

### 13.2 旧逻辑入口

- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::GenLoadImpl(...)`
- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::GenerateLoadAndRunSource(...)`

旧代码分别使用：

- `dev_ext_info_mem_ptrs_.resize(aicpu_task_num_)`
- `if (aicpu_task_num_ > 0UL) { GenAicpuArgsCommon(program); }`

### 13.3 新逻辑入口

- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::GenLoadImpl(...)`
- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::GenerateLoadAndRunSource(...)`

新代码改为：

- `dev_ext_info_mem_ptrs_.resize(om2_doc_.aicpu_task_count)`
- `if (om2_doc_.aicpu_task_count > 0UL) { GenAicpuArgsCommon(program); }`

### 13.4 等价性说明

- `om2_doc_.aicpu_task_count` 来自 Step 7 中各 task handler 在 `Contribute(...)` 阶段对同一份 `aicpu_task_count` context 的推进，语义来源与旧 `ProcessLoadTask(...)` 里递增 `aicpu_task_num_` 对齐
- `aicpu_task_num_` 在旧路径里仍继续承担：
  - 生成 `current_aicpu_task_index`
  - 给 `TaskDistributionContext` 传 `aicpu_task_index`
  - 局部判断 `is_aicpu_task` 后自增
- 因此本步只切外层消费点，不碰局部旧 path 的游标推进，避免把“状态来源切换”和“旧 task 处理改写”混在同一步
- 生成结果不变，因为当前 UT 中 `om2_doc_.aicpu_task_count` 与旧 `aicpu_task_num_` 的最终值一致

### 13.5 UT 看护

直接回归看护：

- `ProgramGeneratorUt.GenerateLoadAndRunSourceForAicpu_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSource_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSource2_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForDynamicIo_Ok`

间接看护：

- `Om2DocumentBuilderUt.BuildTaskSemantics_AicpuTaskCount_Ok`
- `Om2DocumentBuilderUt.*`

### 13.6 验证命令

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
```

## 14. Phase B / Step 14：切换 const input 生成使用 semantic state

### 14.1 目标

让 `ProgramGenerator` 里的 const input 声明代码不再在 `Load()` 的 task loop 中按旧 `GenConstInputs(...)` 路径重复扫描 `op_desc`，而是直接消费 `om2_doc_.const_inputs`：

- `GenLoadImpl(...)` 直接根据 `om2_doc_.const_inputs` 生成 `auto const_N = GET_ADDR(...)`
- 同时构建 `weight_offset_to_varname`，继续供旧 `TaskDistributionContext` 过渡使用
- `ProcessLoadTask(...)` 移除对 `GenConstInputs(...)` 的调用

### 14.2 旧逻辑入口

- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::GenConstInputs(...)`
- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::GenLoadImpl(...)`
- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::ProcessLoadTask(...)`

旧逻辑是：

- `ProcessLoadTask(...)` 在每个 task 上找到 `op_desc`
- 调 `GenConstInputs(...)` 扫描该 `op_desc` 的 const input
- 用 `weight_offset_to_varname` 去重并按首次命中顺序生成 `const_N`
- `GenLoadImpl(...)` 在 task loop 结束后插入 `const_input_ast_nodes`

### 14.3 新逻辑入口

- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::GenLoadImpl(...)`
- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::ProcessLoadTask(...)`

新逻辑改为：

- `GenLoadImpl(...)` 在进入 task loop 前遍历 `om2_doc_.const_inputs`
- 直接生成 `const_input_ast_nodes`
- 同时把 `weight_offset -> var_name` 填入 `weight_offset_to_varname`
- `ProcessLoadTask(...)` 不再重新调用 `GenConstInputs(...)`

### 14.4 等价性说明

- `om2_doc_.const_inputs` 的内容已经在 Step 5 被 builder UT 直接与旧 `ProcessLoadTask + GenConstInputs` 语义做过对照，保证：
  - 遍历范围一致：只看 task-backed op
  - 去重 key 一致：`weight_offset`
  - 命名规则一致：`const_0 / const_1 / ...`
  - 首次命中顺序一致：按旧 task 遍历顺序
- 因此本步不再在 `ProgramGenerator` 内保留一份“旧扫描逻辑”，而是只切消费源
- `weight_offset_to_varname` 仍继续构建，确保旧 `BuildSingleInputAddrNode(...)` 一类路径拿到的变量名与原流程完全一致
- `GenLoadImpl(...)` 生成 const input AST 的顺序直接沿用 `om2_doc_.const_inputs` 顺序，因此最终 emitted 字符串和旧流程保持一致

### 14.5 UT 看护

直接回归看护：

- `ProgramGeneratorUt.GenerateLoadAndRunSource_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSource2_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForAicpu_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForDynamicIo_Ok`

间接等价看护：

- `Om2DocumentBuilderUt.BuildConstInputs_Ok`
- `Om2DocumentBuilderUt.BuildConstInputs_FollowsTaskOrder_Ok`
- `Om2DocumentBuilderUt.*`

### 14.6 验证命令

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
```

## 15. Phase B / Step 15：切换 model_io_offsets 使用 semantic state

### 15.1 目标

让 `ProcessLoadTask(...)` 构造旧 `TaskDistributionContext` 时，不再依赖 `ProgramGenerator` 在 `GenRunImpl(...)` 中采集并缓存的 `model_io_offsets_`，而是直接使用 `om2_doc_.model_io.io_offsets`。

这一阶段只解除 load-path 对旧成员状态的依赖；`GenRunImpl(...)` 中 run-path 的旧采集逻辑和一致性断言暂时保留。

### 15.2 旧逻辑入口

- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::ProcessLoadTask(...)`
- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::GenRunImpl(...)`

旧逻辑中：

- `ProcessLoadTask(...)` 传入 `model_io_offsets_`
- `model_io_offsets_` 的内容由 `GenRunImpl(...)` 里的 `CollectRunMemcpyCode(...)` 填充

这导致 load-path 在语义上依赖 run-path 预先采集 `model_io_offsets_`。

### 15.3 新逻辑入口

- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::ProcessLoadTask(...)`

新逻辑改为：

- `TaskDistributionContext.model_io_offsets` 直接传 `om2_doc_.model_io.io_offsets`

`GenRunImpl(...)` 仍保留旧 `CollectRunMemcpyCode(...)` 路径和：

- `om2_doc_.model_io.io_offsets == model_io_offsets_`

这条一致性断言，继续作为过渡期回归看护。

### 15.4 等价性说明

- `om2_doc_.model_io.io_offsets` 已在 Step 4 用 builder UT 对照旧 model-io 采集逻辑，保证与旧 `CollectRunMemcpyCode(...)` 口径一致。
- `GenRunImpl(...)` 里现有断言继续校验：
  - semantic `io_offsets`
  - 旧 `CollectRunMemcpyCode(...)` 结果 `model_io_offsets_`
  二者保持完全一致。
- 因此本步只是把 `ProcessLoadTask(...)` 的消费源从旧成员状态切到已验证过的 semantic 状态，没有改变 `BuildSingleInputAddrNode(...)` / `BuildOutputAddrSemantics(...)` 这类旧逻辑看到的 IO offset 集合。

### 15.5 UT 看护

直接回归看护：

- `ProgramGeneratorUt.GenerateLoadAndRunSource_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSource2_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForAicpu_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForDynamicIo_Ok`

间接等价看护：

- `Om2DocumentBuilderUt.BuildModelIoSemantic_Aicore_Ok`
- `Om2DocumentBuilderUt.BuildModelIoSemantic_WithoutDataAttrIndex_Ok`
- `Om2DocumentBuilderUt.BuildModelIoSemantic_ReorderedDataAttrIndex_Ok`
- `Om2DocumentBuilderUt.*`

### 15.6 验证命令

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
```

## 16. Phase B / Step 16：切换 func_handle_indices 使用 semantic state

### 16.1 目标

让旧 `TaskDistributionContext` 中 kernel launch 代码读取的 `func_handle_indices` 不再依赖 `ProgramGenerator` 内部的 `func_handle_indices_` 成员，而是直接消费 `om2_doc_.kernel_registry.func_handle_indices`。

同时把这份 registry 的使用边界改成只读，避免旧 render path 继续把它当成可写 map。

### 16.2 旧逻辑入口

- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::ProcessLoadTask(...)`
- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::RenderDistribution(...)`
- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::RenderDistributionForAicpu(...)`

旧逻辑中：

- `ProcessLoadTask(...)` 把 `func_handle_indices_` 传给 `TaskDistributionContext`
- kernel old render path 在 launch 代码里通过这份 map 取 `func_handle_index`
- `TaskDistributionContext.func_handle_indices` 的类型还是非 const 引用

### 16.3 新逻辑入口

- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::ProcessLoadTask(...)`
- [om2_codegen_types.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_codegen_types.h) `TaskDistributionContext`
- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::RenderDistribution(...)`
- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::RenderDistributionForAicpu(...)`

新逻辑改为：

- `ProcessLoadTask(...)` 直接传 `om2_doc_.kernel_registry.func_handle_indices`
- `TaskDistributionContext.func_handle_indices` 改成 `const std::unordered_map<std::string, uint32_t> &`
- old render path 中取 handle index 的位置统一用 `find(...)->second`，不再使用 `operator[]`

### 16.4 等价性说明

- `om2_doc_.kernel_registry.func_handle_indices` 已在 Step 6 由 builder 按旧 `GenRegisterKernelsImpl(...)` 语义构建，并且旧路径中仍保留：
  - `om2_doc_.kernel_registry.func_handle_indices == func_handle_indices_`
  这条交叉一致性断言。
- 因此本步切消费源后，kernel launch 使用的 key 规则不变：
  - AICore / all-kernel：`kernel_name`
  - AICPU：`op_type + kernel_name`
- `find(...)->second` 只是把旧只读查表语义写实，不改变生成出的 `func_handles_[index]`。
- 这一步没有调整 `GenerateKernelRegSource(...)` 的构建顺序，但已经解除 load-path 对旧 `func_handle_indices_` 成员的直接依赖。

### 16.5 UT 看护

直接回归看护：

- `ProgramGeneratorUt.GenerateLoadAndRunSource_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSource2_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForAicpu_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForDynamicIo_Ok`

间接等价看护：

- `Om2DocumentBuilderUt.BuildKernelRegistry_Aicore_Ok`
- `Om2DocumentBuilderUt.BuildKernelRegistry_Aicpu_Ok`
- `Om2DocumentBuilderUt.*`

### 16.6 验证命令

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
```

## 17. Phase C / Step 17：引入 `TaskCodeHandler` 接口

### 17.1 目标

保留按 `ModelTaskType` 注册的扩展点，但先把现有 `TaskCodeHandler` 演进为兼容 `TaskCodeHandler` 接口的实现类，为后续 `RenderDistribution(...)` / `RenderDistHelper(...)` 切到 semantic 输入做准备。

这一阶段不改具体 task 的 render 语义，只引入统一接口并让 `ProgramGenerator` 开始通过新接口调用。

### 17.2 旧逻辑入口

- [task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/task_code_handler.h) `TaskCodeHandler`
- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::ProcessLoadTask(...)`

旧逻辑中：

- `TaskCodeHandler` 直接暴露
  - `RenderDistribution(...)`
  - `RenderDistHelper(...)`
- `ProgramGenerator::ProcessLoadTask(...)` 也直接调用这两个旧接口

### 17.3 新逻辑入口

- [task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/task_code_handler.h) `TaskCodeHandler`
- [task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/task_code_handler.h) `Om2TaskRenderContext`
- [task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/task_code_handler.h) `Om2TaskHelperRenderContext`
- [task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/task_code_handler.h) `TaskCodeHandler`
- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::ProcessLoadTask(...)`

新逻辑改为：

- 新增抽象接口 `TaskCodeHandler`，统一定义：
  - `ParseOpIndex(...)`
  - `Contribute(...)`
  - `RenderDistribution(...)`
  - `RenderDistHelper(...)`
- `TaskCodeHandler` 继承 `TaskCodeHandler`
- `TaskCodeHandler` 用默认桥接实现：
  - `RenderDistribution(...) -> RenderDistribution(...)`
  - `RenderDistHelper(...) -> RenderDistHelper(...)`
- `ProgramGenerator::ProcessLoadTask(...)` 开始通过
  - `RenderDistribution(...)`
  - `RenderDistHelper(...)`
  调用 old render path

### 17.4 等价性说明

- 这一步没有改任何具体 task 的 render 逻辑，旧 `RenderDistribution(...)` / `RenderDistHelper(...)` 仍然是最终执行体。
- `Om2TaskRenderContext` / `Om2TaskHelperRenderContext` 当前只包一层 legacy context，不改变上下文字段内容。
- `ProgramGenerator::ProcessLoadTask(...)` 只是把调用入口从旧接口切到了 `TaskCodeHandler` 统一接口，发出的代码字符串应保持不变。
- `Contribute(...)`、`ParseOpIndex(...)` 的现有行为也没有变化，属于纯接口演进。

### 17.5 UT 看护

直接回归看护：

- `ProgramGeneratorUt.*`
- `Om2DocumentBuilderUt.*`

重点关注：

- `GenerateLoadAndRunSource_Ok`
- `GenerateLoadAndRunSource2_Ok`
- `GenerateLoadAndRunSourceForAicpu_Ok`
- `GenerateLoadAndRunSourceForDynamicIo_Ok`

### 17.6 验证命令

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
```

## 18. Phase C / Step 18：切换 KernelTaskHandler::RenderDistribution 到 Semantic 地址输入

### 18.1 目标

让 kernel handler 的 old render path 在生成地址变量时不再调用旧 `Om2ModelUtils::Gen*AddrCode` 做图查询，而是直接消费 handler 在 `Contribute(...)` 中已经保存的 `input_addrs / output_addrs / workspace_addrs`。

这一阶段只切基础地址输入，不切 launch / args semantic 渲染。

### 18.2 旧逻辑入口

- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::GenArgsCode(...)`
- [om2_model_utils.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_utils.cc) `Om2ModelUtils::GenWorkspaceAddrsCode(...)`
- [om2_model_utils.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_utils.cc) `Om2ModelUtils::GenInputAddrCode(...)`
- [om2_model_utils.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_utils.cc) `Om2ModelUtils::GenOutputAddrCode(...)`

旧逻辑中，render 阶段每次都基于 `TaskDistributionContext` 重新查图并构造：

- `workspace_addr_nodes_`
- `input_addr_nodes_`
- `output_addr_nodes_`

### 18.3 新逻辑入口

- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::GenArgsCode(...)`
- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::BuildAddrGenInfoFromSemantic(...)`
- [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc) `KernelTaskCodeHandler::BuildAddrGenInfosFromSemantics(...)`

新逻辑改为：

- `GenArgsCode(...)` 在 AICore / AICPU 两条路径都直接从
  - `contribution_.semantic.workspace_addrs`
  - `contribution_.semantic.input_addrs`
  - `contribution_.semantic.output_addrs`
  还原 `AddrGenInfo`
- 只保留 render 阶段真正需要的 `AddrSemantic -> AddrGenInfo` 桥接
- 不再在这一步调用旧 `Om2ModelUtils::Gen*AddrCode`

### 18.4 等价性说明

- `input_addrs / output_addrs / workspace_addrs` 已在 Step 8 通过 legacy 对照 UT 钉住，与旧 `Om2ModelUtils::Gen*AddrCode` 使用的图查询语义一致。
- render 侧这次只做“semantic 还原”为旧 `AddrGenInfo`：
  - `kConstTensor` 继续复用已有变量名
  - `kInputInstance / kOutputInstance / kWorkspace` 在非复用场景下继续生成 `GET_ADDR(...)`
  - `kOptionalEmpty` 继续生成 `nullptr`
  - model-io 地址继续保留 `compile_state_io_addr_offset`
- `GenArgsByArgsFormat(...)`、`AssembleShapeInfoAddrs(...)` 仍然消费同样的 `input_addr_nodes_ / output_addr_nodes_ / workspace_addr_nodes_`，只是这些缓存的来源从旧 util 切到了 semantic。

### 18.5 UT 看护

直接回归看护：

- `ProgramGeneratorUt.*`
- `Om2DocumentBuilderUt.*`

重点关注：

- `GenerateLoadAndRunSource_Ok`
- `GenerateLoadAndRunSourceForAicpu_Ok`
- `GenerateLoadAndRunSourceForDynamicIo_Ok`
- `BuildTaskSemantics_KernelAddrSemantic_Aicore_Ok`
- `BuildTaskSemantics_KernelAddrSemantic_ReusedUpstreamVar_Ok`

### 18.6 验证命令

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
```

---

## 10. 后续维护建议

后续 Step 建议都按下面模板追加：

```markdown
## N. Phase X / Step Y：标题

### N.1 对应提交
### N.2 涉及文件
### N.3 本 Step 目标
### N.4 旧逻辑来源
### N.5 等价性结论
### N.6 证据
### N.7 验证命令
### N.8 当前测试看护
### N.9 剩余风险 / 后续关注点
```

特别建议：

- 对于“纯骨架”Step，要写明为什么不要求业务等价
- 对于“真正替换旧逻辑”的 Step，要明确指出旧函数入口
- 对于“有中途修正”的 Step，要保留修订历史，避免审查时只看最终提交看不懂演进

## 19. Phase C / Step 19：收口公共类型头并删除无用 RuntimeParam

### 19.1 目标

这一轮只做公共类型层的收口，不改 runtime/model/task semantic 的生产和消费逻辑：

- 删除已经没有生产路径引用的 `Om2RuntimeParam`
- 把 `om2_model_semantic.h` 里的 semantic 定义并入 `om2_codegen_types.h`
- 统一把直接依赖 semantic 结构的公共头切到 `om2_codegen_types.h`

### 19.2 变更边界

本 Step 只调整类型归属和头文件包含关系，不改：

- `Om2DocumentBuilder` 的 semantic 组装逻辑
- `ProgramGenerator` 的渲染逻辑
- 各 `TaskCodeHandler` 的 `Contribute/RenderDistribution` 行为

也就是说，这一步是纯结构收口，不提前做下一步的语义裁剪。

### 19.3 主要改动

- 删除 [om2_codegen_types.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_codegen_types.h) 中未再使用的 `Om2RuntimeParam`
- 将原 [om2_model_semantic.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_semantic.h) 中的：
  - `RuntimeResourceSemantic`
  - `ModelIoSemantic`
  - `KernelRegistrySemantic`
  - `LaunchCallSemantic`
  - `KernelTaskSemantic`
  - `TaskSemanticHeader`
  - `ArgsTableSemantic`
  - `Om2Document`
  等 semantic 结构整体并入 [om2_codegen_types.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_codegen_types.h)
- 把以下公共头的包含改为直接依赖 `om2_codegen_types.h`
  - [program_generator.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.h)
  - [om2_document_builder.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_document_builder.h)
  - [om2_model_utils.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_utils.h)
  - [task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/task_code_handler.h)
- 删除独立头 [om2_model_semantic.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_semantic.h)

### 19.4 为什么这个边界正确

- `Om2RuntimeParam` 早已不再承载当前 `ProgramGenerator::GenLoadImpl(...)` 的输入，本轮删除只是在消除死结构。
- `om2_model_semantic.h` 当前承担的就是“OM2 codegen 公共类型定义”，语义上已经和 `om2_codegen_types.h` 同层；继续拆成两个公共头没有带来解耦收益，反而增加 include 跳转。
- 现阶段 consumer 基本都是 codegen 域内代码，把 semantic 类型集中到一个公共头里更符合当前依赖形态。

### 19.5 验证命令

```bash
make -C /home/xiezhengkai/gitcode/ge/build ge_common -j4
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
env -i HOME=/home/xiezhengkai USER=xiezhengkai LOGNAME=xiezhengkai LANG=zh_CN.UTF-8 LC_ALL=C.UTF-8 PATH=/usr/bin:/bin:/usr/local/bin \
  /home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest \
  --gtest_filter='Om2DocumentBuilderUt.*:Om2DocumentBuilderUt/*.*:Om2DocumentBuilderUt.*/*:*/Om2DocumentBuilderUt.*/*:*/Om2DocumentBuilderUt/*.*' \
  --gtest_color=no
```

### 19.6 验证结果

- `ge_common` 编译通过
- `ut_libge_common_utest` 重新编译通过
- `Om2DocumentBuilderUt` 过滤集通过

### 19.7 后续关注点

- 设计文档和历史计划里仍然保留了 `om2_model_semantic.h` 的表述，后续如果继续整理文档，需要把这些描述同步收敛到 `om2_codegen_types.h`
- 当前只是合并类型定义，没有继续拆 `TaskSemanticContributeContext`，这部分仍留给后续步骤处理

## 20. Phase 1：AST 基础设施落地

### 20.1 目标

按 `plan3_ast_dsl_migration_proposal.md` 和 `plan3_ast_dsl_migration_step_plan.md` 的边界，把 AST/DSL 渲染表达层和 emitter 发射层的基础设施迁入当前仓库，但不切换任何真实业务文件生成路径。

这一轮的目标是：

- 把当前只有 `RawCodeStmt` 的 AST 补成可用的结构 AST / 表达式 AST / 语句 AST
- 新增 `AstBuildContext`，提供与 plan3 sample 对齐的 DSL 构树入口
- 扩展 `CodeEmitter` / `CppEmitter`，支持结构 AST 发射
- 新增 stable-part provider
- 用独立 UT 验证 AST / DSL / emitter / stable-part 可独立工作

### 20.2 变更边界

本 Step 只落基础设施，不改：

- `om2_codegen` 外部接口和调用流程
- `ProgramGenerator` 作为唯一 codegen 主入口的现状
- 任一具体生成文件的真实生成逻辑
- `Om2Document + TaskCodeHandler` 作为唯一语义来源的边界

这一步也没有把 plan3 sample 中的独立 semantic / session / file handler 体系带进来，只迁入“渲染表达层 + 发射层”本身。

### 20.3 主要改动

- 扩展 [ast_nodes.h](/home/lenovo/code/ge/base/common/om2/codegen/ast/ast_nodes.h) 和 [ast_nodes.cc](/home/lenovo/code/ge/base/common/om2/codegen/ast/ast_nodes.cc)
  - 新增 `TranslationUnit`
  - 新增 `StablePartDecl`
  - 新增 `IncludeDecl` / `NamespaceDecl` / `ExternBlockDecl`
  - 新增 `ClassDecl` / `StructDecl` / `FieldDecl`
  - 新增 `FunctionDecl` / `MethodDecl` / `FunctionDef` / `MethodDef`
  - 新增表达式节点和语句节点
  - 保留 `RawCodeStmt` 作为兼容兜底
- 新增 [ast_build_context.h](/home/lenovo/code/ge/base/common/om2/codegen/ast/ast_build_context.h) 和 [ast_build_context.cc](/home/lenovo/code/ge/base/common/om2/codegen/ast/ast_build_context.cc)
  - 提供 `AstBuildContext`
  - 提供 `Arg` / `ExprRef` / `MemberRef` / `VarRef` / `BodyItem` 等 DSL 辅助包装
- 扩展 [code_emitter.h](/home/lenovo/code/ge/base/common/om2/codegen/emitter/code_emitter.h)
  - 将 emitter 接口从仅支持 `RawCodeStmt` 扩到完整 AST 分派
- 扩展 [cpp_emitter.h](/home/lenovo/code/ge/base/common/om2/codegen/emitter/cpp_emitter.h) 和 [cpp_emitter.cc](/home/lenovo/code/ge/base/common/om2/codegen/emitter/cpp_emitter.cc)
  - 支持结构 AST、表达式 AST、语句 AST 与 stable-part 发射
  - 保留 `RawCodeStmt` emit 逻辑，保证旧路径兼容
- 新增 [stable_part_provider.h](/home/lenovo/code/ge/base/common/om2/codegen/emitter/stable_parts/stable_part_provider.h) 和 [stable_part_provider.cc](/home/lenovo/code/ge/base/common/om2/codegen/emitter/stable_parts/stable_part_provider.cc)
  - 提供 `StablePartId -> text` 的解析能力
- 修改 [om2_codegen_unittest.cc](/home/lenovo/code/ge/tests/ge/ut/ge/common/om2_codegen_unittest.cc)
  - 新增 AST 节点全接口矩阵用例
  - 新增 DSL 全接口矩阵用例
  - 新增 stable-part provider 全枚举用例

### 20.4 为什么这个边界正确

- proposal 已明确第二步不重做 semantic 层；因此本轮只把 AST/DSL 和 emitter 底座迁入是正确边界。
- step plan 已明确 Phase 1 不迁移任何具体生成文件；因此保留 `ProgramGenerator` 现有字符串路径、不提前引入 file handler，是对后续步骤边界的遵守。
- 当前仓库已有大量 `RawCodeStmt` 旧路径调用；保留 `RawCodeStmt` 和其 emitter 逻辑，可以在不偷做后续迁移步骤的前提下建立新底座。

### 20.5 验证命令

```bash
make -C /home/lenovo/code/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2CodegenUt.* --gtest_color=no
/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.GenerateMakefile_Ok:ProgramGeneratorUt.DoesNotDependOnGeModel_Ok --gtest_color=no
```

### 20.6 验证结果

- `ut_libge_common_utest` 重新编译通过
- `Om2CodegenUt.*` 4 个用例通过
  - `RawCodeStmt_Ok`
  - `AstNodes_AllPublicInterfaces_Ok`
  - `AstDsl_AllPublicInterfaces_Ok`
  - `StablePartProvider_AllIds_Ok`
- `ProgramGeneratorUt.GenerateMakefile_Ok` 通过
- `ProgramGeneratorUt.DoesNotDependOnGeModel_Ok` 通过

### 20.7 当前测试看护

- `Om2CodegenUt.*`
- `ProgramGeneratorUt.GenerateMakefile_Ok`
- `ProgramGeneratorUt.DoesNotDependOnGeModel_Ok`

### 20.8 后续关注点

- 本 Step 只证明 AST/DSL/emitter/stable-part 底座已可独立工作，还没有证明任何真实生成文件已 AST 化。
- stable-part provider 当前只提供 plan3 sample 对应能力，哪些 stable-part 真正进入业务文件，仍需严格按 discussion 文档中的既有判定，在后续按文件迁移时逐项接入。
- 下一步应进入 `plan3_ast_dsl_migration_step_plan.md` 的 Phase 2，收口 `ProgramGenerator` 的 assemble / emit 职责，但不能在本 Step 提前切任何真实文件。

## 21. Phase 2：收口 `ProgramGenerator` 职责

### 21.1 目标

按 `plan3_ast_dsl_migration_step_plan.md` 的 Phase 2 边界，收口 OM2 codegen 的内部生成链路：

- 把 `Program` 从“每文件一组 AST 片段”收口成“每文件一个完整生成单元”
- 给 `ProgramGenerator` 增加统一 `GenerateProgram(...)` / `EmitProgram(...)` 主入口
- 把 emit 职责从 `om2_codegen` 下沉到 `ProgramGenerator`
- 定义 `file_handler` 接口占位，但不接入任何真实业务文件

### 21.2 变更边界

本 Step 严格只做 Phase 2，不做：

- 不改 `om2_codegen` 对外接口
- 不改 `.so` 编译和写盘流程
- 不引入新的 semantic model
- 不让 `file_handler` 依赖 `GeModel` / `TaskDef` / `OpDesc`
- 不迁移 `kernel_reg / interface / resources / args_manager / load_and_run` 到新的 file handler 实现

这一步只重构职责归属和产物形态，真实业务文件内容保持旧路径生成结果不变。

### 21.3 主要改动

- 修改 [om2_codegen.h](/home/lenovo/code/ge/base/common/om2/codegen/om2_codegen.h)
  - 新增 `ProgramFile`
  - `Program` 由 `std::array<std::vector<AstNode *>>` 收口为 `std::array<ProgramFile>`
  - 每个文件单元统一持有 `fragments / unit / content`
- 修改 [program_generator.h](/home/lenovo/code/ge/base/common/om2/codegen/program_generator.h)
  - 新增统一主入口 `GenerateProgram(...)`
  - 新增统一 emit 入口 `EmitProgram(...)`
- 修改 [program_generator.cc](/home/lenovo/code/ge/base/common/om2/codegen/program_generator.cc)
  - 新增 per-file reset / append 辅助逻辑
  - 现有 `GenerateXxx(...)` 仍保留，但改为写入 `ProgramFile.fragments`
  - `EmitProgram(...)` 统一完成 AST 片段 emit，并回填 `ProgramFile.content`
  - `EmitProgram(...)` 同时把单文件最终文本封装为 `ProgramFile.unit`，让 `Program` 对外只暴露完整生成单元
- 新增 [file_handler.h](/home/lenovo/code/ge/base/common/om2/codegen/file_handler/file_handler.h)
  - 只定义 `FileHandlerContext` 和 `FileHandler` 占位接口
  - 接口依赖限制在 `Om2Document`、`TaskCodeHandler` 稳定对外接口、`AstContext`、`AstBuildContext`
- 修改 [om2_codegen.cc](/home/lenovo/code/ge/base/common/om2/codegen/om2_codegen.cc)
  - 移除 `om2_codegen -> CppEmitter` 直接依赖
  - 改为调用 `ProgramGenerator::GenerateProgram(...)` 和 `ProgramGenerator::EmitProgram(...)`
  - `om2_codegen` 回到 builder / generator 调度、写盘、`.so` 编译 driver 角色
- 修改 [program_generator_unittest.cc](/home/lenovo/code/ge/tests/ge/ut/ge/common/program_generator_unittest.cc)
  - 测试不再自行持有 `CppEmitter`
  - 改为验证统一主入口和 `ProgramFile.unit / content`
  - 继续看护旧业务输出完全等价

### 21.4 为什么这个边界正确

- Phase 2 的目标本来就是“谁负责 assemble / emit”，而不是切真实文件；因此把 `GenerateXxx(...)` 保留为内部 build step、但新增统一主入口，是最窄实现。
- `ProgramFile` 把“文件片段”“完整生成单元”“最终文本”收在一起，已经固定了后续 per-file handler 的稳定接入形态，但没有提前迁移任何业务文件。
- `om2_codegen` 不再直接依赖 `CppEmitter`，依赖方向固定为 `om2_codegen -> ProgramGenerator`，符合 step plan 的 Phase 2 依赖约束。
- `file_handler` 只占位、不接业务，可以提前锁定依赖边界，同时避免偷做 Phase 3 的 `kernel_reg` 迁移。

### 21.5 临时兼容处理

- 当前 `ProgramFile` 内部仍保留 `fragments`，用于承接 Phase 2 之前各 `GenerateXxx(...)` 的旧实现；这是一层过渡性兼容，目的是不在本 Step 提前改写真实文件生成逻辑。
- `ProgramFile.unit` 目前由 `EmitProgram(...)` 基于最终文本回填为单文件完整单元，用来固定对外产物形态；真实业务文件暂未切到结构化 `TranslationUnit` 根。

### 21.6 验证命令

```bash
make -C /home/lenovo/code/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2CodegenUt.* --gtest_color=no
```

### 21.7 验证结果

- `ut_libge_common_utest` 重新编译通过
- `ProgramGeneratorUt.*` 8 个用例通过
  - `GenerateMakefile_Ok`
  - `GenerateResourcesSource_Ok`
  - `GenerateInterfaceHeader_Ok`
  - `GenerateLoadAndRunSource_Ok`
  - `GenerateLoadAndRunSource2_Ok`
  - `GenerateLoadAndRunSourceForAicpu_Ok`
  - `GenerateLoadAndRunSourceForDynamicIo_Ok`
  - `DoesNotDependOnGeModel_Ok`
- `Om2CodegenUt.*` 4 个用例通过
  - `RawCodeStmt_Ok`
  - `AstNodes_AllPublicInterfaces_Ok`
  - `AstDsl_AllPublicInterfaces_Ok`
  - `StablePartProvider_AllIds_Ok`

### 21.8 当前测试看护

- `ProgramGeneratorUt.*`
- `Om2CodegenUt.*`

### 21.9 后续关注点

- `ProgramFile.unit` 目前仍是 Phase 2 兼容形态，后续 Phase 3 起应随着真实文件迁移逐步切到更稳定的 AST 顶层单元，优先从 `TranslationUnit` 形态落地。
- `file_handler` 还只是接口占位，后续只能按 Phase 3 起的分文件迁移计划逐个接入，不能回头把多个文件一起切。
- `om2_codegen` 写盘仍复用 `Om2CodePrinter` 的逐文件写入方式，本 Step 没有改变外部产物与编译行为；任何输出文件内容调整都应留到后续按文件迁移步骤处理。

## 22. 2026-04-07 Phase 3: kernel_reg AST/DSL 迁移

### 22.1 本次 Step 边界

- 只迁移 `kernel_reg` 生成路径到 AST/DSL
- 继续保留 `interface / resources / args_manager / load_and_run` 旧路径
- 不改 `om2_codegen` 外部接口
- 不引入新的 semantic model
- 不让 `file_handler` 依赖 `GeModel` / `TaskDef` / `OpDesc`

### 22.2 主要改动

- 修改 [file_handler.h](/home/lenovo/code/ge/base/common/om2/codegen/file_handler/file_handler.h)
  - `FileHandler` 改为构造注入 `AstBuildContext / Om2Document / TaskCodeHandler`
  - 提供 `ChkStatus / ChkNotNull / ChkTrue / MakeGuard` 等调用级 DSL 包装
  - 提供 ACL 调用包装，供文件级 handler 直接组装函数体
- 新增 [om2_model_file_handler.h](/home/lenovo/code/ge/base/common/om2/codegen/file_handler/om2_model_file_handler.h)
- 新增 [om2_model_file_handler.cc](/home/lenovo/code/ge/base/common/om2/codegen/file_handler/om2_model_file_handler.cc)
  - 收口 `Om2Model` 常用成员 `VarRef`
- 新增 [kernel_reg_file_handler.h](/home/lenovo/code/ge/base/common/om2/codegen/file_handler/kernel_reg_file_handler.h)
- 新增 [kernel_reg_file_handler.cc](/home/lenovo/code/ge/base/common/om2/codegen/file_handler/kernel_reg_file_handler.cc)
  - 按 sample 方式提供 `BinaryBuffer / AicoreRegisterInfo / AicpuRegisterInfo / CustAicpuRegisterInfo`
  - 提供 `BuildAssembleAicpuLoadOptions / BuildRegisterAicoreKernel / BuildRegisterAicpuKernel / BuildRegisterCustAicpuKernel / BuildRegisterKernels`
  - `BuildRegisterKernels()` 从整行字符串拼装收口为 DSL 调用包装
- 修改 [program_generator.cc](/home/lenovo/code/ge/base/common/om2/codegen/program_generator.cc)
  - `GenerateKernelRegSource(...)` 改为直接组装 `TranslationUnit`
  - 结构对齐 plan3 sample:
    - `#include "<model>_interface.h"`
    - `namespace om2`
    - 匿名 namespace
    - `Om2Model::RegisterKernels`
- 修改 [cpp_emitter.cc](/home/lenovo/code/ge/base/common/om2/codegen/emitter/cpp_emitter.cc)
  - 修复 `RawCodeStmt` emit 使用 `assign(...)` 覆盖前序输出的问题，改为 `append(...)`
- 修改 [ast_context.h](/home/lenovo/code/ge/base/common/om2/codegen/ast/ast_context.h)
  - 修复空字符串 `CopyString("")` 的构造问题，支持匿名 namespace 名称
- 修改 [program_generator_unittest.cc](/home/lenovo/code/ge/tests/ge/ut/ge/common/program_generator_unittest.cc)
  - 新增并收紧 `GenerateKernelRegSource_Ok`
  - 更新 `kernel_reg` golden 到 Phase 3 AST 输出
  - 调整测试 helper，对仍走 fragment 路径的文件允许 `unit == nullptr`

### 22.3 为什么这个边界正确

- `kernel_reg` 是 step plan 里 Phase 3 的首个真实业务文件，适合作为 AST/DSL 迁移试点。
- `ChkStatus / ChkTrue / MakeGuard` 这些能力仍由 `interface.h` 提供定义，`kernel_reg` 侧只做调用包装，符合真实依赖方向。
- 上层 `ProgramGenerator` 负责文件骨架 assemble，`KernelRegFileHandler` 只负责节点级构造，和 sample 的 assembler/handler 分工一致。
- 其余文件继续留在 fragment 路径，保证本 Step 不越过 checklist 边界。

### 22.4 验证命令

```bash
make -C /home/lenovo/code/ge/cmake-build-gcov ge_common -j4
make -C /home/lenovo/code/ge/cmake-build-gcov ut_libge_common_utest -j1
/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.GenerateKernelRegSource_Ok --gtest_color=no
/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2CodegenUt.* --gtest_color=no
```

### 22.5 验证结果

- `ge_common` 重编通过
- `ut_libge_common_utest` 串行重编通过
- `ProgramGeneratorUt.GenerateKernelRegSource_Ok` 通过
- `ProgramGeneratorUt.*` 9 个用例通过
- `Om2CodegenUt.*` 4 个用例通过

### 22.6 后续关注点

- `kernel_reg` 已切到 AST 顶层 `TranslationUnit`，后续 `interface / resources / args_manager / load_and_run` 应继续按 step plan 逐文件迁移，不能合并跨阶段推进。
- `RawCodeStmt` 的 emit 覆盖 bug 已修复，后续新增 AST 节点时应优先保持 append 语义，避免类似隐式覆盖问题。

## 23. 2026-04-07 Phase 5: resources AST/DSL 迁移

### 23.1 本次 Step 边界

- 只迁移 `resources.cpp` 生成路径到 AST/DSL
- `args_manager / load_and_run` 继续保留旧路径
- 不清理旧 `GenOm2Model* / Emit*Resources*` helper，统一留到 Phase 8
- 不引入新的 semantic model，继续只消费 `Om2Document + TaskCodeHandler`
- `resources` 新路径不依赖 `RawCodeStmt`

### 23.2 主要改动

- 新增 [resources_file_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/file_handler/resources_file_handler.h)
- 新增 [resources_file_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/file_handler/resources_file_handler.cc)
  - `ResourcesFileHandler` 继承 `Om2ModelFileHandler`
  - 对外只提供 4 个和 `resources.cpp` 一一对应的接口：
    - `BuildOm2ModelConstructor`
    - `BuildOm2ModelDestructor`
    - `BuildInitResourcesMethod`
    - `BuildReleaseResourcesMethod`
  - 4 个函数体直接在对应 `BuildXxx()` 中组装，不再额外拆一串 file-handler 私有 helper
- 修改 [om2_model_file_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/file_handler/om2_model_file_handler.h)
- 修改 [om2_model_file_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/file_handler/om2_model_file_handler.cc)
  - 补充 `notify_list_ / event_list_ / label_list_ / aclrt_label_list_` 的成员 `VarRef`
- 修改 [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc)
  - `GenerateResourcesSource(...)` 切到 `TranslationUnit`
  - 顶层组装变为：
    - `#include "<model>_interface.h"`
    - `Space()`
    - `namespace om2 { ctor / dtor / InitResources / ReleaseResources }`
- 修改 [ast_nodes.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/ast/ast_nodes.h)
- 修改 [ast_nodes.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/ast/ast_nodes.cc)
  - 新增 `ForStmt / RangeForStmt`
  - `UnaryExpr` 补 `kPreInc / kPostInc`
  - `MethodDef` 支持 ctor initializer list
- 修改 [ast_build_context.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/ast/ast_build_context.h)
- 修改 [ast_build_context.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/ast/ast_build_context.cc)
  - 新增 DSL：
    - `PreInc / PostInc`
    - `For / RangeFor`
    - `MemberInit`
    - `Comment / BlankLine`
    - `If`
    - 带 member init-list 的 `DefineMethod(...)`
- 修改 [code_emitter.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/emitter/code_emitter.h)
- 修改 [cpp_emitter.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/emitter/cpp_emitter.h)
- 修改 [cpp_emitter.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/emitter/cpp_emitter.cc)
  - 支持 `for / range-for / ctor init-list / ++i / i++` 的 emit
- 修改 [om2_codegen_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/om2_codegen_unittest.cc)
  - 新增 `AstDsl_ControlFlowAndCtorInit_Ok`
- 修改 [program_generator_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/program_generator_unittest.cc)
  - `GenerateResourcesSource_Ok` 增加 `resources_file.unit != nullptr` 断言
  - golden 更新到 Phase 5 AST 输出

### 23.3 为什么这个边界正确

- `resources.cpp` 只实现 `Om2Model::...` 成员函数，天然适合由继承 `Om2ModelFileHandler` 的 `ResourcesFileHandler` 承接。
- 当前真实 `resources.cpp` 直接消费的是 `om2_doc_.runtime`，不需要把 `args_manager / load_and_run` 的语义边界提前混进来。
- `resources.cpp` 是第一块必须完整表达控制流的方法体文件，因此在这一阶段补 `for / range-for / ctor init-list` 的最小 AST 能力是合理且必要的。
- 旧 helper 保留但不再主路径调用，方便和旧字符串实现逐项对照，同时不把“主路径切换”和“旧代码删除”混做。

### 23.4 验证命令

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2CodegenUt.AstDsl_ControlFlowAndCtorInit_Ok --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.GenerateResourcesSource_Ok --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2CodegenUt.* --gtest_color=no
```

### 23.5 验证结果

- `ut_libge_common_utest` 重编通过
- `Om2CodegenUt.AstDsl_ControlFlowAndCtorInit_Ok` 通过
- `ProgramGeneratorUt.GenerateResourcesSource_Ok` 通过
- `ProgramGeneratorUt.*` 9 个用例通过
- `Om2CodegenUt.*` 5 个用例通过

### 23.6 后续关注点

- `resources` 已切到 AST 顶层 `TranslationUnit`，后续 Phase 6 应只处理 `args_manager`，不要顺手把 `load_and_run` 混进来。
- 这一阶段补的 `for / range-for / ctor init-list` 已经进入公共 AST 基础设施，后续 Phase 6/7 应优先复用，不再回退成大块字符串。
- 旧 `GenOm2ModelConstructor / GenInitResourcesImpl / EmitReleaseResourcesCode` 等 helper 仍保留在仓库中，统一留到 Phase 8 清理。

## 24. 2026-04-07 Phase 6: args_manager AST/DSL 迁移

### 24.1 本次 Step 边界

- 只迁移 `args_manager.cpp` 生成路径到 AST/DSL
- `load_and_run` 继续保留旧路径
- 不清理旧 `GenArgsTableImpl(...)` helper，统一留到 Phase 8
- 不引入新的 semantic model，继续只消费 `Om2Document + TaskCodeHandler`
- 只补本阶段必需的最小 AST 能力：
  - `MemcpyExpr + ast_.Memcpy(...)`
  - `SizeofExpr + ast_.Sizeof(...)`

### 24.2 主要改动

- 新增 [args_manager_file_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/file_handler/args_manager_file_handler.h)
- 新增 [args_manager_file_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/file_handler/args_manager_file_handler.cc)
  - `ArgsManagerFileHandler` 继承 `FileHandler`
  - 对外只提供 `Om2ArgsTable` 6 个成员函数的构造接口：
    - `BuildInitMethod`
    - `BuildDestructor`
    - `BuildGetArgsInfoMethod`
    - `BuildGetDevArgAddrMethod`
    - `BuildGetHostArgAddrMethod`
    - `BuildUpdateHostArgsMethod`
    - `BuildCopyArgsToDeviceMethod`
  - `BuildUpdateHostArgsMethod()` 中的内存写入改为 DSL：
    - `ast_.Memcpy(host_addr, addr.Addr(), ast_.Sizeof(addr))`
- 修改 [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc)
  - `GenerateArgsManagerSource(...)` 改为组装 `TranslationUnit`
  - 顶层结构变为：
    - `#include "<model>_interface.h"`
    - 空行
    - `namespace om2 { ... }`
  - 结果直接写入 `ProgramFile.unit`，不再依赖 `fragments`
- 修改 [file_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/file_handler/file_handler.h)
  - 新增 `AclrtMalloc(...)` DSL 包装，避免 `ArgsManagerFileHandler` 自行散落 ACL 调用拼装
- 修改 [ast_nodes.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/ast/ast_nodes.h)
- 修改 [ast_nodes.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/ast/ast_nodes.cc)
  - 新增 `MemcpyExpr / SizeofExpr`
- 修改 [ast_build_context.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/ast/ast_build_context.h)
- 修改 [ast_build_context.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/ast/ast_build_context.cc)
  - 新增 DSL：
    - `Memcpy(...)`
    - `Sizeof(...)`
- 修改 [code_emitter.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/emitter/code_emitter.h)
- 修改 [cpp_emitter.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/emitter/cpp_emitter.h)
- 修改 [cpp_emitter.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/emitter/cpp_emitter.cc)
  - 支持 `std::memcpy(dst, src, size)` 和 `sizeof(expr)` 的 emit
- 修改 [om2_codegen_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/om2_codegen_unittest.cc)
  - 新增 `AstDsl_MemcpyAndSizeof_Ok`
- 修改 [program_generator_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/program_generator_unittest.cc)
  - `GenerateLoadAndRunSource_Ok` 增加 `args_manager_file.unit != nullptr` 和 `fragments.empty()` 断言
  - golden 更新到 Phase 6 AST 输出

### 24.3 为什么这个边界正确

- `args_manager.cpp` 的 render 输入只依赖 `om2_doc_.args_table`，属于最纯粹的 render 迁移文件之一，适合在 `resources` 之后单独切到 AST/DSL。
- `memcpy / sizeof` 是 `UpdateHostArgs()` 中固定语义且后续可复用的表达，和 `ToStrExpr` 一样，应该下沉到 AST/DSL，而不是散落在 file handler 的裸字符串里。
- `ProgramGenerator` 继续负责 include / namespace / `TranslationUnit` 组装，`ArgsManagerFileHandler` 只负责方法级构树，保持了前几个 phase 的分工方式。
- 旧 helper 保留但不再走主路径，方便与旧实现逐项对照，同时不把“主路径切换”和“清理旧代码”混做。

### 24.4 验证命令

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2CodegenUt.AstDsl_MemcpyAndSizeof_Ok --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.GenerateLoadAndRunSource_Ok --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2CodegenUt.* --gtest_color=no
```

### 24.5 验证结果

- `ut_libge_common_utest` 重编通过
- `Om2CodegenUt.AstDsl_MemcpyAndSizeof_Ok` 通过
- `ProgramGeneratorUt.GenerateLoadAndRunSource_Ok` 通过
- `ProgramGeneratorUt.*` 通过
- `Om2CodegenUt.*` 通过

### 24.6 后续关注点

- `args_manager` 已切到 AST 顶层 `TranslationUnit`，后续 Phase 7 应只处理 `load_and_run`，不要回头混做其它文件迁移。
- 本阶段补的 `MemcpyExpr / SizeofExpr` 已进入公共 AST 基础设施，后续 `load_and_run` 如有类似固定表达，应优先复用，而不是在 file handler 中回退为裸字符串。
- 旧 `GenerateArgsManagerSource(...) / GenArgsTableImpl(...)` 相关兼容代码仍在仓库中，统一留到 Phase 8 清理。

---

## 25. Phase 7：迁移 `load_and_run.cpp` 到 file handler / AST 主路径

### 25.1 对应提交

- 待本次提交补充

### 25.2 涉及文件

- 新增 [load_and_run_file_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/file_handler/load_and_run_file_handler.h)
- 新增 [load_and_run_file_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/file_handler/load_and_run_file_handler.cc)
- 修改 [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc)
- 修改 [program_generator.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.h)
- 修改 [task_code_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/task_code_handler.h)
- 修改各 `task_code_handler/**` 的 `RenderDistribution / RenderDistHelper` 接口及实现
- 修改 [kernel_task_code_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_handler/fe/kernel_task_code_handler.cc)
- 修改 [ast_nodes.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/ast/ast_nodes.h)
- 修改 [ast_build_context.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/ast/ast_build_context.h)
- 修改 [ast_build_context.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/ast/ast_build_context.cc)
- 修改 [cpp_emitter.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/emitter/cpp_emitter.cc)
- 修改 [stable_part_provider.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/emitter/stable_parts/stable_part_provider.cc)
- 修改 [file_handler.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/file_handler/file_handler.h)
- 修改 [om2_document_builder_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/om2_document_builder_unittest.cc)
- 修改 [program_generator_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/program_generator_unittest.cc)

### 25.3 本 Phase 目标

把 `load_and_run.cpp` 从旧的 fragment / raw-string 主路径切到与 `kernel_reg / interface / resources / args_manager` 一致的模式：

- `ProgramGenerator` 只负责文件级组装
- `LoadAndRunFileHandler` 负责 anonymous namespace helper、`Load/RunAsync/Run`
- `TaskCodeHandler::RenderDistribution / RenderDistHelper` 切到 AST 接口
- `ProgramFile.unit` 成为 `kLoadingAndRunningFile` 的唯一主输出

同时清理本阶段中途引入的旧接口兼容桥，不再保留 concrete handler 的 `AstContext + vector<AstNode *>` 旧签名。

### 25.4 旧逻辑入口与新逻辑入口

旧逻辑入口：

- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::GenerateLoadAndRunSource(...)`
- 旧 `GenLoadImpl / GenRunImpl / GenExternalApiImpl`
- 各 `TaskCodeHandler::RenderDistribution(AstContext &, std::vector<AstNode *> &)`

新逻辑入口：

- [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc) `ProgramGenerator::GenerateLoadAndRunSource(...)`
- [load_and_run_file_handler.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/file_handler/load_and_run_file_handler.cc)
  - `BuildAnonymousNamespaceItems()`
  - `BuildLoadMethod()`
  - `BuildRunAsyncMethod()`
  - `BuildRunMethod()`
- 各 `TaskCodeHandler::RenderDistribution(AstBuildContext &, std::vector<BodyItem> &)`
- 各 `TaskCodeHandler::RenderDistHelper(AstBuildContext &, std::vector<DeclNode *> &)`

### 25.5 本 Phase 的具体改动

- 新增 `LoadAndRunFileHandler`，将 `load_and_run.cpp` 的文件骨架、anonymous namespace、`Om2Model::Load/RunAsync/Run` 迁入 file handler。
- `GenerateLoadAndRunSource(...)` 现在直接构造 `TranslationUnit` 并写入 `ProgramFile.unit`。
- C 接口 `Om2ModelCreate / RunAsync / Run / Destroy` 先通过 stable part 挂到文件尾部。
- `TaskCodeHandler` 公共接口统一切到新签名：
  - `RenderDistribution(AstBuildContext &, std::vector<BodyItem> &)`
  - `RenderDistHelper(AstBuildContext &, std::vector<DeclNode *> &)`
- `KernelTaskCodeHandler::GenArgsCode(...)` 开始基于 AST 生成地址准备语句，不再整段拼接旧 raw 语句。
- `KernelTaskCodeHandler::RenderDistribution(...)` 改为向 `BodyItem` 产出内容；简单 handler 同步切签名。
- AST / DSL 最小补齐：
  - `UnaryExpr::kDeref`
  - `AstBuildContext::Deref(...)`
  - `CppCastExpr::Kind::kConst`
  - `AstBuildContext::ConstCast(...)`
- UT 全面切新接口：
  - `om2_document_builder_unittest` 不再调用 concrete handler 旧签名
  - `program_generator_unittest` 对 `load_and_run` 收紧成 `unit != nullptr && fragments.empty()`

### 25.6 等价性结论

这个 Phase 的等价性结论是：

- `load_and_run.cpp` 已完整切到 AST 主路径
- `TaskCodeHandler` 的 render 接口已统一切到 AST 输入/输出
- 生成的 `load_and_run.cpp` 文本通过既有 golden UT 约束

也就是说，本 Phase 证明的是“主路径切换后的最终输出仍与当前基线一致”，而不是继续保留旧 fragment 路径双写。

### 25.7 直接证据

- `ProgramGeneratorUt.GenerateLoadAndRunSource*` 四个 golden 用例全部通过
- `Om2DocumentBuilderUt` 中直接调用 render 接口的聚焦用例已经改成新接口并通过
- 代码库中已不存在 concrete handler 的旧 render 签名调用点

### 25.8 验证命令

实际执行过：

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.RenderDistribution_UsesSemanticLaunchAndArgs_Aicore_Ok:Om2DocumentBuilderUt.RenderDistribution_UsesSemanticLaunchAndArgs_Aicpu_Ok:Om2DocumentBuilderUt.RenderDistribution_UsesSemanticSimpleTaskContribs_Ok --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.GenerateLoadAndRunSource_Ok:ProgramGeneratorUt.GenerateLoadAndRunSource2_Ok:ProgramGeneratorUt.GenerateLoadAndRunSourceForAicpu_Ok:ProgramGeneratorUt.GenerateLoadAndRunSourceForDynamicIo_Ok --gtest_color=no
```

### 25.9 验证结果

- `ut_libge_common_utest` 重编通过
- `Om2DocumentBuilderUt` 上述 3 个聚焦用例通过
- `ProgramGeneratorUt.GenerateLoadAndRunSource_Ok` 通过
- `ProgramGeneratorUt.GenerateLoadAndRunSource2_Ok` 通过
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForAicpu_Ok` 通过
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForDynamicIo_Ok` 通过

### 25.10 当前测试看护

- `Om2DocumentBuilderUt.RenderDistribution_UsesSemanticLaunchAndArgs_Aicore_Ok`
- `Om2DocumentBuilderUt.RenderDistribution_UsesSemanticLaunchAndArgs_Aicpu_Ok`
- `Om2DocumentBuilderUt.RenderDistribution_UsesSemanticSimpleTaskContribs_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSource_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSource2_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForAicpu_Ok`
- `ProgramGeneratorUt.GenerateLoadAndRunSourceForDynamicIo_Ok`

### 25.11 剩余风险 / 后续关注点

- 本次只跑了 `Om2DocumentBuilderUt` 和 `ProgramGeneratorUt` 的聚焦用例，尚未补跑 `ProgramGeneratorUt.* / Om2CodegenUt.* / Om2DocumentBuilderUt.*` 全量。
- `KernelTaskCodeHandler::RenderDistribution(...)` 里仍保留部分 body-level raw stmt，后续 Phase 8 如继续清理，可再逐步把这部分收窄到更纯的 DSL 表达。
- 旧 `ProgramGenerator` 中已经退出主路径但仍留存的 `load_and_run` 兼容 helper，可以在后续清理阶段统一删除。

---

## 26. Phase 8：彻底清理已退出主路径的 fragment / 旧 helper

### 26.1 对应提交

- 待本次提交补充

### 26.2 涉及文件

- 修改 [om2_codegen.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_codegen.h)
- 修改 [program_generator.h](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.h)
- 修改 [program_generator.cc](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc)
- 修改 [program_generator_unittest.cc](/home/xiezhengkai/gitcode/ge/tests/ge/ut/ge/common/program_generator_unittest.cc)

### 26.3 本 Phase 目标

在 `kernel_reg / interface / resources / args_manager / load_and_run` 全部切到 AST/DSL 主路径后，彻底删除已经退出主路径的旧文件组装方式：

- 删除 `ProgramFile.fragments`，不再保留 fragment 容器
- 删除 `ProgramGenerator` 中所有旧 helper / `WriteXxxSource(...)` 写入口
- `CMakeLists.txt` 改为直接写 `ProgramFile.content`
- 生成类 C++ 文件只允许通过 `ProgramFile.unit` 进入 emitter

这个 Phase 的目标是“收口并删除旧实现”，不是继续扩展 AST 能力，也不是继续调整业务语义。

### 26.4 本 Phase 的具体改动

- 删除 `ProgramFile.fragments` 字段，`ProgramFile` 只保留：
  - `unit`：C++ 生成文件的 AST 根
  - `content`：最终输出文本
- 删除 `Program` 这个中间数组容器，生成结果直接收进 `ProgramGenerator` 自身
- `ProgramGenerator` 改为单阶段构造：
  - 删除 `Init(...)`
  - 构造函数直接接收 `task_code_handlers + om2_doc`
  - 头文件内联完成成员赋值，不再保留额外校验和两阶段初始化
- 删除 `ProgramGenerator` 中已经退出主路径的旧接口和实现：
  - `AppendProgramFragment / AppendProgramFragments`
  - `WriteInterfaceHeader / WriteResourcesSource / WriteKernelRegSource / WriteLoadAndRunSource / WriteCMakeLists / WriteArgsManagerSource`
  - `GenKernelRegConsts / GenKernelRegCommonFuncs / GenKernelRegFuncsImpl / GenRegisterKernelsImpl`
  - `GenArgsTableImpl`
  - `GenInterfaceHeaderMacros / GenInterfaceHeaderCommonFunc / GenInterfaceHeaderCommonPart`
  - `GenInterfaceHeaderOm2ArgsTableClass / GenInterfaceHeaderOm2ModelClass / GenInterfaceHeaderExternalApi`
  - `GenOm2ModelConstructor / GenOm2ModelDestructor`
  - `GenInitResourcesImpl / GenReleaseResourcesImpl`
- `EmitProgram(...)` 收紧为：
  - 已有 `content` 的文件直接保留
  - 否则必须由 `unit` 经 emitter 产出 `content`
  - 不再存在 fragment fallback
- `GenerateProgram(...) / EmitProgram(...) / GenerateXxxSource(...)` 全部改成无参成员函数
- 外部统一通过 `GetProgramFile(GeneratedFileIndex)` 读取生成结果，不再传入或返回 `Program`
- `GenerateMakeFile(...)` 改为直接填充 `ProgramFile.content`，不再通过 `RAW_CODE_STMT` 或 fragment 路径中转
- `ProgramGeneratorUt` 同步收紧：
  - 非 `CMakeLists` 文件要求 `unit != nullptr`
  - `CMakeLists` 要求 `unit == nullptr && content` 非空
  - 新增 `GenerateProgram_FileStorageShape_Ok`，直接约束整套输出文件的存储形态
- 由于 emitter 输出会带来空行/缩进归一化，本阶段只更新 golden，不再回调业务代码去做格式兼容

### 26.5 为什么这个边界正确

- 到 Phase 7 为止，所有目标 C++ 文件都已经切到 `TranslationUnit` 主路径；继续保留 `fragments` 和旧 helper 只会让主路径边界变松，后续容易被误用。
- `CMakeLists.txt` 本质是纯文本文件，不属于 AST 代码生成范畴；直接写 `content` 比继续借用 fragment 容器更符合职责。
- 这次收口没有改变任何业务语义，只是把“历史兼容的文件拼装方式”删掉，并把 golden 更新到当前 emitter 的稳定输出。

### 26.6 等价性结论

- `ProgramGenerator` 的主输出模型已经收敛为两种合法形态：
  - C++ 文件：`unit -> emitter -> content`
  - 文本文件：直接 `content`
- `ProgramGenerator` 已经成为唯一的生成结果持有者，外部只消费按文件索引暴露的只读产物
- 旧 fragment 组装路径已经彻底从代码中删除
- 当前行为等价性由既有 `ProgramGeneratorUt / Om2DocumentBuilderUt / Om2CodegenUt` 回归覆盖

### 26.7 验证命令

实际执行过：

```bash
/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.* --gtest_color=no
/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2CodegenUt.* --gtest_color=no
```

### 26.8 验证结果

- `ProgramGeneratorUt.*` 10 个用例通过
- `Om2DocumentBuilderUt.*` 20 个用例通过
- `Om2CodegenUt.*` 7 个用例通过

### 26.9 剩余风险 / 后续关注点

- `KernelTaskCodeHandler::RenderDistribution(...)` 中仍保留 body-level `RawCodeStmt`，但这已经属于 AST 能力收窄问题，不再属于旧 fragment 主路径清理范围。
- 本阶段未修改 ST；如果后续发现有测试直接依赖内部文件存储形态，应调整测试依赖而不是恢复旧实现。
