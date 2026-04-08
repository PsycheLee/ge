# OM2 Codegen 业务逻辑解耦：分步实施计划

本文档是可由 agent 逐步执行的改造计划。每一步都是一个独立可编译、可验证的增量变更。

**前置依赖**：阅读 `semantic_data_structure_design.md` 了解完整的数据结构设计。

**文件路径约定**：所有路径相对于 `base/common/om2/codegen/`。

**核心原则**：Semantic 数据结构 = "ready-to-render"，gen 代码时直接从数据结构取值并拼接，不做额外业务处理。

**整体结构**：

| 阶段 | Step 范围 | 目标 |
|------|----------|------|
| Phase 0 / Pre-flight | Step 0 | 固定 golden baseline，补齐测试 helper，建立回归基线 |
| A. 构建 Om2Document | Step 1-11 | Builder 完整产出 Om2Document，旧逻辑不变 |
| B. 切换 ProgramGenerator 全局依赖 | Step 12-16 | ProgramGenerator 级别的消费点逐项切到 om2_doc_ |
| C. 引入 TaskHandler 并切换 Render | Step 17-21 | 将现有 TaskCodeHandler 演进为按 taskType 注册的 `TaskCodeHandler`，拆分 `Contribute + RenderDistribution + RenderDistHelper` |
| D. 切换 simple task 和 args table | Step 22-23 | simple task handler 和 args table codegen 切换 |
| E. 清理 | Step 24-25 | 删除旧状态和旧接口 |

---

## Phase 0 / Pre-flight：固定回归基线

### Step 0：固定 golden baseline 与测试 helper

**目标**：在开始 Phase A 之前固定迁移前基线，确保后续每一步都能验证“最终输出未变”。

#### 0.1 操作

1. 将现有 `tests/ge/ut/ge/common/program_generator_unittest.cc` 中的 expected string 提取/固化为 baseline
2. 若文件较长，迁移为 golden files，目录建议为：
   `tests/ge/ut/data/om2_codegen_golden/`
3. 在测试侧抽象统一 helper：

```cpp
Status BuildFullProgram(const GeModelPtr &model, Program &program);
void EmitAllProgramFiles(const Program &program,
                         std::map<GeneratedFileIndex, std::string> &outputs);
```

4. `EmitAllProgramFiles(...)` 的实现直接复用现有 `CppEmitter + EmitCodeFromNodes(...)`，按 file index 将 `Program[file]` emit 成字符串
5. 建立迁移前黄金集，至少覆盖现有 7 个 case 的原始覆盖范围：
   - `GenerateMakefile_Ok`
   - `GenerateResourcesSource_Ok`
   - `GenerateInterfaceHeader_Ok`
   - `GenerateLoadAndRunSource_Ok`
   - `GenerateLoadAndRunSource2_Ok`
   - `GenerateLoadAndRunSourceForAicpu_Ok`
   - `GenerateLoadAndRunSourceForDynamicIo_Ok`

#### 0.2 验证

- 迁移前测试全部通过
- golden files 或 baseline strings 固定完成
- 对同一 fake model，`EmitAllProgramFiles(...)` 输出稳定

---

## Phase A：构建 Om2Document

### Step 1：新增 Semantic 数据结构头文件

**目标**：创建 `om2_model_semantic.h`，定义所有 Semantic 数据结构。此步不修改任何现有文件。

#### 1.1 操作

新建文件 `base/common/om2/codegen/om2_model_semantic.h`，包含以下内容（具体字段见 `semantic_data_structure_design.md` 第 3 节）：

**枚举类型：**
- `KernelBinaryKind` { kAicore, kAicpu, kCustAicpu }
- `AddrValueKind` { kInputInstance, kOutputInstance, kWorkspace, kConstTensor, kCustomValue, kPlaceholder, kLevel1DescPtr, kShapeInfoBuffer, kOptionalEmpty }
- `MemoryAppType` { kFix, kFeatureMap, kModelIo }

**结构体（按依赖顺序声明）：**
1. `RuntimeResourceSemantic`
2. `ModelIoEntry` 和 `ModelIoSemantic`
3. `ConstInputEntry`
4. `KernelBinaryRecord` 和 `KernelRegistrySemantic`
5. `LaunchConfigSemantic` 和 `LaunchCallSemantic`
6. `AddrSemantic`
7. `ArgsTableEntrySemantic`
8. `AicpuArgsSemantic` 和 `AicpuExtInfoSemantic`
9. `KernelTaskSemantic`
10. `TaskSemanticHeader`
11. `ArgsTableSemantic`
12. `Om2Document`

include 依赖：
- `<string>`, `<vector>`, `<set>`, `<unordered_map>`, `<memory>`, `<cstdint>`, `<optional>`
- `"common/om2/codegen/om2_codegen_types.h"`

#### 1.2 验证

- 在 `program_generator.cc` 开头加一行 `#include "common/om2/codegen/om2_model_semantic.h"` 验证编译通过
- 确认 `Om2Document doc;` 可以默认构造
- 验证通过后移除临时 include

---

### Step 2：新增 Om2DocumentBuilder 骨架

**目标**：创建 builder 的骨架接口。在 `ProgramGenerator::Init()` 之后调用但暂不使用结果。

#### 2.1 操作

新建 `base/common/om2/codegen/om2_document_builder.h`：

```cpp
#include "common/om2/codegen/om2_model_semantic.h"
#include "common/model/ge_model.h"
#include "common/om2/codegen/task_code_handler/task_code_handler.h"

namespace ge {
class Om2DocumentBuilder {
 public:
  /// 从 GeModel 提取全部语义，填充 Om2Document。
  /// task_generators 用于 ParseOpIndex，不做 codegen。
  Status Build(const GeModelPtr &model,
               const std::vector<TaskCodeHandlerPtr> &task_generators,
               Om2Document &doc);

 private:
  Status BuildModelInfo(const GeModelPtr &model, Om2Document &doc);
  Status BuildRuntimeResource(const GeModelPtr &model, Om2Document &doc);
  Status BuildModelIo(const GeModelPtr &model, Om2Document &doc);
  Status BuildConstInputs(const GeModelPtr &model,
                           const std::vector<TaskCodeHandlerPtr> &task_generators,
                           Om2Document &doc);
  Status BuildKernelRegistry(const GeModelPtr &model,
                              const std::vector<TaskCodeHandlerPtr> &task_generators,
                              Om2Document &doc);
  Status BuildTaskSemantics(const GeModelPtr &model,
                             const std::vector<TaskCodeHandlerPtr> &task_generators,
                             Om2Document &doc);
  Status AggregateArgsTable(Om2Document &doc);
};
}  // namespace ge
```

新建 `base/common/om2/codegen/om2_document_builder.cc`：

实现 `Build` 方法按顺序调用各子方法。各子方法先实现为 stub（return SUCCESS）。

修改 `program_generator.h`：
- 新增 `#include "common/om2/codegen/om2_model_semantic.h"`
- 新增成员变量 `Om2Document om2_doc_;`

修改 `program_generator.cc` 的 `Init()` 末尾：
```cpp
Om2DocumentBuilder builder;
GE_ASSERT_SUCCESS(builder.Build(ge_model_, task_code_handler_list_, om2_doc_));
```

#### 2.2 验证

- 编译通过
- Init() 正常返回 SUCCESS

---

### Step 3：实现 BuildModelInfo 和 BuildRuntimeResource

**目标**：提取模型名称和 runtime 参数到 Om2Document。

#### 3.1 操作

在 `om2_document_builder.cc` 中实现：

**BuildModelInfo**：
```cpp
doc.model_name = model->GetName();
```

**BuildRuntimeResource**：
参照 `ProgramGenerator::InitRuntimeParams()`（program_generator.cc:922-930），将相同的逻辑复制到 builder 中，填充 `doc.runtime` 的各字段（total_mem_size, total_weight_size, stream_num, notify_num, event_num, label_num）。

注意：`kernel_bin_num` 此时还不知道，留到 `BuildKernelRegistry` 中设置。

#### 3.2 验证

- 编译通过
- 在 `Init()` 中添加 assert 验证 `om2_doc_.runtime.total_mem_size == runtime_param_.mem_size` 等

---

### Step 4：实现 BuildModelIo

**目标**：提前提取 model I/O 信息。

#### 4.1 操作

在 `om2_document_builder.cc` 中实现 `BuildModelIo`：

参照 `CollectRunMemcpyCode`（program_generator.cc:100-123）和 `SortModeIoAddrOffsets`（program_generator.cc:287-318）：

1. 遍历 compute_graph 的 DirectNode
2. 对 Data 节点：
   - 获取 `ATTR_NAME_INDEX` → `external_index`
   - 获取 `output_offsets[0]` → `memory_offset`
   - 创建 `ModelIoEntry { external_index, memory_offset, update_host_args_index, true }`
   - 插入 `doc.model_io.io_offsets`
   - `++doc.model_io.input_count`, `++update_host_args_index`
3. 对 NetOutput 节点：
   - 遍历所有 input
   - 获取 `input_offsets[i]` → `memory_offset`
   - 创建 `ModelIoEntry`
   - 插入 `doc.model_io.io_offsets`
   - `++doc.model_io.output_count`, `++update_host_args_index`
4. 排序生成 `sorted_io_addr_offsets`

#### 4.2 验证

- 编译通过
- 在 `GenerateLoadAndRunSource` 中（GenRunImpl 之后），assert `om2_doc_.model_io.io_offsets == model_io_offsets_`

---

### Step 5：实现 BuildConstInputs

**目标**：一次性扫描所有 op 的常量输入。

#### 5.1 操作

在 `om2_document_builder.cc` 中实现 `BuildConstInputs`：

参照 `ProgramGenerator::GenConstInputs`（program_generator.cc:794-817）：

1. 获取 model_task_def，遍历所有 task
2. 对每个 task，通过 `task_generators[i]->ParseOpIndex(task_def)` 获取 op_index
3. 如果 op_index 有效，找到 op_desc
4. 遍历 op_desc 的所有 input，检查 `v_is_input_const[i]`
5. 对常量 input：
   - 获取 `data_offset`（通过 `TensorUtils::GetDataOffset`）
   - 如果已有该 offset → 跳过（去重）
   - 否则创建 `ConstInputEntry { data_offset, "const_" + index }`
   - 添加到 `doc.const_inputs`

同时在 Builder 内部维护 `unordered_map<int64_t, std::string> weight_offset_to_varname_` 供 BuildTaskSemantics 使用。

#### 5.2 验证

- 编译通过
- 在 `GenLoadImpl` 之后，assert `const_inputs` 的 weight_offset 集合与旧 `weight_offset_to_varname` 的 key 集合一致

---

### Step 6：实现 BuildKernelRegistry

**目标**：提取 kernel 注册信息。

#### 6.1 操作

在 `om2_document_builder.cc` 中实现 `BuildKernelRegistry`：

参照 `GenRegisterKernelsImpl`（program_generator.cc:757-783）和 `GenBinRegisterCode`（program_generator.cc:699-755）：

1. 遍历所有 task
2. 对需要 binary kernel 的 task（`Om2CodegenUtils::RequireBinaryKernel`）：
   - 获取 op_desc
   - 从 task_def 中提取 kernel_name、stub_func/bin path、magic 等信息
   - 检查 `func_handle_indices` 中是否已存在同名 kernel
   - 不存在则创建 `KernelBinaryRecord`，设置 kind（AICore/AICPU/CustAicpu）
   - 添加到 `doc.kernel_registry.binaries`

3. 设置 `doc.kernel_registry.func_handle_indices`
4. 设置 `doc.runtime.kernel_bin_num = doc.kernel_registry.binaries.size()`

#### 6.2 验证

- 编译通过
- 在 `GenerateKernelRegSource` 之后，assert `om2_doc_.kernel_registry.func_handle_indices == func_handle_indices_`
- assert `om2_doc_.runtime.kernel_bin_num == runtime_param_.kernel_bin_num`

---

### Step 7：实现 BuildTaskSemantics - 简单 task 类型和 stub task

**目标**：处理 FusionStart/End、EndGraph 和 stub 类型，并把 task-specific semantic 的 owner 固定为各 task handler。基类统一持有 `TaskSemanticHeader`；simple task/stub task 不额外定义 `Contribution` 承载类型。

**架构约束**：从 Step 7 开始，task-specific 逻辑的最终形态不是“全部并入单体 Builder”。正确终态应为：

- `Om2DocumentBuilder` 负责公共文档拼装和图级共享上下文
- 按 `ModelTaskType` 注册的 `TaskCodeHandler` 负责 task-specific `Contribute(...)`
- 同一批 handler 后续继续负责 `RenderDistribution(...)` / `RenderDistHelper(...)`

因此，本 Step 之后的方向应固定为：

- `BuildTaskSemantics` 只遍历 task、准备公共 context、调用 `task_generator->Contribute(context)`
- 各 task handler 自己维护自己的 header/semantic
- builder 不再将 per-task contribution 挂到 `Om2Document`
- 后续 `RenderDistribution(...)` / `RenderDistHelper(...)` 由同一个 handler 直接消费自身保存的 semantic

#### 7.1 操作

在 `om2_document_builder.cc` 的 `BuildTaskSemantics` 中：

1. 遍历所有 task
2. 对每个 task 构造 `TaskSemanticContributeContext`，其中包含：
   - `task_type/task_def/op_index/op_desc`
   - `runtime/model_io/func_handle_indices/weight_offset_to_varname/op_id_to_input_edges`
   - `next_args_table_index/next_host_args_offset/aicpu_task_count` 这类需要由 handler 就地推进的全局游标
3. 调用 `task_generators[i]->Contribute(context)`：
   - `FusionStartTaskCodeHandler` 内部维护基类 `header_`
   - `FusionEndTaskCodeHandler` 内部维护基类 `header_`
   - `EndGraphTaskCodeHandler` 内部维护基类 `header_`
   - `KernelTaskCodeHandler` 内部维护 `header_ + KernelTaskSemantic`
   - base `TaskCodeHandler` 默认只维护 `header_`
4. builder 不再 `push_back` task contribution，也不再对具体 contribution 类型做分支判断
5. `doc.aicpu_task_count`、`next_args_table_index`、`next_host_args_offset` 的推进逻辑由各 handler 在 `Contribute(...)` 内直接基于 context 指针更新

#### 7.2 验证

- 编译通过
- assert `doc.aicpu_task_count == aicpu_task_num_`
- 通过 UT 从 `task_generators[i]` 读取各 handler 的内部 header / kernel semantic，校验：
  - simple task 的 `header.stream_id`
  - stub task 仅保留基类 `header_`
  - kernel task 的 `is_aicpu/aicpu_task_index` 口径正确

---

### Step 8：实现 KernelTaskHandler::Contribute - 地址解析

**目标**：将 kernel task 的地址解析结果（input/output/workspace addr）迁移到按 `ModelTaskType` 注册的 handler 的 `Contribute(...)` 中。

这是最复杂的一步，需要将 `Om2ModelUtils` 的三个函数 + `GetOrCreateInputVarName` 的业务逻辑提取为纯数据版本，并从“边解析边生成”的 generator 写法改造成“Contribute 产 semantic”的 handler 写法。

#### 8.1 预计算地址变量名

在 task handler 的 `Contribute(...)` 路径中新增 helper（builder 提供公共图级辅助数据，例如 `op_desc_by_index_`、`model_io`、`const_inputs` 等）：

参照 `BuildOpInputEdges`（program_generator.cc:819-864）和 `GetOrCreateInputVarName`（om2_model_utils.cc:86-118）：

1. 调用 `BuildOpInputEdges` 构建 `op_id_to_input_edges`
2. 按 task 处理顺序遍历每个 kernel task 的 op：
   - 对每个 output：分配 `"op{idx}_output{i}"`，写入 `src_edges.output_var_names`
   - 对每个非 const input：
     - 查 src_op 的 output_var_names
     - 已有 → 记录 `symbol_hint = 已有名`, `is_reused_from_upstream = true`
     - 未有 → 分配 `"op{idx}_input{non_const_idx}"`，写回 src_edges，设 `is_reused_from_upstream = false`

详细算法见附录 B。

#### 8.2 提取 Input 地址

参照 `Om2ModelUtils::BuildSingleInputAddrNode`（om2_model_utils.cc:135-173）：

对每个 input 创建 `AddrSemantic`：
- const input → `kind = kConstTensor`, `symbol_hint = const_inputs[offset].var_name`, `is_reused_from_upstream = true`（变量在 Load 开头声明）
- 非 const → `kind = kInputInstance`, `mem_offset = input_offsets[non_const_idx]`
  - 如果 offset 在 `model_io.io_offsets` 中 → `memory_app = kModelIo`, `compile_state_io_addr_offset = offset`
  - `symbol_hint` 和 `is_reused_from_upstream` 从 Step 8.1 预计算获取
  - 调用 `GetValidatedTensorMemType` 做 memory_type 校验

#### 8.3 提取 Output 地址

参照 `Om2ModelUtils::GenOutputAddrCode`（om2_model_utils.cc:246-291）：

对每个 output 创建 `AddrSemantic`：
- ALWAYS_EMPTY → `kind = kOptionalEmpty`, `symbol_hint = "op{idx}_output{i}"`
- 否则 → `kind = kOutputInstance`, `mem_offset = v_output_offset[i]`, `symbol_hint = "op{idx}_output{i}"`
  - 如果 offset 在 `model_io.io_offsets` 中 → `memory_app = kModelIo`

#### 8.4 提取 Workspace 地址

参照 `Om2ModelUtils::BuildSingleWorkspaceAddrNode`（om2_model_utils.cc:315-355）：

对每个 workspace 创建 `AddrSemantic`：
- `kind = kWorkspace`, `mem_offset = v_workspace_offset[i]`, `symbol_hint = "op{idx}_ws{i}"`
- 做 memory_type 校验（当前只支持 HBM）

#### 8.5 验证

- 编译通过
- 在 `GenArgsCode` 中（调用 Om2ModelUtils 三个函数之后），assert 新旧 addr 的 var_name 和 mem_type 一致

---

### Step 9：实现 KernelTaskHandler::Contribute - LaunchCall 和 ArgsFormat

**目标**：在 kernel task handler 的 `Contribute(...)` 中提取 launch 配置和 `ordered_arg_values`。

#### 9.1 提取 LaunchCallSemantic

参照 `KernelTaskCodeHandler::AssembleLaunchKernelConfig`（kernel_task_code_handler.cc:414-446）：

填充 `LaunchCallSemantic` 所有字段：block_dim, stream_id, config.schedule_mode, config.engine_type, func_handle_index 等。

#### 9.2 提取 ordered_arg_values

参照 `KernelTaskCodeHandler::GenArgsByArgsFormat`（kernel_task_code_handler.cc:865-912）：

按 ArgsFormat 遍历 arg_descs，为每个 entry 从已提取的 input_addrs/output_addrs/workspace_addrs 中查找对应的 `AddrSemantic`，追加到 `ordered_arg_values`：

- `AddrType::INPUT` / `INPUT_INSTANCE` → 从 input_addrs 查找，设 `kind = kInputInstance`
- `AddrType::OUTPUT` / `OUTPUT_INSTANCE` → 从 output_addrs 查找，设 `kind = kOutputInstance`
- `AddrType::WORKSPACE` → 从 workspace_addrs 查找，设 `kind = kWorkspace`
- `AddrType::PLACEHOLDER` → 创建新 `AddrSemantic { kind=kPlaceholder, symbol_hint="op{idx}_place_holder{n}" }`
- `AddrType::CUSTOM_VALUE` → 创建新 `AddrSemantic { kind=kCustomValue, custom_value=... }`
- `AddrType::INPUT_DESC` / `OUTPUT_DESC` → `kind=kLevel1DescPtr`，后续跟 `kShapeInfoBuffer` + 关联的 input/output addrs

同时创建 `ArgsTableEntrySemantic`：
```cpp
entry.table_index = args_table_index;
entry.args_size = computed_args_size;
entry.host_offset = current_host_args_len;
// model_io_host_offsets 从 ordered_arg_values 中 memory_app == kModelIo 的项收集
```

#### 9.3 验证

- 编译通过
- assert `kernel_semantic.launch.block_dim` 与旧 `Om2LaunchKernelParam.block_dim` 一致
- assert `kernel_semantic.ordered_arg_values.size()` 与旧 `args_addr_nodes_.size()` 一致
- assert 各 symbol_hint 与旧 var_name 一致

---

### Step 10：实现 KernelTaskHandler::Contribute - AICPU 特有数据

**目标**：提取 AICPU 的 args buffer 和 ext info。

#### 10.1 操作

参照 `KernelTaskCodeHandler::AssembleAicpuArgsCode`（kernel_task_code_handler.cc:312-365）：
- 提取 `task_def.kernel().args()` → `aicpu_args.args_buffer`
- 提取 `args_size` → `aicpu_args.args_size`

参照 ext info 解析逻辑（`InitAicpuTaskExtInfo` + `ParseExtInfo`）：
- 复制 ext_info bytes 到 buffer
- 调用 `ParseExtInfo` 处理 buffer（更新 shape、设置 bitmap 等）
- 提取处理后的 bytes → `aicpu_ext_info.serialized_bytes`
- 提取 `session_info_offset`
- 设置 `aicpu_ext_info.total_len`

#### 10.2 验证

- 编译通过
- 对 AICPU task，assert ext_info 的 serialized_bytes 长度与当前一致
- assert session_info_offset 一致

---

### Step 11：实现 AggregateArgsTable

**目标**：从各 task handler 内部已构建的 kernel semantic 聚合全局 ArgsTable 信息。

#### 11.1 操作

在 `om2_document_builder.cc` 的 `AggregateArgsTable` 中：

遍历 `task_generators`：
```cpp
uint64_t max_end = 0UL;
for (const auto &task_generator : task_generators) {
  auto *kernel_generator = dynamic_cast<KernelTaskCodeHandler *>(task_generator.get());
  if ((kernel_generator != nullptr) &&
      kernel_generator->GetTaskSemantic().args_table_entry.has_value()) {
    const auto &entry = *kernel_generator->GetTaskSemantic().args_table_entry;
    doc.args_table.entries.push_back(entry);
    // 基于 host_offset + args_size 计算总长度，不假设连续布局
    max_end = std::max(max_end, entry.host_offset + entry.args_size);
  }
}
doc.args_table.total_host_args_len = max_end;
```

#### 11.2 验证

- 编译通过
- assert `om2_doc_.args_table.total_host_args_len == args_info_.host_args_len`

---

## Phase B：切换 ProgramGenerator 全局依赖

### Step 12：切换 runtime/header/resources 的 kernel_bin_num 消费点

**目标**：让 `GenInterfaceHeaderOm2ModelClass`、`GenOm2ModelConstructor`、`GenInitResourcesImpl` 从 `om2_doc_.runtime` 获取 `kernel_bin_num`，而非依赖 `runtime_param_.kernel_bin_num`（后者在 `GenRegisterKernelsImpl` 中设置）。

#### 12.1 操作

修改以下消费点，将 `runtime_param_.kernel_bin_num` 替换为 `om2_doc_.runtime.kernel_bin_num`：

1. `GenInterfaceHeaderOm2ModelClass`（program_generator.cc:1102）：
   ```cpp
   if (om2_doc_.runtime.kernel_bin_num > 0U) {  // 原：runtime_param_.kernel_bin_num
   ```

2. `GenOm2ModelConstructor`（program_generator.cc:1158）：
   ```cpp
   if (om2_doc_.runtime.kernel_bin_num > 0U) {
     EMIT_CODE(code, "  bin_handles_.resize(" + std::to_string(om2_doc_.runtime.kernel_bin_num) + ");");
     EMIT_CODE(code, "  func_handles_.resize(" + std::to_string(om2_doc_.runtime.kernel_bin_num) + ");");
   }
   ```

3. `GenInitResourcesImpl`（program_generator.cc:1187-1204）中 `EmitInitResourcesBaseCode` 和日志中对 `runtime_param_.kernel_bin_num` 的引用。

同理，如果 `stream_num`、`notify_num`、`event_num`、`label_num` 的其他消费点也引用 `runtime_param_`，一并切到 `om2_doc_.runtime`。

#### 12.2 验证

- 编译通过
- 现有 UT/ST 通过
- **尝试将 `GenerateInterfaceHeader` 移到 `GenerateKernelRegSource` 之前调用**：如果成功，说明 `kernel_bin_num` 的跨文件依赖已解除

---

### Step 13：切换 aicpu_task_count 消费点

**目标**：让 AICPU ext info 分配和 `GenAicpuArgsCommon` 的条件判断从 `om2_doc_.aicpu_task_count` 获取。

#### 13.1 操作

修改以下消费点，将 `aicpu_task_num_` 替换为 `om2_doc_.aicpu_task_count`：

1. `GenLoadImpl`（program_generator.cc:1247）：
   ```cpp
   load_impl_code.push_back(RAW_CODE_STMT(ast_ctx_,
     "  dev_ext_info_mem_ptrs_.resize(" + std::to_string(om2_doc_.aicpu_task_count) + ");"));
   ```

2. `GenerateLoadAndRunSource`（program_generator.cc:1434）：
   ```cpp
   if (om2_doc_.aicpu_task_count > 0UL) {
     GE_ASSERT_SUCCESS(GenAicpuArgsCommon(program));
   }
   ```

#### 13.2 验证

- 编译通过
- 现有 UT/ST 通过

---

### Step 14：切换 GenConstInputs 使用 Om2Document

**目标**：让常量输入代码从 `Om2Document.const_inputs` 生成。

#### 14.1 操作

修改 `ProgramGenerator::GenLoadImpl`：

替换原来的 `GenConstInputs` 调用和 `weight_offset_to_varname` 累积逻辑：

```cpp
// 从 Om2Document 生成 const input 声明
std::vector<AstNode *> const_input_ast_nodes;
for (const auto &entry : om2_doc_.const_inputs) {
  const_input_ast_nodes.push_back(RAW_CODE_STMT(ast_ctx_,
    "  auto " + entry.var_name + " = GET_ADDR(total_weight_mem_ptr_, " +
    std::to_string(entry.weight_offset) + ");"));
}

// 构建 weight_offset_to_varname 供 ProcessLoadTask 使用（过渡期）
std::unordered_map<int64_t, std::string> weight_offset_to_varname;
for (const auto &entry : om2_doc_.const_inputs) {
  weight_offset_to_varname[entry.weight_offset] = entry.var_name;
}
```

从 `ProcessLoadTask` 中移除对 `GenConstInputs` 的调用。

#### 14.2 验证

- 编译通过
- 现有 UT/ST 通过
- 生成代码 diff 为空

---

### Step 15：切换 model_io_offsets_ 使用 Om2Document

**目标**：让 `TaskDistributionContext.model_io_offsets` 从 Om2Document 获取。

#### 15.1 操作

修改 `ProcessLoadTask` 中构造 `TaskDistributionContext` 时：
```cpp
TaskDistributionContext task_dist_ctx = {
    ..., om2_doc_.model_io.io_offsets};  // 替换 model_io_offsets_
```

此时 `model_io_offsets_` 不再需要由 `GenRunImpl` 预填充。可以验证 `GenerateLoadAndRunSource` 中 GenRunImpl 和 GenLoadImpl 的调用顺序是否还有约束。

#### 15.2 验证

- 编译通过
- 现有 UT/ST 通过

---

### Step 16：切换 func_handle_indices_ 使用 Om2Document

**目标**：让 kernel launch 代码使用 Om2Document 的 func_handle_indices。

#### 16.1 操作

修改 `ProcessLoadTask` 中构造 `TaskDistributionContext` 时：
```cpp
TaskDistributionContext task_dist_ctx = {
    ..., om2_doc_.kernel_registry.func_handle_indices, ...};  // 替换 func_handle_indices_
```

注意：`TaskDistributionContext.func_handle_indices` 当前是非 const 引用。需要改为 const 引用，或者在过渡期创建一个局部可变副本。

#### 16.2 验证

- 编译通过
- 现有 UT/ST 通过
- **尝试调换 `GenerateKernelRegSource` 和 `GenerateLoadAndRunSource` 的顺序**：如果成功，说明跨文件依赖解除

---

## Phase C：引入 TaskHandler 并切换 Render

### Step 17：引入 `TaskCodeHandler` 接口

**目标**：保留按 `ModelTaskType` 注册的扩展点，但将现有 `TaskCodeHandler` 演进为 `TaskCodeHandler`，拆分出：

- `ParseOpIndex(...)`
- `Contribute(...)`
- `RenderDistribution(...)`
- `RenderDistHelper(...)`

#### 17.1 操作

新增统一接口（名称可调整，但职责固定）：

```cpp
class TaskCodeHandler {
 public:
  virtual ~TaskCodeHandler() = default;

  virtual int64_t ParseOpIndex(const domi::TaskDef &task_def) const = 0;

  virtual Status Contribute(const Om2TaskContributeContext &ctx) = 0;

  virtual Status RenderDistribution(const Om2TaskRenderContext &ctx) = 0;

  virtual Status RenderDistHelper(const Om2TaskHelperRenderContext &ctx) = 0;
};
```

要求：

- 现有 `TaskCodeHandlerFactory` 逐步演进为 `TaskCodeHandlerFactory`
- 现有 `TaskCodeHandler` 类可以先作为兼容层保留，但后续新逻辑统一收敛到 handler 接口
- `ParseOpIndex(...)` 保持兼容，避免打破当前 `task_def` 协议解析方式
- `Contribute(...)` 负责业务处理和 semantic 构建，不直接生成 AST
- `RenderDistribution(...)` 承接当前 `RenderDistribution` 的 codegen 职责
- `RenderDistHelper(...)` 承接当前 `RenderDistHelper` 的 codegen 职责

#### 17.2 验证

- 编译通过
- 现有 UT/ST 通过
- old path 仍可工作，保证接口演进不破坏已完成 Step

---

### Step 18：切换 KernelTaskHandler::RenderDistribution 到 Semantic 地址输入

**目标**：让 kernel task 的 `RenderDistribution(...)` 从 `AddrSemantic` 获取地址信息，替代 `Om2ModelUtils::Gen*AddrCode`。

#### 18.1 操作

在 kernel handler 的 `RenderDistribution(...)` 中：

- 从 `KernelTaskContribution.semantic.input_addrs / output_addrs / workspace_addrs` 读取地址语义
- 新增 `AddrSemantic -> AddrGenInfo/AST` 的转换 helper
- AICore / AICPU 两条路径都只消费 semantic，不再做图查询

#### 18.2 验证

- 编译通过
- 现有 UT/ST 通过
- **生成代码 diff 为空**

---

### Step 19：切换 KernelTaskHandler::RenderDistribution 到 Semantic launch / args

**目标**：让 kernel task 的 `RenderDistribution(...)` 中的 launch 参数、args_table_index、ordered_arg_values 全部从 semantic 获取。

#### 19.1 操作

在 kernel handler 的 `RenderDistribution(...)` 中：

- launch 参数直接读取 `kernel_sem->launch`
- `func_handle_index` 直接读取 `kernel_sem->launch.func_handle_index`
- `args_table_index` 直接读取 `kernel_sem->args_table_entry->table_index`
- `GenArgsByArgsFormat` 的旧 9-case switch 改为遍历 `kernel_sem->ordered_arg_values`

#### 19.2 验证

- 编译通过
- 现有 UT/ST 通过
- 生成代码 diff 为空

#### 19.3 开发记录（2026-04-04）

- `KernelTaskCodeHandler::RenderDistribution` 与 `RenderDistributionForAicpu` 已切换为直接消费 `KernelTaskContribution.semantic.launch` 和 `args_table_entry->table_index`
- `KernelTaskCodeHandler::GenArgsCode` 不再走旧 `GenArgsByArgsFormat` 的 9-case render 路径，改为遍历 `ordered_arg_values` 生成 AST
- `AddrSemantic -> AddrGenInfo` render 补齐了 `kPlaceholder`、`kCustomValue`、`kShapeInfoBuffer`
- `kLevel1DescPtr` 由于动态 shape 场景的 offset 依赖“后续 block 起点”，本 step 在 render 阶段按 `ordered_arg_values` 中的 dynamic block 重新计算指针偏移，保持生成代码与旧实现一致
- 为兼容 Step 21 前的旧 `ArgsManager` 消费路径，本 step 使用 `args_table_entry->model_io_host_offsets + ordered_arg_values[*].compile_state_io_addr_offset` 回填 legacy `args_info.io_addr_offset_map`，旧 render accumulation 已不再作为来源
- 新增定向单测：
  - `RenderDistribution_UsesSemanticLaunchAndArgs_Aicore_Ok`
  - `RenderDistribution_UsesSemanticLaunchAndArgs_Aicpu_Ok`
- 本 step 验证命令：
  - `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter='*RenderDistribution_UsesSemanticLaunchAndArgs_Aicore_Ok:*RenderDistribution_UsesSemanticLaunchAndArgs_Aicpu_Ok:*GenerateLoadAndRunSource_Ok:*GenerateLoadAndRunSourceForAicpu_Ok:*GenerateLoadAndRunSourceForDynamicIo_Ok' --gtest_color=no`

---

### Step 20：将 Om2ModelUtils 收敛为 `Contribute(...)` 辅助接口

**目标**：让 `Om2ModelUtils` 的旧地址解析接口转为服务 `Contribute(...)` 的纯语义 helper，为最终移除 AST 风格接口做准备。

#### 20.1 操作

在 `Om2ModelUtils` 中新增并行纯语义接口：

```cpp
static Status ResolveInputAddrs(const TaskContributeContext &context,
                                std::vector<AddrSemantic> &input_addrs);
static Status ResolveOutputAddrs(const TaskContributeContext &context,
                                 std::vector<AddrSemantic> &output_addrs,
                                 bool has_optional_addr);
static Status ResolveWorkspaceAddrs(const TaskContributeContext &context,
                                    std::vector<AddrSemantic> &workspace_addrs);
```

要求：

- 不生成 AST nodes
- 只填充 `AddrSemantic`
- 旧 `GetOrCreateInputVarName` 改为纯数据版本，供 `Contribute(...)` 使用
- 旧 AST 风格接口暂时保留，供未切换路径使用

#### 20.2 验证

- 编译通过
- 在 handler 的 `Contribute(...)` 中调用新接口，assert 结果与旧接口的 var_name / mem_type 一致

#### 20.3 开发记录（2026-04-04）

- `Om2ModelUtils` 新增了 `ResolveInputAddrs/ResolveOutputAddrs/ResolveWorkspaceAddrs` 三个纯语义接口，作为 `Contribute(...)` 的首选入口；现有 `Build*AddrSemantics` 保留为兼容包装，避免提前影响后续 step 的清理节奏
- 将输入地址的符号名传播逻辑提炼为纯数据 helper `ResolveInputVarName(...)`：它只负责读取/更新 `op_id_to_input_edges.output_var_names` 并返回 `symbol_hint + is_reused_from_upstream`，不再夹带 AST 生成副作用
- 旧 `GetOrCreateInputVarName(...)` 仍保留给 legacy AST 路径使用，但内部已退化为对 `ResolveInputVarName(...)` 的包装，仅在“首次声明”时补 `GET_ADDR(...)` 节点
- `KernelTaskCodeHandler::Contribute(...)` 已切换为调用 `Resolve*` 接口，语义提取路径对 `Om2ModelUtils` 的依赖收敛为纯数据 helper
- UT 侧新增了更严格的地址语义对比 helper，把 kernel task 的 `input_addrs/output_addrs/workspace_addrs` 与 legacy `Gen*AddrCode` 路径逐字段比对，不再只验证零散字段

验证：

- `cmake --build /home/lenovo/code/ge/cmake-build-gcov --target ut_libge_common_utest -j4`
- `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter='*BuildTaskSemantics_KernelAddrSemantic_Aicore_Ok:*BuildTaskSemantics_KernelAddrSemantic_ReusedUpstreamVar_Ok:*BuildTaskSemantics_KernelAddrSemantic_AicoreIrRange_Ok' --gtest_color=no`
- `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter='*GenerateLoadAndRunSource_Ok:*GenerateLoadAndRunSourceForAicpu_Ok:*GenerateLoadAndRunSourceForDynamicIo_Ok' --gtest_color=no`

---

## Phase D：切换简单 task 和 args table

### Step 21：切换 GenArgsTableImpl 使用 Om2Document

**目标**：让 `GenArgsTableImpl` 从 `ArgsTableSemantic` 读取数据。

#### 21.1 操作

修改 `GenArgsTableImpl`（program_generator.cc:866-885）：

- 将 `args_info_.host_args_len` → `om2_doc_.args_table.total_host_args_len`
- 将 `EmitArgsTableMappings(args_info_, ...)` 改为接受 `ArgsTableSemantic` + `ModelIoSemantic`
- `data_nodes_` / `netoutput_nodes_` 的信息改为从 `om2_doc_.model_io` 获取

#### 21.2 验证

- 编译通过
- 现有 UT/ST 通过
- 生成代码 diff 为空

#### 21.3 开发记录（2026-04-04）

- `ProgramGenerator::GenArgsTableImpl` 已切换为从 `om2_doc_.args_table.total_host_args_len` 读取 `args_size_`，不再依赖 legacy `args_info_.host_args_len`
- `EmitArgsTableMappings(...)` 已改为直接消费 `ArgsTableSemantic + ModelIoSemantic`
  - `args_info_` 由 `args_table.entries[*].host_offset/args_size` 生成
  - `iow_args_addrs_` 由 `model_io.sorted_io_addr_offsets` 驱动顺序，并通过 `args_table.entries[*].model_io_host_offsets` 反向构建 host-arg 映射
- 这一步没有删除 `args_info_ / data_nodes_ / netoutput_nodes_` 等旧状态，只是把 `GenArgsTableImpl` 的读源切到 `Om2Document`；旧状态清理继续留在后续 step
- 现有 `ProgramGeneratorUt` golden 保持不变，说明 `ArgsManager` 生成代码未发生可见变化

验证：

- `cmake --build /home/lenovo/code/ge/cmake-build-gcov --target ut_libge_common_utest -j4`
- `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter='*GenerateLoadAndRunSource_Ok:*GenerateLoadAndRunSourceForAicpu_Ok:*GenerateLoadAndRunSourceForDynamicIo_Ok' --gtest_color=no`

---

### Step 22：切换 simple task handler 的 `RenderDistribution(...)` 使用 Om2Document

**目标**：让 FusionStart/End、EndGraph 对应 handler 的 `RenderDistribution(...)` 直接从 handler 自身保存的 `header_` 读取 `stream_id`，helper 函数名使用 generator 固定模板常量。

**注意 family 级 helper 实现不在此步改动**：这类实现按 task family（而非 task 实例）生成一次公共函数，不持有 per-task 语义上下文，继续保持原有固定样板即可。

#### 22.1 操作

修改 simple task handler 的 `RenderDistribution(...)`（或在兼容期内修改 `FusionStartTaskCodeHandler` 对应的过渡实现）：

```cpp
Status FusionStartTaskHandler::RenderDistribution(const Om2TaskRenderContext &ctx) {
  ctx.nodes.push_back(RAW_CODE_STMT(ctx.ast_ctx,
    "  OM2_CHK_STATUS(" + GetDistributeFuncName() +
    "(stream_list_[" + std::to_string(GetTaskHeader().stream_id) + "]));"));
  return SUCCESS;
}
```

类似地为 `FusionEnd` 和 `EndGraph` handler 实现对应的 `RenderDistribution(...)`。

family 级 helper 实现生成 **不做修改**：它生成的是 per-family 固定样板，不依赖 per-task semantic。

#### 22.2 验证

- 编译通过
- 现有 UT/ST 通过

#### 22.3 开发记录

- `FusionStartTaskCodeHandler::RenderDistribution`、`FusionEndTaskCodeHandler::RenderDistribution`
  和 `EndGraphTaskCodeHandler::RenderDistribution` 已切到直接消费 handler 自身的 `header_`，
  不再依赖 `task_def.stream_id()`；helper 函数名改由 generator 固定模板常量提供。
- family 级 helper 生成未改动，保持只负责固定样板代码。
- 新增 `RenderDistribution_UsesSemanticSimpleTaskContribs_Ok`，通过在 UT 中污染 legacy
  `task_def.stream_id()` 并覆写 handler `header_`，验证 simple task render 确实只看 handler 内部 header，不看 legacy context。
- 实现本 step 时同时暴露了 `Step 21` 中 `EmitArgsTableMappings` 的顺序回归：
  使用 `unordered_multimap::equal_range` 直接发码会导致同一 `io_addr_offset` 下的 host arg 偏移顺序不稳定。
  已在发码前对同 key 的 `host_offset` 做升序排序，保持生成结果与现有 golden 一致。
- 额外为 `ArgsTableEntrySemantic` 补充 `model_io_compile_state_offsets`，用于在 `ProgramGenerator`
  中稳定重建 `compile_state_io_addr_offset -> host_arg_offset` 的映射关系，避免仅凭
  `model_io_host_offsets` 丢失 key 信息。
- 验证命令：
  - `cmake --build /home/lenovo/code/ge/cmake-build-gcov --target ut_libge_common_utest -j4`
  - `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter='*RenderDistribution_UsesSemanticSimpleTaskContribs_Ok:*GenerateLoadAndRunSource_Ok:*GenerateLoadAndRunSourceForAicpu_Ok:*GenerateLoadAndRunSourceForDynamicIo_Ok' --gtest_color=no`

---

## Phase E：清理

### Step 23：清理旧状态（有检查表）

**目标**：移除 `ProgramGenerator` 中不再需要的成员变量和旧接口。

**前置检查**：在执行删除前，确认以下消费点切换检查表全部通过：

| 旧状态 | 消费点 | 是否已切换 |
|--------|--------|-----------|
| `runtime_param_.kernel_bin_num` | L1102, L1158, L1187, L1199 | Step 12 ✓ |
| `func_handle_indices_` | ProcessLoadTask → TaskDistributionContext | Step 16 ✓ |
| `model_io_offsets_` | ProcessLoadTask → TaskDistributionContext | Step 15 ✓ |
| `args_info_` | GenArgsTableImpl, EmitArgsTableMappings | Step 21 ✓ |
| `aicpu_task_num_` | L1247, L1434 | Step 13 ✓ |
| `data_nodes_` / `netoutput_nodes_` | EmitArgsTableMappings | Step 21 ✓ |
| `weight_offset_to_varname` | ProcessLoadTask → TaskDistributionContext | Step 14 ✓ |
| `GenConstInputs` 方法 | ProcessLoadTask | Step 14 ✓ |

#### 23.1 操作

1. 移除 `model_io_offsets_`（已被 `om2_doc_.model_io.io_offsets` 替代）
2. 移除 `func_handle_indices_`（已被 `om2_doc_.kernel_registry.func_handle_indices` 替代）
3. 移除 `data_nodes_` / `netoutput_nodes_`（已被 `om2_doc_.model_io.entries` 替代）
4. 移除 `GenConstInputs` 方法
5. 移除 `args_info_`（已被 `om2_doc_.args_table` 替代）
6. 移除 `aicpu_task_num_`（已被 `om2_doc_.aicpu_task_count` 替代）
7. 如果 `runtime_param_` 的所有消费点均已切换到 `om2_doc_.runtime`，也可移除 `runtime_param_`

#### 23.2 验证

- 编译通过
- 现有 UT/ST 通过

#### 23.3 开发记录（2026-04-04）

- `ProgramGenerator` 已移除以下成员级 legacy 状态：
  - `runtime_param_`
  - `func_handle_indices_`
  - `args_info_`
  - `aicpu_task_num_`
  - `model_io_offsets_`
  - `data_nodes_ / netoutput_nodes_`
- 相关消费点已改为以下方式：
  - `GenInitResourcesImpl` / `GenReleaseResourcesImpl` 直接消费 `om2_doc_.runtime`
  - `GenRegisterKernelsImpl` 在函数内使用局部 `func_handle_indices` 做 legacy 对照，不再把该状态挂在 `ProgramGenerator` 成员上
  - `GenLoadImpl` 为 `TaskDistributionContext` 局部构造兼容期 `runtime_param / args_info / aicpu_task_num`
  - `GenRunImpl` 改为使用局部 `model_io_offsets` 做一致性校验
- 同步删除了 `InitRuntimeParams()` 和未再使用的 `SortModeIoAddrOffsets(...)`，避免旧状态继续在 `ProgramGenerator` 内跨阶段存活。
- 本 step 没有触碰 `TaskDistributionContext`、`AddrGenInfo`、`Om2ModelUtils::GenInputAddrCode/GenOutputAddrCode/GenWorkspaceAddrsCode`；
  这些仍属于 `Step 24` 的清理范围。
- 验证命令：
  - `cmake --build /home/lenovo/code/ge/cmake-build-gcov --target ut_libge_common_utest -j4`
  - `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter='*GenerateResourcesSource_Ok:*GenerateLoadAndRunSource_Ok:*GenerateLoadAndRunSourceForAicpu_Ok:*GenerateLoadAndRunSourceForDynamicIo_Ok:*RenderDistribution_UsesSemanticSimpleTaskContribs_Ok' --gtest_color=no`

---

### Step 24：移除 Om2ModelUtils 旧接口和 AddrGenInfo 的 AST 字段

**目标**：最终清理。

#### 24.1 操作

1. 移除 `GenInputAddrCode` / `GenOutputAddrCode` / `GenWorkspaceAddrsCode`
2. 移除公共 `AddrGenInfo`，不再把地址 render 中间态暴露在 `om2_codegen_types.h`
3. 将 AST `nodes` 收敛为 render 阶段私有类型；语义阶段统一使用 `AddrSemantic`
4. 移除 `om2_model_utils.cc` 和 `om2_codegen_types.h` 中不再需要的 AST 相关 include
5. 如果旧 `TaskCodeHandler` 兼容层已不再需要（所有路径均已切到 `TaskCodeHandler::Contribute/RenderDistribution/RenderDistHelper`），可移除兼容层并简化 `TaskDistributionContext`

#### 24.2 验证

- 编译通过
- 现有 UT/ST 通过

#### 24.3 开发记录（2026-04-04）

- 根据结构收敛需要，已提前删除 `*TaskContribution` / `StubTaskContribution` 这一层包装：
  - `TaskCodeHandler` 基类统一持有 `TaskSemanticHeader header_`
  - `KernelTaskCodeHandler` 仅额外持有 `KernelTaskSemantic semantic_`
  - simple task / stub task 不再定义专门的 contribution/semantic 壳结构
- `FusionStart/FusionEnd/EndGraph` 的 helper 函数名和 runtime API 名已从 semantic 字段收敛为
  generator 固定模板常量，不再作为“从 task 提取出的语义”保存。
- `Om2DocumentBuilder::AggregateArgsTable` 已切到直接消费 `KernelTaskCodeHandler::GetTaskSemantic()`
  聚合 `args_table_entry`。
- `Om2ModelUtils` 中旧的 AST 生成接口已删除，只保留 semantic 构建接口：
  - `GenInputAddrCode(...)`
  - `GenOutputAddrCode(...)`
  - `GenWorkspaceAddrsCode(...)`
  已全部移除
- `TaskDistributionContext` 已继续收敛，删除兼容期 `runtime_param` 槽位；
  `ProgramGenerator::GenLoadImpl(...)` 不再局部构造 `Om2RuntimeParam`
- `AddrGenInfo` 已从公共头删除；
  render 阶段仅在 `KernelTaskCodeHandler` 内部保留私有 `RenderedAddrInfo`，用于承接
  `AddrSemantic -> AST nodes` 的最终落地
- 相关 UT 已同步改造：
  - simple/stub task render 改为通过测试子类定向改写内部 `header_.stream_id`，
    断言 render 只消费 handler 内部语义状态，不再暴露 `GetTaskHeader()`
  - kernel task 改为断言 `GetTaskSemantic()`
  - legacy helper `BuildLegacyKernelLaunchAndArgsInfo(...)` 已补最小 `TaskSemanticContributeContext`，
    以适配 `GenArgsCode()` 现在对内部 `semantic_` 的依赖
  - AICPU legacy helper 已对齐新的 `GenArgsCode()` 副作用口径，统一从 `args_info` / `args_addr_nodes_`
    取 `host_offset` 和 `ordered_arg_symbols`
  - 依赖旧 `Om2ModelUtils::*AddrCode` 的 legacy 对照 helper 与 3 个地址语义 UT 已一并移除，
    后续由 `BuildTaskSemantics_KernelLaunchAndArgs_*` 和 `RenderDistribution_UsesSemantic*` 看护
- 验证命令：
  - `cmake --build /home/lenovo/code/ge/cmake-build-gcov --target ut_libge_common_utest -j4`
  - `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter='*BuildTaskSemantics_SimpleTasksAndStub_Ok:*BuildTaskSemantics_AicpuTaskCount_Ok:*BuildTaskSemantics_UsesGeneratorContribute_Ok:*BuildTaskSemantics_KernelLaunchAndArgs_AicoreFormat_Ok:*BuildTaskSemantics_KernelLaunchAndArgs_DynamicIo_Ok:*BuildTaskSemantics_KernelLaunchAndArgs_Aicpu_Ok:*RenderDistribution_UsesSemanticLaunchAndArgs_Aicore_Ok:*RenderDistribution_UsesSemanticLaunchAndArgs_Aicpu_Ok:*RenderDistribution_UsesSemanticSimpleTaskContribs_Ok:*GenerateLoadAndRunSource_Ok:*GenerateLoadAndRunSourceForAicpu_Ok:*GenerateLoadAndRunSourceForDynamicIo_Ok' --gtest_color=no`

#### Step 24 后续清理记录（2026-04-05）

- `Om2TaskHandler` 与 `TaskCodeGenerator` 已合并为单一 `TaskCodeHandler` 基类，
  删除中间转发层和 `GenTaskDistributionCode/GenDistributionImplCode` 旧接口名。
- `TaskCodeGeneratorFactory / TaskCodeGeneratorPtr / REGISTER_TASK_CODE_GENERATOR`
  已统一收敛为 `TaskCodeHandlerFactory / TaskCodeHandlerPtr / REGISTER_TASK_CODE_HANDLER`。
- `task_code_generator/` 目录和相关文件名已统一改为 `task_code_handler/`；
  各具体 handler 类型同步从 `*TaskCodeGenerator` 改为 `*TaskCodeHandler`。
- `GetTaskHeader()` 已删除，不再把 `TaskSemanticHeader` 作为公共可读状态暴露给外部。
- `FusionStart / FusionEnd / EndGraph` 中无意义的
  `GetDistributeFuncName()/GetRuntimeApiName()` 已删除，render 直接内联固定模板常量。
- `ProgramGenerator` 已直接调用 `TaskCodeHandler::RenderDistribution/RenderDistHelper`，
  不再保留 `Om2TaskRenderContext / Om2TaskHelperRenderContext` 包装层。
- 本轮验证命令：
  - `cmake --build /home/lenovo/code/ge/cmake-build-gcov --target ut_libge_common_utest -j4`
  - `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter='Om2CodegenUt.*:Om2DocumentBuilderUt.*:ProgramGeneratorUt.*' --gtest_color=no`
  - `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/st/testcase/graph_engine_test --gtest_filter='Om2St.*' --gtest_color=no`
- 本轮验证结果：
  - `Om2CodegenUt.*:Om2DocumentBuilderUt.*:ProgramGeneratorUt.*` 共 `27/27` 通过
  - `Om2St.*` 共 `4/4` 通过

#### Step 24 后续死代码清理（2026-04-05）

- 删除 `Om2DocumentBuilder` 中未被使用的 `IsAicpuKernelTask(...)` 本地 helper。
- 删除 `KernelTaskCodeHandler` 中已失活的旧 render 链：
  - `GenArgsByArgsFormat(...)`
  - `GenInputOutputAddrByInstanceIndex(...)`
  - `GenInputOutputAddr(...)`
  - `GenWorkspaceAddr(...)`
  - `AppendPlaceholder(...)`
  - `GenCustomValue(...)`
  - `AssembleShapeInfoAddrs(...)`
  - `BuildAddrGenInfosFromSemantics(...)`
- 删除 `Om2ModelUtils` 中已失活的 wrapper/私有 helper 声明与定义：
  - `BuildInputAddrSemantics(...)`
  - `BuildOutputAddrSemantics(...)`
  - `BuildWorkspaceAddrSemantics(...)`
  - `BuildSingleWorkspaceAddrSemantic(...)`
  - `ValidateWorkspaceMemTypeParams(...)`
- 删除 `Om2CodegenUtils` 中未被使用的：
  - `RequireArgsTable(...)`
  - `IsSuppoprtAddrRefreshable(...)`

---

## 整体验证清单

| 检查项 | 方法 |
|--------|------|
| 编译通过 | `bash build.sh --ge_compiler` 每步验证 |
| 现有 UT 通过 | 执行对应 UT |
| 生成代码一致性 | 对比改造前后对同一 model 的 codegen 输出 diff |
| Golden Output 一致性 UT | 对同一 fake model，将 `kernel_reg/resources/args_manager/load_and_run/interface/makefile` 全部 emit 成字符串，与迁移前基线完全一致 |
| Semantic UT | 新增 `Om2DocumentBuilder` 白盒测试，断言 `runtime/model_io/const_inputs/kernel_registry/tasks/args_table/aicpu_ext_info` 等字段 |
| ST 黑盒看护 | 保留 `.om2` 包文件集合校验，并补关键文件内容 token 校验 |
| Semantic 数据正确性 | 各 Step 中的 assert 检查 |
| 跨文件依赖解除 | 尝试调换 Generate* 函数调用顺序，编译通过且输出一致 |
| Ready-to-render 验证 | 确认 Renderer 代码中无业务逻辑（无 AttrUtils、TensorUtils 调用） |

---

## 附录 A：各 Step 与分支覆盖的对应关系

每个 Step 需要覆盖的代码分支，详见 `semantic_data_structure_design.md` 第 9 节的完整分支覆盖分析。以下是各 Step 需要关注的关键分支：

| Step | 需覆盖的分支 | 设计文档参考 |
|------|-------------|-------------|
| Step 3 | `InitRuntimeParams` 6 个 attr 读取 | §8.2 RuntimeResourceSemantic |
| Step 4 | `CollectRunMemcpyCode` 的 Data/NetOutput 两个分支；`SortModeIoAddrOffsets` 的排序逻辑 | §8.3 ModelIoSemantic |
| Step 5 | `GenConstInputs` 的 const/非 const 判断 + 去重逻辑 | §8.6 ConstInputEntry |
| Step 6 | `GenBinRegisterCode` 的 AICore/AICPU/不支持 3 个分支 | §9.1 GenBinRegisterCode |
| Step 7 | FusionStart/End/EndGraph 各 1 个分支；stub task 用 StubTaskContribution | §8.7-8.8, §8.10 |
| Step 8 | `BuildSingleInputAddrNode` 6 个子分支；`GenOutputAddrCode` 4 个子分支；`BuildSingleWorkspaceAddrNode` 3 个子分支 | §9.6 |
| Step 9 | `GenArgsByArgsFormat` 9 个 case；`AssembleLaunchKernelConfig` 5 个子分支；`AssembleShapeInfoAddrs` 的三段展开；`GetExtraArgsSize` 3 个分支 | §9.3, §9.5, §9.10, §9.12 |
| Step 10 | `ParseExtInfo` 8 种 info type；`CheckTaskSupport` 4 个检查 | §9.7, §9.8 |
| Step 11 | `ArgsTableSemantic` 聚合逻辑（基于 max(offset+size)） | §8.5 |
| Step 12 | `kernel_bin_num` 的 3 个消费点切换 | §8.2 |
| Step 13 | `aicpu_task_num_` 的 2 个消费点切换 | §8.1 |
| Step 18-19 | `RenderDistribution` 的 AICore/AICPU 两条路径 | §9.4 |
| Step 21 | `EmitArgsTableMappings` 的排序和映射逻辑 | §8.5 |

## 附录 E：测试迁移与看护方案

### E.1 总体原则

重构后测试不应继续绑定 `ProgramGenerator` 的内部结构，而应绑定：

1. `Om2DocumentBuilder` 产出的语义数据
2. 最终 codegen 产物字符串
3. `.om2` 包的黑盒产物

其中最关键的正确性要求是：

**对同一输入模型，迁移前后的最终生成字符串必须完全一致。**

### E.2 Golden Output 一致性 UT

建议将现有 `tests/ge/ut/ge/common/program_generator_unittest.cc` 重新定义为“黄金输出一致性测试”。

做法：

1. 继续复用现有 fake model 构造输入：
   - AICore
   - AICore + workspace / ArgsFormat 变体
   - AICPU
   - dynamic io
2. 对每个输入模型生成完整 `Program`
3. 将以下文件 emit 成字符串：
   - `kKernelRegistryFile`
   - `kResourcesFile`
   - `kArgsManagerFile`
   - `kLoadAndRunFile`
   - `kInterfaceHeaderFile`
   - `kCMakeListsFile`
4. 与迁移前 expected string 或 golden files 做完整比对

推荐统一 helper：

```cpp
Status BuildProgramAndEmitAll(const GeModelPtr &model,
                              std::map<GeneratedFileIndex, std::string> &outputs);
```

约束：

- 迁移前 helper 内部调用当前 `ProgramGenerator`
- 迁移后 helper 可切到新的 semantic renderer 入口
- 测试层不感知内部实现变化

### E.3 Semantic UT

建议新增 `tests/ge/ut/ge/common/om2_document_builder_unittest.cc`，使用与现有 UT 相同的 fake model 输入，直接断言：

- `runtime.kernel_bin_num / stream_num / event_num / label_num`
- `model_io.io_offsets / sorted_io_addr_offsets / input_count / output_count`
- `const_inputs`
- `kernel_registry.func_handle_indices`
- `task_generators[task_index]` 持有的 contribution 类型
- `KernelTaskSemantic.input_addrs / output_addrs / workspace_addrs`
- `ordered_arg_values`
- `args_table.entries / total_host_args_len`
- `aicpu_task_count / aicpu_ext_info`

这层测试用于证明 semantic 抽取逻辑本身正确。

### E.4 ST 看护

现有 `tests/ge/st/testcase/test_om2.cc` 继续保留，作为黑盒打包看护。

建议在当前“文件集合存在性”校验之外，增加少量关键内容检查：

- 读取包内 `g1_interface.h`
- 读取包内 `g1_load_and_run.cpp`
- 读取包内 `g1_args_manager.cpp`

断言关键 token / 关键调用路径存在，以增强黑盒回归能力。

### E.5 各阶段的最低测试要求

| 阶段 | 最低要求 |
|------|---------|
| Phase 0 | 固定 golden baseline；旧 UT/ST 全部通过 |
| Phase A | 新增/补充 Semantic UT；旧 UT/ST 不回退 |
| Phase B | 关键 fake model 的 golden output 无 diff |
| Phase C | AICore/AICPU/dynamic io 三类模型的 golden output 无 diff |
| Phase D | simple task 和 args table 的 golden output 无 diff；ST 通过 |
| Phase E | 全量 golden output UT + Semantic UT + ST 全部通过 |

### E.6 建议的测试文件与职责

后续 agent 在落地测试时，建议直接按下列文件职责执行，不再重新设计测试分层：

| 文件 | 动作 | 职责 |
|---|---|---|
| `tests/ge/ut/ge/common/program_generator_unittest.cc` | 保留并改造 | 统一 codegen 入口的 golden output 一致性测试 |
| `tests/ge/ut/ge/common/om2_document_builder_unittest.cc` | 新增 | `Om2DocumentBuilder` 的语义白盒 UT |
| `tests/ge/st/testcase/test_om2.cc` | 保留并增强 | `.om2` 黑盒产物看护 |

### E.7 `program_generator_unittest.cc` 的落地方式

此文件不应再被视为“测 `ProgramGenerator` 内部结构”的 UT，而应改造成：

**对同一 fake model，最终生成的 6 个文件字符串与迁移前基线完全一致。**

建议新增/抽象 helper：

```cpp
Status BuildFullProgram(const GeModelPtr &model, Program &program);
void EmitAllProgramFiles(const Program &program,
                         std::map<GeneratedFileIndex, std::string> &outputs);
```

推荐 case：

- `GoldenOutput_AicoreStatic_Ok`
- `GoldenOutput_AicoreIR_Ok`
- `GoldenOutput_Aicpu_Ok`
- `GoldenOutput_DynamicIo_Ok`
- `GoldenOutput_Makefile_Ok`
- `GoldenOutput_Resources_Ok`
- `GoldenOutput_InterfaceHeader_Ok`

每个 case 的执行步骤：

1. 使用现有 fake model helper 构造输入
2. 调 `BuildFullProgram(...)` 生成完整 `Program`
3. 调 `EmitAllProgramFiles(...)` 获取 6 个文件字符串
4. 与迁移前 baseline 做**完整字符串相等**断言

建议固定输出文件集合：

- `kKernelRegistryFile`
- `kResourcesFile`
- `kArgsManagerFile`
- `kLoadAndRunFile`
- `kInterfaceHeaderFile`
- `kCMakeListsFile`

现有 7 个 case 的承接关系必须明确如下：

| 现有 case | 迁移后承接 |
|---|---|
| `GenerateMakefile_Ok` | `GoldenOutput_Makefile_Ok` |
| `GenerateResourcesSource_Ok` | `GoldenOutput_Resources_Ok` |
| `GenerateInterfaceHeader_Ok` | `GoldenOutput_InterfaceHeader_Ok` |
| `GenerateLoadAndRunSource_Ok` | `GoldenOutput_AicoreStatic_Ok` |
| `GenerateLoadAndRunSource2_Ok` | `GoldenOutput_AicoreIR_Ok` |
| `GenerateLoadAndRunSourceForAicpu_Ok` | `GoldenOutput_Aicpu_Ok` |
| `GenerateLoadAndRunSourceForDynamicIo_Ok` | `GoldenOutput_DynamicIo_Ok` |

说明：

- `GenerateLoadAndRunSource2_Ok` 对应的 AICore IR inputs/outputs 变体不得被其他 case 隐式吸收
- `Makefile / Resources / InterfaceHeader` 在迁移期间应继续保留为逐文件 case，用于快速定位回归来源

### E.8 baseline 的存放策略

baseline 允许两种存放方式：

1. 内嵌 expected string
2. golden files

若文件较长（尤其 `load_and_run` / `args_manager`），更推荐使用 golden files。

建议目录：

`tests/ge/ut/data/om2_codegen_golden/`

建议布局：

```text
tests/ge/ut/data/om2_codegen_golden/
  aicore_static/
    kernel_reg.golden
    resources.golden
    args_manager.golden
    load_and_run.golden
    interface.golden
    makefile.golden
  aicore_ir/
    ...
  aicpu/
    ...
  dynamic_io/
    ...
```

约束：

- 必须在 **Phase 0 / Step 0** 固定 baseline
- 迁移后若 golden diff，默认按回归处理；只有在确认需求变化时才允许更新 baseline

### E.9 `om2_document_builder_unittest.cc` 的落地方式

建议新增文件：

`tests/ge/ut/ge/common/om2_document_builder_unittest.cc`

推荐 case：

- `BuildRuntimeSemantic_Aicore_Ok`
- `BuildModelIoSemantic_Aicore_Ok`
- `BuildConstInputs_Ok`
- `BuildKernelRegistry_Aicore_Ok`
- `BuildKernelRegistry_Aicpu_Ok`
- `BuildKernelTaskSemantic_Aicore_Ok`
- `BuildKernelTaskSemantic_Aicpu_Ok`
- `BuildKernelTaskSemantic_DynamicIo_Ok`
- `AggregateArgsTable_Aicore_Ok`
- `AggregateArgsTable_Aicpu_Ok`
- `BuildStubTaskContribution_Ok`

每个 case 的断言应直接落在 `Om2Document` 上，不通过字符串间接验证。

落地时机要求：

- 不允许等到 Phase A 全部完成后再一次性补齐这组 UT
- 必须“每完成一个 `Build*` 函数，就同步补对应的 Semantic UT”
- 示例：
  - Step 3 完成后：补 `BuildRuntimeSemantic_Aicore_Ok`
  - Step 4 完成后：补 `BuildModelIoSemantic_Aicore_Ok`
  - Step 6 完成后：补 `BuildKernelRegistry_*`
  - Step 11 完成后：补 `AggregateArgsTable_*`

### E.10 `test_om2.cc` 的落地方式

保持现有黑盒流程不变，继续校验：

- `.om2` 文件成功生成
- zip 包内文件集合正确

同时建议增加以下关键内容断言：

| 场景 | 文件 | 断言关键 token |
|---|---|---|
| AICore | `g1_kernel_reg.cpp` | `RegisterAicoreKernel` |
| AICore | `g1_load_and_run.cpp` | `KernelTaskDistribute` |
| AICPU | `g1_load_and_run.cpp` | `AicpuKernelTaskDistribute` |
| AICPU | `g1_load_and_run.cpp` | `AssembleAicpuExtInfo` |
| Dynamic IO | `g1_args_manager.cpp` | `GetDevArgAddr` |
| Dynamic IO | `g1_load_and_run.cpp` | `FlattenHostArgs` |

### E.11 各阶段需要补齐的测试动作

| 阶段 | 必做测试动作 |
|---|---|
| Phase 0 / Pre-flight | 固定 golden baseline；完成 `BuildFullProgram / EmitAllProgramFiles` helper；建立现有 7 个 case 的迁移映射 |
| Phase A | 每完成一个 `Build*` 函数，同步新增对应 Semantic UT；并持续用 Phase 0 的 baseline 做回归 |
| Phase B | 使用已固定的 baseline 持续回归，不在此阶段才开始固定 baseline |
| Phase C | 每完成一类 handler 的 `RenderDistribution(...)` / `RenderDistHelper(...)` 切换，至少跑 AICore/AICPU/dynamic io/AICoreIR 四个 golden case，确保字符串无 diff |
| Phase D | simple task 与 args table 切换后，补跑全部 golden case，并增强 `test_om2.cc` 黑盒断言 |
| Phase E | 清理旧状态前，要求 golden output UT + Semantic UT + ST 三层全部通过 |

## 附录 B：Step 8 的地址变量名预计算详细算法

Step 8 是最复杂的一步，核心是用预计算替代 `GetOrCreateInputVarName` 的跨 task 写依赖。以下是详细算法：

```
输入：op_id_to_input_edges（由 BuildOpInputEdges 构建）
      所有 kernel task 的 op_desc（按 task 处理顺序）

处理：
for each kernel_task in task_order:
    op_desc = task 对应的 op_desc
    current_op_id = op_desc->GetId()
    current_edges = op_id_to_input_edges[current_op_id]

    // 第一步：为所有 output 分配变量名（如果尚未由上游 task 设置）
    for i in 0..outputs_size:
        if current_edges.output_var_names[i] is empty:
            // 名字会在消费端（下游 task 的 input）被按需分配
            pass  // 延迟到消费端

    // 第二步：处理所有非 const input
    non_const_idx = 0
    for i in 0..all_inputs_size:
        if tensor_desc[i] is null: continue
        if v_is_input_const[i]:
            // const input → 引用 const_inputs 中的变量
            offset = TensorUtils::GetDataOffset(tensor_desc)
            addr.kind = kConstTensor
            addr.symbol_hint = const_inputs[offset].var_name
            addr.is_reused_from_upstream = true  // 变量已在 Load 开头声明
        else:
            src_op_id = current_edges.input_op_ids[i]
            src_anchor_idx = current_edges.input_anchor_indices[i]
            src_edges = op_id_to_input_edges[src_op_id]

            if src_edges.output_var_names[src_anchor_idx] is not empty:
                // 上游已有变量名 → 复用
                addr.symbol_hint = src_edges.output_var_names[src_anchor_idx]
                addr.is_reused_from_upstream = true
            else:
                // 新建变量名
                addr.symbol_hint = "op{op_index}_input{non_const_idx}"
                addr.is_reused_from_upstream = false
                src_edges.output_var_names[src_anchor_idx] = addr.symbol_hint

            addr.kind = kInputInstance
            addr.mem_offset = input_offsets[non_const_idx]
            // 判断 model IO
            if addr.mem_offset in model_io.io_offsets:
                addr.memory_app = kModelIo
                addr.compile_state_io_addr_offset = addr.mem_offset
            else:
                addr.memory_app = kFix
            non_const_idx++

    // 第三步：处理所有 output
    for i in 0..outputs_size:
        output_ptr_name = "op{op_index}_output{i}"
        if IsMemorySizeCalcTypeAlwaysEmpty(tensor_desc[i]):
            if has_optional_addr:
                addr.kind = kOptionalEmpty
                addr.symbol_hint = output_ptr_name
                current_edges.output_var_names[i] = output_ptr_name
            continue
        addr.kind = kOutputInstance
        addr.symbol_hint = output_ptr_name
        addr.mem_offset = v_output_offset[i]
        current_edges.output_var_names[i] = output_ptr_name

    // 第四步：处理 workspace
    for i in 0..workspace_count:
        addr.kind = kWorkspace
        addr.symbol_hint = "op{op_index}_ws{i}"
        addr.mem_offset = v_workspace_offset[i]
```

## 附录 C：AICPU 路径的 ordered_arg_values 构建

AICPU 路径与 AICore 不同，不使用 ArgsFormat，而是简单地将 input_addrs + output_addrs 拼接：

```
// 当前代码（GenArgsCode L295-300）：
GE_ASSERT_SUCCESS(Om2ModelUtils::GenInputAddrCode(context, input_addr_nodes_));
GE_ASSERT_SUCCESS(Om2ModelUtils::GenOutputAddrCode(context, output_addr_nodes_, true));
args_addr_nodes_.resize(input_addr_nodes_.size() + output_addr_nodes_.size());
args_addr_nodes_.insert(..., input_addr_nodes_...);
args_addr_nodes_.insert(..., output_addr_nodes_...);

// Semantic 等价：
kernel_sem.ordered_arg_values.clear();
for (auto &addr : kernel_sem.input_addrs)
    kernel_sem.ordered_arg_values.push_back(addr);
for (auto &addr : kernel_sem.output_addrs)
    kernel_sem.ordered_arg_values.push_back(addr);
```

AICPU 的 codegen 路径与 AICore 的主要区别：
1. 不调用 `FlattenHostArgs` 后直接 `KernelTaskDistribute`
2. 而是先 `FlattenHostArgs → io_addr` vector，然后 `AssembleAicpuArgs` + `AicpuKernelTaskDistribute`
3. args_size 来自 `task_def.kernel().args().size()`，不从 ArgsFormat 计算
4. host_args_len 照常累加（L326）

Renderer 需要根据 `KernelTaskSemantic.task_type/kernel_type` 派生当前走 AICore 路径还是 AICPU 路径。

## 附录 D：消费点切换检查表

在 Phase E 清理旧状态前，必须逐项确认以下所有消费点已切换完毕：

| 旧状态变量 | 消费点（文件:行号） | 切换到 | 切换 Step |
|---|---|---|---|
| `runtime_param_.kernel_bin_num` | program_generator.cc:1102 (GenInterfaceHeaderOm2ModelClass) | `om2_doc_.runtime.kernel_bin_num` | Step 12 |
| `runtime_param_.kernel_bin_num` | program_generator.cc:1158-1161 (GenOm2ModelConstructor) | `om2_doc_.runtime.kernel_bin_num` | Step 12 |
| `runtime_param_.kernel_bin_num` | program_generator.cc:1187-1204 (GenInitResourcesImpl) | `om2_doc_.runtime.kernel_bin_num` | Step 12 |
| `func_handle_indices_` | program_generator.cc:1283 (ProcessLoadTask → TaskDistributionContext) | `om2_doc_.kernel_registry.func_handle_indices` | Step 16 |
| `model_io_offsets_` | program_generator.cc:1285 (ProcessLoadTask → TaskDistributionContext) | `om2_doc_.model_io.io_offsets` | Step 15 |
| `aicpu_task_num_` | program_generator.cc:1247 (GenLoadImpl → dev_ext_info_mem_ptrs_.resize) | `om2_doc_.aicpu_task_count` | Step 13 |
| `aicpu_task_num_` | program_generator.cc:1434 (GenerateLoadAndRunSource → GenAicpuArgsCommon 条件) | `om2_doc_.aicpu_task_count` | Step 13 |
| `args_info_` | program_generator.cc:866-885 (GenArgsTableImpl) | `om2_doc_.args_table` | Step 21 |
| `data_nodes_` / `netoutput_nodes_` | program_generator.cc:877 (EmitArgsTableMappings) | `om2_doc_.model_io` | Step 21 |
| `weight_offset_to_varname` (跨 task) | program_generator.cc:1276 (GenConstInputs) | `om2_doc_.const_inputs` | Step 14 |
| `Om2ModelUtils::GenInputAddrCode` | kernel_task_code_handler.cc:290,296 | `kernel_sem->input_addrs` | Step 18 |
| `Om2ModelUtils::GenOutputAddrCode` | kernel_task_code_handler.cc:291,297 | `kernel_sem->output_addrs` | Step 18 |
| `Om2ModelUtils::GenWorkspaceAddrsCode` | kernel_task_code_handler.cc:289 | `kernel_sem->workspace_addrs` | Step 18 |
| `AppendIoAddrNodes` (写 io_addr_offset_map) | kernel_task_code_handler.cc:914-924 | `ArgsTableEntrySemantic.model_io_host_offsets` | Step 19 |
| `AssembleLaunchKernelConfig` | kernel_task_code_handler.cc:170,135 | `kernel_sem->launch` | Step 19 |
| `args_table_index_` | kernel_task_code_handler.cc:174,187 | `kernel_sem->args_table_entry->table_index` | Step 19 |

## Phase E Cleanup：移除 ProgramGenerator 对 `op_id_to_input_edges` 的旧依赖（2026-04-05）

本轮清理的边界是：不改 builder 现有的 semantic 构建逻辑，只移除 render/load 阶段已经不再使用的 legacy edge state。

变更点：

- 删除 `ProgramGenerator` 本地 `BuildOpInputEdges(...)` helper。
- `GenLoadImpl(...)` 不再构造局部 `op_id_to_input_edges`，`LoadTaskParams` 同步删掉该字段。
- `TaskDistributionContext` 删除 `op_id_to_input_edges`，render 上下文只保留真正仍在使用的只读语义输入。
- `om2_document_builder_unittest.cc` 中所有 `TaskDistributionContext` 构造点同步收口，继续验证 render 只消费 handler 自持 semantic。

边界说明：

- `Om2DocumentBuilder` 内部 `op_id_to_input_edges_` 仍然保留，用于 builder 阶段的输入变量名传播和 `AddrSemantic.symbol_hint / is_reused_from_upstream` 预计算。
- 本轮不改 `TaskSemanticContributeContext`，也不提前重写 builder 内部的拓扑辅助结构。

验证：

- `cmake --build /home/lenovo/code/ge/cmake-build-gcov --target ut_libge_common_utest -j4`
- `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter='*BuildTaskSemantics_KernelLaunchAndArgs_AicoreFormat_Ok:*BuildTaskSemantics_KernelLaunchAndArgs_DynamicIo_Ok:*BuildTaskSemantics_KernelLaunchAndArgs_Aicpu_Ok:*RenderDistribution_UsesSemanticLaunchAndArgs_Aicore_Ok:*RenderDistribution_UsesSemanticLaunchAndArgs_Aicpu_Ok:*RenderDistribution_UsesSemanticSimpleTaskContribs_Ok:*GenerateLoadAndRunSource_Ok:*GenerateLoadAndRunSourceForAicpu_Ok:*GenerateLoadAndRunSourceForDynamicIo_Ok' --gtest_color=no`

结果：

- 编译通过
- 以上 9 个聚焦 UT 全部通过

## Phase E Cleanup：解耦 `Om2DocumentBuilder` 与 `ProgramGenerator`（2026-04-05）

本轮目标是把 semantic 构建职责完全从 `ProgramGenerator` 提出，改成由 `Om2Codegen` 直接编排 `TaskCodeHandlerFactory -> Om2DocumentBuilder -> ProgramGenerator`。

变更点：

- `ProgramGenerator::Init(...)` 改为接收现成的 `GeModel + task_code_handlers + Om2Document`，只负责保存只读语义输入并做图数据准备。
- 删除 `ProgramGenerator` 内部的 `CreateTaskCodeHandlers()`，同时去掉它对 `Om2DocumentBuilder` 的直接依赖。
- `Om2Codegen::Om2CodegenAndCompile(...)` 新增 orchestration：
  1. 创建 task handlers
  2. 调用 `Om2DocumentBuilder::Build(...)`
  3. 将 handlers 和 semantic doc 注入 `ProgramGenerator`
- `program_generator_unittest.cc` 同步切到同样的初始化链路，避免 UT 继续走旧入口。

边界说明：

- 本轮只调整 orchestration 和 ownership，不改 builder 的语义提取逻辑，也不改 render 行为。
- `TaskCodeHandlerFactory` 仍然作为 handler 创建入口保留，只是调用方从 `ProgramGenerator` 上移到了 `Om2Codegen` / UT helper。

验证：

- `cmake --build /home/lenovo/code/ge/cmake-build-gcov --target ut_libge_common_utest -j4`
- `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter='ProgramGeneratorUt.*:Om2DocumentBuilderUt.*' --gtest_color=no`
- `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter='Om2CodegenUt.*:Om2DocumentBuilderUt.*:ProgramGeneratorUt.*' --gtest_color=no`
- `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/st/testcase/graph_engine_test --gtest_filter='Om2St.*' --gtest_color=no`

补充收口（2026-04-05）：

- 将 `om2_codegen.cc` 匿名命名空间里的 `CreateTaskCodeHandlers(...)` 收入 `Om2CodegenUtils`，统一作为 OM2 handler 创建入口。
- `program_generator_unittest.cc` 同步改为复用 `Om2CodegenUtils::CreateTaskCodeHandlers(...)`，避免生产路径和 UT helper 再次分叉。

继续收口（2026-04-05）：

- 将 `CreateTaskCodeHandlers(...)` 从 `Om2CodegenUtils` 迁入 `Om2DocumentBuilder`，改为 `Om2DocumentBuilder::CreateTaskCodeHandlers(...)` 静态接口。
- `om2_codegen.cc` 和 `program_generator_unittest.cc` 均改为直接调用 builder 的静态创建入口。
- 这样 handler 创建与 semantic 构建统一挂在 builder 侧，`om2_codegen_utils` 继续只保留通用 codegen 小工具职责。

## Phase E Cleanup：`KernelTaskSemantic` 收敛为源字段（2026-04-05）

本轮边界是：只清理 `KernelTaskSemantic` 里冗余的派生状态，不改 `LaunchCallSemantic` 等 render-ready 字段的表达方式，也不扩散到 `ProgramGenerator` 更大范围接口调整。

变更点：

- 删除 `KernelTaskSemantic.is_all_kernel` 和 `KernelTaskSemantic.is_aicpu`。
- `KernelTaskSemantic` 改为直接保存 `task_type` 和 `kernel_type`，其中 `kernel_type` 使用 `ccKernelType`。
- `KernelTaskCodeHandler::Contribute(...)` 中的 soft-sync、separately-clean、blocking-aicpu、AICPU task index、地址解析分支、launch/args 分支，统一改为从 `task_type + kernel_type` 派生判断。
- `om2_document_builder_unittest.cc` 新增字段约束测试，并把原先对 `is_aicpu` 的断言改成对 `task_type/kernel_type` 以及 `IsAICoreKernel(...)` 的断言。

边界说明：

- 本轮仅删除 `KernelTaskSemantic` 顶层派生状态；launch 侧是否保留派生字段可在后续继续收口。
- 本轮不改 `KernelTaskCodeHandler::BuildLaunchSemantic(...)` 的输出形状，只改它内部的判断依据。

验证：

- `cmake --build /home/lenovo/code/ge/cmake-build-gcov --target ut_libge_common_utest -j4`
- `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter='Om2DocumentBuilderUt.BuildTaskSemantics_KernelTask_UsesTaskTypeAndKernelType_Ok:Om2DocumentBuilderUt.BuildTaskSemantics_SimpleTasksAndStub_Ok:Om2DocumentBuilderUt.BuildTaskSemantics_AicpuTaskCount_Ok:Om2DocumentBuilderUt.BuildTaskSemantics_KernelLaunchAndArgs_AicoreFormat_Ok:Om2DocumentBuilderUt.BuildTaskSemantics_KernelLaunchAndArgs_Aicpu_Ok' --gtest_color=no`

结果：

- 编译通过
- 以上 5 个聚焦 UT 全部通过

## Phase E Cleanup：把 stream flag 预计算前移到 runtime semantic（2026-04-06）

本轮边界是：只把 `ProgramGenerator::EmitInitStreamCode()` 里按 stream 现场拼装的 `flag_value` 前移到 document build 阶段；不改变生成代码文本，不改其他 runtime 资源语义。

变更点：

- 在 `RuntimeResourceSemantic` 上新增 `stream_flag_values`，按 stream 下标保存最终要生成的 flag 表达式。
- `Om2DocumentBuilder::BuildRuntimeResource()` 在构建 document 时直接回填 `stream_flag_values`：
  - 默认值为 `ACL_STREAM_PERSISTENT`
- `ProgramGenerator::EmitInitStreamCode()` 不再现场计算 `flag_value`，而是直接消费 `runtime.stream_flag_values`。
- `om2_document_builder_unittest.cc` 增加 runtime semantic 断言，确认 stream flag 已进入 `doc.runtime`。

边界说明：

- 本轮没有新增 task handler 侧状态，这个信息属于 model 级 runtime 资源语义，继续放在 `RuntimeResourceSemantic`。
- 本轮没有改 `GenerateResourcesSource_Ok` 的生成结果；render 输出仍然保持 `uint32_t stream0_flag = ACL_STREAM_PERSISTENT;` 这类文本。

验证：

- `cmake --build /home/lenovo/code/ge/cmake-build-gcov --target ut_libge_common_utest -j4`
- `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter='Om2DocumentBuilderUt.BuildRuntimeSemantic_Aicore_Ok:Om2DocumentBuilderUt.BuildRuntimeSemantic_WithNotifyEventLabel_Ok:ProgramGeneratorUt.GenerateResourcesSource_Ok:ProgramGeneratorUt.GenerateLoadAndRunSource_Ok' --gtest_color=no`

结果：

- 以上 4 个聚焦 UT 全部通过

## Phase E Cleanup：修正 `KernelTaskCodeHandler::RenderDistribution` 的 AICore 分支判定（2026-04-06）

本轮边界是：只修正 `KernelTaskCodeHandler::RenderDistribution(...)` 中 AICore/AICPU 分支的判定条件，不扩散到 `BuildLaunchSemantic(...)`、builder 行为或 render 产物结构。

变更点：

- 新增 `IsAllKernelTask(...)` / `IsAicoreTask(...)` / `IsAicpuTask(...)` 局部 helper，统一基于 `KernelTaskSemantic.task_type + kernel_type` 做派生判断。
- `RenderDistribution(...)` 的 AICore 分支由原来的“非 AICPU 即 AICore”改为：
  - `Om2CodegenUtils::IsAllKernel(task_type) || Om2CodegenUtils::IsAICoreKernel(kernel_type)`
- AICPU 分支继续只接受 `kernel_type == ccKernelType::AI_CPU`。
- `CheckTaskSupport()` 调用前移到 `Contribute()`，让不支持的 kernel task 在 semantic 构建阶段就失败，而不是拖到 `RenderDistribution()` 才暴露。
- 顺手删除 `RenderDistribution(...)` / `RenderDistributionForAicpu(...)` 里只做 `semantic_` 转手访问的冗余局部别名，直接使用 `semantic_`。
- 这样可以避免把“非 AI_CPU 但也不是 AICore”的组合误落到 AICore render 路径，同时保持 all-kernel task 仍按 AICore 逻辑处理。

边界说明：

- 本轮没有保留实验性的非法/混合 task faker UT，因为现有 runtime stub 在 `kernel_name` / func-handle key 建模上与真实 all-kernel 路径不完全对齐，继续扩大测试桩只会让本步边界失焦。
- 本轮验证仍然落在现有稳定的 AICore/AICPU render 回归集上，保证这次判定修正不引入现有行为回归。

验证：

- `cmake --build /home/lenovo/code/ge/cmake-build-gcov --target ut_libge_common_utest -j4`
- `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter='Om2DocumentBuilderUt.RenderDistribution_UsesSemanticLaunchAndArgs_Aicore_Ok:Om2DocumentBuilderUt.RenderDistribution_UsesSemanticLaunchAndArgs_Aicpu_Ok:Om2DocumentBuilderUt.BuildTaskSemantics_KernelLaunchAndArgs_AicoreFormat_Ok:Om2DocumentBuilderUt.BuildTaskSemantics_KernelLaunchAndArgs_Aicpu_Ok' --gtest_color=no`

结果：

- 编译通过
- 以上 4 个聚焦 UT 全部通过

## Phase E Cleanup：把 level1 desc 目标偏移前移为语义结果（2026-04-06）

本轮边界是：只重构 `KernelTaskCodeHandler` 里 level1 desc 指针的偏移计算时机，让 render 阶段只消费语义结果；不改 args buffer 布局，不改 `ordered_arg_values` 顺序，不改 AICPU 路径。

变更点：

- 在 `AddrSemantic` 上新增 `level1_target_offset`，仅用于 `AddrValueKind::kLevel1DescPtr`。
- AICore 路径在 `BuildOrderedArgValuesForAicore()` 完成 `AppendOrderedArgsByFormat(...)` 和
  `AppendShapeInfoOrderedArgs(...)` 后，立即回填每个 level1 desc 指针对应的目标偏移。
- 原先 `BuildLevel1DescOffsets()` 返回临时 offset 数组的模式，改成直接回填 `ordered_arg_values` 中的
  `level1_target_offset`。
- `GenArgsCode()` 删除 `if (ordered_arg.kind == AddrValueKind::kLevel1DescPtr)` 特判，统一对所有
  `ordered_arg` 调 `BuildAddrGenInfoFromSemantic(...)`。
- `BuildAddrGenInfoFromSemantic(...)` 的 `kLevel1DescPtr` 分支改为直接消费 `level1_target_offset`。
- 顺手删除只给旧 level1 渲染路径服务的 `host_args_offset_` 状态。
- `om2_document_builder_unittest.cc` 在 dynamic-io 场景新增断言，确认 level1 desc 的目标偏移已经在语义阶段回填。

边界说明：

- 本轮没有改变 level1 desc 指针最终指向的 shape-info 数据布局，只是把“从布局反推指针值”的时机从
  render 前移到了 semantic 构建阶段。
- 本轮也没有引入新的 document 字段或 handler 并行缓存，继续沿用 `AddrSemantic` 承载 kind-specific
  数据的做法。

验证：

- `cmake --build /home/lenovo/code/ge/cmake-build-gcov --target ut_libge_common_utest -j4`
- `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter='Om2DocumentBuilderUt.BuildTaskSemantics_KernelLaunchAndArgs_DynamicIo_Ok:Om2DocumentBuilderUt.BuildTaskSemantics_KernelLaunchAndArgs_AicoreFormat_Ok:Om2DocumentBuilderUt.BuildTaskSemantics_KernelLaunchAndArgs_Aicpu_Ok:Om2DocumentBuilderUt.RenderDistribution_UsesSemanticLaunchAndArgs_Aicore_Ok:Om2DocumentBuilderUt.RenderDistribution_UsesSemanticLaunchAndArgs_Aicpu_Ok' --gtest_color=no`

结果：

- 编译通过
- 以上 5 个聚焦 UT 全部通过

## Phase E Cleanup：删除 `KernelTaskCodeHandler` 旧 launch helper 与无效入参（2026-04-06）

本轮边界是：只清理 `KernelTaskCodeHandler` 内已经退出生产路径的旧 helper，以及函数签名里只剩 `(void)` 消音的无效入参；不改 render 产物形状，不做更大范围 helper 重写。

变更点：

- 删除旧的 `Om2LaunchKernelConfig` / `Om2LaunchKernelParam` 结构和 `KernelTaskCodeHandler::AssembleLaunchKernelConfig(...)`。
- `om2_document_builder_unittest.cc` 中原先依赖旧 launch helper 的 legacy 对照逻辑，改为在测试侧按旧口径直接从 `task_def/op_desc` 组装 launch 期望值。
- 收掉以下无效入参：
  - `AppendOrderedArgValue(..., arg_byte_size)`
  - `RenderDistributionForAicpu(..., kernel_name)`
  - `AssembleAicpuArgsCode(TaskDistributionContext &context, ...)`
  - `InitAicpuTaskExtInfo(..., const domi::TaskDef &task_def, ...)`
  - `AppendIoAddrNodes(TaskDistributionContext &context, ...)`
  - `UpdateShapeAndType(const GeShape &, const DataType, ...)` 中未使用的 `data_type`
- `om2_document_builder_unittest.cc` 新增约束，确认 `KernelTaskCodeHandler` 不再暴露旧 launch assembler 接口。

边界说明：

- 本轮没有移除 `GenKernelTaskDistributeCode(...)`、`BuildLevel1DescOffsets(...)`、`BuildMaterializedOutputIndices(...)`、`ParseExtTopicType(...)` 等仍在实际调用链上的 helper。
- 本轮也没有顺手重写 `BuildAicpuArgsSemantic(...)` 等局部逻辑，只处理了签名层面的无效入参。

验证：

- `cmake --build /home/lenovo/code/ge/cmake-build-gcov --target ut_libge_common_utest -j4`
- `/home/lenovo/code/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter='Om2DocumentBuilderUt.BuildTaskSemantics_KernelTask_UsesTaskTypeAndKernelType_Ok:Om2DocumentBuilderUt.BuildTaskSemantics_KernelLaunchAndArgs_AicoreFormat_Ok:Om2DocumentBuilderUt.BuildTaskSemantics_KernelLaunchAndArgs_Aicpu_Ok:Om2DocumentBuilderUt.RenderDistribution_UsesSemanticLaunchAndArgs_Aicore_Ok:Om2DocumentBuilderUt.RenderDistribution_UsesSemanticLaunchAndArgs_Aicpu_Ok' --gtest_color=no`

结果：

- 编译通过
- 以上 5 个聚焦 UT 全部通过
