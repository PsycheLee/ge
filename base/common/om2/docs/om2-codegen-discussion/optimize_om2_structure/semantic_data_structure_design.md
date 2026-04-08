# OM2 Codegen 解耦设计：Semantic 数据结构

## 1. 背景

当前 `base/common/om2/codegen` 已完成从“边读模型边拼代码”到“先提取语义、再基于语义渲染”的主体重构，但实现形态与早期设计稿已经有明显差异。本文件的目标不再是描述理想方案，而是**准确记录当前实现已经落地的 semantic 数据结构、职责分层和剩余边界**，作为后续继续收口的基线。

当前实现的核心目标是：

1. 业务逻辑先在 builder / handler 的 contribute 阶段提取成 semantic
2. codegen 阶段尽量只消费 semantic，不再临时做图查询和大块业务判断
3. 跨文件共享的 mutable 状态尽可能前移成 `Om2Document` 或 handler 内部的只读语义结果

## 2. 当前实现的总体形态

当前 `om2/codegen` 的主流程分成两层：

1. **语义提取层**
   - `Om2DocumentBuilder` 负责模型级文档语义：`model_name`、`runtime`、`model_io`、`kernel_registry`、`args_table`、`const_inputs`、`aicpu_task_count`
   - `TaskCodeHandler` 体系负责 task family 语义：`ParseOpIndex(...)`、`Contribute(...)`
   - `KernelTaskCodeHandler` 内部维护 `TaskSemanticHeader + KernelTaskSemantic`
   - simple task / stub task 只保留基类 `TaskSemanticHeader`

2. **代码渲染层**
   - `ProgramGenerator` 同时消费 `const Om2Document &` 和 `task_code_handler_list_`
   - 文档负责模型级资源和全局表
   - handler 负责 task-specific distribute/helper 渲染

这意味着当前实现**还不是**“ProgramGenerator 只依赖 `Om2Document`”，而是：

```cpp
Status ProgramGenerator::Init(const std::vector<TaskCodeHandlerPtr> &task_code_handlers,
                              const Om2Document &om2_doc);
```

也就是说，`Om2Document` 已经承载了大部分模型级共享语义，但 task family 的渲染入口仍然保留在 handler 上。

## 3. 顶层文档模型

当前实际数据结构定义见 `om2_model_semantic.h`：

```cpp
struct Om2Document {
  std::string model_name;
  RuntimeResourceSemantic runtime;
  ModelIoSemantic model_io;
  KernelRegistrySemantic kernel_registry;
  ArgsTableSemantic args_table;
  std::vector<ConstInputEntry> const_inputs;
  uint32_t aicpu_task_count{0U};
};
```

字段说明：

| 字段 | 说明 |
|------|------|
| `model_name` | 模型名，供文件命名、类名和符号名生成使用 |
| `runtime` | 模型级运行时资源语义 |
| `model_io` | 模型输入输出与运行时 update-host-args 映射 |
| `kernel_registry` | kernel binary 注册列表和 `func_handle` 索引表 |
| `args_table` | 全局 args table 语义以及 model-io refresh 分组 |
| `const_inputs` | 去重后的常量输入列表 |
| `aicpu_task_count` | AICPU task 总数 |

`Om2Document` 当前**不包含 per-task 列表**。task-specific semantic 仍由各自 handler 内部持有。

## 4. 核心语义结构

### 4.1 RuntimeResourceSemantic

```cpp
struct RuntimeResourceSemantic {
  uint64_t total_mem_size{0U};
  uint64_t total_weight_size{0U};
  uint32_t stream_num{0U};
  uint32_t notify_num{0U};
  uint32_t event_num{0U};
  uint32_t label_num{0U};
  uint32_t kernel_bin_num{0U};
  std::vector<std::string> stream_flag_values;
};
```

当前实现里：

- `stream_flag_values` 已经是**预计算后的 ready-to-render 结果**
- `ProgramGenerator::EmitInitStreamCode()` 不再现场拼 `flag_value`
- builder 默认填 `ACL_STREAM_PERSISTENT`

这说明 stream flag 也已经前移成 runtime semantic 的一部分。

### 4.2 ModelIoSemantic

```cpp
struct ModelIoEntry {
  uint32_t index{0U};
  int64_t memory_offset{0};
  uint32_t update_host_args_index{0U};
  bool is_input{true};
};

struct ModelIoSemantic {
  std::vector<ModelIoEntry> entries;
  std::set<int64_t> io_offsets;
  std::vector<uint64_t> sorted_io_addr_offsets;
  uint32_t input_count{0U};
  uint32_t output_count{0U};
};
```

说明：

- 字段名当前是 `index`，不是早期草案中的 `external_index`
- `entries` 既驱动 `Run/RunAsync` 中 `args_table_.UpdateHostArgs(...)` 的生成，也为 args table 的 model-io 刷新分组提供基础偏移语义

### 4.3 KernelRegistrySemantic

```cpp
enum class KernelBinaryKind : int32_t {
  kAicore,
  kAicpu,
  kCustAicpu,
};

struct KernelBinaryRecord {
  KernelBinaryKind kind{KernelBinaryKind::kAicore};
  std::string kernel_name;
  std::string file_name;
  std::string op_type;
  std::string so_name;
  std::string op_kernel_lib;
  std::string magic;
  uint32_t func_handle_index{0U};
};

struct KernelRegistrySemantic {
  std::vector<KernelBinaryRecord> binaries;
  std::unordered_map<std::string, uint32_t> func_handle_indices;
};
```

说明：

- `magic` 当前实现是 `std::string`，不是整数
- `func_handle_indices` 已经替代旧的跨文件 mutable 状态
- `ProgramGenerator` 通过 `kernel_registry` 生成 kernel register 代码，task handler 在 `Contribute(...)` 阶段通过 `func_handle_indices` 反查 launch 所需索引

### 4.4 地址与 launch 语义

```cpp
struct LaunchConfigSemantic {
  uint8_t schedule_mode{0U};
  uint32_t local_memory_size{0U};
  std::string engine_type{"ACL_RT_ENGINE_TYPE_AIC"};
  uint32_t block_dim_offset{0U};
  bool is_block_task_prefetch{false};
  bool is_data_dump{false};
  uint16_t time_out{0U};
};

struct LaunchCallSemantic {
  uint32_t block_dim{0U};
  uint32_t stream_id{0U};
  LaunchConfigSemantic config;
  uint32_t func_handle_index{0U};
};

enum class AddrValueKind : int32_t {
  kInputInstance,
  kOutputInstance,
  kWorkspace,
  kConstTensor,
  kCustomValue,
  kPlaceholder,
  kLevel1DescPtr,
  kShapeInfoBuffer,
  kOptionalEmpty,
};

enum class MemoryAppType : int32_t {
  kFix,
  kFeatureMap,
  kModelIo,
};

struct AddrSemantic {
  AddrValueKind kind{AddrValueKind::kInputInstance};
  MemoryAppType memory_app{MemoryAppType::kFix};
  std::string symbol_hint;
  int64_t mem_offset{0};
  uint64_t byte_size{0U};
  uint64_t custom_value{0U};
  int64_t compile_state_io_addr_offset{0};
  bool is_reused_from_upstream{false};
  std::optional<std::vector<int64_t>> shape_info;
  std::optional<uint64_t> level1_target_offset;
};
```

说明：

- `symbol_hint` 和 `is_reused_from_upstream` 是当前地址去重/复用策略的核心
- `level1_target_offset` 是当前实现中新增的 kind-specific 语义，用于 `kLevel1DescPtr`
- `kLevel1DescPtr` 的目标偏移已经不在 render 阶段临时扫描计算，而是在 AICore semantic 构建完成后直接回填

### 4.5 ArgsTableSemantic

```cpp
struct ArgsTableEntrySemantic {
  uint64_t table_index{0U};
  uint64_t args_size{0U};
  uint64_t host_offset{0U};
};

struct IoAddrRefreshGroupSemantic {
  uint64_t compile_state_io_addr_offset{0U};
  std::vector<uint64_t> host_offsets;
};

struct ArgsTableSemantic {
  std::vector<ArgsTableEntrySemantic> entries;
  uint64_t total_host_args_len{0UL};
  std::vector<IoAddrRefreshGroupSemantic> io_addr_refresh_groups;
};
```

说明：

- 当前实现里 `ArgsTableEntrySemantic` **没有** `model_io_host_offsets`
- model-io refresh 信息已经从 per-entry 的零散状态收敛为全局 `io_addr_refresh_groups`
- `Om2DocumentBuilder::AggregateArgsTable()` 通过 handler 暴露的 `GetArgsTableEntry()` 和 `GetIoAddrRefreshRecords()` 聚合出最终的 `ArgsTableSemantic`

### 4.6 KernelTaskSemantic

```cpp
struct AicpuArgsSemantic {
  std::vector<uint8_t> args_buffer;
  uint32_t args_size{0U};
};

struct AicpuExtInfoSemantic {
  size_t total_len{0UL};
  int32_t session_info_offset{-1};
  std::vector<uint8_t> serialized_bytes;
};

struct KernelTaskSemantic {
  ModelTaskType task_type{ModelTaskType::MODEL_TASK_KERNEL};
  ccKernelType kernel_type{ccKernelType::INVALID};
  LaunchCallSemantic launch;
  std::vector<AddrSemantic> input_addrs;
  std::vector<AddrSemantic> output_addrs;
  std::vector<AddrSemantic> workspace_addrs;
  std::vector<AddrSemantic> ordered_arg_values;
  std::optional<ArgsTableEntrySemantic> args_table_entry;
  uint64_t aicpu_task_index{0U};
  std::optional<AicpuArgsSemantic> aicpu_args;
  std::optional<AicpuExtInfoSemantic> aicpu_ext_info;
};
```

说明：

- `is_all_kernel` / 顶层 `is_aicpu` 已删除
- 当前统一使用 `task_type + kernel_type` 表示 kernel family 的源事实
- AICore / AICPU 判断由消费侧派生：
  - `Om2CodegenUtils::IsAllKernel(task_type)`
  - `Om2CodegenUtils::IsAICoreKernel(kernel_type)`
  - `kernel_type == ge::ccKernelType::AI_CPU`

## 5. Task handler 分层

### 5.1 基类接口

当前实现的基类接口如下：

```cpp
struct IoAddrRefreshRecord {
  uint64_t compile_state_io_addr_offset{0U};
  uint64_t host_offset{0U};
};

struct TaskSemanticContributeContext {
  ModelTaskType task_type;
  const domi::TaskDef &task_def;
  int64_t op_index{kInvalidOpIndex};
  OpDescPtr op_desc;
  const RuntimeResourceSemantic *runtime{nullptr};
  const ModelIoSemantic *model_io{nullptr};
  const std::unordered_map<std::string, uint32_t> *func_handle_indices{nullptr};
  const std::unordered_map<int64_t, std::string> *weight_offset_to_varname{nullptr};
  std::unordered_map<int64_t, OpInputEdges> *op_id_to_input_edges{nullptr};
  uint64_t *next_args_table_index{nullptr};
  uint64_t *next_host_args_offset{nullptr};
  uint32_t *aicpu_task_count{nullptr};
};

class TaskCodeHandler {
 public:
  virtual int64_t ParseOpIndex(const domi::TaskDef &task_def);
  virtual Status Contribute(const TaskSemanticContributeContext &context);
  virtual Status RenderDistribution(TaskDistributionContext &context) = 0;
  virtual Status RenderDistHelper(TaskDistributionImplContext &context) = 0;

  const ArgsTableEntrySemantic *GetArgsTableEntry() const;
  const std::vector<IoAddrRefreshRecord> &GetIoAddrRefreshRecords() const;

 protected:
  static void FillTaskSemanticHeader(const TaskSemanticContributeContext &context,
                                     TaskSemanticHeader &header);

  TaskSemanticHeader header_;
  const ArgsTableEntrySemantic *args_table_entry_{nullptr};
  std::vector<IoAddrRefreshRecord> io_addr_refresh_records_;
};
```

这里需要特别注意：

- 当前真实类型名是 `TaskSemanticContributeContext` / `TaskDistributionContext` / `TaskDistributionImplContext`
- 早期设计稿里的 `Om2TaskContributeContext` / `Om2TaskRenderContext` / `Om2TaskHelperRenderContext` 并未落地
- `runtime` 和 `model_io` 仍然保留在 contribute context 中，因为 `Om2ModelUtils` 还直接消费它们

### 5.2 handler 内部状态

当前实现遵循：

- 基类统一维护 `TaskSemanticHeader`
- `KernelTaskCodeHandler` 额外维护 `KernelTaskSemantic`
- simple task / control task 不额外引入空 semantic 结构，只消费 `header_` 和固定模板常量

这和“每个 task family 都塞进 `Om2Document.tasks`”的方向不同。当前模型是：

1. 模型级共享语义进 `Om2Document`
2. task-specific 语义保留在对应 handler 内
3. `ProgramGenerator` 在渲染 distribute/helper 时回调各 handler

## 6. 当前 builder / generator 协作关系

### 6.1 Om2DocumentBuilder

当前 builder 负责：

1. `CreateTaskCodeHandlers(...)`
2. `BuildOpDescLookup(...)`
3. `BuildOpInputEdges(...)`
4. `BuildModelInfo(...)`
5. `BuildRuntimeResource(...)`
6. `BuildModelIo(...)`
7. `BuildConstInputs(...)`
8. `BuildKernelRegistry(...)`
9. `BuildTaskSemantics(...)`
10. `AggregateArgsTable(...)`
11. `BuildIoAddrRefreshGroups(...)`

整体流程可以概括为：

```text
CreateTaskCodeHandlers
  -> BuildModelInfo
  -> BuildRuntimeResource
  -> BuildModelIo
  -> BuildConstInputs
  -> BuildKernelRegistry
  -> BuildTaskSemantics (dispatch handler.Contribute)
  -> AggregateArgsTable
```

### 6.2 ProgramGenerator

当前 `ProgramGenerator` 负责生成：

- `GenerateInterfaceHeader`
- `GenerateResourcesSource`
- `GenerateKernelRegSource`
- `GenerateArgsManagerSource`
- `GenerateLoadAndRunSource`
- `GenerateMakeFile`

其中：

- 模型级资源文件主要消费 `Om2Document`
- task distribute/helper 仍通过 `task_code_handler_list_` 调 handler 渲染
- 因此目前可以说“ProgramGenerator 已经从 `GeModel` 解耦”，但**还没有完全从 handler 解耦**

## 7. 关键实现要点

### 7.1 ordered_arg_values

`ordered_arg_values` 仍然是 kernel task 渲染的核心序列。当前实现已经做到：

1. contribute 阶段按 `ArgsFormat` 预先展开有序参数列表
2. renderer 遍历 `ordered_arg_values`
3. 对每个 `AddrSemantic` 调统一的地址渲染分支
4. `FlattenHostArgs(...)` / AICPU io_addr 组装只消费序列化后的语义结果

当前实现中最关键的收口点是：

- `kLevel1DescPtr` 已经通过 `level1_target_offset` 变成稳定语义
- `GenArgsCode()` 不再为它单独扫描和现算偏移

### 7.2 model-io refresh 聚合

旧实现里 model-io refresh 信息是边渲染边积累的隐式状态；当前实现已经前移成：

1. handler 在构建 args entry 时记录 `IoAddrRefreshRecord`
2. builder 在 `AggregateArgsTable()` 统一聚合
3. 最终在 `ArgsTableSemantic.io_addr_refresh_groups` 中按 compile-state offset 收口

这也是 `ArgsTableEntrySemantic` 不再携带 `model_io_host_offsets` 的原因。

### 7.3 stream flag 预计算

当前 stream 初始化相关的实现边界是：

1. `BuildRuntimeResource()` 直接回填 `runtime.stream_flag_values`
2. `EmitInitStreamCode()` 只消费 `runtime.stream_flag_values`

所以 stream flag 已经属于 runtime semantic，而不是 generator 临时拼出来的本地状态。

## 8. 旧状态到当前结构的映射

| 旧状态/旧结构 | 当前结构 | 说明 |
|---|---|---|
| `func_handle_indices_` | `KernelRegistrySemantic.func_handle_indices` | 跨文件 mutable 状态已前移 |
| `runtime_param_` | `RuntimeResourceSemantic` | 运行时资源已文档化 |
| `ArgsInfo` | `ArgsTableSemantic + handler entry/refresh records` | 全局 args 信息与 per-task entry 分离 |
| `weight_offset_to_varname` | `const_inputs + builder 内缓存` | 文档中只保留最终 const inputs |
| `model_io_offsets_` | `ModelIoSemantic.io_offsets` | 不再依赖渲染阶段收集 |
| `aicpu_task_num_` | `Om2Document.aicpu_task_count` | 前移成文档级计数 |
| `task_code_generator` | `task_code_handler` | 当前实现已整体重命名 |
| `KernelTaskSemantic.is_all_kernel` | `KernelTaskSemantic.task_type` | 派生状态已删除 |
| `KernelTaskSemantic.is_aicpu` | `KernelTaskSemantic.kernel_type` | 顶层派生状态已删除 |
| `ArgsTableEntrySemantic.model_io_host_offsets` | `ArgsTableSemantic.io_addr_refresh_groups` | 聚合方式已变化 |

## 9. 当前边界与未完全收口的地方

为避免把目标状态写成已完成状态，需要明确记录当前仍然存在的边界：

1. `ProgramGenerator` 仍然依赖 `task_code_handler_list_`
   - 已不再依赖 `GeModel`
   - 但 task-specific render 仍通过 handler 完成

2. `TaskSemanticContributeContext` 仍保留多项输入
   - `runtime`
   - `model_io`
   - `op_index`
   - builder 内部缓存引用

## 10. 总结

当前实现已经稳定形成以下结构：

- `Om2Document` 承载模型级共享语义
- `TaskCodeHandler` 承载 task family 私有语义与渲染入口
- builder 负责提取和聚合，generator 负责消费与渲染
- 大部分旧的跨文件 mutable 状态已经收敛到语义数据结构

因此，后续继续演进时，应以本文件描述的**当前实际结构**为准，而不是继续参考早期设计稿中的占位类型、旧字段或理想化接口名。
