# OM2 Codegen 重构设计

## 1. 背景

`base/common/om2/codegen` 当前承担了 OM2 运行时代码的生成工作，最终输出多个 `.h/.cpp` 文件并参与后续编译。

当前实现的主要入口为：

- [`base/common/om2/codegen/om2_codegen.cc`](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_codegen.cc)
- [`base/common/om2/codegen/program_generator.h`](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.h)
- [`base/common/om2/codegen/program_generator.cc`](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/program_generator.cc)
- [`base/common/om2/codegen/task_code_generator/task_code_generator.h`](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_generator/task_code_generator.h)

现状中，`ProgramGenerator` 同时负责：

1. 解析 `GeModel`、准备运行时语义信息。
2. 组织不同输出文件的整体结构。
3. 直接拼接大量静态代码和半静态代码。
4. 驱动各类 `TaskCodeGenerator` 生成任务相关代码片段。

这导致两个核心问题：

1. 同一份目标文件的生成逻辑分散在多个函数、多类乃至多个 task generator 中，修改一处语义往往需要同步修改多处字符串拼接逻辑。
2. 业务语义分析和代码文本生成耦合，缺少稳定的中间表示，导致代码难以理解、难以复用、难以验证。

本次重构的硬约束如下：

1. 最终生成产物与当前版本保持尽量一致，优先保证文本兼容性。
2. 最终输出改为直接生成文件文本并写出，不再依赖 AST/Emitter/`RAW_CODE_STMT`。
3. 内部架构允许重构，`ProgramGenerator` 不必保留为最终对外核心类。
4. 现有 UT，尤其是 `program_generator_unittest.cc` 一类结果看护测试，需要继续作为兼容性基线。

## 2. 目标与非目标

### 2.1 目标

1. 将“生成什么”与“如何生成成代码文本”解耦。
2. 让同一输出文件的静态骨架、动态 section、业务语义来源各自集中。
3. 减少对分散 `stringstream` 的依赖。
4. 允许参考自动融合中“静态代码片段收编”的做法，但不引入其重型注册体系。
5. 在不影响现有产物的前提下，降低未来扩展任务类型、输出文件和 helper 逻辑的成本。

### 2.2 非目标

1. 不再保留 AST/Emitter 作为 codegen 主路径。
2. 不引入通用模板引擎，不引入第三方依赖。
3. 不将所有动态代码都强行模板化。
4. 不重构 OM2 外围编译/编译产物加载流程。

## 3. 现状问题分解

### 3.1 文件生成逻辑跨层分散

同一输出文件的代码可能同时来自：

1. `ProgramGenerator::GenerateXxxSource`
2. `ProgramGenerator::GenXxxImpl`
3. `TaskCodeGenerator::GenTaskDistributionCode`
4. `TaskCodeGenerator::GenDistributionImplCode`
5. `om2_model_utils.cc`

这会导致：

1. 文件骨架与局部片段难以在一个地方完整阅读。
2. 某个语义字段一旦变化，需要追踪多条调用链。

### 3.2 静态代码和动态代码混写

当前大量逻辑形态如下：

```cpp
std::stringstream ss;
ss << "  auto dev_input" << index << " = ...;" << std::endl;
generated_sections.push_back(ss.str());
```

这种写法对纯动态代码尚可接受，但当静态骨架比例较高时，可读性会快速下降。

### 3.3 缺少稳定的中间模型

当前系统更多是在“边分析边输出代码”，缺少类似如下的稳定结构：

- 文件级模型
- kernel 注册模型
- args table 模型
- task 分发模型
- 公共静态片段依赖列表

因此无法自然做到：

1. 先业务分析，再统一渲染。
2. 独立验证“分析结果是否正确”。
3. 独立验证“渲染结果是否符合预期”。

## 4. 自动融合的可借鉴点与不可照搬点

### 4.1 可借鉴点

自动融合没有采用“外部模板文件 + 占位符替换”的主架构，但有一个很有价值的做法：**把稳定的静态代码片段单独收编成资产**。

例如：

- [`compiler/graph/optimize/autofuse/ascendc/api/pow.h`](/home/xiezhengkai/gitcode/ge/compiler/graph/optimize/autofuse/ascendc/api/pow.h)
- [`compiler/graph/optimize/autofuse/codegen/ascendc_api_registry.cpp`](/home/xiezhengkai/gitcode/ge/compiler/graph/optimize/autofuse/codegen/ascendc_api_registry.cpp)
- [`compiler/graph/optimize/autofuse/ascendc/api/CMakeLists.txt`](/home/xiezhengkai/gitcode/ge/compiler/graph/optimize/autofuse/ascendc/api/CMakeLists.txt)

这套机制会在构建期把 `pow.h` 一类静态头文件转成 raw string，然后在 codegen 阶段按需拼入最终生成产物。

对 OM2 的启发是：

1. 稳定、复杂、可复用的静态代码，应脱离业务逻辑字符串拼接。
2. 动态 codegen 不必重复拼出这些静态 helper 的实现，只负责决定是否引用和如何组装。

### 4.2 不可照搬点

自动融合的整体体系较重，包含：

1. per-op `AscIrCodegenImpl`
2. 注册表
3. capability 查询
4. 多阶段共用同一套 codegen 语义抽象

OM2 本次重构不需要引入：

1. 每个 task/op 一个注册式 codegen impl
2. 通用 registry
3. 面向多阶段复用的复杂能力体系

因此 OM2 只应借鉴其“静态代码资产化”，不应照搬其完整注册驱动设计。

## 5. 推荐方案

本次重构仅采用一套方案：**文档模型 + 文件级模板 + 静态片段资产 + fragment renderer + 文件写出层**。

方案核心是：

1. 业务分析先收口为中间模型，而不是边分析边拼代码。
2. 文件级模板只负责稳定骨架。
3. 稳定 helper 和公共代码块从业务逻辑中剥离为静态资产。
4. 复杂动态 section 由 fragment renderer 以 C++ 逻辑生成。
5. 最终统一生成文件文本并写出，不再经过 AST。

简化后架构如下：

1. `Analyzer / Builder` 负责业务语义整理，产出中间模型。
2. `AssetRepository` 负责提供文件模板和静态片段。
3. `FileRenderer` 负责基于模板和 fragment 生成文件文本。
4. `ProgramWriter` 负责将文本结果写入对应输出文件。

这一方案满足以下原则：

1. “生成什么” 与 “怎么渲染成代码” 明确分层。
2. 静态代码资产集中管理。
3. 动态复杂逻辑仍由 C++ 代码控制，而不是滥用模板。
4. 不引入自动融合那套重型注册体系。

## 6. 推荐方案的总体架构

### 6.1 逻辑分层

```mermaid
flowchart TD
    A[GeModel / TaskDef / OpDesc] --> B[Om2DocumentBuilder]
    B --> C[Om2Document]
    C --> D[FileRenderer]
    E[AssetRepository] --> D
    D --> F[FileText]
    F --> G[ProgramWriter]
    G --> H[Output Files]
```

### 6.2 核心职责边界

1. `Om2DocumentBuilder`
   - 负责从 `GeModel` 提取与 codegen 相关的业务语义。
   - 不直接生成代码字符串。

2. `Om2Document`
   - 统一承载文件级、任务级、资源级、kernel 注册级数据。
   - 是 codegen 的中间语义模型。

3. `AssetRepository`
   - 提供模板文件与静态片段。
   - 不参与业务判断。

4. `FileRenderer`
   - 负责将 `Om2Document` 渲染为某个具体输出文件的完整文本。
   - 动态复杂块由内部 fragment renderer 生成。

5. `ProgramWriter`
   - 负责将各文件文本写入最终输出路径。

## 7. 推荐方案的核心数据结构

本节给出的结构不是拍脑袋抽象，而是从当前代码中已有的语义来源反推得到，主要覆盖：

1. [`Om2RuntimeParam`](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_codegen_types.h)
2. [`ArgsInfo`](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_codegen_types.h)
3. [`OpInputEdges`](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_codegen_types.h)
4. [`AddrGenInfo`](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_codegen_types.h)
5. [`Om2ModelUtils`](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/om2_model_utils.cc)
6. [`KernelTaskCodeGenerator`](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_generator/fe/kernel_task_code_generator.cc)

设计原则：

1. 中间模型只描述语义结果，不携带代码字符串。
2. 允许合理嵌套，让 renderer 能直接消费，而不是再二次解析。
3. 字段来源必须能映射回现有实现中的真实业务语义。

### 7.1 顶层文档模型

```cpp
struct Om2Document {
  std::string model_name;
  RuntimeResourceSemantic runtime;
  ModelIoSemantic model_io;
  KernelRegistrySemantic kernel_registry;
  ArgsTableSemantic args_table;
  std::vector<TaskSemanticContribution> tasks;
};
```

`Om2Document` 在 builder 构建完成后应视为只读语义对象。后续 renderer 只通过 `const Om2Document &` 消费，不在渲染阶段回写或补充分析结果。

字段说明：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `model_name` | `std::string` | 模型名，来自 `GeModel::GetName()`，用于文件命名、类名、符号名。 |
| `runtime` | `RuntimeResourceSemantic` | 模型级运行时资源，包括内存大小、stream/event/notify/label 数量、权重和 workspace 资源。 |
| `model_io` | `ModelIoSemantic` | 模型输入输出的全局语义，包括 input/output 个数、哪些 offset 属于 model io。 |
| `kernel_registry` | `KernelRegistrySemantic` | kernel binary、AICore/AICPU 注册信息、func handle 分配信息。 |
| `args_table` | `ArgsTableSemantic` | 所有任务共享的 args table 语义，包括每个 args block 的大小、偏移、iow 地址映射。 |
| `tasks` | `std::vector<TaskSemanticContribution>` | 每个 task 的语义贡献。该结构以 family-specific contribution variant 表达差异，不再用一个 kernel-heavy 大结构承载所有 task。 |

### 7.2 运行时资源语义

当前 `ProgramGenerator` 和 `Om2RuntimeParam` 已经有一部分资源语义，本方案建议提升为更结构化的模型：

```cpp
struct RuntimeResourceSemantic {
  uint64_t total_mem_size = 0U;
  uint64_t total_weight_size = 0U;
  uint32_t stream_num = 0U;
  uint32_t notify_num = 0U;
  uint32_t event_num = 0U;
  uint32_t label_num = 0U;
  uint32_t kernel_bin_num = 0U;
  std::vector<uint32_t> huge_stream_indices;
};
```

字段说明：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `total_mem_size` | `uint64_t` | 运行时总 device memory 大小，对应 `model_task_def.memory_size()`。 |
| `total_weight_size` | `uint64_t` | 权重总大小，对应 `model_task_def.weight_size()`。 |
| `stream_num` | `uint32_t` | stream 数量。 |
| `notify_num` | `uint32_t` | notify 数量。 |
| `event_num` | `uint32_t` | event 数量。 |
| `label_num` | `uint32_t` | label 数量。 |
| `kernel_bin_num` | `uint32_t` | kernel binary 数量。 |
| `huge_stream_indices` | `std::vector<uint32_t>` | huge stream 索引列表，来自 `ATTR_MODEL_HUGE_STREAM_LIST`。 |

### 7.3 模型 IO 语义

```cpp
struct ModelIoSemantic {
  size_t input_count = 0U;
  size_t output_count = 0U;
  std::set<int64_t> model_io_offsets;
};
```

字段说明：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `input_count` | `size_t` | 模型 `Data` 节点数量。 |
| `output_count` | `size_t` | 模型 `NetOutput` 暴露的输出数量。 |
| `model_io_offsets` | `std::set<int64_t>` | 属于 model io 的内存 offset 集合。当前在 `CollectRunMemcpyCode()`、`Om2ModelUtils` 中被识别。 |

### 7.4 Kernel 注册语义

这一层对应当前 `kernel_reg.cpp` 所需信息，包括 binary 文件、AICore/AICPU/cust AICPU 的注册参数。

```cpp
enum class KernelBinaryKind {
  kAicore,
  kAicpu,
  kCustAicpu,
};

struct KernelBinaryRecord {
  KernelBinaryKind kind = KernelBinaryKind::kAicore;
  std::string kernel_name;
  std::string file_name;
  std::string op_type;
  std::string so_name;
  std::string op_kernel_lib;
  uint32_t magic = 0U;
  uint32_t func_handle_index = 0U;
};

struct KernelRegistrySemantic {
  std::vector<KernelBinaryRecord> binaries;
  std::unordered_map<std::string, uint32_t> func_handle_indices;
};
```

字段说明：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `kind` | `KernelBinaryKind` | binary 类型，决定注册调用是 AICore/AICPU/cust AICPU 哪一路。 |
| `kernel_name` | `std::string` | kernel function 名，AICore/AICPU 都会用到。 |
| `file_name` | `std::string` | binary 对应文件名。 |
| `op_type` | `std::string` | AICPU 注册时的 op type。AICore 场景可为空。 |
| `so_name` | `std::string` | AICPU so 名。仅 AICPU 有意义。 |
| `op_kernel_lib` | `std::string` | AICPU 注册所需的 kernel lib 名。 |
| `magic` | `uint32_t` | AICore binary magic。 |
| `func_handle_index` | `uint32_t` | `func_handles_[]` 中的下标。 |
| `binaries` | `std::vector<KernelBinaryRecord>` | 注册顺序稳定的 binary 列表。 |
| `func_handle_indices` | `std::unordered_map<std::string, uint32_t>` | 当前代码已有的 `func_handle_indices_`，用于运行时 launch。 |

### 7.5 Args Table 语义

当前 `ArgsInfo` 只保存偏移和大小，难以表达 task 级 args block 的结构。建议细化如下：

```cpp
struct ArgsBufferRange {
  uint64_t size = 0U;
  uint64_t host_offset = 0U;
};

struct ArgsTableEntrySemantic {
  uint64_t table_index = 0U;
  ArgsBufferRange buffer_range;
  std::vector<uint64_t> model_io_host_offsets;
};

struct ArgsTableSemantic {
  std::vector<ArgsTableEntrySemantic> entries;
  uint64_t total_host_args_len = 0U;
};
```

这里有一个必须明确的边界：**`ArgsTableEntrySemantic` 的唯一 owner 是 task handler**。
也就是说：

1. `KernelTaskCodegenHandler::Contribute()` 在需要 args table 时产出 `ArgsTableEntrySemantic`。
2. `TaskLaunchAnalyzer` 负责遍历 task 时把这些 entry 汇总为全局 `ArgsTableSemantic`。
3. 不再单独保留一个独立于 task 语义之外的 `ArgsTableAnalyzer`，避免与 task contribution 重复建模。

字段说明：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `table_index` | `uint64_t` | 对应 `args_table_index`，用于 `args_table_.GetArgsInfo(index)`。 |
| `buffer_range.size` | `uint64_t` | 当前 task args block 大小。 |
| `buffer_range.host_offset` | `uint64_t` | 当前 task 在 host args buffer 中的起始偏移。 |
| `model_io_host_offsets` | `std::vector<uint64_t>` | 属于 model io 的 host args offset，用于 `iow_args_addrs_`。 |
| `entries` | `std::vector<ArgsTableEntrySemantic>` | 所有 task 的 args table 条目。 |
| `total_host_args_len` | `uint64_t` | 整个 args table 所需的 host args 总长度。 |

### 7.6 地址与参数引用语义

这一层是 task handler 最重要的产物之一，来源主要是：

1. `GenInputAddrCode()`
2. `GenOutputAddrCode()`
3. `GenWorkspaceAddrsCode()`
4. `GenArgsByArgsFormat()`
5. `AppendPlaceholder()`
6. `GenCustomValue()`

```cpp
enum class MemoryAppType : int32_t {
  kFix,
  kFeatureMap,
  kModelIo,
};

enum class AddrValueKind : int32_t {
  kInputInstance,
  kOutputInstance,
  kInputDesc,
  kOutputDesc,
  kWorkspace,
  kConstTensor,
  kCustomValue,
  kPlaceholder,
  kLevel1DescPtr,
  kShapeInfoBuffer,
};

struct ShapeInfoBlock {
  std::vector<int64_t> raw_words;
};

struct AddrSemantic {
  AddrValueKind kind = AddrValueKind::kInputInstance;
  MemoryAppType memory_app = MemoryAppType::kFix;
  std::string symbol_hint;
  int64_t op_id = kInvalidOpId;
  int64_t op_index = kInvalidOpIndex;
  int32_t anchor_index = kInvalidAnchorIndex;
  size_t ir_index = 0U;
  size_t instance_index = 0U;
  int64_t mem_offset = 0;
  uint64_t byte_size = 0U;
  uint64_t custom_value = 0U;
  bool is_reused_from_upstream = false;
  std::optional<ShapeInfoBlock> shape_info;
};
```

字段说明：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `kind` | `AddrValueKind` | 该地址语义的来源。可对应 `AddrType`、placeholder、自定义值、shape info 等。 |
| `memory_app` | `MemoryAppType` | 该地址属于 fix/fm/model io 哪类内存用途。 |
| `symbol_hint` | `std::string` | renderer 生成变量名时的建议前缀，例如 `op3_input0`。 |
| `op_id` | `int64_t` | 原始 op id，便于与 `op_id_to_input_edges` 对齐。 |
| `op_index` | `int64_t` | task 所属 op index。 |
| `anchor_index` | `int32_t` | 上游 output anchor index。 |
| `ir_index` | `size_t` | IR 输入/输出索引。 |
| `instance_index` | `size_t` | 物化后的实例索引。 |
| `mem_offset` | `int64_t` | 对应 `GET_ADDR(total_dev_mem_ptr_, offset)` 的 offset。 |
| `byte_size` | `uint64_t` | 当前地址块的字节大小。 |
| `custom_value` | `uint64_t` | `AddrType::CUSTOM_VALUE` 时的值。 |
| `is_reused_from_upstream` | `bool` | 是否复用上游已生成的 symbol。 |
| `shape_info` | `std::optional<ShapeInfoBlock>` | 若该地址对应 shape info buffer，则附带 shape words。 |

### 7.7 AICPU ext info 语义

当前 AICPU 路径不仅需要 ext info 长度，还需要 shape/topic/session 等细节，因此单个 `enabled + len` 不够。

```cpp
enum class AicpuExtInfoItemType : int32_t {
  kInputShape,
  kOutputShape,
  kSessionInfo,
  kBitmap,
  kTopicType,
  kOther,
};

struct AicpuShapeAndTypeSemantic {
  std::vector<int64_t> dims;
  DataType dtype = DT_UNDEFINED;
};

struct AicpuExtInfoItemSemantic {
  AicpuExtInfoItemType type = AicpuExtInfoItemType::kOther;
  uint32_t info_len = 0U;
  int32_t topic_flag = -1;
  bool needs_session_id = false;
  std::vector<AicpuShapeAndTypeSemantic> shape_and_type_list;
};

struct AicpuExtInfoSemantic {
  bool enabled = false;
  size_t total_len = 0U;
  int32_t session_info_offset = -1;
  std::vector<uint8_t> serialized_bytes;
  std::vector<AicpuExtInfoItemSemantic> items;
};
```

字段说明：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `enabled` | `bool` | 是否存在 ext info。 |
| `total_len` | `size_t` | ext info 总长度。 |
| `session_info_offset` | `int32_t` | session info 在 ext info 中的偏移。 |
| `serialized_bytes` | `std::vector<uint8_t>` | 当前 ext info 原始字节，用于最终序列化写出。 |
| `items` | `std::vector<AicpuExtInfoItemSemantic>` | ext info 中逐项解析后的语义项。 |
| `type` | `AicpuExtInfoItemType` | 条目类型。 |
| `info_len` | `uint32_t` | 条目数据长度。 |
| `topic_flag` | `int32_t` | topic type 对应的 runtime flag。 |
| `needs_session_id` | `bool` | 渲染时是否需要注入 `session_id_` / `kernel_id_`。 |
| `shape_and_type_list` | `std::vector<AicpuShapeAndTypeSemantic>` | 输入/输出 shape and type 语义。 |

### 7.8 Launch 配置语义

当前 `KernelTaskCodeGenerator` 已有 `Om2LaunchKernelParam` / `Om2LaunchKernelConfig`，建议直接延用其语义，但移入文档模型。

```cpp
struct LaunchConfigSemantic {
  uint8_t schedule_mode = 0U;
  uint32_t local_memory_size = 0U;
  std::string engine_type = "ACL_RT_ENGINE_TYPE_AIC";
  uint32_t block_dim_offset = 0U;
  bool is_block_task_prefetch = false;
  bool is_data_dump = false;
  uint16_t time_out = 0U;
};

struct LaunchCallSemantic {
  uint32_t block_dim = 0U;
  uint32_t stream_id = 0U;
  LaunchConfigSemantic config;
  uint32_t func_handle_index = 0U;
  bool is_aicpu = false;
};
```

字段说明：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `block_dim` | `uint32_t` | kernel launch block dim。 |
| `stream_id` | `uint32_t` | 所属 stream id。 |
| `config` | `LaunchConfigSemantic` | launch cfg holder 的语义来源。 |
| `func_handle_index` | `uint32_t` | `func_handles_[index]` 中的索引。 |
| `is_aicpu` | `bool` | 区分走 `KernelTaskDistribute` 还是 `AicpuKernelTaskDistribute`。 |

### 7.9 当前 task 形态分析与抽象约束

结合当前 `task_code_generator` 的真实实现，task 至少可以分成三类：

1. **Kernel 家族 task**
   - 典型类型：`MODEL_TASK_KERNEL`、`MODEL_TASK_ALL_KERNEL`、`MODEL_TASK_VECTOR_KERNEL`、
     `MODEL_TASK_VECTOR_ALL_KERNEL`、`MODEL_TASK_PREPROCESS_KERNEL`
   - 主要实现见 [`kernel_task_code_generator.cc`](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_generator/fe/kernel_task_code_generator.cc)
   - 特点：需要 input/output/workspace 地址、args table、launch config、AICore/AICPU 分支、AICPU ext info。

2. **边界/控制类 task**
   - 典型类型：`MODEL_TASK_FUSION_START`、`MODEL_TASK_FUSION_END`、`MODEL_TASK_END_GRAPH`
   - 主要实现见：
     - [`fusion_start_task_code_generator.cc`](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_generator/fe/fusion_start_task_code_generator.cc)
     - [`fusion_end_task_code_generator.cc`](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_generator/fe/fusion_end_task_code_generator.cc)
     - [`end_graph_task_code_generator.cc`](/home/xiezhengkai/gitcode/ge/base/common/om2/codegen/task_code_generator/rts/end_graph_task_code_generator.cc)
   - 特点：只依赖 stream 或 model handle，不需要 kernel args、workspace、AICPU ext info。

3. **当前尚未实装 distribute 逻辑，但未来要补齐的 task**
   - 例如 `MODEL_TASK_MEMCPY_ASYNC`、`MODEL_TASK_MEMCPY_ADDR_ASYNC`、`MODEL_TASK_HCCL`、
     `MODEL_TASK_STREAM_SWITCH`、`MODEL_TASK_LABEL_SWITCH_BY_INDEX`、`MODEL_TASK_CMO_ADDR`
   - 当前 generator 多数只是空实现。
   - 风险：这些 task 的 distribute API 大概率与 kernel launch 完全不同，强行塞进 kernel 语义会产生大量无效字段。

因此，`Contribute()` 的产物不能设计成一个“所有 task 都共享 kernel 字段”的统一大结构。
正确做法应是：

1. 只保留一个很薄的 task 公共头。
2. 具体语义放到按 task family 划分的 contribution 中。
3. 未来新 task 只新增 contribution variant，不污染已有 kernel 模型。

### 7.10 Task 公共壳与 family-specific contribution

建议将 task 语义贡献改成“公共壳 + family-specific contribution variant”的形态：

```cpp
struct TaskSemanticHeader {
  ModelTaskType task_type;
  int64_t op_index = kInvalidOpIndex;
  std::string op_name;
  std::string op_type;
  uint32_t stream_id = 0U;
  std::vector<SnippetId> required_snippets;
};

struct KernelTaskSemantic {
  bool is_all_kernel = false;
  bool is_aicpu = false;
  uint32_t block_dim = 0U;
  LaunchCallSemantic launch;
  std::vector<AddrSemantic> ordered_arg_values;
  std::vector<AddrSemantic> input_addrs;
  std::vector<AddrSemantic> output_addrs;
  std::vector<AddrSemantic> workspace_addrs;
  std::optional<AicpuExtInfoSemantic> aicpu_ext_info;
  std::optional<ArgsTableEntrySemantic> args_table_entry;
};

struct FusionBoundaryTaskSemantic {
  enum class BoundaryKind : int32_t {
    kFusionStart,
    kFusionEnd,
  };

  BoundaryKind kind = BoundaryKind::kFusionStart;
  std::string distribute_func_name;
  std::string runtime_api_name;
};

struct EndGraphTaskSemantic {
  bool needs_model_handle = true;
  std::string distribute_func_name;
  std::string runtime_api_name;
};

struct KernelTaskContribution {
  TaskSemanticHeader header;
  KernelTaskSemantic semantic;
};

struct FusionBoundaryTaskContribution {
  TaskSemanticHeader header;
  FusionBoundaryTaskSemantic semantic;
};

struct EndGraphTaskContribution {
  TaskSemanticHeader header;
  EndGraphTaskSemantic semantic;
};

using TaskSemanticContribution = std::variant<
    KernelTaskContribution,
    FusionBoundaryTaskContribution,
    EndGraphTaskContribution>;
```

设计意图：

1. `TaskSemanticHeader` 只放所有 task 真正共通的字段。
2. `KernelTaskSemantic` 承接当前复杂的 kernel launch 语义。
3. `FusionBoundaryTaskSemantic` 只描述 `rtKernelFusionStart/End` 这一类控制 task。
4. `EndGraphTaskSemantic` 只描述 `aclmdlRIEndTask` 这类 model 级 runtime API 调用。
5. 后续新增 `MemcpyTaskContribution`、`StreamSwitchTaskContribution`、`HcclTaskContribution` 时，只需扩展 variant。
6. 类型系统本身就能避免 `MODEL_TASK_END_GRAPH` 却挂了 `KernelTaskSemantic` 这种非法状态。

### 7.11 Task 公共壳字段说明

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `header.task_type` | `ModelTaskType` | 当前 task 类型，供 handler 分派和 UT 看护使用。 |
| `header.op_index` | `int64_t` | task 所属 op index。控制类 task 若无明确 op，可保留为默认值。 |
| `header.op_name` | `std::string` | 主要用于注释、命名和 debug。 |
| `header.op_type` | `std::string` | op 类型名。控制类 task 可为空。 |
| `header.stream_id` | `uint32_t` | 绝大多数 task 都会落在某个 stream 上，因此保留在公共头中。 |
| `header.required_snippets` | `std::vector<SnippetId>` | 当前 task 渲染需要依赖的 helper 片段。由 `Contribute()` 声明，由文件 renderer 统一收集。 |

### 7.12 Kernel family 语义字段说明

`KernelTaskSemantic` 只用于 kernel 家族 task，不应被其他 task 复用。

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `is_all_kernel` | `bool` | 对应 `Om2CodegenUtils::IsAllKernel(task_type)`。 |
| `is_aicpu` | `bool` | 区分走 `KernelTaskDistribute` 还是 `AicpuKernelTaskDistribute`。 |
| `block_dim` | `uint32_t` | launch block dim。 |
| `launch` | `LaunchCallSemantic` | launch 调用所需的配置语义。 |
| `ordered_arg_values` | `std::vector<AddrSemantic>` | 按 args format 展开后的参数序列，供 renderer 生成 `FlattenHostArgs(...)` 或 args 拷贝逻辑。 |
| `input_addrs` | `std::vector<AddrSemantic>` | 输入地址语义。 |
| `output_addrs` | `std::vector<AddrSemantic>` | 输出地址语义。 |
| `workspace_addrs` | `std::vector<AddrSemantic>` | workspace 地址语义。 |
| `aicpu_ext_info` | `std::optional<AicpuExtInfoSemantic>` | 仅 AICPU kernel 使用。 |
| `args_table_entry` | `std::optional<ArgsTableEntrySemantic>` | 仅真正需要 args table 的 kernel task 使用。 |

### 7.13 Boundary/EndGraph 语义字段说明

`FusionBoundaryTaskSemantic`：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `kind` | `BoundaryKind` | 区分 `FUSION_START` 与 `FUSION_END`。 |
| `distribute_func_name` | `std::string` | 例如 `KernelFusionStartDistribute`、`KernelFusionEndDistribute`。 |
| `runtime_api_name` | `std::string` | 例如 `rtKernelFusionStart`、`rtKernelFusionEnd`。 |

`EndGraphTaskSemantic`：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `needs_model_handle` | `bool` | 当前实现固定需要 `model_handle_`。 |
| `distribute_func_name` | `std::string` | 例如 `EndGraphTaskDistribute`。 |
| `runtime_api_name` | `std::string` | 例如 `aclmdlRIEndTask`。 |

### 7.14 为什么这是更合理的抽象

如果继续沿用“一个大结构里塞所有字段”的方式，会出现三个问题：

1. `FUSION_START/FUSION_END/END_GRAPH` 这类 task 会携带大量永远为空的 kernel 字段。
2. 未来 `MEMCPY/HCCL/STREAM_SWITCH` 这类 task 一旦接入，会进一步把大结构变成字段垃圾场。
3. handler 的 `Render()` 会被迫到处判断“这个字段对当前 task 是否有意义”，可维护性会明显下降。

按 family 划分 contribution variant 后：

1. `Contribute()` 的业务语义边界更清楚。
2. `Render()` 只面对当前 task family 真实需要的数据。
3. 新 task family 的接入是增量扩展，而不是持续污染 kernel 模型。

## 8. 推荐方案中的模板与静态片段设计

### 8.1 资产类型划分

建议引入两类静态资产：

1. 文件级模板
   - 用于固定文件骨架。
   - 后缀示例：`.tpl`

2. 静态代码片段
   - 用于稳定 helper/common block。
   - 后缀示例：`.inc`

目录示意如下：

```text
base/common/om2/codegen/assets/
  templates/
    interface_header.tpl
    resources_source.tpl
    kernel_reg_source.tpl
    args_manager_source.tpl
    load_and_run_source.tpl
  snippets/
    common_helpers.inc
    kernel_common_helpers.inc
    kernel_aicore_helpers.inc
    kernel_aicpu_helpers.inc
    aicpu_ext_info_helpers.inc
    kernel_reg_helpers.inc
```

### 8.2 模板粒度

本方案采用：

1. 文件级主模板负责整体结构。
2. 复杂动态 section 不在模板中描述逻辑，仅保留占位块。
3. 稳定公共代码作为静态片段插入指定 section。

模板示例：

```cpp
// load_and_run_source.tpl
#include "{{interface_header}}"

namespace ge {

{{common_helpers}}

{{aicpu_helpers}}

{{run_impl}}

}  // namespace ge
```

静态片段示例：

```cpp
// aicpu_ext_info_helpers.inc
aclError UpdateExtInfoSession(...) {
  ...
}

aclError AssembleAicpuExtInfo(...) {
  ...
}
```

### 8.3 资产装载方式

推荐采用“**构建期转 raw string**”的方式，而不是运行时读文件。

原因：

1. 避免运行时文件路径管理问题。
2. 避免 UT 依赖模板文件部署位置。
3. 与自动融合收编静态片段的方式一致，更稳健。

但 OM2 不需要自动融合那种 registry，只需要一个轻量 `AssetRepository` 即可。

伪代码示意：

```cpp
enum class TemplateId {
  kInterfaceHeader,
  kResourcesSource,
  kKernelRegSource,
  kArgsManagerSource,
  kLoadAndRunSource,
};

enum class SnippetId {
  kCommonHelpers,
  kKernelCommonHelpers,
  kKernelAicoreHelpers,
  kKernelAicpuHelpers,
  kAicpuExtInfoHelpers,
  kKernelRegHelpers,
};

class AssetRepository {
 public:
  const std::string &GetTemplate(TemplateId id) const;
  const std::string &GetSnippet(SnippetId id) const;
};
```

## 9. 推荐方案中的业务分析层设计

### 9.1 核心思想

业务分析层只回答一个问题：**最终需要生成哪些语义元素**。

它不负责：

1. 输出文件整体排版。
2. 静态代码骨架。
3. 文件写出细节。

### 9.2 建议的分析器拆分

```mermaid
classDiagram
    class Om2DocumentBuilder {
      +Build(GeModelPtr) Om2Document
    }
    class ResourceAnalyzer {
      +AnalyzeResources(...)
    }
    class KernelRegistryAnalyzer {
      +AnalyzeKernelRecords(...)
    }
    class TaskLaunchAnalyzer {
      +AnalyzeTaskLaunches(...)
      +AggregateArgsTable(...)
    }
    class TaskTypeCodegenHandler {
      +Contribute(...)
      +Render(...)
    }

    Om2DocumentBuilder --> ResourceAnalyzer
    Om2DocumentBuilder --> KernelRegistryAnalyzer
    Om2DocumentBuilder --> TaskLaunchAnalyzer
    TaskLaunchAnalyzer --> TaskTypeCodegenHandler
```

### 9.3 与现有 `TaskCodeGenerator` 的关系

现有 `TaskCodeGenerator` 不建议一步删除，而建议先转型为 **TaskTypeCodegenHandler**。
一个 handler 可以同时覆盖多个 `ModelTaskType`，例如 `KernelTaskCodegenHandler` 可同时承接
`MODEL_TASK_KERNEL`、`MODEL_TASK_ALL_KERNEL`、`MODEL_TASK_VECTOR_KERNEL`、
`MODEL_TASK_VECTOR_ALL_KERNEL`、`MODEL_TASK_PREPROCESS_KERNEL`。

同理，也可以存在：

1. `FusionBoundaryTaskCodegenHandler`
   - 同时覆盖 `MODEL_TASK_FUSION_START` 与 `MODEL_TASK_FUSION_END`
2. `EndGraphTaskCodegenHandler`
   - 覆盖 `MODEL_TASK_END_GRAPH`
3. 后续再按 family 增量补充 `MemcpyTaskCodegenHandler`、`HcclTaskCodegenHandler` 等

迁移原则如下：

1. 第一阶段继续复用其 task type 分发能力。
2. 一个 handler 同时提供 `Contribute()` 和 `Render()` 两个入口。
3. `Contribute()` 只产出语义对象，`Render()` 只消费语义对象生成代码文本。
4. 架构依赖上，builder 流程只使用 `Contribute()`；`Render()` 仅在渲染阶段被调用，不参与分析层依赖收敛。

这里将 `Contribute()` 和 `Render()` 放在同一个 handler 中是有意为之：两者的分派键完全相同，都是 `ModelTaskType -> handler`。若拆成两套接口体系，会引入重复的注册、查找和覆盖关系维护。分层约束通过调用时机保证，而不是通过额外类型层次强行拆开。

伪代码示意：

```cpp
class TaskTypeCodegenHandler {
 public:
  virtual Status Contribute(const TaskAnalyzeContext &ctx,
                            TaskSemanticContribution &out) = 0;

  virtual std::string Render(const TaskSemanticContribution &semantic,
                             const TaskRenderContext &ctx) const = 0;
};
```

## 10. 推荐方案中的渲染层设计

### 10.1 文件渲染器划分

建议按输出文件划分 renderer：

1. `InterfaceHeaderRenderer`
2. `ResourcesSourceRenderer`
3. `KernelRegSourceRenderer`
4. `ArgsManagerSourceRenderer`
5. `LoadAndRunSourceRenderer`

每个 renderer：

1. 读取一个主模板。
2. 根据 `Om2Document` 派生本文件的 `FileModel`。
3. 生成动态 section。
4. 插入静态片段。
5. 产出完整文本。

### 10.2 Fragment renderer 的使用原则

fragment renderer 只用于：

1. 复杂动态 section。
2. 需要循环/条件逻辑的代码块。

不用于：

1. 完整文件骨架。
2. 稳定静态 helper。

伪代码示意：

```cpp
class LoadAndRunFragmentRenderer {
 public:
  std::string RenderRunImpl(const Om2Document &doc) const;
  std::string RenderTaskDistribution(const Om2Document &doc) const;
  std::string RenderTaskDistributionImpl(const Om2Document &doc) const;
  std::string RenderTaskSemantic(const TaskSemanticContribution &task) const;
};

class LoadAndRunSourceRenderer {
 public:
  std::string Render(const Om2Document &doc) const {
    TemplateData data;
    data["interface_header"] = doc.model_name + "_interface.h";
    data["helpers"] = RenderSnippets(CollectRequiredSnippets(doc.tasks));
    data["run_impl"] = fragment_renderer_.RenderRunImpl(doc);
    return template_renderer_.Render(assets_.GetTemplate(TemplateId::kLoadAndRunSource), data);
  }
};
```

### 10.3 为什么不能只做 `ReplaceAll`

如果上层代码直接手写：

```cpp
ReplaceAll(tpl, "{{a}}", a);
ReplaceAll(tpl, "{{b}}", b);
ReplaceAll(tpl, "{{c}}", c);
```

那只是把 `stringstream` 换成了另一种低级字符串拼接，设计收益有限。

因此本方案要求：

1. `ReplaceAll` 一类细节只能封装在 `TemplateRenderer` 内部。
2. 业务代码看到的接口必须是 `Render(model)` 而非一串替换动作。

## 11. 推荐方案中的文件写出设计

渲染后的结果不再转回 AST，而是直接以“文件文本”作为 codegen 产物。

建议新增一个很薄的写出层：

```cpp
struct GeneratedFile {
  GeneratedFileIndex index;
  std::string relative_path;
  std::string content;
};

class ProgramWriter {
 public:
  Status WriteFiles(const std::vector<GeneratedFile> &files,
                    const std::string &ws_dir,
                    std::vector<std::string> &output_paths) const;
};
```

这样能带来两个好处：

1. renderer 可以直接面向完整文本建模，不需要再为 AST 形态妥协。
2. 文件级模板、静态片段和动态 section 的边界更自然。

## 12. 关键流程时序

### 12.1 总体时序

```mermaid
sequenceDiagram
    participant Entry as Om2Codegen
    participant Builder as Om2DocumentBuilder
    participant Assets as AssetRepository
    participant Renderer as FileRenderer
    participant Writer as ProgramWriter

    Entry->>Builder: Build(ge_model)
    Builder-->>Entry: Om2Document
    Entry->>Renderer: RenderFile(document, asset_repo)
    Renderer->>Assets: Get(template/static fragment)
    Assets-->>Renderer: string asset
    Renderer-->>Entry: file_text
    Entry->>Writer: WriteFiles(file_texts)
    Writer-->>Entry: output file paths
```

### 12.2 任务代码生成时序

```mermaid
sequenceDiagram
    participant Builder as TaskLaunchAnalyzer
    participant Handler as TaskTypeCodegenHandler
    participant Doc as Om2Document
    participant Renderer as LoadAndRunFragmentRenderer

    Builder->>Handler: Contribute(task_def, op_desc, runtime_ctx)
    Handler-->>Builder: TaskSemanticContribution
    Builder-->>Doc: append task semantic
    Renderer->>Doc: read task semantics
    Renderer->>Handler: Render(semantic, render_ctx)
    Handler-->>Renderer: task code fragment
```

## 13. 关键伪代码

### 13.1 入口流程伪代码

```cpp
Status Om2Codegen::Generate(const GeModelPtr &ge_model,
                            std::vector<GeneratedFile> &files) {
  Om2DocumentBuilder builder;
  AssetRepository assets;

  Om2Document doc;
  GE_ASSERT_SUCCESS(builder.Build(ge_model, doc));

  InterfaceHeaderRenderer interface_renderer(assets);
  KernelRegSourceRenderer kernel_reg_renderer(assets);
  ResourcesSourceRenderer resources_renderer(assets);
  ArgsManagerSourceRenderer args_renderer(assets);
  LoadAndRunSourceRenderer load_and_run_renderer(assets);

  std::string interface_text = interface_renderer.Render(doc);
  std::string kernel_reg_text = kernel_reg_renderer.Render(doc);
  std::string resources_text = resources_renderer.Render(doc);
  std::string args_text = args_renderer.Render(doc);
  std::string load_and_run_text = load_and_run_renderer.Render(doc);

  files.push_back({GeneratedFileIndex::kInterfaceHeader,
                   doc.model_name + "_interface.h",
                   interface_text});
  files.push_back({GeneratedFileIndex::kKernelRegSource,
                   doc.model_name + "_kernel_reg.cpp",
                   kernel_reg_text});
  files.push_back({GeneratedFileIndex::kResourcesSource,
                   doc.model_name + "_resources.cpp",
                   resources_text});
  files.push_back({GeneratedFileIndex::kArgsManagerSource,
                   doc.model_name + "_args_manager.cpp",
                   args_text});
  files.push_back({GeneratedFileIndex::kLoadAndRunSource,
                   doc.model_name + "_load_and_run.cpp",
                   load_and_run_text});
  return SUCCESS;
}
```

### 13.2 文档模型构建伪代码

```cpp
Status Om2DocumentBuilder::Build(const GeModelPtr &ge_model, Om2Document &doc) {
  GE_ASSERT_NOTNULL(ge_model);
  doc.model_name = ge_model->GetName();

  GE_ASSERT_SUCCESS(runtime_analyzer_.Analyze(ge_model, doc.runtime));
  GE_ASSERT_SUCCESS(resource_analyzer_.Analyze(ge_model, doc));
  GE_ASSERT_SUCCESS(kernel_registry_analyzer_.Analyze(ge_model, doc.kernel_registry));
  GE_ASSERT_SUCCESS(task_launch_analyzer_.Analyze(ge_model, doc.tasks, doc.args_table));

  return SUCCESS;
}
```

### 13.3 Kernel family 语义构建伪代码

```cpp
Status KernelTaskCodegenHandler::Contribute(const TaskAnalyzeContext &ctx,
                                            TaskSemanticContribution &out) {
  KernelTaskContribution contribution;
  contribution.header.task_type = ctx.task_type;
  contribution.header.op_index = ParseOpIndex(ctx.task_def);
  contribution.header.op_name = ctx.op_desc->GetName();
  contribution.header.op_type = ctx.op_desc->GetType();
  contribution.header.stream_id = ctx.task_def.stream_id();

  LaunchConfig config;
  GE_ASSERT_SUCCESS(BuildLaunchConfig(ctx.op_desc, ctx.task_def, config));

  contribution.semantic.is_all_kernel = Om2CodegenUtils::IsAllKernel(ctx.task_type);
  contribution.semantic.is_aicpu = DetectAicpuKernel(ctx.task_def);
  contribution.semantic.block_dim = config.block_dim;
  contribution.semantic.launch = BuildLaunchCallSemantic(config);
  contribution.semantic.input_addrs = BuildInputAddrSemantics(ctx, config);
  contribution.semantic.output_addrs = BuildOutputAddrSemantics(ctx, config);
  contribution.semantic.workspace_addrs = BuildWorkspaceAddrSemantics(ctx, config);
  contribution.semantic.ordered_arg_values = BuildOrderedArgs(ctx, config);
  contribution.semantic.aicpu_ext_info = BuildAicpuExtInfoIfNeeded(ctx, config);
  contribution.semantic.args_table_entry =
      BuildArgsTableEntryIfNeeded(ctx, config, contribution.semantic.ordered_arg_values);

  contribution.header.required_snippets = CollectRequiredSnippets(contribution.semantic);
  out = std::move(contribution);

  return SUCCESS;
}
```

### 13.4 控制类 task 语义构建伪代码

```cpp
Status FusionBoundaryTaskCodegenHandler::Contribute(const TaskAnalyzeContext &ctx,
                                                    TaskSemanticContribution &out) {
  FusionBoundaryTaskContribution contribution;
  contribution.header.task_type = ctx.task_type;
  contribution.header.stream_id = ctx.task_def.stream_id();

  if (ctx.task_type == MODEL_TASK_FUSION_START) {
    contribution.semantic.kind = FusionBoundaryTaskSemantic::BoundaryKind::kFusionStart;
    contribution.semantic.distribute_func_name = "KernelFusionStartDistribute";
    contribution.semantic.runtime_api_name = "rtKernelFusionStart";
  } else {
    contribution.semantic.kind = FusionBoundaryTaskSemantic::BoundaryKind::kFusionEnd;
    contribution.semantic.distribute_func_name = "KernelFusionEndDistribute";
    contribution.semantic.runtime_api_name = "rtKernelFusionEnd";
  }

  out = std::move(contribution);
  return SUCCESS;
}
```

### 13.5 task 渲染分派伪代码

```cpp
std::string LoadAndRunFragmentRenderer::RenderTaskSemantic(
    const TaskSemanticContribution &task) const {
  return std::visit(
      [&](const auto &contribution) -> std::string {
        return handler_factory_.Get(contribution.header.task_type).Render(task, render_ctx_);
      },
      task);
}
```

### 13.6 文件渲染伪代码

```cpp
std::string KernelRegSourceRenderer::Render(const Om2Document &doc) const {
  TemplateData data;
  data["interface_header"] = doc.model_name + "_interface.h";
  data["kernel_reg_helpers"] = assets_.GetSnippet(SnippetId::kKernelRegHelpers);
  data["register_impl"] = fragment_renderer_.RenderRegisterImpl(doc.kernel_registry);
  return template_renderer_.Render(
      assets_.GetTemplate(TemplateId::kKernelRegSource), data);
}
```

## 14. 文件与类的建议拆分

以下为建议的目标结构，命名可在实施期按仓现有规范微调：

```text
base/common/om2/codegen/
  assets/
    templates/
      interface_header.tpl
      resources_source.tpl
      kernel_reg_source.tpl
      args_manager_source.tpl
      load_and_run_source.tpl
    snippets/
      common_helpers.inc
      aicpu_ext_info_helpers.inc
      kernel_reg_helpers.inc

  analysis/
    om2_document.h
    om2_document_builder.h
    om2_document_builder.cc
    resource_analyzer.h
    resource_analyzer.cc
    kernel_registry_analyzer.h
    kernel_registry_analyzer.cc
    task_launch_analyzer.h
    task_launch_analyzer.cc

  render/
    asset_repository.h
    asset_repository.cc
    template_renderer.h
    template_renderer.cc
    interface_header_renderer.h
    interface_header_renderer.cc
    resources_source_renderer.h
    resources_source_renderer.cc
    kernel_reg_source_renderer.h
    kernel_reg_source_renderer.cc
    args_manager_source_renderer.h
    args_manager_source_renderer.cc
    load_and_run_source_renderer.h
    load_and_run_source_renderer.cc
```

若考虑迁移风险，也可先不引入 `analysis/`、`render/` 两级子目录，而仅先新增文件，后续再整理目录结构。

## 15. 兼容性设计

### 15.1 产物兼容性

本次重构优先保证：

1. 输出文件名称不变。
2. 输出文件顺序不变。
3. 关键函数签名不变。
4. 静态 helper 文本尽量保持一致。
5. task launch、args、resource 生成顺序不变。

### 15.2 内部接口兼容性

内部接口允许调整，包括：

1. `ProgramGenerator` 可退化为 facade。
2. `TaskCodeGenerator` 可逐步迁移为 contributor。
3. 新增 `Om2DocumentBuilder` 和各类 renderer。

### 15.3 迁移兼容策略

推荐采用“双轨比较”的迁移方式：

1. 新旧实现并存一段时间。
2. 对同一个 `GeModel` 生成两份文本结果。
3. 在 UT 中做 diff 或关键片段比对。

## 16. 错误处理设计

### 16.1 Builder 层

Builder 层错误应聚焦语义问题：

1. 模型信息不全。
2. task 不支持。
3. op index 解析失败。
4. ext info/args 解析失败。

### 16.2 Renderer 层

Renderer 层错误应聚焦渲染问题：

1. 缺失必须模板变量。
2. 缺失静态片段。
3. 模型字段不满足渲染前提。

### 16.3 Lowering 层

Lowering 层只做薄转换，应尽量不引入复杂失败点。

## 17. 测试与验证策略

### 17.1 回归测试

必须保留并强化：

1. `program_generator_unittest.cc` 现有用例。
2. 关键输出文件的 golden string 比对。

### 17.2 新增测试建议

1. `Om2DocumentBuilder` 单测
   - 校验中间模型字段。

2. `TemplateRenderer` 单测
   - 校验模板变量缺失、重复变量、未知变量。

3. `AssetRepository` 单测
   - 校验资产装载正确性。

4. 各 `FileRenderer` 单测
   - 输入精简文档模型，检查输出文本。

5. 端到端对比测试
   - 同一模型下比对新旧 codegen 产物。

### 17.3 验证优先级

优先保证：

1. `load_and_run.cpp`
2. `kernel_reg.cpp`
3. `args_manager.cpp`

这三类文件最能体现设计收益，也最容易出现回归。

## 18. 风险分析

### 18.1 风险一：模板化过度

若将复杂动态逻辑强行塞入模板变量，最终只会形成新的字符串拼接地狱。

应对：

1. 模板只负责骨架。
2. fragment renderer 负责动态复杂区。

### 18.2 风险二：模型字段设计不稳

若中间模型直接混入过多文本字段，可能失去分析层价值。

应对：

1. 优先存语义字段。
2. 只有 task 级复杂动态代码允许先以小片段字符串承载。

### 18.3 风险三：迁移过程中文本顺序变化

即使语义正确，输出文本顺序变化也可能导致 UT 失败。

应对：

1. 首批迁移严格对齐旧实现顺序。
2. 每迁一个文件都做产物对比。

### 18.4 风险四：静态资产部署方式不稳

若运行时读取模板文件，UT 和部署环境容易脆弱。

应对：

1. 优先采用构建期转 raw string。
2. 不引入运行时路径依赖。

## 19. Python Codegen 未来扩展

本次重构的直接目标仍然是稳定替换当前 C++ codegen 主路径。Python codegen 不属于本轮交付范围，但当前架构应避免把未来扩展路径堵死。

本节只定义“未来若支持 Python codegen，当前方案需要满足的边界条件和预留点”，不要求本轮实现 Python renderer、Python 资产或多语言入口。

### 19.1 扩展目标

未来若支持 Python codegen，期望复用以下主体能力：

1. `Om2DocumentBuilder`
2. `Om2Document`
3. `ProgramWriter`
4. task family 的 contribution 分派机制

理想形态应是：

1. 同一份语义分析结果
2. 按目标语言切换 `AssetRepository` / `FileRenderer`
3. 最终仍然输出完整文件文本

而不是重新复制一套模型分析链路。

### 19.2 语言无关边界

当前方案中，大部分中间模型字段都应保持“描述语义，而不是描述 C++ 代码写法”的原则。例如：

1. 资源数量、offset、size、op index、stream id 等纯数值信息，应保持语言无关。
2. `TaskSemanticHeader`、`KernelRegistrySemantic`、`ArgsTableSemantic` 这类结构，应表达“生成什么”，而不是“C++ 里怎么写”。
3. `symbol_hint` 应视为语义标识提示，renderer 可按目标语言命名规范重新格式化，而不应把它视为最终变量名。
4. `required_snippets` 应视为语义能力依赖，例如“需要 AICPU ext info helper”，而不是“必须引用某个 C++ 片段文件名”。

这意味着未来 Python renderer 可以复用同一份 `Om2Document`，但使用 Python 版模板和 snippets 输出不同语言的代码。

### 19.3 需要预留的扩展点

为了避免未来支持 Python 时回头拆主干架构，当前设计建议显式预留以下两个扩展点：

1. `AssetRepository` 未来可增加目标语言维度，例如：

```cpp
enum class TargetLanguage { kCpp, kPython };

class AssetRepository {
 public:
  const std::string &GetTemplate(TargetLanguage lang, TemplateId id) const;
  const std::string &GetSnippet(TargetLanguage lang, SnippetId id) const;
};
```

2. `Om2Codegen` 入口未来可增加语言选择参数，例如：

```cpp
Status Om2Codegen::Generate(const GeModelPtr &ge_model,
                            TargetLanguage lang,
                            std::vector<GeneratedFile> &files);
```

本轮实现仍然可以只保留 C++ 单语言入口，但设计上不应把接口写死到“永远只可能有一套资产和一套 renderer”。

### 19.4 当前不要求处理的事项

以下事项属于未来 Python codegen 的专项工作，不应反向扩大本轮重构范围：

1. 不要求现在就落地 Python 模板目录。
2. 不要求现在就实现 Python snippets。
3. 不要求现在就把所有语义字段彻底抽象到多语言完美形态。
4. 不要求现在为多语言扩展引入额外注册体系。

当前阶段更合理的要求是：

1. 不主动把语义模型绑定死到 C++ 文本形态。
2. 在接口和文档中留出未来扩展点。
3. 保持本轮目标聚焦在 C++ codegen 重构和文本兼容性。

### 19.5 当前已知的语言耦合点

当前设计里仍有少量字段带有明显的 C++/ACL 符号名痕迹，例如：

```cpp
std::string engine_type = "ACL_RT_ENGINE_TYPE_AIC";
```

这类字段短期内可以保留，以避免本轮重构范围继续膨胀；但从长期看，更合理的方向是把它收敛为语言无关枚举或语义值，再由 renderer 负责映射到目标语言里的常量表达。

因此，本方案对这类字段的处理原则是：

1. 本轮不把它作为阻塞项扩大改造范围。
2. 在设计上明确它属于未来多语言适配时应优先收敛的耦合点。

## 20. 最终结论

本次 OM2 codegen 重构的推荐方向是：

1. 采用“**文档模型 + 文件级模板 + 静态片段资产 + fragment renderer + 文件写出层**”的混合式方案。
2. 轻量借鉴自动融合“收编静态代码片段”的方式，但不引入其注册驱动架构。
3. 逐步把 `ProgramGenerator` 从“业务分析 + 文件组装 + 字符串拼接中心”重构为更薄的协调层，最终由 `Om2DocumentBuilder` 与各 `FileRenderer` 分担职责。
4. 全过程以产物兼容性和 UT 看护为第一优先级。

该方案能在去除 AST 中转层后，进一步降低 OM2 codegen 的概念复杂度，并提升可维护性、可演进性和可验证性。
