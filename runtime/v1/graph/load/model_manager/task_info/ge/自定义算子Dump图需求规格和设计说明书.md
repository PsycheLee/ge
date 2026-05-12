# 自定义算子Dump图需求规格和设计说明书

拟制：SWE

日期：2026-04-29

审核：MDE、PL

批准：MDE、PL

华为技术有限公司 版权所有 侵权必究

## 修订记录

| 日期 | 修订版本 | 修改描述 | 作者 |
|------|----------|----------|------|
| 2026-04-29 | 1.0 | 初稿完成 | SWE |

## 关键词

GE、runtime/v1、CustomTaskInfo、自定义算子、Dump、DumpOp、图模式、TaskSink

## 摘要

本文描述自定义算子在 GE 图模式执行中的 dump 需求和设计。当前自定义算子通过 `CustomTaskInfo` 在 runtime/v1 静态图 TaskSink 流程中完成任务分发和执行，为支持自定义算子输入、输出数据落盘，需要在自定义算子执行前后分别插入 input dump 和 output dump。方案复用 GE 现有 `DumpProperties` 和 `DumpOp` 能力，不新增对外配置接口，不改变 OM 格式，不改变自定义算子执行接口，仅在 `CustomTaskInfo::Distribute` 执行路径中补齐 dump 触发和 dump 信息构造。

## 缩略语清单

| 缩略语 | 英文全名 | 中文解释 |
|--------|----------|----------|
| GE | Graph Engine | 图引擎 |
| RT | Runtime | 运行时 |
| OM | Offline Model | 离线模型 |
| DFX | Design for X | 可维护性、可观测性等工程能力 |
| HBM | High Bandwidth Memory | 高带宽设备内存 |
| UT | Unit Test | 单元测试 |
| ST | System Test | 系统测试 |

# 1 简介

## 1.1 目的

本文档用于说明自定义算子 dump 图能力的软件需求和设计方案，读者包括 GE runtime 维护人员、自定义算子图模式维护人员、DataDump 特性维护人员、代码评审人员和测试人员。

本需求的目标是：自定义算子进入 GE 图模式并通过 `CustomTaskInfo` 执行时，能够遵循用户已有 dump 配置，在自定义算子执行前 dump 输入数据，在执行后 dump 输出数据，使自定义算子的图模式精度调试能力与普通算子、HCCL 等运行时任务保持一致。

## 1.2 范围

包括内容：

- 支持 `CustomTaskInfo` 在自定义算子执行前插入 input dump。
- 支持 `CustomTaskInfo` 在自定义算子执行后插入 output dump。
- 支持 `DumpProperties` 中 `input`、`output`、`all` dump mode 的既有语义。
- 支持从 `DavinciModel` 获取 dump 配置、模型名、OM 名、模型 ID、root graph name、step 和 loop 信息。
- 支持将自定义算子的输入输出逻辑地址转换为 `DumpOp` 所需的 `uintptr_t` 地址列表。
- 支持复用现有 `DumpOp` 启动 AICPU dump kernel，不新增底层 dump 实现。

不包括内容：

- 不新增新的 dump 配置项、环境变量或 ACL 接口。
- 不修改 `DumpOp`、`DumpProperties`、`DataDumper` 的对外行为。
- 不修改自定义算子 `EagerExecuteOp::Execute` 接口。
- 不修改自定义算子的 shape 推导、tiling、kernel 编译或交付件格式。
- 不修改 OM 序列化结构和 TaskDef 格式。
- 不支持未进入 `CustomTaskInfo` 路径的其它自定义算子执行入口。

# 2 总体概述

## 2.1 软件概述

### 2.1.1 项目介绍

自定义算子入 GE 图后，在 runtime/v1 静态执行器中通过 `MODEL_TASK_CUSTOM_KERNEL` 创建 `CustomTaskInfo`。`CustomTaskInfo` 在模型加载 TaskSink 阶段解析输入、输出和 workspace 地址，构造 eager 执行上下文，并通过 `CustomOpFactory` 获取自定义算子实现后调用 `EagerExecuteOp::Execute`。

现有 DataDump 能力已覆盖普通静态图算子、RT2.0 动态图算子和 HCCL 特殊算子。自定义算子图模式执行同样需要 dump 输入输出，便于精度问题定位和交付件问题定界。因此需要在 `CustomTaskInfo` 内补齐自定义算子的 dump 触发逻辑。

### 2.1.2 产品环境介绍

本需求涉及 Onetrack/GE 仓库内 runtime/v1 自定义算子执行路径：

```text
runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc
runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h
base/common/dump/dump_op.{h,cc}
runtime/v1/graph/load/model_manager/davinci_model.*
```

相关模块职责：

| 模块 | 职责 | 本需求影响 |
|------|------|------------|
| `CustomTaskInfo` | 自定义算子 TaskInfo 解析、初始化和分发 | 新增/完善自定义算子 input/output dump 触发 |
| `DumpOp` | 构造 OpMappingInfo proto，启动 dump kernel | 复用，不修改 |
| `DumpProperties` | 存储 dump 路径、模式、过滤列表、黑名单等配置 | 复用，不修改 |
| `DavinciModel` | 管理模型运行时信息和 dump 配置 | 复用已有接口，不修改 |
| `DataDumper` | 静态图通用 dump 信息组织 | 不修改 |

## 2.2 软件功能

本需求实现自定义算子图模式 dump 能力：

- 当自定义算子所在节点命中 dump 范围时，`CustomTaskInfo` 在执行自定义算子前触发 input dump。
- 当自定义算子所在节点命中 dump 范围时，`CustomTaskInfo` 在执行自定义算子后触发 output dump。
- 当 dump mode 为 `input` 时，仅执行前触发 input dump，执行后 output dump 返回成功但不落盘。
- 当 dump mode 为 `output` 时，执行前 input dump 返回成功但不落盘，执行后触发 output dump。
- 当 dump mode 为 `all` 时，执行前后分别 dump input 和 output。
- 当节点未命中 dump 范围或 dump 未开启时，`CustomTaskInfo` 不插入 dump kernel，保持原执行路径。

## 2.3 设计约束

- 必须复用现有 `DumpOp` 和 `DumpProperties`，不新增 dump 协议。
- 必须保持自定义算子执行接口、上下文构造逻辑和任务下发时序不变。
- dump 逻辑只在 dump 开启且当前节点需要 dump 时生效，dump 未开启时不引入额外 kernel。
- 不在 `DavinciModel::NnExecute` 高频执行入口增加新逻辑。
- `TaskInfo` 只处理本节点相关 dump 信息，不感知其它节点状态。
- 不新增跨线程共享状态，不新增线程。
- 不改变 OM 格式和 TaskDef 格式，保证老 OM 在新版本下执行不受影响。

## 2.4 假设和依赖关系

- 依赖 `DavinciModel::OpNeedDump` 能判断当前节点是否命中 dump 范围。
- 依赖 `DavinciModel::GetDumpProperties` 能返回当前模型 dump 配置。
- 依赖 `ModelUtils::GetInputAddrsValue`、`ModelUtils::GetOutputAddrsValue` 已在 `ParseTaskRunParam` 阶段解析自定义算子输入输出地址。
- 依赖 `DumpOp::LaunchDumpOp` 能按传入 `DumpProperties` 和地址信息完成落盘。
- 依赖自定义算子 `EagerExecuteOp::Execute` 在 input dump 与 output dump 之间执行。

# 3 自定义算子Dump图 需求分析&设计

## 3.1 整体介绍

自定义算子 dump 图需求的核心是在 `CustomTaskInfo::Distribute` 中建立如下时序：

```text
CustomTaskInfo::Distribute
│
├── 构造自定义算子执行上下文
├── InsertDumpOp("input")
├── EagerExecuteOp::Execute
└── InsertDumpOp("output")
```

`InsertDumpOp` 负责根据当前 dump mode 构造一次性的 dump 配置副本，选择输入或输出 dump 对象，将 `input_data_addrs_`、`output_data_addrs_` 转换成 `DumpOp` 所需地址列表，并补齐模型名、root graph name、step、loop 等信息，最终调用 `DumpOp::LaunchDumpOp`。

该方案参考 HCCL runtime/v1 的 `HcclTaskInfo::InsertDumpOp` 处理方式，但自定义算子不涉及 HCCL follow stream 和 FORCE_COPY 判断，因此 `LaunchDumpOp` 使用现有自定义算子执行 stream，不新增 stream 处理逻辑。

## 3.2 功能需求

### 3.2.1 自定义算子input dump

1. 介绍

当 dump 配置要求 dump 当前自定义算子的输入时，在自定义算子执行前触发 input dump，落盘内容为 `op_desc_` 对应输入 tensor 的地址、shape、format、dtype 等信息。

2. 输入

输入来源：

- `dump_mode` 为 `"input"`。
- `davinci_model_` 中保存的 `DumpProperties`。
- `op_desc_` 中保存的自定义算子名称、类型、输入输出 tensor 描述。
- `input_data_addrs_` 和 `output_data_addrs_`。
- `stream_`、global step、loop 信息、模型名和 OM 名。

有效输入范围：

- `davinci_model_` 非空。
- `op_desc_` 非空。
- `dump_mode` 为 `"input"`。
- 当前节点命中 `davinci_model_->OpNeedDump(op_desc_->GetName())`。

3. 处理

处理流程：

```text
1. 检查 davinci_model_ 和 op_desc_ 非空。
2. 通过 OpNeedDump 判断当前节点是否需要 dump。
3. 获取 DumpProperties 副本。
4. 若原始 dump mode 为 output，则 input dump 直接返回 SUCCESS。
5. 清理 op debug 标记，并将本次 dump mode 设置为 input。
6. 将 input_data_addrs_ 和 output_data_addrs_ 转换为 uintptr_t 列表。
7. 调用 input_custom_dump_.SetDumpInfo。
8. 设置 global step、loop 信息、模型名、OM 名、模型 ID、root graph name。
9. 调用 input_custom_dump_.LaunchDumpOp。
```

异常处理：

- 空指针通过 `GE_CHECK_NOTNULL` 返回错误。
- `LaunchDumpOp` 失败时返回失败状态，`Distribute` 通过 `GE_CHK_STATUS_RET` 上抛错误。
- 当前节点不需要 dump 时返回 `SUCCESS`。

4. 输出

输出为 `Status`：

- 成功触发 input dump 返回 `SUCCESS`。
- 节点不需要 dump 或 mode 不匹配返回 `SUCCESS`。
- 底层 dump kernel 启动失败时返回对应错误码。

### 3.2.2 自定义算子output dump

1. 介绍

当 dump 配置要求 dump 当前自定义算子的输出时，在自定义算子执行成功后触发 output dump，落盘内容为 `op_desc_` 对应输出 tensor 的地址、shape、format、dtype 等信息。

2. 输入

输入来源与 input dump 相同，但 `dump_mode` 为 `"output"`。

有效输入范围：

- `davinci_model_` 非空。
- `op_desc_` 非空。
- `dump_mode` 为 `"output"`。
- 当前节点命中 dump 范围。
- 自定义算子执行已完成，输出地址中已有算子执行结果。

3. 处理

处理流程：

```text
1. EagerExecuteOp::Execute 返回 SUCCESS 后进入 output dump。
2. 通过 OpNeedDump 判断当前节点是否需要 dump。
3. 获取 DumpProperties 副本。
4. 若原始 dump mode 为 input，则 output dump 直接返回 SUCCESS。
5. 清理 op debug 标记，并将本次 dump mode 设置为 output。
6. 构造 input/output 地址列表。
7. 调用 output_custom_dump_.SetDumpInfo。
8. 设置 step、loop、模型名、OM 名、模型 ID、root graph name。
9. 调用 output_custom_dump_.LaunchDumpOp。
```

异常处理：

- 自定义算子执行失败时不继续触发 output dump，直接返回执行错误。
- output dump 失败时返回错误，便于调用方定位 dump 插入失败。

4. 输出

输出为 `Status`。成功路径返回 `SUCCESS`，失败路径返回 `LaunchDumpOp` 或参数检查错误码。

### 3.2.3 dump mode兼容

1. 介绍

自定义算子 dump 必须继承现有 dump mode 语义，不新增配置项。

2. 输入

输入为 `DumpProperties::GetDumpMode()` 结果。

3. 处理

| 原始 dump mode | `InsertDumpOp("input")` | `InsertDumpOp("output")` |
|----------------|--------------------------|---------------------------|
| `input` | 触发 input dump | 返回 `SUCCESS` |
| `output` | 返回 `SUCCESS` | 触发 output dump |
| `all` | 触发 input dump | 触发 output dump |
| 其它值 | 返回 `SUCCESS` | 返回 `SUCCESS` |

4. 输出

保持与普通 DataDump 配置一致的落盘行为。

## 3.3 非功能需求

### 3.3.1 可维护性

自定义算子 dump 逻辑封装在 `CustomTaskInfo::InsertDumpOp` 内，`Distribute` 中仅保留执行前后两处调用，便于后续与 HCCL、RT2.0 dump 逻辑对齐。函数内部复用 `DumpOp`，避免复制底层 proto 构造和 kernel launch 逻辑。

### 3.3.2 可测试性

可通过构造自定义算子图模式用例开启 dump 配置，分别覆盖 input、output、all 三类 dump mode。可通过 mock 或 stub 验证 `DumpOp` 被调用，也可通过端到端用例验证 dump 文件落盘。

### 3.3.3 可移植性

不涉及平台差异。底层 dump kernel、RTS 能力和 `DumpOp` 由既有 DataDump 模块负责，本需求不新增平台相关调用。

### 3.3.4 可靠性

dump 失败时返回错误，避免静默吞错。dump 未开启或节点未命中 dump 范围时直接返回 `SUCCESS`，不影响非 dump 场景执行。

### 3.3.5 平台化要求

GE 是 onetrack 部件，本需求不区分芯片。不新增 RTS 接口调用，不需要额外确认不同芯片平台能力。

### 3.3.6 特性交叉分析

| 场景 | 适用性 | 分析说明 |
|------|--------|----------|
| 静态 Shape | 适用 | 自定义算子通过 runtime/v1 `CustomTaskInfo` 在 TaskSink 阶段执行，需求直接作用于静态图自定义算子 dump。 |
| 动态 Shape | 不适用 | 不涉及 `runtime/v2` `ExecutorDumper`、Lowering 或 ExecuteGraph 原生动态 shape dump。 |
| 动态 Shape 静态子图（图拆分） | 适用 | 动态 shape 模型中的静态子图可复用 v1 `DavinciModel` 和 TaskInfo。该需求不新增 v2->v1 数据输入，只要静态子图内存在 `MODEL_TASK_CUSTOM_KERNEL`，即可复用本逻辑。 |
| 离线场景（atc 编译） | 不适用 | 不影响 ATC 编译流程、OM 结构或 TaskDef 序列化。 |
| 在线场景（框架适配） | 适用 | 在线图模式若生成 `MODEL_TASK_CUSTOM_KERNEL` 并走 `CustomTaskInfo`，运行时 dump 行为与离线加载后一致；不影响前端 Adapter 接口。 |

## 3.4 性能

### 3.4.1 模型编译时长

不涉及编译流程修改，不影响 optimizeStage1、optimizeStage2、build 等编译阶段耗时。

### 3.4.2 OM大小和加载占用内存

不修改 OM 格式，不新增序列化字段。`CustomTaskInfo` 增加两个 `DumpOp` 成员用于 input/output dump 状态保存，属于 TaskInfo host 侧对象开销，仅在存在自定义算子 task 时产生，且不影响 OM 大小。

### 3.4.3 执行性能

dump 未开启或节点未命中 dump 范围时，仅执行 `OpNeedDump` 判断后返回，性能影响可忽略。

dump 开启时会启动 AICPU dump kernel 并进行落盘，这是 dump 功能的预期成本，与普通算子 dump 一致，不作为默认执行性能路径评估。非 dump 场景不新增设备侧 kernel。

## 3.5 接口设计

### 3.5.1 新增/修改接口描述

不新增对外接口。

新增/完善内部私有函数：

```cpp
Status CustomTaskInfo::InsertDumpOp(const std::string &dump_mode);
```

函数功能：

- 根据 `dump_mode` 和模型 dump 配置判断是否触发本次 dump。
- 构造 `DumpOp` 所需的输入输出地址列表和模型信息。
- 调用 `DumpOp::LaunchDumpOp` 完成自定义算子 input/output dump。

返回值：

- `SUCCESS`：无需 dump 或 dump 插入成功。
- 非 `SUCCESS`：参数检查失败或 `DumpOp` 启动失败。

### 3.5.2 接口检查项

| 检查项 | 子检查项 | 是否涉及 |
|--------|----------|----------|
| 接口说明 | 接口是否需要评审，评审需关注接口兼容和接口约束 | 否，未新增对外接口 |
| 接口说明 | 是否需要补充资料说明 | 是，本文档说明内部函数行为 |
| 接口说明 | 接口文档中是否明确接口原型、功能、返回值等的说明 | 是 |
| 接口兼容 | 接口行为兼容性，修改前后行为是否发生变化，是否要通知相关组件 | 是，新增自定义算子 dump 能力，但只在 dump 开启时生效 |
| 接口兼容 | 接口有无兼容性，新接口在老版本上是否能正常工作，涉及本组件和外组件新增接口 | 否，未新增外部接口 |
| 接口兼容 | 接口是否涉及使用场景、调用时序等约束 | 是，必须在自定义算子执行前 dump input，执行后 dump output |
| 接口约束 | 接口调用不满足约束条件时是否能清晰报错 | 是，空指针和 `LaunchDumpOp` 失败返回错误 |
| 接口约束 | 是否需要设计单独的测试用例 | 是，需要覆盖 input/output/all dump mode |

## 3.6 软件设计

### 3.6.1 关键数据结构

`CustomTaskInfo` 新增/使用如下成员：

```cpp
DumpOp input_custom_dump_;
DumpOp output_custom_dump_;
```

地址来源：

```cpp
std::vector<uint64_t> input_data_addrs_;
std::vector<uint64_t> output_data_addrs_;
```

dump mode 常量：

```cpp
const ge::char_t *const kDumpOutput = "output";
const ge::char_t *const kDumpInput = "input";
```

### 3.6.2 关键技术/算法

核心设计是复用 `DumpOp` 的单算子 dump 能力：

- `CustomTaskInfo` 只负责获取当前自定义算子地址和模型上下文。
- `DumpOp` 负责按照 `DumpProperties` 构造 `OpMappingInfo` proto 并启动 dump kernel。
- `DavinciModel` 负责提供当前 dump 配置、模型标识和 step/loop 地址。

地址转换：

```cpp
for (const auto addr : input_data_addrs_) {
  input_addrs.emplace_back(static_cast<uintptr_t>(addr));
}
for (const auto addr : output_data_addrs_) {
  output_addrs.emplace_back(static_cast<uintptr_t>(addr));
}
```

模型信息设置：

```cpp
dump_op->SetDynamicModelInfo(davinci_model_->GetDumpModelName(),
                             davinci_model_->GetOmName(),
                             davinci_model_->GetDumpModelId());
dump_op->SetRootGraphName(davinci_model_->GetRootGraphName());
```

### 3.6.3 流程设计

`CustomTaskInfo::Distribute` 流程：

```text
1. 校验 op_desc_。
2. 创建自定义算子对象。
3. 构造输入输出 tensor holder。
4. 构造 EagerOpExecutionContext。
5. 将 custom_op_ptr 转换为 EagerExecuteOp。
6. 调用 InsertDumpOp("input")。
7. 调用 EagerExecuteOp::Execute。
8. 调用 InsertDumpOp("output")。
9. 返回 SUCCESS。
```

`InsertDumpOp` 流程：

```text
1. 检查 davinci_model_ 和 op_desc_。
2. 当前节点不需要 dump 时返回 SUCCESS。
3. 获取 dump_properties。
4. 根据 dump_mode 选择 input_custom_dump_ 或 output_custom_dump_。
5. 根据原始 dump mode 过滤 input/output 不匹配场景。
6. 设置本次 dump mode。
7. 构造 input/output 地址列表。
8. 设置 DumpOp 的 dump 信息、loop 信息、模型信息。
9. 调用 DumpOp::LaunchDumpOp(false, false)。
```

### 3.6.4 对子模块的修改

| 子模块 | 修改内容 |
|--------|----------|
| `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.h` | 引入 `DumpOp`，声明私有函数 `InsertDumpOp`，增加 input/output `DumpOp` 成员 |
| `runtime/v1/graph/load/model_manager/task_info/ge/custom_task_info.cc` | 实现 `InsertDumpOp`，在 `Distribute` 中执行前后插入 dump |

不涉及修改：

- `base/common/dump/dump_op.{h,cc}`
- `runtime/v1/common/dump/data_dumper.{h,cc}`
- `runtime/v2/subscriber/dumper/executor_dumper.{h,cc}`
- OM proto 或 TaskDef proto

### 3.6.5 错误处理

#### 3.6.5.1 系统错误

`DumpOp::LaunchDumpOp` 内部可能发生设备 ID 获取失败、内存申请失败、proto 拷贝失败或 AICPU dump kernel 启动失败。自定义算子 dump 不吞错，直接返回对应状态，调用点通过 `GE_CHK_STATUS_RET` 记录错误上下文。

#### 3.6.5.2 接口错误

`davinci_model_` 或 `op_desc_` 为空时，通过 `GE_CHECK_NOTNULL` 返回错误。非法 `dump_mode` 输入不视为错误，直接返回 `SUCCESS`，保持与 HCCL dump 插入逻辑一致。

## 3.7 安全检查

### 3.7.1 编码军规

本需求不新增外部输入解析、不新增文件路径拼接、不新增线程、不新增网络访问。需关注：

- 地址转换使用 `uintptr_t`，不截断设备地址。
- dump 失败不能伪装成功，除非当前节点不需要 dump 或 mode 不匹配。
- 不在 dump 未开启场景启动额外 kernel。
- `DumpOp` 成员生命周期随 `CustomTaskInfo`，避免局部对象析构导致异步资源提前释放。

### 3.7.2 编码检查项

| 检查项 | 检查项说明 | 是否涉及 |
|--------|------------|----------|
| 是否涉及资源生命周期管理（如线程池、内存池等） | `DumpOp` 持有 proto device memory 等资源，生命周期需随 `CustomTaskInfo` 管理 | 是 |
| 是否创建新线程 | 新线程需拷贝上下文并设置线程名称 | 否 |
| 是否处理外部输入 | dump 配置来自既有 `DumpProperties`，不新增外部输入解析 | 否 |
| 是否新增内存申请 | `DumpOp` 在 dump 开启时按既有逻辑申请 proto device memory | 是，复用既有 `DumpOp` 错误处理 |
| 是否新增底层接口调用 | 不直接新增 RTS/ACL 调用，底层调用由 `DumpOp` 统一封装 | 否 |

## 3.8 兼容性检查

老 OM 在新版本执行：兼容。本需求不修改 OM 结构和 TaskDef 结构，老 OM 中的 `MODEL_TASK_CUSTOM_KERNEL` 在 dump 未开启时执行行为不变，在 dump 开启且命中节点时新增预期 dump 输出。

新 OM 在老版本执行：不涉及新增 OM 字段，因此不存在新 OM 依赖新字段的问题。

接口兼容：不新增对外 API、环境变量或 option。dump 配置沿用现有 GE dump 配置。

行为兼容：dump 开启时自定义算子会额外落盘 input/output，属于功能补齐；dump 未开启时行为保持不变。

## 3.9 DT设计

### 3.9.1 测试边界

测试入口：

- `CustomTaskInfo::Distribute`。
- 自定义算子图模式执行用例。
- GE 现有 dump 配置入口。

测试出口：

- 校验 dump mode 为 input 时生成 input dump。
- 校验 dump mode 为 output 时生成 output dump。
- 校验 dump mode 为 all 时 input/output 均生成 dump。
- 校验 dump 未开启或节点未命中时不影响自定义算子执行。

打桩模块：

- 可 mock `DavinciModel::OpNeedDump`、`GetDumpProperties`。
- 可复用 runtime stub 和 aclrt stub 验证 `DumpOp` 启动路径。

### 3.9.2 测试设计

| 测试类别 | 关键测试项 | 测试方法 | 用例类型 |
|----------|------------|----------|----------|
| 功能 | dump mode 为 input | 构造自定义算子图，开启 input dump，校验 input dump 路径返回成功并生成输入 dump 信息 | UT/ST |
| 功能 | dump mode 为 output | 构造自定义算子图，开启 output dump，校验自定义算子执行后触发 output dump | UT/ST |
| 功能 | dump mode 为 all | 构造自定义算子图，开启 all dump，校验执行前后均触发 dump | UT/ST |
| 功能 | 节点未命中 dump 范围 | `OpNeedDump` 返回 false，校验不调用 `LaunchDumpOp` 且自定义算子正常执行 | UT |
| 异常 | `DumpOp::LaunchDumpOp` 失败 | mock 失败返回，校验 `Distribute` 返回失败并带错误上下文 | UT |
| 性能 | dump 未开启路径 | 代码检查确认仅增加必要判断，不启动额外 kernel | Review |
| 兼容性 | 老 OM 执行 | 使用含自定义算子的旧 OM，dump 未开启时执行结果不变 | ST |
| 特性交叉 | 动态 shape 静态子图 | 若静态子图内包含 custom task，校验走 v1 `CustomTaskInfo` 时可复用 dump 逻辑 | ST/Review |

### 3.9.3 测试框架设计

当前测试框架满足测试要求。新增用例可放在自定义算子图模式 UT/ST 下，复用已有 runtime stub 和 dump mock，不需要新增测试框架。

## 3.10 验收标准

- 自定义算子图模式执行时，dump mode 为 input 能 dump 输入。
- 自定义算子图模式执行时，dump mode 为 output 能 dump 输出。
- 自定义算子图模式执行时，dump mode 为 all 能 dump 输入和输出。
- dump 未开启或当前节点不需要 dump 时，自定义算子执行行为不变。
- `custom_task_info.cc.o` 编译通过。
- `davinci_executor` 目标在依赖环境完整时编译通过。
- 不新增对外接口、环境变量、OM 字段或 TaskDef 字段。

# 4 设计文档检查结果

- [x] 跨特性交叉影响：已按 `docs/guidelines/cross_feature_check.md` 逐场景分析，覆盖静态 Shape、动态 Shape、动态 Shape 静态子图、离线场景、在线场景。方案涉及 `runtime/v1/graph/load/model_manager/task_info/ge` 和 DataDump 复用，不修改 `runtime/v2` 原生 dump 边界和 OM 产物。
- [x] 关键特性设计原则：已加载并参考 `docs/architecture/features/known_shape_executor.md`、`docs/architecture/features/datadump.md`、`docs/architecture/modules/runtime/runtime.md`、`docs/architecture/constraints/known_shape_runtime.md`、`docs/architecture/features/unknown_shape_executor.md`、`docs/architecture/constraints/rt2_runtime.md`。方案遵循 TaskInfo 职责边界和 dump 模块分层设计，不突破已有约束。
- [x] 模板覆盖：已覆盖简介、总体概述、功能需求、非功能需求、性能、接口设计、软件设计、安全检查、兼容性检查、DT设计和验收标准章节。
- [x] 范围控制：本文档明确该需求是自定义算子图模式 dump 能力补齐，不以命名空间调整为需求主题。
