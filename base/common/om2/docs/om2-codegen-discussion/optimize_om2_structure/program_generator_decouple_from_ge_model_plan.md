# ProgramGenerator 与 GeModel 完全解耦计划

## Summary

目标是让 `ProgramGenerator` 完全不再依赖 `GeModel`、`ComputeGraph`、`domi::ModelTaskDef`、`domi::TaskDef`、`OpDesc`。  
它最终只消费两类输入：

- `Om2Document` 承载的模型级 semantic
- `std::vector<TaskCodeHandlerPtr>` 承载的按 task 顺序排列的 task 级 semantic

不新增 `task_sequence`，因为现有 `task_code_handlers` 向量本身就已经是 task 顺序载体。  
也不新增独立的 `ProgramSemantic` / `RunMemcpySemantic`，缺的语义分别补到 `Om2Document` 和各 `TaskCodeHandler` 自持 semantic 里。

## Key Changes

### 1. 固定最终分层

- `Om2DocumentBuilder`
  负责读取 `GeModel / ComputeGraph / ModelTaskDef / TaskDef / OpDesc`，并把所有 generator 需要的语义提取出来。
- `TaskCodeHandler`
  在 `Contribute()` 阶段完成本 task 的语义构建，并持有 render 所需的纯 semantic。
- `ProgramGenerator`
  只负责遍历 `task_code_handlers` 并基于 `om2_doc_` + handler semantic 渲染代码，不再读任何原始模型对象。

### 2. 收敛 `ProgramGenerator` 的接口和成员

把 `ProgramGenerator::Init(...)` 改成只接收：

- `const std::vector<TaskCodeHandlerPtr> &task_code_handlers`
- `const Om2Document &om2_doc`

删除 `ProgramGenerator` 内所有原始模型依赖：

- `GeModelPtr ge_model_`
- `std::vector<OpDescPtr> op_list_`
- `PrepareGraphData()`
- `FindOpDescByIndex()`
- 以及任何直接查图、查 `TaskDef`、查 `OpDesc` 的 helper

判断标准：

- `program_generator.h/.cc` 不再 include `ge_model`、`compute_graph`、`task.pb` 相关头
- `ProgramGenerator` 内不出现 `GetGraph()`、`GetModelTaskDefPtr()`、`mutable_task()`、`OpDesc` 访问

### 3. `Om2Document` 只保留模型级共享语义，不引入新的顶层结构

现有字段继续作为模型级只读语义入口：

- `model_name`
- `runtime`
- `model_io`
- `kernel_registry`
- `args_table`
- `const_inputs`
- `aicpu_task_count`

结论上，这一层不需要大扩容。当前字段已经基本覆盖：

- 模型名
- 资源初始化
- stream/notify/event/label 资源规模
- huge stream 信息
- model io 规模与地址映射
- kernel registry 元信息
- args table 与 const input

后续如果发现缺口，优先往已有子结构补小字段，不新增独立顶层 semantic 容器。

### 4. 把 `Run` 路径彻底改成只读 `ModelIoSemantic`

不新增 `RunMemcpySemantic`。  
当前 `BuildModelIo()` 已经产出：

- `index`
- `memory_offset`
- `update_host_args_index`
- `is_input`
- 稳定顺序的 `entries`

这轮要求直接用 `om2_doc.model_io.entries` 改写 `GenRunImpl()`：

- `entries` 顺序就是 memcpy 生成顺序
- `index` 直接映射 `input_data[idx]` / `output_data[idx]`
- `update_host_args_index` 直接映射 `args_table_.UpdateHostArgs(...)`
- `is_input` 决定生成 input/output 分支

删除旧图遍历链：

- `RunMemcpyCode`
- `AppendDataNodeMemcpyCode(...)`
- `AppendNetOutputMemcpyCode(...)`
- `CollectRunMemcpyCode(...)`

### 5. 真正的主战场是 `TaskCodeHandler` render 语义化

当前完全解耦的阻塞点不在 `Om2Document`，而在 handler render 仍依赖原始对象。

需要推进的方向：

- `TaskCodeHandler::RenderDistribution(...)`
- `TaskCodeHandler::RenderDistHelper(...)`

都改成只消费 semantic，不再依赖：

- `task_def`
- `op_desc`
- 任何 graph/model 原始对象引用

`TaskDistributionContext` 需要收敛成只承载：

- `const Om2Document &`
- 当前 task 对应 handler 自持 semantic
- render 阶段真实需要的局部计数器和偏移映射

如果某个 handler 当前 render 还在读取 `TaskDef/OpDesc`，必须把这些信息前移到：

- `Contribute()` 阶段计算
- handler 内部 semantic 持有
- 或 `Om2Document` 的已有模型级 semantic

### 6. 各生成阶段的对应落点

- `GenInterfaceHeaderCommonPart()`
  只读 `om2_doc.model_name`、`om2_doc.model_io.input_count/output_count`
- `GenInitResourcesImpl()`
  只读 `om2_doc.runtime`
- `GenRegisterKernelsImpl()`
  只读 `task_code_handlers` 顺序和 `om2_doc.kernel_registry`
- `GenLoadImpl()`
  按 `task_code_handlers` 顺序遍历，调用 semantic-only 的 render 接口
- `GenRunImpl()`
  只读 `om2_doc.model_io.entries`

这样 `ProgramGenerator` 的输入边界就稳定成：

- 模型级：`Om2Document`
- task 级：有序 `TaskCodeHandler` 集合

### 7. 推荐实施顺序

1. 先梳理 `ProgramGenerator` 中每个 `GeModel/TaskDef/OpDesc` 读取点
2. 优先把 `GenRunImpl()` 改成只读 `model_io.entries`
3. 收敛 `TaskDistributionContext`，去掉 `task_def/op_desc`
4. 逐个 handler 补齐 render 所需 semantic
5. 删除 `ProgramGenerator` 中剩余的 `GeModel` 成员和 helper
6. 加接口级看护，防止回归

## Test Plan

### 1. `Om2DocumentBuilderUt`

重点验证：

- `BuildModelIo()` 产出的 `entries` 顺序、`index`、`update_host_args_index`、`is_input` 足以覆盖当前 `Run` 逻辑
- 各 handler 在 `Contribute()` 后已经持有完整 render semantic
- dynamic io / aicpu / huge stream 场景语义不缺失

### 2. `ProgramGeneratorUt`

重点验证：

- `Init()` 不再需要 `GeModel`
- `GenRunImpl()` 只靠 `model_io.entries`
- `GenLoadImpl()` 只靠 handler semantic
- `GenRegisterKernelsImpl()` 不再查 `TaskDef/OpDesc`
- 生成结果与当前基线一致，覆盖：
  - 普通 aicore
  - aicpu
  - dynamic io
  - huge stream

### 3. 端到端回归

完整跑：

- `Om2CodegenUt.*`
- `Om2DocumentBuilderUt.*`
- `ProgramGeneratorUt.*`
- `Om2St.*`

并新增一条接口级看护：

- `ProgramGenerator_DoesNotDependOnGeModel_Ok`

## Assumptions

- `task_code_handlers` 向量本身就是唯一的 task 顺序来源，不新增 `task_sequence`
- 不新增独立 `ProgramSemantic`
- 不新增独立 `RunMemcpySemantic`
- 模型级共享语义进 `Om2Document`
- task 私有 render 语义留在对应 `TaskCodeHandler`
- 若某个 handler 当前 render 还依赖 `TaskDef/OpDesc`，必须在 builder/`Contribute()` 阶段补齐 semantic，而不是在 generator 阶段保留后门
