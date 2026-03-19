# OM2 Codegen 重构设计方案评审意见

> 评审对象：`om2_codegen_refactor_design.md` + `om2_codegen_refactor_plan.md`

## 1. 总体评价

设计方案质量较高，问题诊断准确，方案选择合理，数据模型设计细致。经过一轮修订后，绝大部分问题已解决，方案已具备可执行性。

## 2. 值得肯定的点

### 2.1 问题诊断准确

"业务语义分析和代码文本生成耦合"、"同一输出文件的生成逻辑跨层分散"这两个核心问题确实是当前 `ProgramGenerator`（1421 行）的主要痛点。

### 2.2 Task family variant 设计优于大一统结构

用 `std::variant<KernelTaskContribution, FusionBoundaryTaskContribution, EndGraphTaskContribution>` 而不是大一统结构体，是正确的选择。当前 16 个 task generator 子类差异巨大，强行统一字段只会造成字段垃圾场。类型系统本身就能阻止 `MODEL_TASK_END_GRAPH` 挂载 `KernelTaskSemantic` 这种非法状态。

### 2.3 对自动融合的借鉴边界清晰

只借鉴"构建期转 raw string"，不引入 registry 驱动架构。OM2 只有 5-6 类资产，用 enum 直接索引比 string key registry 更安全、更轻量。

### 2.4 "双轨比较"迁移策略务实

新旧并存 + 文本 diff 是大型 codegen 重构中保障兼容性的最可靠手段。

## 3. 已解决的问题

以下为首轮评审提出后已在修订版中解决的问题，记录修改方式供追溯。

### 3.1 章节编号错乱 — 已修复

设计文档全文章节编号已统一修正。外层 `## N` 与内层 `### N.x` 编号一致，无重复。

### 3.2 AST/Emitter 移除路径不清晰 — 已补充

Plan Task 14（原 Task 13）Step 3 现已明确写出：

1. `Program` 仅在双轨对比阶段保留，不再作为新主路径产物。
2. `CppEmitter` 与 `Om2CodePrinter` 只服务于旧路径或对比路径；全部切到 renderer + `ProgramWriter` 后退出。
3. `Om2Codegen::Om2CodegenAndCompile()` 中需明确新旧路径切换方式（构建开关 / 调试开关 / 仅测试双轨）。

### 3.3 Handler 双接口归一的设计理由 — 已补充

设计文档 9.3 节末尾已显式说明：`Contribute()` 和 `Render()` 放在同一个 handler 中是有意为之，分派键完全相同，拆开会导致重复注册。分层约束通过调用时机保证。

### 3.4 `Om2Document` 生命周期语义 — 已补充

设计文档 7.1 节 `Om2Document` 定义处已新增说明："在 builder 构建完成后应视为只读语义对象。后续 renderer 只通过 `const Om2Document &` 消费，不在渲染阶段回写或补充分析结果。"

### 3.5 Plan 中缺少 `args_manager.cpp` 迁移 task — 已补充

Plan Chunk 6 已新增 Task 13（迁移 `args_manager.cpp`），包含完整的 5 步流程。原 Task 13/14 编号顺延为 Task 14/15。

### 3.6 kernel_reg 和 args_manager 缺少独立 UT 守护 — 已处理

Plan Task 1 Step 3 已额外要求：将 `kernel_reg.cpp` 和 `args_manager.cpp` 的 golden string 断言明确标记为基线看护点。

注：通过复查 `program_generator_unittest.cc`，`GenerateLoadAndRunSource_Ok` 用例中已包含 kernel_reg 和 args_manager 的 golden string 断言（行 696-886），只是没有作为独立 TEST_F 存在。Plan 的处理方式（标记而非强拆）是合理的。

### 3.7 模板定界符冲突风险 — 已处理

Plan Task 5 Step 2 已新增说明：本轮先沿用 `{{name}}` 定界符，若后续出现真实冲突案例，再统一引入转义约定或替换定界符。

### 3.8 `distribute_func_name` / `runtime_api_name` — 维持现状，已有记录

设计文档未改动这两个字段，Plan "后续跟踪项"中未单独列出。考虑到这类 task 极简（2-3 个字段），且当前只有 C++ 一种目标语言，维持现状可以接受。如果未来 task 类型增多或引入 Python codegen，建议让 renderer 根据 `BoundaryKind` 查表生成函数名。

## 4. 仍需关注的问题

### 4.1 `resources.cpp` 和 `interface.h` 的迁移仍无独立 task

Plan Chunk 6 已补齐 `args_manager.cpp`（Task 13），但 `resources.cpp` 和 `interface.h` 仍未出现在任何 task 中。

这两个文件相对简单，在 Task 14（接管 ProgramGenerator）中隐式处理是可行的，但建议在 Plan 中**显式说明**这一安排，例如在 Task 14 Step 1 的说明中加一句："`resources.cpp` 和 `interface.h` 在本 task 中一并迁移到对应 renderer，不单独设立迁移 task。"

避免执行者到 Task 14 时不确定这两个文件该怎么处理。

## 5. 多语言 Codegen 扩展性评估

> 背景：当前阶段生成 C++ 代码，未来可能扩展支持 Python codegen。评估方向是：当前 semantic 数据结构是否语言无关，以及架构其他部分是否支持多语言扩展。

### 5.1 Semantic 数据结构语言无关性

**结论：绝大部分已语言无关。`engine_type` 已标记为后续跟踪项，不阻塞本轮。**

#### 5.1.1 已经语言无关的部分

| 结构 | 判定 |
|------|------|
| `RuntimeResourceSemantic` | 纯数值，语言无关 |
| `ModelIoSemantic` | 纯数值/集合，语言无关 |
| `KernelBinaryRecord` / `KernelRegistrySemantic` | 描述 binary 注册关系，语言无关 |
| `ArgsTableSemantic` / `ArgsTableEntrySemantic` | 纯 offset/size，语言无关 |
| `AddrSemantic`（绝大部分字段） | `kind`、`memory_app`、`op_id`、`mem_offset`、`byte_size` 等均语言无关 |
| `AicpuExtInfoSemantic` | 描述 ext info 结构，语言无关 |
| `TaskSemanticHeader`（绝大部分字段） | `task_type`、`op_index`、`stream_id` 语言无关 |
| `KernelTaskSemantic` | 地址列表、args 列表均为语义数据 |
| `FusionBoundaryTaskSemantic` / `EndGraphTaskSemantic` | `BoundaryKind` 等枚举语言无关 |

#### 5.1.2 已标记为后续跟踪项的耦合点

**`LaunchConfigSemantic::engine_type`**

```cpp
std::string engine_type = "ACL_RT_ENGINE_TYPE_AIC";
```

设计文档 19.5 节和 Plan "后续跟踪项" 第 1 条已将其标记为未来多语言适配时应优先收敛的耦合点，本轮不阻塞。

#### 5.1.3 `AddrSemantic::symbol_hint` — 已在设计文档和 Plan 中约定

设计文档 19.2 第 3 条已说明 `symbol_hint` 只作为语义命名提示。Plan "后续跟踪项" 第 2 条明确其不作为最终目标语言变量名承诺。

#### 5.1.4 `SnippetId` 作为语义功能标识 — 已在设计文档和 Plan 中约定

设计文档 19.2 第 4 条已将 `required_snippets` 定位为语义能力依赖。Plan "后续跟踪项" 第 3 条明确由 `AssetRepository` 在目标语言维度完成映射。

C++ 和 Python 共用同一套 `SnippetId` 枚举，`AssetRepository` 根据目标语言映射到不同的实际资产文件。

### 5.2 Semantic 之外的架构扩展性

**结论：架构层面天然支持多语言扩展。设计文档 19.3 节和 Plan "后续跟踪项" 已覆盖所需扩展点。**

#### 5.2.1 天然可复用的部分

| 组件 | 可复用性 | 说明 |
|------|----------|------|
| `Om2DocumentBuilder` | 完全可复用 | 从 `GeModel` 提取语义，产出 `Om2Document`，与目标语言无关 |
| `Om2Document` | 完全可复用 | 语义中间模型，语言无关 |
| `ProgramWriter` | 完全可复用 | 只做"文件文本 → 磁盘"，不关心内容语言 |
| `TemplateRenderer` | 完全可复用 | `{{var}}` 替换机制与目标语言无关 |
| Task family variant 分派 | 完全可复用 | `std::visit` 分派机制对任何语言的 renderer 同样适用 |

#### 5.2.2 已预留的扩展点

设计文档 19.3 节已预留：

1. `AssetRepository` 未来可增加 `TargetLanguage` 维度
2. `Om2Codegen` 入口未来可增加 `TargetLanguage` 参数

Plan "后续跟踪项" 第 4 条已记录：若未来正式支持 Python codegen，再在入口层引入 `TargetLanguage` 并补齐资产目录语言分层。

## 6. 建议 Action Items

| 优先级 | Action | 状态 |
|--------|--------|------|
| P1 | 在 Plan Task 14 中显式说明 `resources.cpp` 和 `interface.h` 在该 task 中一并迁移 | 待补充 |
