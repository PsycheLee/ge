# OM2 Codegen 重构设计方案评审意见

> 评审对象：`om2_codegen_refactor_design.md` + `om2_codegen_refactor_plan.md`

## 1. 总体评价

设计方案质量较高，问题诊断准确，方案选择合理，数据模型设计细致。以下按"值得肯定"和"需要关注"两部分汇总。

## 2. 值得肯定的点

### 2.1 问题诊断准确

"业务语义分析和代码文本生成耦合"、"同一输出文件的生成逻辑跨层分散"这两个核心问题确实是当前 `ProgramGenerator`（1421 行）的主要痛点。

### 2.2 Task family variant 设计优于大一统结构

用 `std::variant<KernelTaskContribution, FusionBoundaryTaskContribution, EndGraphTaskContribution>` 而不是大一统结构体，是正确的选择。当前 16 个 task generator 子类差异巨大，强行统一字段只会造成字段垃圾场。类型系统本身就能阻止 `MODEL_TASK_END_GRAPH` 挂载 `KernelTaskSemantic` 这种非法状态。

### 2.3 对自动融合的借鉴边界清晰

只借鉴"构建期转 raw string"，不引入 registry 驱动架构。OM2 只有 5-6 类资产，用 enum 直接索引比 string key registry 更安全、更轻量。

### 2.4 "双轨比较"迁移策略务实

新旧并存 + 文本 diff 是大型 codegen 重构中保障兼容性的最可靠手段。

## 3. 需要关注的问题

### 3.1 章节编号错乱

设计文档从第 6 章开始，内部子章节编号与外层不一致：

| 外层标题 | 实际子章节编号 |
|----------|--------------|
| `## 6. 推荐方案的总体架构` | `### 7.1`, `### 7.2` |
| `## 7. 推荐方案的核心数据结构` | `### 7.1`（与上方重复） |
| `## 8. 模板与静态片段设计` | `### 9.1`, `### 9.2`, `### 9.3` |
| `## 9. 业务分析层设计` | `### 10.1`, `### 10.2`, `### 10.3` |

全文子章节编号始终比外层章节号大 1，且存在重复。建议统一修正。

### 3.2 AST/Emitter 移除路径不清晰

设计目标明确说"不再保留 AST/Emitter 作为 codegen 主路径"，但现有架构中 AST 是所有输出的唯一通道：

- `Om2Codegen::Om2CodegenAndCompile()` → `ProgramGenerator::GenerateXxx(Program &program)` → 往 `Program`（AST 节点数组）中塞 `RawCodeStmt`
- `CppEmitter` 遍历 AST 节点生成最终文本
- `Om2CodePrinter` 写文件

设计引入了 `ProgramWriter` 直接写文件文本，但 Plan 中没有任何一个 task 明确说明：

1. `Program` 类型（AST 节点数组）何时被 `std::vector<GeneratedFile>` 替代。
2. `CppEmitter` 和 `Om2CodePrinter` 的退出时机。
3. 过渡期 `Om2Codegen::Om2CodegenAndCompile()` 中新旧路径如何切换。

建议在 Plan Chunk 7（Task 13）中补充上述三点的明确描述。

### 3.3 `TaskTypeCodegenHandler` 同时持有 `Contribute()` 和 `Render()` 的设计理由需显式说明

设计明确要求"分析层"和"渲染层"解耦，但又把 `Contribute()` 和 `Render()` 放在同一个 handler 类里。这是有意为之——两者的分派键完全相同（`ModelTaskType` → handler），拆成两个接口体系会引入完全重复的注册/查找机制。

建议在设计文档 10.3 节补充如下说明：

> `TaskTypeCodegenHandler` 同时持有 `Contribute()` 和 `Render()` 是有意为之：两者的分派键完全相同（`ModelTaskType` → handler），拆成两个接口体系会引入完全重复的注册/查找机制。分层约束通过调用时机保证——`Builder` 流程只调 `Contribute()`，`Renderer` 流程只调 `Render()`，而不是通过类型系统强制隔离。

### 3.4 `Om2Document` 的生命周期和所有权语义未讨论

`Om2Document` 作为核心中间模型，文档没有说明：

1. 值语义还是指针语义？当前设计看起来是值语义，但 `std::vector<TaskSemanticContribution>` 含 `std::variant` 和大量嵌套 vector，拷贝开销不小。
2. Builder 构建完成后是否允许修改？
3. 多个 renderer 同时读取时是否有线程安全需求？

建议明确：Builder 构建完成后，`Om2Document` 应视为不可变对象，所有 renderer 只读消费。可通过传递 `const Om2Document &` 在接口层约束。

### 3.5 `FusionBoundaryTaskSemantic` / `EndGraphTaskSemantic` 中混入了渲染细节

以下两个字段：

```cpp
std::string distribute_func_name = "KernelFusionStartDistribute";
std::string runtime_api_name = "rtKernelFusionStart";
```

严格来说是渲染层决策，不是业务语义。"这个 task 需要调用 fusion start" 是语义，但 "函数名叫 `KernelFusionStartDistribute`" 是渲染细节。

当前这类 task 非常简单（只有 2-3 个字段），把函数名放进语义模型的实用性大于理论纯洁性，短期可以接受。但如果后续 task 类型越来越多，建议让 renderer 自己根据 `BoundaryKind` 查表生成函数名，而不是在分析层硬编码。

### 3.6 Plan 中缺少部分文件的迁移 task

Chunk 6 只有 Task 11（kernel_reg.cpp）和 Task 12（load_and_run.cpp），但验收标准里说"首批迁移三类文件：kernel_reg.cpp、load_and_run.cpp、args_manager.cpp"。

以下文件的迁移没有对应的独立 task：

- `args_manager.cpp`
- `resources.cpp`
- `interface.h`

需要补充 task，或在 Plan 中明确说明它们在 Task 13（接管 ProgramGenerator）中一并完成。

### 3.7 kernel_reg 和 args_manager 缺少独立 UT 守护

现有 `program_generator_unittest.cc`（1698 行，7 个用例）覆盖了 Makefile、resources、interface、load_and_run 四类输出，但没有 `GenerateKernelRegSource` 和 `GenerateArgsManagerSource` 的独立测试用例。

这两个文件在 Plan 里是首批迁移目标（kernel_reg 是 Task 11），但没有独立 UT 守护。建议在 Chunk 1 基线阶段补上这两个文件的 golden string 用例。

### 3.8 模板定界符需考虑冲突风险

设计要求 `TemplateRenderer` 在渲染后检查残留 `{{xxx}}`。虽然 C++ 中 `{{` 不常见，但生成的代码如果包含初始化列表等场景，可能出现误判。建议：

- 使用更不常见的定界符（如 `@@{name}@@`），或
- 在模板内容中对原始定界符做转义约定。

## 4. 建议 Action Items

| 优先级 | Action |
|--------|--------|
| P0 | 补充 `GenerateKernelRegSource` 和 `GenerateArgsManagerSource` 的独立 UT 用例，建立迁移基线 |
| P0 | 在 Plan Task 13 中明确 AST/Emitter/Om2CodePrinter 的退出时机和新旧路径切换方式 |
| P1 | Plan 中为 `args_manager.cpp`、`resources.cpp`、`interface.h` 补充独立迁移 task |
| P1 | 设计文档 10.3 节补充 handler 双接口归一的设计理由说明 |
| P1 | 明确 `Om2Document` 构建后不可变的语义约束 |
| P2 | 修正设计文档全文章节编号 |
| P2 | 评估模板定界符冲突风险，确定最终定界符方案 |
| P2 | 记录 `distribute_func_name` / `runtime_api_name` 作为短期妥协，后续 task 类型增多时迁移到 renderer 查表 |

## 5. 多语言 Codegen 扩展性评估

> 背景：当前阶段生成 C++ 代码，未来可能扩展支持 Python codegen。评估方向是：当前 semantic 数据结构是否语言无关，以及架构其他部分是否支持多语言扩展。

### 5.1 Semantic 数据结构语言无关性

**结论：已达到约 95% 的语言无关性，仅需 1 处修改。**

#### 5.1.1 已经语言无关的部分

以下结构纯粹描述"是什么"，不涉及"用什么语言表达"，无需任何改动：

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
| `FusionBoundaryTaskSemantic` / `EndGraphTaskSemantic` | `BoundaryKind` 等枚举语言无关（`distribute_func_name` / `runtime_api_name` 见 3.5 节已有说明） |

#### 5.1.2 需要修改的 1 处

**`LaunchConfigSemantic::engine_type` 是 C++ 枚举常量字符串**

```cpp
std::string engine_type = "ACL_RT_ENGINE_TYPE_AIC";
```

这是 C++ ACL 头文件中的宏/枚举名。Python codegen 对应的可能是 `acl.RT_ENGINE_TYPE_AIC` 或一个整数值。应该存储语义值，让 renderer 负责映射到目标语言的符号名。

建议改为：

```cpp
enum class EngineType : int32_t { kAiCore, kAiCpu, kVectorCore };
EngineType engine_type = EngineType::kAiCore;
```

#### 5.1.3 `AddrSemantic::symbol_hint` 的约定

`symbol_hint` 字段（如 `op3_input0`）本身不违反语言无关性——它是语义标识而非最终变量名。但需要在设计文档中显式约定：**`symbol_hint` 只携带语义标识，renderer 有权按目标语言规范重新格式化命名风格**。

#### 5.1.4 `TaskSemanticHeader::required_snippets` 的处理方案

经讨论，`SnippetId` 应作为**语义功能标识**而非具体文件标识来使用。例如 `SnippetId::kAicpuExtInfoHelpers` 的语义是"这个 task 需要 AICPU ext info 处理能力"，而不是"这个 task 需要 C++ 版本的 `aicpu_ext_info_helpers.inc` 文件"。

因此 `required_snippets` 保留在 `TaskSemanticHeader` 中是合理的，不需要移除。C++ 和 Python 共用同一套 `SnippetId` 枚举，由 `AssetRepository` 根据目标语言映射到不同的实际资产文件：

```cpp
// SnippetId 是语义能力标识，语言无关
enum class SnippetId {
  kCommonHelpers,
  kKernelAicoreHelpers,
  kAicpuExtInfoHelpers,
  kKernelRegHelpers,
};

// AssetRepository 根据语言做映射
class AssetRepository {
 public:
  const std::string &GetSnippet(TargetLanguage lang, SnippetId id) const;
  const std::string &GetTemplate(TargetLanguage lang, TemplateId id) const;
};
```

Contributor 只声明 `required_snippets = {kAicpuExtInfoHelpers}`，renderer 调 `assets.GetSnippet(lang, id)` 拿到对应语言的实现。

### 5.2 Semantic 之外的架构扩展性

**结论：架构层面天然支持多语言扩展，需要预留 2 处扩展点。**

#### 5.2.1 天然可复用的部分

| 组件 | 可复用性 | 说明 |
|------|----------|------|
| `Om2DocumentBuilder` | 完全可复用 | 从 `GeModel` 提取语义，产出 `Om2Document`，与目标语言无关 |
| `Om2Document` | 完全可复用 | 语义中间模型，语言无关（修复 `engine_type` 后） |
| `ProgramWriter` | 完全可复用 | 只做"文件文本 → 磁盘"，不关心内容语言 |
| `TemplateRenderer` | 完全可复用 | `{{var}}` 替换机制与目标语言无关 |
| Task family variant 分派 | 完全可复用 | `std::visit` 分派机制对任何语言的 renderer 同样适用 |

#### 5.2.2 需要预留的 2 处扩展点

**扩展点 1：`AssetRepository` 接口预留语言维度**

当前设计只有一套资产。Python codegen 需要自己的模板和 snippet。建议接口改为：

```cpp
enum class TargetLanguage { kCpp, kPython };

class AssetRepository {
 public:
  const std::string &GetTemplate(TargetLanguage lang, TemplateId id) const;
  const std::string &GetSnippet(TargetLanguage lang, SnippetId id) const;
};
```

资产目录相应调整为：

```text
assets/
  cpp/
    templates/...
    snippets/...
  python/
    templates/...
    snippets/...
```

不需要现在实现 Python 资产，但接口上预留参数即可。

**扩展点 2：入口层引入语言选择**

当前入口硬编码调用 5 个 C++ renderer。未来需要根据目标语言选择 renderer 集合：

```cpp
Status Om2Codegen::Generate(const GeModelPtr &ge_model,
                            TargetLanguage lang,
                            std::vector<GeneratedFile> &files);
```

同样不需要现在实现，但设计文档中可以提及这个扩展点，避免后续加 Python 时需要大改入口。

### 5.3 多语言扩展 Action Items

| 优先级 | Action |
|--------|--------|
| P1 | 将 `LaunchConfigSemantic::engine_type` 从字符串改为枚举 |
| P1 | `AssetRepository` 接口预留 `TargetLanguage` 参数 |
| P2 | 设计文档中补充 `symbol_hint` 的命名约定（语义标识，renderer 有权重新格式化） |
| P2 | 设计文档中补充 `SnippetId` 作为语义功能标识的定位说明 |
| P2 | 设计文档或入口伪代码中提及 `TargetLanguage` 扩展点 |
