# OM2 Codegen 重构设计方案

## 背景

`base/common/om2/codegen` 负责为 OM2 运行时生成多份源码文件。当前实现功能上可用，但可维护性已经明显下降，核心原因主要有两点：

1. 同一个输出文件的 codegen 逻辑分散在多个函数、多个类、多个辅助逻辑中。
2. 业务处理和最终代码输出强耦合，导致修改一条语义规则时，往往要同步修改多个字符串拼接点。

目前这套实现仍然以 `RAW_CODE_STMT` 作为最终落点，并通过 `ProgramGenerator`、`TaskCodeGenerator`、若干工具函数共同拼出多个输出文件。

## 范围与非目标

### 范围

- 重构 `base/common/om2/codegen` 内部生成流程
- 允许调整 `task_code_generator/*` 的组织方式
- 保持 AST / emitter 层不变
- 继续使用 `RAW_CODE_STMT` 作为最终输出形式
- 尽可能保证生成结果与当前保持一致
- 继续以 `program_generator_unittest.cc` 等结果看护 UT 作为兼容性基线

### 非目标

- 不修改 AST 节点模型
- 不修改 `CppEmitter`
- 不替换 `RAW_CODE_STMT`
- 不改变 OM2 生成代码的对外行为与运行语义

## 硬约束

### 兼容性约束

- 生成文件内容应尽量与当前保持一致
- 外部行为保持不变
- 现有 UT 是第一兼容性判据

### 重构自由度

- 内部接口可以调整
- `ProgramGenerator` 不是必须保留
- 只要能降低耦合与分散，类和文件边界都可以重划

## 现状分析

### 当前主流程

```mermaid
flowchart LR
  A[Om2Codegen] --> B[ProgramGenerator::Init]
  B --> C[PrepareGraphData / InitRuntimeParams / CreateTaskCodeGenerators]
  C --> D[GenerateInterfaceHeader]
  C --> E[GenerateResourcesSource]
  C --> F[GenerateKernelRegSource]
  C --> G[GenerateLoadAndRunSource]
  C --> H[GenerateArgsManagerSource]
  C --> I[GenerateMakeFile]
  D --> J[Program]
  E --> J
  F --> J
  G --> J
  H --> J
  I --> J
  J --> K[CppEmitter + Om2CodePrinter]
```

从结构上看，`TaskCodeGenerator` 虽然已经承担了一部分 task 级别代码生成，但真正的文件级拼装仍然大量发生在 `ProgramGenerator` 中，而且是以字符串拼接为主。

### 主要问题

#### 问题 1：文件级逻辑分散

一个目标文件的内容，可能同时来自：

- `ProgramGenerator` 中多个 `Gen*` 函数
- `TaskCodeGenerator` 追加的 task 分发代码
- 工具函数中直接参与格式化的逻辑

结果是：

- 改一处语义，可能要改多个位置
- 很难快速定位“某一段生成代码到底是从哪里出来的”
- 同一个输出文件没有明确 owner

#### 问题 2：语义处理与渲染耦合

现在很多逻辑在“做业务判断”的同时，马上把结果拼成 C++ 字符串，例如：

- kernel 注册信息
- args table
- runtime resource 初始化
- task launch 代码
- AICPU ext info / args 组装

这会导致：

- 中间结果无法单独验证
- 语义逻辑无法复用
- codegen 容易退化成“边算边拼字符串”

#### 问题 3：静态代码也在过程式拼接

大量代码块本质上是“少量动态内容 + 大量静态样板”，例如：

- 文件头
- namespace
- helper struct / helper function
- 类声明
- 资源初始化/释放骨架

但这些静态内容目前也是通过 `stringstream` 零散拼出来的，可读性和维护性都很差。

## 设计目标

1. 把业务分析和最终渲染拆开。
2. 每个生成文件必须有单一装配入口。
3. 静态代码应以模板形式集中表达，而不是散落在多个 `EMIT_CODE` 中。
4. 重构过程以兼容当前输出为第一目标。
5. 支持渐进式迁移，降低重构落地风险。

## 设计原则

### 原则 1：先做业务，后做渲染

先把模型、task、资源、args 等业务信息分析出来，沉淀成中间数据结构；最后再统一渲染。

### 原则 2：一个文件一个 owner

某个输出文件最终长什么样，应该只由一个明确的 file assembler / file renderer 决定。

### 原则 3：模板承载静态骨架，占位符承载动态内容

模板负责表达“静态 shape”，动态部分通过挖坑填充。这正是你提出的核心思路。

### 原则 4：兼容性优先

先保证结果一致，再逐步优化内部实现。不能一边改结构一边改语义。

## 三套候选方案的共同抽象

三套方案虽然模板粒度不同，但都建议引入统一的语义分层：

```mermaid
flowchart TD
  A[GeModel / TaskDef / OpDesc] --> B[语义分析层]
  B --> C[中间生成模型]
  C --> D[渲染层]
  D --> E[Program / RAW_CODE_STMT]
  E --> F[CppEmitter / File Writer]
```

建议抽象的中间对象包括：

- `ModelCodegenContext`
  - 全局模型事实
  - op index 映射
  - runtime 资源统计
  - task generator 解析结果

- `KernelRegistryModel`
  - 二进制注册信息
  - AICore / AICPU / CustAICPU 元数据

- `ArgsTableModel`
  - args size / offset
  - io addr offset

- `TaskExecutionModel`
  - task 分发顺序
  - task 级动态片段
  - helper 依赖关系

- `ResourceModel`
  - stream / notify / event / label 资源需求

这些对象未必要一次性设计成一个超大结构体，但应成为重构后的语义中心。

## 方案一：文件级模板方案

## 核心思想

每个输出文件只有一个主模板。业务分析层负责生成模板中的动态块，最终由文件模板一次性填充完成。

例如：

- `interface_header.tpl`
- `resources_source.tpl`
- `kernel_registry_source.tpl`
- `load_and_run_source.tpl`
- `args_manager_source.tpl`
- `makefile.tpl`

模板中预留占位块，例如：

- `{{include_block}}`
- `{{class_decl_block}}`
- `{{resource_init_block}}`
- `{{task_distribution_impl_block}}`
- `{{run_impl_block}}`

## 类图

```mermaid
classDiagram
  class Om2Codegen {
    +Om2CodegenAndCompile(model, output_files)
  }

  class Om2GenerationPipeline {
    +Build(model) Program
  }

  class ModelSemanticAnalyzer {
    +Analyze(model) ModelCodegenContext
  }

  class FileTemplateRepository {
    +GetTemplate(file_kind) string
  }

  class FileBlockBuilder {
    +BuildInterfaceBlocks(ctx) FileBlockMap
    +BuildResourcesBlocks(ctx) FileBlockMap
    +BuildKernelRegistryBlocks(ctx) FileBlockMap
    +BuildLoadAndRunBlocks(ctx) FileBlockMap
    +BuildArgsManagerBlocks(ctx) FileBlockMap
  }

  class FileTemplateRenderer {
    +Render(template, block_map) string
  }

  class ProgramAssembler {
    +AppendFile(file_kind, rendered_text) void
  }

  Om2Codegen --> Om2GenerationPipeline
  Om2GenerationPipeline --> ModelSemanticAnalyzer
  Om2GenerationPipeline --> FileTemplateRepository
  Om2GenerationPipeline --> FileBlockBuilder
  Om2GenerationPipeline --> FileTemplateRenderer
  Om2GenerationPipeline --> ProgramAssembler
```

## 时序图

```mermaid
sequenceDiagram
  participant O as Om2Codegen
  participant P as Om2GenerationPipeline
  participant A as ModelSemanticAnalyzer
  participant B as FileBlockBuilder
  participant T as FileTemplateRepository
  participant R as FileTemplateRenderer
  participant S as ProgramAssembler

  O->>P: Build(model)
  P->>A: Analyze(model)
  A-->>P: ModelCodegenContext
  loop 每个输出文件
    P->>B: Build blocks(file_kind, ctx)
    B-->>P: FileBlockMap
    P->>T: Get template(file_kind)
    T-->>P: 模板文本
    P->>R: Render(template, block_map)
    R-->>P: 渲染后的文件内容
    P->>S: AppendFile(file_kind, text)
  end
  S-->>P: Program
```

## 优点

- 最符合直觉
- 文件 owner 非常明确
- 静态代码天然集中
- 和你的“模板挖坑”思路最一致

## 缺点

- `load_and_run.cpp` 这类复杂文件容易形成“大模板 + 大占位块”的新大泥球
- 占位块可能过粗，动态逻辑仍不够细化

## 适用性判断

如果主要目标是解决“一个文件的 codegen 逻辑散在多处”这个问题，那么方案一已经能明显改善。

## 兼容性策略

- 模板中的 section 顺序必须与当前输出保持一致
- 初期继续复用现有业务逻辑，只把文件组装方式迁移到模板
- 优先迁移静态部分较多的文件

## 主要风险

- 模板本身可能变成新的大文件
- 复杂动态段仍然不够好维护

## 方案二：代码片段 / section 级模板方案

## 核心思想

不是一个文件一个模板，而是一个文件由多个 section 模板组装而成。

例如：

- `common/include_block.tpl`
- `interface/args_table_class.tpl`
- `resources/init_resources_impl.tpl`
- `load_run/task_distribution_stmt.tpl`
- `load_run/task_distribution_helper.tpl`

文件最终由 section planner 决定顺序，再逐块渲染。

## 类图

```mermaid
classDiagram
  class Om2GenerationPipeline {
    +Build(model) Program
  }

  class ModelSemanticAnalyzer {
    +Analyze(model) ModelCodegenContext
  }

  class SectionTemplateRepository {
    +Get(section_id) string
  }

  class FileAssembler {
    +Assemble(file_kind, ctx) string
  }

  class SectionPlanner {
    +Plan(file_kind, ctx) SectionPlan
  }

  class SectionRenderer {
    +Render(section_template, section_model) string
  }

  class TaskFragmentCollector {
    +Collect(ctx) TaskFragmentModel
  }

  Om2GenerationPipeline --> ModelSemanticAnalyzer
  Om2GenerationPipeline --> FileAssembler
  FileAssembler --> SectionPlanner
  FileAssembler --> SectionTemplateRepository
  FileAssembler --> SectionRenderer
  FileAssembler --> TaskFragmentCollector
```

## 时序图

```mermaid
sequenceDiagram
  participant P as Om2GenerationPipeline
  participant A as ModelSemanticAnalyzer
  participant F as FileAssembler
  participant SP as SectionPlanner
  participant TR as SectionTemplateRepository
  participant SR as SectionRenderer

  P->>A: Analyze(model)
  A-->>P: ModelCodegenContext
  loop 每个输出文件
    P->>F: Assemble(file_kind, ctx)
    F->>SP: Plan sections(file_kind, ctx)
    SP-->>F: 有序的 section plan
    loop 每个 section
      F->>TR: Get(section_id)
      TR-->>F: section 模板
      F->>SR: Render(section, section model)
      SR-->>F: section 内容
    end
    F-->>P: 文件内容
  end
```

## 优点

- 模块化程度最高
- 复杂动态逻辑可以拆得很细
- 便于复用共同 section

## 缺点

- 架构复杂度最高
- 模板数量会变多
- 追踪一个输出文件的最终内容会更绕
- 很容易做过度设计

## 适用性判断

如果未来 OM2 codegen 还会继续扩张，且团队愿意建设一个更“框架化”的 codegen 基础设施，这个方案长期可维护性最好。

## 兼容性策略

- 明确每个文件的 section 顺序契约
- 对 section 输出增加更细粒度测试
- 严格约束 section 间依赖，避免渲染顺序漂移

## 主要风险

- 当前模块规模未必值得上这么重的架构
- 团队心智负担较高
- 调试内容差异时，需要跨多个模板跳转

## 方案三：混合式方案（推荐）

## 核心思想

文件级模板负责整体骨架，复杂动态区域再局部使用片段 renderer 或小模板。业务逻辑先生成中间 document model，最后统一渲染。

这是方案一和方案二的折中：

- 保留“一个文件一个 owner”的清晰性
- 对复杂动态区做局部细分
- 避免把系统做成过重的模板框架

## 类图

```mermaid
classDiagram
  class Om2Codegen {
    +Om2CodegenAndCompile(model, output_files)
  }

  class Om2DocumentBuilder {
    +Build(model) Om2DocumentModel
  }

  class Om2DocumentModel {
    +interface_header InterfaceFileModel
    +resources_source ResourcesFileModel
    +kernel_registry_source KernelRegistryFileModel
    +load_and_run_source LoadRunFileModel
    +args_manager_source ArgsManagerFileModel
    +makefile MakefileModel
  }

  class FileTemplateRenderer {
    +Render(file_model) string
  }

  class TaskFragmentRenderer {
    +RenderLaunchStatements(model) string
    +RenderHelperImpls(model) string
  }

  class KernelRegistryAnalyzer
  class ArgsTableAnalyzer
  class ResourceAnalyzer
  class TaskExecutionAnalyzer

  Om2Codegen --> Om2DocumentBuilder
  Om2DocumentBuilder --> KernelRegistryAnalyzer
  Om2DocumentBuilder --> ArgsTableAnalyzer
  Om2DocumentBuilder --> ResourceAnalyzer
  Om2DocumentBuilder --> TaskExecutionAnalyzer
  Om2DocumentBuilder --> Om2DocumentModel
  Om2Codegen --> FileTemplateRenderer
  FileTemplateRenderer --> TaskFragmentRenderer
```

## 时序图

```mermaid
sequenceDiagram
  participant O as Om2Codegen
  participant B as Om2DocumentBuilder
  participant K as KernelRegistryAnalyzer
  participant G as ArgsTableAnalyzer
  participant R as ResourceAnalyzer
  participant T as TaskExecutionAnalyzer
  participant F as FileTemplateRenderer

  O->>B: Build(model)
  B->>K: Analyze kernel registration
  K-->>B: KernelRegistryModel
  B->>G: Analyze args table
  G-->>B: ArgsTableModel
  B->>R: Analyze resources
  R-->>B: ResourceModel
  B->>T: Analyze tasks
  T-->>B: TaskExecutionModel
  B-->>O: Om2DocumentModel
  loop 每个输出文件
    O->>F: Render(file model)
    F-->>O: 文件内容
  end
```

## 关键设计点

### 1. 明确分两阶段

#### 语义阶段

先生成中间模型，例如：

- `KernelRegistryModel`
- `ArgsTableModel`
- `ResourceModel`
- `TaskExecutionModel`

这一步不直接拼 C++ 字符串。

#### 渲染阶段

由文件 renderer 根据模板和中间模型生成最终文本，再包装到 `RAW_CODE_STMT`。

### 2. 文件 owner 唯一

每个输出文件只允许一个 file renderer 决定最终 section 顺序。

### 3. Task generator 不再直接写文件

当前 task generator 最大的问题之一，是它知道 task 语义，又直接知道某个文件应该插入什么代码。

重构后建议改成：

- task generator / task contributor 只负责产出 task fragment model
- file renderer 或 task fragment renderer 决定这些 fragment 如何落到目标文件中

### 4. 静态骨架模板化，复杂动态片段局部渲染

比如：

- 文件头
- namespace
- class 骨架
- helper struct / helper function 外壳

放到文件级模板里；

而：

- task launch 语句
- args 组装代码
- AICPU 特殊片段

则交给 fragment renderer。

## 优点

- 简单度和可维护性的平衡最好
- 非常贴合当前模块规模
- 能直接解决你提出的两类痛点
- 迁移可以渐进进行
- 不容易走到过度设计

## 缺点

- 比纯文件级模板多一层中间模型设计工作
- 比纯模板方案需要更多边界管理
- 需要持续约束语义逻辑不要重新跑回 renderer

## 为什么推荐方案三

### 不推荐只做方案一的原因

方案一虽然能解决文件级分散问题，但复杂文件会很快演化成“大模板 + 大占位块”，问题只是换一种形式存在。

### 不推荐方案二的原因

方案二过重，当前模块规模和短期收益不匹配，容易把重构做成平台建设。

### 推荐方案三的原因

方案三兼顾：

- 文件级 owner 清晰
- 业务与渲染解耦
- 模板化表达静态代码
- 对复杂动态段仍保留足够的局部抽象能力

这是当前最稳妥、收益最高、风险最可控的选择。

## 推荐方案的详细架构

### 推荐组件划分

#### 1. 语义分析层

- `Om2DocumentBuilder`
  - 顶层协调器
  - 汇总所有 analyzer 的输出

- `KernelRegistryAnalyzer`
  - 分析 kernel 注册相关信息

- `ArgsTableAnalyzer`
  - 产出 args table 布局

- `ResourceAnalyzer`
  - 分析 runtime resource 需求

- `TaskExecutionAnalyzer`
  - 遍历 task_def
  - 聚合 task fragment

#### 2. 渲染层

- `FileTemplateRepository`
  - 保存文件级模板

- `Om2FileRenderer`
  - 每个输出文件一个 render 入口

- `TaskFragmentRenderer`
  - 专门负责复杂动态片段的文本渲染

#### 3. Task 适配层

task generator 不再直接向 `Program[file]` 塞节点，而是产出结构化 fragment，例如：

- `TaskLaunchFragment`
- `TaskHelperFragment`
- `TaskArgsFragment`

## 推荐类图

```mermaid
classDiagram
  class Om2Codegen {
    +Om2CodegenAndCompile(model, output_files)
  }

  class Om2DocumentBuilder {
    +Build(model) Om2DocumentModel
  }

  class Om2DocumentModel

  class KernelRegistryAnalyzer
  class ArgsTableAnalyzer
  class ResourceAnalyzer
  class TaskExecutionAnalyzer

  class TaskFragmentContributor {
    <<interface>>
    +AnalyzeTask(task_ctx) TaskFragmentBundle
  }

  class Om2FileRenderer {
    +RenderInterface(model) string
    +RenderResources(model) string
    +RenderKernelRegistry(model) string
    +RenderLoadAndRun(model) string
    +RenderArgsManager(model) string
    +RenderMakefile(model) string
  }

  class FileTemplateRepository
  class TaskFragmentRenderer

  Om2Codegen --> Om2DocumentBuilder
  Om2DocumentBuilder --> KernelRegistryAnalyzer
  Om2DocumentBuilder --> ArgsTableAnalyzer
  Om2DocumentBuilder --> ResourceAnalyzer
  Om2DocumentBuilder --> TaskExecutionAnalyzer
  TaskExecutionAnalyzer --> TaskFragmentContributor
  Om2Codegen --> Om2FileRenderer
  Om2FileRenderer --> FileTemplateRepository
  Om2FileRenderer --> TaskFragmentRenderer
```

## 文件 owner 设计

| 输出文件 | 最终 owner |
|---|---|
| `<model>_interface.h` | Interface renderer |
| `<model>_resources.cpp` | Resources renderer |
| `<model>_kernel_reg.cpp` | Kernel registry renderer |
| `<model>_load_and_run.cpp` | Load/Run renderer |
| `<model>_args_manager.cpp` | Args manager renderer |
| `Makefile` | Makefile renderer |

这意味着：

- 数据来源可以很多
- 但文件最终排版和 section 顺序只能由一个地方负责

## 兼容性设计

### 生成结果兼容

需要保持：

- 文件名不变
- namespace 布局不变
- helper 函数顺序尽量不变
- task 分发顺序不变
- kernel 注册顺序不变
- args offset / io offset 不变

### 外部接口兼容

短期建议保持 `Om2Codegen` 对外入口不变。

`ProgramGenerator` 可以：

- 迁移期先保留为 facade
- 最终视情况移除

### 测试兼容

现有 `program_generator_unittest.cc` 继续作为主回归基线，同时补强：

- 文件级内容校验
- 中间模型测试
- fragment renderer 测试

## 软件设计需要重点考虑的问题

### 1. 兼容性

这是第一优先级。内部怎么重构都可以，但生成结果不能漂。

### 2. 可迁移性

必须支持分阶段迁移，不能要求一次性把所有文件全部切完。

### 3. 可调试性

重构后，开发者应当能快速回答三个问题：

1. 某段输出代码属于哪个文件 owner
2. 它对应哪个语义对象
3. 最终是由哪个 renderer 拼出来的

### 4. 可测试性

语义分析结果必须能单测，不应只能通过最终字符串比对间接验证。

### 5. 可扩展性

未来如果新增新的输出文件、task 类型或复杂动态区，不应再次回到“直接散落拼字符串”的老路。

### 6. 成本可控

不能为了结构完美把系统抽象得过头。设计必须服务于当前 OM2 codegen 的痛点，而不是做一个通用 codegen 框架。

## 验证策略

### 验证分层

1. 语义层测试
   - registration records
   - args info
   - runtime resource facts
   - task fragment 结构

2. 渲染层测试
   - 模板占位替换
   - section 顺序
   - 动态片段输出

3. 文件级 golden 测试
   - 与当前输出保持一致

4. 端到端 codegen 测试
   - 生成文件齐全
   - 编译路径与运行行为不变

## 迁移策略

### 阶段 1：先稳住基线

- 扩充当前 UT
- 明确文件内容看护边界
- 固化顺序敏感项

### 阶段 2：先引入中间模型，不切渲染

- 增加 analyzers 和 document model
- 先复用旧逻辑提供数据
- 输出仍走旧路径

### 阶段 3：优先迁移简单文件

- `Makefile`
- interface header
- resources source

### 阶段 4：迁移中等复杂度文件

- args manager
- kernel registry

### 阶段 5：最后迁移 `load_and_run`

它耦合最重，必须最后处理。

### 阶段 6：收敛旧路径

- 把 `ProgramGenerator` 收缩成 facade，或者彻底移除
- 删除原先直接拼装文件的散落逻辑

## 对 ProgramGenerator 的设计判断

`ProgramGenerator` 不应再被视为必须保留的架构中心。

### 可接受的两个终态

#### 终态 A：保留 ProgramGenerator，但只做 facade

优点：

- 对现有测试和调用方冲击小
- 迁移成本最低

缺点：

- 旧名字会继续存在，容易让后续维护者误以为它仍然承担核心逻辑

#### 终态 B：最终移除 ProgramGenerator

由：

- `Om2DocumentBuilder`
- `Om2FileRenderer`
- `Om2GenerationPipeline`

直接组成新主流程。

优点：

- 架构表达更清晰

缺点：

- 迁移期成本更高

### 建议

迁移期采用终态 A，稳定后再考虑演进到终态 B。

## 最终推荐

推荐采用 **方案三：混合式方案**：

- 文件级模板负责整体骨架
- 中间 document model 承载业务处理结果
- 局部 fragment renderer 负责复杂动态段
- 最终继续落到 `RAW_CODE_STMT`
- 以兼容性和渐进迁移为第一原则

这是当前最贴合 OM2 codegen 现状与重构诉求的方案。

## 后续落地时还需要确认的问题

1. 模板是放成编译期字符串常量，还是外部 `.tpl` 文件
2. `ProgramGenerator` 是否在第一阶段就下线，还是先保留 facade
3. 第一批试点文件从哪个开始更合适：
   - `Makefile`
   - interface header
   - resources source

