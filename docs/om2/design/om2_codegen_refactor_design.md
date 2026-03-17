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

### 7.1 逻辑分层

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

### 7.2 核心职责边界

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

以下为建议的数据结构示意，字段可在实现期裁剪。

```cpp
struct KernelBinaryRecord {
  std::string kernel_name;
  std::string bin_file_name;
  std::string magic_type;
  bool is_aicpu = false;
};

struct TaskLaunchRecord {
  ModelTaskType task_type;
  int64_t op_index = -1;
  uint32_t stream_id = 0;
  std::string task_symbol;
  std::string args_symbol;
  std::vector<std::string> setup_statements;
  std::vector<std::string> launch_statements;
};

struct ArgsEntryRecord {
  int64_t op_index = -1;
  size_t args_size = 0;
  std::vector<std::string> io_addr_setup;
  std::vector<std::string> ext_info_setup;
};

struct Om2FileModel {
  std::string model_name;
  std::vector<std::string> includes;
  std::vector<std::string> static_fragments;
  std::vector<std::string> dynamic_sections;
};

struct Om2Document {
  std::string model_name;
  Om2RuntimeParam runtime_param;
  ArgsInfo args_info;
  std::vector<KernelBinaryRecord> kernel_records;
  std::vector<TaskLaunchRecord> task_launches;
  std::vector<ArgsEntryRecord> args_entries;
  std::set<int64_t> model_io_offsets;
};
```

设计原则：

1. 中间模型只描述语义结果，不保存 AST 类型。
2. 中间模型中的动态代码允许以“小片段字符串数组”形式存在，但必须先语义收口再渲染。
3. 文件模型与业务模型分离，避免一个结构同时承担两种职责。

## 8. 推荐方案中的模板与静态片段设计

### 9.1 资产类型划分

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
  interface_header.tpl
  resources_source.tpl
  kernel_reg_source.tpl
  args_manager_source.tpl
  load_and_run_source.tpl
  common_helpers.inc
  aicpu_ext_info_helpers.inc
  kernel_reg_helpers.inc
```

### 9.2 模板粒度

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

### 9.3 资产装载方式

推荐采用“**构建期转 raw string**”的方式，而不是运行时读文件。

原因：

1. 避免运行时文件路径管理问题。
2. 避免 UT 依赖模板文件部署位置。
3. 与自动融合收编静态片段的方式一致，更稳健。

但 OM2 不需要自动融合那种 registry，只需要一个轻量 `AssetRepository` 即可。

伪代码示意：

```cpp
enum class AssetId {
  kInterfaceHeaderTpl,
  kResourcesSourceTpl,
  kKernelRegSourceTpl,
  kArgsManagerSourceTpl,
  kLoadAndRunSourceTpl,
  kCommonHelpersInc,
  kAicpuExtInfoHelpersInc,
  kKernelRegHelpersInc,
};

class AssetRepository {
 public:
  const std::string &Get(AssetId id) const;
};
```

## 9. 推荐方案中的业务分析层设计

### 10.1 核心思想

业务分析层只回答一个问题：**最终需要生成哪些语义元素**。

它不负责：

1. 输出文件整体排版。
2. 静态代码骨架。
3. 文件写出细节。

### 10.2 建议的分析器拆分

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
    class ArgsTableAnalyzer {
      +AnalyzeArgsEntries(...)
    }
    class TaskLaunchAnalyzer {
      +AnalyzeTaskLaunches(...)
    }
    class TaskCodeContributor {
      +Contribute(...)
    }

    Om2DocumentBuilder --> ResourceAnalyzer
    Om2DocumentBuilder --> KernelRegistryAnalyzer
    Om2DocumentBuilder --> ArgsTableAnalyzer
    Om2DocumentBuilder --> TaskLaunchAnalyzer
    TaskLaunchAnalyzer --> TaskCodeContributor
```

### 10.3 与现有 `TaskCodeGenerator` 的关系

现有 `TaskCodeGenerator` 不建议一步删除，而建议先转型为 **TaskCodeContributor**：

1. 第一阶段继续复用其 task type 分发能力。
2. 但其输出从“直接拼接整文件代码”改为“产出任务语义片段或 section model”。
3. 逐步收敛为只生成与 task 相关的动态 section 数据。

伪代码示意：

```cpp
struct TaskSectionContribution {
  int64_t op_index = -1;
  std::vector<std::string> args_setup_code;
  std::vector<std::string> dist_code;
  std::vector<std::string> dist_impl_code;
};

class TaskCodeContributor {
 public:
  virtual Status Contribute(const TaskAnalyzeContext &ctx,
                            TaskSectionContribution &out) = 0;
};
```

## 10. 推荐方案中的渲染层设计

### 11.1 文件渲染器划分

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

### 11.2 Fragment renderer 的使用原则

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
};

class LoadAndRunSourceRenderer {
 public:
  std::string Render(const Om2Document &doc) const {
    TemplateData data;
    data["interface_header"] = doc.model_name + "_interface.h";
    data["common_helpers"] = assets_.Get(AssetId::kCommonHelpersInc);
    data["aicpu_helpers"] = assets_.Get(AssetId::kAicpuExtInfoHelpersInc);
    data["run_impl"] = fragment_renderer_.RenderRunImpl(doc);
    return template_renderer_.Render(assets_.Get(AssetId::kLoadAndRunSourceTpl), data);
  }
};
```

### 11.3 为什么不能只做 `ReplaceAll`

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

### 13.1 总体时序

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

### 13.2 任务代码生成时序

```mermaid
sequenceDiagram
    participant Builder as TaskLaunchAnalyzer
    participant Contributor as TaskCodeContributor
    participant Doc as Om2Document
    participant Renderer as LoadAndRunFragmentRenderer

    Builder->>Contributor: Contribute(task_def, op_desc, runtime_ctx)
    Contributor-->>Builder: TaskSectionContribution
    Builder-->>Doc: append task_launches / args_entries
    Renderer->>Doc: read task_launches
    Renderer-->>Renderer: render setup + launch statements
```

## 13. 关键伪代码

### 14.1 入口流程伪代码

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

### 14.2 文档模型构建伪代码

```cpp
Status Om2DocumentBuilder::Build(const GeModelPtr &ge_model, Om2Document &doc) {
  GE_ASSERT_NOTNULL(ge_model);
  doc.model_name = ge_model->GetName();

  GE_ASSERT_SUCCESS(runtime_analyzer_.Analyze(ge_model, doc.runtime_param));
  GE_ASSERT_SUCCESS(resource_analyzer_.Analyze(ge_model, doc));
  GE_ASSERT_SUCCESS(kernel_registry_analyzer_.Analyze(ge_model, doc.kernel_records));
  GE_ASSERT_SUCCESS(args_table_analyzer_.Analyze(ge_model, doc.args_entries));
  GE_ASSERT_SUCCESS(task_launch_analyzer_.Analyze(ge_model, doc.task_launches));

  return SUCCESS;
}
```

### 14.3 任务 contributor 伪代码

```cpp
Status KernelTaskCodeContributor::Contribute(const TaskAnalyzeContext &ctx,
                                             TaskSectionContribution &out) {
  out.op_index = ParseOpIndex(ctx.task_def);

  LaunchConfig config;
  GE_ASSERT_SUCCESS(BuildLaunchConfig(ctx.op_desc, ctx.task_def, config));

  out.args_setup_code.push_back("  auto args_ptr = args_table_.GetArgs(...);");
  out.args_setup_code.push_back(RenderIoAddrSetup(config));
  out.args_setup_code.push_back(RenderExtInfoSetup(config));

  out.dist_code.push_back(RenderLaunchCall(config));
  out.dist_impl_code.push_back(RenderDistributionImpl(config));

  return SUCCESS;
}
```

### 14.4 文件渲染伪代码

```cpp
std::string KernelRegSourceRenderer::Render(const Om2Document &doc) const {
  TemplateData data;
  data["interface_header"] = doc.model_name + "_interface.h";
  data["kernel_reg_helpers"] = assets_.Get(AssetId::kKernelRegHelpersInc);
  data["register_impl"] = fragment_renderer_.RenderRegisterImpl(doc.kernel_records);
  return template_renderer_.Render(
      assets_.Get(AssetId::kKernelRegSourceTpl), data);
}
```

## 14. 文件与类的建议拆分

以下为建议的目标结构，命名可在实施期按仓现有规范微调：

```text
base/common/om2/codegen/
  assets/
    interface_header.tpl
    resources_source.tpl
    kernel_reg_source.tpl
    args_manager_source.tpl
    load_and_run_source.tpl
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
    args_table_analyzer.h
    args_table_analyzer.cc
    task_launch_analyzer.h
    task_launch_analyzer.cc

  render/
    asset_repository.h
    asset_repository.cc
    template_renderer.h
    template_renderer.cc
    ast_lowering.h
    ast_lowering.cc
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

### 16.1 产物兼容性

本次重构优先保证：

1. 输出文件名称不变。
2. 输出文件顺序不变。
3. 关键函数签名不变。
4. 静态 helper 文本尽量保持一致。
5. task launch、args、resource 生成顺序不变。

### 16.2 内部接口兼容性

内部接口允许调整，包括：

1. `ProgramGenerator` 可退化为 facade。
2. `TaskCodeGenerator` 可逐步迁移为 contributor。
3. 新增 `Om2DocumentBuilder` 和各类 renderer。

### 16.3 迁移兼容策略

推荐采用“双轨比较”的迁移方式：

1. 新旧实现并存一段时间。
2. 对同一个 `GeModel` 生成两份文本结果。
3. 在 UT 中做 diff 或关键片段比对。

## 16. 错误处理设计

### 17.1 Builder 层

Builder 层错误应聚焦语义问题：

1. 模型信息不全。
2. task 不支持。
3. op index 解析失败。
4. ext info/args 解析失败。

### 17.2 Renderer 层

Renderer 层错误应聚焦渲染问题：

1. 缺失必须模板变量。
2. 缺失静态片段。
3. 模型字段不满足渲染前提。

### 17.3 Lowering 层

Lowering 层只做薄转换，应尽量不引入复杂失败点。

## 17. 测试与验证策略

### 18.1 回归测试

必须保留并强化：

1. `program_generator_unittest.cc` 现有用例。
2. 关键输出文件的 golden string 比对。

### 18.2 新增测试建议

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

### 18.3 验证优先级

优先保证：

1. `load_and_run.cpp`
2. `kernel_reg.cpp`
3. `args_manager.cpp`

这三类文件最能体现设计收益，也最容易出现回归。

## 18. 风险分析

### 19.1 风险一：模板化过度

若将复杂动态逻辑强行塞入模板变量，最终只会形成新的字符串拼接地狱。

应对：

1. 模板只负责骨架。
2. fragment renderer 负责动态复杂区。

### 19.2 风险二：模型字段设计不稳

若中间模型直接混入过多文本字段，可能失去分析层价值。

应对：

1. 优先存语义字段。
2. 只有 task 级复杂动态代码允许先以小片段字符串承载。

### 19.3 风险三：迁移过程中文本顺序变化

即使语义正确，输出文本顺序变化也可能导致 UT 失败。

应对：

1. 首批迁移严格对齐旧实现顺序。
2. 每迁一个文件都做产物对比。

### 19.4 风险四：静态资产部署方式不稳

若运行时读取模板文件，UT 和部署环境容易脆弱。

应对：

1. 优先采用构建期转 raw string。
2. 不引入运行时路径依赖。

## 19. 最终结论

本次 OM2 codegen 重构的推荐方向是：

1. 采用“**文档模型 + 文件级模板 + 静态片段资产 + fragment renderer + 文件写出层**”的混合式方案。
2. 轻量借鉴自动融合“收编静态代码片段”的方式，但不引入其注册驱动架构。
3. 逐步把 `ProgramGenerator` 从“业务分析 + 文件组装 + 字符串拼接中心”重构为更薄的协调层，最终由 `Om2DocumentBuilder` 与各 `FileRenderer` 分担职责。
4. 全过程以产物兼容性和 UT 看护为第一优先级。

该方案能在去除 AST 中转层后，进一步降低 OM2 codegen 的概念复杂度，并提升可维护性、可演进性和可验证性。
