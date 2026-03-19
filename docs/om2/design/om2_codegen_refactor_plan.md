# OM2 Codegen Refactor Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不改变 OM2 codegen 产物行为的前提下，将 `base/common/om2/codegen` 重构为“业务分析层 + 文件渲染层 + 静态资产层 + 文件写出层”的轻量架构。

**Architecture:** 先引入中间模型 `Om2Document` 和文件渲染器，静态骨架与公共 helper 从 C++ 字符串拼接中剥离成 `templates/` 与 `snippets/` 两类资产，task 级 handler 负责 `Contribute + Render` 两个入口，最终直接写出文件文本。

**Tech Stack:** C++, CMake, raw string asset generation, file writer, unit tests

---

## Chunk 1: 基线与资产机制

### Task 1: 建立基线和目标文件清单

**Files:**
- Modify: `base/common/om2/codegen/program_generator.h`
- Modify: `base/common/om2/codegen/program_generator.cc`
- Test: `base/common/om2/codegen/program_generator_unittest.cc`

- [ ] **Step 1: 盘点当前各输出文件的生成入口**

记录以下映射：

- `interface.h`
- `resources.cpp`
- `kernel_reg.cpp`
- `args_manager.cpp`
- `load_and_run.cpp`

输出物应包含：

```text
file -> ProgramGenerator method -> helper methods -> task generator dependencies
```

- [ ] **Step 2: 标记高风险文本顺序点**

重点记录：

- include 顺序
- helper function 顺序
- task distribution 顺序
- args table 条目顺序

- [ ] **Step 3: 为现有 UT 增加必要的结果注释或 case 说明**

目标：明确哪些用例是文本兼容性基线。

额外要求：

1. 将 `kernel_reg.cpp` 和 `args_manager.cpp` 的 golden string 断言明确标记为基线看护点。
2. 如有必要，将当前混合断言 case 拆分为更细粒度的独立 case，但不以“重写测试结构”为本阶段目标。

- [ ] **Step 4: 运行基线测试**

Run: `ctest -R program_generator --output-on-failure`

Expected: 当前 UT 通过，或至少确认失败项与本次重构无关。

- [ ] **Step 5: 提交基线准备**

```bash
git add base/common/om2/codegen/program_generator.h \
        base/common/om2/codegen/program_generator.cc \
        base/common/om2/codegen/program_generator_unittest.cc
git commit -m "test: capture om2 codegen baseline expectations"
```

### Task 2: 引入静态资产构建机制

**Files:**
- Create: `base/common/om2/codegen/assets/CMakeLists.txt`
- Create: `base/common/om2/codegen/assets/README.md`
- Create: `base/common/om2/codegen/assets/snippets/common_helpers.inc`
- Create: `base/common/om2/codegen/assets/snippets/aicpu_ext_info_helpers.inc`
- Create: `base/common/om2/codegen/assets/snippets/kernel_reg_helpers.inc`
- Modify: `base/common/om2/codegen/CMakeLists.txt`

- [ ] **Step 1: 新建 `assets/templates` 和 `assets/snippets` 目录以及 README**

README 说明：

1. `templates/` 下只放整文件模板。
2. `snippets/` 下只放静态代码片段。
3. 构建期转为 raw string header。

- [ ] **Step 2: 先抽取三类稳定静态 helper**

建议首批抽取：

1. kernel register 公共 helper
2. AICPU ext info helper
3. 公共 check / small helper

- [ ] **Step 3: 在 CMake 中加入 raw string 生成规则**

生成逻辑参考自动融合，但不做 registry，只做编译期字符串头。

伪代码：

```cmake
foreach(asset ${om2_codegen_assets})
  get_filename_component(name_part ${asset} NAME_WLE)
  set(out "${name_part}_asset_str.h")
  add_custom_command(
    OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/${out}
    COMMAND cat ${asset}
            | sed "'1i\\R\"===('"
            | sed "'$$a\\)===\"'"
            > ${CMAKE_CURRENT_BINARY_DIR}/${out}
    DEPENDS ${asset}
  )
endforeach()
```

- [ ] **Step 4: 验证生成头文件存在**

Run: `cmake --build <build-dir> --target <om2_codegen_target>`

Expected: 生成对应 `*_asset_str.h`

- [ ] **Step 5: 提交资产机制**

```bash
git add base/common/om2/codegen/assets \
        base/common/om2/codegen/CMakeLists.txt
git commit -m "refactor: add om2 codegen asset generation"
```

## Chunk 2: 中间模型与资产访问层

### Task 3: 引入 `Om2Document` 中间模型

**Files:**
- Create: `base/common/om2/codegen/analysis/om2_document.h`
- Create: `base/common/om2/codegen/analysis/om2_document.cc`
- Modify: `base/common/om2/codegen/CMakeLists.txt`
- Test: `base/common/om2/codegen/program_generator_unittest.cc`

- [ ] **Step 1: 定义最小 `Om2Document` 结构**

首批只包含：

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

- [ ] **Step 2: 保持字段最小可用**

不要一次引入全部潜在字段，优先覆盖：

1. kernel reg
2. args manager
3. load and run

- [ ] **Step 3: 为中间模型加基础构造/清理接口**

目标是让 builder 和 renderer 都不需要感知 `ProgramGenerator` 细节。

- [ ] **Step 4: 为中间模型添加最小 UT**

测试点：

1. 默认值可用
2. 关键字段可赋值
3. 不依赖任何 AST 类型

- [ ] **Step 5: 提交中间模型**

```bash
git add base/common/om2/codegen/analysis/om2_document.h \
        base/common/om2/codegen/analysis/om2_document.cc \
        base/common/om2/codegen/CMakeLists.txt \
        base/common/om2/codegen/program_generator_unittest.cc
git commit -m "refactor: add om2 codegen document model"
```

### Task 4: 引入 `AssetRepository`

**Files:**
- Create: `base/common/om2/codegen/render/asset_repository.h`
- Create: `base/common/om2/codegen/render/asset_repository.cc`
- Modify: `base/common/om2/codegen/CMakeLists.txt`
- Test: `base/common/om2/codegen/program_generator_unittest.cc`

- [ ] **Step 1: 定义 `TemplateId` 与 `SnippetId`**

首批先接入 snippet，模板稍后接入：

```cpp
enum class SnippetId {
  kCommonHelpers,
  kAicpuExtInfoHelpers,
  kKernelRegHelpers,
};
```

- [ ] **Step 2: 在 `asset_repository.cc` 中 include 生成的 raw string 头**

示意：

```cpp
const std::string kCommonHelpers = {
#include "common_helpers_asset_str.h"
};
```

- [ ] **Step 3: 实现 `GetSnippet(SnippetId)`**

要求：

1. 返回稳定引用。
2. 未知 `SnippetId` 明确报错。

- [ ] **Step 4: 增加最小 UT**

测试点：

1. 能取到非空字符串。
2. 指定 helper 中包含预期标识。

- [ ] **Step 5: 提交资产访问层**

```bash
git add base/common/om2/codegen/render/asset_repository.h \
        base/common/om2/codegen/render/asset_repository.cc \
        base/common/om2/codegen/CMakeLists.txt \
        base/common/om2/codegen/program_generator_unittest.cc
git commit -m "refactor: add om2 codegen asset repository"
```

## Chunk 3: 轻量模板层与文件写出层

### Task 5: 引入 `TemplateRenderer`

**Files:**
- Create: `base/common/om2/codegen/render/template_renderer.h`
- Create: `base/common/om2/codegen/render/template_renderer.cc`
- Test: `base/common/om2/codegen/program_generator_unittest.cc`

- [ ] **Step 1: 定义模板数据接口**

```cpp
using TemplateData = std::unordered_map<std::string, std::string>;
```

- [ ] **Step 2: 实现最小模板渲染**

只支持：

1. `{{name}}` 形式变量
2. 缺失变量报错
3. 渲染后残留占位符报错

说明：

1. 本轮先沿用 `{{name}}` 定界符，不为潜在多语言扩展提前引入更重的模板语法。
2. 若后续出现真实冲突案例，再统一引入转义约定或替换定界符。

- [ ] **Step 3: 编写模板渲染单测**

测试点：

1. 基本替换
2. 缺失变量失败
3. 多变量替换
4. 未消费占位符失败

- [ ] **Step 4: 确认上层不直接调用 `ReplaceAll`**

目标：上层只暴露 `Render(tpl, data)`。

- [ ] **Step 5: 提交模板层**

```bash
git add base/common/om2/codegen/render/template_renderer.h \
        base/common/om2/codegen/render/template_renderer.cc \
        base/common/om2/codegen/program_generator_unittest.cc
git commit -m "refactor: add om2 codegen template renderer"
```

### Task 6: 引入 `ProgramWriter`

**Files:**
- Create: `base/common/om2/codegen/render/program_writer.h`
- Create: `base/common/om2/codegen/render/program_writer.cc`
- Test: `base/common/om2/codegen/program_generator_unittest.cc`

- [ ] **Step 1: 定义 `GeneratedFile` 与 `WriteFiles`**

功能：

1. 输入完整文件文本。
2. 按目标文件名写出。
3. 返回最终输出路径。

- [ ] **Step 2: 支持稳定写出顺序**

必要时按 `GeneratedFileIndex` 或调用顺序写出，保证结果稳定。

- [ ] **Step 3: 增加最小 UT**

测试点：

1. 多个文件文本写出成功。
2. 输出路径集合符合预期。
3. 文件内容与输入一致。

- [ ] **Step 4: 在入口路径上接线验证**

先只在新方案入口上使用 `ProgramWriter`，不保留额外中转。

- [ ] **Step 5: 提交文件写出层**

```bash
git add base/common/om2/codegen/render/program_writer.h \
        base/common/om2/codegen/render/program_writer.cc \
        base/common/om2/codegen/program_generator_unittest.cc
git commit -m "refactor: add om2 codegen program writer"
```

## Chunk 4: 文件级模板与 renderer 骨架

### Task 7: 建立文件级模板

**Files:**
- Create: `base/common/om2/codegen/assets/templates/interface_header.tpl`
- Create: `base/common/om2/codegen/assets/templates/resources_source.tpl`
- Create: `base/common/om2/codegen/assets/templates/kernel_reg_source.tpl`
- Create: `base/common/om2/codegen/assets/templates/args_manager_source.tpl`
- Create: `base/common/om2/codegen/assets/templates/load_and_run_source.tpl`
- Modify: `base/common/om2/codegen/assets/CMakeLists.txt`

- [ ] **Step 1: 提炼五类文件的固定骨架**

每个模板中只保留：

1. include 区
2. namespace 区
3. helper 区占位
4. 主实现区占位

- [ ] **Step 2: 避免在模板中写复杂逻辑**

规则：

1. 模板无循环。
2. 模板无条件。
3. 模板只做骨架与占位。

- [ ] **Step 3: 将模板也纳入 raw string 生成**

生成例如：

- `interface_header_asset_str.h`
- `load_and_run_source_asset_str.h`

- [ ] **Step 4: 更新 `TemplateId` / `SnippetId` 与 `AssetRepository`**

加入模板资源访问。

- [ ] **Step 5: 提交模板骨架**

```bash
git add base/common/om2/codegen/assets \
        base/common/om2/codegen/render/asset_repository.*
git commit -m "refactor: add om2 codegen file templates"
```

### Task 8: 建立文件 renderer 骨架类

**Files:**
- Create: `base/common/om2/codegen/render/interface_header_renderer.h`
- Create: `base/common/om2/codegen/render/interface_header_renderer.cc`
- Create: `base/common/om2/codegen/render/resources_source_renderer.h`
- Create: `base/common/om2/codegen/render/resources_source_renderer.cc`
- Create: `base/common/om2/codegen/render/kernel_reg_source_renderer.h`
- Create: `base/common/om2/codegen/render/kernel_reg_source_renderer.cc`
- Create: `base/common/om2/codegen/render/args_manager_source_renderer.h`
- Create: `base/common/om2/codegen/render/args_manager_source_renderer.cc`
- Create: `base/common/om2/codegen/render/load_and_run_source_renderer.h`
- Create: `base/common/om2/codegen/render/load_and_run_source_renderer.cc`

- [ ] **Step 1: 为每个 renderer 定义统一接口**

```cpp
class XxxRenderer {
 public:
  std::string Render(const Om2Document &doc) const;
};
```

- [ ] **Step 2: 在首版中仅返回模板骨架**

先不替换全部动态逻辑，保证类结构站稳。

- [ ] **Step 3: 为每个 renderer 增加最小测试**

测试点：

1. 模板加载成功
2. 基本变量替换成功

- [ ] **Step 4: 提交 renderer 骨架**

```bash
git add base/common/om2/codegen/render \
        base/common/om2/codegen/program_generator_unittest.cc
git commit -m "refactor: add om2 file renderer skeletons"
```

## Chunk 5: 文档构建器与任务贡献层

### Task 9: 建立 `Om2DocumentBuilder`

**Files:**
- Create: `base/common/om2/codegen/analysis/om2_document_builder.h`
- Create: `base/common/om2/codegen/analysis/om2_document_builder.cc`
- Modify: `base/common/om2/codegen/CMakeLists.txt`
- Test: `base/common/om2/codegen/program_generator_unittest.cc`

- [ ] **Step 1: 搬运 `ProgramGenerator::Init/PrepareGraphData/InitRuntimeParams` 的语义提取逻辑**

目标：builder 输出 `Om2Document`，而不是直接操作 `Program`。

- [ ] **Step 2: 保持字段顺序与旧实现一致**

尤其注意：

1. `op_list_`
2. `func_handle_indices_`
3. `model_io_offsets_`

- [ ] **Step 3: 为 builder 增加单测**

测试点：

1. model name
2. runtime params
3. model io offsets

- [ ] **Step 4: 提交 builder 首版**

```bash
git add base/common/om2/codegen/analysis/om2_document_builder.* \
        base/common/om2/codegen/program_generator_unittest.cc
git commit -m "refactor: add om2 document builder"
```

### Task 10: 将 `TaskCodeGenerator` 逐步转为 `TaskTypeCodegenHandler`

**Files:**
- Modify: `base/common/om2/codegen/task_code_generator/task_code_generator.h`
- Modify: `base/common/om2/codegen/task_code_generator/fe/kernel_task_code_generator.h`
- Modify: `base/common/om2/codegen/task_code_generator/fe/kernel_task_code_generator.cc`
- Modify: `base/common/om2/codegen/task_code_generator/...`（其余 task generator）

- [ ] **Step 1: 先新增语义 contribution 结构，不删除旧接口**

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
  LaunchCallSemantic launch;
  std::optional<ArgsTableEntrySemantic> args_table_entry;
};

struct FusionBoundaryTaskSemantic {
  BoundaryKind kind;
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

- [ ] **Step 2: 先在 `KernelTaskCodeGenerator` 上试点**

让其提供：

```cpp
virtual Status Contribute(const TaskAnalyzeContext &, TaskSemanticContribution &);
virtual std::string Render(const TaskSemanticContribution &, const TaskRenderContext &) const;
```

- [ ] **Step 3: contributor 内只保留业务语义构建**

要求：

1. `Contribute()` 不返回任何代码字符串。
2. `Render()` 才允许拼串。
3. `Contribute()` 只负责 stream、op_index、io 地址、ext info、args 顺序等语义信息。
4. 只把共通字段放进 `TaskSemanticHeader`，kernel/fusion/end-graph 差异字段分别进入各自 contribution。
5. `ArgsTableEntrySemantic` 由 task handler 贡献，`TaskLaunchAnalyzer` 负责聚合成全局 `ArgsTableSemantic`，不再单独做独立 analyzer。

- [ ] **Step 4: 跑现有相关 UT**

Run: `ctest -R om2 --output-on-failure`

- [ ] **Step 5: 提交 contributor 试点**

```bash
git add base/common/om2/codegen/task_code_generator
git commit -m "refactor: add task contribution interface for om2 codegen"
```

## Chunk 6: 首批文件迁移

### Task 11: 迁移 `kernel_reg.cpp`

**Files:**
- Modify: `base/common/om2/codegen/program_generator.cc`
- Modify: `base/common/om2/codegen/render/kernel_reg_source_renderer.*`
- Modify: `base/common/om2/codegen/analysis/om2_document_builder.*`
- Test: `base/common/om2/codegen/program_generator_unittest.cc`

- [ ] **Step 1: 先把 `kernel_reg` 所需数据放入 `Om2Document`**

包括：

1. kernel records
2. helper 使用信息
3. AICPU register info

- [ ] **Step 2: 用 renderer 替代 `GenKernelRegConsts/CommonFuncs/FuncsImpl/RegisterKernelsImpl` 的文本拼接**

- [ ] **Step 3: 通过 `ProgramWriter` 输出为文件文本**

- [ ] **Step 4: 对比生成结果**

建议增加调试对比：

```text
old kernel_reg output
new kernel_reg output
```

- [ ] **Step 5: 提交 `kernel_reg` 迁移**

```bash
git add base/common/om2/codegen/program_generator.cc \
        base/common/om2/codegen/render/kernel_reg_source_renderer.* \
        base/common/om2/codegen/analysis/om2_document_builder.*
git commit -m "refactor: migrate om2 kernel reg generation to renderer"
```

### Task 12: 迁移 `load_and_run.cpp`

**Files:**
- Modify: `base/common/om2/codegen/program_generator.cc`
- Modify: `base/common/om2/codegen/render/load_and_run_source_renderer.*`
- Modify: `base/common/om2/codegen/task_code_generator/...`
- Test: `base/common/om2/codegen/program_generator_unittest.cc`

- [ ] **Step 1: 抽取 `Run/RunAsync` 静态 helper**

例如：

1. memcpy helper
2. AICPU ext info helper

- [ ] **Step 2: 将动态 task 分发、args setup 走 fragment renderer**

- [ ] **Step 3: 确保 task 顺序不变**

这是最关键的文本兼容点。

- [ ] **Step 4: 运行重点 UT**

Run: `ctest -R "program_generator|om2" --output-on-failure`

- [ ] **Step 5: 提交 `load_and_run` 迁移**

```bash
git add base/common/om2/codegen/program_generator.cc \
        base/common/om2/codegen/render/load_and_run_source_renderer.* \
        base/common/om2/codegen/task_code_generator
git commit -m "refactor: migrate om2 load and run generation to renderer"
```

### Task 13: 迁移 `args_manager.cpp`

**Files:**
- Modify: `base/common/om2/codegen/program_generator.cc`
- Modify: `base/common/om2/codegen/render/args_manager_source_renderer.*`
- Modify: `base/common/om2/codegen/analysis/om2_document_builder.*`
- Test: `base/common/om2/codegen/program_generator_unittest.cc`

- [ ] **Step 1: 将 `args_manager` 所需的 args table 语义完整收口到 `Om2Document`**

重点确认：

1. args block 顺序
2. entry offset / size
3. iow 地址映射顺序

- [ ] **Step 2: 用 renderer 替代 `GenerateArgsManagerSource` 的文本拼接**

- [ ] **Step 3: 对比生成结果**

重点看护：

1. include 顺序
2. args 表定义顺序
3. helper / impl 输出顺序

- [ ] **Step 4: 运行重点 UT**

Run: `ctest -R "program_generator|om2" --output-on-failure`

- [ ] **Step 5: 提交 `args_manager` 迁移**

```bash
git add base/common/om2/codegen/program_generator.cc \
        base/common/om2/codegen/render/args_manager_source_renderer.* \
        base/common/om2/codegen/analysis/om2_document_builder.* \
        base/common/om2/codegen/program_generator_unittest.cc
git commit -m "refactor: migrate om2 args manager generation to renderer"
```

## Chunk 7: 完整接线与清理

### Task 14: 用新架构接管 `ProgramGenerator`

**Files:**
- Modify: `base/common/om2/codegen/program_generator.h`
- Modify: `base/common/om2/codegen/program_generator.cc`
- Modify: `base/common/om2/codegen/om2_codegen.cc`
- Test: `base/common/om2/codegen/program_generator_unittest.cc`

- [ ] **Step 1: 让 `ProgramGenerator` 退化为协调层**

新职责：

1. 创建 `Om2Document`
2. 调用各 renderer
3. 调用 `ProgramWriter`
4. 在本 task 中一并接管 `resources.cpp` 和 `interface.h` 的生成，不再单独设迁移 task

- [ ] **Step 2: 保留兼容 facade**

避免一次性大范围影响调用侧。

- [ ] **Step 3: 明确 AST/Emitter/CodePrinter 的退场时机**

要求写清：

1. `Program` 仅在双轨对比阶段保留，不再作为新主路径产物。
2. `CppEmitter` 与 `Om2CodePrinter` 只服务于旧路径或对比路径；当五个目标文件全部切到 renderer + `ProgramWriter` 后，从主链路退出。
3. `Om2Codegen::Om2CodegenAndCompile()` 中需要明确新旧路径切换方式，是构建开关、调试开关，还是仅在测试中保留双轨比较。

- [ ] **Step 4: 删除已废弃的直接字符串拼接辅助函数**

只删已完全迁移的逻辑。

- [ ] **Step 5: 跑全量相关测试**

Run: `ctest -R "program_generator|om2|codegen" --output-on-failure`

- [ ] **Step 6: 提交总接线**

```bash
git add base/common/om2/codegen/program_generator.h \
        base/common/om2/codegen/program_generator.cc \
        base/common/om2/codegen/om2_codegen.cc
git commit -m "refactor: wire om2 codegen through document and renderers"
```

### Task 15: 清理遗留接口与补全文档

**Files:**
- Modify: `base/common/om2/codegen/...`
- Modify: `docs/om2/design/om2_codegen_refactor_design.md`
- Modify: `docs/om2/design/om2_codegen_refactor_plan.md`

- [ ] **Step 1: 清理废弃 helper 和未使用成员**

重点检查：

1. `ProgramGenerator` 私有成员
2. 旧拼串函数
3. 已不再需要的上下文字段

- [ ] **Step 2: 为新结构补充注释**

只在职责边界不自明处补。

- [ ] **Step 3: 更新设计文档中的实现状态**

记录：

1. 已完成迁移范围
2. 尚未迁移范围

- [ ] **Step 4: 跑最终验证**

Run:

```bash
ctest -R "program_generator|om2|codegen" --output-on-failure
```

Expected: 相关 UT 通过

- [ ] **Step 5: 提交清理与文档**

```bash
git add base/common/om2/codegen docs/om2/design/om2_codegen_refactor_design.md docs/om2/design/om2_codegen_refactor_plan.md
git commit -m "docs: finalize om2 codegen refactor plan and cleanup"
```

## 执行注意事项

1. 每迁移一个文件就做文本级结果比对，不要等到全部迁完再看 diff。
2. 首批只迁移最有价值、最能体现收益的三类文件：`kernel_reg.cpp`、`load_and_run.cpp`、`args_manager.cpp`。
3. 若某个 task generator 的 contributor 化代价过高，允许短期保留旧逻辑，通过 adapter 包装结果。
4. 不要为了兼容旧设计重新引入 AST 中转层。
5. 若发现模板无法优雅承载某段复杂逻辑，优先把逻辑移回 fragment renderer，而不是继续增强模板能力。

## 验收标准

1. 新架构下生成的关键文件与旧实现文本尽量一致。
2. `ProgramGenerator` 不再承担大规模业务拼串职责。
3. 静态 helper 从 C++ 业务逻辑中剥离为资产文件。
4. 至少有一个文件级模板和一个静态片段资产已在正式链路中使用。
5. `program_generator` 相关看护测试持续通过。

## 后续跟踪项

以下事项不纳入本轮实现范围，但建议在后续多语言扩展时优先处理：

1. 将 `LaunchConfigSemantic::engine_type` 一类带 C++/ACL 常量名的字段逐步收敛为语言无关语义值或枚举。
2. 明确 `symbol_hint` 只作为语义命名提示，不作为最终目标语言变量名承诺。
3. 将 `required_snippets` 统一视为语义能力依赖，由 `AssetRepository` 在目标语言维度完成映射。
4. 若未来正式支持 Python codegen，再在入口层引入 `TargetLanguage` 并为资产目录补齐语言分层。

Plan complete and saved to `docs/om2/design/om2_codegen_refactor_plan.md`. Ready to execute?
