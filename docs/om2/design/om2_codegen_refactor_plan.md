# OM2 Codegen Refactor Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不改变 OM2 codegen 产物行为的前提下，将 `base/common/om2/codegen` 重构为“业务分析层 + 文件渲染层 + 静态资产层”的轻量架构，并保留 `RAW_CODE_STMT` 作为最终落点。

**Architecture:** 先引入中间模型 `Om2Document` 和文件渲染器，不直接改 AST/Emitter。静态骨架与公共 helper 从 C++ 字符串拼接中剥离成资产文件，复杂动态 section 通过 fragment renderer 生成，再由统一 lowering 层转成 `RAW_CODE_STMT`。

**Tech Stack:** C++, CMake, raw string asset generation, existing AST/Emitter, unit tests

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
- Create: `base/common/om2/codegen/assets/common_helpers.inc`
- Create: `base/common/om2/codegen/assets/aicpu_ext_info_helpers.inc`
- Create: `base/common/om2/codegen/assets/kernel_reg_helpers.inc`
- Modify: `base/common/om2/codegen/CMakeLists.txt`

- [ ] **Step 1: 新建 `assets/` 目录和 README**

README 说明：

1. `.tpl` 用于文件级模板。
2. `.inc` 用于静态代码片段。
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
  Om2RuntimeParam runtime_param;
  ArgsInfo args_info;
  std::vector<KernelBinaryRecord> kernel_records;
  std::vector<TaskLaunchRecord> task_launches;
  std::vector<ArgsEntryRecord> args_entries;
  std::set<int64_t> model_io_offsets;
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
3. 不依赖 AST 类型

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

- [ ] **Step 1: 定义 `AssetId` 枚举**

首批资产只包含 `.inc`，模板稍后接入：

```cpp
enum class AssetId {
  kCommonHelpersInc,
  kAicpuExtInfoHelpersInc,
  kKernelRegHelpersInc,
};
```

- [ ] **Step 2: 在 `asset_repository.cc` 中 include 生成的 raw string 头**

示意：

```cpp
const std::string kCommonHelpers = {
#include "common_helpers_asset_str.h"
};
```

- [ ] **Step 3: 实现 `Get(AssetId)`**

要求：

1. 返回稳定引用。
2. 未知 `AssetId` 明确报错。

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

## Chunk 3: 轻量模板层与 lowering 层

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

### Task 6: 引入 `AstLowering`

**Files:**
- Create: `base/common/om2/codegen/render/ast_lowering.h`
- Create: `base/common/om2/codegen/render/ast_lowering.cc`
- Test: `base/common/om2/codegen/program_generator_unittest.cc`

- [ ] **Step 1: 定义 `AppendTextAsRawCode`**

功能：

1. 输入完整文本。
2. 按行拆分。
3. 转成 `RAW_CODE_STMT`。

- [ ] **Step 2: 支持保留空行**

必要时以空字符串行保持输出格式稳定。

- [ ] **Step 3: 增加最小 UT**

测试点：

1. 多行文本转多行 AST。
2. 空行行为符合预期。

- [ ] **Step 4: 在局部辅助代码中替换重复 lowering 逻辑**

若已有同类逻辑，先局部复用。

- [ ] **Step 5: 提交 lowering**

```bash
git add base/common/om2/codegen/render/ast_lowering.h \
        base/common/om2/codegen/render/ast_lowering.cc \
        base/common/om2/codegen/program_generator_unittest.cc
git commit -m "refactor: add om2 codegen ast lowering"
```

## Chunk 4: 文件级模板与 renderer 骨架

### Task 7: 建立文件级模板

**Files:**
- Create: `base/common/om2/codegen/assets/interface_header.tpl`
- Create: `base/common/om2/codegen/assets/resources_source.tpl`
- Create: `base/common/om2/codegen/assets/kernel_reg_source.tpl`
- Create: `base/common/om2/codegen/assets/args_manager_source.tpl`
- Create: `base/common/om2/codegen/assets/load_and_run_source.tpl`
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

- [ ] **Step 4: 更新 `AssetId` 与 `AssetRepository`**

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

### Task 10: 将 `TaskCodeGenerator` 逐步转为 contributor 输出

**Files:**
- Modify: `base/common/om2/codegen/task_code_generator/task_code_generator.h`
- Modify: `base/common/om2/codegen/task_code_generator/fe/kernel_task_code_generator.h`
- Modify: `base/common/om2/codegen/task_code_generator/fe/kernel_task_code_generator.cc`
- Modify: `base/common/om2/codegen/task_code_generator/...`（其余 task generator）

- [ ] **Step 1: 先新增 contribution 结构，不删除旧接口**

```cpp
struct TaskSectionContribution {
  std::vector<std::string> dist_code;
  std::vector<std::string> dist_impl_code;
  std::vector<std::string> args_setup_code;
};
```

- [ ] **Step 2: 先在 `KernelTaskCodeGenerator` 上试点**

让其提供：

```cpp
virtual Status Contribute(const TaskAnalyzeContext &, TaskSectionContribution &);
```

- [ ] **Step 3: 内部先复用原逻辑，输出字符串 section**

不要首批就推翻所有 task generator。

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

- [ ] **Step 3: 通过 `AstLowering` 输出回 `Program`**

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

## Chunk 7: 完整接线与清理

### Task 13: 用新架构接管 `ProgramGenerator`

**Files:**
- Modify: `base/common/om2/codegen/program_generator.h`
- Modify: `base/common/om2/codegen/program_generator.cc`
- Modify: `base/common/om2/codegen/om2_codegen.cc`
- Test: `base/common/om2/codegen/program_generator_unittest.cc`

- [ ] **Step 1: 让 `ProgramGenerator` 退化为协调层**

新职责：

1. 创建 `Om2Document`
2. 调用各 renderer
3. 调用 `AstLowering`

- [ ] **Step 2: 保留兼容 facade**

避免一次性大范围影响调用侧。

- [ ] **Step 3: 删除已废弃的直接字符串拼接辅助函数**

只删已完全迁移的逻辑。

- [ ] **Step 4: 跑全量相关测试**

Run: `ctest -R "program_generator|om2|codegen" --output-on-failure`

- [ ] **Step 5: 提交总接线**

```bash
git add base/common/om2/codegen/program_generator.h \
        base/common/om2/codegen/program_generator.cc \
        base/common/om2/codegen/om2_codegen.cc
git commit -m "refactor: wire om2 codegen through document and renderers"
```

### Task 14: 清理遗留接口与补全文档

**Files:**
- Modify: `base/common/om2/codegen/...`
- Modify: `docs/es/design/om2_codegen_refactor_design.md`
- Modify: `docs/es/design/om2_codegen_refactor_plan.md`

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
git add base/common/om2/codegen docs/es/design/om2_codegen_refactor_design.md docs/es/design/om2_codegen_refactor_plan.md
git commit -m "docs: finalize om2 codegen refactor plan and cleanup"
```

## 执行注意事项

1. 每迁移一个文件就做文本级结果比对，不要等到全部迁完再看 diff。
2. 首批只迁移最有价值、最能体现收益的三类文件：`kernel_reg.cpp`、`load_and_run.cpp`、`args_manager.cpp`。
3. 若某个 task generator 的 contributor 化代价过高，允许短期保留旧逻辑，通过 adapter 包装结果。
4. 任何时候都不要修改 AST/Emitter 体系来配合这次重构。
5. 若发现模板无法优雅承载某段复杂逻辑，优先把逻辑移回 fragment renderer，而不是继续增强模板能力。

## 验收标准

1. 新架构下生成的关键文件与旧实现文本尽量一致。
2. `ProgramGenerator` 不再承担大规模业务拼串职责。
3. 静态 helper 从 C++ 业务逻辑中剥离为资产文件。
4. 至少有一个文件级模板和一个静态片段资产已在正式链路中使用。
5. `program_generator` 相关看护测试持续通过。

Plan complete and saved to `docs/es/design/om2_codegen_refactor_plan.md`. Ready to execute?
