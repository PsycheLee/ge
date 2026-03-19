# OM2 Codegen 重构实施计划

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不改变生成结果与外部行为的前提下，把 `base/common/om2/codegen` 重构为“先做语义分析，沉淀中间模型，最后统一渲染”的混合式模板架构。

**Architecture:** 采用“文件级模板 + 中间 document model + 局部 fragment renderer”的混合式方案。保留 `RAW_CODE_STMT` 作为最终落点，优先迁移静态文件，再逐步收敛高耦合的 `load_and_run` 路径。

**Tech Stack:** C++、现有 AST/Emitter、`RAW_CODE_STMT`、GoogleTest、当前 `ProgramGenerator` / `TaskCodeGenerator` 体系

---

## Chunk 1: 基线测试与中间模型骨架

### Task 1: 固化当前生成结果基线

**Files:**
- Modify: `tests/ge/ut/ge/common/program_generator_unittest.cc`
- Reference: `base/common/om2/codegen/program_generator.cc`
- Reference: `docs/superpowers/specs/2026-03-10-om2-codegen-refactor-design.md`

- [ ] **Step 1: 梳理现有 UT 已覆盖的文件与内容点**

检查：
- `GenerateMakefile_Ok`
- `GenerateResourcesSource_Ok`
- `GenerateInterfaceHeader_Ok`
- `GenerateLoadAndRunSource_Ok`
- AICPU / Dynamic IO 相关 case

目标：
- 形成“当前哪些内容已经被看护，哪些还没有”的覆盖表

- [ ] **Step 2: 为缺失的文件级内容增加失败测试**

优先补充：
- kernel registry 输出
- args manager 输出
- 关键 section 顺序

要求：
- 测试直接比对稳定片段或完整文件内容
- 不引入与本次重构无关的行为变化

- [ ] **Step 3: 运行相关 UT，确认当前基线稳定**

Run:
```bash
pytest does-not-apply
```

实际执行建议：
```bash
ctest -R program_generator -V
```

Expected:
- 所有现有与新增基线测试通过

- [ ] **Step 4: 提交基线增强**

```bash
git add tests/ge/ut/ge/common/program_generator_unittest.cc
git commit -m "test: strengthen om2 codegen output baseline"
```

### Task 2: 引入中间模型定义，不切换主流程

**Files:**
- Create: `base/common/om2/codegen/model/om2_document_model.h`
- Create: `base/common/om2/codegen/model/om2_file_models.h`
- Modify: `base/common/om2/codegen/CMakeLists.txt` 或对应构建入口
- Reference: `base/common/om2/codegen/om2_codegen_types.h`

- [ ] **Step 1: 新建 document model 头文件**

至少包含：
- `Om2DocumentModel`
- `InterfaceFileModel`
- `ResourcesFileModel`
- `KernelRegistryFileModel`
- `LoadRunFileModel`
- `ArgsManagerFileModel`
- `MakefileModel`

要求：
- 只定义结构，不写渲染逻辑

- [ ] **Step 2: 新建共享语义对象定义**

抽象：
- `KernelRegistryModel`
- `ArgsTableModel`
- `TaskExecutionModel`
- `ResourceModel`

要求：
- 字段命名要与当前业务语义一一对应
- 避免一开始做成一个超大万能 struct

- [ ] **Step 3: 编译验证骨架可被现有代码包含**

Run:
```bash
ninja -C build program_generator_unittest
```

Expected:
- 新增头文件被正常编译
- 现有逻辑行为不变

- [ ] **Step 4: 提交中间模型骨架**

```bash
git add base/common/om2/codegen/model/om2_document_model.h base/common/om2/codegen/model/om2_file_models.h
git commit -m "refactor: add om2 codegen document model skeleton"
```

## Chunk 2: 引入 analyzers，先做语义与渲染解耦

### Task 3: 提炼 runtime / graph / args 语义分析

**Files:**
- Create: `base/common/om2/codegen/analyzer/resource_analyzer.h`
- Create: `base/common/om2/codegen/analyzer/resource_analyzer.cc`
- Create: `base/common/om2/codegen/analyzer/args_table_analyzer.h`
- Create: `base/common/om2/codegen/analyzer/args_table_analyzer.cc`
- Modify: `base/common/om2/codegen/program_generator.cc`
- Reference: `base/common/om2/codegen/om2_codegen_utils.cc`

- [ ] **Step 1: 提炼 `ResourceAnalyzer`**

输入：
- `GeModelPtr`

输出：
- `ResourceModel`

迁移来源：
- `ProgramGenerator::InitRuntimeParams`
- 资源数量与初始化依赖相关逻辑

- [ ] **Step 2: 提炼 `ArgsTableAnalyzer`**

输入：
- graph / task / op 信息

输出：
- `ArgsTableModel`

迁移来源：
- `GenArgsTableImpl`
- `GenConstInputs`
- args layout 相关逻辑

- [ ] **Step 3: 保持 ProgramGenerator 只消费 analyzer 结果**

要求：
- 当前输出不变化
- `ProgramGenerator` 暂时作为 facade，先不删

- [ ] **Step 4: 为 analyzer 增加单测**

**Files:**
- Create: `tests/ge/ut/ge/common/om2_resource_analyzer_unittest.cc`
- Create: `tests/ge/ut/ge/common/om2_args_table_analyzer_unittest.cc`

Expected:
- analyzer 的输出可单独验证

- [ ] **Step 5: 提交 analyzer 解耦第一步**

```bash
git add base/common/om2/codegen/analyzer tests/ge/ut/ge/common
git commit -m "refactor: extract om2 resource and args analyzers"
```

### Task 4: 提炼 kernel registry 与 task execution 语义分析

**Files:**
- Create: `base/common/om2/codegen/analyzer/kernel_registry_analyzer.h`
- Create: `base/common/om2/codegen/analyzer/kernel_registry_analyzer.cc`
- Create: `base/common/om2/codegen/analyzer/task_execution_analyzer.h`
- Create: `base/common/om2/codegen/analyzer/task_execution_analyzer.cc`
- Modify: `base/common/om2/codegen/task_code_generator/task_code_generator.h`
- Modify: `base/common/om2/codegen/task_code_generator/*`

- [ ] **Step 1: 提炼 `KernelRegistryAnalyzer`**

迁移来源：
- `GenBinRegisterCode`
- `GenRegisterKernelsImpl`

输出：
- 明确的注册记录对象，而不是直接 `RAW_CODE_STMT`

- [ ] **Step 2: 重定义 task generator 输出**

当前：
- task generator 直接写 `nodes`

目标：
- 改为返回 `TaskFragmentBundle`

至少包含：
- launch fragments
- helper impl fragments
- args fragments

- [ ] **Step 3: 提炼 `TaskExecutionAnalyzer`**

职责：
- 遍历 task_def
- 调用 task fragment contributor
- 聚合成 `TaskExecutionModel`

- [ ] **Step 4: 运行回归测试，确保输出不变**

Run:
```bash
ctest -R "program_generator|om2_codegen" -V
```

Expected:
- 生成结果相关测试全部通过

- [ ] **Step 5: 提交 task / registry 语义解耦**

```bash
git add base/common/om2/codegen/analyzer base/common/om2/codegen/task_code_generator
git commit -m "refactor: extract om2 registry and task execution analyzers"
```

## Chunk 3: 引入模板渲染层并分文件迁移

### Task 5: 引入文件模板仓库与基础 renderer

**Files:**
- Create: `base/common/om2/codegen/render/file_template_repository.h`
- Create: `base/common/om2/codegen/render/file_template_repository.cc`
- Create: `base/common/om2/codegen/render/om2_file_renderer.h`
- Create: `base/common/om2/codegen/render/om2_file_renderer.cc`
- Create: `base/common/om2/codegen/render/template_renderer.h`
- Create: `base/common/om2/codegen/render/template_renderer.cc`

- [ ] **Step 1: 定义模板仓库接口**

支持：
- 按文件类型取模板
- 缺失模板报错

- [ ] **Step 2: 定义最小模板替换规则**

要求：
- 仅支持命名占位符
- 缺失占位符直接失败
- 保持输出顺序可控

- [ ] **Step 3: 定义文件级 renderer 接口**

至少包含：
- `RenderInterface`
- `RenderResources`
- `RenderKernelRegistry`
- `RenderLoadAndRun`
- `RenderArgsManager`
- `RenderMakefile`

- [ ] **Step 4: 提交模板渲染骨架**

```bash
git add base/common/om2/codegen/render
git commit -m "refactor: add om2 file template rendering skeleton"
```

### Task 6: 先迁移静态比例高的文件

**Files:**
- Modify: `base/common/om2/codegen/program_generator.cc`
- Modify: `base/common/om2/codegen/render/om2_file_renderer.cc`
- Test: `tests/ge/ut/ge/common/program_generator_unittest.cc`

- [ ] **Step 1: 迁移 `Makefile` 生成**

目标：
- 用 file template 输出
- 保证现有 Makefile 生成结果不变

- [ ] **Step 2: 迁移 interface header 生成**

目标：
- 把文件头、宏、类骨架整合进文件级模板
- 动态部分只保留必要占位符

- [ ] **Step 3: 迁移 resources source 生成**

目标：
- 静态骨架模板化
- 动态 resource 初始化片段由 renderer 统一组装

- [ ] **Step 4: 跑 UT 验证三个文件完全兼容**

Run:
```bash
ctest -R "GenerateMakefile_Ok|GenerateInterfaceHeader_Ok|GenerateResourcesSource_Ok" -V
```

Expected:
- 对应 case 全部通过

- [ ] **Step 5: 提交第一批模板化迁移**

```bash
git add base/common/om2/codegen tests/ge/ut/ge/common/program_generator_unittest.cc
git commit -m "refactor: migrate om2 static-heavy files to file templates"
```

## Chunk 4: 迁移复杂文件并收敛旧架构

### Task 7: 迁移 kernel registry 与 args manager

**Files:**
- Modify: `base/common/om2/codegen/render/om2_file_renderer.cc`
- Modify: `base/common/om2/codegen/program_generator.cc`
- Test: `tests/ge/ut/ge/common/program_generator_unittest.cc`

- [ ] **Step 1: 迁移 kernel registry**

要求：
- 注册记录完全来自 `KernelRegistryModel`
- renderer 负责文件骨架与顺序

- [ ] **Step 2: 迁移 args manager**

要求：
- `ArgsTableModel` 成为唯一数据来源
- 不再从 renderer 内部重新计算业务语义

- [ ] **Step 3: 验证 kernel registry / args manager 结果一致**

Run:
```bash
ctest -R "program_generator|om2_codegen" -V
```

Expected:
- 回归通过

- [ ] **Step 4: 提交第二批迁移**

```bash
git add base/common/om2/codegen tests/ge/ut/ge/common
git commit -m "refactor: migrate om2 registry and args manager rendering"
```

### Task 8: 最后迁移 `load_and_run`，再收敛 ProgramGenerator

**Files:**
- Modify: `base/common/om2/codegen/render/task_fragment_renderer.h`
- Modify: `base/common/om2/codegen/render/task_fragment_renderer.cc`
- Modify: `base/common/om2/codegen/render/om2_file_renderer.cc`
- Modify: `base/common/om2/codegen/program_generator.h`
- Modify: `base/common/om2/codegen/program_generator.cc`
- Test: `tests/ge/ut/ge/common/program_generator_unittest.cc`

- [ ] **Step 1: 为复杂动态段增加 fragment renderer**

优先拆：
- task launch statements
- helper impl blocks
- AICPU 特殊片段
- args setup 片段

- [ ] **Step 2: 迁移 `load_and_run.cpp` 到混合式渲染**

要求：
- 文件级骨架模板化
- 复杂动态段通过 fragment renderer 输出

- [ ] **Step 3: 跑最完整的 OM2 codegen 回归**

Run:
```bash
ctest -R "program_generator|om2_codegen" -V
```

Expected:
- 所有 OM2 codegen 相关 UT 通过

- [ ] **Step 4: 清理 ProgramGenerator 的旧职责**

要求：
- 仅保留 facade 或最小 orchestration
- 删除旧的散落字符串拼接逻辑

- [ ] **Step 5: 提交最终收敛**

```bash
git add base/common/om2/codegen tests/ge/ut/ge/common
git commit -m "refactor: complete om2 codegen hybrid template migration"
```

## 执行前注意事项

- 每迁移一个文件，都先确保其基线测试足够强
- 不要在同一个 patch 中同时做“结构重构 + 行为调整”
- `load_and_run` 是最后处理的高风险区，必须等前面几类文件稳定后再动
- 如果发现某个 analyzer 边界划分不合理，优先调整语义模型，不要把业务判断塞回 renderer

Plan complete and saved to `docs/superpowers/plans/2026-03-10-om2-codegen-refactor-plan.md`. Ready to execute?
