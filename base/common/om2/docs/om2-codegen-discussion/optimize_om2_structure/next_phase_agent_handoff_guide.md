# OM2 Codegen 下一阶段 Agent 接入指南

## 1. 文档目的

本文档给后续接手 `Plan3 AST/DSL 迁移` 的 agent 使用，目标是：

- 快速建立当前仓库背景
- 正确识别当前已经完成到哪个 phase
- 基于现有文档和代码分析下一步该怎么做
- 避免重复讨论已经收敛过的边界
- 避免越 phase 偷做实现

这份文档不是新的架构方案，而是“如何读取当前方案并据此继续推进”的操作说明。

---

## 2. 先读什么

建议严格按下面顺序阅读。

### 2.1 先读当前主计划

1. `step_by_step_refactoring_plan.md`
   作用：
   - 看整个 OM2 codegen 重构的大阶段划分
   - 明确当前讨论的是“第二步”的 AST/DSL 迁移，而不是 semantic decouple 重做

2. `plan3_ast_dsl_migration_proposal.md`
   作用：
   - 看第二步的目标定义、分层、推荐路线
   - 理解哪些 plan3 sample 思想可以迁，哪些不能照搬

3. `plan3_ast_dsl_migration_step_plan.md`
   作用：
   - 看 phase 切分、每个 phase 的边界和验收点
   - 后续开发必须以这里的 phase 边界为准

4. `om2_refactor_development_report.md`
   作用：
   - 看已经真实落地了哪些 phase
   - 这是判断“当前做到哪一步”的首选文档

### 2.2 再读 discussion 参考

如果需要对照 `om2-codegen-discussion`，优先参考：

- `../../../../../../om2-codegen-discussion/samples/plan3/assembler/file_assembler.cc`
- `../../../../../../om2-codegen-discussion/samples/plan3/handler/model_handler_base.h`
- `../../../../../../om2-codegen-discussion/samples/plan3/handler/section/kernel_reg_codegen_handler.h`
- `../../../../../../om2-codegen-discussion/samples/plan3/handler/section/kernel_reg_codegen_handler.cc`

阅读目的：

- 学 sample 的“装配模式”
- 学 sample 的 DSL 写法
- 不要照搬 sample 的独立 `ModelSemantic`
- 不要照搬 sample 的目录分层

---

## 3. 当前基线怎么判断

不要只凭 plan 文档判断当前状态，必须同时结合：

1. 开发报告
2. git log / 最近提交
3. 当前代码实现
4. 现有 UT

### 3.1 当前已完成到哪里

截至当前基线，已经完成：

- Phase 1：AST/DSL/stable-part/emitter 基础设施
- Phase 2：`ProgramGenerator` 与 `ProgramFile/file_handler` 边界收口
- Phase 3：`kernel_reg` AST/DSL 迁移
- Phase 4：`interface.h` AST/DSL 迁移
- Phase 5：`resources.cpp` AST/DSL 迁移
- Phase 6：`args_manager.cpp` AST/DSL 迁移
- Phase 7：`load_and_run.cpp` AST/DSL 迁移

建议直接检查开发报告中对应章节，以及最近关键提交：

- `5215a5968 [om2][codegen] migrate kernel_reg to ast dsl`
- `417e28286 [om2][codegen] migrate interface header to ast dsl`
- `9ddb2890c [om2][codegen] migrate resources source to ast dsl`
- `6497bf373 [om2][codegen] add tostring ast expr`
- `b25e61057 [om2][codegen] migrate args manager to ast dsl`
- `9f407c8eb Phase 7: migrate load_and_run to AST path`

### 3.2 当前实现的关键事实

后续 agent 继续做之前，先确认这些事实：

- `ProgramGenerator` 仍是唯一 codegen 主入口
- 语义来源仍然只能是 `Om2Document + TaskCodeHandler`
- `kernel_reg` 已切到 `TranslationUnit` AST 主路径
- `interface` 已切到 `TranslationUnit` AST 主路径
- `resources` 已切到 `TranslationUnit` AST 主路径
- `args_manager` 已切到 `TranslationUnit` AST 主路径
- `load_and_run` 已切到 `TranslationUnit` AST 主路径
- `FileHandler` 已是构造注入的 DSL 基类
- `Om2ModelFileHandler` 已存在
- `KernelRegFileHandler` 已存在
- `InterfaceFileHandler` 已存在
- `ResourcesFileHandler` 已存在
- `ArgsManagerFileHandler` 已存在
- `LoadAndRunFileHandler` 已存在

补充几个当前已经收敛过的实现事实：

- `interface` 新路径不再依赖 `RawCodeStmt`
- `resources` 新路径也不再依赖 `RawCodeStmt`
- `args_manager` 新路径也不再依赖 `RawCodeStmt`
- `resources` 内部 `file_handler` 不再显式处理 `ast.Body(...)`
  - 当前做法是 `std::vector<BodyItem>` 逐条收集
  - 最后在 `DefineMethod(..., vector<BodyItem>)` 内部统一 resolve
- `load_and_run` 新路径也不再依赖 `ProgramFile.fragments`
  - 当前生成结果要求 `load_and_run_file.unit != nullptr`
  - 当前生成结果要求 `load_and_run_file.fragments.empty()`
- 常用 `acl* / aclmdl*` 调用在 `FileHandler` 中已有一批调用包装
- `ToStrExpr + ast_.ToStr(...)` 已存在，当前用于 `resources` 里的 `std::string(...)` 构造语义
- `MemcpyExpr + ast_.Memcpy(...)` 已存在，当前用于 `args_manager` 的 `std::memcpy(...)`
- `SizeofExpr + ast_.Sizeof(...)` 已存在，当前用于 `args_manager` 的 `sizeof(...)`
- `UnaryExpr::kDeref + ast_.Deref(...)` 已存在，当前用于 `load_and_run` 的指针解引用
- `CppCastExpr::Kind::kConst + ast_.ConstCast(...)` 已存在，当前用于 `load_and_run` / AICPU 路径的 `const_cast`
- `TaskCodeHandler` 的新主接口已经切到：
  - `RenderDistHelper(AstBuildContext &, std::vector<DeclNode *> &)`
  - `RenderDistribution(AstBuildContext &, std::vector<BodyItem> &)`
- `load_and_run` 文件尾部的 C 接口实现当前通过 stable-part 生成
- `Arg` 已支持把 `initializer_list<Arg>` / `std::vector<Arg>` 自动提升成 `InitListExpr`
  - file handler 内优先直接写花括号初始化，不再手写 `ast_.InitList(...)`
  - 往 `std::vector<Arg>` 塞聚合值时，优先用 `push_back({...})`，不要写 `emplace_back(Arg{...})`

### 3.3 当前实现与 sample 的关键适配点

这是后续分析时最容易误判的地方，必须记住：

1. 不引入独立 `assembler/` 目录
   - sample 里的 file assembler 思路由 `ProgramGenerator` 直接承担

2. 不引入独立 `ModelSemantic`
   - 继续直接消费 `Om2Document`

3. `ChkStatus / ChkTrue / ChkNotNull / MakeGuard` 是调用包装
   - 它们不是 `kernel_reg` 里的 stable-part 定义
   - 它们的定义仍由 `interface.h` 生成

4. `ReadBinaryFileToBuffer / GenerateJsonFile` 才是当前 `kernel_reg` 使用的 stable-part

5. 允许为了 AST 主路径补最小基础设施修正
   - 例如 `RawCodeStmt` emit bug
   - 例如空字符串 `CopyString("")` 兼容

---

## 4. 下一阶段应该怎么分析

**当前默认下一阶段是 Phase 8：收尾清理与扩大回归。**

如果没有新的用户指令覆盖，后续 agent 应默认：

- 先基于开发报告确认 Phase 7 已提交的真实边界
- 优先分析 `load_and_run` 迁移后仍保留的旧 helper / 旧路径 / 测试看护缺口
- 不要回头重做 `kernel_reg / interface / resources / args_manager`
- 清理工作集中放在 Phase 8 内完成

无论下一步做 `Phase 4`、`Phase 5` 还是之后的阶段，都建议按下面顺序分析。

### 4.1 第一步：先确认 phase 边界

必须先回答清楚：

- 当前要做的是哪个 phase
- 这个 phase 允许改哪些文件
- 这个 phase 不允许提前碰哪些文件
- 这个 phase 的验收点是什么

如果这一步不清楚，不要直接写代码。

对当前基线而言，默认答案应是：

- 当前目标 phase：**Phase 8**
- 当前目标主线：清理 Phase 7 迁移后的遗留项，并补更大范围回归
- 当前重点文件：
  - `program_generator.cc`
  - `load_and_run_file_handler.h/.cc`
  - `task_code_handler/**`
  - `stable_part_provider.cc`
  - `program_generator_unittest.cc`
  - `om2_document_builder_unittest.cc`
- 当前 phase 不做：新一轮 semantic 改造、回头重写已完成文件、扩大 stable-part 白名单

### 4.2 第二步：先看当前真实生成路径

对目标文件，先在仓库里确认：

- 现在是哪一个 `GenerateXxx(...)` 负责生成
- 是 `unit` 路径还是 `fragments` 路径
- 依赖了哪些旧字符串 helper
- 依赖了哪些 stable-part
- 依赖了哪些 `TaskCodeHandler` 输出
- 依赖了哪些 `Om2Document` 字段

这一步要先从当前 `ge` 实现出发，不要先从 sample 出发。

### 4.3 第三步：再对照 sample 学“表达方式”

sample 主要拿来回答这类问题：

- 这个函数体用 DSL 应该怎么写
- 文件骨架怎么 assemble
- 这个 helper 更适合做 stable-part 还是 DSL
- 某个调用包装应该返回 `ExprRef` 还是直接构造 `Stmt`

sample 不应该拿来直接决定：

- 仓库里的主语义模型
- 新目录分层
- 新的中间 semantic 层

### 4.4 第四步：明确“边界内的方案”

形成方案时，必须把内容拆成三类：

1. 本 phase 内必须做的
2. 本 phase 内允许顺手修的最小基础设施问题
3. 明确不做、留到后续 phase 的

如果某个改动跨过了文件边界或 phase 边界，应该先停下来，重新收窄。

---

## 5. 构建方案时的硬约束

后续方案必须遵守下面约束。

### 5.1 语义层约束

- 不引入新的 semantic model
- 不回头重做 `Om2DocumentBuilder`
- 不让 AST/DSL 层依赖 `GeModel / TaskDef / OpDesc`
- `file_handler` 只能依赖：
  - `Om2Document`
  - `TaskCodeHandler` 稳定对外接口
  - `AstBuildContext`
  - AST 节点体系

### 5.2 渲染层约束

- `ProgramGenerator` 继续负责文件级装配
- file handler 负责声明/函数/方法级 DSL 构造
- 不额外拆新的 assembler 层
- 不为了追求“像 sample”而破坏当前已收敛的职责划分

### 5.3 stable-part 约束

- 不要提前扩张 stable-part 白名单
- 只把已经明确证明长期稳定的内容做成 stable-part
- 其它内容优先走 DSL
- 宏定义与宏调用要区分清楚

### 5.4 验证约束

- 每个 phase 都优先复用现有 `ProgramGeneratorUt.*` / `Om2CodegenUt.*`
- 新 UT 只在现有 UT 无法有效看护时再补
- 不要在没有验证的情况下声称 phase 已完成

---

## 6. 推荐的方案输出模板

后续 agent 在真正改代码前，建议先输出一版简化方案，至少回答下面问题：

1. 当前目标 phase 是什么
2. 这一步允许改哪些文件
3. 这一步不做什么
4. 当前目标文件的生成路径是什么
5. 准备怎么把旧字符串路径切到 AST/DSL
6. 哪些内容用 stable-part，哪些内容继续用 DSL
7. 准备复用哪些现有 UT/golden
8. 预计需要补哪些最小基础设施修正

如果这 8 个问题答不全，先不要开始大改。

---

## 7. 推荐的实施顺序

对每个后续 phase，建议按下面顺序做：

1. 读计划与开发报告，确认边界
2. 读目标文件当前实现
3. 对照 sample 形成方案
4. 先改 UT/golden 或先补 focused case
5. 实现主路径
6. 修最小必要基础设施问题
7. 跑 focused UT
8. 跑 `ProgramGeneratorUt.*`
9. 跑 `Om2DocumentBuilderUt.*`
10. 跑 `Om2CodegenUt.*`
11. 更新开发报告
12. 再决定是否提交

---

## 8. 当前接手建议

如果是新的 agent 在当前基线继续接手，建议按下面顺序开始，不要重复大范围背景讨论：

1. 先读：
   - `plan3_ast_dsl_migration_step_plan.md`
   - `om2_refactor_development_report.md`
   - 本文档
2. 再确认最近提交：
   - `b25e61057 [om2][codegen] migrate args manager to ast dsl`
   - `9f407c8eb Phase 7: migrate load_and_run to AST path`
3. 然后优先只看与 Phase 7/8 直接相关的当前实现：
   - `program_generator.cc` 中的 `GenerateLoadAndRunSource(...)`
   - `file_handler/load_and_run_file_handler.h/.cc`
   - `task_code_handler/task_code_handler.h`
   - `task_code_handler/fe/kernel_task_code_handler.h/.cc`
   - `program_generator_unittest.cc` 中的 `GenerateLoadAndRunSource*`
   - `om2_document_builder_unittest.cc` 中调用 `RenderDistribution(...)` 的 case
4. 先输出一版 Phase 8 方案，再开始代码修改

当前不需要重新论证的结论：

- `ProgramGenerator` 继续做文件级装配
- 实现 `Om2Model::...` 的 `.cc` 文件优先考虑继承 `Om2ModelFileHandler`
- `file_handler` 里避免显式写 `ast.Body(...)`
- 语言无关的小语义优先考虑 AST/DSL 表达，而不是裸 `Call("std::string", ...)` 这类语言字符串
- Phase 7 已结束并已提交，后续接力应先补清理与更大范围回归，再决定是否继续下一阶段

---

## 9. 推荐验证命令

如果是继续做下一个 phase，优先使用下面几组命令：

```bash
make -C /home/xiezhengkai/gitcode/ge/cmake-build-gcov ut_libge_common_utest -j4
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.GenerateLoadAndRunSource_Ok:ProgramGeneratorUt.GenerateLoadAndRunSource2_Ok:ProgramGeneratorUt.GenerateLoadAndRunSourceForAicpu_Ok:ProgramGeneratorUt.GenerateLoadAndRunSourceForDynamicIo_Ok --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.RenderDistribution_UsesSemanticLaunchAndArgs_Aicore_Ok:Om2DocumentBuilderUt.RenderDistribution_UsesSemanticLaunchAndArgs_Aicpu_Ok:Om2DocumentBuilderUt.RenderDistribution_UsesSemanticSimpleTaskContribs_Ok --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=ProgramGeneratorUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2DocumentBuilderUt.* --gtest_color=no
/home/xiezhengkai/gitcode/ge/cmake-build-gcov/tests/ge/ut/ge/ut_libge_common_utest --gtest_filter=Om2CodegenUt.* --gtest_color=no
```

如果只看某个 phase 的 focused case，就在 `ProgramGeneratorUt.*` 里先收窄 filter。

---

## 10. 容易踩坑的地方

### 10.1 不要把 sample 的 `ModelSemantic` 搬进来

当前仓库已经有 `Om2Document`，再造一层只会制造双体系。

### 10.2 不要把 helper“调用”误当成 helper“定义”

这在 `ChkStatus / ChkTrue / MakeGuard` 上最容易出错。

### 10.3 不要强行要求所有文件都同步切到 `unit`

在当前阶段，非目标文件继续保留 fragment 路径是允许的。

### 10.4 遇到 AST 主路径 bug，要先判断是不是最小必要基础设施问题

如果是，就在当前 phase 内一起修掉；不要机械地把问题留到以后，导致当前 phase 无法闭环。

### 10.5 不要把“文档里曾经写过的表述”当成不可变事实

优先级应该是：

1. 当前代码
2. 当前 UT/golden
3. 开发报告
4. 更新后的 phase plan
5. 更老的 proposal/sample 表述

---

## 11. 当前建议的接手方式

如果后续 agent 继续推进，推荐先做：

1. 读取：
   - `plan3_ast_dsl_migration_step_plan.md`
   - `plan3_ast_dsl_migration_proposal.md`
   - `om2_refactor_development_report.md`

2. 确认最近已完成基线：
   - 提交 `6497bf373`
   - 提交 `9ddb2890c`
   - 提交 `417e28286`

3. 默认选择下一个 phase 目标文件：
   - `args_manager.cpp`

4. 严格按“当前真实实现 -> sample 表达方式 -> 本 phase 边界”三层顺序构建方案

---

## 12. 一句话原则

后续阶段不是“继续模仿 sample 写一套新系统”，而是“在当前 `ge` 已经收敛的语义和主入口边界上，按 phase 逐文件把 render 层切到 AST/DSL”。
