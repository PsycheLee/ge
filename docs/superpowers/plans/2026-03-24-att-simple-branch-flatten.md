# ATT Simple Branch Outer Block Flatten Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 generator 最终渲染层安全压平一类 simple branch outer block，使 `betaLocal_Load_load_node` / `mte2_pipe_head` 这类规则样式从外层 block 形态收敛为更直接的结果初始化，同时不引入局部变量泄漏或重名风险，并保持它们仍被视为来自统一结构化 IR 路径的合格 Stage A 输出。

**Architecture:** 只在 `axes_reorder_solver_gen.cpp` 的最终渲染层增加一个严格匹配的 `TryRenderSimpleBranchBlockInit` 风格逻辑，不改 `ternary_op.cpp` 的 IR 构建语义。新逻辑仅处理结果声明后跟固定 simple branch block 的场景；复杂嵌套 `if`、多结果写回、需要依赖 block 作用域隔离的场景保持原样。ST 验证保留在主计划中；Task 12 工件回写仅在 regenerated sample 真实发生变化时执行，不作为代码实现完成的硬门槛。该优化被视为“结构化 IR 路径上的受控渲染压平”，不是回退到 flat ternary string-first 路径。

**Tech Stack:** C++17, ATT structured perf IR, GE symbolic `Expr`, gtest, existing `att_ut` / `att_st` validation flow

---

## File Map

### Modify
- `compiler/graph/optimize/autofuse/att/generator/solver_pass_gen/axes_reorder_solver/axes_reorder_solver_gen.cpp`
  - 在现有 `TryRenderSingleStmtInit` / `TryRenderSingleAliasBlockInit` 旁边新增 strict simple-branch flatten helper。
  - 在 `RenderStructuredPerfDecl(...)` 中按保守顺序接入新 helper。
- `tests/autofuse/ut/att/testcase/solver_pass_gen/axes_reorder_gen/test_axes_reorder_gen.cpp`
  - 新增 simple branch outer block flatten 的正向与负向 UT。

### Conditional modify
- `.claude/worktrees/att-perf-structured-formula/docs/att_perf_task12_stage_a_verification.md`
  - 仅当 targeted ST regenerated sample 真实变化时，更新验证结论。
- `.claude/worktrees/att-perf-structured-formula/docs/att_perf_task12_stage_a_verification.json`
  - 同上。

### Inspect only
- `compiler/graph/optimize/autofuse/att/util/ternary_op.cpp`
  - 仅用于确认 simple branch block 的 IR 形态是否仍满足渲染层匹配前提。
- `build/tests/autofuse/st/att/add_layer_norm_autofuse_tiling_func_asc_graph0_schedule_result0_g0_3.cpp`
  - 用作真实 regenerated sample 观察点。
- `docs/superpowers/specs/2026-03-23-att-perf-structured-formula-design.md`
  - 设计基线。

---

## 类图

```mermaid
classDiagram
  class TernaryOp {
    +BuildStructuredPerfDecl(var_name) StructuredPerfDecl
    +GetRelatedVars() vector~Expr~
  }

  class StructuredPerfDecl {
    +string target_var
    +PerfBlock block
    +string canonical_key
  }

  class PerfBlock {
    +vector~PerfStmt~ stmts
  }

  class PerfDeclStmt {
    +PerfValueType value_type
    +string var_name
    +PerfExprRef init_expr
    +bool has_init
  }

  class PerfAssignStmt {
    +string var_name
    +PerfExprRef expr
  }

  class PerfIfStmt {
    +string cond_name
    +PerfExprRef cond_expr
    +PerfBlock true_block
    +PerfBlock false_block
  }

  class AxesReorderSolverGen {
    +GenSingleTenaryVar(op, var_name, declared_vars, content_to_first_var) string
    +RenderStructuredPerfDecl(decl, var_name) string
  }

  TernaryOp --> StructuredPerfDecl : builds
  StructuredPerfDecl *-- PerfBlock
  PerfBlock o-- PerfDeclStmt
  PerfBlock o-- PerfAssignStmt
  PerfBlock o-- PerfIfStmt
  AxesReorderSolverGen --> StructuredPerfDecl : renders
```

## 代码流程图

```mermaid
flowchart TD
  A[TernaryOp / IfCase] --> B[BuildStructuredPerfDecl]
  B --> C[StructuredPerfDecl / PerfBlock IR]
  C --> D[BuildStructuredPerfCanonicalKey]
  D --> E{content_to_first_var 已命中?}
  E -- 是 --> F[输出 double var = first_var;]
  E -- 否 --> G[RenderStructuredPerfDecl]
  G --> H{单语句压平?}
  H -- 是 --> I[TryRenderSingleStmtInit]
  H -- 否 --> J{alias block 压平?}
  J -- 是 --> K[TryRenderSingleAliasBlockInit]
  J -- 否 --> L{simple branch 受控压平?}
  L -- 是 --> M[TryRenderSimpleBranchBlockInit]
  L -- 否 --> N[保留 block 渲染]
  I --> O[最终 C++ 输出]
  K --> O
  M --> O
  N --> O
```

## 预期用例

### 用例 1：正向 simple branch outer block 受控压平

输入：满足 safety contract 的 simple branch outer block。

预期：

```cpp
double result = is_small_x ? small_expr : normal_expr;
```

验证点：
- 无 outer block
- 无泄漏局部名
- 仍来自结构化 IR 路径

### 用例 2：负向 - 结果仍依赖 block 内局部

输入：最终结果仍依赖 `dim_product` / `base_cost` 这类 block 内局部，且无法安全内联。

预期：
- 保持 block 渲染
- `TryRenderSimpleBranchBlockInit` 返回 `false`

### 用例 3：负向 - nested if / nested block

输入：存在嵌套条件或子 block。

预期：
- 保持 block 渲染
- 不做受控压平

### 用例 4：负向 - 多次结果写回 / 局部名泄漏

输入：
- 多次对 `result` 赋值，或
- 压平后会把 block 内局部泄漏到外层

预期：
- 保持 block 渲染
- 不为样式收敛牺牲安全性

---

## Safety Contract for `TryRenderSimpleBranchBlockInit`

实现者必须把“可压平”定义成以下严格 checklist，而不是模糊的“看起来简单”。同时必须满足：压平前后的实例都可证明来自统一结构化 IR 路径，压平只影响最终显示形态，不影响 Stage A 覆盖口径与 canonical IR 去重口径。

- result decl without init 之后，只允许一个固定 outer block 序列。
- outer block 顶层只允许：
  - 1 个 `bool is_*` 条件声明；
  - 0..N 个纯局部声明；
  - 1 个对 `var_name` 的最终单次赋值。
- 不允许：
  - nested `if` / nested block；
  - 多次对 `var_name` 赋值；
  - 局部变量在压平后泄漏到 block 外；
  - 最终 initializer 仍引用无法安全内联的 block 内局部；
  - 压平后引入与已有外层结果/语义局部同名的声明；
  - 为了压平而递归泛化内联复杂局部表达式。
- 若任一条件不满足：
  - 必须 `return false`；
  - 保持原 block 渲染。

---

### Task 1: 先把正向与负向 red cases 固化下来

**Files:**
- Modify: `tests/autofuse/ut/att/testcase/solver_pass_gen/axes_reorder_gen/test_axes_reorder_gen.cpp`
- Inspect: `compiler/graph/optimize/autofuse/att/generator/solver_pass_gen/axes_reorder_solver/axes_reorder_solver_gen.cpp`

- [ ] **Step 1: 写 1 个正向失败测试，目标入口统一为 `GenSingleTenaryVar()`**

测试名应与入口匹配，例如：

```cpp
TEST_F(TestAxesReorderSolverGen, GenSingleTenaryVar_FlattensSimpleBranchOuterBlock)
```

目标：不要通过 `GenSolverClassImpl()` 间接构造；直接走 `GenSingleTenaryVar()`，构造一个会生成 simple branch outer block 的最小 `TernaryOp` 场景。

断言至少包含：

```cpp
EXPECT_EQ(rendered.find("double result;\n  {"), std::string::npos);
EXPECT_NE(rendered.find("double result = "), std::string::npos);
EXPECT_NE(rendered.find("is_small_"), std::string::npos);
EXPECT_EQ(rendered.find("dim_product"), std::string::npos);
EXPECT_EQ(rendered.find("base_cost"), std::string::npos);
```

- [ ] **Step 2: 写 4 个负向失败测试，证明“不会误压平”**

至少覆盖：

1. final assign 仍依赖 block 内局部变量时，不压平
2. block 内有多次结果写回时，不压平
3. nested `if` / nested block 存在时，不压平
4. 局部名与外层已有语义名冲突或可能泄漏时，不压平

测试命名示例：

```cpp
GenSingleTenaryVar_DoesNotFlattenWhenResultDependsOnLocalAlias
GenSingleTenaryVar_DoesNotFlattenWhenMultipleResultWritesExist
GenSingleTenaryVar_DoesNotFlattenWhenNestedIfExists
GenSingleTenaryVar_DoesNotFlattenWhenLocalNameWouldLeak
```

负向断言至少包含：

```cpp
EXPECT_NE(rendered.find("double result;\n  {"), std::string::npos);
```

- [ ] **Step 3: 运行正向/负向测试并确认它们先失败**

Run:

```bash
make -C "/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/ut/att" -j2 att_ut && \
"/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/ut/att/att_ut" --gtest_filter="TestAxesReorderSolverGen.GenSingleTenaryVar_FlattensSimpleBranchOuterBlock:TestAxesReorderSolverGen.GenSingleTenaryVar_DoesNotFlattenWhenResultDependsOnLocalAlias:TestAxesReorderSolverGen.GenSingleTenaryVar_DoesNotFlattenWhenMultipleResultWritesExist:TestAxesReorderSolverGen.GenSingleTenaryVar_DoesNotFlattenWhenNestedIfExists:TestAxesReorderSolverGen.GenSingleTenaryVar_DoesNotFlattenWhenLocalNameWouldLeak"
```

Expected:
- `att_ut` build 成功
- 至少正向 case 因 outer block 仍存在而失败
- 负向 case 若意外通过，需要确认是否只是当前实现尚未触发误压平，而不是测试构造无效

- [ ] **Step 4: 记录 red 状态的实际失败形态**

把关键失败片段记录到执行备注中，不改生产代码。

- [ ] **Step 5: 检查工作区，确认只新增测试**

Run:

```bash
git diff -- tests/autofuse/ut/att/testcase/solver_pass_gen/axes_reorder_gen/test_axes_reorder_gen.cpp
```

Expected:
- 只包含 simple-branch flatten 的正向/负向测试

---

### Task 2: 在 generator 渲染层实现严格匹配的 simple branch outer block flatten

**Files:**
- Modify: `compiler/graph/optimize/autofuse/att/generator/solver_pass_gen/axes_reorder_solver/axes_reorder_solver_gen.cpp`
- Test: `tests/autofuse/ut/att/testcase/solver_pass_gen/axes_reorder_gen/test_axes_reorder_gen.cpp`

- [ ] **Step 1: 先读现有 helper 边界，确认匹配入口**

重点函数：
- `SkipResultDeclWithoutInit(...)`
- `TryRenderSingleStmtInit(...)`
- `TryRenderSingleAliasBlockInit(...)`
- `RenderStructuredPerfDecl(...)`

确认新 helper 必须满足：
- 只处理结果声明后的固定 stmt 序列
- 不改变 canonical key / dedup 路径
- 不做递归泛化内联

- [ ] **Step 2: 实现最小 helper，不处理泛化场景**

新增 helper，例如：

```cpp
bool TryRenderSimpleBranchBlockInit(const StructuredPerfDecl &decl,
                                    const std::string &var_name,
                                    std::string &out)
```

严格按本计划 `Safety Contract` 实现；不要加“顺手支持更多模式”。

- [ ] **Step 3: 把 helper 以保守顺序接入 `RenderStructuredPerfDecl(...)`**

顺序：

```cpp
TryRenderSingleStmtInit
TryRenderSingleAliasBlockInit
TryRenderSimpleBranchBlockInit
```

- [ ] **Step 4: 运行正向/负向 focused UT，确认一起转绿**

Run:

```bash
make -C "/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/ut/att" -j2 att_ut && \
"/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/ut/att/att_ut" --gtest_filter="TestAxesReorderSolverGen.GenSingleTenaryVar_FlattensSimpleBranchOuterBlock:TestAxesReorderSolverGen.GenSingleTenaryVar_DoesNotFlattenWhenResultDependsOnLocalAlias:TestAxesReorderSolverGen.GenSingleTenaryVar_DoesNotFlattenWhenMultipleResultWritesExist:TestAxesReorderSolverGen.GenSingleTenaryVar_DoesNotFlattenWhenNestedIfExists:TestAxesReorderSolverGen.GenSingleTenaryVar_DoesNotFlattenWhenLocalNameWouldLeak"
```

Expected:
- 全部 PASS

- [ ] **Step 5: 回归 alias block flatten，不允许回退**

Run:

```bash
"/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/ut/att/att_ut" --gtest_filter=TestAxesReorderSolverGen.GenSolverClassImpl_FlattensTrivialAliasBlock
```

Expected:
- `[  PASSED  ] 1 test.`

- [ ] **Step 6: 补一个最小 dedup / 渲染稳定性回归检查**

要求：验证本次 renderer 层修改不会改掉已存在的 `content_to_first_var` 复用路径约束，且不会把“结构化路径覆盖”误退化成基于最终字符串形态的判断。若无现成测试，补一个最小 case：
- 相同 structured decl 的第二个变量仍渲染为 `double var2 = var1;`
- 不因 simple branch flatten 引入重复正文
- 受控压平实例仍通过结构化 IR 构建入口进入 renderer，而不是走 flat ternary 旁路

Run:

```bash
"/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/ut/att/att_ut" --gtest_filter=TestAxesReorderSolverGen.*Dedup*
```

若没有现成匹配测试，则新增最小 dedup UT 后运行对应单测。

- [ ] **Step 7: 检查 diff 范围**

Run:

```bash
git diff -- \
  compiler/graph/optimize/autofuse/att/generator/solver_pass_gen/axes_reorder_solver/axes_reorder_solver_gen.cpp \
  tests/autofuse/ut/att/testcase/solver_pass_gen/axes_reorder_gen/test_axes_reorder_gen.cpp
```

Expected:
- 只包含 simple-branch flatten helper 与对应测试

- [ ] **Step 8: 单独提交代码与 UT**

```bash
git add \
  compiler/graph/optimize/autofuse/att/generator/solver_pass_gen/axes_reorder_solver/axes_reorder_solver_gen.cpp \
  tests/autofuse/ut/att/testcase/solver_pass_gen/axes_reorder_gen/test_axes_reorder_gen.cpp

git commit -m "feat(att): flatten simple branch outer blocks"
```

---

### Task 3: 用真实 ST regenerated sample 验证样式是否变化

**Files:**
- Inspect: `build/tests/autofuse/st/att/add_layer_norm_autofuse_tiling_func_asc_graph0_schedule_result0_g0_3.cpp`
- Conditional modify: `.claude/worktrees/att-perf-structured-formula/docs/att_perf_task12_stage_a_verification.md`
- Conditional modify: `.claude/worktrees/att-perf-structured-formula/docs/att_perf_task12_stage_a_verification.json`

- [x] **Step 1: 跑最小 ST regenerate 命令**

Run:

```bash
cd "/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/st/att" && \
./att_st --gtest_filter=TestGenAddLayerNormalModelInfo.test_autofuse_v2_axes_reorder
```

Expected:
- `[  PASSED  ] 1 test.`

- [x] **Step 2: 扫描 `betaLocal_Load_load_node` / `mte2_pipe_head` 是否已压平**

Run:

```bash
grep -n "betaLocal_Load_load_node\|mte2_pipe_head" \
  "/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/st/att/add_layer_norm_autofuse_tiling_func_asc_graph0_schedule_result0_g0_3.cpp"
```

Expected:
- 至少能明确回答“已压平”或“未压平”
- 若未变化，记录为 `NOT_FLATTENED`，不要扩 scope

- [x] **Step 3: 再扫一次 trivial alias block，确认未回退**

Run:

```bash
grep -n "semantic_perf\|mean_out_Store_AIV_MTE3_contrib\|rstd_out_Store_AIV_MTE3_contrib" \
  "/home/zhangshengjie/code/GE3/ge/build/tests/autofuse/st/att/add_layer_norm_autofuse_tiling_func_asc_graph0_schedule_result0_g0_3.cpp"
```

Expected:
- `mean_out_Store_AIV_MTE3_contrib` / `rstd_out_Store_AIV_MTE3_contrib` 仍保持单行初始化
- 无旧 `semantic_perf -> result` alias block 回退

- [x] **Step 4: 只有在 regenerated sample 真实变化时才更新 Task 12 工件**

更新：
- `.claude/worktrees/att-perf-structured-formula/docs/att_perf_task12_stage_a_verification.md`
- `.claude/worktrees/att-perf-structured-formula/docs/att_perf_task12_stage_a_verification.json`

若 sample 未变化：
- 不强制改 docs
- 只在执行备注中记录 `NOT_FLATTENED`

- [ ] **Step 5: 若 docs 有变化，检查 diff 并单独提交**

Execution notes:
- targeted ST `TestGenAddLayerNormalModelInfo.test_autofuse_v2_axes_reorder` 已重新通过。
- regenerated sample 已确认：
  - `betaLocal_Load_load_node` 现为 `is_small_load_for_<result> ? small_load_perf_for_<result> : normal_load_perf_for_<result>` 的可读压平形态。
  - `mte2_pipe_head` 继续保持 direct conditional initializer，未回退为 nested ternary。
  - `mean_out_Store_AIV_MTE3_contrib` / `rstd_out_Store_AIV_MTE3_contrib` 仍保持单行初始化。
- Task 12 Stage A 工件已同步到上述真实结果。

```bash
git diff -- \
  .claude/worktrees/att-perf-structured-formula/docs/att_perf_task12_stage_a_verification.md \
  .claude/worktrees/att-perf-structured-formula/docs/att_perf_task12_stage_a_verification.json
```

Expected:
- 只反映本次 simple-branch flatten 的真实验证结果

如有变化再提交：

```bash
git add \
  .claude/worktrees/att-perf-structured-formula/docs/att_perf_task12_stage_a_verification.md \
  .claude/worktrees/att-perf-structured-formula/docs/att_perf_task12_stage_a_verification.json

git commit -m "docs(att): refresh stage a flatten verification"
```

---

## Done Criteria

- simple branch outer block flatten 仅在 generator 渲染层实现
- 正向 + 负向 UT 全部通过
- `GenSolverClassImpl_FlattensTrivialAliasBlock` 继续通过
- simple branch flatten 不影响 dedup / reuse 基本行为
- 受控压平实例仍被明确视为统一结构化 IR 路径的 Stage A 合格输出
- targeted ST regenerate 通过
- regenerated sample 已明确确认 simple branch 是否变化
- 若 sample 变化，Task 12 工件已同步；若未变化，不强制改 docs
- 仍未覆盖的场景明确列入 remaining gaps，而不是继续扩 scope
