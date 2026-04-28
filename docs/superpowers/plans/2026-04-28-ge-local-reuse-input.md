# GE Local 算子 ReuseInput 标记前移 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 GE Local 形状变换算子的 ReuseInput 标记逻辑从 Build 阶段前移到 Graph Optimizer 阶段

**Architecture:** 在 GeLocalGraphOptimizer::OptimizeOriginalGraphJudgeInsert 中新增 ReuseInput 设置逻辑，与 PhonyConcat/PhonySplit 统一处理；同时从 OpsKernelBuilder 中移除 CalcNodeOffsetByReuseInput 函数及映射表注册

**Tech Stack:** C++, GE Graph Optimizer, TensorUtils

---

## File Structure

### 修改文件

| 文件 | 职责 | 改动类型 |
|------|------|----------|
| `compiler/engines/local_engine/engine/ge_local_graph_optimizer.cc` | 图优化器实现 | 新增 ReuseInput 设置逻辑 |
| `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_calc_op_param.cc` | 算子参数计算 | 删除 CalcNodeOffsetByReuseInput 实现 |
| `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_calc_op_param.h` | 算子参数计算头文件 | 删除 CalcNodeOffsetByReuseInput 声明 |
| `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc` | 算子构建器 | 移除映射表中的注册条目 |
| `tests/ge/ut/ge/common/ge_local_engine_unittest.cc` | UT 测试 | 新增 ReuseInput 设置测试用例 |

---

### Task 1: 在 GeLocalGraphOptimizer 中新增 ReuseInput 设置逻辑

**Files:**
- Modify: `compiler/engines/local_engine/engine/ge_local_graph_optimizer.cc:37-59`

- [ ] **Step 1: 新增 include 头文件**

在 `ge_local_graph_optimizer.cc` 文件头部新增 include：

```cpp
#include "ge_local_graph_optimizer.h"
#include "graph/debug/ge_op_types.h"
#include "graph/compute_graph.h"
#include "graph/debug/ge_attr_define.h"
#include "framework/common/debug/ge_log.h"
#include "graph/utils/tensor_utils.h"
#include <set>
```

- [ ] **Step 2: 修改 OptimizeOriginalGraphJudgeInsert 实现**

替换 `ge_local_graph_optimizer.cc` 第 37-59 行的 `OptimizeOriginalGraphJudgeInsert` 方法：

```cpp
namespace {
const std::set<std::string> kReuseInputOps = {
    "Bitcast", "Flatten", "FlattenV2", "ExpandDims", "ReFormat",
    "Squeeze", "Unsqueeze", "SqueezeV2", "UnsqueezeV2",
    "SqueezeV3", "UnsqueezeV3"
};
}  // namespace

ge::Status GeLocalGraphOptimizer::OptimizeOriginalGraphJudgeInsert(ge::ComputeGraph& graph) {
    GELOGD("GeLocalGraphOptimizer OptimizeOriginalGraphJudgeInsert in.");

    bool is_unknown_shape = graph.GetGraphUnknownFlag();

    for (auto &node : graph.GetAllNodes()) {
        // 为形状变换算子设置 ReuseInput
        if (!is_unknown_shape && kReuseInputOps.count(node->GetType()) > 0) {
            ge::OpDescPtr op_desc = node->GetOpDesc();
            if (op_desc != nullptr && op_desc->GetOutputsSize() > 0) {
                auto output_desc = op_desc->MutableOutputDesc(0);
                if (output_desc != nullptr) {
                    ge::TensorUtils::SetReuseInput(*output_desc, true);
                    ge::TensorUtils::SetReuseInputIndex(*output_desc, 0);
                    GELOGI("GeLocal Op %s type %s set reuse input in GraphOptimizer.",
                           node->GetName().c_str(), node->GetType().c_str());
                }
            }
        }

        // PhonyConcat 处理（保持不变）
        if (node->GetType() == PHONYCONCAT) {
            ge::OpDescPtr op_desc = node->GetOpDesc();
            (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_NOTASK, true);
            (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_NOPADDING_CONTINUOUS_INPUT, true);
            (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_OUTPUT_REUSE_INPUT, true);
            (void)ge::AttrUtils::SetInt(op_desc, ge::ATTR_NAME_REUSE_INPUT_ON_DIM_INDEX, 0);
        }

        // PhonySplit 处理（保持不变）
        if (node->GetType() == PHONYSPLIT) {
            ge::OpDescPtr op_desc = node->GetOpDesc();
            (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_NOTASK, true);
            (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_NOPADDING_CONTINUOUS_OUTPUT, true);
            (void)ge::AttrUtils::SetBool(op_desc, ge::ATTR_NAME_OUTPUT_REUSE_INPUT, true);
            (void)ge::AttrUtils::SetInt(op_desc, ge::ATTR_NAME_REUSE_INPUT_ON_DIM_INDEX, 0);
        }
    }

    return SUCCESS;
}
```

- [ ] **Step 3: 编译验证**

Run: `bash build.sh --ge_executor -j8`
Expected: 编译成功，无错误

- [ ] **Step 4: Commit**

```bash
git add compiler/engines/local_engine/engine/ge_local_graph_optimizer.cc
git commit -m "feat: add ReuseInput setting in GeLocalGraphOptimizer for shape transform ops"
```

---

### Task 2: 从 OpsKernelBuilder 中移除 CalcNodeOffsetByReuseInput

**Files:**
- Modify: `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc:49-63`
- Modify: `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_calc_op_param.cc:361-374`
- Modify: `compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_calc_op_param.h:24`

- [ ] **Step 1: 移除映射表中的注册条目**

修改 `ge_local_ops_kernel_builder.cc` 第 49-63 行，移除 11 个算子的注册：

```cpp
std::map<std::string, CalcOpParamCall> calc_op_param_call = {
  {PHONYCONCAT, GeLocalOpsKernelBuilderCalcOpParam::CalcPhonyConcatNodeOffset},
  {PHONYSPLIT, GeLocalOpsKernelBuilderCalcOpParam::CalcPhonySplitNodeOffset}
};
```

- [ ] **Step 2: 删除 CalcNodeOffsetByReuseInput 函数实现**

删除 `ge_local_ops_kernel_calc_op_param.cc` 第 361-374 行：

```cpp
// 删除以下代码块：
graphStatus GeLocalOpsKernelBuilderCalcOpParam::CalcNodeOffsetByReuseInput(const Node &node) {
  auto owner_graph = node.GetOwnerComputeGraphBarePtr();
  GE_ASSERT_NOTNULL(owner_graph);
  if (!owner_graph->GetGraphUnknownFlag()) {
    auto op_desc = node.GetOpDescBarePtr();
    GE_ASSERT_NOTNULL(op_desc);
    const auto &output_desc = op_desc->MutableOutputDesc(0);
    GE_ASSERT_NOTNULL(output_desc);
    ge::TensorUtils::SetReuseInput(*output_desc, true);
    ge::TensorUtils::SetReuseInputIndex(*output_desc, 0);
    GELOGI("GeLocal Op %s type %s set reuse input.", node.GetName().c_str(), node.GetType().c_str());
  }
  return ge::SUCCESS;
}
```

- [ ] **Step 3: 删除头文件声明**

删除 `ge_local_ops_kernel_calc_op_param.h` 第 24 行：

```cpp
// 删除这一行：
  static graphStatus CalcNodeOffsetByReuseInput(const Node &node);
```

- [ ] **Step 4: 编译验证**

Run: `bash build.sh --ge_executor -j8`
Expected: 编译成功，无错误

- [ ] **Step 5: Commit**

```bash
git add compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.cc \
        compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_calc_op_param.cc \
        compiler/engines/local_engine/ops_kernel_store/ge_local_ops_kernel_calc_op_param.h
git commit -m "refactor: remove CalcNodeOffsetByReuseInput from OpsKernelBuilder"
```

---

### Task 3: 新增 UT 测试用例

**Files:**
- Modify: `tests/ge/ut/ge/common/ge_local_engine_unittest.cc:81-120`

- [ ] **Step 1: 新增 ReuseInput 测试用例**

在 `ge_local_engine_unittest.cc` 第 120 行后新增测试用例：

```cpp
TEST_F(UtestGeLocalEngine, GeLocalGraphOptimizer_ReuseInput) {
  DEF_GRAPH(test_reuse) {
    CHAIN(NODE("data", "Data")->NODE("flatten", "Flatten")->NODE("netoutput", "NetOutput"));
  };
  auto graph = ToGeGraph(test_reuse);
  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);

  // 设置为静态 shape
  compute_graph->SetGraphUnknownFlag(false);

  GeLocalGraphOptimizer optimizer;
  EXPECT_EQ(optimizer.OptimizeOriginalGraphJudgeInsert(*compute_graph.get()), SUCCESS);

  auto node_flatten = compute_graph->FindNode("flatten");
  ASSERT_NE(node_flatten, nullptr);
  auto op_desc = node_flatten->GetOpDesc();
  ASSERT_NE(op_desc, nullptr);
  auto output_desc = op_desc->MutableOutputDesc(0);
  ASSERT_NE(output_desc, nullptr);

  bool reuse_input = false;
  EXPECT_EQ(ge::TensorUtils::GetReuseInput(*output_desc, reuse_input), GRAPH_SUCCESS);
  EXPECT_EQ(reuse_input, true);

  uint32_t reuse_index = 999;
  EXPECT_EQ(ge::TensorUtils::GetReuseInputIndex(*output_desc, reuse_index), GRAPH_SUCCESS);
  EXPECT_EQ(reuse_index, 0);
}

TEST_F(UtestGeLocalEngine, GeLocalGraphOptimizer_ReuseInput_UnknownShape) {
  DEF_GRAPH(test_unknown) {
    CHAIN(NODE("data", "Data")->NODE("squeeze", "Squeeze")->NODE("netoutput", "NetOutput"));
  };
  auto graph = ToGeGraph(test_unknown);
  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);

  // 设置为动态 shape
  compute_graph->SetGraphUnknownFlag(true);

  GeLocalGraphOptimizer optimizer;
  EXPECT_EQ(optimizer.OptimizeOriginalGraphJudgeInsert(*compute_graph.get()), SUCCESS);

  auto node_squeeze = compute_graph->FindNode("squeeze");
  ASSERT_NE(node_squeeze, nullptr);
  auto op_desc = node_squeeze->GetOpDesc();
  ASSERT_NE(op_desc, nullptr);
  auto output_desc = op_desc->MutableOutputDesc(0);
  ASSERT_NE(output_desc, nullptr);

  // 动态 shape 场景不应设置 ReuseInput
  bool reuse_input = true;
  auto ret = ge::TensorUtils::GetReuseInput(*output_desc, reuse_input);
  // 如果未设置，GetReuseInput 可能返回失败或返回 false
  if (ret == GRAPH_SUCCESS) {
    EXPECT_EQ(reuse_input, false);
  }
}
```

- [ ] **Step 2: 编译 UT**

Run: `bash build.sh --ge_executor --build_type=Debug -j8`
Expected: 编译成功

- [ ] **Step 3: 运行 UT 验证**

Run: `cd build_ut && ctest -R UtestGeLocalEngine -V`
Expected: 所有测试用例 PASS，包括新增的 GeLocalGraphOptimizer_ReuseInput 和 GeLocalGraphOptimizer_ReuseInput_UnknownShape

- [ ] **Step 4: Commit**

```bash
git add tests/ge/ut/ge/common/ge_local_engine_unittest.cc
git commit -m "test: add UT for ReuseInput setting in GeLocalGraphOptimizer"
```

---

### Task 4: 验证整体编译和测试

- [ ] **Step 1: 完整编译**

Run: `bash build.sh -j8`
Expected: 所有组件编译成功

- [ ] **Step 2: 运行相关 UT**

Run: `cd build_ut && ctest -R ge_local -V`
Expected: 所有 ge_local 相关测试通过

- [ ] **Step 3: 验证编译产物**

确认修改后的编译产物与修改前行为一致：
- 检查 OM 文件中 ReuseInput 属性是否正确序列化
- 可通过已有 ST 测试验证

- [ ] **Step 4: Final Commit**

```bash
git commit -m "feat: move ReuseInput setting from CalcOpRunningParam to GraphOptimizer

Move ReuseInput marking for shape transform ops (Bitcast, Flatten, Squeeze, etc.)
from OpsKernelBuilder::CalcOpRunningParam (Build stage) to
GeLocalGraphOptimizer::OptimizeOriginalGraphJudgeInsert (graph optimization stage).

This aligns with PhonyConcat/PhonySplit handling and completes memory reuse
planning earlier in the compilation pipeline."
```

---

## Self-Review

### 1. Spec coverage

| Spec 需求 | 对应 Task |
|-----------|-----------|
| 在 OptimizeOriginalGraphJudgeInsert 中设置 ReuseInput | Task 1 |
| 11 种算子类型覆盖 | Task 1 (kReuseInputOps) |
| 静态 Shape 场景设置 | Task 1 (!is_unknown_shape) |
| 动态 Shape 场景跳过 | Task 1 (is_unknown_shape 判断) |
| PhonyConcat/Split 不变 | Task 1 (保留原逻辑) |
| 移除 CalcNodeOffsetByReuseInput | Task 2 |
| 移除映射表注册 | Task 2 |
| UT 测试静态场景 | Task 3 (GeLocalGraphOptimizer_ReuseInput) |
| UT 测试动态场景 | Task 3 (GeLocalGraphOptimizer_ReuseInput_UnknownShape) |
| 编译验证 | Task 1, 2, 4 |

**无遗漏**

### 2. Placeholder scan

- 无 TBD/TODO
- 所有代码步骤包含完整实现
- 所有命令包含预期输出

### 3. Type consistency

- `kReuseInputOps` 使用 `std::set<std::string>`，与遍历逻辑一致
- `TensorUtils::SetReuseInput` 和 `SetReuseInputIndex` 签名与头文件一致
- `GetGraphUnknownFlag()` 返回值类型为 bool，与 `is_unknown_shape` 一致
- 测试用例使用 `GetReuseInput` 和 `GetReuseInputIndex` 验证，与设置接口对应

**无类型不一致**

---

Plan complete and saved to `docs/superpowers/plans/2026-04-28-ge-local-reuse-input.md`. Two execution options:

**1. Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints

**Which approach?**
