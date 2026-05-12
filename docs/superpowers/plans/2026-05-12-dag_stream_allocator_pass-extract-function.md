# dag_stream_allocator_pass.cc 函数提取实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 将 dag_stream_allocator_pass.cc 中的 lambda 逻辑提取为独立的静态函数，使其可被 UT 测试直接调用。

**架构：** 新增头文件声明 RunMiniDAGStreamPass 函数，实现文件提取 lambda 逻辑，新增 UT 测试验证功能。

**技术栈：** C++、GE 图引擎框架、gtest 测试框架

---

## 文件结构

| 文件 | 职责 | 操作 |
|------|------|------|
| `compiler/graph/build/stream/dag_stream_allocator_pass.h` | 声明 RunMiniDAGStreamPass 函数 | 创建 |
| `compiler/graph/build/stream/dag_stream_allocator_pass.cc` | Pass 实现，提取 lambda 逻辑 | 修改 |
| `tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_ut_test.cc` | UT 测试文件 | 创建 |

---

### 任务 1：新增头文件

**文件：**
- 创建：`compiler/graph/build/stream/dag_stream_allocator_pass.h`

- [ ] **步骤 1：创建头文件**

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_GRAPH_BUILD_STREAM_DAG_STREAM_ALLOCATOR_PASS_H_
#define GE_GRAPH_BUILD_STREAM_DAG_STREAM_ALLOCATOR_PASS_H_

#include <memory>
#include "external/register/register_custom_pass.h"

namespace ge {
class ConstGraphPtr;
}

namespace minidag {
/**
 * MiniDAG Stream Pass 核心逻辑
 * 将 GE Graph 转换为 DAG，执行流分配策略，并将结果写回 GE Graph
 *
 * @param graph GE 图对象
 * @param context Stream Pass 上下文
 * @return ge::SUCCESS 成功，ge::FAILED 失败
 */
ge::Status RunMiniDAGStreamPass(
    const ge::ConstGraphPtr &graph,
    ge::StreamPassContext &context);
}  // namespace minidag

#endif  // GE_GRAPH_BUILD_STREAM_DAG_STREAM_ALLOCATOR_PASS_H_
```

---

### 任务 2：修改实现文件

**文件：**
- 修改：`compiler/graph/build/stream/dag_stream_allocator_pass.cc`

- [ ] **步骤 1：修改 dag_stream_allocator_pass.cc**

将现有代码（lambda 内逻辑）替换为：

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/build/stream/dag_stream_allocator_pass.h"
#include "graph/build/stream/dag_adapter.h"
#include "graph/build/dag/dag_stream_allocator.h"
#include "framework/common/debug/ge_log.h"

namespace minidag {
ge::Status RunMiniDAGStreamPass(
    const ge::ConstGraphPtr &graph,
    ge::StreamPassContext &context) {
  // 1. 从 GE Graph 构建 DAG
  std::shared_ptr<DAGGraph> dag;
  auto ret = DAGAdapter::FromGEGraph(graph, dag);
  if (ret != ge::GRAPH_SUCCESS || dag == nullptr) {
    GELOGE(ge::FAILED, "MiniDAGStreamPass failed: FromGEGraph returned %d", ret);
    return ge::FAILED;
  }

  // 2. 执行拓扑序流分配策略（当前为空实现）
  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByTopological(*dag, config);

  // 3. 分配 stream ID（基于策略返回的需求）
  for (int64_t i = 0; i < config.required_streams; ++i) {
    (void)context.AllocateNextStreamId();
  }

  // 4. 将 DAG 的 stream_id 写回 GE Graph
  auto refresh_ret = DAGAdapter::RefreshStreamIdsToGE(*dag, graph, context);
  return (refresh_ret == ge::GRAPH_SUCCESS) ? ge::SUCCESS : ge::FAILED;
}
}  // namespace minidag

// Pass 注册：调用提取的函数
REGISTER_CUSTOM_PASS("MiniDAGStreamPass")
    .CustomAllocateStreamPassFn([](const ge::ConstGraphPtr &graph,
                                    ge::StreamPassContext &context) -> ge::Status {
        return minidag::RunMiniDAGStreamPass(graph, context);
    })
    .Stage(ge::CustomPassStage::kAfterAssignLogicStream);
```

---

### 任务 3：新增 UT 测试文件

**文件：**
- 创建：`tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_ut_test.cc`

- [ ] **步骤 1：创建 UT 测试文件**

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <ge_running_env/ge_running_env_faker.h>
#include <ge_running_env/fake_op.h>
#include <common/share_graph.h>
#include "graph/build/stream/dag_stream_allocator_pass.h"
#include "graph_utils_ex.h"
#include "api/gelib/gelib.h"

namespace {

class DagStreamAllocatorPassUTTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    std::map<std::string, std::string> options;
    EXPECT_EQ(ge::GELib::Initialize(options), ge::SUCCESS);
    ge::GELib::GetInstance()->OpsKernelManagerObj().ops_kernel_store_.clear();

    GeRunningEnvFaker().Reset()
      .Install(FakeEngine("DNN_VM_GE_LOCAL").KernelInfoStore("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeEngine("AIcoreEngine").KernelInfoStore("AIcoreEngine"))
      .Install(FakeOp(ge::DATA).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeOp(ge::NETOUTPUT).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(FakeOp(ge::ADD).InfoStoreAndBuilder("AIcoreEngine"));

    // Engine config
    ge::EngineConfPtr conf1 = std::make_shared<ge::EngineConf>();
    conf1->id = "AIcoreEngine";
    conf1->scheduler_id = "scheduler";

    ge::EngineConfPtr conf2 = std::make_shared<ge::EngineConf>();
    conf2->id = "DNN_VM_GE_LOCAL";
    conf2->scheduler_id = "scheduler";
    conf2->skip_assign_stream = true;
    conf2->attach = true;

    ge::SchedulerConf scheduler_conf;
    scheduler_conf.cal_engines[conf1->id] = conf1;
    scheduler_conf.cal_engines[conf2->id] = conf2;

    auto instance_ptr = ge::GELib::GetInstance();
    instance_ptr->DNNEngineManagerObj().schedulers_["scheduler"] = scheduler_conf;
  }

  static void TearDownTestSuite() {
    GeRunningEnvFaker().Reset();
    ge::GELib::GetInstance()->Finalize();
  }
};

/**
 * 测试 RunMiniDAGStreamPass 正常执行
 */
TEST_F(DagStreamAllocatorPassUTTest, RunPass_Success) {
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  auto ge_graph = ge::GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  ge::StreamPassContext context;
  auto ret = minidag::RunMiniDAGStreamPass(ge_graph, context);
  EXPECT_EQ(ret, ge::SUCCESS);
}

/**
 * 测试 RunMiniDAGStreamPass 空图处理
 */
TEST_F(DagStreamAllocatorPassUTTest, RunPass_NullGraph) {
  ge::StreamPassContext context;
  auto ret = minidag::RunMiniDAGStreamPass(nullptr, context);
  EXPECT_EQ(ret, ge::FAILED);
}

/**
 * 测试 RunMiniDAGStreamPass 多次执行
 */
TEST_F(DagStreamAllocatorPassUTTest, RunPass_MultipleExecution) {
  auto compute_graph1 = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph1, nullptr);
  auto ge_graph1 = ge::GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph1);

  auto compute_graph2 = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph2, nullptr);
  auto ge_graph2 = ge::GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph2);

  ge::StreamPassContext context1, context2;

  auto ret1 = minidag::RunMiniDAGStreamPass(ge_graph1, context1);
  auto ret2 = minidag::RunMiniDAGStreamPass(ge_graph2, context2);

  EXPECT_EQ(ret1, ge::SUCCESS);
  EXPECT_EQ(ret2, ge::SUCCESS);
}

}  // namespace
```

---

### 任务 4：编译验证

**文件：**
- 验证：编译通过

- [ ] **步骤 1：编译 ge_compiler 模块**

```bash
bash build.sh --ge_compiler
```

预期：编译成功，无错误

---

### 任务 5：运行 UT 测试验证

**文件：**
- 验证：测试通过

- [ ] **步骤 1：运行新增测试**

使用 ge-dt-runner skill 编译并运行测试：
- 编译 ut_libge_multiparts_utest target
- 运行 DagStreamAllocatorPassUT 相关测试用例

预期：所有测试通过

---

### 任务 6：提交变更

**文件：**
- Commit：所有修改文件

- [ ] **步骤 1：提交代码变更**

```bash
git add compiler/graph/build/stream/dag_stream_allocator_pass.h \
        compiler/graph/build/stream/dag_stream_allocator_pass.cc \
        tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_ut_test.cc
git commit -m "$(cat <<'EOF'
refactor(dag_stream_allocator_pass): extract lambda to RunMiniDAGStreamPass

Extract lambda logic from REGISTER_CUSTOM_PASS macro into a standalone
static function RunMiniDAGStreamPass to enable direct UT testing.

Changes:
- Add dag_stream_allocator_pass.h header file
- Extract lambda logic to RunMiniDAGStreamPass function
- Add UT tests for RunMiniDAGStreamPass
EOF
)"
```

---

## 自检结果

1. **规格覆盖度**：规格中所有需求（头文件、实现、UT测试）都有对应任务。✓
2. **占位符扫描**：无 TODO、待定等占位符。✓
3. **类型一致性**：函数签名 `ge::Status RunMiniDAGStreamPass(const ge::ConstGraphPtr&, ge::StreamPassContext&)` 在头文件、实现、测试中一致。✓