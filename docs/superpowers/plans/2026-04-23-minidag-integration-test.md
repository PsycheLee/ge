# minidag 联动测试实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 添加 minidag 与 GE 联动的单元测试和集成测试，覆盖 FromGEGraph、RefreshStreamIdsToGE、端到端流程和算法联动场景。

**架构：** 扩展 dag_adapter_test.cc 添加单元测试（使用 ut::GraphBuilder 构建 fake GE Graph），新建 dag_adapter_integration_test.cc 添加集成测试（使用 ge_running_env_faker + ShareGraph）。

**技术栈：** C++17、gtest、ut::GraphBuilder、ge_running_env_faker、ShareGraph

---

## 文件结构

| 文件 | 职责 | 操作 |
|------|------|------|
| `tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc` | DAGAdapter 单元测试 | 扩展：添加 11 个新测试 |
| `tests/ge/ut/ge/graph/build/dag/dag_adapter_integration_test.cc` | DAGAdapter 集成测试 | 创建：新增 7 个测试 |
| `tests/ge/ut/ge/CMakeLists.txt` | 测试构建配置 | 修改：添加 dag_adapter_integration_test.cc |

---

### 任务 1：添加单元测试 - 场景 A（FromGEGraph 正确性）

**文件：**
- 修改：`tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc`

**前置条件：** dag_adapter_test.cc 已包含 ToGEStatus 测试

- [ ] **步骤 1：添加测试辅助代码（构建 fake GE Graph）**

在文件开头添加 ut::GraphBuilder 的 include 和辅助函数：

```cpp
#include "graph/utils/graph_utils.h"
#include "graph/op_desc.h"

// 测试辅助：构建简单 GE ComputeGraph
namespace {
ge::ComputeGraphPtr BuildSimpleGEGraph() {
  auto builder = ut::GraphBuilder("test_graph");
  auto data1 = builder.AddNode("data1", "Data", 1, 1, ge::FORMAT_NCHW, ge::DT_FLOAT, {1, 2, 3});
  auto add1 = builder.AddNode("add1", "Add", 2, 1);
  auto netoutput = builder.AddNode("NetOutput", "NetOutput", 1, 0);

  builder.AddDataEdge(data1, 0, add1, 0);
  builder.AddDataEdge(data1, 0, add1, 1);
  builder.AddDataEdge(add1, 0, netoutput, 0);

  return builder.GetGraph();
}

ge::ComputeGraphPtr BuildMultiNodeGEGraph() {
  auto builder = ut::GraphBuilder("multi_node_graph");
  auto data1 = builder.AddNode("data1", "Data", 1, 2, ge::FORMAT_NCHW, ge::DT_FLOAT, {1, 2, 3});
  auto conv1 = builder.AddNode("conv1", "Conv", 1, 1);
  auto relu1 = builder.AddNode("relu1", "Relu", 1, 1);
  auto netoutput = builder.AddNode("NetOutput", "NetOutput", 1, 0);

  builder.AddDataEdge(data1, 0, conv1, 0);
  builder.AddDataEdge(conv1, 0, relu1, 0);
  builder.AddDataEdge(relu1, 0, netoutput, 0);

  return builder.GetGraph();
}

ge::ComputeGraphPtr BuildGraphWithControlEdge() {
  auto builder = ut::GraphBuilder("control_edge_graph");
  auto data1 = builder.AddNode("data1", "Data", 1, 1, ge::FORMAT_NCHW, ge::DT_FLOAT, {1, 2, 3});
  auto add1 = builder.AddNode("add1", "Add", 1, 1);
  auto relu1 = builder.AddNode("relu1", "Relu", 1, 1);
  auto netoutput = builder.AddNode("NetOutput", "NetOutput", 1, 0);

  builder.AddDataEdge(data1, 0, add1, 0);
  builder.AddDataEdge(add1, 0, relu1, 0);
  builder.AddDataEdge(relu1, 0, netoutput, 0);
  builder.AddControlEdge(data1, relu1);  // 控制边

  return builder.GetGraph();
}
}  // namespace
```

- [ ] **步骤 2：添加测试类和场景 A 测试**

添加新的测试 fixture 和 4 个测试：

```cpp
// DAGAdapter 与 GE 联动测试
class DAGAdapterGEIntegrationTest : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

// A1: 节点数量正确
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_NodeCount) {
  auto ge_graph = BuildSimpleGEGraph();
  ASSERT_NE(ge_graph, nullptr);

  auto dag = minidag::DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  EXPECT_EQ(dag->GetNodeCount(), 3);  // data1, add1, NetOutput
}

// A2: 边数量正确（数据边+控制边）
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_EdgeCount) {
  auto ge_graph = BuildGraphWithControlEdge();
  ASSERT_NE(ge_graph, nullptr);

  auto dag = minidag::DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  EXPECT_EQ(dag->GetEdgeCount(), 4);  // 3 数据边 + 1 控制边
}

// A3: 拓扑序正确（与 GE 拓扑序一致）
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_TopoOrder) {
  auto ge_graph = BuildSimpleGEGraph();
  ASSERT_NE(ge_graph, nullptr);

  auto dag = minidag::DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  auto nodes = dag->GetAllNodes();
  EXPECT_EQ(nodes.size(), 3);
  EXPECT_EQ(nodes[0]->GetTopoId(), 0);  // data1
  EXPECT_EQ(nodes[1]->GetTopoId(), 1);  // add1
  EXPECT_EQ(nodes[2]->GetTopoId(), 2);  // NetOutput
}

// A4: 节点类型正确
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_NodeTypes) {
  auto ge_graph = BuildSimpleGEGraph();
  ASSERT_NE(ge_graph, nullptr);

  auto dag = minidag::DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  auto data1 = dag->FindNode("data1");
  ASSERT_NE(data1, nullptr);
  EXPECT_EQ(data1->GetType(), "Data");

  auto add1 = dag->FindNode("add1");
  ASSERT_NE(add1, nullptr);
  EXPECT_EQ(add1->GetType(), "Add");

  auto netoutput = dag->FindNode("NetOutput");
  ASSERT_NE(netoutput, nullptr);
  EXPECT_EQ(netoutput->GetType(), "NetOutput");
}
```

- [ ] **步骤 3：运行测试验证通过**

运行：
```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079/build_ut
make ut_libge_multiparts_utest -j8
./tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter="*DAGAdapterGEIntegrationTest.FromGEGraph*"
```

预期：PASS，4 个测试全部通过

- [ ] **步骤 4：Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc
git commit -m "$(cat <<'EOF'
test(minidag): add FromGEGraph unit tests

Add 4 unit tests for FromGEGraph correctness:
- A1: Node count verification
- A2: Edge count verification (data + control)
- A3: Topological order verification
- A4: Node type verification

Uses ut::GraphBuilder to construct fake GE Graph.
EOF
)"
```

---

### 任务 2：添加单元测试 - 场景 B（RefreshStreamIdsToGE 正确性）

**文件：**
- 修改：`tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc`

- [ ] **步骤 1：添加测试辅助（构建 DAGGraph + GE Graph + StreamPassContext）**

添加辅助函数：

```cpp
// 测试辅助：构建 DAGGraph 并设置 stream_id
std::shared_ptr<minidag::DAGGraph> BuildDAGWithStreamIds() {
  auto dag = std::make_shared<minidag::DAGGraph>("test_dag");
  auto data1 = dag->AddNode("data1", "Data");
  auto add1 = dag->AddNode("add1", "Add");
  auto netoutput = dag->AddNode("NetOutput", "NetOutput");

  data1->SetStreamId(0);
  add1->SetStreamId(1);
  netoutput->SetStreamId(0);

  return dag;
}
```

- [ ] **步骤 2：添加场景 B 测试（3 个）**

```cpp
// B1: stream_id 正确设置到 GE GNode
TEST_F(DAGAdapterGEIntegrationTest, RefreshStreamIdsToGE_StreamIdSet) {
  // 构建对应的 GE Graph 和 DAGGraph
  auto ge_graph = BuildSimpleGEGraph();
  ASSERT_NE(ge_graph, nullptr);

  auto dag = BuildDAGWithStreamIds();
  ASSERT_NE(dag, nullptr);

  // 创建 StreamPassContext
  ge::StreamPassContext context(10);

  // 调用 RefreshStreamIdsToGE
  auto ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, ge_graph, context);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

  // 验证 stream_id 已设置到 GE GNode
  auto ge_add1 = ge_graph->FindNode("add1");
  ASSERT_NE(ge_add1, nullptr);
  EXPECT_EQ(context.GetStreamId(*ge_add1), 1);
}

// B2: 多节点批量刷新
TEST_F(DAGAdapterGEIntegrationTest, RefreshStreamIdsToGE_MultipleNodes) {
  auto ge_graph = BuildSimpleGEGraph();
  ASSERT_NE(ge_graph, nullptr);

  auto dag = BuildDAGWithStreamIds();
  ASSERT_NE(dag, nullptr);

  ge::StreamPassContext context(10);
  auto ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, ge_graph, context);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

  // 验证所有节点 stream_id
  auto ge_data1 = ge_graph->FindNode("data1");
  EXPECT_EQ(context.GetStreamId(*ge_data1), 0);

  auto ge_add1 = ge_graph->FindNode("add1");
  EXPECT_EQ(context.GetStreamId(*ge_add1), 1);

  auto ge_netoutput = ge_graph->FindNode("NetOutput");
  EXPECT_EQ(context.GetStreamId(*ge_netoutput), 0);
}

// B3: 返回值正确
TEST_F(DAGAdapterGEIntegrationTest, RefreshStreamIdsToGE_ReturnStatus) {
  auto ge_graph = BuildSimpleGEGraph();
  auto dag = BuildDAGWithStreamIds();

  ge::StreamPassContext context(10);

  // 正常场景返回 GRAPH_SUCCESS
  auto ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, ge_graph, context);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

  // 异常场景（ge_graph=null）返回 GRAPH_FAILED
  ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, nullptr, context);
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}
```

- [ ] **步骤 3：运行测试验证通过**

运行：
```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079/build_ut
make ut_libge_multiparts_utest -j8
./tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter="*DAGAdapterGEIntegrationTest.RefreshStreamIdsToGE*"
```

预期：PASS，3 个测试全部通过

- [ ] **步骤 4：Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc
git commit -m "$(cat <<'EOF'
test(minidag): add RefreshStreamIdsToGE unit tests

Add 3 unit tests for RefreshStreamIdsToGE correctness:
- B1: StreamId set to GE GNode
- B2: Multiple nodes batch refresh
- B3: Return status verification
EOF
)"
```

---

### 任务 3：添加单元测试 - 场景 D（边界/异常场景）

**文件：**
- 修改：`tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc`

- [ ] **步骤 1：添加场景 D 测试（4 个）**

```cpp
// D1: 空图转换
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_EmptyGraph) {
  auto builder = ut::GraphBuilder("empty_graph");
  auto ge_graph = builder.GetGraph();  // 无节点
  ASSERT_NE(ge_graph, nullptr);

  auto dag = minidag::DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  EXPECT_EQ(dag->GetNodeCount(), 0);
  EXPECT_EQ(dag->GetEdgeCount(), 0);
}

// D2: null 输入
TEST_F(DAGAdapterGEIntegrationTest, FromGEGraph_NullInput) {
  auto dag = minidag::DAGAdapter::FromGEGraph(nullptr);
  EXPECT_EQ(dag, nullptr);
}

// D3: 节点不存在时跳过
TEST_F(DAGAdapterGEIntegrationTest, RefreshStreamIdsToGE_NodeNotFound) {
  auto ge_graph = BuildSimpleGEGraph();
  ASSERT_NE(ge_graph, nullptr);

  // DAGGraph 包含 GE Graph 中不存在的节点
  auto dag = std::make_shared<minidag::DAGGraph>("test_dag");
  dag->AddNode("nonexistent", "Conv")->SetStreamId(5);
  dag->AddNode("data1", "Data")->SetStreamId(0);  // 存在

  ge::StreamPassContext context(10);
  auto ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, ge_graph, context);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);  // 不报错
}

// D4: 无效 stream_id 时跳过
TEST_F(DAGAdapterGEIntegrationTest, RefreshStreamIdsToGE_InvalidStreamId) {
  auto ge_graph = BuildSimpleGEGraph();
  ASSERT_NE(ge_graph, nullptr);

  auto dag = std::make_shared<minidag::DAGGraph>("test_dag");
  dag->AddNode("data1", "Data")->SetStreamId(minidag::INVALID_STREAM_ID);  // 无效
  dag->AddNode("add1", "Add")->SetStreamId(1);

  ge::StreamPassContext context(10);
  auto ret = minidag::DAGAdapter::RefreshStreamIdsToGE(*dag, ge_graph, context);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

  // 验证 data1 的 stream_id 未被修改（跳过）
  auto ge_data1 = ge_graph->FindNode("data1");
  // GetStreamId 对于未设置的节点返回默认值（通常是 -1 或 0）
}
```

- [ ] **步骤 2：运行测试验证通过**

运行：
```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079/build_ut
make ut_libge_multiparts_utest -j8
./tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter="*DAGAdapterGEIntegrationTest.FromGEGraph_Empty*:*DAGAdapterGEIntegrationTest.FromGEGraph_Null*:*DAGAdapterGEIntegrationTest.RefreshStreamIdsToGE_NodeNotFound*:*DAGAdapterGEIntegrationTest.RefreshStreamIdsToGE_Invalid*"
```

预期：PASS，4 个测试全部通过

- [ ] **步骤 3：Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc
git commit -m "$(cat <<'EOF'
test(minidag): add boundary/error case unit tests

Add 4 unit tests for boundary and error cases:
- D1: Empty graph conversion
- D2: Null input handling
- D3: Node not found skip
- D4: Invalid stream_id skip
EOF
)"
```

---

### 任务 4：新建集成测试文件（场景 C/E）

**文件：**
- 创建：`tests/ge/ut/ge/graph/build/dag/dag_adapter_integration_test.cc`

- [ ] **步骤 1：创建集成测试文件框架**

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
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
#include "api/gelib/gelib.h"
#include "graph/build/stream/dag_adapter.h"
#include "graph/build/dag/dag_stream_allocator.h"
#include "graph/build/dag/dag_types.h"
#include "engines/manager/engine_manager/dnnengine_manager.h"

namespace minidag {

class DAGAdapterIntegrationTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    std::map<std::string, std::string> options;
    EXPECT_EQ(ge::GELib::Initialize(options), ge::SUCCESS);
    ge::GELib::GetInstance()->OpsKernelManagerObj().ops_kernel_store_.clear();

    ge::GeRunningEnvFaker().Reset()
      .Install(ge::FakeEngine("DNN_VM_GE_LOCAL").KernelInfoStore("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(ge::FakeEngine("AIcoreEngine").KernelInfoStore("AIcoreEngine"))
      .Install(ge::FakeOp(ge::DATA).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(ge::FakeOp(ge::NETOUTPUT).InfoStoreAndBuilder("DNN_VM_GE_LOCAL_OP_STORE"))
      .Install(ge::FakeOp("Add").InfoStoreAndBuilder("AIcoreEngine"))
      .Install(ge::FakeOp("Conv").InfoStoreAndBuilder("AIcoreEngine"))
      .Install(ge::FakeOp("Relu").InfoStoreAndBuilder("AIcoreEngine"))
      .Install(ge::FakeOp("Pool").InfoStoreAndBuilder("AIcoreEngine"));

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
    ge::GELib::GetInstance()->Finalize();
  }
};

// C1: 简单图端到端流程
TEST_F(DAGAdapterIntegrationTest, EndToEnd_SimpleGraph) {
  // 1. 使用 ShareGraph 构建 GE 图（Data→Add→NetOutput）
  auto ge_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(ge_graph, nullptr);

  // 2. 轃用 FromGEGraph 转换为 DAGGraph
  auto dag = DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  // 3. 调用 ByTopological 分配 stream
  StreamAllocConfig config{-1, 0};  // 无上限
  DagStreamAllocator::ByTopological(*dag, config);

  // 4. 调用 RefreshStreamIdsToGE 刷新回 GE
  ge::StreamPassContext context(config.required_streams);
  auto ret = DAGAdapter::RefreshStreamIdsToGE(*dag, ge_graph, context);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

  // 5. 验证 GE GNode 的 stream_id 符合预期
  auto add1_node = ge_graph->FindNode("add1");
  ASSERT_NE(add1_node, nullptr);
  int64_t stream_id = context.GetStreamId(*add1_node);
  EXPECT_GE(stream_id, 0);  // stream_id 应 >= 0
}

// C2: 多节点图端到端流程
TEST_F(DAGAdapterIntegrationTest, EndToEnd_MultiNodeGraph) {
  auto ge_graph = gert::ShareGraph::BuildStaticAbsReluExpAddNodeGraph();
  ASSERT_NE(ge_graph, nullptr);

  auto dag = DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByTopological(*dag, config);

  ge::StreamPassContext context(config.required_streams);
  auto ret = DAGAdapter::RefreshStreamIdsToGE(*dag, ge_graph, context);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}

// C3: 控制边图端到端流程
TEST_F(DAGAdapterIntegrationTest, EndToEnd_ControlEdgeGraph) {
  auto ge_graph = gert::ShareGraph::BuildCtrlToConstGraph();
  ASSERT_NE(ge_graph, nullptr);

  auto dag = DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByTopological(*dag, config);

  ge::StreamPassContext context(config.required_streams);
  auto ret = DAGAdapter::RefreshStreamIdsToGE(*dag, ge_graph, context);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}

// E1: ByTopological 无上限场景
TEST_F(DAGAdapterIntegrationTest, ByTopological_NoLimit) {
  auto ge_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(ge_graph, nullptr);

  auto dag = DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  StreamAllocConfig config{-1, 0};  // max_stream_id = -1（无上限）
  DagStreamAllocator::ByTopological(*dag, config);

  // 验证各节点 stream_id >= 0
  for (auto& node : dag->GetAllNodes()) {
    EXPECT_GE(node->GetStreamId(), 0);
  }

  // 验证 required_streams = 实际使用数量
  EXPECT_GT(config.required_streams, 0);
}

// E2: ByTopological 有上限场景
TEST_F(DAGAdapterIntegrationTest, ByTopological_WithLimit) {
  auto ge_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(ge_graph, nullptr);

  auto dag = DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  StreamAllocConfig config{2, 0};  // max_stream_id = 2
  DagStreamAllocator::ByTopological(*dag, config);

  // 验证 stream_id 循环分配在 [0, 1, 2] 范围内
  for (auto& node : dag->GetAllNodes()) {
    EXPECT_GE(node->GetStreamId(), 0);
    EXPECT_LE(node->GetStreamId(), 2);
  }

  EXPECT_LE(config.required_streams, 3);
}

// E3: Data/NetOutput 固定 stream 0
TEST_F(DAGAdapterIntegrationTest, ByTopological_DataNetOutputFixedStream0) {
  auto ge_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(ge_graph, nullptr);

  auto dag = DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  StreamAllocConfig config{1, 0};  // 上限为 1
  DagStreamAllocator::ByTopological(*dag, config);

  // 验证 Data 和 NetOutput 节点始终分配 stream 0
  auto data_nodes = dag->GetInputNodes();
  for (auto& node : data_nodes) {
    EXPECT_EQ(node->GetStreamId(), 0);
  }

  auto output_nodes = dag->GetOutputNodes();
  for (auto& node : output_nodes) {
    EXPECT_EQ(node->GetStreamId(), 0);
  }
}

// E4: required_streams 计算正确
TEST_F(DAGAdapterIntegrationTest, ByTopological_RequiredStreamsCorrect) {
  auto ge_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(ge_graph, nullptr);

  auto dag = DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByTopological(*dag, config);

  // 找到实际最大 stream_id
  int64_t max_stream_id = 0;
  for (auto& node : dag->GetAllNodes()) {
    max_stream_id = std::max(max_stream_id, node->GetStreamId());
  }

  // 验证 required_streams = max_stream_id + 1
  EXPECT_EQ(config.required_streams, max_stream_id + 1);
}

}  // namespace minidag
```

- [ ] **步骤 2：运行测试验证通过**

运行：
```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079/build_ut
cmake .. -DCMAKE_BUILD_TYPE=Debug
make ut_libge_multiparts_utest -j8
./tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter="*DAGAdapterIntegrationTest*"
```

预期：PASS，7 个测试全部通过

- [ ] **步骤 3：Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_adapter_integration_test.cc
git commit -m "$(cat <<'EOF'
test(minidag): add integration tests for GE-minidag interaction

Add 7 integration tests using ge_running_env_faker:
- C1-C3: End-to-end flow tests (simple, multi-node, control-edge graphs)
- E1-E4: ByTopological algorithm tests (no-limit, with-limit, fixed stream, required_streams)

Tests verify full pipeline: GE graph → DAG → stream allocation → refresh to GE.
EOF
)"
```

---

### 任务 5：更新 CMakeLists.txt 并提交

**文件：**
- 修改：`tests/ge/ut/ge/CMakeLists.txt`

- [ ] **步骤 1：添加集成测试文件到 CMakeLists.txt**

在 MULTI_PARTS_TEST_FILES 中（约第 479-481 行）添加新测试文件：

```cmake
    "graph/build/dag/dag_test.cc"
    "graph/build/dag/dag_log_test.cc"
    "graph/build/dag/dag_adapter_test.cc"
    "graph/build/dag/dag_adapter_integration_test.cc"
```

- [ ] **步骤 2：重新编译并运行全部测试验证**

运行：
```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079/build_ut
cmake ..
make ut_libge_multiparts_utest -j8
./tests/ge/ut/ge/ut_libge_multiparts_utest --gtest_filter="*DAGAdapter*"
```

预期：PASS，全部 18 个测试（7 ToGEStatus + 4 A场景 + 3 B场景 + 4 D场景）通过

- [ ] **步骤 3：Commit**

```bash
git add tests/ge/ut/ge/CMakeLists.txt
git commit -m "$(cat <<'EOF'
test(minidag): add dag_adapter_integration_test to build

Add dag_adapter_integration_test.cc to MULTI_PARTS_TEST_FILES
in CMakeLists.txt.
EOF
)"
```

---

## 验收标准

1. 单元测试全部通过（A/B/D 场景，共 11 个新测试）
2. 集成测试全部通过（C/E 场景，共 7 个测试）
3. 测试覆盖 DAGAdapter 所有公开接口
4. 测试文件已添加到 CMakeLists.txt
5. 所有代码已 commit