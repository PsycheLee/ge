# 同步 PR #2082 检视意见实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 将 PR #2082 的 minidag 相关检视意见修复选择性同步到 dev_dag_develop 分支，删除无用接口、删除 Apply 函数、改造错误处理、完善测试。

**架构：** 在现有 minidag 模块基础上，删除 DAGGraph 无用接口、删除 DagStreamAllocator::Apply、改造 DAGAdapter 错误处理为 graphStatus 返回值，同步更新测试代码。

**技术栈：** C++、GE Graph Engine、gtest

---

## 文件结构

| 文件 | 职责 | 改动类型 |
|------|------|----------|
| `compiler/graph/build/dag/dag_graph.h` | DAG 图数据结构头文件 | 删除接口声明 |
| `compiler/graph/build/dag/dag_graph.cc` | DAG 图数据结构实现 | 删除接口实现 |
| `compiler/graph/build/dag/dag_stream_allocator.h` | 流分配器头文件 | 删除 Apply 相关声明 |
| `compiler/graph/build/dag/dag_stream_allocator.cc` | 流分配器实现 | 删除 Apply 实现 |
| `compiler/graph/build/stream/dag_adapter.h` | GE-DAG 转换器头文件 | 改造接口签名 |
| `compiler/graph/build/stream/dag_adapter.cc` | GE-DAG 转换器实现 | 改造错误处理 |
| `compiler/graph/build/stream/dag_stream_allocator_pass.cc` | MiniDAG Stream Pass | 删除匿名函数，改用直接调用 |
| `tests/ge/ut/ge/graph/build/dag/dag_test.cc` | DAGGraph 单元测试 | 删除无用测试 |
| `tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc` | DAGAdapter 单元测试 | 适配新签名 |
| `tests/ge/ut/ge/graph/build/dag/dag_adapter_integration_test.cc` | DAGAdapter 集成测试 | 删除无用调用，适配新签名 |
| `tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_test.cc` | MiniDAG Stream Pass 测试 | 适配新签名 |

---

### 任务 1：删除 DAGGraph::GetInputNodes 和 GetOutputNodes 接口声明

**文件：**
- 修改：`compiler/graph/build/dag/dag_graph.h:37-38`

- [ ] **步骤 1：删除接口声明**

删除 `dag_graph.h` 第 37-38 行的接口声明：

```cpp
// 删除这两行：
std::vector<std::shared_ptr<DAGNode>> GetInputNodes() const;
std::vector<std::shared_ptr<DAGNode>> GetOutputNodes() const;
```

改动后的 `dag_graph.h` 完整接口部分（行 26-39）：

```cpp
class DAGGraph {
 public:
  explicit DAGGraph(const std::string& name);
  std::string GetName() const;
  size_t GetNodeCount() const;
  size_t GetEdgeCount() const;
  std::shared_ptr<DAGNode> AddNode(const std::string& name, const std::string& type);
  std::shared_ptr<DAGNode> FindNode(const std::string& name) const;
  std::vector<std::shared_ptr<DAGNode>> GetAllNodes() const;
  graphStatus AddEdge(std::shared_ptr<DAGNode> src, int32_t src_port,
                      std::shared_ptr<DAGNode> dst, int32_t dst_port);
  std::vector<std::shared_ptr<DAGEdge>> GetAllEdges() const;
  // GetInputNodes 和 GetOutputNodes 已删除

 private:
  std::string name_;
  std::unordered_map<std::string, std::shared_ptr<DAGNode>> nodes_;
  std::vector<std::shared_ptr<DAGEdge>> edges_;
  std::vector<std::string> node_order_;
};
```

- [ ] **步骤 2：Commit**

```bash
git add compiler/graph/build/dag/dag_graph.h
git commit -m "refactor(minidag): remove GetInputNodes/GetOutputNodes from DAGGraph.h"
```

---

### 任务 2：删除 DAGGraph::GetInputNodes 和 GetOutputNodes 接口实现

**文件：**
- 修改：`compiler/graph/build/dag/dag_graph.cc:85-103`

- [ ] **步骤 1：删除接口实现**

删除 `dag_graph.cc` 第 85-103 行的两个方法实现：

```cpp
// 删除以下代码（85-103行）：
std::vector<std::shared_ptr<DAGNode>> DAGGraph::GetInputNodes() const {
  std::vector<std::shared_ptr<DAGNode>> result;
  for (const auto& node : GetAllNodes()) {
    if (node->GetType() == "Data") {
      result.push_back(node);
    }
  }
  return result;
}

std::vector<std::shared_ptr<DAGNode>> DAGGraph::GetOutputNodes() const {
  std::vector<std::shared_ptr<DAGNode>> result;
  for (const auto& node : GetAllNodes()) {
    if (node->GetType() == "NetOutput") {
      result.push_back(node);
    }
  }
  return result;
}
```

改动后文件末尾（行 82-84）：

```cpp
std::vector<std::shared_ptr<DAGEdge>> DAGGraph::GetAllEdges() const {
  return edges_;
}

}  // namespace minidag
```

- [ ] **步骤 2：Commit**

```bash
git add compiler/graph/build/dag/dag_graph.cc
git commit -m "refactor(minidag): remove GetInputNodes/GetOutputNodes implementation"
```

---

### 任务 3：删除 dag_test.cc 中的 GetInputOutputNodes 测试

**文件：**
- 修改：`tests/ge/ut/ge/graph/build/dag/dag_test.cc:206-231`

- [ ] **步骤 1：删除 GetInputOutputNodes 测试用例**

删除 `dag_test.cc` 第 206-231 行的测试用例：

```cpp
// 删除以下代码（206-231行）：
// Test 9: GetInputOutputNodes - 输入输出节点查找
TEST_F(DAGGraphTest, GetInputOutputNodes) {
  // Data类型节点作为输入
  auto data_node = graph_->AddNode("Data", "Data");
  auto conv_node = graph_->AddNode("Conv", "Conv");
  auto relu_node = graph_->AddNode("Relu", "Relu");
  // NetOutput类型节点作为输出
  auto output_node = graph_->AddNode("NetOutput", "NetOutput");

  // 创建连接: Data -> Conv -> Relu -> NetOutput
  graph_->AddEdge(data_node, 0, conv_node, 0);
  graph_->AddEdge(conv_node, 0, relu_node, 0);
  graph_->AddEdge(relu_node, 0, output_node, 0);

  // 获取输入节点
  auto input_nodes = graph_->GetInputNodes();
  EXPECT_EQ(input_nodes.size(), 1);
  EXPECT_EQ(input_nodes[0]->GetName(), "Data");
  EXPECT_EQ(input_nodes[0]->GetType(), "Data");

  // 获取输出节点
  auto output_nodes = graph_->GetOutputNodes();
  EXPECT_EQ(output_nodes.size(), 1);
  EXPECT_EQ(output_nodes[0]->GetName(), "NetOutput");
  EXPECT_EQ(output_nodes[0]->GetType(), "NetOutput");
}
```

- [ ] **步骤 2：Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_test.cc
git commit -m "test(minidag): remove GetInputOutputNodes test case"
```

---

### 任务 4：删除 dag_adapter_integration_test.cc 中对 GetInputNodes/GetOutputNodes 的调用

**文件：**
- 修改：`tests/ge/ut/ge/graph/build/dag/dag_adapter_integration_test.cc:395-404`

- [ ] **步骤 1：修改 ByTopological_DataNetOutputFixedStream0 测试**

将 `dag_adapter_integration_test.cc` 第 382-404 行的测试改为使用 `FindNode` 而非 `GetInputNodes/GetOutputNodes`：

改动前（行 382-404）：

```cpp
// E3: Data/NetOutput 固定 stream 0
TEST_F(DAGAdapterIntegrationTest, ByTopological_DataNetOutputFixedStream0) {
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  auto ge_graph = ToConstGraphPtr(compute_graph);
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
```

改动后：

```cpp
// E3: Data/NetOutput 固定 stream 0
TEST_F(DAGAdapterIntegrationTest, ByTopological_DataNetOutputFixedStream0) {
  auto compute_graph = gert::ShareGraph::BuildTwoAddNodeKnownShapeGraph();
  ASSERT_NE(compute_graph, nullptr);

  auto ge_graph = ToConstGraphPtr(compute_graph);
  ASSERT_NE(ge_graph, nullptr);

  auto dag = DAGAdapter::FromGEGraph(ge_graph);
  ASSERT_NE(dag, nullptr);

  StreamAllocConfig config{1, 0};  // 上限为 1
  DagStreamAllocator::ByTopological(*dag, config);

  // 验证 Data 和 NetOutput 节点始终分配 stream 0
  auto data_node = dag->FindNode("Data");
  if (data_node != nullptr) {
    EXPECT_EQ(data_node->GetStreamId(), 0);
  }

  auto output_node = dag->FindNode("NetOutput");
  if (output_node != nullptr) {
    EXPECT_EQ(output_node->GetStreamId(), 0);
  }
}
```

- [ ] **步骤 2：Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_adapter_integration_test.cc
git commit -m "test(minidag): replace GetInputNodes/GetOutputNodes with FindNode"
```

---

### 任务 5：删除 dag_stream_allocator.h 中的 Apply 相关声明

**文件：**
- 修改：`compiler/graph/build/dag/dag_stream_allocator.h:28,37`

- [ ] **步骤 1：删除 StreamAllocFunc 类型定义**

删除 `dag_stream_allocator.h` 第 28 行：

```cpp
// 删除这一行：
using StreamAllocFunc = std::function<void(DAGGraph&, StreamAllocConfig&)>;
```

- [ ] **步骤 2：删除 Apply 方法声明**

删除 `dag_stream_allocator.h` 第 37 行：

```cpp
// 删除这一行：
static void Apply(DAGGraph& graph, StreamAllocFunc func, StreamAllocConfig& config);
```

改动后的头文件（行 30-39）：

```cpp
class DagStreamAllocator {
 public:
  // 内置策略：拓扑序轮询分配
  static void ByTopological(DAGGraph& graph, StreamAllocConfig& config);
  // 内置策略：路径覆盖分配
  static void ByPathCover(DAGGraph& graph, StreamAllocConfig& config);
  DagStreamAllocator() = delete;
 private:
  // 判断是否为Data或NetOutput节点（固定分配stream 0）
  static bool IsDataOrOutputNode(const std::shared_ptr<DAGNode>& node);
};
```

- [ ] **步骤 3：Commit**

```bash
git add compiler/graph/build/dag/dag_stream_allocator.h
git commit -m "refactor(minidag): remove Apply function declaration from DagStreamAllocator"
```

---

### 任务 6：删除 dag_stream_allocator.cc 中的 Apply 实现

**文件：**
- 修改：`compiler/graph/build/dag/dag_stream_allocator.cc:53-64`

- [ ] **步骤 1：删除 Apply 方法实现**

删除 `dag_stream_allocator.cc` 第 53-64 行：

```cpp
// 删除以下代码：
void DagStreamAllocator::Apply(DAGGraph& graph,
                                StreamAllocFunc func,
                                StreamAllocConfig& config) {
  if (func == nullptr) {
    MINIDAG_LOG_WARN("Apply callback is null, skip stream allocation");
    return;
  }
  MINIDAG_LOG_INFO("Apply custom stream allocation start");
  func(graph, config);
  MINIDAG_LOG_INFO("Apply custom stream allocation done: required_streams=%ld",
                   config.required_streams);
}
```

- [ ] **步骤 2：Commit**

```bash
git add compiler/graph/build/dag/dag_stream_allocator.cc
git commit -m "refactor(minidag): remove Apply function implementation"
```

---

### 任务 7：删除 dag_test.cc 中的 CustomCallback 测试

**文件：**
- 修改：`tests/ge/ut/ge/graph/build/dag/dag_test.cc:301-323`

- [ ] **步骤 1：删除 CustomCallback 测试用例**

删除 `dag_test.cc` 第 301-323 行：

```cpp
// 删除以下代码：
// Test 3: CustomCallback - 自定义回调验证（使用 Apply）
TEST_F(DagStreamAllocatorTest, CustomCallback) {
  auto node1 = graph_->AddNode("node1", "Conv");
  auto node2 = graph_->AddNode("node2", "Relu");

  node1->SetTopoId(0);
  node2->SetTopoId(1);

  auto custom_alloc = [](DAGGraph& g, StreamAllocConfig& cfg) {
    auto nodes = g.GetAllNodes();
    for (auto& node : nodes) {
      node->SetStreamId(10);
    }
    cfg.required_streams = 11;
  };

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::Apply(*graph_, custom_alloc, config);

  EXPECT_EQ(node1->GetStreamId(), 10);
  EXPECT_EQ(node2->GetStreamId(), 10);
  EXPECT_EQ(config.required_streams, 11);
}
```

- [ ] **步骤 2：Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_test.cc
git commit -m "test(minidag): remove CustomCallback test case for Apply function"
```

---

### 任务 8：修改 dag_stream_allocator_pass.cc 删除匿名函数并直接调用 ByPathCover

**文件：**
- 修改：`compiler/graph/build/stream/dag_stream_allocator_pass.cc:22-26,95-103`

- [ ] **步骤 1：删除匿名 namespace 的 PathCoverStreamAllocation 函数**

删除 `dag_stream_allocator_pass.cc` 第 22-26 行：

```cpp
// 删除以下代码：
namespace {
// 路径覆盖策略：使用ByPathCover算法进行流分配
void PathCoverStreamAllocation(minidag::DAGGraph& g, minidag::StreamAllocConfig& cfg) {
    minidag::DagStreamAllocator::ByPathCover(g, cfg);
}
```

保留 `IsDynamicWhileBodyNetOutput` 函数（行 28-63），因为它用于对齐 pr_2126。

改动后的匿名 namespace 开头：

```cpp
namespace {
// 对齐pr_2126：判断是否是动态while body的NetOutput节点
bool IsDynamicWhileBodyNetOutput(const ge::GNode& node) {
    // ... 保持不变
}
}  // namespace
```

- [ ] **步骤 2：修改 pass 中对 Apply 的调用**

将 `dag_stream_allocator_pass.cc` 第 95-103 行改为直接调用 ByPathCover：

改动前：

```cpp
// 4. 构建DAG（已改为GetDirectNode）
auto dag = minidag::DAGAdapter::FromGEGraph(graph);
if (dag == nullptr) {
    GELOGE(ge::FAILED, "MiniDAGStreamPass failed: FromGEGraph returned nullptr");
    return ge::FAILED;
}

// 5. 执行ByPathCover
minidag::StreamAllocConfig config{effective_max_stream_id, 0, base_stream_id};
minidag::DagStreamAllocator::Apply(*dag, PathCoverStreamAllocation, config);
```

改动后：

```cpp
// 4. 构建DAG（已改为GetDirectNode）
std::shared_ptr<minidag::DAGGraph> dag;
auto ret = minidag::DAGAdapter::FromGEGraph(graph, dag);
if (ret != ge::GRAPH_SUCCESS || dag == nullptr) {
    GELOGE(ge::FAILED, "MiniDAGStreamPass failed: FromGEGraph returned error");
    return ge::FAILED;
}

// 5. 执行ByPathCover（直接调用）
minidag::StreamAllocConfig config{effective_max_stream_id, 0, base_stream_id};
minidag::DagStreamAllocator::ByPathCover(*dag, config);
```

- [ ] **步骤 3：Commit**

```bash
git add compiler/graph/build/stream/dag_stream_allocator_pass.cc
git commit -m "refactor(minidag): remove Apply usage, call ByPathCover directly in pass"
```

---

### 任务 9：改造 dag_adapter.h 接口签名

**文件：**
- 修改：`compiler/graph/build/stream/dag_adapter.h:23,31-32`

- [ ] **步骤 1：修改 FromGEGraph 签名**

将 `dag_adapter.h` 第 23 行改为：

```cpp
static ge::graphStatus FromGEGraph(const ge::ConstGraphPtr& ge_graph, std::shared_ptr<DAGGraph>& dag);
```

- [ ] **步骤 2：修改私有方法签名**

将 `dag_adapter.h` 第 31-32 行改为：

```cpp
 private:
  static ge::graphStatus ConvertNodes(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag);
  static ge::graphStatus ConvertEdges(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag);
```

改动后的完整头文件：

```cpp
#ifndef GE_GRAPH_BUILD_STREAM_DAG_ADAPTER_H_
#define GE_GRAPH_BUILD_STREAM_DAG_ADAPTER_H_

#include <memory>

#include "graph/build/dag/dag_graph.h"
#include "external/register/register_custom_pass.h"

namespace minidag {
class DAGAdapter {
 public:
  static ge::graphStatus ToGEStatus(graphStatus status);
  static ge::graphStatus FromGEGraph(const ge::ConstGraphPtr& ge_graph, std::shared_ptr<DAGGraph>& dag);
  static ge::graphStatus RefreshStreamIdsToGE(
      const DAGGraph& dag,
      const ge::ConstGraphPtr& ge_graph,
      ge::StreamPassContext& context);
  DAGAdapter() = delete;

 private:
  static ge::graphStatus ConvertNodes(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag);
  static ge::graphStatus ConvertEdges(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag);
};
}  // namespace minidag
#endif  // GE_GRAPH_BUILD_STREAM_DAG_ADAPTER_H_
```

- [ ] **步骤 3：Commit**

```bash
git add compiler/graph/build/stream/dag_adapter.h
git commit -m "refactor(minidag): change FromGEGraph return type to graphStatus"
```

---

### 任务 10：改造 dag_adapter.cc 的 FromGEGraph 实现

**文件：**
- 修改：`compiler/graph/build/stream/dag_adapter.cc:33-55`

- [ ] **步骤 1：修改 FromGEGraph 实现**

将 `dag_adapter.cc` 第 33-55 行改为：

```cpp
ge::graphStatus DAGAdapter::FromGEGraph(const ge::ConstGraphPtr& ge_graph,
                                         std::shared_ptr<DAGGraph>& dag) {
  if (ge_graph == nullptr) {
    GELOGE(ge::GRAPH_FAILED, "FromGEGraph failed: ge_graph is null");
    return ge::GRAPH_FAILED;
  }

  // 1. 获取图名称
  ge::AscendString name;
  (void)ge_graph->GetName(name);
  GELOGI("FromGEGraph start: graph name=%s", name.GetString());

  dag = std::make_shared<DAGGraph>(name.GetString());
  if (dag == nullptr) {
    GELOGE(ge::GRAPH_FAILED, "FromGEGraph failed: create DAGGraph failed");
    return ge::GRAPH_FAILED;
  }

  // 2. 转换节点（并设置topo_id）
  auto ret = ConvertNodes(ge_graph, *dag);
  if (ret != ge::GRAPH_SUCCESS) {
    GELOGE(ge::GRAPH_FAILED, "FromGEGraph failed: ConvertNodes error");
    return ge::GRAPH_FAILED;
  }

  // 3. 转换边（数据边和控制边）
  ret = ConvertEdges(ge_graph, *dag);
  if (ret != ge::GRAPH_SUCCESS) {
    GELOGE(ge::GRAPH_FAILED, "FromGEGraph failed: ConvertEdges error");
    return ge::GRAPH_FAILED;
  }

  GELOGI("FromGEGraph done: nodes=%zu, edges=%zu",
          dag->GetNodeCount(), dag->GetEdgeCount());
  return ge::GRAPH_SUCCESS;
}
```

- [ ] **步骤 2：Commit**

```bash
git add compiler/graph/build/stream/dag_adapter.cc
git commit -m "refactor(minidag): implement FromGEGraph with graphStatus return"
```

---

### 任务 11：改造 dag_adapter.cc 的 ConvertNodes 实现

**文件：**
- 修改：`compiler/graph/build/stream/dag_adapter.cc:57-78`

- [ ] **步骤 1：修改 ConvertNodes 实现**

将 `dag_adapter.cc` 第 57-78 行改为：

```cpp
ge::graphStatus DAGAdapter::ConvertNodes(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag) {
  auto gnodes = ge_graph->GetDirectNode();  // 仅主图direct节点
  int64_t topo_id = 0;

  for (const auto& gnode : gnodes) {
    ge::AscendString name, type;
    (void)gnode.GetName(name);
    (void)gnode.GetType(type);

    auto dag_node = dag.AddNode(name.GetString(), type.GetString());
    if (dag_node == nullptr) {
      GELOGE(ge::GRAPH_FAILED, "ConvertNodes failed: duplicate node name %s",
              name.GetString());
      return ge::GRAPH_FAILED;
    }

    dag_node->SetTopoId(topo_id++);
  }

  GELOGD("ConvertNodes done: count=%ld", topo_id);
  return ge::GRAPH_SUCCESS;
}
```

- [ ] **步骤 2：Commit**

```bash
git add compiler/graph/build/stream/dag_adapter.cc
git commit -m "refactor(minidag): add error handling in ConvertNodes"
```

---

### 任务 12：改造 dag_adapter.cc 的 ConvertEdges 实现

**文件：**
- 修改：`compiler/graph/build/stream/dag_adapter.cc:80-131`

- [ ] **步骤 1：修改 ConvertEdges 实现**

将 `dag_adapter.cc` 第 80-131 行改为：

```cpp
ge::graphStatus DAGAdapter::ConvertEdges(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag) {
  int64_t data_edge_count = 0;
  int64_t control_edge_count = 0;

  for (const auto& gnode : ge_graph->GetDirectNode()) {
    ge::AscendString src_name;
    (void)gnode.GetName(src_name);
    auto src_node = dag.FindNode(src_name.GetString());
    if (src_node == nullptr) {
      GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: src node %s not found",
              src_name.GetString());
      return ge::GRAPH_FAILED;
    }

    // 转换数据边
    for (size_t i = 0; i < gnode.GetOutputsSize(); ++i) {
      auto dst_pairs = gnode.GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
      for (const auto& [dst_gnode, dst_port] : dst_pairs) {
        if (dst_gnode == nullptr) {
          GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: dst_gnode is null");
          return ge::GRAPH_FAILED;
        }
        ge::AscendString dst_name;
        (void)dst_gnode->GetName(dst_name);
        auto dst_node = dag.FindNode(dst_name.GetString());
        if (dst_node == nullptr) {
          GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: dst node %s not found",
                  dst_name.GetString());
          return ge::GRAPH_FAILED;
        }

        auto ret = dag.AddEdge(src_node, static_cast<int32_t>(i), dst_node, dst_port);
        if (ret != graphStatus::SUCCESS) {
          GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: AddEdge error for %s -> %s",
                  src_name.GetString(), dst_name.GetString());
          return ge::GRAPH_FAILED;
        }
        ++data_edge_count;
      }
    }

    // 转换控制边
    for (const auto& dst_gnode : gnode.GetOutControlNodes()) {
      if (dst_gnode == nullptr) {
        GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: control dst_gnode is null");
        return ge::GRAPH_FAILED;
      }
      ge::AscendString dst_name;
      (void)dst_gnode->GetName(dst_name);
      auto dst_node = dag.FindNode(dst_name.GetString());
      if (dst_node == nullptr) {
        GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: control dst node %s not found",
                dst_name.GetString());
        return ge::GRAPH_FAILED;
      }

      auto ret = dag.AddEdge(src_node, -1, dst_node, -1);
      if (ret != graphStatus::SUCCESS) {
        GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: AddControlEdge error for %s -> %s",
                src_name.GetString(), dst_name.GetString());
        return ge::GRAPH_FAILED;
      }
      ++control_edge_count;
    }
  }

  GELOGD("ConvertEdges done: data=%ld, control=%ld", data_edge_count, control_edge_count);
  return ge::GRAPH_SUCCESS;
}
```

- [ ] **步骤 2：Commit**

```bash
git add compiler/graph/build/stream/dag_adapter.cc
git commit -m "refactor(minidag): add strict error handling in ConvertEdges"
```

---

### 任务 13：适配 dag_adapter_test.cc 测试代码

**文件：**
- 修改：`tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc:125-129,136-140,148-156,165-177,185-198,209-214,218-220`

- [ ] **步骤 1：修改所有 FromGEGraph 调用**

所有测试中的 `auto dag = DAGAdapter::FromGEGraph(ge_graph); ASSERT_NE(dag, nullptr);` 改为新签名。

改动前：

```cpp
auto dag = DAGAdapter::FromGEGraph(ge_graph);
ASSERT_NE(dag, nullptr);
```

改动后：

```cpp
std::shared_ptr<DAGGraph> dag;
auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
ASSERT_NE(dag, nullptr);
```

需要修改的测试用例：
- FromGEGraph_NodeCount (行 121-128)
- FromGEGraph_ControlEdgeCount (行 132-139)
- FromGEGraph_TopoOrder (行 143-156)
- FromGEGraph_NodeTypes (行 159-177)
- FromGEGraph_OnlyDirectNodes (行 180-198)
- FromGEGraph_EmptyGraph (行 205-214)
- FromGEGraph_NullInput (行 217-220)

**FromGEGraph_NullInput 特殊处理**：

改动前：

```cpp
auto dag = DAGAdapter::FromGEGraph(nullptr);
EXPECT_EQ(dag, nullptr);
```

改动后：

```cpp
std::shared_ptr<DAGGraph> dag;
auto ret = DAGAdapter::FromGEGraph(nullptr, dag);
EXPECT_EQ(ret, ge::GRAPH_FAILED);
EXPECT_EQ(dag, nullptr);
```

- [ ] **步骤 2：Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc
git commit -m "test(minidag): adapt dag_adapter_test to FromGEGraph new signature"
```

---

### 任务 14：适配 dag_adapter_integration_test.cc 测试代码

**文件：**
- 修改：`tests/ge/ut/ge/graph/build/dag/dag_adapter_integration_test.cc:152-154,217-219,256-258,301-303,343-345,366-368,389-391,415-417,445-447`

- [ ] **步骤 1：修改所有 FromGEGraph 调用**

所有测试中的 `auto dag = DAGAdapter::FromGEGraph(ge_graph); ASSERT_NE(dag, nullptr);` 改为新签名。

改动前：

```cpp
auto dag = DAGAdapter::FromGEGraph(ge_graph);
ASSERT_NE(dag, nullptr);
```

改动后：

```cpp
std::shared_ptr<DAGGraph> dag;
auto ret = DAGAdapter::FromGEGraph(ge_graph, dag);
ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
ASSERT_NE(dag, nullptr);
```

需要修改的测试用例（9 处）：
- EndToEnd_FullPipeline (行 152-154)
- EndToEnd_MultiNodeGraph (行 217-219)
- RefreshStreamIdsToGE_StreamIdSet (行 256-258)
- RefreshStreamIdsToGE_SkipInvalidStreamId (行 301-303)
- ByTopological_NoLimit (行 343-345)
- ByTopological_WithLimit (行 366-368)
- ByTopological_DataNetOutputFixedStream0 (行 389-391) - 已在任务 4 处理
- ByTopological_RequiredStreamsCorrect (行 415-417)
- ByTopological_GEConsistency (行 445-447)

- [ ] **步骤 2：Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_adapter_integration_test.cc
git commit -m "test(minidag): adapt dag_adapter_integration_test to FromGEGraph new signature"
```

---

### 任务 15：适配 dag_stream_allocator_pass_test.cc 测试代码

**文件：**
- 修改：`tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_test.cc:30-33,48-55`

- [ ] **步骤 1：删除匿名 namespace 的 PathCoverStreamAllocation 函数**

删除 `dag_stream_allocator_pass_test.cc` 第 30-33 行：

```cpp
// 删除以下代码：
namespace {
void PathCoverStreamAllocation(minidag::DAGGraph& g, minidag::StreamAllocConfig& cfg) {
    minidag::DagStreamAllocator::ByPathCover(g, cfg);
}
```

- [ ] **步骤 2：修改 RegisterMiniDAGStreamPass 中对 Apply 的调用**

将 `dag_stream_allocator_pass_test.cc` 第 48-55 行改为直接调用 ByPathCover：

改动前：

```cpp
auto dag = minidag::DAGAdapter::FromGEGraph(graph);
if (dag == nullptr) {
    GELOGE(ge::FAILED, "MiniDAGStreamPass failed: FromGEGraph returned nullptr");
    return ge::FAILED;
}

minidag::StreamAllocConfig config{-1, 0};
minidag::DagStreamAllocator::Apply(*dag, PathCoverStreamAllocation, config);
```

改动后：

```cpp
std::shared_ptr<minidag::DAGGraph> dag;
auto ret = minidag::DAGAdapter::FromGEGraph(graph, dag);
if (ret != ge::GRAPH_SUCCESS || dag == nullptr) {
    GELOGE(ge::FAILED, "MiniDAGStreamPass failed: FromGEGraph returned error");
    return ge::FAILED;
}

minidag::StreamAllocConfig config{-1, 0};
minidag::DagStreamAllocator::ByPathCover(*dag, config);
```

- [ ] **步骤 3：Commit**

```bash
git add tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_test.cc
git commit -m "test(minidag): adapt pass test to FromGEGraph new signature and remove Apply"
```

---

### 任务 16：编译验证

**文件：**
- 无文件修改，仅编译验证

- [ ] **步骤 1：设置环境变量**

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.bash
```

- [ ] **步骤 2：编译 minidag 相关模块**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079
mkdir -p cmake-build-test && cd cmake-build-test
cmake .. -DCMAKE_BUILD_TYPE=Debug
make dag_graph dag_stream_allocator dag_adapter dag_stream_allocator_pass -j8
```

预期：编译成功，无错误

- [ ] **步骤 3：编译测试**

```bash
make dag_test dag_adapter_test dag_adapter_integration_test dag_stream_allocator_pass_test -j8
```

预期：编译成功，无错误

---

### 任务 17：运行测试验证

**文件：**
- 无文件修改，仅测试验证

- [ ] **步骤 1：运行 dag_test**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079/cmake-build-test
./tests/ge/ut/ge/graph/build/dag/dag_test
```

预期：所有测试通过，GetInputOutputNodes 和 CustomCallback 测试已删除

- [ ] **步骤 2：运行 dag_adapter_test**

```bash
./tests/ge/ut/ge/graph/build/dag/dag_adapter_test
```

预期：所有测试通过，FromGEGraph_NullInput 返回 GRAPH_FAILED

- [ ] **步骤 3：运行 dag_adapter_integration_test**

```bash
./tests/ge/ut/ge/graph/build/dag/dag_adapter_integration_test
```

预期：所有测试通过

- [ ] **步骤 4：运行 dag_stream_allocator_pass_test**

```bash
./tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_test
```

预期：所有测试通过

---

### 任务 18：最终 Commit 和验证

**文件：**
- 无文件修改，仅 git 验证

- [ ] **步骤 1：查看变更历史**

```bash
git log --oneline -15
```

预期：看到 15 个 commit，涵盖所有改动

- [ ] **步骤 2：确认无遗漏文件**

```bash
git status
```

预期：无未提交文件

- [ ] **步骤 3：查看整体改动**

```bash
git diff HEAD~15..HEAD --stat
```

预期：11 个文件被修改

---

## 自检清单

**1. 规格覆盖度检查：**

| 规格章节 | 对应任务 |
|----------|----------|
| 一、删除无用接口 | 任务 1-4 |
| 二、删除 Apply 函数 | 任务 5-8 |
| 三、错误处理改造 | 任务 9-12 |
| 四、测试完善 | 任务 13-15 |
| 五、验证方法 | 任务 16-18 |

所有规格需求已覆盖 ✓

**2. 占位符扫描：**

- 无"待定"、"TODO"、"后续实现"
- 无"添加适当的错误处理"等模糊描述
- 所有步骤包含完整代码或命令 ✓

**3. 类型一致性：**

- `FromGEGraph` 签名：所有任务使用 `ge::graphStatus` 返回 + `std::shared_ptr<DAGGraph>& dag` 参数 ✓
- `ConvertNodes/ConvertEdges` 签名：所有任务使用 `ge::graphStatus` 返回 ✓
- `ByPathCover` 调用：所有任务使用直接调用 ✓

---

## 执行交接

计划已完成并保存到 `docs/superpowers/plans/2026-04-30-sync-pr2082-review-feedback.md`。

两种执行方式：

**1. 子代理驱动（推荐）** - 每个任务调度一个新的子代理，任务间进行审查，快速迭代

**2. 内联执行** - 在当前会话中使用 executing-plans 执行任务，批量执行并设有检查点

选哪种方式？