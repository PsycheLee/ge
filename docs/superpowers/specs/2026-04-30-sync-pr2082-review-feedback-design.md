# 同步 PR #2082 检视意见设计

## 概述

本文档针对将 PR #2082（dev_dag 分支）的 minidag 相关检视意见修复同步到 dev_dag_develop 分支进行设计说明。

由于 dev_dag_develop 分支已有额外功能（ByPathCover、cv_stream_merger、base_stream_id、对齐 pr_2126），部分检视意见不适用，需选择性实施。

---

## 检视意见适用性分析

| 编号 | 内容 | 适用性 | 说明 |
|------|------|--------|------|
| #4, #5 | 删除 `DAGGraph::GetInputNodes/GetOutputNodes` | 适用 | 仅测试使用，无业务调用 |
| #6 | 删除 `IsDataOrOutputNode` | 不适用 | `ByTopological` 仍使用 |
| #7-13 | 错误处理改造 | 适用 | 提升代码健壮性 |
| #3, #15 | 删除 `Apply` 函数 | 适用 | 改用直接调用 `ByPathCover` |
| #16 | 删除 pass 中的匿名函数 | 不适用 | 当前分支使用 `PathCoverStreamAllocation` |
| #14 | Adapter 层过滤 Data/NetOutput | 不适用 | 已有对齐 pr_2126 的处理（动态 while body NetOutput） |
| #17 | 测试完善 | 适用 | 删除相关测试，完善验证逻辑 |

---

## 一、删除无用接口

### 1.1 删除 DAGGraph::GetInputNodes 和 GetOutputNodes

这两个接口仅在测试文件中使用，删除它们符合 DAGGraph 与 ComputeGraph 解耦的设计原则。

**删除内容**：

| 文件 | 位置 | 内容 |
|------|------|------|
| dag_graph.h | 37-38 行 | `GetInputNodes()` 和 `GetOutputNodes()` 接口声明 |
| dag_graph.cc | 85-103 行 | 两个方法的实现 |
| dag_test.cc | 221-227 行 | 相关测试用例 |
| dag_adapter_integration_test.cc | 396-401 行 | 相关测试用例 |

**保留内容**：

`DAGNode::GetInputNodes/GetOutputNodes` 保持不变，因为 `ByPathCover` 和 `cv_stream_merger` 依赖它们获取节点的输入输出邻居。

---

## 二、删除 Apply 函数

### 2.1 删除 DagStreamAllocator::Apply

当前分支使用 `Apply` 调用 `PathCoverStreamAllocation`，删除后改为直接调用 `ByPathCover`。

**删除内容**：

| 文件 | 位置 | 内容 |
|------|------|------|
| dag_stream_allocator.h | 28 行 | `StreamAllocFunc` 类型定义 |
| dag_stream_allocator.h | 37 行 | `Apply()` 方法声明 |
| dag_stream_allocator.cc | 53-64 行 | `Apply()` 实现 |
| dag_stream_allocator_pass.cc | 22-26 行 | 匿名 namespace 的 `PathCoverStreamAllocation` 函数 |

**改动内容**：

| 文件 | 改动 |
|------|------|
| dag_stream_allocator_pass.cc | 将 `Apply(*dag, PathCoverStreamAllocation, config)` 改为 `ByPathCover(*dag, config)` |

**改动后的 pass 流程**：

```cpp
// 4. 构建DAG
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

---

## 三、错误处理改造

### 3.1 FromGEGraph 返回类型改造

**改动前**：

```cpp
static std::shared_ptr<DAGGraph> FromGEGraph(const ge::ConstGraphPtr& ge_graph);
```

**改动后**：

```cpp
static ge::graphStatus FromGEGraph(const ge::ConstGraphPtr& ge_graph,
                                    std::shared_ptr<DAGGraph>& dag);
```

### 3.2 FromGEGraph 实现

```cpp
ge::graphStatus DAGAdapter::FromGEGraph(const ge::ConstGraphPtr& ge_graph,
                                         std::shared_ptr<DAGGraph>& dag) {
  if (ge_graph == nullptr) {
    GELOGE(ge::GRAPH_FAILED, "FromGEGraph failed: ge_graph is null");
    return ge::GRAPH_FAILED;
  }

  ge::AscendString name;
  (void)ge_graph->GetName(name);
  GELOGI("FromGEGraph start: graph name=%s", name.GetString());

  dag = std::make_shared<DAGGraph>(name.GetString());
  if (dag == nullptr) {
    GELOGE(ge::GRAPH_FAILED, "FromGEGraph failed: create DAGGraph failed");
    return ge::GRAPH_FAILED;
  }

  auto ret = ConvertNodes(ge_graph, *dag);
  if (ret != ge::GRAPH_SUCCESS) {
    GELOGE(ge::GRAPH_FAILED, "FromGEGraph failed: ConvertNodes error");
    return ge::GRAPH_FAILED;
  }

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

### 3.3 ConvertNodes 改为返回 graphStatus

```cpp
ge::graphStatus DAGAdapter::ConvertNodes(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag) {
  auto gnodes = ge_graph->GetDirectNode();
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

### 3.4 ConvertEdges 改为返回 graphStatus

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

    // 数据边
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

    // 控制边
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

### 3.5 dag_adapter.h 私有方法签名更新

```cpp
 private:
  static ge::graphStatus ConvertNodes(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag);
  static ge::graphStatus ConvertEdges(const ge::ConstGraphPtr& ge_graph, DAGGraph& dag);
```

### 3.6 调用方适配

| 文件 | 改动 |
|------|------|
| dag_stream_allocator_pass.cc | 改为检查 `FromGEGraph` 返回值 |
| dag_adapter_test.cc | 测试代码适配新签名 |
| dag_adapter_integration_test.cc | 测试代码适配新签名 |
| dag_stream_allocator_pass_test.cc | 测试代码适配新签名 |

---

## 四、测试完善

### 4.1 删除测试用例

| 文件 | 删除内容 |
|------|----------|
| dag_test.cc | 删除 `GetInputNodes`/`GetOutputNodes` 相关测试（约 20 行） |
| dag_test.cc | 删除 `CustomCallback` 测试用例（约 20 行，对应 Apply 函数） |

### 4.2 测试代码适配 FromGEGraph 新签名

**改动前**：

```cpp
auto dag = DAGAdapter::FromGEGraph(graph);
ASSERT_NE(dag, nullptr);
```

**改动后**：

```cpp
std::shared_ptr<DAGGraph> dag;
auto ret = DAGAdapter::FromGEGraph(graph, dag);
ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
ASSERT_NE(dag, nullptr);
```

### 4.3 完善验证逻辑

```cpp
// dag_stream_allocator_pass_test.cc
TEST_F(DagStreamAllocatorPassTest, TestByPathCover) {
  std::shared_ptr<DAGGraph> dag;
  auto ret = minidag::DAGAdapter::FromGEGraph(compute_graph_, dag);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
  ASSERT_NE(dag, nullptr);

  minidag::StreamAllocConfig config{-1, 0, 0};
  minidag::DagStreamAllocator::ByPathCover(*dag, config);

  // 验证所有节点都分配了有效的 stream_id
  for (const auto& node : dag->GetAllNodes()) {
    int64_t stream_id = node->GetStreamId();
    EXPECT_GE(stream_id, 0) << "Node " << node->GetName() << " has invalid stream_id";
    EXPECT_LT(stream_id, config.required_streams) << "Node " << node->GetName()
                                                   << " stream_id exceeds required_streams";
  }

  EXPECT_GT(config.required_streams, 0);
}
```

---

## 五、影响范围汇总

| 类型 | 文件路径 |
|------|----------|
| 头文件 | compiler/graph/build/dag/dag_graph.h |
| 头文件 | compiler/graph/build/dag/dag_stream_allocator.h |
| 头文件 | compiler/graph/build/stream/dag_adapter.h |
| 实现文件 | compiler/graph/build/dag/dag_graph.cc |
| 实现文件 | compiler/graph/build/dag/dag_stream_allocator.cc |
| 实现文件 | compiler/graph/build/stream/dag_adapter.cc |
| 实现文件 | compiler/graph/build/stream/dag_stream_allocator_pass.cc |
| 测试文件 | tests/ge/ut/ge/graph/build/dag/dag_test.cc |
| 测试文件 | tests/ge/ut/ge/graph/build/dag/dag_adapter_test.cc |
| 测试文件 | tests/ge/ut/ge/graph/build/dag/dag_adapter_integration_test.cc |
| 测试文件 | tests/ge/ut/ge/graph/build/dag/dag_stream_allocator_pass_test.cc |

---

## 六、实施顺序

1. **阶段一：删除无用接口**
   - 删除 `DAGGraph::GetInputNodes/GetOutputNodes`
   - 删除相关测试用例

2. **阶段二：删除 Apply 函数**
   - 删除 `StreamAllocFunc` 类型定义和 `Apply()` 方法
   - 修改 pass 直接调用 `ByPathCover`

3. **阶段三：错误处理改造**
   - 改造 `FromGEGraph` 返回类型
   - 改造 `ConvertNodes` 和 `ConvertEdges` 返回错误
   - 适配所有调用方

4. **阶段四：测试完善**
   - 删除无用测试用例
   - 完善验证逻辑

---

## 七、验证方法

- 编译通过
- UT 测试通过（dag_test、dag_adapter_test、dag_adapter_integration_test、dag_stream_allocator_pass_test）
- 功能验证：同名节点报错返回 GRAPH_FAILED
- 功能验证：边转换失败报错返回 GRAPH_FAILED