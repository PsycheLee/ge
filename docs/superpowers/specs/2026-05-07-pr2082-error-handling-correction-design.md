# PR #2082 检视意见修改设计（修正版）

## 概述

本文档针对 PR #2082（minidag）实现计划中未正确按照 spec 实现的错误处理策略进行修正设计。原始设计文档定义了"严格报错策略"，但实现计划和实际代码采用了"容错处理策略"，导致 ConvertNodes 和 ConvertEdges 无法正确返回错误状态。

## 问题诊断

### Spec 要求 vs 实际实现

**原始 Spec 文档（2026-04-28-pr2082-review-feedback-design.md 第 74-79 行）：**

```
| ConvertNodes | dag_node nullptr（同名节点） | GELOGE + return GRAPH_FAILED |
| ConvertEdges 数据边 | src_node nullptr | GELOGE + return GRAPH_FAILED |
| ConvertEdges 数据边 | dst_node nullptr | GELOGE + return GRAPH_FAILED |
| ConvertEdges 数据边 | AddEdge 失败 | 校验返回值，失败时 return GRAPH_FAILED |
| ConvertEdges 控制边 | dst_node nullptr | GELOGE + return GRAPH_FAILED |
| ConvertEdges 控制边 | AddEdge 失败 | 校验返回值，失败时 return GRAPH_FAILED |
```

**实际代码实现（dag_adapter.cc）：**

| 场景 | 当前实现 | 问题 |
|------|----------|------|
| ConvertNodes: dag_node nullptr | `GELOGE + continue` | ❌ 未返回错误 |
| ConvertEdges: src_node nullptr | `GELOGE + continue` | ❌ 未返回错误 |
| ConvertEdges: dst_node nullptr | `GELOGE + continue` | ❌ 未返回错误 |
| ConvertEdges: AddEdge 失败 | `GELOGE + continue` | ❌ 未返回错误 |

**根本问题：**

1. ConvertNodes 和 ConvertEdges 返回类型是 `void`，无法返回错误状态
2. 所有错误处理都是 `continue`，不符合 Spec 的"严格报错策略"
3. FromGEGraph 调用这两个函数后无法感知错误，总是返回 `GRAPH_SUCCESS`

---

## 设计方案

### 一、接口改动

**文件：compiler/graph/build/stream/dag_adapter.h**

```cpp
// 改动前：
class DAGAdapter {
 private:
  static void ConvertNodes(const ge::ConstGraphPtr &ge_graph, DAGGraph &dag);
  static void ConvertEdges(const ge::ConstGraphPtr &ge_graph, DAGGraph &dag);
};

// 改动后：
class DAGAdapter {
 private:
  static graphStatus ConvertNodes(const ge::ConstGraphPtr &ge_graph, DAGGraph &dag);
  static graphStatus ConvertEdges(const ge::ConstGraphPtr &ge_graph, DAGGraph &dag);
};
```

**改动理由：**
- 需要返回错误状态给调用方
- 符合 Spec 的"严格报错策略"要求

---

### 二、ConvertNodes 实现改动

**文件：compiler/graph/build/stream/dag_adapter.cc**

**改动对比：**

```cpp
// 改动前（void 返回 + continue）：
void DAGAdapter::ConvertNodes(const ge::ConstGraphPtr &ge_graph, DAGGraph &dag) {
  auto gnodes = ge_graph->GetDirectNode();
  int64_t topo_id = 0;
  int64_t success_count = 0;
  int64_t error_count = 0;

  for (const auto& gnode : gnodes) {
    ge::AscendString name, type;
    (void)gnode.GetName(name);
    (void)gnode.GetType(type);

    auto dag_node = dag.AddNode(name.GetString(), type.GetString());
    if (dag_node == nullptr) {
      GELOGE(ge::GRAPH_FAILED, "ConvertNodes failed: duplicate node name %s, type %s",
              name.GetString(), type.GetString());
      ++error_count;
      continue;  // ❌ 容错处理
    }

    dag_node->SetTopoId(topo_id++);
    ++success_count;
  }

  GELOGD("ConvertNodes done: total=%zu, success=%ld, errors=%ld",
         gnodes.size(), success_count, error_count);
}

// 改动后（graphStatus 返回 + return FAILED）：
graphStatus DAGAdapter::ConvertNodes(const ge::ConstGraphPtr &ge_graph, DAGGraph &dag) {
  auto gnodes = ge_graph->GetDirectNode();
  int64_t topo_id = 0;

  for (const auto& gnode : gnodes) {
    ge::AscendString name, type;
    (void)gnode.GetName(name);
    (void)gnode.GetType(type);

    auto dag_node = dag.AddNode(name.GetString(), type.GetString());
    if (dag_node == nullptr) {
      GELOGE(ge::GRAPH_FAILED, "ConvertNodes failed: duplicate node name %s, type %s",
              name.GetString(), type.GetString());
      return graphStatus::DUPLICATE_NODE;  // ✅ 严格报错
    }

    dag_node->SetTopoId(topo_id++);
  }

  GELOGI("ConvertNodes done: total=%zu", gnodes.size());
  return graphStatus::SUCCESS;
}
```

**关键改动：**

| 改动项 | 改动前 | 改动后 |
|--------|--------|--------|
| 返回类型 | `void` | `graphStatus` |
| 错误处理 | `continue` | `return graphStatus::DUPLICATE_NODE` |
| 统计变量 | `success_count`, `error_count` | 移除（不再需要） |
| 成功返回 | 无 | `graphStatus::SUCCESS` |

---

### 三、ConvertEdges 实现改动

**文件：compiler/graph/build/stream/dag_adapter.cc**

**错误场景分析：**

| 场景 | 判断 | 处理 | 理由 |
|------|------|------|------|
| src_node nullptr | ❌ 非法 | `return NODE_NOT_FOUND` | ConvertNodes 应已添加所有节点 |
| dst_gnode nullptr（数据边） | ✅ 合法 | `continue` | GE 图中某些输出端口可以无连接 |
| dst_node nullptr（数据边） | ❌ 非法 | `return NODE_NOT_FOUND` | FindNode 失败说明转换不一致 |
| AddEdge 失败（数据边） | ❌ 非法 | `return ret` | 边添加失败意味着图结构不完整 |
| dst_gnode nullptr（控制边） | ✅ 合法 | `continue` | 控制边可以不存在 |
| dst_node nullptr（控制边） | ❌ 非法 | `return NODE_NOT_FOUND` | FindNode 失败说明转换不一致 |
| AddEdge 失败（控制边） | ❌ 非法 | `return ret` | 边添加失败意味着图结构不完整 |

**改动对比：**

```cpp
// 改动前（void 返回 + continue）：
void DAGAdapter::ConvertEdges(const ge::ConstGraphPtr &ge_graph, DAGGraph &dag) {
  int64_t data_edge_count = 0;
  int64_t control_edge_count = 0;
  int64_t error_count = 0;

  for (const auto &gnode : ge_graph->GetDirectNode()) {
    ge::AscendString src_name;
    (void)gnode.GetName(src_name);
    auto src_node = dag.FindNode(src_name.GetString());
    if (src_node == nullptr) {
      GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: src_node not found in dag: %s", src_name.GetString());
      ++error_count;
      continue;  // ❌ 容错处理
    }

    // 转换数据边
    for (size_t i = 0; i < gnode.GetOutputsSize(); ++i) {
      auto dst_pairs = gnode.GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
      for (const auto& [dst_gnode, dst_port] : dst_pairs) {
        if (dst_gnode == nullptr) {
          continue;  // ✅ 合法场景，正确处理
        }
        ge::AscendString dst_name;
        (void)dst_gnode->GetName(dst_name);
        auto dst_node = dag.FindNode(dst_name.GetString());
        if (dst_node == nullptr) {
          GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: dst_node not found in dag: %s", dst_name.GetString());
          ++error_count;
          continue;  // ❌ 容错处理
        }

        graphStatus ret = dag.AddEdge(src_node, static_cast<int32_t>(i), dst_node, dst_port);
        if (ret != graphStatus::SUCCESS) {
          GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: AddEdge failed for %s[port %d] -> %s[port %d]",
                  src_name.GetString(), static_cast<int32_t>(i),
                  dst_name.GetString(), dst_port);
          ++error_count;
          continue;  // ❌ 容错处理
        }
        ++data_edge_count;
      }
    }

    // 转换控制边（类似处理）
    // ...
  }

  GELOGD("ConvertEdges done: data_edges=%ld, control_edges=%ld, errors=%ld",
          data_edge_count, control_edge_count, error_count);
}

// 改动后（graphStatus 返回 + return FAILED）：
graphStatus DAGAdapter::ConvertEdges(const ge::ConstGraphPtr &ge_graph, DAGGraph &dag) {
  int64_t data_edge_count = 0;
  int64_t control_edge_count = 0;

  for (const auto &gnode : ge_graph->GetDirectNode()) {
    ge::AscendString src_name;
    (void)gnode.GetName(src_name);
    auto src_node = dag.FindNode(src_name.GetString());
    if (src_node == nullptr) {
      GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: src_node not found in dag: %s", src_name.GetString());
      return graphStatus::NODE_NOT_FOUND;  // ✅ 严格报错
    }

    // 转换数据边
    for (size_t i = 0; i < gnode.GetOutputsSize(); ++i) {
      auto dst_pairs = gnode.GetOutDataNodesAndPortIndexs(static_cast<int32_t>(i));
      for (const auto& [dst_gnode, dst_port] : dst_pairs) {
        if (dst_gnode == nullptr) {
          continue;  // ✅ 合法场景，保持 continue
        }
        ge::AscendString dst_name;
        (void)dst_gnode->GetName(dst_name);
        auto dst_node = dag.FindNode(dst_name.GetString());
        if (dst_node == nullptr) {
          GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: dst_node not found in dag: %s", dst_name.GetString());
          return graphStatus::NODE_NOT_FOUND;  // ✅ 严格报错
        }

        graphStatus ret = dag.AddEdge(src_node, static_cast<int32_t>(i), dst_node, dst_port);
        if (ret != graphStatus::SUCCESS) {
          GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: AddEdge failed for %s[port %d] -> %s[port %d]",
                  src_name.GetString(), static_cast<int32_t>(i),
                  dst_name.GetString(), dst_port);
          return ret;  // ✅ 传递 AddEdge 错误状态
        }
        ++data_edge_count;
      }
    }

    // 转换控制边
    for (const auto &dst_gnode : gnode.GetOutControlNodes()) {
      if (dst_gnode == nullptr) {
        continue;  // ✅ 合法场景，保持 continue
      }
      ge::AscendString dst_name;
      (void)dst_gnode->GetName(dst_name);
      auto dst_node = dag.FindNode(dst_name.GetString());
      if (dst_node == nullptr) {
        GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: dst_node not found in dag for control edge: %s", dst_name.GetString());
        return graphStatus::NODE_NOT_FOUND;  // ✅ 严格报错
      }

      graphStatus ret = dag.AddEdge(src_node, -1, dst_node, -1);
      if (ret != graphStatus::SUCCESS) {
        GELOGE(ge::GRAPH_FAILED, "ConvertEdges failed: AddEdge failed for control edge %s -> %s",
                src_name.GetString(), dst_name.GetString());
        return ret;  // ✅ 传递 AddEdge 错误状态
      }
      ++control_edge_count;
    }
  }

  GELOGI("ConvertEdges done: data_edges=%ld, control_edges=%ld",
          data_edge_count, control_edge_count);
  return graphStatus::SUCCESS;
}
```

**关键改动：**

| 改动项 | 改动前 | 改动后 |
|--------|--------|--------|
| 返回类型 | `void` | `graphStatus` |
| src_node nullptr | `continue` | `return NODE_NOT_FOUND` |
| dst_gnode nullptr | `continue`（保持） | `continue`（合法场景） |
| dst_node nullptr | `continue` | `return NODE_NOT_FOUND` |
| AddEdge 失败 | `continue` | `return ret`（传递错误） |
| 统计变量 | `error_count` | 移除（不再需要） |
| 成功返回 | 无 | `graphStatus::SUCCESS` |

---

### 四、FromGEGraph 调用改动

**文件：compiler/graph/build/stream/dag_adapter.cc**

```cpp
// 改动前：
ge::graphStatus DAGAdapter::FromGEGraph(const ge::ConstGraphPtr &ge_graph,
                                         std::shared_ptr<DAGGraph> &dag) {
  if (ge_graph == nullptr) {
    GELOGE(ge::GRAPH_FAILED, "FromGEGraph failed: ge_graph is null");
    return ge::GRAPH_FAILED;
  }

  // ... 创建 dag

  // 2. 转换节点（并设置topo_id）
  ConvertNodes(ge_graph, *dag);  // ❌ void 返回，无法检查错误

  // 3. 转换边（数据边和控制边）
  ConvertEdges(ge_graph, *dag);  // ❌ void 返回，无法检查错误

  GELOGI("FromGEGraph done: nodes=%zu, edges=%zu",
          dag->GetNodeCount(), dag->GetEdgeCount());
  return ge::GRAPH_SUCCESS;  // ❌ 始终返回成功
}

// 改动后：
ge::graphStatus DAGAdapter::FromGEGraph(const ge::ConstGraphPtr &ge_graph,
                                         std::shared_ptr<DAGGraph> &dag) {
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
  auto nodes_ret = ConvertNodes(ge_graph, *dag);
  if (nodes_ret != graphStatus::SUCCESS) {
    GELOGE(ge::GRAPH_FAILED, "FromGEGraph failed: ConvertNodes returned %d",
           static_cast<int>(nodes_ret));
    return ToGEStatus(nodes_ret);  // ✅ 传递 ConvertNodes 错误
  }

  // 3. 转换边（数据边和控制边）
  auto edges_ret = ConvertEdges(ge_graph, *dag);
  if (edges_ret != graphStatus::SUCCESS) {
    GELOGE(ge::GRAPH_FAILED, "FromGEGraph failed: ConvertEdges returned %d",
           static_cast<int>(edges_ret));
    return ToGEStatus(edges_ret);  // ✅ 传递 ConvertEdges 错误
  }

  GELOGI("FromGEGraph done: nodes=%zu, edges=%zu",
          dag->GetNodeCount(), dag->GetEdgeCount());
  return ge::GRAPH_SUCCESS;
}
```

**关键改动：**

| 改动项 | 改动前 | 改动后 |
|--------|--------|--------|
| ConvertNodes 返回值检查 | 无 | `if (nodes_ret != SUCCESS)` |
| ConvertEdges 返回值检查 | 无 | `if (edges_ret != SUCCESS)` |
| 错误传递 | 无 | `return ToGEStatus(nodes_ret/edges_ret)` |

---

## 五、影响范围汇总

| 文件 | 改动类型 | 改动位置 |
|------|----------|----------|
| dag_adapter.h | 接口签名改动 | 第 32-33 行 |
| dag_adapter.cc | ConvertNodes 实现 | 第 61-86 行 |
| dag_adapter.cc | ConvertEdges 实现 | 第 88-158 行 |
| dag_adapter.cc | FromGEGraph 调用 | 第 51-54 行 |

---

## 六、错误状态传递链

```
ConvertNodes/ConvertEdges (graphStatus)
  ↓ return FAILED
FromGEGraph (ge::graphStatus via ToGEStatus)
  ↓ return FAILED
MiniDAGStreamPass (ge::Status)
  ↓ return FAILED
调用方感知错误并处理
```

**关键：** 每一层都能明确感知错误，调用方可以根据返回值做决策。

---

## 七、验证方法

- 编译通过（接口签名改动后需更新所有调用方）
- UT 测试通过（dag_adapter_test.cc 需新增错误场景测试）
- 功能验证：同名节点报错并返回失败
- 功能验证：节点缺失报错并返回失败
- 功能验证：边添加失败报错并返回失败

---

## 八、与原始 Spec 的对齐

| Spec 要求 | 本次修正 | 状态 |
|-----------|----------|------|
| ConvertNodes: dag_node nullptr → return FAILED | ✅ 实现 | 符合 |
| ConvertEdges: src_node nullptr → return FAILED | ✅ 实现 | 符合 |
| ConvertEdges: dst_node nullptr → return FAILED | ✅ 实现 | 符合 |
| ConvertEdges: AddEdge 失败 → return FAILED | ✅ 实现 | 符合 |
| 错误传播：FromGEGraph 感知错误 | ✅ 实现 | 符合 |

---

## 九、实施顺序

1. 修改 dag_adapter.h 接口签名
2. 修改 dag_adapter.cc ConvertNodes 实现
3. 修改 dag_adapter.cc ConvertEdges 实现
4. 修改 dag_adapter.cc FromGEGraph 调用
5. 编译验证
6. UT 测试验证
7. Commit 改动

---

## 十、总结

本次修正解决了实现计划与 Spec 文档不一致的根本问题：

- ConvertNodes 和 ConvertEdges 改为 `graphStatus` 返回类型
- 所有错误场景（除 dst_gnode nullptr）改为严格报错策略
- dst_gnode nullptr 保持 `continue`（合法场景）
- FromGEGraph 能够感知并传递 ConvertNodes/ConvertEdges 的错误状态
- 完全符合原始 Spec 的"严格报错策略"要求