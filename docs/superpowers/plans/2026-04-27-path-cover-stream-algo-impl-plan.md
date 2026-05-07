# 流自动划分算法移植到minidag 实现计划

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 将 PR #2126（https://gitcode.com/cann/ge/pull/2126）的流自动划分算法移植到minidag框架，保持原有算法逻辑不变，仅做必要的minidag数据类型适配。

**架构：** 算法包含两个核心组件：Hopcroft_Karp（最小路径覆盖算法）和CvStreamMerger（逻辑流到物理流合并）。通过DagStreamAllocator::ByPathCover方法集成到minidag框架，使用节点索引代替NodePtr以避免依赖GE的Node类型。

**技术栈：** C++17, minidag框架, DAG图算法

---

## 文件结构

**新增文件（位于 `compiler/graph/build/dag/`）：**
- `stream_devide.h` - Hopcroft_Karp算法实现（直接移植）
- `cv_stream_merger.h` - CvStreamMerger类定义（适配minidag类型）
- `cv_stream_merger.cc` - CvStreamMerger实现（适配minidag接口）

**修改文件：**
- `dag_stream_allocator.h` - 新增ByPathCover方法声明
- `dag_stream_allocator.cc` - 新增ByPathCover方法实现

---

## 数据类型映射表

| PR类型 | minidag类型 | 说明 |
|--------|-------------|------|
| `ComputeGraphPtr` | `const DAGGraph&` | 图结构引用代替指针 |
| `NodePtr` | `int32_t` (节点索引) | 使用索引代替智能指针 |
| `std::vector<std::vector<NodePtr>>` | `std::vector<std::vector<int32_t>>` | 节点索引路由 |
| `Status` | `graphStatus` | 返回状态码 |
| `GE_ASSERT_SUCCESS` | `return graphStatus::SUCCESS` | 成功检查宏替换 |
| `GE_CHECK_NOTNULL` | `if (ptr == nullptr) return graphStatus::FAILED` | 空指针检查 |
| `GE_ASSERT_TRUE` | 自定义断言宏或直接检查 | 条件断言 |
| `node->GetNamePtr()` | `node->GetName().c_str()` | 获取节点名称 |
| `graph_->GetDirectNode()` | `dag.GetAllNodes()` | 获取所有节点 |
| `node->GetInAllNodes()` | `node->GetInputNodes()` | 获取输入节点 |
| `node->GetOpDesc()->GetId()` | `node->GetTopoId()` | 获取拓扑ID |

---

## 任务分解

### 任务 1：创建 stream_devide.h（Hopcroft_Karp算法）

**文件：**
- 创建：`compiler/graph/build/dag/stream_devide.h`

**说明：** 此文件直接从PR移植，无需适配。保持原有结构和实现。

- [ ] **步骤 1：创建文件头部和版权声明**

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_GRAPH_BUILD_DAG_MINIDAG_STREAM_DEVIDE_H_
#define GE_GRAPH_BUILD_DAG_MINIDAG_STREAM_DEVIDE_H_
```

- [ ] **步骤 2：添加头文件和常量定义**

```cpp
#include <bits/stdc++.h>
using namespace std;

const int INF = 0x3f3f3f3f;
const int MAX_NODE = 1e6;
```

- [ ] **步骤 3：添加Edge结构体（保持不变）**

```cpp
struct Edge {
  int from, to, cap, flow;
  Edge(int u, int v, int c, int f) : from(u), to(v), cap(c), flow(f) {}
};
```

- [ ] **步骤 4：添加Hopcroft_Karp类定义（保持不变）**

完整复制PR中的类实现，包括：
- 构造函数 `Hopcroft_Karp(int Nnodes)`
- `add_edge(int from, int to, int cap)`
- `BFS()` 和 `DFS(int x, int a)`
- `min_stream()` 和 `get_route()`
- 所有私有成员变量

- [ ] **步骤 5：添加文件尾部**

```cpp
#endif  // GE_GRAPH_BUILD_DAG_MINIDAG_STREAM_DEVIDE_H_
```

- [ ] **步骤 6：验证编译**

运行编译验证：
```bash
# 编译验证 stream_devide.h
```

---

### 任务 2：创建 cv_stream_merger.h（类定义）

**文件：**
- 创建：`compiler/graph/build/dag/cv_stream_merger.h`

**说明：** 适配minidag命名空间和接口，核心选项结构保持不变。

- [ ] **步骤 1：创建文件头部**

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_GRAPH_BUILD_DAG_MINIDAG_CV_STREAM_MERGER_H_
#define GE_GRAPH_BUILD_DAG_MINIDAG_CV_STREAM_MERGER_H_

#include <cstdint>
#include <vector>

#include "graph/build/dag/dag_graph.h"
#include "graph/build/dag/dag_types.h"
```

- [ ] **步骤 2：添加命名空间和枚举（保持不变）**

```cpp
namespace minidag {

enum class CvStreamMergeStrategy {
  kStrategy3 = 3,
  kStrategy4 = 4
};
```

- [ ] **步骤 3：添加CvStreamMergeOptions结构体（保持不变）**

```cpp
struct CvStreamMergeOptions {
  CvStreamMergeStrategy strategy = CvStreamMergeStrategy::kStrategy4;
  int32_t physical_stream_limit = 8;
  int32_t window_width = 6;
  int32_t candidate_limit = 6;
  int32_t low_conflict_limit = 3;
  int32_t light_stream_limit = 3;
  int32_t repair_moves = 0;
  double event_local_weight = 3.0;
  double window_balance_weight = 4.0;
  double total_load_weight = 1.0;
  double parallel_conflict_weight = 4.0;
  double new_flow_penalty_weight = 2.0;
  double main_stream_bonus_weight = 4.0;
  int32_t main_stream = 0;
};
```

- [ ] **步骤 4：添加CvStreamMerger类定义（适配接口）**

```cpp
class CvStreamMerger {
 public:
  explicit CvStreamMerger(const CvStreamMergeOptions &options = CvStreamMergeOptions());
  ~CvStreamMerger() = default;

  // 适配说明：使用节点索引代替NodePtr，避免依赖GE的Node类型
  graphStatus Merge(const DAGGraph& dag,
                    const std::vector<std::vector<int32_t>> &logical_stream_routes,
                    std::vector<int32_t> &logical_to_physical_stream) const;

 private:
  CvStreamMergeOptions options_;
};

}  // namespace minidag
```

**适配说明**：
- 原PR接口：`Status Merge(const ComputeGraphPtr &graph, const std::vector<std::vector<NodePtr>> &logical_stream_routes, ...)`
- minidag适配接口：使用 `const DAGGraph&` 代替 `ComputeGraphPtr`，使用节点索引代替 `NodePtr`

- [ ] **步骤 5：添加文件尾部**

```cpp
#endif  // GE_GRAPH_BUILD_DAG_MINIDAG_CV_STREAM_MERGER_H_
```

---

### 任务 3：创建 cv_stream_merger.cc（实现）

**文件：**
- 创建：`compiler/graph/build/dag/cv_stream_merger.cc`

**说明：** 这是最大的适配任务。CvStreamMergeSolver内部类需要适配所有与GE图相关的接口。

- [ ] **步骤 1：创建文件头部和include**

```cpp
/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/build/dag/cv_stream_merger.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <queue>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>

#include "graph/build/dag/dag_log.h"
```

**适配说明**：
- 移除原PR的 `#include "graph/node.h"` 和 `#include "graph/op_desc.h"`
- 替换为 `#include "graph/build/dag/dag_log.h"`

- [ ] **步骤 2：添加匿名命名空间内的辅助函数和结构体（保持不变）**

```cpp
namespace minidag {
namespace {
constexpr double kCvMergeImproveEps = 1e-9;

int32_t CompareDouble(const double lhs, const double rhs) {
  const auto diff = lhs - rhs;
  if (std::fabs(diff) <= kCvMergeImproveEps) {
    return 0;
  }
  return (diff < 0.0) ? -1 : 1;
}

// CvUnitProfile, CvConcurrentScore, CvLiteScore 结构体保持不变
struct CvUnitProfile {
  int32_t unit_id = -1;
  std::vector<int32_t> node_indices;
  int32_t size = 0;
  int32_t earliest_level = 0;
  int32_t latest_level = 0;
  int32_t peak_level_load = 0;
  std::vector<int32_t> level_hist;
  int32_t interaction = 0;
};

// ... 其他结构体和operator<实现保持不变
```

- [ ] **步骤 3：适配CvStreamMergeSolver类**

**关键适配点**：

1. **成员变量适配**：
```cpp
class CvStreamMergeSolver {
 public:
  // 构造函数适配：使用DAGGraph引用和节点索引路由
  CvStreamMergeSolver(const DAGGraph& dag,
                      const std::vector<std::vector<int32_t>> &logical_stream_routes,
                      const CvStreamMergeOptions &options)
      : dag_(dag), logical_stream_routes_(logical_stream_routes), options_(options) {}

  graphStatus Solve(std::vector<int32_t> &logical_to_physical_stream) {
    // GE_ASSERT_SUCCESS 替换为直接返回检查
    if (BuildNodeOrder() != graphStatus::SUCCESS) return graphStatus::FAILED;
    if (BuildEdges() != graphStatus::SUCCESS) return graphStatus::FAILED;
    if (BuildLevels() != graphStatus::SUCCESS) return graphStatus::FAILED;
    if (BuildUnits() != graphStatus::SUCCESS) return graphStatus::FAILED;
    // ... 其他逻辑保持不变
    return graphStatus::SUCCESS;
  }
```

2. **BuildNodeOrder适配**：
```cpp
graphStatus BuildNodeOrder() {
  topo_nodes_.clear();
  // 原PR: for (const auto &node : graph_->GetDirectNode())
  // 适配: dag.GetAllNodes() 已按拓扑序排列
  auto all_nodes = dag_.GetAllNodes();
  for (size_t idx = 0; idx < all_nodes.size(); ++idx) {
    if (all_nodes[idx] == nullptr) {
      return graphStatus::FAILED;  // 适配 GE_CHECK_NOTNULL
    }
    topo_nodes_.emplace_back(all_nodes[idx]);
  }
  // 原PR: std::stable_sort by node->GetOpDesc()->GetId()
  // 适配: minidag节点已按拓扑序排列，可直接使用GetTopoId()
  std::stable_sort(topo_nodes_.begin(), topo_nodes_.end(),
    [](const std::shared_ptr<DAGNode> &lhs, const std::shared_ptr<DAGNode> &rhs) {
      return lhs->GetTopoId() < rhs->GetTopoId();  // 适配说明：使用GetTopoId代替GetOpDesc()->GetId()
    });

  // node_to_index_ 使用节点指针作为key（保持不变）
  node_to_index_.clear();
  for (size_t idx = 0; idx < topo_nodes_.size(); ++idx) {
    node_to_index_[topo_nodes_[idx].get()] = static_cast<int32_t>(idx);
  }
  return graphStatus::SUCCESS;
}
```

3. **BuildEdges适配**：
```cpp
graphStatus BuildEdges() {
  preds_.assign(topo_nodes_.size(), {});
  succs_.assign(topo_nodes_.size(), {});
  edge_pairs_.clear();

  for (size_t node_index = 0; node_index < topo_nodes_.size(); ++node_index) {
    const auto &node = topo_nodes_[node_index];
    std::set<int32_t> unique_pred_indices;
    // 原PR: node->GetInAllNodes()
    // 适配: node->GetInputNodes()
    for (const auto &pred_node : node->GetInputNodes()) {
      const auto pred_iter = node_to_index_.find(pred_node.get());
      if (pred_iter == node_to_index_.end()) {
        continue;
      }
      unique_pred_indices.insert(pred_iter->second);
    }
    // ... 后续逻辑保持不变
  }
  return graphStatus::SUCCESS;
}
```

4. **BuildUnits适配**：
```cpp
graphStatus BuildUnits() {
  unit_count_ = static_cast<int32_t>(logical_stream_routes_.size());
  // ...

  for (size_t route_id = 0; route_id < logical_stream_routes_.size(); ++route_id) {
    std::vector<int32_t> node_indices;
    // 原PR: 遍历NodePtr并查找node_to_index_
    // 适配: logical_stream_routes_已包含节点索引，直接使用
    for (const auto node_index : logical_stream_routes_[route_id]) {
      // 适配说明：输入已是节点索引，无需从NodePtr转换
      GE_ASSERT_TRUE替换为: if (node_index < 0 || node_index >= topo_nodes_.size()) return graphStatus::FAILED;
      if (node_to_unit_[node_index] != -1) {
        return graphStatus::FAILED;  // 适配 GE_ASSERT_TRUE
      }
      node_to_unit_[node_index] = static_cast<int32_t>(route_id);
      node_indices.emplace_back(node_index);
    }
    // ... 后续逻辑保持不变
  }
  return graphStatus::SUCCESS;
}
```

5. **错误消息适配**：
```cpp
// 原PR: GE_ASSERT_TRUE(condition, "Node %s is not in graph", node->GetNamePtr())
// 适配: 使用dag_log.h的日志宏或简化错误处理
if (!condition) {
  MINIDAG_LOG_ERROR("Node %s is not in graph", topo_nodes_[node_index]->GetName().c_str());
  return graphStatus::FAILED;
}
```

- [ ] **步骤 4：实现CvStreamMerger::Merge**

```cpp
CvStreamMerger::CvStreamMerger(const CvStreamMergeOptions &options) : options_(options) {}

graphStatus CvStreamMerger::Merge(const DAGGraph& dag,
                                   const std::vector<std::vector<int32_t>> &logical_stream_routes,
                                   std::vector<int32_t> &logical_to_physical_stream) const {
  logical_to_physical_stream.clear();
  // 原PR: GE_CHECK_NOTNULL(graph)
  // 适配: DAGGraph是引用，无需检查nullptr

  // 参数验证保持不变（使用MINIDAG_ASSERT或简化检查）
  if (options_.physical_stream_limit <= 0) {
    MINIDAG_LOG_ERROR("CV merge physical stream limit must be greater than 0.");
    return graphStatus::FAILED;
  }
  // ... 其他参数验证保持不变

  if (logical_stream_routes.empty()) {
    return graphStatus::SUCCESS;
  }

  CvStreamMergeSolver solver(dag, logical_stream_routes, options_);
  return solver.Solve(logical_to_physical_stream);
}

}  // namespace minidag
```

- [ ] **步骤 5：完整实现内部私有方法**

以下方法保持不变（纯算法逻辑，不涉及GE类型）：
- `SolveStrategy3` / `SolveStrategy4`
- `BuildGlobalLevelLoads` / `BuildUnitSoloMass`
- `BuildUnitDependencyGraph` / `BuildUnitsByEarliestLevel`
- `WindowEnd` / `WindowMass` / `StreamWindowLoad`
- `MustAssignToMainStream` / `AdjacentAssignedFlows`
- `ParallelConflictValue`
- `Strategy3CandidateFlows` / `Strategy4CandidateFlows`
- `EvaluateLiteScore` / `EvaluateConcurrentScore`
- `ApplyUnitToStrategy3Stream` / `ApplyUnitToStrategy4Stream`
- `RemoveUnitFromStrategy3Stream` / `RemoveUnitFromStrategy4Stream`
- `RepairStrategy3RecentUnits` / `RepairStrategy4RecentUnits`
- `CompactAssignment`

---

### 任务 4：修改 dag_stream_allocator.h

**文件：**
- 修改：`compiler/graph/build/dag/dag_stream_allocator.h`

- [ ] **步骤 1：添加ByPathCover方法声明**

在现有类定义中添加：
```cpp
class DagStreamAllocator {
 public:
  // 已有方法保持不变
  static void ByTopological(DAGGraph& graph, StreamAllocConfig& config);
  static void Apply(DAGGraph& graph, StreamAllocFunc func, StreamAllocConfig& config);

  // 新增方法
  static void ByPathCover(DAGGraph& graph, StreamAllocConfig& config);

  DagStreamAllocator() = delete;
 private:
  static bool IsDataOrOutputNode(const std::shared_ptr<DAGNode>& node);
};
```

---

### 任务 5：修改 dag_stream_allocator.cc

**文件：**
- 修改：`compiler/graph/build/dag/dag_stream_allocator.cc`

- [ ] **步骤 1：添加必要的include**

```cpp
#include "graph/build/dag/stream_devide.h"
#include "graph/build/dag/cv_stream_merger.h"
```

- [ ] **步骤 2：实现ByPathCover方法**

```cpp
void DagStreamAllocator::ByPathCover(DAGGraph& graph, StreamAllocConfig& config) {
  MINIDAG_LOG_INFO("ByPathCover start: graph=%s, nodes=%zu, max_stream_id=%ld",
                   graph.GetName().c_str(), graph.GetNodeCount(), config.max_stream_id);

  // 1. 构建节点ID映射（1-based索引，适配Hopcroft_Karp）
  auto all_nodes = graph.GetAllNodes();
  int32_t node_num = static_cast<int32_t>(all_nodes.size());

  std::map<int32_t, std::shared_ptr<DAGNode>> id_to_node;
  std::map<std::shared_ptr<DAGNode>, int32_t> node_to_id;
  int32_t id = 1;  // Hopcroft_Karp使用1-based索引
  for (auto& node : all_nodes) {
    id_to_node[id] = node;
    node_to_id[node] = id++;
  }

  // 2. 构建Hopcroft_Karp算法并添加边
  Hopcroft_Karp hk(node_num);
  for (auto& src : all_nodes) {
    int32_t u = node_to_id[src];
    for (auto& dst : src->GetOutputNodes()) {
      int32_t v = node_to_id[dst];
      // 适配说明：Hopcroft_Karp内部使用 u -> v+node_num 的拆点表示
      hk.add_edge(u, v + node_num, 1);
    }
  }

  // 3. 计算最小路径覆盖
  hk.min_stream();
  auto routes = hk.get_route();  // 返回1-based节点索引路由

  // 4. 转换为0-based节点索引路由（适配CvStreamMerger）
  std::vector<std::vector<int32_t>> index_routes;
  for (auto& route : routes) {
    std::vector<int32_t> converted_route;
    for (auto& node_id : route) {
      // 适配说明：Hopcroft_Karp返回1-based索引，转换为0-based
      converted_route.push_back(node_id - 1);
    }
    index_routes.push_back(converted_route);
  }

  // 5. 配置并运行CvStreamMerger
  CvStreamMergeOptions options;
  options.physical_stream_limit = (config.max_stream_id >= 0)
                                   ? static_cast<int32_t>(config.max_stream_id + 1)
                                   : 8;  // 默认8个物理流
  CvStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  auto status = merger.Merge(graph, index_routes, logical_to_physical);

  if (status != graphStatus::SUCCESS) {
    MINIDAG_LOG_WARN("CvStreamMerger failed, fallback to ByTopological");
    ByTopological(graph, config);
    return;
  }

  // 6. 设置节点的stream_id
  for (size_t i = 0; i < routes.size(); ++i) {
    int32_t physical_stream = logical_to_physical[i];
    for (auto& node_id : routes[i]) {
      auto node = id_to_node[node_id];
      if (!IsDataOrOutputNode(node)) {
        node->SetStreamId(physical_stream);
      } else {
        node->SetStreamId(0);  // Data/NetOutput固定stream 0
      }
    }
  }

  // 7. 计算使用的stream数量
  int32_t max_stream = 0;
  for (auto stream : logical_to_physical) {
    max_stream = std::max(max_stream, stream + 1);
  }
  config.required_streams = max_stream;

  MINIDAG_LOG_INFO("ByPathCover done: required_streams=%ld, logical_streams=%zu",
                   config.required_streams, routes.size());
}
```

---

### 任务 6：编译验证

- [ ] **步骤 1：更新CMakeLists.txt（如需要）**

检查 `compiler/graph/build/dag/CMakeLists.txt`，确保新增文件被编译。

- [ ] **步骤 2：运行编译**

```bash
# 编译dag模块
cd /sda/dnhua/cann/ge_9079
# 使用项目构建命令编译
```

- [ ] **步骤 3：修复编译错误（如有）**

检查并修复任何类型不匹配或缺失依赖的问题。

---

### 任务 7：单元测试验证

- [ ] **步骤 1：创建测试文件（可选）**

创建 `tests/graph/build/dag/test_stream_allocator.cc`：
```cpp
// 测试Hopcroft_Karp基本功能
TEST(HopcroftKarpTest, SimpleChain) {
  Hopcroft_Karp hk(3);
  hk.add_edge(1, 4, 1);  // 1->2
  hk.add_edge(2, 5, 1);  // 2->3
  EXPECT_EQ(hk.min_stream(), 1);  // 单条路径覆盖
}

// 测试CvStreamMerger基本功能
TEST(CvStreamMergerTest, SimpleMerge) {
  // 构建简单DAG图
  DAGGraph dag("test");
  // ... 添加节点和边

  CvStreamMergeOptions options;
  CvStreamMerger merger(options);
  std::vector<std::vector<int32_t>> routes = {{0, 1}, {2, 3}};
  std::vector<int32_t> assignment;
  EXPECT_EQ(merger.Merge(dag, routes, assignment), graphStatus::SUCCESS);
}

// 测试ByPathCover集成
TEST(DagStreamAllocatorTest, ByPathCover) {
  DAGGraph dag("test");
  // ... 构建测试图

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::ByPathCover(dag, config);
  EXPECT_GT(config.required_streams, 0);
}
```

- [ ] **步骤 2：运行测试**

```bash
# 运行dag相关测试
```

---

## 适配点总结

### 需要适配的PR内容

| 文件/组件 | 原PR位置 | 目标位置 | 适配程度 |
|----------|---------|---------|----------|
| stream_devide.h | `compiler/graph/build/stream/stream_devide.h` | `compiler/graph/build/dag/stream_devide.h` | 无需适配，直接复制 |
| cv_stream_merger.h | `compiler/graph/build/stream/cv_stream_merger.h` | `compiler/graph/build/dag/cv_stream_merger.h` | 接口适配（命名空间、参数类型） |
| cv_stream_merger.cc | `compiler/graph/build/stream/cv_stream_merger.cc` | `compiler/graph/build/dag/cv_stream_merger.cc` | 大量适配（GE类型替换） |

### 保持不变的PR内容

1. **Hopcroft_Karp算法核心逻辑** - 完全不变
2. **CvStreamMergeOptions结构** - 完全不变
3. **CvUnitProfile/CvConcurrentScore/CvLiteScore结构** - 完全不变
4. **评分算法和策略逻辑** - 完全不变
5. **所有私有辅助方法** - 完全不变（BuildLevelLoads, CandidateFlows, Evaluate等）

### 必须适配的内容

1. **命名空间** - `ge::` 改为 `minidag::`
2. **图接口** - `ComputeGraphPtr` 改为 `const DAGGraph&`
3. **节点表示** - `NodePtr` 改为节点索引 `int32_t`
4. **错误处理** - `GE_ASSERT_SUCCESS/GE_CHECK_NOTNULL` 改为 `graphStatus` 返回检查
5. **日志接口** - GE日志改为minidag日志宏

---

## Commit策略

每个任务完成后单独commit：
1. 任务1: `feat(minidag): add Hopcroft_Karp algorithm for path cover`
2. 任务2: `feat(minidag): add CvStreamMerger class definition`
3. 任务3: `feat(minidag): implement CvStreamMerger with minidag adaptation`
4. 任务4-5: `feat(minidag): add ByPathCover method to DagStreamAllocator`
5. 任务6-7: `test(minidag): verify stream allocation algorithms`