# MiniDAG 最小路径覆盖流分配设计规格说明

**日期**: 2026-04-25
**版本**: v1.0
**状态**: 待批准
**关联PR**: PR #2126 - 流自动划分功能测试

---

## 1. 概述

### 1.1 项目背景

PR #2126 为 GE 实现了基于最小路径覆盖的流自动划分功能，包含两个核心算法：
- **Hopcroft_Karp**: 使用最大流求解 DAG 最小路径覆盖
- **CvStreamMerger**: 将逻辑流合并到物理流，优化负载均衡

本设计规格将此功能适配到 minidag 项目，作为新的内置流分配策略。

### 1.2 设计目标

**核心目标**：
1. 完整移植 PR #2126 的所有算法逻辑
2. 保持算法结构与原实现一致，做必要规范化调整
3. 作为 `DagStreamAllocator::Apply()` 的内置回调提供
4. 核心层保持无 GE 依赖

**验收标准**：
- HopcroftKarp 算法输出路径覆盖正确
- DagStreamMerger 合并策略行为与原 PR 等价
- 端到端流程正确：GE Graph → DAGGraph → 流分配 → GE Graph
- 所有新增 UT 测试通过

---

## 2. 整体架构

### 2.1 模块关系图

```
┌─────────────────────────────────────────────────────────────────────┐
│                      MiniDAG 流分配架构                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  用户调用层                                                           │
│  ─────────────────────────────────────────────────────              │
│  DagStreamAllocator::Apply(graph, BalancedMinPathCover, config)     │
│                                                                      │
│                              ↓                                       │
│                                                                      │
│  内置回调层 (dag_min_path_cover.h/cc)                               │
│  ─────────────────────────────────────────────────────              │
│  BalancedMinPathCover()                                             │
│  MainStreamPriorityMinPathCover()                                   │
│  ConfigurableMinPathCover()                                         │
│                                                                      │
│              ↓                       ↓                              │
│                                                                      │
│  算法层                                                              │
│  ─────────────────────────────────────────────────────              │
│  HopcroftKarp              DagStreamMerger                          │
│  (最小路径覆盖)             (逻辑流合并)                              │
│  dag_hopcroft_karp.h/cc    dag_stream_merger.h/cc                   │
│                                                                      │
│                              ↓                                       │
│                                                                      │
│  数据层                                                              │
│  ─────────────────────────────────────────────────────              │
│  DAGGraph / DAGNode / DAGEdge (现有)                                │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 2.2 文件组织

```
compiler/graph/build/dag/
├── dag_types.h                  # 现有
├── dag_node.h/cc                # 现有
├── dag_edge.h/cc                # 现有
├── dag_graph.h/cc               # 现有
├── dag_log.h/cc                 # 现有
├── dag_stream_allocator.h/cc    # 现有
│
├── dag_hopcroft_karp.h          # 【新增】最小路径覆盖算法声明
├── dag_hopcroft_karp.cc         # 【新增】最小路径覆盖算法实现
├── dag_stream_merger.h          # 【新增】流合并算法声明
├── dag_stream_merger.cc         # 【新增】流合并算法实现
├── dag_min_path_cover.h         # 【新增】统一接口 + 内置回调声明
├── dag_min_path_cover.cc        # 【新增】内置回调实现

tests/ge/ut/graph/build/dag/
├── dag_graph_test.cc            # 现有
├── dag_stream_allocator_test.cc # 现有
│
├── dag_hopcroft_karp_test.cc    # 【新增】HopcroftKarp 单元测试
├── dag_stream_merger_test.cc    # 【新增】DagStreamMerger 单元测试
├── dag_min_path_cover_test.cc   # 【新增】内置回调集成测试

tests/ge/st/graph/build/dag/
├── dag_min_path_cover_e2e_test.cc  # 【新增】端到端测试
├── dag_equivalence_test.cc         # 【新增】等价性验证测试
```

### 2.3 命名规范映射

| 原 PR #2126 名称 | minidag 适配名称 | 说明 |
|-----------------|-----------------|------|
| `Hopcroft_Karp` | `HopcroftKarp` | 移除下划线，符合 C++ 命名惯例 |
| `CvStreamMerger` | `DagStreamMerger` | 使用 `Dag` 前缀，符合 minidag 命名 |
| `CvStreamMergeOptions` | `DagMergeOptions` | 同上 |
| `CvStreamMergeStrategy` | `DagMergeStrategy` | 同上 |
| `stream_devide.h` | `dag_hopcroft_karp.h` | 文件重命名 |
| `min_stream()` | `MinPathCover()` | 方法命名规范化 |
| `get_route()` | `GetRoutes()` | 方法命名规范化 |

---

## 3. HopcroftKarp 算法设计

### 3.1 算法原理

**最小路径覆盖问题**：给定 DAG 图，用最少的路径覆盖所有节点，每条路径中节点按拓扑顺序排列。

**数学基础**：Dilworth 定理
- 最小路径覆盖数 = 节点数 - 最大匹配数
- 通过构建二分图求解最大匹配

**网络流建模**：
```
源点 S ──→ 左侧节点集 U (原图节点) ──→ 右侧节点集 V (原图节点副本) ──→ 汇点 T

对于原图中的边 (u → v):
  在二分图中添加边: U[u] → V[v]，容量=1

每个节点只能属于一条路径:
  S → U[i]: 容量=1
  V[i] → T: 容量=1
```

### 3.2 类声明

```cpp
// dag_hopcroft_karp.h

#ifndef GE_GRAPH_BUILD_DAG_DAG_HOPCROFT_KARP_H_
#define GE_GRAPH_BUILD_DAG_DAG_HOPCROFT_KARP_H_

#include <cstdint>
#include <vector>
#include <queue>

namespace minidag {

class HopcroftKarp {
 public:
  explicit HopcroftKarp(int32_t node_num);

  // 添加边：u -> v（节点编号从 1 开始）
  void AddEdge(int32_t u, int32_t v);

  // 计算最小路径覆盖，返回路径数量
  int32_t MinPathCover();

  // 获取路径结果：每条路径包含节点ID序列
  std::vector<std::vector<int32_t>> GetRoutes() const;

 private:
  // Dinic 算法辅助函数
  bool BFS();
  int32_t DFS(int32_t x, int32_t a);

  // 边结构
  struct Edge {
    int32_t from;
    int32_t to;
    int32_t cap;
    int32_t flow;
  };

  // 数据成员
  int32_t node_num_;
  int32_t n_;           // 总节点数 = node_num * 2 + 2
  int32_t s_;           // 源点 = 0
  int32_t t_;           // 汇点 = node_num * 2 + 1
  int32_t edge_num_;

  std::vector<Edge> edges_;
  std::vector<std::vector<int32_t>> graph_;  // 邻接表
  std::vector<bool> visited_;
  std::vector<int32_t> distance_;
  std::vector<int32_t> current_;             // 当前弧优化
  std::vector<std::vector<int32_t>> routes_; // 路径结果
};

}  // namespace minidag

#endif  // GE_GRAPH_BUILD_DAG_DAG_HOPCROFT_KARP_H_
```

### 3.3 与原 PR 的关键修改

| 原代码 | 适配后 | 说明 |
|--------|--------|------|
| `#include<bits/stdc++.h>` | `<vector>`, `<queue>` | 标准头文件，移除竞赛风格 |
| `using namespace std` | `namespace minidag` | 项目命名空间 |
| `const int INF = 0x3f3f3f3f` | 内部常量 | 不暴露全局常量 |
| `add_edge()` | `AddEdge()` | 方法命名规范化 |
| `min_stream()` | `MinPathCover()` | 方法命名规范化 |
| `get_route()` | `GetRoutes()` | 方法命名规范化 |

### 3.4 使用示例

```cpp
HopcroftKarp hk(4);  // 4个节点，编号 1-4
hk.AddEdge(1, 2);    // 边: 1 -> 2
hk.AddEdge(2, 3);    // 边: 2 -> 3
hk.AddEdge(1, 4);    // 边: 1 -> 4

int32_t path_count = hk.MinPathCover();  // 返回最少路径数
auto routes = hk.GetRoutes();            // 获取各路径包含的节点
```

---

## 4. DagStreamMerger 算法设计

### 4.1 算法原理

将 HopcroftKarp 输出的逻辑流（路径）合并到有限的物理流，实现负载均衡和并行优化。

**两种策略**：
- **Strategy3**：窗口负载均衡，贪心 + 窗口内负载方差最小化
- **Strategy4**：主流优先 + 并行冲突最小化，适合有明确主流需求的场景

**评分函数**：

Strategy3:
```
total = event_local_weight * event_local       // 跨流同步事件惩罚
      + window_balance_weight * window_balance // 窗口内负载均衡度
      + total_load_weight * total_load         // 总负载
      + new_flow_penalty_weight * new_flow     // 新流惩罚
```

Strategy4:
```
total = event_local_weight * event_local       // 跨流同步事件惩罚
      + parallel_conflict_weight * parallel_conflict // 并行冲突惩罚
      + new_flow_penalty_weight * new_flow     // 新流惩罚
      - main_stream_bonus_weight * main_stream_bonus // 主流奖励
```

### 4.2 配置结构体

```cpp
// dag_stream_merger.h

namespace minidag {

// 合并策略枚举
enum class DagMergeStrategy {
  kStrategy3 = 3,  // 窗口负载均衡
  kStrategy4 = 4   // 主流优先 + 并行冲突最小化
};

// 合并配置选项
struct DagMergeOptions {
  DagMergeStrategy strategy = DagMergeStrategy::kStrategy3;
  int32_t physical_stream_limit = 8;     // 物理流上限
  int32_t window_width = 6;              // 负载均衡窗口宽度
  int32_t candidate_limit = 6;           // 候选流数量上限
  int32_t low_conflict_limit = 3;        // 低冲突流候选数 (Strategy4)
  int32_t light_stream_limit = 3;        // 轻负载流候选数 (Strategy3)
  int32_t repair_moves = 0;              // 局部修复次数

  // 评分权重
  double event_local_weight = 3.0;
  double window_balance_weight = 4.0;
  double total_load_weight = 1.0;
  double parallel_conflict_weight = 4.0;
  double new_flow_penalty_weight = 2.0;
  double main_stream_bonus_weight = 4.0;

  int32_t main_stream = 0;               // 主流ID (Strategy4)
};

}  // namespace minidag
```

### 4.3 类声明

```cpp
class DagStreamMerger {
 public:
  explicit DagStreamMerger(const DagMergeOptions& options = DagMergeOptions());
  ~DagStreamMerger() = default;

  // 合并逻辑流到物理流
  // graph: DAG 图（用于获取拓扑信息）
  // logical_routes: 逻辑流路径，每条路径包含 DAGNode 指针
  // logical_to_physical: 输出映射，逻辑流索引 -> 物理流ID
  bool Merge(const DAGGraph& graph,
             const std::vector<std::vector<std::shared_ptr<DAGNode>>>& logical_routes,
             std::vector<int32_t>& logical_to_physical);

 private:
  DagMergeOptions options_;

  // 内部求解器（在 .cc 中详细定义）
  class DagMergeSolver;
};

}  // namespace minidag
```

### 4.4 与原 PR 的关键修改

| 原代码 | 适配后 | 说明 |
|--------|--------|------|
| `CvStreamMergeOptions` | `DagMergeOptions` | 前缀规范化 |
| `ComputeGraphPtr` | `DAGGraph` | 使用 minidag 数据结构 |
| `std::vector<NodePtr>` | `std::vector<std::shared_ptr<DAGNode>>` | 使用 minidag 节点类型 |
| `Status` (GE) | `bool` | 简化返回类型，核心层无 GE 依赖 |
| `GE_ASSERT_SUCCESS` | 内部断言 | 移除 GE 宏依赖 |

### 4.5 内部评分结构（保留原设计）

```cpp
// Strategy3 评分结构
struct DagLiteScore {
  double total = 0.0;
  int32_t event_local = 0;
  double window_balance = 0.0;
  int32_t total_load = 0;
  int32_t candidate_stream = 0;
};

// Strategy4 评分结构
struct DagConcurrentScore {
  double total = 0.0;
  int32_t event_local = 0;
  int32_t parallel_conflict = 0;
  int32_t new_flow_penalty = 0;
  int32_t main_stream_bonus = 0;
};

// 逻辑流单元描述
struct DagUnitProfile {
  int32_t unit_id = -1;
  std::vector<int32_t> node_indices;
  int32_t size = 0;
  int32_t earliest_level = 0;
  int32_t latest_level = 0;
  int32_t peak_level_load = 0;
  std::vector<int32_t> level_hist;
  int32_t interaction = 0;
};
```

---

## 5. 统一接口设计

### 5.1 dag_min_path_cover.h

```cpp
#ifndef GE_GRAPH_BUILD_DAG_DAG_MIN_PATH_COVER_H_
#define GE_GRAPH_BUILD_DAG_DAG_MIN_PATH_COVER_H_

#include "graph/build/dag/dag_graph.h"
#include "graph/build/dag/dag_stream_allocator.h"
#include "graph/build/dag/dag_hopcroft_karp.h"
#include "graph/build/dag/dag_stream_merger.h"

namespace minidag {

// 扩展配置：继承 StreamAllocConfig，添加合并选项
struct MinPathCoverConfig : public StreamAllocConfig {
  DagMergeOptions merge_options;
};

// 内置回调：平衡的最小路径覆盖分配
// 使用 HopcroftKarp 计算最小路径覆盖
// 使用 DagStreamMerger Strategy3 合并到物理流
void BalancedMinPathCover(DAGGraph& graph, StreamAllocConfig& config);

// 内置回调：主流优先的最小路径覆盖分配
// 使用 HopcroftKarp 计算最小路径覆盖
// 使用 DagStreamMerger Strategy4 合并到物理流
void MainStreamPriorityMinPathCover(DAGGraph& graph, StreamAllocConfig& config);

// 可配置回调：允许自定义合并选项
void ConfigurableMinPathCover(DAGGraph& graph, MinPathCoverConfig& config);

}  // namespace minidag

#endif  // GE_GRAPH_BUILD_DAG_DAG_MIN_PATH_COVER_H_
```

### 5.2 BalancedMinPathCover 实现流程

```cpp
void BalancedMinPathCover(DAGGraph& graph, StreamAllocConfig& config) {
  // 1. 构建节点 ID 映射
  auto all_nodes = graph.GetAllNodes();
  std::unordered_map<std::string, int32_t> name_to_id;
  std::unordered_map<int32_t, std::shared_ptr<DAGNode>> id_to_node;

  int32_t id = 1;
  for (const auto& node : all_nodes) {
    name_to_id[node->GetName()] = id;
    id_to_node[id] = node;
    ++id;
  }

  // 2. 构建 HopcroftKarp 并添加边
  int32_t node_num = static_cast<int32_t>(all_nodes.size());
  HopcroftKarp hk(node_num);

  for (const auto& node : all_nodes) {
    int32_t u = name_to_id[node->GetName()];
    for (const auto& out_node : node->GetOutputNodes()) {
      int32_t v = name_to_id[out_node->GetName()];
      hk.AddEdge(u, v);
    }
  }

  // 3. 计算最小路径覆盖
  hk.MinPathCover();
  auto routes = hk.GetRoutes();

  // 4. 转换为 DAGNode 路径
  std::vector<std::vector<std::shared_ptr<DAGNode>>> node_routes;
  for (const auto& route : routes) {
    node_routes.push_back({});
    for (int32_t node_id : route) {
      node_routes.back().push_back(id_to_node[node_id]);
    }
  }

  // 5. 合并到物理流
  DagMergeOptions options;
  options.strategy = DagMergeStrategy::kStrategy3;
  options.physical_stream_limit = (config.max_stream_id < 0) ? 8 : (config.max_stream_id + 1);

  DagStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  merger.Merge(graph, node_routes, logical_to_physical);

  // 6. 设置节点的物理流 ID
  int32_t max_physical = 0;
  for (size_t i = 0; i < node_routes.size(); ++i) {
    int32_t physical_id = logical_to_physical[i];
    for (const auto& node : node_routes[i]) {
      node->SetStreamId(physical_id);
    }
    max_physical = std::max(max_physical, physical_id);
  }

  // 7. 更新配置输出
  config.required_streams = max_physical + 1;
}
```

### 5.3 使用方式

```cpp
// 方式 1：使用内置平衡策略
StreamAllocConfig config{-1, 0};
DagStreamAllocator::Apply(graph, BalancedMinPathCover, config);

// 方式 2：使用主流优先策略
DagStreamAllocator::Apply(graph, MainStreamPriorityMinPathCover, config);

// 方式 3：自定义配置
MinPathCoverConfig custom_config;
custom_config.max_stream_id = 4;
custom_config.merge_options.strategy = DagMergeStrategy::kStrategy4;
custom_config.merge_options.physical_stream_limit = 5;
DagStreamAllocator::Apply(graph, ConfigurableMinPathCover, custom_config);
```

---

## 6. 测试设计

### 6.1 HopcroftKarp 测试用例

| 测试用例 | 描述 | 验证点 |
|---------|------|--------|
| `SimpleLinearPath` | A→B→C→D 线性图 | 返回 1 条路径 |
| `ParallelBranches` | A→B1, A→B2, A→B3 并行分支 | 返回 3 条路径 |
| `MergeStructure` | A1→C, A2→C 汇合结构 | 返回最少路径覆盖 |
| `ComplexDAG` | 多层分支汇合复杂结构 | 路径覆盖正确性 |
| `SingleNode` | 单节点图 | 返回 1 条路径 |
| `EmptyGraph` | 空图 | 返回 0 条路径 |
| `AllNodesCovered` | 验证覆盖完整性 | 所有节点被覆盖 |
| `PathTopologyOrder` | 路径内部拓扑顺序 | 相邻节点有边连接 |

### 6.2 DagStreamMerger 测试用例

| 测试用例 | 描述 | 验证点 |
|---------|------|--------|
| `Strategy3_BasicMerge` | 逻辑流合并到物理流 | 合并成功 |
| `Strategy3_LoadBalance` | 负载均衡效果 | 各流负载差异合理 |
| `Strategy3_StreamLimit` | 设置物理流上限 | 不超上限 |
| `Strategy4_MainStream` | 主流优先策略 | Data/NetOutput 在主流 |
| `Strategy4_ConflictMinimize` | 并行冲突最小化 | 冲突计数较低 |
| `CustomWeights` | 自定义评分权重 | 权重生效 |

### 6.3 内置回调测试用例

| 测试用例 | 描述 | 验证点 |
|---------|------|--------|
| `BalancedMinPathCover_Basic` | 基本调用 | 所有节点获得有效 stream_id |
| `BalancedMinPathCover_StreamLimit` | 设置上限 | 实际流数不超过上限 |
| `MainStreamPriorityMinPathCover` | 主流优先策略 | 主流节点正确分配 |
| `ConfigurableMinPathCover` | 自定义配置 | 配置参数生效 |

### 6.4 端到端测试用例

| 测试用例 | 图结构 | 验证点 |
|---------|--------|--------|
| `E2E_SimpleLinearGraph` | Data→Add→Add→NetOutput | 单链路，最少流数 |
| `E2E_ParallelBranches` | Data→Add1/Add2/Add3→NetOutput | 并行分支，负载均衡 |
| `E2E_ComplexDAG` | 多层分支汇合结构 | 最小路径覆盖正确 |
| `E2E_WithControlEdge` | 包含控制边 | 控制边不影响流分配 |
| `E2E_StreamLimitEnforced` | max_stream_id=2 | 不超上限 |
| `E2E_LargeGraph` | 100+节点图 | 性能和稳定性 |

### 6.5 等价性验证设计

**三层验证**：

```
Level 1: 算法核心逻辑等价
─────────────────────────────
- 路径覆盖数正确性（数学公式验证）
- 所有节点被覆盖
- 路径内部拓扑顺序正确

Level 2: 合并策略行为等价
─────────────────────────────
- 物理流 ID 范围正确
- 负载均衡特性一致
- 主流节点分配正确

Level 3: 最终结果等价（可选）
─────────────────────────────
- 相同输入对比 minidag 版本与原 GE 版本
- 验证关键行为特性而非数值完全相同
```

---

## 7. CMake 编译配置

### 7.1 添加源文件

在 `compiler/CMakeLists.txt` 的 `COMPILER_SRC_LIST` 中添加：

```cmake
# DAG 核心层 - 最小路径覆盖流分配（新增）
"graph/build/dag/dag_hopcroft_karp.cc"
"graph/build/dag/dag_stream_merger.cc"
"graph/build/dag/dag_min_path_cover.cc"
```

### 7.2 测试编译配置

在 `tests/ge/ut/CMakeLists.txt` 添加：

```cmake
# DAG 最小路径覆盖测试
"graph/build/dag/dag_hopcroft_karp_test.cc"
"graph/build/dag/dag_stream_merger_test.cc"
"graph/build/dag/dag_min_path_cover_test.cc"
```

在 `tests/ge/st/CMakeLists.txt` 添加：

```cmake
# DAG 端到端测试
"graph/build/dag/dag_min_path_cover_e2e_test.cc"
"graph/build/dag/dag_equivalence_test.cc"
```

---

## 8. 设计决策记录

| 决策点 | 最终选择 | 理由 |
|-------|---------|------|
| **适配范围** | 完整适配所有算法 | 保留算法完整性，后续可优化 |
| **代码风格** | 保留原结构，做必要调整 | 快速适配，减少改动风险 |
| **集成方式** | Apply + 内置回调 | 符合现有架构，易于使用 |
| **文件结构** | 6 文件拆分 | 职责清晰，便于独立测试 |
| **命名规范** | Dag 前缀 + 无下划线 | 符合 minidag 现有规范 |
| **返回类型** | bool 替代 GE Status | 核心层无 GE 依赖 |
| **头文件** | 标准头文件 | 移除竞赛风格 |

---

## 9. 验收清单

| 验收项 | 标准 | 验证方式 |
|-------|------|---------|
| 核心层无 GE 依赖 | 无 GE 头文件 include | 编译检查 |
| HopcroftKarp 正确性 | 路径覆盖数正确，所有节点覆盖 | UT 测试 |
| DagStreamMerger 正确性 | 合并结果有效，负载均衡 | UT 测试 |
| 端到端流程正确 | GE→DAG→分配→GE 全流程成功 | ST 测试 |
| 等价性验证 | 与原 PR 关键行为一致 | 等价性测试 |
| 所有测试通过 | 新增 UT/ST 测试全部通过 | ctest |

---

## 10. 参考资料

- 原 PR 分析报告：`PR_2126_Source_Analysis.md`
- PR #2126 源码：`https://gitcode.com/cann/ge/pull/2126`
- MiniDAG 设计文档 V2：`docs/superpowers/specs/2026-04-20-minidag-design-v2.md`
- Dilworth 定理：https://en.wikipedia.org/wiki/Dilworth%27s_theorem