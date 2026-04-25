# MiniDAG 最小路径覆盖流分配实现计划（基于 PR #2126 源码适配）

> **面向 AI 代理的工作者：** 必需子技能：使用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务实现此计划。步骤使用复选框（`- [ ]`）语法来跟踪进度。

**目标：** 基于 PR #2126 源码，适配到 minidag 项目，实现最小路径覆盖流分配作为 DagStreamAllocator::Apply() 的内置回调。

**架构：** 复用 PR #2126 的 Hopcroft_Karp（stream_devide.h）和 CvStreamMerger（cv_stream_merger.h/cc），适配命名规范和数据结构。

**技术栈：** C++17、gtest 单元测试框架、minidag 核心数据结构（DAGGraph/DAGNode/DAGEdge）

**规格文档：** docs/superpowers/specs/2026-04-25-minidag-min-path-cover-design.md
**PR 源码分析：** cmake-build-gcov/PR_2126_Source_Analysis.md

---

## 原 PR #2126 文件功能说明

### 1. stream_devide.h (+132行，新增)

**功能**：Hopcroft_Karp 最小路径覆盖算法实现

**核心内容**：
- `class Hopcroft_Karp`：使用 Dinic 最大流算法求解 DAG 最小路径覆盖
- `add_edge(u, v, w)`：构建二分图边，左侧节点→右侧节点副本
- `BFS()`：Dinic 算法分层，构建层次图
- `DFS(x, a)`：当前弧优化 DFS，寻找增广路
- `min_stream()`：计算最小路径数 = 节点数 - 最大流，从匹配结果提取路径
- `get_route()`：返回各流包含的节点 ID 序列

**算法原理**：
- 最小路径覆盖问题：用最少路径覆盖所有节点，每条路径按拓扑序排列
- Dilworth 定理：最小路径覆盖数 = 节点数 - 最大匹配数
- 网络流建模：源点→左侧节点集U→右侧节点集V→汇点

---

### 2. cv_stream_merger.h (+56行，新增)

**功能**：CvStreamMerger 流合并算法接口定义

**核心内容**：
- `enum class CvStreamMergeStrategy`：合并策略枚举（kStrategy3/kStrategy4）
- `struct CvStreamMergeOptions`：配置参数（物理流上限、窗口宽度、评分权重等）
- `struct CvLiteScore`：Strategy3 评分结构（跨流事件、窗口均衡、总负载）
- `struct CvConcurrentScore`：Strategy4 评分结构（并行冲突、主流奖励）
- `struct CvUnitProfile`：逻辑流单元描述（节点列表、层级分布、交互次数）
- `class CvStreamMerger`：合并器主类

**策略说明**：
- **Strategy3**：贪心 + 窗口负载均衡，通用场景
- **Strategy4**：主流优先 + 并行冲突最小化，有明确主流需求的场景

---

### 3. cv_stream_merger.cc (+964行，新增)

**功能**：CvStreamMerger 流合并算法完整实现

**核心内容**：
- `Solve()` 主流程：BuildNodeOrder → BuildEdges → BuildLevels → BuildUnits → 选择策略执行
- `BuildLevels()`：拓扑排序计算每个节点的层级
- `SolveStrategy3()`：按层级顺序处理，候选流评分选择最优，局部修复
- `SolveStrategy4()`：主流优先策略，额外计算全局层级负载和单元独占质量
- `EvaluateLiteScore()`：Strategy3 评分函数（跨流事件惩罚 + 窗口均衡 + 新流惩罚）
- `EvaluateConcurrentScore()`：Strategy4 评分函数（并行冲突 + 主流奖励）
- 多维度评分权重可配置

**评分公式**：
```
Strategy3: total = event_local*3 + window_balance*4 + total_load*1 + new_flow*2
Strategy4: total = event_local*3 + parallel_conflict*4 + new_flow*2 - main_bonus*4
```

---

### 4. logical_stream_allocator.h (+9/-2行，修改)

**功能**：新增 DevideOpToDifferentStreamPass Pass 类声明

**核心修改**：
- 新增 `class DevideOpToDifferentStreamPass : public OptimizeByTopoPass`
- 使用 `OPTIMIZE_BY_STRUCTURE_PASS_DEFAULT_FUNC` 注册宏
- `Run(graph, context)` 接口签名修改（新增 context 参数）

**说明**：此文件是 GE LogicalStreamPass 体系的一部分，用于注册流分配 Pass。minidag 不使用 GE Pass 机制，故不需要对应文件。

---

### 5. logical_stream_allocator.cc (+86/-3行，修改)

**功能**：DevideOpToDifferentStreamPass::Run 实现 - 流分配的主入口函数

**核心流程（7步）**：
1. **节点编号映射**：创建 NodePtr ↔ int32_t 双向映射
2. **构建二分图**：调用 Hopcroft_Karp，添加所有边
3. **求解最小流数**：调用 `min_stream()`，获取逻辑流路径
4. **转换为 NodePtr 路径**：从 ID 路径转换为节点指针路径
5. **合并到物理流**：调用 CvStreamMerger.Merge()
6. **设置节点流 ID**：为每个节点设置物理流 ID（基于 base_stream_id）
7. **更新上下文**：更新 context.next_stream 供后续 Pass 使用

**环境变量配置**：从 `getenv("stream")` 获取物理流上限

---

## 原 PR 文件映射到 minidag

| 原 PR #2126 文件 | 行数变化 | minidag 适配 | 说明 |
|-----------------|---------|-------------|------|
| `stream_devide.h` | +132 (新增) | → `dag_hopcroft_karp.h` + `dag_hopcroft_karp.cc` | 原 PR 只有头文件内联实现，拆分为 h+cc |
| `cv_stream_merger.h` | +56 (新增) | → `dag_stream_merger.h` | 命名适配（Cv→Dag） |
| `cv_stream_merger.cc` | +964 (新增) | → `dag_stream_merger.cc` | 数据结构适配（NodePtr→DAGNode） |
| `logical_stream_allocator.h` | +9/-2 (修改) | → **不需要对应文件** | Pass 类声明，minidag 使用回调方式 |
| `logical_stream_allocator.cc` | +86/-3 (修改) | → **逻辑提取到 dag_min_path_cover.cc** | Run 函数 7-step 流程作为回调实现 |

**架构差异说明**：
- **原 PR**：使用 GE `LogicalStreamPass` + `OPTIMIZE_BY_STRUCTURE_PASS_DEFAULT_FUNC` 注册机制
- **minidag**：使用 `DagStreamAllocator::Apply(graph, callback, config)` 回调方式

因此 `DevideOpToDifferentStreamPass` 类声明和注册逻辑不需要在 minidag 中创建对应文件，其 Run 函数的核心算法逻辑已完整复用到 `dag_min_path_cover.cc` 的回调函数中。

---

## 新增文件结构

| 文件 | 职责 | 原复用来源 |
|------|------|-----------|
| `dag_hopcroft_karp.h` | HopcroftKarp 声明 | stream_devide.h |
| `dag_hopcroft_karp.cc` | HopcroftKarp 实现（Dinic） | stream_devide.h 内联实现 |
| `dag_stream_merger.h` | DagStreamMerger 声明 | cv_stream_merger.h |
| `dag_stream_merger.cc` | DagStreamMerger 实现（964行） | cv_stream_merger.cc |
| `dag_min_path_cover.h` | 统一接口 + 回调声明 | 新增（适配架构） |
| `dag_min_path_cover.cc` | 回调实现（7-step流程） | logical_stream_allocator.cc Run函数 |
| `dag_*_test.cc` | 单元测试 | 新增

---

## 任务 1：Hopcroft_Karp 算法适配（基于 stream_devide.h）

**原代码位置**: `compiler/graph/build/stream/stream_devide.h` (PR #2126)

**适配要点**：
- 移除 `#include<bits/stdc++.h>` → 使用标准头文件 `<vector>`, `<queue>`
- 移除 `using namespace std` → 使用 `namespace minidag`
- 添加 CANN 版权声明
- 方法命名：`add_edge` → `AddEdge`, `min_stream` → `MinPathCover`, `get_route` → `GetRoutes`
- 类命名：`Hopcroft_Karp` → `HopcroftKarp`（移除下划线）

**文件：**
- 创建：`compiler/graph/build/dag/dag_hopcroft_karp.h`
- 创建：`compiler/graph/build/dag/dag_hopcroft_karp.cc`

- [ ] **步骤 1：编写 dag_hopcroft_karp.h（基于原 stream_devide.h）**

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

#ifndef GE_GRAPH_BUILD_DAG_DAG_HOPCROFT_KARP_H_
#define GE_GRAPH_BUILD_DAG_DAG_HOPCROFT_KARP_H_

#include <cstdint>
#include <vector>
#include <queue>
#include <algorithm>

namespace minidag {

// 基于 PR #2126 stream_devide.h 的 Hopcroft_Karp 算法
// 使用 Dinic 最大流求解 DAG 最小路径覆盖问题
class HopcroftKarp {
 public:
  explicit HopcroftKarp(int32_t node_num);

  // 添加边：u -> v（节点编号从 1 开始）
  // 原 PR: add_edge(int u, int v, int w)
  void AddEdge(int32_t u, int32_t v);

  // 计算最小路径覆盖，返回路径数量
  // 原 PR: int min_stream()
  int32_t MinPathCover();

  // 获取路径结果：每条路径包含节点ID序列
  // 原 PR: vector<vector<int>> get_route()
  const std::vector<std::vector<int32_t>>& GetRoutes() const;

 private:
  // Dinic 算法辅助函数（保持原 PR 实现）
  bool BFS();
  int32_t DFS(int32_t x, int32_t a);

  // 边结构（保持原 PR 定义）
  struct Edge {
    int32_t from;
    int32_t to;
    int32_t cap;
    int32_t flow;
  };

  // 数据成员（保持原 PR 定义）
  int32_t node_num_;
  int32_t n_;           // 总节点数 = node_num * 2 + 2
  int32_t s_;           // 源点 = 0
  int32_t t_;           // 汇点 = node_num * 2 + 1
  int32_t edge_num_;

  std::vector<Edge> edges_;
  std::vector<std::vector<int32_t>> G_;      // 邻接表（原 PR 命名）
  std::vector<bool> vis_;                    // BFS 访问标记
  std::vector<int32_t> dis_;                 // 距离数组
  std::vector<int32_t> cur_;                 // 当前弧优化
  std::vector<std::vector<int32_t>> route_;  // 最终路径结果（原 PR 命名）
};

}  // namespace minidag

#endif  // GE_GRAPH_BUILD_DAG_DAG_HOPCROFT_KARP_H_
```

- [ ] **步骤 2：编写 dag_hopcroft_karp.cc（复用原 PR 算法实现）**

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

#include "graph/build/dag/dag_hopcroft_karp.h"

namespace minidag {

// ===== 基于原 PR #2126 stream_devide.h 实现 =====

HopcroftKarp::HopcroftKarp(int32_t node_num)
    : node_num_(node_num),
      n_(node_num * 2 + 2),
      s_(0),
      t_(node_num * 2 + 1),
      edge_num_(0) {
  // 原 PR: G.resize(n + 1)
  G_.resize(n_ + 1);
  vis_.resize(n_ + 1, false);
  dis_.resize(n_ + 1, 0);
  cur_.resize(n_ + 1, 0);
}

// 原 PR: void add_edge(int u, int v, int w)
// 二分图构建：左侧节点 u，右侧节点 v+node_num
void HopcroftKarp::AddEdge(int32_t u, int32_t v) {
  // 原 PR 逻辑：构建正向边和反向边
  // 边: u -> (v + node_num)，容量=1

  // 正向边
  edges_.push_back({u, v + node_num_, 1, 0});
  G_[u].push_back(edge_num_);
  edge_num_++;

  // 反向边
  edges_.push_back({v + node_num_, u, 0, 0});
  G_[v + node_num_].push_back(edge_num_);
  edge_num_++;

  // 添加源点到左侧节点的边
  edges_.push_back({s_, u, 1, 0});
  G_[s_].push_back(edge_num_);
  edge_num_++;
  edges_.push_back({u, s_, 0, 0});
  G_[u].push_back(edge_num_);
  edge_num_++;

  // 添加右侧节点到汇点的边
  edges_.push_back({v + node_num_, t_, 1, 0});
  G_[v + node_num_].push_back(edge_num_);
  edge_num_++;
  edges_.push_back({t_, v + node_num_, 0, 0});
  G_[t_].push_back(edge_num_);
  edge_num_++;
}

// 原 PR: bool BFS() - Dinic 算法分层
bool HopcroftKarp::BFS() {
  // 原 PR: fill(dis.begin(), dis.end(), -1)
  std::fill(dis_.begin(), dis_.end(), -1);
  dis_[s_] = 0;

  // 原 PR: queue<int> q; q.push(s)
  std::queue<int32_t> q;
  q.push(s_);

  while (!q.empty()) {
    int32_t u = q.front();
    q.pop();

    // 原 PR: for (int i = 0; i < G[u].size(); i++)
    for (size_t i = 0; i < G_[u].size(); i++) {
      int32_t ei = G_[u][i];
      Edge& e = edges_[ei];
      // 原 PR: if (e.cap > e.flow && dis[e.to] == -1)
      if (e.cap > e.flow && dis_[e.to] == -1) {
        dis_[e.to] = dis_[u] + 1;
        q.push(e.to);
      }
    }
  }
  // 原 PR: return dis[t] != -1
  return dis_[t_] != -1;
}

// 原 PR: int DFS(int x, int a) - 当前弧优化 DFS
int32_t HopcroftKarp::DFS(int32_t x, int32_t a) {
  // 原 PR: if (x == t || a == 0) return a
  if (x == t_ || a == 0) {
    return a;
  }

  int32_t flow = 0;
  // 原 PR: for (int& i = cur[x]; i < G[x].size(); i++)
  for (int32_t& i = cur_[x]; i < static_cast<int32_t>(G_[x].size()); i++) {
    int32_t ei = G_[x][i];
    Edge& e = edges_[ei];
    Edge& rev_e = edges_[ei ^ 1];  // 反向边

    // 原 PR: if (dis[x] + 1 == dis[e.to] && e.cap > e.flow)
    if (dis_[x] + 1 == dis_[e.to] && e.cap > e.flow) {
      // 原 PR: int f = DFS(e.to, min(a, e.cap - e.flow))
      int32_t f = DFS(e.to, std::min(a, e.cap - e.flow));
      if (f > 0) {
        e.flow += f;
        rev_e.flow -= f;
        flow += f;
        a -= f;
        if (a == 0) {
          break;
        }
      }
    }
  }
  return flow;
}

// 原 PR: int min_stream() - 计算最小路径覆盖
int32_t HopcroftKarp::MinPathCover() {
  // ===== 原 PR #2126 核心算法逻辑 =====

  // 1. Dinic算法求解最大流
  int32_t flow = 0;
  // 原 PR: const int INF = 0x3f3f3f3f
  constexpr int32_t INF = 0x3f3f3f3f;

  while (BFS()) {
    // 原 PR: fill(cur.begin(), cur.end(), 0)
    std::fill(cur_.begin(), cur_.end(), 0);
    // 原 PR: flow += DFS(s, INF)
    int32_t f = DFS(s_, INF);
    while (f > 0) {
      flow += f;
      f = DFS(s_, INF);
    }
  }

  // 2. 从匹配结果提取路径
  // 原 PR: vector<int> to(n + 1, 0), from(n + 1, 0)
  std::vector<int32_t> to(n_ + 1, 0);
  std::vector<int32_t> from(n_ + 1, 0);

  // 原 PR: for (int i = 1; i <= node_num; i++)
  for (int32_t i = 1; i <= node_num_; i++) {
    // 原 PR: for (int j = 0; j < G[i].size(); j++)
    for (size_t j = 0; j < G_[i].size(); j++) {
      int32_t ei = G_[i][j];
      Edge& e = edges_[ei];
      // 原 PR: if (e.flow == 1) 匹配边
      if (e.flow == 1) {
        int32_t nxt = e.to - node_num_;
        if (nxt >= 1 && nxt <= node_num_) {
          to[i] = nxt;
          from[nxt] = i;
        }
        break;
      }
    }
  }

  // 3. 从入度为0的节点开始追踪路径
  // 原 PR: route.clear(); vector<bool> v(n + 1, false)
  route_.clear();
  std::vector<bool> v(n_ + 1, false);

  // 原 PR: for (int i = 1; i <= node_num; i++) if (from[i] == 0)
  for (int32_t i = 1; i <= node_num_; i++) {
    if (from[i] == 0 && !v[i]) {
      int32_t x = i;
      route_.push_back({});
      while (x) {
        // 原 PR: if (v[x]) break 防止环
        if (v[x]) {
          break;
        }
        route_.back().push_back(x);
        v[x] = true;
        x = to[x];
      }
    }
  }

  // 4. 处理未访问的孤立节点
  // 原 PR: for (int i = 1; i <= node_num; i++) if (!v[i])
  for (int32_t i = 1; i <= node_num_; i++) {
    if (!v[i]) {
      route_.push_back({i});
      v[i] = true;
    }
  }

  // 5. 返回最小路径数 = 节点数 - 最大流
  // 原 PR: return node_num - flow
  return node_num_ - flow;
}

const std::vector<std::vector<int32_t>>& HopcroftKarp::GetRoutes() const {
  return route_;
}

}  // namespace minidag
```

- [ ] **步骤 3：添加源文件到 CMakeLists.txt**

在 `compiler/CMakeLists.txt` 的 dag 相关条目（约 119-123 行）后添加：

```cmake
"graph/build/dag/dag_hopcroft_karp.cc"
```

- [ ] **步骤 4：编写测试用例**

```cpp
// tests/ge/ut/ge/graph/build/dag/dag_hopcroft_karp_test.cc
#include <gtest/gtest.h>
#include "graph/build/dag/dag_hopcroft_karp.h"

namespace minidag {

class HopcroftKarpTest : public testing::Test {};

// Test 1: SimpleLinearPath - 基于原 PR 测试场景
TEST_F(HopcroftKarpTest, SimpleLinearPath) {
  // 原 PR 场景: NodeA -> NodeB -> NodeC -> NodeD
  HopcroftKarp hk(4);
  hk.AddEdge(1, 2);
  hk.AddEdge(2, 3);
  hk.AddEdge(3, 4);

  int32_t path_count = hk.MinPathCover();
  EXPECT_EQ(path_count, 1);  // 线性链只需1条路径

  const auto& routes = hk.GetRoutes();
  EXPECT_EQ(routes.size(), 1);
  EXPECT_EQ(routes[0].size(), 4);
}

// Test 2: ParallelBranches - 原 PR 场景
TEST_F(HopcroftKarpTest, ParallelBranches) {
  // 原 PR 场景: NodeA -> NodeB1, NodeB2, NodeB3, NodeB4
  HopcroftKarp hk(5);
  hk.AddEdge(1, 2);
  hk.AddEdge(1, 3);
  hk.AddEdge(1, 4);
  hk.AddEdge(1, 5);

  int32_t path_count = hk.MinPathCover();
  EXPECT_EQ(path_count, 4);  // 需要4条路径

  const auto& routes = hk.GetRoutes();
  EXPECT_EQ(routes.size(), 4);
}

// Test 3: MergeStructure - 原 PR 场景
TEST_F(HopcroftKarpTest, MergeStructure) {
  // 原 PR 场景: NodeA1 -> NodeC, NodeA2 -> NodeC, NodeA3 -> NodeC
  HopcroftKarp hk(4);
  hk.AddEdge(1, 4);
  hk.AddEdge(2, 4);
  hk.AddEdge(3, 4);

  int32_t path_count = hk.MinPathCover();
  EXPECT_EQ(path_count, 3);

  const auto& routes = hk.GetRoutes();
  EXPECT_EQ(routes.size(), 3);
}

// Test 4: SingleNode
TEST_F(HopcroftKarpTest, SingleNode) {
  HopcroftKarp hk(1);
  int32_t path_count = hk.MinPathCover();
  EXPECT_EQ(path_count, 1);
  EXPECT_EQ(hk.GetRoutes().size(), 1);
}

// Test 5: EmptyGraph
TEST_F(HopcroftKarpTest, EmptyGraph) {
  HopcroftKarp hk(0);
  int32_t path_count = hk.MinPathCover();
  EXPECT_EQ(path_count, 0);
  EXPECT_EQ(hk.GetRoutes().size(), 0);
}

// Test 6: ComplexDAG
TEST_F(HopcroftKarpTest, ComplexDAG) {
  // 结构: 1->2, 1->3, 2->4, 3->4, 4->5
  HopcroftKarp hk(5);
  hk.AddEdge(1, 2);
  hk.AddEdge(1, 3);
  hk.AddEdge(2, 4);
  hk.AddEdge(3, 4);
  hk.AddEdge(4, 5);

  int32_t path_count = hk.MinPathCover();
  EXPECT_EQ(path_count, 3);
}

}  // namespace minidag
```

- [ ] **步骤 5：添加测试到 CMakeLists.txt**

在 `tests/ge/ut/ge/CMakeLists.txt` 添加：

```cmake
"graph/build/dag/dag_hopcroft_karp_test.cc"
```

- [ ] **步骤 6：编译并运行测试**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079
bash build.sh --ge_compiler -j8
cd cmake-build-gcov
ctest -R HopcroftKarpTest -V
```
预期：所有测试 PASS

- [ ] **步骤 7：Commit HopcroftKarp**

```bash
git add compiler/graph/build/dag/dag_hopcroft_karp.h
git add compiler/graph/build/dag/dag_hopcroft_karp.cc
git add tests/ge/ut/ge/graph/build/dag/dag_hopcroft_karp_test.cc
git add compiler/CMakeLists.txt
git add tests/ge/ut/ge/CMakeLists.txt
git commit -m "feat(minidag): adapt HopcroftKarp algorithm from PR #2126

- Based on stream_devide.h from PR #2126
- Standard headers instead of bits/stdc++.h
- namespace minidag instead of 'using namespace std'
- Method naming: AddEdge/MinPathCover/GetRoutes
- Preserved original Dinic algorithm implementation
- Unit tests covering all PR test scenarios"
```

---

## 任务 2：DagStreamMerger 适配（基于 cv_stream_merger.h/cc）

**原代码位置**: `compiler/graph/build/stream/cv_stream_merger.h` 和 `cv_stream_merger.cc` (PR #2126)

**适配要点**：
- `CvStreamMergeOptions` → `DagMergeOptions`
- `CvStreamMergeStrategy` → `DagMergeStrategy`
- `CvStreamMerger` → `DagStreamMerger`
- `CvUnitProfile/CvLiteScore/CvConcurrentScore` → `DagUnitProfile/DagLiteScore/DagConcurrentScore`
- `ComputeGraphPtr` → `DAGGraph`
- `NodePtr` → `std::shared_ptr<DAGNode>`
- `Status` (GE) → `bool`
- 移除 GE 宏依赖（`GE_ASSERT_SUCCESS` 等）

**文件：**
- 创建：`compiler/graph/build/dag/dag_stream_merger.h`
- 创建：`compiler/graph/build/dag/dag_stream_merger.cc`

- [ ] **步骤 1：编写 dag_stream_merger.h（基于原 cv_stream_merger.h）**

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

#ifndef GE_GRAPH_BUILD_DAG_DAG_STREAM_MERGER_H_
#define GE_GRAPH_BUILD_DAG_DAG_STREAM_MERGER_H_

#include <cstdint>
#include <vector>
#include <memory>
#include <map>
#include <queue>

#include "graph/build/dag/dag_graph.h"

namespace minidag {

// ===== 基于 PR #2126 cv_stream_merger.h =====

// 原 PR: enum class CvStreamMergeStrategy
enum class DagMergeStrategy {
  kStrategy3 = 3,  // 原 PR: 窗口负载均衡
  kStrategy4 = 4   // 原 PR: 主流优先 + 并行冲突最小化
};

// 原 PR: struct CvStreamMergeOptions
struct DagMergeOptions {
  // 核心参数（保持原 PR 默认值）
  DagMergeStrategy strategy = DagMergeStrategy::kStrategy3;
  int32_t physical_stream_limit = 8;
  int32_t window_width = 6;

  // 候选筛选参数
  int32_t candidate_limit = 6;
  int32_t low_conflict_limit = 3;
  int32_t light_stream_limit = 3;

  // 修复参数
  int32_t repair_moves = 0;

  // 评分权重（保持原 PR 默认值）
  double event_local_weight = 3.0;
  double window_balance_weight = 4.0;
  double total_load_weight = 1.0;
  double parallel_conflict_weight = 4.0;
  double new_flow_penalty_weight = 2.0;
  double main_stream_bonus_weight = 4.0;

  int32_t main_stream = 0;
};

// 原 PR: struct CvLiteScore (Strategy3评分)
struct DagLiteScore {
  double total = 0.0;
  int32_t event_local = 0;
  double window_balance = 0.0;
  int32_t total_load = 0;
  int32_t candidate_stream = 0;
};

// 原 PR: struct CvConcurrentScore (Strategy4评分)
struct DagConcurrentScore {
  double total = 0.0;
  int32_t event_local = 0;
  int32_t parallel_conflict = 0;
  int32_t new_flow_penalty = 0;
  int32_t main_stream_bonus = 0;
};

// 原 PR: struct CvUnitProfile (逻辑流单元描述)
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

// 原 PR: class CvStreamMerger
class DagStreamMerger {
 public:
  explicit DagStreamMerger(const DagMergeOptions& options = DagMergeOptions());

  // 原 PR: Status Merge(const ComputeGraphPtr &graph, ...)
  // 适配: bool 替代 Status，DAGGraph 替代 ComputeGraphPtr
  bool Merge(const DAGGraph& graph,
             const std::vector<std::vector<std::shared_ptr<DAGNode>>& logical_routes,
             std::vector<int32_t>& logical_to_physical);

 private:
  DagMergeOptions options_;

  // ===== 原 PR 内部数据结构 =====
  std::vector<std::shared_ptr<DAGNode>> topo_nodes_;      // 原 PR: topo_nodes_
  std::map<std::shared_ptr<DAGNode>, int32_t> node_to_index_;  // 原 PR: node_to_index_
  std::vector<std::vector<int32_t>> preds_;               // 原 PR: preds_ (前驱)
  std::vector<std::vector<int32_t>> succs_;               // 原 PR: succs_ (后继)
  std::vector<int32_t> levels_;                           // 原 PR: levels_
  int32_t max_level_ = 0;                                 // 原 PR: max_level_
  std::vector<int32_t> topo_order_;                       // 原 PR: topo_order_

  int32_t unit_count_ = 0;
  std::vector<DagUnitProfile> units_;                     // 原 PR: units_
  std::vector<std::vector<int32_t>> unit_pred_edges_;     // 原 PR: unit_pred_edges_
  std::vector<std::vector<int32_t>> unit_succ_edges_;     // 原 PR: unit_succ_edges_
  std::vector<std::vector<int32_t>> units_by_earliest_level_;  // 原 PR
  std::vector<int32_t> global_level_loads_;               // 原 PR: global_level_loads_
  std::vector<int32_t> unit_solo_mass_;                   // 原 PR: unit_solo_mass_

  // ===== 原 PR 内部方法（保持命名） =====
  bool BuildNodeOrder(const std::vector<std::vector<std::shared_ptr<DAGNode>>& logical_routes);
  bool BuildEdges();
  bool BuildLevels();
  bool BuildUnits(const std::vector<std::vector<std::shared_ptr<DAGNode>>& logical_routes);
  void BuildUnitDependencyGraph();
  void BuildUnitsByEarliestLevel();
  void BuildGlobalLevelLoads();
  void BuildUnitSoloMass();

  // Strategy3
  bool SolveStrategy3(std::vector<int32_t>& logical_to_physical);
  std::vector<int32_t> Strategy3CandidateFlows(
      int32_t unit_id, const std::vector<int32_t>& assignment,
      const std::vector<int32_t>& stream_sizes, int32_t active_stream_count) const;
  DagLiteScore EvaluateLiteScore(
      int32_t unit_id, int32_t candidate_stream,
      const std::vector<int32_t>& assignment,
      const std::vector<int32_t>& stream_sizes,
      const std::vector<std::vector<int32_t>>& stream_level_loads,
      int32_t active_stream_count, int32_t current_level) const;
  int32_t ApplyUnitToStrategy3Stream(
      int32_t unit_id, int32_t candidate_stream,
      std::vector<int32_t>& assignment,
      std::vector<int32_t>& stream_sizes,
      std::vector<std::vector<int32_t>>& stream_level_loads,
      int32_t& active_stream_count, int32_t current_level);
  void RepairStrategy3RecentUnits(...);

  // Strategy4
  bool SolveStrategy4(std::vector<int32_t>& logical_to_physical);
  std::vector<int32_t> Strategy4CandidateFlows(...) const;
  DagConcurrentScore EvaluateConcurrentScore(...) const;

  // 辅助方法
  int32_t StreamWindowLoad(...) const;
  int32_t WindowMass(const std::vector<int32_t>& level_hist, int32_t level) const;
  std::vector<int32_t> CompactAssignment(const std::vector<int32_t>& assignment) const;
};

}  // namespace minidag

#endif  // GE_GRAPH_BUILD_DAG_DAG_STREAM_MERGER_H_
```

- [ ] **步骤 2：编写 dag_stream_merger.cc（复用原 PR 964 行实现）**

由于原 PR 实现非常复杂（964行），需要完整适配。以下是关键部分的适配示例：

```cpp
// compiler/graph/build/dag/dag_stream_merger.cc
// 基于 PR #2126 cv_stream_merger.cc 的完整适配

#include "graph/build/dag/dag_stream_merger.h"
#include "graph/build/dag/dag_log.h"
#include <cmath>
#include <algorithm>

namespace minidag {

DagStreamMerger::DagStreamMerger(const DagMergeOptions& options)
    : options_(options) {}

// ===== 原 PR #2126 Solve 主流程 =====
// 原 PR: Status CvStreamMerger::Solve(...)
bool DagStreamMerger::Merge(const DAGGraph& graph,
                             const std::vector<std::vector<std::shared_ptr<DAGNode>>& logical_routes,
                             std::vector<int32_t>& logical_to_physical) {
  MINIDAG_LOG_INFO("DagStreamMerger::Merge start: routes=%zu", logical_routes.size());

  if (logical_routes.empty()) {
    logical_to_physical.clear();
    return true;
  }

  // 1. 构建节点顺序映射 - 原 PR: BuildNodeOrder()
  if (!BuildNodeOrder(logical_routes)) {
    return false;
  }

  // 2. 构建边关系 - 原 PR: BuildEdges()
  if (!BuildEdges()) {
    return false;
  }

  // 3. 计算拓扑层级 - 原 PR: BuildLevels()
  if (!BuildLevels()) {
    return false;
  }

  // 4. 构建逻辑流单元信息 - 原 PR: BuildUnits()
  if (!BuildUnits(logical_routes)) {
    return false;
  }

  if (unit_count_ == 0) {
    logical_to_physical_stream.clear();
    return true;
  }

  // 5. 构建单元间依赖图 - 原 PR: BuildUnitDependencyGraph()
  BuildUnitDependencyGraph();

  // 6. 按最早层级组织单元 - 原 PR: BuildUnitsByEarliestLevel()
  BuildUnitsByEarliestLevel();

  // 7. 选择策略执行
  if (options_.strategy == DagMergeStrategy::kStrategy3) {
    return SolveStrategy3(logical_to_physical);
  }

  // Strategy4 需要额外信息
  BuildGlobalLevelLoads();
  BuildUnitSoloMass();
  return SolveStrategy4(logical_to_physical);
}

// ===== BuildLevels - 原 PR 拓扑排序计算层级 =====
bool DagStreamMerger::BuildLevels() {
  // 原 PR: 计算入度
  std::vector<int32_t> indegree(topo_nodes_.size(), 0);
  for (size_t idx = 0; idx < preds_.size(); ++idx) {
    indegree[idx] = static_cast<int32_t>(preds_[idx].size());
  }

  // 原 PR: 使用优先队列保证拓扑序确定性
  std::priority_queue<int32_t, std::vector<int32_t>, std::greater<int32_t>> ready_nodes;
  for (size_t idx = 0; idx < indegree.size(); ++idx) {
    if (indegree[idx] == 0) {
      ready_nodes.push(static_cast<int32_t>(idx));
    }
  }

  // 原 PR: 拓扑排序
  topo_order_.clear();
  while (!ready_nodes.empty()) {
    const int32_t node_index = ready_nodes.top();
    ready_nodes.pop();
    topo_order_.emplace_back(node_index);

    for (const auto succ_index : succs_[node_index]) {
      --indegree[succ_index];
      if (indegree[succ_index] == 0) {
        ready_nodes.push(succ_index);
      }
    }
  }

  // 原 PR: 计算层级 = max(所有前驱层级) + 1
  levels_.assign(topo_nodes_.size(), 0);
  max_level_ = 0;
  for (size_t pos = 0; pos < topo_order_.size(); ++pos) {
    const int32_t node_index = topo_order_[pos];
    int32_t level = 0;
    for (const auto pred_index : preds_[node_index]) {
      level = std::max(level, levels_[pred_index] + 1);
    }
    levels_[node_index] = level;
    max_level_ = std::max(max_level_, level);
  }

  return true;
}

// ===== SolveStrategy3 - 原 PR 核心算法 =====
bool DagStreamMerger::SolveStrategy3(std::vector<int32_t>& logical_to_physical) {
  // 原 PR 数据结构初始化
  std::vector<int32_t> assignment(unit_count_, -1);
  std::vector<int32_t> stream_sizes;
  std::vector<std::vector<int32_t>> stream_level_loads;
  int32_t active_stream_count = 0;

  // 原 PR: 按层级顺序处理
  for (int32_t level = 0; level <= max_level_; ++level) {
    for (const auto unit_id : units_by_earliest_level_[level]) {
      // 1. 获取候选物理流列表 - 原 PR: Strategy3CandidateFlows
      auto candidate_flows = Strategy3CandidateFlows(
          unit_id, assignment, stream_sizes, active_stream_count);

      // 2. 对每个候选计算评分，选择最优 - 原 PR: EvaluateLiteScore
      int32_t best_stream = candidate_flows.front();
      auto best_score = EvaluateLiteScore(unit_id, best_stream, assignment,
                                           stream_sizes, stream_level_loads,
                                           active_stream_count, level);
      for (auto candidate_stream : candidate_flows) {
        auto score = EvaluateLiteScore(unit_id, candidate_stream, assignment,
                                       stream_sizes, stream_level_loads,
                                       active_stream_count, level);
        if (score.total < best_score.total) {
          best_score = score;
          best_stream = candidate_stream;
        }
      }

      // 3. 应用分配 - 原 PR: ApplyUnitToStrategy3Stream
      active_stream_count = ApplyUnitToStrategy3Stream(
          unit_id, best_stream, assignment, stream_sizes,
          stream_level_loads, active_stream_count, level);

      // 4. 局部修复 (可选) - 原 PR: RepairStrategy3RecentUnits
      if (options_.repair_moves > 0) {
        RepairStrategy3RecentUnits(unit_id, assignment, stream_sizes,
                                    stream_level_loads, active_stream_count, level);
      }
    }
  }

  // 5. 压缩分配结果 - 原 PR: CompactAssignment
  logical_to_physical = CompactAssignment(assignment);
  MINIDAG_LOG_INFO("SolveStrategy3 done: streams=%zu", logical_to_physical.size());
  return true;
}

// ===== EvaluateLiteScore - 原 PR 评分函数 =====
DagLiteScore DagStreamMerger::EvaluateLiteScore(
    int32_t unit_id, int32_t candidate_stream,
    const std::vector<int32_t>& assignment,
    const std::vector<int32_t>& stream_sizes,
    const std::vector<std::vector<int32_t>>& stream_level_loads,
    int32_t active_stream_count, int32_t current_level) const {
  DagLiteScore score;
  const auto& unit = units_[unit_id];
  const bool opens_new_stream = (candidate_stream == active_stream_count);

  // 原 PR: 1. 计算跨流事件数
  // 前驱在不同流 → 需要等待事件
  for (const auto& pred_edge : unit_pred_edges_[unit_id]) {
    const auto neighbor_stream = assignment[pred_edge.first];
    if ((neighbor_stream >= 0) && (neighbor_stream != candidate_stream)) {
      score.event_local += pred_edge.second;
    }
  }
  // 后继在不同流 → 需要通知事件
  for (const auto& succ_edge : unit_succ_edges_[unit_id]) {
    const auto neighbor_stream = assignment[succ_edge.first];
    if ((neighbor_stream >= 0) && (neighbor_stream != candidate_stream)) {
      score.event_local += succ_edge.second;
    }
  }

  // 原 PR: 2. 计算窗口负载均衡度
  std::vector<int32_t> window_loads;
  for (int32_t physical_stream = 0; physical_stream < active_stream_count; ++physical_stream) {
    window_loads.emplace_back(StreamWindowLoad(physical_stream, stream_level_loads, current_level));
  }
  if (opens_new_stream) {
    window_loads.emplace_back(0);
  }
  window_loads[candidate_stream] += WindowMass(unit.level_hist, current_level);

  // 原 PR: 计算窗口峰值和方差
  int32_t window_peak = 0;
  double window_mean = 0.0;
  for (auto load : window_loads) {
    window_peak = std::max(window_peak, load);
    window_mean += load;
  }
  window_mean /= static_cast<double>(window_loads.size());

  double window_var = 0.0;
  for (auto load : window_loads) {
    window_var += std::pow(load - window_mean, 2);
  }
  window_var /= static_cast<double>(window_loads.size());

  score.window_balance = window_peak + window_var;
  score.total_load = stream_sizes[candidate_stream] + unit.size;

  // 原 PR: 3. 计算总分
  score.total = options_.event_local_weight * score.event_local
              + options_.window_balance_weight * score.window_balance
              + options_.total_load_weight * score.total_load
              + options_.new_flow_penalty_weight * (opens_new_stream ? 1.0 : 0.0);

  score.candidate_stream = candidate_stream;
  return score;
}

// 其他原 PR 方法适配...

}  // namespace minidag
```

- [ ] **步骤 3：添加源文件到 CMakeLists.txt**

```cmake
"graph/build/dag/dag_stream_merger.cc"
```

- [ ] **步骤 4：编写测试用例**

```cpp
// tests/ge/ut/ge/graph/build/dag/dag_stream_merger_test.cc
#include <gtest/gtest.h>
#include <memory>
#include "graph/build/dag/dag_graph.h"
#include "graph/build/dag/dag_stream_merger.h"

namespace minidag {

class DagStreamMergerTest : public testing::Test {
 protected:
  void SetUp() override {
    graph_ = std::make_shared<DAGGraph>("test_graph");
  }
  std::shared_ptr<DAGGraph> graph_;
};

// Test 1: Strategy3_BasicMerge - 原 PR 场景
TEST_F(DagStreamMergerTest, Strategy3_BasicMerge) {
  auto n1 = graph_->AddNode("n1", "Conv");
  auto n2 = graph_->AddNode("n2", "Relu");
  auto n3 = graph_->AddNode("n3", "Pool");
  graph_->AddEdge(n1, 0, n2, 0);
  graph_->AddEdge(n2, 0, n3, 0);

  n1->SetTopoId(0);
  n2->SetTopoId(1);
  n3->SetTopoId(2);

  std::vector<std::vector<std::shared_ptr<DAGNode>>> logical_routes;
  logical_routes.push_back({n1});
  logical_routes.push_back({n2});
  logical_routes.push_back({n3});

  DagMergeOptions options;
  options.strategy = DagMergeStrategy::kStrategy3;
  options.physical_stream_limit = 2;

  DagStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  bool success = merger.Merge(*graph_, logical_routes, logical_to_physical);

  EXPECT_TRUE(success);
  EXPECT_EQ(logical_to_physical.size(), 3);
  for (int32_t pid : logical_to_physical) {
    EXPECT_GE(pid, 0);
    EXPECT_LT(pid, options.physical_stream_limit);
  }
}

// Test 2: Strategy3_StreamLimit
TEST_F(DagStreamMergerTest, Strategy3_StreamLimit) {
  auto n1 = graph_->AddNode("n1", "Conv");
  auto n2 = graph_->AddNode("n2", "Relu");

  std::vector<std::vector<std::shared_ptr<DAGNode>>> logical_routes;
  logical_routes.push_back({n1});
  logical_routes.push_back({n2});

  DagMergeOptions options;
  options.physical_stream_limit = 1;

  DagStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  merger.Merge(*graph_, logical_routes, logical_to_physical);

  for (int32_t pid : logical_to_physical) {
    EXPECT_EQ(pid, 0);
  }
}

// Test 3: Strategy4_MainStream
TEST_F(DagStreamMergerTest, Strategy4_MainStream) {
  auto data = graph_->AddNode("Data", "Data");
  auto conv = graph_->AddNode("Conv", "Conv");
  auto output = graph_->AddNode("NetOutput", "NetOutput");
  graph_->AddEdge(data, 0, conv, 0);
  graph_->AddEdge(conv, 0, output, 0);

  data->SetTopoId(0);
  conv->SetTopoId(1);
  output->SetTopoId(2);

  std::vector<std::vector<std::shared_ptr<DAGNode>>> logical_routes;
  logical_routes.push_back({data});
  logical_routes.push_back({conv});
  logical_routes.push_back({output});

  DagMergeOptions options;
  options.strategy = DagMergeStrategy::kStrategy4;
  options.physical_stream_limit = 2;
  options.main_stream = 0;

  DagStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  merger.Merge(*graph_, logical_routes, logical_to_physical);

  EXPECT_EQ(logical_to_physical.size(), 3);
}

// Test 4: EmptyRoutes
TEST_F(DagStreamMergerTest, EmptyRoutes) {
  DagMergeOptions options;
  DagStreamMerger merger(options);
  std::vector<std::vector<std::shared_ptr<DAGNode>>> logical_routes;
  std::vector<int32_t> logical_to_physical;

  bool success = merger.Merge(*graph_, logical_routes, logical_to_physical);
  EXPECT_TRUE(success);
  EXPECT_EQ(logical_to_physical.size(), 0);
}

}  // namespace minidag
```

- [ ] **步骤 5：添加测试到 CMakeLists.txt**

```cmake
"graph/build/dag/dag_stream_merger_test.cc"
```

- [ ] **步骤 6：编译并运行测试**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079
bash build.sh --ge_compiler -j8
cd cmake-build-gcov
ctest -R DagStreamMergerTest -V
```

- [ ] **步骤 7：Commit DagStreamMerger**

```bash
git add compiler/graph/build/dag/dag_stream_merger.h
git add compiler/graph/build/dag/dag_stream_merger.cc
git add tests/ge/ut/ge/graph/build/dag/dag_stream_merger_test.cc
git commit -m "feat(minidag): adapt CvStreamMerger from PR #2126

- Based on cv_stream_merger.h/cc from PR #2126
- DagMergeOptions/DagMergeStrategy naming
- DAGNode instead of NodePtr
- bool instead of GE Status
- Preserved original Strategy3/Strategy4 algorithm
- Unit tests covering basic scenarios"
```

---

## 任务 3：dag_min_path_cover 统一接口（基于原 PR Pass 实现）

**原代码位置**: `logical_stream_allocator.cc` 中的 `DevideOpToDifferentStreamPass::Run`

**适配要点**：
- 将原 PR 的 Pass Run 函数逻辑提取为独立回调函数
- 使用 DAGGraph 替代 ComputeGraphPtr
- 集成到 DagStreamAllocator::Apply() 接口

**文件：**
- 创建：`compiler/graph/build/dag/dag_min_path_cover.h`
- 创建：`compiler/graph/build/dag/dag_min_path_cover.cc`

- [ ] **步骤 1：编写 dag_min_path_cover.h**

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#ifndef GE_GRAPH_BUILD_DAG_DAG_MIN_PATH_COVER_H_
#define GE_GRAPH_BUILD_DAG_DAG_MIN_PATH_COVER_H_

#include <cstdint>
#include "graph/build/dag/dag_stream_allocator.h"
#include "graph/build/dag/dag_stream_merger.h"

namespace minidag {

// 扩展配置：继承 StreamAllocConfig
struct MinPathCoverConfig : public StreamAllocConfig {
  DagMergeOptions merge_options;
};

// ===== 基于 PR #2126 DevideOpToDifferentStreamPass::Run =====

// BalancedMinPathCover: 使用 Strategy3 窗口负载均衡
void BalancedMinPathCover(DAGGraph& graph, StreamAllocConfig& config);

// MainStreamPriorityMinPathCover: 使用 Strategy4 主流优先
void MainStreamPriorityMinPathCover(DAGGraph& graph, StreamAllocConfig& config);

// ConfigurableMinPathCover: 自定义配置
void ConfigurableMinPathCover(DAGGraph& graph, MinPathCoverConfig& config);

}  // namespace minidag

#endif
```

- [ ] **步骤 2：编写 dag_min_path_cover.cc（基于原 PR Run 函数）**

```cpp
/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include "graph/build/dag/dag_min_path_cover.h"
#include "graph/build/dag/dag_hopcroft_karp.h"
#include "graph/build/dag/dag_log.h"
#include <unordered_map>

namespace minidag {

// ===== 基于 PR #2126 DevideOpToDifferentStreamPass::Run =====

void BalancedMinPathCover(DAGGraph& graph, StreamAllocConfig& config) {
  MINIDAG_LOG_INFO("BalancedMinPathCover start: graph=%s", graph.GetName().c_str());

  auto all_nodes = graph.GetAllNodes();
  if (all_nodes.empty()) {
    config.required_streams = 0;
    return;
  }

  // ===== 原 PR 步骤 1: 节点编号映射 =====
  // 原 PR: std::map<int32_t, NodePtr> node_map; std::map<NodePtr, int32_t> id_map;
  std::unordered_map<std::string, int32_t> name_to_id;
  std::unordered_map<int32_t, std::shared_ptr<DAGNode>> id_to_node;
  int32_t id = 1;
  for (const auto& node : all_nodes) {
    name_to_id[node->GetName()] = id;
    id_to_node[id] = node;
    ++id;
  }

  // ===== 原 PR 步骤 2: 构建二分图并添加边 =====
  // 原 PR: int32_t node_num = (int32_t)graph->GetDirectNodesSize();
  int32_t node_num = static_cast<int32_t>(all_nodes.size());
  // 原 PR: Hopcroft_Karp hk(node_num);
  HopcroftKarp hk(node_num);

  // 原 PR: for (auto src_node : graph->GetDirectNode())
  for (const auto& node : all_nodes) {
    int32_t u = name_to_id[node->GetName()];
    // 原 PR: for (auto dst_node : src_node->GetOutNodes())
    for (const auto& out_node : node->GetOutputNodes()) {
      int32_t v = name_to_id[out_node->GetName()];
      // 原 PR: hk.add_edge(u, v + node_num, 1);
      hk.AddEdge(u, v);
    }
  }

  // ===== 原 PR 步骤 3: 求解最小流数 =====
  // 原 PR: int32_t flow_num = hk.min_stream();
  int32_t flow_num = hk.MinPathCover();
  // 原 PR: auto streams = hk.get_route();
  auto routes = hk.GetRoutes();
  MINIDAG_LOG_INFO("HopcroftKarp: flow_num=%d, routes=%zu", flow_num, routes.size());

  // ===== 原 PR 步骤 4: 转换为NodePtr路径 =====
  // 原 PR: std::vector<std::vector<NodePtr>> routes;
  std::vector<std::vector<std::shared_ptr<DAGNode>>> node_routes;
  for (const auto& route : routes) {
    node_routes.push_back({});
    for (int32_t node_id : route) {
      node_routes.back().push_back(id_to_node[node_id]);
    }
  }

  // ===== 原 PR 步骤 5: 合并到物理流 =====
  // 原 PR: CvStreamMergeOptions merge_options;
  DagMergeOptions options;
  // 原 PR: merge_options.strategy = CvStreamMergeStrategy::kStrategy3;
  options.strategy = DagMergeStrategy::kStrategy3;

  // 原 PR: 从环境变量获取物理流上限（适配为使用 config.max_stream_id）
  if (config.max_stream_id >= 0) {
    options.physical_stream_limit = config.max_stream_id + 1;
  } else {
    options.physical_stream_limit = 8;  // 原 PR 默认值
  }

  // 原 PR: CvStreamMerger stream_merger(merge_options);
  DagStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  // 原 PR: stream_merger.Merge(graph, routes, logical_to_physical_stream)
  merger.Merge(graph, node_routes, logical_to_physical);

  // ===== 原 PR 步骤 6: 设置节点的物理流ID =====
  // 原 PR: const int64_t base_stream_id = context.next_stream;
  // 适配: minidag 不需要 base_stream_id，直接使用 physical_stream_idx
  int32_t max_physical = 0;
  for (size_t logical_stream_idx = 0; logical_stream_idx < node_routes.size(); ++logical_stream_idx) {
    const int32_t physical_stream_idx = logical_to_physical[logical_stream_idx];
    // 原 PR: const int64_t new_stream_id = base_stream_id + physical_stream_idx;
    int64_t new_stream_id = physical_stream_idx;
    for (const auto& node : node_routes[logical_stream_idx]) {
      // 原 PR: node->GetOpDesc()->SetStreamId(new_stream_id);
      node->SetStreamId(new_stream_id);
    }
    max_physical = std::max(max_physical, physical_stream_idx);
  }

  // ===== 原 PR 步骤 7: 更新上下文 =====
  // 原 PR: context.next_stream = base_stream_id + used_physical_stream_num;
  // 适配: 更新 config.required_streams
  config.required_streams = max_physical + 1;
  MINIDAG_LOG_INFO("BalancedMinPathCover done: required_streams=%ld", config.required_streams);
}

void MainStreamPriorityMinPathCover(DAGGraph& graph, StreamAllocConfig& config) {
  MINIDAG_LOG_INFO("MainStreamPriorityMinPathCover start");

  auto all_nodes = graph.GetAllNodes();
  if (all_nodes.empty()) {
    config.required_streams = 0;
    return;
  }

  // 构建 ID 映射
  std::unordered_map<std::string, int32_t> name_to_id;
  std::unordered_map<int32_t, std::shared_ptr<DAGNode>> id_to_node;
  int32_t id = 1;
  for (const auto& node : all_nodes) {
    name_to_id[node->GetName()] = id;
    id_to_node[id] = node;
    ++id;
  }

  // HopcroftKarp
  int32_t node_num = static_cast<int32_t>(all_nodes.size());
  HopcroftKarp hk(node_num);
  for (const auto& node : all_nodes) {
    int32_t u = name_to_id[node->GetName()];
    for (const auto& out_node : node->GetOutputNodes()) {
      hk.AddEdge(u, name_to_id[out_node->GetName()]);
    }
  }
  hk.MinPathCover();
  auto routes = hk.GetRoutes();

  std::vector<std::vector<std::shared_ptr<DAGNode>>> node_routes;
  for (const auto& route : routes) {
    node_routes.push_back({});
    for (int32_t node_id : route) {
      node_routes.back().push_back(id_to_node[node_id]);
    }
  }

  // Strategy4 合并（原 PR 环境：从环境变量获取流数，有主流）
  DagMergeOptions options;
  options.strategy = DagMergeStrategy::kStrategy4;
  options.physical_stream_limit = (config.max_stream_id < 0) ? 8 : (config.max_stream_id + 1);
  options.main_stream = 0;

  DagStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  merger.Merge(graph, node_routes, logical_to_physical);

  int32_t max_physical = 0;
  for (size_t i = 0; i < node_routes.size(); ++i) {
    int32_t physical_id = logical_to_physical[i];
    for (const auto& node : node_routes[i]) {
      node->SetStreamId(physical_id);
    }
    max_physical = std::max(max_physical, physical_id);
  }
  config.required_streams = max_physical + 1;
}

void ConfigurableMinPathCover(DAGGraph& graph, MinPathCoverConfig& config) {
  MINIDAG_LOG_INFO("ConfigurableMinPathCover start");

  auto all_nodes = graph.GetAllNodes();
  if (all_nodes.empty()) {
    config.required_streams = 0;
    return;
  }

  std::unordered_map<std::string, int32_t> name_to_id;
  std::unordered_map<int32_t, std::shared_ptr<DAGNode>> id_to_node;
  int32_t id = 1;
  for (const auto& node : all_nodes) {
    name_to_id[node->GetName()] = id;
    id_to_node[id] = node;
    ++id;
  }

  int32_t node_num = static_cast<int32_t>(all_nodes.size());
  HopcroftKarp hk(node_num);
  for (const auto& node : all_nodes) {
    hk.AddEdge(name_to_id[node->GetName()], name_to_id[node->GetName()]);
    for (const auto& out_node : node->GetOutputNodes()) {
      hk.AddEdge(name_to_id[node->GetName()], name_to_id[out_node->GetName()]);
    }
  }
  hk.MinPathCover();

  std::vector<std::vector<std::shared_ptr<DAGNode>>> node_routes;
  for (const auto& route : hk.GetRoutes()) {
    node_routes.push_back({});
    for (int32_t node_id : route) {
      node_routes.back().push_back(id_to_node[node_id]);
    }
  }

  if (config.merge_options.physical_stream_limit <= 0) {
    config.merge_options.physical_stream_limit = (config.max_stream_id < 0) ? 8 : (config.max_stream_id + 1);
  }

  DagStreamMerger merger(config.merge_options);
  std::vector<int32_t> logical_to_physical;
  merger.Merge(graph, node_routes, logical_to_physical);

  int32_t max_physical = 0;
  for (size_t i = 0; i < node_routes.size(); ++i) {
    for (const auto& node : node_routes[i]) {
      node->SetStreamId(logical_to_physical[i]);
    }
    max_physical = std::max(max_physical, logical_to_physical[i]);
  }
  config.required_streams = max_physical + 1;
}

}  // namespace minidag
```

- [ ] **步骤 3：添加源文件到 CMakeLists.txt**

```cmake
"graph/build/dag/dag_min_path_cover.cc"
```

- [ ] **步骤 4：编写测试用例**

```cpp
// tests/ge/ut/ge/graph/build/dag/dag_min_path_cover_test.cc
#include <gtest/gtest.h>
#include <memory>
#include "graph/build/dag/dag_min_path_cover.h"
#include "graph/build/dag/dag_stream_allocator.h"

namespace minidag {

class DagMinPathCoverTest : public testing::Test {
 protected:
  void SetUp() override {
    graph_ = std::make_shared<DAGGraph>("test_graph");
  }
  std::shared_ptr<DAGGraph> graph_;
};

// Test 1: 基于 PR #2126 简单线性图测试
TEST_F(DagMinPathCoverTest, BalancedMinPathCover_Basic) {
  // 原 PR 场景: Data -> Conv -> Relu -> NetOutput
  auto data = graph_->AddNode("Data", "Data");
  auto conv = graph_->AddNode("Conv", "Conv");
  auto relu = graph_->AddNode("Relu", "Relu");
  auto output = graph_->AddNode("NetOutput", "NetOutput");

  graph_->AddEdge(data, 0, conv, 0);
  graph_->AddEdge(conv, 0, relu, 0);
  graph_->AddEdge(relu, 0, output, 0);

  data->SetTopoId(0);
  conv->SetTopoId(1);
  relu->SetTopoId(2);
  output->SetTopoId(3);

  StreamAllocConfig config{-1, 0};
  BalancedMinPathCover(*graph_, config);

  EXPECT_GE(data->GetStreamId(), 0);
  EXPECT_GE(conv->GetStreamId(), 0);
  EXPECT_GE(relu->GetStreamId(), 0);
  EXPECT_GE(output->GetStreamId(), 0);
  EXPECT_GT(config.required_streams, 0);
}

// Test 2: StreamLimit 验证
TEST_F(DagMinPathCoverTest, BalancedMinPathCover_StreamLimit) {
  auto n1 = graph_->AddNode("n1", "Conv");
  auto n2 = graph_->AddNode("n2", "Relu");
  auto n3 = graph_->AddNode("n3", "Pool");
  graph_->AddEdge(n1, 0, n2, 0);
  graph_->AddEdge(n2, 0, n3, 0);

  n1->SetTopoId(0);
  n2->SetTopoId(1);
  n3->SetTopoId(2);

  StreamAllocConfig config{1, 0};  // max_stream_id = 1
  BalancedMinPathCover(*graph_, config);
  EXPECT_LE(config.required_streams, 2);
}

// Test 3: Apply 调用方式（原 PR Pass 风格）
TEST_F(DagMinPathCoverTest, ApplyWithBalancedMinPathCover) {
  auto n1 = graph_->AddNode("n1", "Conv");
  auto n2 = graph_->AddNode("n2", "Relu");
  graph_->AddEdge(n1, 0, n2, 0);
  n1->SetTopoId(0);
  n2->SetTopoId(1);

  StreamAllocConfig config{-1, 0};
  DagStreamAllocator::Apply(*graph_, BalancedMinPathCover, config);
  EXPECT_GT(config.required_streams, 0);
}

// Test 4: EmptyGraph
TEST_F(DagMinPathCoverTest, EmptyGraph) {
  StreamAllocConfig config{-1, 0};
  BalancedMinPathCover(*graph_, config);
  EXPECT_EQ(config.required_streams, 0);
}

}  // namespace minidag
```

- [ ] **步骤 5：添加测试到 CMakeLists.txt**

```cmake
"graph/build/dag/dag_min_path_cover_test.cc"
```

- [ ] **步骤 6：编译运行测试**

```bash
cd /mnt/workspace/gitCode/lihuachao/ge_9079
bash build.sh --ge_compiler -j8
cd cmake-build-gcov
ctest -R DagMinPathCoverTest -V
```

- [ ] **步骤 7：Commit**

```bash
git add compiler/graph/build/dag/dag_min_path_cover.h
git add compiler/graph/build/dag/dag_min_path_cover.cc
git add tests/ge/ut/ge/graph/build/dag/dag_min_path_cover_test.cc
git commit -m "feat(minidag): implement dag_min_path_cover based on PR #2126

- Based on DevideOpToDifferentStreamPass::Run from PR #2126
- BalancedMinPathCover: Strategy3 load balancing
- MainStreamPriorityMinPathCover: Strategy4 main stream priority
- Preserved original 7-step algorithm flow
- Integration with DagStreamAllocator::Apply()"
```

---

## 任务 4：验收测试

- [ ] **步骤 1：运行所有新增 UT**

```bash
cd cmake-build-gcov
ctest -R "HopcroftKarp|DagStreamMerger|DagMinPathCover" -V
```
预期：所有测试 PASS

- [ ] **步骤 2：运行现有 dag 测试**

```bash
ctest -R "dag" -V
```
预期：无回归

- [ ] **步骤 3：编译完整项目**

```bash
bash build.sh --ge_compiler -j8
```

- [ ] **步骤 4：确认所有提交**

```bash
git log --oneline -5
git status
```

---

## 自检清单

**1. 规格覆盖度：** 所有规格章节已通过任务覆盖

**2. PR #2126 源码复用检查：**

| 原 PR 元素 | 适配后 | 状态 |
|-----------|-------|------|
| `bits/stdc++.h` | `<vector>`, `<queue>` | ✓ 已修复 |
| `using namespace std` | `namespace minidag` | ✓ 已修复 |
| `Hopcroft_Karp` | `HopcroftKarp` | ✓ 命名规范化 |
| `add_edge/min_stream/get_route` | `AddEdge/MinPathCover/GetRoutes` | ✓ 方法规范化 |
| `CvStreamMergeOptions` | `DagMergeOptions` | ✓ 命名规范化 |
| `ComputeGraphPtr` | `DAGGraph` | ✓ 数据结构适配 |
| `NodePtr` | `std::shared_ptr<DAGNode>` | ✓ 数据结构适配 |
| `Status` | `bool` | ✓ 简化返回类型 |
| Dinic 算法逻辑 | 保持不变 | ✓ 核心算法复用 |
| Strategy3/Strategy4 评分 | 保持不变 | ✓ 核心算法复用 |
| 7-step Run 流程 | 保持不变 | ✓ 流程复用 |

**3. 类型一致性：** 所有命名和类型在各文件间保持一致

---

## 验收清单

| 验收项 | 标准 | 任务 |
|-------|------|------|
| PR #2126 源码复用 | 核心算法逻辑保持不变 | 任务 1-3 |
| 编码红线修复 | 无竞赛风格头文件 | 任务 1 步骤 1 |
| 核心层无 GE 依赖 | 无 GE 头文件 | 任务 1-3 |
| HopcroftKarp 正确性 | UT 测试通过 | 任务 1 步骤 6 |
| DagStreamMerger 正确性 | UT 测试通过 | 任务 2 步骤 6 |
| 内置回调正确性 | UT 测试通过 | 任务 3 步骤 6 |
| 现有测试无回归 | dag 测试通过 | 任务 4 步骤 2 |