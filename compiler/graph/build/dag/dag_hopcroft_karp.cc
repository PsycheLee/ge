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

// ===== 基于 PR #2126 stream_devide.h 的完整算法实现 =====
// 原 PR 文件只有头文件内联实现，此处提取为独立 .cc 文件
// 算法逻辑完全保持原 PR 实现，仅做命名规范化适配

HopcroftKarp::HopcroftKarp(int32_t node_num)
    : node_num_(node_num),
      n_(node_num * 2 + 2),
      s_(0),
      t_(node_num * 2 + 1),
      edge_num_(0) {
  // 原 PR: G.resize(n + 1) - 预分配邻接表空间
  G_.resize(n_ + 1);
  vis_.resize(n_ + 1, false);
  dis_.resize(n_ + 1, 0);
  cur_.resize(n_ + 1, 0);

  // === 关键修复：在构造函数中一次性添加源点/汇点边 ===
  // 原 PR 的网络流建模：
  // - S → U[i]: 容量=1（左侧节点 1~node_num）
  // - V[i] → T: 容量=1（右侧节点 node_num+1 ~ node_num*2）
  for (int32_t i = 1; i <= node_num_; ++i) {
    // S → 左侧节点 i
    edges_.push_back({s_, i, 1, 0});
    G_[s_].push_back(edge_num_);
    edge_num_++;
    edges_.push_back({i, s_, 0, 0});
    G_[i].push_back(edge_num_);
    edge_num_++;

    // 右侧节点 (i + node_num) → T
    edges_.push_back({i + node_num_, t_, 1, 0});
    G_[i + node_num_].push_back(edge_num_);
    edge_num_++;
    edges_.push_back({t_, i + node_num_, 0, 0});
    G_[t_].push_back(edge_num_);
    edge_num_++;
  }
}

// 原 PR: void add_edge(int u, int v, int w)
// 注意：原 PR 调用时传入的 v 已经是 (v + node_num)
// 即：调用者 hk.add_edge(u, v + node_num, 1)
// 所以这里只需添加 u → v 的二分图边
void HopcroftKarp::AddEdge(int32_t u, int32_t v) {
  // === 原 PR 算法逻辑 ===
  // 原 PR 调用方式：hk.add_edge(u, v + node_num, 1)
  // 所以 v 参数已经是右侧节点编号了

  // 正向边：u → v，容量=1
  edges_.push_back({u, v + node_num_, 1, 0});
  G_[u].push_back(edge_num_);
  edge_num_++;

  // 反向边：v → u，容量=0
  edges_.push_back({v + node_num_, u, 0, 0});
  G_[v + node_num_].push_back(edge_num_);
  edge_num_++;
}

// 原 PR: bool BFS() - Dinic 算法分层，构建层次图
bool HopcroftKarp::BFS() {
  // === 原 PR 实现 ===
  // fill(dis.begin(), dis.end(), -1) - 初始化距离为-1（未访问）
  std::fill(dis_.begin(), dis_.end(), -1);
  dis_[s_] = 0;  // 源点距离=0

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
      // 条件：边有剩余容量 且 目标节点未访问
      if (e.cap > e.flow && dis_[e.to] == -1) {
        dis_[e.to] = dis_[u] + 1;
        q.push(e.to);
      }
    }
  }

  // 原 PR: return dis[t] != -1 - 汇点是否可达
  return dis_[t_] != -1;
}

// 原 PR: int DFS(int x, int a) - 当前弧优化 DFS，寻找增广路
int32_t HopcroftKarp::DFS(int32_t x, int32_t a) {
  // === 原 PR 实现 ===
  // if (x == t || a == 0) return a - 到达汇点或流量为0
  if (x == t_ || a == 0) {
    return a;
  }

  int32_t flow = 0;

  // 原 PR: for (int& i = cur[x]; i < G[x].size(); i++)
  // 当前弧优化：从上次访问位置继续
  for (int32_t& i = cur_[x]; i < static_cast<int32_t>(G_[x].size()); i++) {
    int32_t ei = G_[x][i];
    Edge& e = edges_[ei];
    Edge& rev_e = edges_[ei ^ 1];  // 反向边索引 = ei XOR 1

    // 原 PR: if (dis[x] + 1 == dis[e.to] && e.cap > e.flow)
    // 条件：层次图约束（只沿层次递增方向）+ 有剩余容量
    if (dis_[x] + 1 == dis_[e.to] && e.cap > e.flow) {
      // 原 PR: int f = DFS(e.to, min(a, e.cap - e.flow))
      int32_t f = DFS(e.to, std::min(a, e.cap - e.flow));
      if (f > 0) {
        // 更新正向边和反向边流量
        e.flow += f;
        rev_e.flow -= f;
        flow += f;
        a -= f;

        // 原 PR: if (a == 0) break - 剩余流量用完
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
  // ===== 原 PR #2126 核心算法逻辑（完整复用） =====

  // === Step 1: Dinic 算法求解最大流 ===
  int32_t flow = 0;
  // 原 PR: const int INF = 0x3f3f3f3f - 无穷大常量
  constexpr int32_t INF = 0x3f3f3f3f;

  while (BFS()) {
    // 原 PR: fill(cur.begin(), cur.end(), 0) - 重置当前弧
    std::fill(cur_.begin(), cur_.end(), 0);

    // 原 PR: flow += DFS(s, INF) - 多次 DFS 直到无法增广
    int32_t f = DFS(s_, INF);
    while (f > 0) {
      flow += f;
      f = DFS(s_, INF);
    }
  }

  // === Step 2: 从匹配结果提取路径 ===
  // 原 PR: vector<int> to(n + 1, 0), from(n + 1, 0)
  // to[i] = i 的后继节点, from[i] = i 的前驱节点
  std::vector<int32_t> to(n_ + 1, 0);
  std::vector<int32_t> from(n_ + 1, 0);

  // 原 PR: for (int i = 1; i <= node_num; i++)
  // 扫描左侧节点，查找匹配边
  for (int32_t i = 1; i <= node_num_; i++) {
    // 原 PR: for (int j = 0; j < G[i].size(); j++)
    for (size_t j = 0; j < G_[i].size(); j++) {
      int32_t ei = G_[i][j];
      Edge& e = edges_[ei];

      // 原 PR: if (e.flow == 1) - 匹配边特征：流量=1
      if (e.flow == 1) {
        int32_t nxt = e.to - node_num_;  // 提取右侧节点对应的原图节点
        if (nxt >= 1 && nxt <= node_num_) {
          to[i] = nxt;      // i 的后继是 nxt
          from[nxt] = i;    // nxt 的前驱是 i
        }
        break;  // 原 PR: 只取第一条匹配边
      }
    }
  }

  // === Step 3: 从入度为0的节点开始追踪路径 ===
  // 原 PR: route.clear(); vector<bool> v(n + 1, false)
  route_.clear();
  std::vector<bool> v(n_ + 1, false);

  // 原 PR: for (int i = 1; i <= node_num; i++) if (from[i] == 0)
  // 入度为0的节点（无前驱）是路径起点
  for (int32_t i = 1; i <= node_num_; i++) {
    if (from[i] == 0 && !v[i]) {
      int32_t x = i;
      route_.push_back({});
      while (x) {
        // 原 PR: if (v[x]) break - 防止环（理论上DAG无环）
        if (v[x]) {
          break;
        }
        route_.back().push_back(x);
        v[x] = true;
        x = to[x];  // 沿后继链追踪
      }
    }
  }

  // === Step 4: 处理未访问的孤立节点 ===
  // 原 PR: for (int i = 1; i <= node_num; i++) if (!v[i])
  // 某些节点可能未在前驱追踪中被访问（如环外孤立点）
  for (int32_t i = 1; i <= node_num_; i++) {
    if (!v[i]) {
      route_.push_back({i});
      v[i] = true;
    }
  }

  // === Step 5: 返回最小路径数 = 节点数 - 最大流 ===
  // 原 PR: return node_num - flow
  return node_num_ - flow;
}

const std::vector<std::vector<int32_t>>& HopcroftKarp::GetRoutes() const {
  return route_;
}

}  // namespace minidag