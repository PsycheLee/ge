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

/**
 * @brief 基于 PR #2126 stream_devide.h 的 Hopcroft_Karp 算法
 *
 * 使用 Dinic 最大流算法求解 DAG 最小路径覆盖问题。
 *
 * 算法原理：
 * - 最小路径覆盖问题：用最少路径覆盖所有节点，每条路径按拓扑序排列
 * - Dilworth 定理：最小路径覆盖数 = 节点数 - 最大匹配数
 * - 网络流建模：源点→左侧节点集U→右侧节点集V→汇点
 *
 * 原文件：compiler/graph/build/stream/stream_devide.h (+132行)
 * 适配改动：
 * - 移除 bits/stdc++.h → 标准头文件
 * - 移除 using namespace std → namespace minidag
 * - 方法命名：add_edge→AddEdge, min_stream→MinPathCover, get_route→GetRoutes
 */
class HopcroftKarp {
 public:
  /**
   * @brief 构造函数
   * @param node_num DAG 图节点数量，节点编号从 1 开始
   */
  explicit HopcroftKarp(int32_t node_num);

  /**
   * @brief 添加边：构建二分图
   * @param u 源节点 ID（左侧节点，范围 1~node_num）
   * @param v 目标节点 ID（右侧节点副本，范围 1~node_num）
   *
   * 原 PR 函数名：add_edge(int u, int v, int w)
   * 二分图构建：左侧节点 u → 右侧节点 v+node_num，容量=1
   */
  void AddEdge(int32_t u, int32_t v);

  /**
   * @brief 计算最小路径覆盖
   * @return 最少路径数量
   *
   * 原 PR 函数名：int min_stream()
   * 实现：Dinic 最大流 + 从匹配结果提取路径
   * 公式：最小路径数 = 节点数 - 最大流
   */
  int32_t MinPathCover();

  /**
   * @brief 获取路径结果
   * @return 每条路径包含的节点 ID 序列
   *
   * 原 PR 函数名：vector<vector<int>> get_route()
   */
  const std::vector<std::vector<int32_t>>& GetRoutes() const;

 private:
  /**
   * @brief Dinic 算法 BFS：构建层次图
   * @return 是否存在增广路（汇点可达）
   *
   * 原 PR 实现：bool BFS()
   */
  bool BFS();

  /**
   * @brief Dinic 算法 DFS：寻找增广路（当前弧优化）
   * @param x 当前节点
   * @param a 当前可用流量
   * @return 实际增广流量
   *
   * 原 PR 实现：int DFS(int x, int a)
   */
  int32_t DFS(int32_t x, int32_t a);

  /**
   * @brief 边结构
   *
   * 原 PR 定义：struct Edge { int from, to, cap, flow; }
   */
  struct Edge {
    int32_t from;
    int32_t to;
    int32_t cap;
    int32_t flow;
  };

  // ===== 数据成员（保持原 PR 定义和命名） =====
  int32_t node_num_;                          // 原 PR: node_num - DAG节点数
  int32_t n_;                                 // 原 PR: n - 总节点数 = node_num * 2 + 2
  int32_t s_;                                 // 原 PR: s - 源点 = 0
  int32_t t_;                                 // 原 PR: t - 汇点 = node_num * 2 + 1
  int32_t edge_num_;                          // 原 PR: edge_num - 边计数器

  std::vector<Edge> edges_;                   // 原 PR: edges - 边集合
  std::vector<std::vector<int32_t>> G_;       // 原 PR: G - 邻接表
  std::vector<bool> vis_;                     // 原 PR: vis - BFS 访问标记
  std::vector<int32_t> dis_;                  // 原 PR: dis - 距离数组（层次图）
  std::vector<int32_t> cur_;                  // 原 PR: cur - 当前弧优化
  std::vector<std::vector<int32_t>> route_;   // 原 PR: route - 最终路径结果
};

}  // namespace minidag

#endif  // GE_GRAPH_BUILD_DAG_DAG_HOPCROFT_KARP_H_