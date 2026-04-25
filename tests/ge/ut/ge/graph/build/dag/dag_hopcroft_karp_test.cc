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
#include <set>
#include "graph/build/dag/dag_hopcroft_karp.h"

namespace minidag {

class HopcroftKarpTest : public testing::Test {};

// Test 1: SimpleLinearPath - 原 PR #2126 场景: NodeA -> NodeB -> NodeC -> NodeD
// 期望：1 条路径覆盖整个线性链
TEST_F(HopcroftKarpTest, SimpleLinearPath) {
  HopcroftKarp hk(4);  // 4 个节点，编号 1-4
  hk.AddEdge(1, 2);    // 1 -> 2
  hk.AddEdge(2, 3);    // 2 -> 3
  hk.AddEdge(3, 4);    // 3 -> 4

  int32_t path_count = hk.MinPathCover();
  EXPECT_EQ(path_count, 1);  // 线性链只需 1 条路径

  const auto& routes = hk.GetRoutes();
  EXPECT_EQ(routes.size(), 1);
  EXPECT_EQ(routes[0].size(), 4);
  // 验证路径顺序
  EXPECT_EQ(routes[0][0], 1);
  EXPECT_EQ(routes[0][1], 2);
  EXPECT_EQ(routes[0][2], 3);
  EXPECT_EQ(routes[0][3], 4);
}

// Test 2: ParallelBranches - 原 PR #2126 场景: NodeA -> NodeB1, NodeB2, NodeB3, NodeB4
// 期望：4 条路径（A->B1, A->B2, A->B3, A->B4）
TEST_F(HopcroftKarpTest, ParallelBranches) {
  HopcroftKarp hk(5);  // A(1) -> B1(2), B2(3), B3(4), B4(5)
  hk.AddEdge(1, 2);
  hk.AddEdge(1, 3);
  hk.AddEdge(1, 4);
  hk.AddEdge(1, 5);

  int32_t path_count = hk.MinPathCover();
  EXPECT_EQ(path_count, 4);  // 需要 4 条路径覆盖

  const auto& routes = hk.GetRoutes();
  EXPECT_EQ(routes.size(), 4);
}

// Test 3: MergeStructure - 原 PR #2126 场景: NodeA1 -> NodeC, NodeA2 -> NodeC, NodeA3 -> NodeC
// 期望：3 条路径（A1->C, A2->C, A3->C）
TEST_F(HopcroftKarpTest, MergeStructure) {
  HopcroftKarp hk(4);  // A1(1), A2(2), A3(3), C(4)
  hk.AddEdge(1, 4);    // A1 -> C
  hk.AddEdge(2, 4);    // A2 -> C
  hk.AddEdge(3, 4);    // A3 -> C

  int32_t path_count = hk.MinPathCover();
  EXPECT_EQ(path_count, 3);  // A1->C, A2->C, A3->C 三条路径

  const auto& routes = hk.GetRoutes();
  EXPECT_EQ(routes.size(), 3);
}

// Test 4: SingleNode - 单节点图
TEST_F(HopcroftKarpTest, SingleNode) {
  HopcroftKarp hk(1);
  int32_t path_count = hk.MinPathCover();
  EXPECT_EQ(path_count, 1);

  const auto& routes = hk.GetRoutes();
  EXPECT_EQ(routes.size(), 1);
  EXPECT_EQ(routes[0].size(), 1);
  EXPECT_EQ(routes[0][0], 1);
}

// Test 5: EmptyGraph - 0 节点图
TEST_F(HopcroftKarpTest, EmptyGraph) {
  HopcroftKarp hk(0);
  int32_t path_count = hk.MinPathCover();
  EXPECT_EQ(path_count, 0);

  const auto& routes = hk.GetRoutes();
  EXPECT_EQ(routes.size(), 0);
}

// Test 6: AllNodesCovered - 验证覆盖完整性
TEST_F(HopcroftKarpTest, AllNodesCovered) {
  HopcroftKarp hk(5);
  hk.AddEdge(1, 2);
  hk.AddEdge(2, 3);
  hk.AddEdge(3, 4);
  hk.AddEdge(1, 5);

  hk.MinPathCover();
  const auto& routes = hk.GetRoutes();

  // 验证所有节点被覆盖
  std::set<int32_t> covered;
  for (const auto& path : routes) {
    for (int32_t node : path) {
      covered.insert(node);
    }
  }
  for (int32_t i = 1; i <= 5; ++i) {
    EXPECT_TRUE(covered.count(i) > 0) << "Node " << i << " not covered";
  }
}

// Test 7: ComplexDAG - 多层分支汇合结构
TEST_F(HopcroftKarpTest, ComplexDAG) {
  // 结构: 1->2, 1->3, 2->4, 3->4, 4->5 (菱形 + 尾巴)
  //       1
  //      / \
  //     2   3
  //      \ /
  //       4
  //       |
  //       5
  // 最小路径覆盖 = 2:
  //   路径1: 1->2->4->5 或 1->3->4->5
  //   路径2: 3 或 2（另一分支的孤立点）
  HopcroftKarp hk(5);
  hk.AddEdge(1, 2);
  hk.AddEdge(1, 3);
  hk.AddEdge(2, 4);
  hk.AddEdge(3, 4);
  hk.AddEdge(4, 5);

  int32_t path_count = hk.MinPathCover();
  // 最小路径覆盖数 = 2（一条路径覆盖 4 个节点，另一条覆盖孤立点）
  EXPECT_EQ(path_count, 2);

  const auto& routes = hk.GetRoutes();
  EXPECT_EQ(routes.size(), 2);

  // 验证所有节点被覆盖
  std::set<int32_t> covered;
  for (const auto& path : routes) {
    for (int32_t node : path) {
      covered.insert(node);
    }
  }
  for (int32_t i = 1; i <= 5; ++i) {
    EXPECT_TRUE(covered.count(i) > 0) << "Node " << i << " not covered";
  }
}

// Test 8: NoEdges - 无边图（完全孤立节点）
TEST_F(HopcroftKarpTest, NoEdges) {
  HopcroftKarp hk(3);  // 3 个孤立节点
  // 不添加任何边

  int32_t path_count = hk.MinPathCover();
  EXPECT_EQ(path_count, 3);  // 每个节点独立一条路径

  const auto& routes = hk.GetRoutes();
  EXPECT_EQ(routes.size(), 3);
}

}  // namespace minidag