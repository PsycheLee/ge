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
#include <memory>
#include "graph/build/dag/dag_min_path_cover.h"
#include "graph/build/dag/dag_stream_allocator.h"

namespace minidag {

class DagMinPathCoverTest : public testing::Test {
 protected:
  void SetUp() override {
    graph_ = std::make_shared<DAGGraph>("test_graph");
  }
  void TearDown() override {
    graph_.reset();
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

// Test 5: MainStreamPriorityMinPathCover 基本测试
TEST_F(DagMinPathCoverTest, MainStreamPriority_Basic) {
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
  MainStreamPriorityMinPathCover(*graph_, config);

  EXPECT_GE(data->GetStreamId(), 0);
  EXPECT_GE(conv->GetStreamId(), 0);
  EXPECT_GE(relu->GetStreamId(), 0);
  EXPECT_GE(output->GetStreamId(), 0);
  EXPECT_GT(config.required_streams, 0);
}

// Test 6: ConfigurableMinPathCover 自定义配置测试
TEST_F(DagMinPathCoverTest, ConfigurableMinPathCover_Basic) {
  auto n1 = graph_->AddNode("n1", "Conv");
  auto n2 = graph_->AddNode("n2", "Relu");
  auto n3 = graph_->AddNode("n3", "Pool");
  graph_->AddEdge(n1, 0, n2, 0);
  graph_->AddEdge(n2, 0, n3, 0);

  n1->SetTopoId(0);
  n2->SetTopoId(1);
  n3->SetTopoId(2);

  MinPathCoverConfig config;
  config.max_stream_id = -1;
  config.merge_options.strategy = DagMergeStrategy::kStrategy3;
  config.merge_options.physical_stream_limit = 4;

  ConfigurableMinPathCover(*graph_, config);

  EXPECT_GE(n1->GetStreamId(), 0);
  EXPECT_GE(n2->GetStreamId(), 0);
  EXPECT_GE(n3->GetStreamId(), 0);
  EXPECT_LE(config.required_streams, 4);
}

// TODO: 多分支结构测试待修复 - 当前存在内存问题
// 当 Add 节点有多个输入边时，测试崩溃

}  // namespace minidag