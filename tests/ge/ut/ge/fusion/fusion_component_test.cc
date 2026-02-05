/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include "common/share_graph.h"
#include "common/topo_checker.h"

#include "tests/ge/ut/ge/fusion/es_ops/es_apis.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/node_adapter.h"
#include "graph/utils/constant_utils.h"

#include "ge/fusion/pattern_matcher.h"
#include "ge/fusion/pattern.h"
#include "ge/es_graph_builder.h"
#include "ge/fusion/graph_rewriter.h"

namespace ge {
namespace fusion {
class UtestFusionComponent : public testing::Test {
 public:
  static void SetUpTestSuite() {}
  static void TearDownTestSuite() {}
};

/**
 * pattern graph:    target graph:          replace graph:
 *
 *    data                data                 data
 *     |                   |                   /   \
 *    abs1                abs1              relu   abs
 *   /   \               /  \
 *  exp  relu          exp   relu
 *                       \   /
 *                       add
 *                        |
 *                       abs1
 *                       /  \
 *                     exp  relu
 *                       \  /
 *                       add
 *                        |
 *                     netoutput
 */
TEST_F(UtestFusionComponent, InputSingleConsumer_MultiOutputs_N2M) {
  // build target graph
  auto target_graph_builder = es::EsGraphBuilder("target");
  auto target_data = target_graph_builder.CreateInput(0);
  es::EsTensorHolder last_add = nullptr;
  for (size_t i = 0u; i < 10; ++i) {
    auto abs1 = es::Abs(target_data);
    auto exp = es::Exp(abs1, 0, 0, 0);
    auto relu = es::Relu(abs1);
    last_add = es::Add(exp, relu);
    target_data = last_add;
  }
  ComputeGraphPtr target_compute_graph =
      GraphUtilsEx::GetComputeGraph(*target_graph_builder.BuildAndReset({es::Identity(last_add)}));
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);

  // build pattern
  auto pattern_graph = es::EsGraphBuilder("pattern");
  auto data = pattern_graph.CreateInput(0);
  auto abs1 = es::Abs(data);
  auto exp = es::Exp(abs1, 0, 0, 0);
  auto relu = es::Relu(abs1);
  auto graph = pattern_graph.BuildAndReset({exp, relu});
  auto pattern = std::make_unique<Pattern>(std::move(*graph));

  // build replacement graph
  auto replace_graph_builder = es::EsGraphBuilder("repalce");
  auto data_replace = replace_graph_builder.CreateInput(0);
  auto relu_r = es::Relu(data_replace);
  auto abs_r = es::Abs(data_replace);
  auto replace_graph = replace_graph_builder.BuildAndReset({relu_r, abs_r});

  // Simulate pass core match and replace
  PatternMatcher matcher(std::move(pattern), std::move(target_graph));
  std::unique_ptr<MatchResult> match;
  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "before_replace_abs");
  while ((match = matcher.MatchNext()), match != nullptr) {
    // replace
    auto rewrite_boundary = match->ToSubgraphBoundary();
    EXPECT_NE(rewrite_boundary, nullptr);
    EXPECT_EQ(SubgraphRewriter::Replace(*rewrite_boundary, *replace_graph), SUCCESS);
  }
  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "after_replace_abs");

  // check replace result
  size_t add_count = 0;
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == "Add") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectFrom({{"Relu"}, {"Abs"}}), "success");
      add_count++;
    }
  }
  EXPECT_EQ(add_count, 10);
}

/**
 * pattern graph:    target graph:          replace graph:
 *
 *                       data                 data
 *                        |                   /   \
 *    data                abs1              relu   cast
 *   /   \               /  \
 *  exp  relu          exp   relu
 *                       \   /
 *                       add
 *                        |
 *                       abs1
 *                       /  \
 *                     exp  relu
 *                       \  /
 *                       add
 *                        |
 *                     netoutput
 */
TEST_F(UtestFusionComponent, InputMultiConsumer_MultiOutputs_N2M) {
  // build target graph
  auto target_graph_builder = es::EsGraphBuilder("target");
  auto target_data = target_graph_builder.CreateInput(0);
  es::EsTensorHolder last_add = nullptr;
  for (size_t i = 0u; i < 10; ++i) {
    auto abs1 = es::Abs(target_data);
    auto exp = es::Exp(abs1, 0, 0, 0);
    auto relu = es::Relu(abs1);
    last_add = es::Add(exp, relu);
    target_data = last_add;
  }
  ComputeGraphPtr target_compute_graph =
      GraphUtilsEx::GetComputeGraph(*target_graph_builder.BuildAndReset({es::Identity(last_add)}));
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);

  // build pattern
  auto pattern_graph = es::EsGraphBuilder("pattern");
  auto data = pattern_graph.CreateInput(0);
  auto exp = es::Exp(data, 0, 0, 0);
  auto relu = es::Relu(data);
  auto graph = pattern_graph.BuildAndReset({exp, relu});
  auto pattern = std::make_unique<Pattern>(std::move(*graph));

  // build replacement graph
  auto replace_graph_builder = es::EsGraphBuilder("repalce");
  auto data_replace = replace_graph_builder.CreateInput(0);
  auto relu_r = es::Relu(data_replace);
  auto cast_r = es::Cast(data_replace, DT_INT64);
  auto replace_graph = replace_graph_builder.BuildAndReset({relu_r, cast_r});

  // Simulate pass core match and replace
  PatternMatcher matcher(std::move(pattern), target_graph);
  std::unique_ptr<MatchResult> match;
  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "before_replace_abs");
  while ((match = matcher.MatchNext()), match != nullptr) {
    // replace
    auto rewrite_boundary = match->ToSubgraphBoundary();
    EXPECT_NE(rewrite_boundary, nullptr);
    EXPECT_EQ(SubgraphRewriter::Replace(*rewrite_boundary, *replace_graph), SUCCESS);
  }
  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "after_replace_abs");

  // check replace result
  size_t add_count = 0;
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == "Add") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectFrom({{"Relu"}, {"Cast"}}), "success");
      add_count++;
    }
  }
  EXPECT_EQ(add_count, 10);
}

/**
 * pattern graph:    target graph:          replace graph:
 *
 *                        data              data0   data1
 *                         |                  |     |
 * data0 data1            abs1              relu   cast
 *   |    |               /  \
 *  exp  relu          exp   relu
 *                       \   /
 *                       add
 *                        |
 *                       abs1
 *                       /  \
 *                     exp  relu
 *                       \  /
 *                       add
 *                        |
 *                     netoutput
 */
TEST_F(UtestFusionComponent, TargetInputMultiConsumer_PatternInputSingleConsumer_MultiOutputs_N2M) {
  // build target graph
  auto target_graph_builder = es::EsGraphBuilder("target");
  auto target_data = target_graph_builder.CreateInput(0);
  es::EsTensorHolder last_add = nullptr;
  for (size_t i = 0u; i < 10; ++i) {
    auto abs1 = es::Abs(target_data);
    auto exp = es::Exp(abs1, 0, 0, 0);
    auto relu = es::Relu(abs1);
    last_add = es::Add(exp, relu);
    target_data = last_add;
  }
  ComputeGraphPtr target_compute_graph =
      GraphUtilsEx::GetComputeGraph(*target_graph_builder.BuildAndReset({es::Identity(last_add)}));
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);

  // build pattern
  auto pattern_graph = es::EsGraphBuilder("pattern");
  auto data = pattern_graph.CreateInput(0);
  auto data1 = pattern_graph.CreateInput(1);
  auto exp = es::Exp(data, 0, 0, 0);
  auto relu = es::Relu(data1);
  auto graph = pattern_graph.BuildAndReset({exp, relu});
  auto pattern = std::make_unique<Pattern>(std::move(*graph));

  // build replacement graph
  auto replace_graph_builder = es::EsGraphBuilder("repalce");
  auto data_replace = replace_graph_builder.CreateInput(0);
  auto data_replace1 = replace_graph_builder.CreateInput(1);
  auto relu_r = es::Relu(data_replace);
  auto cast_r = es::Cast(data_replace1, DT_INT64);
  auto replace_graph = replace_graph_builder.BuildAndReset({relu_r, cast_r});

  // Simulate pass core match and replace
  PatternMatcher matcher(std::move(pattern), target_graph);
  std::unique_ptr<MatchResult> match;
  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "before_replace_abs");
  while ((match = matcher.MatchNext()), match != nullptr) {
    // replace
    auto rewrite_boundary = match->ToSubgraphBoundary();
    EXPECT_NE(rewrite_boundary, nullptr);
    EXPECT_EQ(SubgraphRewriter::Replace(*rewrite_boundary, *replace_graph), SUCCESS);
  }
  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "after_replace_abs");

  // check replace result
  size_t add_count = 0;
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == "Add") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectFrom({{"Relu"}, {"Cast"}}), "success");
      add_count++;
    }
  }
  EXPECT_EQ(add_count, 10);
}

/**
 *      data    const           data   const
 *        |    /                  |     /
 *     reshape                    add
 *        |             =>         |
 *     transdata                 relu
 *       |                         |
 *      out                       out
 */
TEST_F(UtestFusionComponent, TwoNode_2Input_1Output_WithConst_Replace) {
  ComputeGraphPtr target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);

  // build pattern
  auto pattern_graph = es::EsGraphBuilder("pattern");
  auto data = pattern_graph.CreateInput(0);
  std::vector<int64_t> x_reshape_const_data({-1, 1, 256});
  std::vector<int64_t> x_reshape_shape({3});
  auto shape_const = pattern_graph.CreateConst(x_reshape_const_data,x_reshape_shape);
  auto reshape = es::Reshape(data, shape_const, 0, 0);
  auto transdata = es::TransData(reshape, "0", "29", 0, 0, 0);
  auto graph = pattern_graph.BuildAndReset({transdata});
  auto pattern = std::make_unique<Pattern>(std::move(*graph));

  // build replacement
  std::vector<int64_t> add_reshape_const_data({2, 1, 256});
  std::vector<int64_t> add_reshape_shape({3});
  auto replace_graph_builder = es::EsGraphBuilder("replace");

  auto replace_data = replace_graph_builder.CreateInput(0);
  auto add_const = replace_graph_builder.CreateConst(add_reshape_const_data,add_reshape_shape);
  auto add_tensor = es::Add(replace_data, add_const);
  auto replace_graph = replace_graph_builder.BuildAndReset({es::Relu(add_tensor)});

  // build boundary
  PatternMatcher matcher(std::move(pattern), target_graph);
  std::unique_ptr<MatchResult> match;
  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "before_replace_add");
  while ((match = matcher.MatchNext()), match != nullptr) {
    // replace
    auto rewrite_boundary = match->ToSubgraphBoundary();
    EXPECT_NE(rewrite_boundary, nullptr);
    EXPECT_EQ(SubgraphRewriter::Replace(*rewrite_boundary, *replace_graph), SUCCESS);
  }
  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "after_replace_add");

  // check replace result
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == "DynamicRNNV3") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectFrom({{"Relu"}, {CONSTANT}, {CONSTANT}, {TRANSDATA}, {TRANSDATA}, {CONSTANT}}),
                "success");
    }
    if (node->GetType() == "Relu") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectFrom({{"Add"}}), "success");
      EXPECT_EQ(checker.StrictConnectTo(0, {{"DynamicRNNV3"}}), "success");
    }
    if (node->GetType() == "Add") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectFrom({{DATA}, {CONSTANT}}), "success");
      EXPECT_EQ(checker.StrictConnectTo(0, {{"Relu"}}), "success");
      auto new_const = node->GetInDataNodes().at(1);

      // check value
      ConstGeTensorPtr weight;
      EXPECT_TRUE(ConstantUtils::GetWeight(new_const->GetOpDesc(), 0, weight));
      int64_t *out_data = (int64_t *)weight->GetData().data();
      vector<int64_t> shape_in_const;
      for (size_t i = 0; i < add_reshape_const_data.size(); ++i) {
        shape_in_const.emplace_back(out_data[i]);
      }
      EXPECT_EQ(shape_in_const, add_reshape_const_data);
    }
  }
}
}  // namespace fusion
}  // namespace ge