// /* Copyright (c) 2025 Huawei Technologies Co., Ltd.
// * This file is a part of the CANN Open Software.
// * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
// * Please refer to the License for details. You may not use this file except in compliance with the License.
// * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// * See LICENSE in the root of the software repository for the full text of the License.
// * ===================================================================================================================*
#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include "common/share_graph.h"
#include "eager_style_graph_builder/esb_graph.h"
#include "eager_style_graph_builder/all_ops.h"
#include "eager_style_graph_builder/esb_funcs_cpp.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils_ex.h"

#include "compiler/graph/fusion/pattern_matcher.h"
#include "external/ge/fusion/pattern.h"
namespace ge {
namespace fusion {
using namespace es;
class UtestPatternMatcher : public testing::Test {
 public:
  static void SetUpTestSuite() {
    target_graph0 = GraphUtilsEx::CreateGraphFromComputeGraph(gert::ShareGraph::LstmpGraph());
    target_graph1 = GraphUtilsEx::CreateGraphFromComputeGraph(gert::ShareGraph::BuildStaticAbsReluExpAddNodeGraph());
  }
  static void TearDownTestSuite() {}

 private:
  static std::unordered_map<std::string, EsbTensor *> case_2_tensor_;
 protected:
  static Graph target_graph0;
  static Graph target_graph1;
};
/**

                                                                                            g1

                                                                   ┌──────────────┐     ┌─────────┐                                    ┌─────────────────┐
                                                                   │   c2894_4    │     │ c2894_5 │                                    │ y_reshape_const │
                                                                   └──────────────┘     └─────────┘                                    └─────────────────┘
                                                                     │                    │                                              │
                                                                     │ (0,2)              │ (0,5)                                        │ (0,1)
                                                                     ∨                    ∨                                              ∨
                                 ┌──────────────────────┐  (0,1)   ┌──────────────────────────────┐  (0,0)   ┌──────────────┐  (0,0)   ┌─────────────────┐  (0,0)   ┌───────────┐
                                 │       c2894_3        │ ───────> │                              │ ───────> │ transdata_17 │ ───────> │    y_reshape    │ ───────> │ NetOutput │ <┐
                                 └──────────────────────┘          │                              │          └──────────────┘          └─────────────────┘          └───────────┘  │
    (0,3)    │                              │                                                                   ∧            │
  ┌──────────────────────────────────────────────────────────────> │                              │                                                                   │            │
  │                                                                │                              │                                                                   │            │
  │                              ┌──────────────────────┐          │                              │  (2,0)   ┌──────────────┐  (0,2)                                  │            │
  │                              │   x_reshape_const    │          │            drnnv3            │ ───────> │ transdata_13 │ ────────────────────────────────────────┘            │ (0,1)
  │                              └──────────────────────┘          │                              │          └──────────────┘                                                      │
  │                                │                               │                              │                                                                                │
  │                                │ (0,1)                         │                              │                                                                                │
  │                                ∨                               │                              │                                                                                │
  │  ┌────────────────┐  (0,0)   ┌──────────────────────┐          │                              │  (1,0)   ┌──────────────┐                                                      │
  │  │ inputs_float32 │ ───────> │      x_reshape       │          │                              │ ───────> │ transdata_15 │ ─────────────────────────────────────────────────────┘
  │  └────────────────┘          └──────────────────────┘          └──────────────────────────────┘          └──────────────┘
  │                                │                                 ∧                    ∧
  │                                │ (0,0)                           │ (0,0)              │ (0,4)
  │                                ∨                                 │                    │
  │                              ┌──────────────────────┐            │                    │
  │                              │     transdata_4      │ ───────────┘                    │
  │                              └──────────────────────┘                                 │
  │                              ┌──────────────────────┐  (0,0)   ┌──────────────┐       │
  │                              │  cell_state_float32  │ ───────> │ transdata_10 │ ──────┘
  │                              └──────────────────────┘          └──────────────┘
  │
  └──────────────────────────────────────────────────────────────────┐
                                                                     │
                                 ┌──────────────────────┐  (0,0)   ┌──────────────┐
                                 │ hidden_state_float32 │ ───────> │ transdata_8  │
                                 └──────────────────────┘          └──────────────┘
 */
Graph UtestPatternMatcher::target_graph0;

/**

┌───────┐  (0,0)   ┌────────┐  (0,0)   ┌─────┐  (0,0)   ┌─────┐  (0,0)   ┌───────────┐
│ data1 │ ───────> │  abs1  │ ───────> │ exp │ ───────> │ add │ ───────> │ NetOutput │
└───────┘          └────────┘          └─────┘          └─────┘          └───────────┘
                     │                                    ∧
                     │ (0,0)                              │
                     ∨                                    │
                   ┌────────┐  (0,1)                      │
                   │  relu  │ ────────────────────────────┘
                   └────────┘
 */
Graph UtestPatternMatcher::target_graph1;
/**
 * single node match
 *      data
 *        |
 *     transdata
 *        |
 *       out
 */
TEST_F(UtestPatternMatcher, SingleNode_1Input_1Output_Match) {
  auto target_compute_graph = GraphUtilsEx::GetComputeGraph(target_graph0);
  // build pattern graph
  auto pattern_graph = es::Graph("pattern");
  auto esb_graph = pattern_graph.GetEsbGraph();
  auto data = EsCreateGraphInput(esb_graph, 0);
  auto transdata = EsTransData(data, "0", "29", 0, 0, 0);
  esb_graph->SetGraphOutput(transdata, 0);
  auto graph = pattern_graph.Build();
  auto pattern = std::make_unique<Pattern>(std::move(*graph));

  PatternMatcher matcher(std::move(pattern));
  auto match_ret = matcher.MatchAll(std::make_shared<Graph>(target_graph0));

  EXPECT_EQ(match_ret.size(), 6);
  std::vector<std::string> expect_match_node_name = {"transdata_10", "transdata_13", "transdata_15",
                                                     "transdata_17", "transdata_4",  "transdata_8"};
  std::vector<std::string> expect_match_node_input_name = {"cell_state_float32", "drnnv3", "drnnv3",
                                                     "drnnv3", "x_reshape",  "hidden_state_float32"};
  for (size_t i = 0u; i < match_ret.size(); ++i) {
    auto t_node = match_ret[i].GetTargetNode(transdata->GetProducer());
    EXPECT_STREQ(t_node->GetNamePtr(), expect_match_node_name[i].c_str());
    auto t_nodes = match_ret[i].GetTargetNodes();
    EXPECT_EQ(t_nodes.size(), 1);

    auto input_anchor = match_ret[i].GetInputIdx2TargetTensorAnchor();
    EXPECT_STREQ(input_anchor[0].node->GetNamePtr(), expect_match_node_input_name[i].c_str());

    auto output_anchor = match_ret[i].GetOutputIdx2TargetTensorAnchor();
    EXPECT_STREQ(output_anchor[0].node->GetNamePtr(), expect_match_node_name[i].c_str());
    EXPECT_EQ(output_anchor[0].output_idx, 0);
    std::cout << match_ret[i].ToString() << std::endl;
  }
}

TEST_F(UtestPatternMatcher, MatchResult_MoveConstruct_MoveAssignmentConstruct) {
  auto target_compute_graph = GraphUtilsEx::GetComputeGraph(target_graph0);
  // build pattern graph
  auto pattern_graph = es::Graph("pattern");
  auto esb_graph = pattern_graph.GetEsbGraph();
  auto data = EsCreateGraphInput(esb_graph, 0);
  auto transdata = EsTransData(data, "0", "29", 0, 0, 0);
  esb_graph->SetGraphOutput(transdata, 0);
  auto graph = pattern_graph.Build();
  auto pattern = std::make_unique<Pattern>(std::move(*graph));

  PatternMatcher matcher(std::move(pattern));
  auto match_ret = matcher.MatchAll(std::make_shared<Graph>(target_graph0));
  EXPECT_EQ(match_ret.size(), 6);

  // move construct
  auto tmp_match = std::move(match_ret[0]);
  auto t_node = tmp_match.GetTargetNode(transdata->GetProducer());
  EXPECT_STREQ(t_node->GetNamePtr(), "transdata_10");

  // move assignment construct
  MatchResult tmp_match1(nullptr);
  tmp_match1 =  std::move(tmp_match);
  t_node = tmp_match1.GetTargetNode(transdata->GetProducer());
  EXPECT_STREQ(t_node->GetNamePtr(), "transdata_10");
  EXPECT_EQ(tmp_match.GetTargetNode(transdata->GetProducer()), nullptr);
}
/**
 * single node match
 *      data    const
 *        |    /
 *     reshape
 *        |
 *       out
 */
TEST_F(UtestPatternMatcher, SingleNode_2Input_1Output_WithConst_Match) {
  // build pattern graph
  auto pattern_graph = es::Graph("pattern");
  auto esb_graph = pattern_graph.GetEsbGraph();
  auto data = EsCreateGraphInput(esb_graph, 0);

  std::vector<int64_t> x_reshape_const_data({-1, 1, 256});
  std::vector<int64_t> x_reshape_shape({3});

  auto shape_const = EsCreateConstInt64(esb_graph, x_reshape_const_data.data(), x_reshape_shape.data(), x_reshape_shape.size());
  auto reshape = EsReshape(data, shape_const, 0, 0);
  esb_graph->SetGraphOutput(reshape, 0);
  auto graph = pattern_graph.Build();
  auto pattern = std::make_unique<Pattern>(std::move(*graph));

  PatternMatcher matcher(std::move(pattern));
  auto match_ret = matcher.MatchAll(std::make_shared<Graph>(target_graph0));

  EXPECT_EQ(match_ret.size(), 2);
  std::vector<std::string> expect_match_node_name = {"x_reshape", "y_reshape"};
  for (size_t i = 0u; i < match_ret.size(); ++i) {
    auto t_node = match_ret[i].GetTargetNode(reshape->GetProducer());
    EXPECT_STREQ(t_node->GetNamePtr(), expect_match_node_name[i].c_str());
  }
}

/**
 *      data    const
 *        |    /
 *     reshape
 *        |
 *     transdata
 *       |
 *      out
 */
TEST_F(UtestPatternMatcher, TwoNode_2Input_1Output_WithConst_Match) {
  // build pattern graph
  auto pattern_graph = es::Graph("pattern");
  auto esb_graph = pattern_graph.GetEsbGraph();
  auto data = EsCreateGraphInput(esb_graph, 0);

  std::vector<int64_t> x_reshape_const_data({-1, 1, 256});
  std::vector<int64_t> x_reshape_shape({3});
  auto shape_const = EsCreateConstInt64(esb_graph, x_reshape_const_data.data(), x_reshape_shape.data(), x_reshape_shape.size());
  auto reshape = EsReshape(data, shape_const, 0, 0);
  auto transdata = EsTransData(reshape, "0", "29", 0, 0, 0);
  esb_graph->SetGraphOutput(transdata, 0);
  auto graph = pattern_graph.Build();
  auto pattern = std::make_unique<Pattern>(std::move(*graph));

  PatternMatcher matcher(std::move(pattern));
  GraphUtils::DumpGEGraphToOnnx(*GraphUtilsEx::GetComputeGraph(target_graph0).get(), "LSTM", true);
  auto match_ret = matcher.MatchAll(std::make_shared<Graph>(target_graph0));

  EXPECT_EQ(match_ret.size(), 1);
  auto t_reshape_node = match_ret[0].GetTargetNode(reshape->GetProducer());
  EXPECT_STREQ(t_reshape_node->GetNamePtr(), "x_reshape");
  auto t_transdata_node = match_ret[0].GetTargetNode(transdata->GetProducer());
  EXPECT_STREQ(t_transdata_node->GetNamePtr(), "transdata_4");
}

/**
 * pattern graph:    target graph:
 *
 *    data                data
 *     |                   |
 *    abs1                abs1
 *   /   \               /  \
 *  exp  relu          exp   relu
 *                       \   /
 *                       add
 *                        |
 *                     netoutput

 */
TEST_F(UtestPatternMatcher, 3Node_1Input_2Output_Match) {
  // build pattern graph
  auto pattern_graph = es::Graph("pattern");
  auto esb_graph = pattern_graph.GetEsbGraph();
  auto data = EsCreateGraphInput(esb_graph, 0);
  auto abs1 = EsAbs(data);
  auto exp = EsExp(abs1, 0 , 0, 0);
  auto relu = EsRelu(abs1);
  esb_graph->SetGraphOutput(exp, 0);
  esb_graph->SetGraphOutput(relu, 1);
  auto graph = pattern_graph.Build();
  auto pattern = std::make_unique<Pattern>(std::move(*graph));

  PatternMatcher matcher(std::move(pattern));
  auto match_ret = matcher.MatchAll(std::make_shared<Graph>(target_graph1));

  EXPECT_EQ(match_ret.size(), 1);
  auto t_abs1_node = match_ret[0].GetTargetNode(abs1->GetProducer());
  EXPECT_STREQ(t_abs1_node->GetNamePtr(), "abs1");
  auto t_exp_node = match_ret[0].GetTargetNode(exp->GetProducer());
  EXPECT_STREQ(t_exp_node->GetNamePtr(), "exp");
  auto t_relu_node = match_ret[0].GetTargetNode(relu->GetProducer());
  EXPECT_STREQ(t_relu_node->GetNamePtr(), "relu");
}

/**
 * pattern graph:    target graph:
 *
 *     data                data
 *     |   \                 |
 *    abs1  relu           abs1
 *    |                    /  \
 *   exp                exp   relu
 *                       \   /
 *                       add
 *                        |
 *                     netoutput

*/
TEST_F(UtestPatternMatcher, 3Node_1Input_2Output_Miss) {
  // build pattern graph
  auto pattern_graph = es::Graph("pattern");
  auto esb_graph = pattern_graph.GetEsbGraph();
  auto data = EsCreateGraphInput(esb_graph, 0);
  auto abs1 = EsAbs(data);
  auto exp = EsExp(abs1, 0 , 0, 0);
  auto relu = EsRelu(data);
  esb_graph->SetGraphOutput(exp, 0);
  esb_graph->SetGraphOutput(relu, 1);
  auto graph = pattern_graph.Build();
  auto pattern = std::make_unique<Pattern>(std::move(*graph));

  PatternMatcher matcher(std::move(pattern));
  auto match_ret = matcher.MatchAll(std::make_shared<Graph>(target_graph1));

  EXPECT_EQ(match_ret.size(), 0);
}

/**
 * pattern0                      pattern1
 *      data    const             data
 *        |    /                   \
 *     reshape                    transdata  data
 *        |                          \        /
 *     transdata                      reshape
 *       |                              \
 *      out                            out
 */
TEST_F(UtestPatternMatcher, 2Patterns_Match) {
  // build pattern graph0
  auto pattern_graph = es::Graph("pattern");
  auto esb_graph = pattern_graph.GetEsbGraph();
  auto data = EsCreateGraphInput(esb_graph, 0);

  std::vector<int64_t> x_reshape_const_data({-1, 1, 256});
  std::vector<int64_t> x_reshape_shape({3});
  auto shape_const = EsCreateConstInt64(esb_graph, x_reshape_const_data.data(), x_reshape_shape.data(), x_reshape_shape.size());
  auto reshape = EsReshape(data, shape_const, 0, 0);
  auto transdata = EsTransData(reshape, "0", "29", 0, 0, 0);
  esb_graph->SetGraphOutput(transdata, 0);
  auto graph = pattern_graph.Build();
  auto pattern = std::make_unique<Pattern>(std::move(*graph));

  // build pattern graph1
  auto pattern_graph1= es::Graph("pattern1");
  auto esb_graph1 = pattern_graph1.GetEsbGraph();
  auto transdata1 = EsTransData(EsCreateGraphInput(esb_graph1, 0), "0", "29", 0, 0, 0);
  auto reshape1 = EsReshape(transdata1, EsCreateGraphInput(esb_graph1, 1), 0, 0);
  esb_graph1->SetGraphOutput(reshape1, 0);
  auto graph1 = pattern_graph1.Build();
  auto pattern1 = std::make_unique<Pattern>(std::move(*graph1));

  PatternMatcher matcher(std::move(pattern));
  PatternMatcher matcher1(std::move(pattern1));
  //dlog_setlevel(GE_MODULE_NAME, 0, 0);
  auto match_ret = matcher.MatchAll(std::make_shared<Graph>(target_graph0));
  auto match_ret1 = matcher1.MatchAll(std::make_shared<Graph>(target_graph0));
  match_ret.insert(match_ret.cend(), match_ret1.cbegin(), match_ret1.cend());

  EXPECT_EQ(match_ret.size(), 2);
  auto t_reshape_node = match_ret[0].GetTargetNode(reshape->GetProducer());
  EXPECT_STREQ(t_reshape_node->GetNamePtr(), "x_reshape");
  auto t_transdata_node = match_ret[0].GetTargetNode(transdata->GetProducer());
  EXPECT_STREQ(t_transdata_node->GetNamePtr(), "transdata_4");

  auto t_reshape_node_1 = match_ret[1].GetTargetNode(reshape1->GetProducer());
  EXPECT_STREQ(t_reshape_node_1->GetNamePtr(), "y_reshape");
  auto t_transdata_node_1 = match_ret[1].GetTargetNode(transdata1->GetProducer());
  EXPECT_STREQ(t_transdata_node_1->GetNamePtr(), "transdata_17");
}
} // namespace fusion
} // namespace ge