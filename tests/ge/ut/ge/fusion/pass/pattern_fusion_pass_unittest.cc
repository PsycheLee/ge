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
#include "tests/ge/ut/ge/fusion/es_ops/es_apis.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/node_adapter.h"

#include "stub/gert_runtime_stub.h"

#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "ge/fusion/pattern.h"
#include "ge/es_graph_builder.h"

#include "common/topo_checker.h"
#include "register/custom_pass_context_impl.h"
#include "ge/ge_utils.h"
#include "graph/utils/connection_matrix_impl.h"

namespace ge {
namespace fusion {
using namespace es;
class UtestPatternFusionPass : public testing::Test {
 public:
  static void SetUpTestSuite() {}
  static void TearDownTestSuite() {}
};
/**
 * single node match
 *      data
 *        |
 *     transdata
 *        |
 *       out
 */
TEST_F(UtestPatternFusionPass, SingleNode_1Input_1Output) {
  // define pass
  class TransDataToReluPass : public PatternFusionPass {
   protected:
    std::vector<PatternUniqPtr> Patterns() override {
      std::vector<PatternUniqPtr> patterns;
      // build pattern graph
      auto pattern_graph = EsGraphBuilder("pattern");
      auto data = pattern_graph.CreateInput(0);
      auto transdata = TransData(data, "0", "29", 0, 0, 0);
      auto graph = pattern_graph.BuildAndReset({transdata});
      auto pattern = std::make_unique<Pattern>(std::move(*graph));
      patterns.emplace_back(std::move(pattern));
      return patterns;
    }
    std::unique_ptr<Graph> Replacement(const unique_ptr<MatchResult> &match_result) override {
      auto replace_graph = EsGraphBuilder("replacement");
      auto data = replace_graph.CreateInput(0);
      auto relu = Relu(data);
      return replace_graph.BuildAndReset({relu});
    }
  };

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);
  TransDataToReluPass transdata_2_relu_pass;
  CustomPassContext context;
  EXPECT_EQ(transdata_2_relu_pass.Run(target_graph, context), SUCCESS);

  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "after_replace");
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == "DynamicRNNV3") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectFrom({{"Relu"}, {CONSTANT}, {CONSTANT}, {"Relu"}, {"Relu"}, {CONSTANT}}),
                "success");
      EXPECT_EQ(checker.StrictConnectTo(0, {{"Relu"}}), "success");
      EXPECT_EQ(checker.StrictConnectTo(1, {{"Relu"}}), "success");
      EXPECT_EQ(checker.StrictConnectTo(2, {{"Relu"}}), "success");
    }
    if (node->GetName() == "x_reshape") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectTo(0, {{"Relu"}}), "success");
    }
    if (node->GetName() == "y_reshape") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectFrom({{"Relu"}, {CONSTANT}}), "success");
    }
    if (node->GetType() == "Relu") {
      // check attr
      std::vector<std::string> origin_types;
      const bool has_origin_op_attr =
          ge::AttrUtils::GetListStr(node->GetOpDesc(), ATTR_NAME_DATA_DUMP_ORIGIN_OP_TYPES, origin_types);
      EXPECT_TRUE(has_origin_op_attr);
      EXPECT_TRUE(origin_types.size() == 1);
      EXPECT_STREQ(origin_types[0].c_str(), TRANSDATA);
    }
  }

  // check not changed
  EXPECT_EQ(transdata_2_relu_pass.Run(target_graph, context), NOT_CHANGED);
}

TEST_F(UtestPatternFusionPass, SingleNode_1Input_1Output_AfterInfershape) {
  // define pass
  class TransDataToReluPass : public PatternFusionPass {
   protected:
    std::vector<PatternUniqPtr> Patterns() override {
      std::vector<PatternUniqPtr> patterns;
      // build pattern graph
      auto pattern_graph = EsGraphBuilder("pattern");
      auto data = pattern_graph.CreateInput(0);
      auto transdata = TransData(data, "0", "29", 0, 0, 0);
      auto graph = pattern_graph.BuildAndReset({transdata});
      auto pattern = std::make_unique<Pattern>(std::move(*graph));
      patterns.emplace_back(std::move(pattern));
      return patterns;
    }
    std::unique_ptr<Graph> Replacement(const unique_ptr<MatchResult> &match_result) override {
      auto replace_graph = EsGraphBuilder("replacement");
      auto data = replace_graph.CreateInput(0);
      auto relu = Relu(data);
      auto repalcement_graph = replace_graph.BuildAndReset({relu});
      // mock infer func
      const auto stub_infer_func = [](Operator &op) {
        auto input_shape = op.GetInputDesc(0).GetShape();
        auto output_desc = op.GetOutputDesc(0);
        output_desc.SetShape(input_shape);
        op.UpdateOutputDesc((int)0, output_desc);
        return GRAPH_SUCCESS;
      };
      for (const auto &node : GraphUtilsEx::GetComputeGraph(*repalcement_graph)->GetDirectNode()) {
        node->GetOpDesc()->AddInferFunc(stub_infer_func);
      }

      std::vector<SubgraphInput> subgraph_inputs;
      match_result->ToSubgraphBoundary()->GetAllInputs(subgraph_inputs);
      std::vector<ge::Shape> input_shapes;
      for (const auto &subgraph_input : subgraph_inputs) {
        auto boundary_input = subgraph_input.GetAllInputs();

        auto node_output = boundary_input.at(0);
        TensorDesc tensor_desc;
        node_output.node.GetOutputDesc(node_output.index, tensor_desc);
        input_shapes.emplace_back(tensor_desc.GetShape());
      }
      GE_ASSERT_SUCCESS(GeUtils::InferShape(*repalcement_graph, input_shapes));
      return repalcement_graph;
    }
  };

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);
  TransDataToReluPass transdata_2_relu_pass;
  CustomPassContext context;
  EXPECT_EQ(transdata_2_relu_pass.Run(target_graph, context), SUCCESS);

  GraphUtils::DumpGEGraphToOnnx(*target_compute_graph, "after_replace");
  bool find_transdata_4 = false;
  for (const auto &node : target_compute_graph->GetDirectNode()) {
    if (node->GetType() == "DynamicRNNV3") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectFrom({{"Relu"}, {CONSTANT}, {CONSTANT}, {"Relu"}, {"Relu"}, {CONSTANT}}),
                "success");
      EXPECT_EQ(checker.StrictConnectTo(0, {{"Relu"}}), "success");
      EXPECT_EQ(checker.StrictConnectTo(1, {{"Relu"}}), "success");
      EXPECT_EQ(checker.StrictConnectTo(2, {{"Relu"}}), "success");
    }
    if (node->GetName() == "x_reshape") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectTo(0, {{"Relu"}}), "success");
    }
    if (node->GetName() == "y_reshape") {
      auto checker = gert::NodeTopoChecker(node);
      EXPECT_EQ(checker.StrictConnectFrom({{"Relu"}, {CONSTANT}}), "success");
    }

    if (node->GetType() == "Relu") {
      // check attr
      std::vector<std::string> origin_types;
      const bool has_origin_op_attr =
          ge::AttrUtils::GetListStr(node->GetOpDesc(), ATTR_NAME_DATA_DUMP_ORIGIN_OP_TYPES, origin_types);
      EXPECT_TRUE(has_origin_op_attr);
      EXPECT_TRUE(origin_types.size() == 1);
      EXPECT_STREQ(origin_types[0].c_str(), TRANSDATA);

      std::vector<std::string> origin_op_names;
      ge::AttrUtils::GetListStr(node->GetOpDesc(), ATTR_NAME_DATA_DUMP_ORIGIN_OP_NAMES, origin_op_names);

      if (origin_op_names[0] == "transdata_4") {
        std::vector<int64_t> expect_shape = {1, -1, 256};
        find_transdata_4 = true;
        // check shape
        const auto input_shape = node->GetOpDesc()->GetInputDesc(0).GetShape();
        EXPECT_EQ(input_shape.GetDimNum(), expect_shape.size());
        for (size_t i = 0u; i < expect_shape.size(); ++i) {
          EXPECT_EQ(input_shape.GetDim(i), expect_shape[i]);
        }
        const auto output_shape = node->GetOpDesc()->GetOutputDesc(0).GetShape();
        EXPECT_EQ(output_shape.GetDimNum(), expect_shape.size());
        for (size_t i = 0u; i < expect_shape.size(); ++i) {
          EXPECT_EQ(output_shape.GetDim(i), expect_shape[i]);
        }
      }
    }
  }
  EXPECT_TRUE(find_transdata_4);
}

TEST_F(UtestPatternFusionPass, NotMeetRequirement) {
  // define pass
  class TransDataToReluPass : public PatternFusionPass {
   protected:
    std::vector<PatternUniqPtr> Patterns() override {
      std::vector<PatternUniqPtr> patterns;
      // build pattern graph
      auto pattern_graph = EsGraphBuilder("pattern");
      auto data = pattern_graph.CreateInput(0);
      auto transdata = TransData(data, "0", "29", 0, 0, 0);
      auto graph = pattern_graph.BuildAndReset({transdata});
      auto pattern = std::make_unique<Pattern>(std::move(*graph));
      patterns.emplace_back(std::move(pattern));
      return patterns;
    }
    bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
      return false;
    }
    std::unique_ptr<Graph> Replacement(const unique_ptr<MatchResult> &match_result) override {
      auto replace_graph = EsGraphBuilder("replacement");
      auto data = replace_graph.CreateInput(0);
      auto relu = Relu(data);
      return replace_graph.BuildAndReset({relu});
    }
  };

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);
  TransDataToReluPass transdata_2_relu_pass;
  CustomPassContext context;
  EXPECT_EQ(transdata_2_relu_pass.Run(target_graph, context), NOT_CHANGED);
}

TEST_F(UtestPatternFusionPass, RepalceFailed) {
  // define pass
  class TransDataToReluPass : public PatternFusionPass {
   protected:
    std::vector<PatternUniqPtr> Patterns() override {
      std::vector<PatternUniqPtr> patterns;
      // build pattern graph
      auto pattern_graph = EsGraphBuilder("pattern");
      auto data = pattern_graph.CreateInput(0);
      auto transdata = TransData(data, "0", "29", 0, 0, 0);
      auto graph = pattern_graph.BuildAndReset({transdata});
      auto pattern = std::make_unique<Pattern>(std::move(*graph));
      patterns.emplace_back(std::move(pattern));
      return patterns;
    }
    bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
      return true;
    }
    std::unique_ptr<Graph> Replacement(const unique_ptr<MatchResult> &match_result) override {
      auto replace_graph = EsGraphBuilder("replacement");
      auto data = replace_graph.CreateInput(0);
      auto data1 = replace_graph.CreateInput(1);
      auto relu = Relu(data);
      return replace_graph.BuildAndReset({relu, data1});
    }
  };

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);
  TransDataToReluPass transdata_2_relu_pass;
  CustomPassContext context;
  EXPECT_NE(transdata_2_relu_pass.Run(target_graph, context), SUCCESS);
  EXPECT_NE(transdata_2_relu_pass.Run(target_graph, context), NOT_CHANGED);
}

/**
 * single node match
 *      data
 *        |
 *     transdata
 *        |
 *       out
 */
TEST_F(UtestPatternFusionPass, SingleNode_1Input_1Output_EnableIrAttrMatch_NotChange) {
  // define pass
  class TransDataToReluPass : public PatternFusionPass {
   public:
    TransDataToReluPass() : PatternFusionPass(PatternMatcherConfigBuilder().EnableIrAttrMatch().Build()) {}

   protected:
    std::vector<PatternUniqPtr> Patterns() override {
      std::vector<PatternUniqPtr> patterns;
      // build pattern graph
      auto pattern_graph = EsGraphBuilder("pattern");
      auto data = pattern_graph.CreateInput(0);
      auto transdata = es::TransData(data, "0", "29", 0, 0, 0);
      auto pattern = std::make_unique<Pattern>(std::move(*pattern_graph.BuildAndReset({transdata})));
      patterns.emplace_back(std::move(pattern));
      return patterns;
    }
    std::unique_ptr<Graph> Replacement(const unique_ptr<MatchResult> &match_result) override {
      auto replace_graph = EsGraphBuilder("replacement");
      auto data = replace_graph.CreateInput(0);
      auto relu = es::Relu(data);
      return replace_graph.BuildAndReset({relu});
    }
  };

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);
  TransDataToReluPass transdata_2_relu_pass;
  CustomPassContext context;
  EXPECT_EQ(transdata_2_relu_pass.Run(target_graph, context), NOT_CHANGED);
}

// target graph:                       pattern_graph:
//      data0                                data0
//        |                                    |
//       abs      data1                       abs
//      /    \c   /                            |
//    relu     relu1                          relu
//      \     /c  |                            |
//        abs1    |                           abs1
//            \   /                            |
//            add                           netoutput
//             |
//          netoutput
TEST_F(UtestPatternFusionPass, CycleMakerPass_NotChange) {
  // define target graph
  auto target_graph_builder = EsGraphBuilder("target");

  auto data0 = target_graph_builder.CreateInput(0);
  auto data1 = target_graph_builder.CreateInput(1);
  auto abs = Abs(data0);
  auto relu = Relu(abs);
  auto abs1 = Abs(relu);
  auto relu1 = Relu(data1);
  auto add = Add(abs1, relu1);
  GraphUtils::AddEdge(NodeAdapter::GNode2Node(*abs.GetProducer())->GetOutControlAnchor(),
    NodeAdapter::GNode2Node(*relu1.GetProducer())->GetInControlAnchor());
  GraphUtils::AddEdge(NodeAdapter::GNode2Node(*relu1.GetProducer())->GetOutControlAnchor(),
    NodeAdapter::GNode2Node(*abs1.GetProducer())->GetInControlAnchor());
  auto target_graph = std::make_shared<Graph>(*target_graph_builder.BuildAndReset({add}));

  class CycleMakerPass : public PatternFusionPass {
   public:
    //CycleMakerPass() : PatternFusionPass() {}
   protected:
    std::vector<PatternUniqPtr> Patterns() override {
      std::vector<PatternUniqPtr> patterns;
      auto pattern_graph = EsGraphBuilder("pattern");
      auto data = pattern_graph.CreateInput(0);
      auto abs1 = Abs(Relu(Abs(data)));
      auto pattern = std::make_unique<Pattern>(std::move(*pattern_graph.BuildAndReset({abs1})));
      patterns.emplace_back(std::move(pattern));
      return patterns;
    }
    std::unique_ptr<Graph> Replacement(const unique_ptr<MatchResult> &match_result) override {
      auto replace_graph = EsGraphBuilder("replacement");
      auto data = replace_graph.CreateInput(0);
      auto relu = Relu(data);
      return replace_graph.BuildAndReset({relu});
    }
  };

  CycleMakerPass cycle_maker_pass;
  CustomPassContext context;
  EXPECT_EQ(cycle_maker_pass.Run(target_graph, context), NOT_CHANGED);
}

TEST_F(UtestPatternFusionPass, CaptureTensors) {
  // define pass
  class TestPassForCaptureTensors : public PatternFusionPass {
   protected:
    std::vector<PatternUniqPtr> Patterns() override {
      // build pattern graph
      std::vector<PatternUniqPtr> patterns;
      auto pattern_graph = EsGraphBuilder("pattern");
      auto data = pattern_graph.CreateInput(0);
      auto data1 = pattern_graph.CreateInput(1);
      auto add_tensor = es::Add(data, data1);
      auto pattern = std::make_unique<Pattern>(std::move(*pattern_graph.BuildAndReset({add_tensor})));

      pattern->CaptureTensor({*data.GetProducer(), 0})
          .CaptureTensor({*data1.GetProducer(), 0});
      patterns.emplace_back(std::move(pattern));
      return patterns;
    }
    bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
      NodeIo capture_io_0;
      NodeIo capture_io_1;
      std::vector<NodeIo> node_outputs;
      EXPECT_EQ(match_result->GetPattern()->GetCapturedTensors(node_outputs), SUCCESS);
      EXPECT_EQ(node_outputs.size(), 2);
      EXPECT_EQ(match_result->GetCapturedTensor(0, capture_io_0), SUCCESS);
      EXPECT_EQ(match_result->GetCapturedTensor(1, capture_io_1), SUCCESS);
      return true;
    }
    std::unique_ptr<Graph> Replacement(const unique_ptr<MatchResult> &match_result) override {
      auto replace_graph = EsGraphBuilder("replacement");
      auto data = replace_graph.CreateInput(0);
      auto data1 = replace_graph.CreateInput(1);
      auto add_tensor = es::Add(data, data1);
      return replace_graph.BuildAndReset({add_tensor});
    }
  };

  auto target_compute_graph = gert::ShareGraph::AicoreGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);
  TestPassForCaptureTensors test_pass_for_capture_tensors;
  CustomPassContext context;
  test_pass_for_capture_tensors.Run(target_graph, context);
}

TEST_F(UtestPatternFusionPass, CaptureData) {
  // define pass
  class TestPassForCaptureTensors : public PatternFusionPass {
   protected:
    std::vector<PatternUniqPtr> Patterns() override {
      // build pattern graph
      std::vector<PatternUniqPtr> patterns;
      auto pattern_graph = EsGraphBuilder("pattern");
      auto data = pattern_graph.CreateInput(0);
      std::vector<int64_t> x_reshape_const_data({-1, 1, 256});
      std::vector<int64_t> x_reshape_shape({3});
      auto shape_const =pattern_graph.CreateConst(x_reshape_const_data, x_reshape_shape);
      auto reshape = es::Reshape(data, shape_const, 0, 0);
      auto pattern = std::make_unique<Pattern>(std::move(*pattern_graph.BuildAndReset({reshape})));
      pattern->CaptureTensor(shape_const);
      patterns.emplace_back(std::move(pattern));
      return patterns;
    }
    bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
      NodeIo capture_io;
      EXPECT_EQ(match_result->GetCapturedTensor(0, capture_io), SUCCESS);
      auto capture_node = capture_io.node;
      TensorDesc tensor_desc;
      EXPECT_EQ(capture_node.GetOutputDesc(0, tensor_desc), GRAPH_SUCCESS);
      return true;
    }
    std::unique_ptr<Graph> Replacement(const unique_ptr<MatchResult> &match_result) override {
      auto replace_graph = EsGraphBuilder("replacement");
      auto data = replace_graph.CreateInput(0);
      std::vector<int64_t> x_reshape_const_data({-1, 1, 256});
      std::vector<int64_t> x_reshape_shape({3});
      auto shape_const =replace_graph.CreateConst(x_reshape_const_data, x_reshape_shape);
      auto reshape = es::Reshape(data, shape_const, 0, 0);
      return replace_graph.BuildAndReset({reshape});
    }
  };

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);
  TestPassForCaptureTensors test_pass_for_capture_tensors;
  CustomPassContext context;
  test_pass_for_capture_tensors.Run(target_graph, context);
}

TEST_F(UtestPatternFusionPass, GetPatternName) {
  // define pass
  class TestPassForCaptureTensors : public PatternFusionPass {
   protected:
    std::vector<PatternUniqPtr> Patterns() override {
      // build pattern graph
      std::vector<PatternUniqPtr> patterns;
      auto pattern_graph = EsGraphBuilder("pattern");
      auto data = pattern_graph.CreateInput(0);
      std::vector<int64_t> x_reshape_const_data({-1, 1, 256});
      std::vector<int64_t> x_reshape_shape({3});
      auto shape_const = pattern_graph.CreateConst(x_reshape_const_data, x_reshape_shape);
      auto reshape = Reshape(data, shape_const, 0, 0);
      auto graph = pattern_graph.BuildAndReset({reshape});
      auto pattern = std::make_unique<Pattern>(std::move(*graph));

      patterns.emplace_back(std::move(pattern));
      return patterns;
    }
    bool MeetRequirements(const std::unique_ptr<MatchResult> &match_result) override {
      auto pattern_name = match_result->GetPatternGraph().GetName();
      EXPECT_EQ(pattern_name, "pattern");
      return true;
    }
    std::unique_ptr<Graph> Replacement(const unique_ptr<MatchResult> &match_result) override {
      auto replace_graph = EsGraphBuilder("pattern");
      auto data = replace_graph.CreateInput(0);
      std::vector<int64_t> x_reshape_const_data({-1, 1, 256});
      std::vector<int64_t> x_reshape_shape({3});
      auto shape_const = replace_graph.CreateConst(x_reshape_const_data, x_reshape_shape);
      auto reshape = Reshape(data, shape_const, 0, 0);
      auto graph = replace_graph.BuildAndReset({reshape});
      return replace_graph.BuildAndReset({reshape});
    }
  };

  auto target_compute_graph = gert::ShareGraph::LstmpGraph();
  auto target_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(target_compute_graph);
  TestPassForCaptureTensors test_pass_for_capture_tensors;
  CustomPassContext context;
  test_pass_for_capture_tensors.Run(target_graph, context);
}
}  // namespace fusion
}  // namespace ge