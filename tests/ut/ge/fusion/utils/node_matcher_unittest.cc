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
#include "eager_style_graph_builder/all_ops_cpp.h"
#include "graph/debug/ge_attr_define.h"

#include "compiler/graph/fusion/node_matcher.h"
namespace ge {
namespace fusion {
class UtestConstNodeMatcher : public testing::Test {
 public:
  static void SetUpTestSuite() {
    graph_ = EsCreateGraph("target");

    int32_t int32_scaler_const_data = 2;
    case_2_tensor_["int32_scaler"] = EsCreateScalarInt32(graph_, int32_scaler_const_data);

    int64_t int64_scaler_const_data = 2;
    case_2_tensor_["int64_scaler"] = EsCreateScalarInt64(graph_, int64_scaler_const_data);

    float float_scaler_const_data = 2;
    case_2_tensor_["float_scaler"] = EsCreateScalarFloat(graph_, float_scaler_const_data);

    double double_scaler_const_data = 2.0;
    case_2_tensor_["double_scaler"] = EsCreateScalarDouble(graph_, double_scaler_const_data);

    std::vector<int32_t> int32_tensor_const_data(6, 2);
    std::vector<int64_t> int32_tensor_const_shape = {2, 3};
    case_2_tensor_["int32_tensor"] = EsCreateConstInt32(
        graph_, int32_tensor_const_data.data(), int32_tensor_const_shape.data(), int32_tensor_const_shape.size());

    std::vector<int64_t> int64_tensor_const_data(6, 2);
    std::vector<int64_t> int64_tensor_const_shape = {2, 3};
    case_2_tensor_["int64_tensor"] = EsCreateConstInt64(
        graph_, int64_tensor_const_data.data(), int64_tensor_const_shape.data(), int64_tensor_const_shape.size());

    std::vector<float> float_tensor_const_data(6, 2);
    std::vector<int64_t> float_tensor_const_shape = {2, 3};
    case_2_tensor_["float_tensor"] = EsCreateConstFloat(
        graph_, float_tensor_const_data.data(), float_tensor_const_shape.data(), float_tensor_const_shape.size());

    std::vector<uint32_t> uint32_tensor_const_data(6, 2);
    std::vector<int64_t> uint32_tensor_const_shape = {2, 3};
    case_2_tensor_["uint32_tensor"] = EsCreateConstUInt32(
        graph_, uint32_tensor_const_data.data(), uint32_tensor_const_shape.data(), uint32_tensor_const_shape.size());
  }
  static void TearDownTestSuite() {}

  NodePtr GetTargetNode(const std::string &case_name) {
    const auto esb_tensor = case_2_tensor_[case_name];
    if (esb_tensor != nullptr) {
      return esb_tensor->GetProducer();
    }
    return nullptr;
  }

 private:
  static EsbGraph *graph_;
  static std::unordered_map<std::string, EsbTensor *> case_2_tensor_;
};
EsbGraph *UtestConstNodeMatcher::graph_;
std::unordered_map<std::string, EsbTensor *> UtestConstNodeMatcher::case_2_tensor_;
TEST_F(UtestConstNodeMatcher, WithoutValue_Match) {}

TEST_F(UtestConstNodeMatcher, WithoutValue_Miss) {}

TEST_F(UtestConstNodeMatcher, WithInt32Value_Scaler_Match) {
  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();

  auto int32_scaler_const = EsCreateScalarInt32(pattern_graph_ptr, 2);
  ConstantWithValueMatcher matcher;
  const auto target_node = GetTargetNode("int32_scaler");
  EXPECT_TRUE(target_node != nullptr);
  EXPECT_TRUE(matcher.IsMatch(int32_scaler_const->GetProducer(), target_node));
}

TEST_F(UtestConstNodeMatcher, WithInt32Value_Scaler_DataTypeMiss) {
  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();
  auto int64_scaler_const = EsCreateScalarInt64(pattern_graph_ptr, 2);
  ConstantWithValueMatcher matcher;
  const auto target_node = GetTargetNode("int32_scaler");
  EXPECT_FALSE(matcher.IsMatch(int64_scaler_const->GetProducer(), target_node));
}

TEST_F(UtestConstNodeMatcher, WithInt32Value_Scaler_ValueMiss) {
  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();

  auto int32_scaler_const = EsCreateScalarInt32(pattern_graph_ptr, 3);
  ConstantWithValueMatcher matcher;
  const auto target_node = GetTargetNode("int32_scaler");
  EXPECT_FALSE(matcher.IsMatch(int32_scaler_const->GetProducer(), target_node));
}

TEST_F(UtestConstNodeMatcher, WithInt32Value_Tensor_Match) {
  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();

  std::vector<int32_t> int32_tensor_const_data(6, 2);
  std::vector<int64_t> int32_tensor_const_shape = {2, 3};
  auto int32_const = EsCreateConstInt32(pattern_graph_ptr, int32_tensor_const_data.data(),
                                        int32_tensor_const_shape.data(), int32_tensor_const_shape.size());
  ConstantWithValueMatcher matcher;
  const auto target_node = GetTargetNode("int32_tensor");
  EXPECT_TRUE(matcher.IsMatch(int32_const->GetProducer(), target_node));
}

TEST_F(UtestConstNodeMatcher, WithInt32Value_Tensor_ValueMiss) {
  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();

  std::vector<int32_t> int32_tensor_const_data(6, 5);
  std::vector<int64_t> int32_tensor_const_shape = {2, 3};
  auto int32_const = EsCreateConstInt32(pattern_graph_ptr, int32_tensor_const_data.data(),
                                        int32_tensor_const_shape.data(), int32_tensor_const_shape.size());
  ;
  ConstantWithValueMatcher matcher;
  const auto target_node = GetTargetNode("int32_tensor");
  EXPECT_FALSE(matcher.IsMatch(int32_const->GetProducer(), target_node));
}

TEST_F(UtestConstNodeMatcher, WithInt64Value_Scaler_Match) {
  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();

  auto int64_scaler_const = EsCreateScalarInt64(pattern_graph_ptr, 2);
  ConstantWithValueMatcher matcher;
  const auto target_node = GetTargetNode("int64_scaler");
  EXPECT_TRUE(target_node != nullptr);
  EXPECT_TRUE(matcher.IsMatch(int64_scaler_const->GetProducer(), target_node));
}

TEST_F(UtestConstNodeMatcher, WithInt64Value_Scaler_ValueMiss) {
  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();

  auto int64_scaler_const = EsCreateScalarInt64(pattern_graph_ptr, 88);
  ConstantWithValueMatcher matcher;
  const auto target_node = GetTargetNode("int64_scaler");
  EXPECT_TRUE(target_node != nullptr);
  EXPECT_FALSE(matcher.IsMatch(int64_scaler_const->GetProducer(), target_node));
}

TEST_F(UtestConstNodeMatcher, WithInt64Value_Tensor_Match) {
  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();

  std::vector<int64_t> int64_tensor_const_data(6, 2);
  std::vector<int64_t> int64_tensor_const_shape = {2, 3};
  auto int64_const = EsCreateConstInt64(pattern_graph_ptr, int64_tensor_const_data.data(),
                                        int64_tensor_const_shape.data(), int64_tensor_const_shape.size());
  ConstantWithValueMatcher matcher;
  const auto target_node = GetTargetNode("int64_tensor");
  EXPECT_TRUE(target_node != nullptr);
  EXPECT_TRUE(matcher.IsMatch(int64_const->GetProducer(), target_node));
}

TEST_F(UtestConstNodeMatcher, WithFloatValue_Scaler_Match) {
  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();

  auto float_scaler_const = EsCreateScalarFloat(pattern_graph_ptr, 2);
  ConstantWithValueMatcher matcher;
  const auto target_node = GetTargetNode("float_scaler");
  EXPECT_TRUE(target_node != nullptr);
  EXPECT_TRUE(matcher.IsMatch(float_scaler_const->GetProducer(), target_node));
}

TEST_F(UtestConstNodeMatcher, WithFloatValue_Tensor_Match) {
  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();

  std::vector<float> float_tensor_const_data(6, 2);
  std::vector<int64_t> float_tensor_const_shape = {2, 3};
  auto float_const = EsCreateConstFloat(pattern_graph_ptr, float_tensor_const_data.data(),
                                        float_tensor_const_shape.data(), float_tensor_const_shape.size());
  ConstantWithValueMatcher matcher;
  const auto target_node = GetTargetNode("float_tensor");
  EXPECT_TRUE(target_node != nullptr);
  EXPECT_TRUE(matcher.IsMatch(float_const->GetProducer(), target_node));
}

TEST_F(UtestConstNodeMatcher, WithFloatValue_Tensor_Miss) {
  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();

  std::vector<float> float_tensor_const_data(6, 4);
  std::vector<int64_t> float_tensor_const_shape = {2, 3};
  auto float_const = EsCreateConstFloat(pattern_graph_ptr, float_tensor_const_data.data(),
                                        float_tensor_const_shape.data(), float_tensor_const_shape.size());
  ConstantWithValueMatcher matcher;
  const auto target_node = GetTargetNode("float_tensor");
  EXPECT_TRUE(target_node != nullptr);
  EXPECT_FALSE(matcher.IsMatch(float_const->GetProducer(), target_node));
}

TEST_F(UtestConstNodeMatcher, WithUint32Value_Tensor_Match) {
  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();

  std::vector<uint32_t> uint32_tensor_const_data(6, 2);
  std::vector<int64_t> uint32_tensor_const_shape = {2, 3};
  auto uint32_const = EsCreateConstUInt32(pattern_graph_ptr, uint32_tensor_const_data.data(),
                                          uint32_tensor_const_shape.data(), uint32_tensor_const_shape.size());
  ConstantWithValueMatcher matcher;
  const auto target_node = GetTargetNode("uint32_tensor");
  EXPECT_TRUE(target_node != nullptr);
  EXPECT_TRUE(matcher.IsMatch(uint32_const->GetProducer(), target_node));
}

TEST_F(UtestConstNodeMatcher, WithDouble_Scaler_Match) {
  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();

  auto double_scaler_const = EsCreateScalarDouble(pattern_graph_ptr, 2.0);
  ConstantWithValueMatcher matcher;
  const auto target_node = GetTargetNode("double_scaler");
  EXPECT_TRUE(target_node != nullptr);
  EXPECT_TRUE(matcher.IsMatch(double_scaler_const->GetProducer(), target_node));
}

TEST_F(UtestConstNodeMatcher, UnsupportDataType_Scaler_Miss) {
  auto pattern_graph_ = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph_.get();

  auto qint32_scaler_const = EsCreateScalarInt32(pattern_graph_ptr, 2);
  GeTensorPtr weight;
  AttrUtils::MutableTensor(qint32_scaler_const->GetProducer()->GetOpDesc(), ge::ATTR_NAME_WEIGHTS, weight);
  weight->MutableTensorDesc().SetDataType(DT_QINT32);

  auto qint32_scaler_const_target = EsCreateScalarInt32(pattern_graph_ptr, 2);
  GeTensorPtr weight_target;
  AttrUtils::MutableTensor(qint32_scaler_const_target->GetProducer()->GetOpDesc(), ge::ATTR_NAME_WEIGHTS, weight_target);
  weight_target->MutableTensorDesc().SetDataType(DT_QINT32);

  ConstantWithValueMatcher matcher;
  EXPECT_FALSE(matcher.IsMatch(qint32_scaler_const->GetProducer(), qint32_scaler_const_target->GetProducer()));
}

TEST_F(UtestConstNodeMatcher, TargetConst_NoWeight_Invalid_Miss) {
  auto pattern_graph_ = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph_.get();

  auto int32_scaler_const = EsCreateScalarInt32(pattern_graph_ptr, 2);
  auto int32_scaler_const_target = EsCreateScalarInt32(pattern_graph_ptr, 2);

  GeTensorPtr weight_backup;
  AttrUtils::MutableTensor(int32_scaler_const_target->GetProducer()->GetOpDesc(), ge::ATTR_NAME_WEIGHTS, weight_backup);


  AttrUtils::ClearAllAttrs(int32_scaler_const_target->GetProducer()->GetOpDesc());
  ConstantWithValueMatcher matcher;
  EXPECT_FALSE(matcher.IsMatch(int32_scaler_const->GetProducer(), int32_scaler_const_target->GetProducer()));
}

TEST_F(UtestConstNodeMatcher, PatternConst_NoWeight_Match) {
  auto pattern_graph_ = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph_.get();

  auto int32_scaler_const = EsCreateScalarInt32(pattern_graph_ptr, 2);
  auto int32_scaler_const_target = EsCreateScalarInt32(pattern_graph_ptr, 2);

  GeTensorPtr weight_backup;
  AttrUtils::MutableTensor(int32_scaler_const_target->GetProducer()->GetOpDesc(), ge::ATTR_NAME_WEIGHTS, weight_backup);


  ConstantWithValueMatcher matcher;
  AttrUtils::ClearAllAttrs(int32_scaler_const->GetProducer()->GetOpDesc());
  EXPECT_TRUE(matcher.IsMatch(int32_scaler_const->GetProducer(), int32_scaler_const_target->GetProducer()));
}

TEST_F(UtestConstNodeMatcher, ShapeNotEqual_Invalid_Miss) {
  auto pattern_graph_ = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph_.get();

  auto int32_scaler_const = EsCreateScalarInt32(pattern_graph_ptr, 2);
  auto int32_scaler_const_target = EsCreateScalarInt32(pattern_graph_ptr, 2);

  GeTensorPtr weight_backup;
  AttrUtils::MutableTensor(int32_scaler_const_target->GetProducer()->GetOpDesc(), ge::ATTR_NAME_WEIGHTS, weight_backup);
  weight_backup->MutableTensorDesc().SetShape(GeShape({2,3}));

  ConstantWithValueMatcher matcher;
  EXPECT_FALSE(matcher.IsMatch(int32_scaler_const->GetProducer(), int32_scaler_const_target->GetProducer()));
}

TEST_F(UtestConstNodeMatcher, DataSizeNotEqual_Invalid_Miss) {
  auto pattern_graph_ = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph_.get();

  auto int32_scaler_const = EsCreateScalarInt32(pattern_graph_ptr, 2);
  auto int32_scaler_const_target = EsCreateScalarInt32(pattern_graph_ptr, 2);

  GeTensorPtr weight_backup;
  AttrUtils::MutableTensor(int32_scaler_const_target->GetProducer()->GetOpDesc(), ge::ATTR_NAME_WEIGHTS, weight_backup);
  std::vector<int32_t> tmp_weight = {2, 3};
  weight_backup->MutableData().SetData(reinterpret_cast<const uint8_t *const>(tmp_weight.data()), 8);

  ConstantWithValueMatcher matcher;
  EXPECT_FALSE(matcher.IsMatch(int32_scaler_const->GetProducer(), int32_scaler_const_target->GetProducer()));
}
/**
 * 当前target节点为data,其真实引用节点非const，因此类型匹配失败
 */
TEST_F(UtestConstNodeMatcher, WithValue_CrossSubgraph_NodeTypeMiss) {
  auto target_main_graph = gert::ShareGraph::IfGraph();
  auto target_graph = target_main_graph->GetSubgraph("then");
  auto target_node = target_graph->FindNode("data");
  EXPECT_STREQ(target_node->GetTypePtr(), "Data");

  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();

  auto int32_scaler_const = EsCreateScalarInt32(pattern_graph_ptr, 2);
  ConstantWithValueMatcher matcher;
  EXPECT_FALSE(matcher.IsMatch(int32_scaler_const->GetProducer(), target_node));
}
/**
 * 在子图中匹配data节点，其在根图上对应为scaler的constant,且value为0
 */
TEST_F(UtestConstNodeMatcher, WithValue_Scaler_CrossSubgraph_Match) {
  auto target_main_graph = gert::ShareGraph::IfGraphWithConstInput();
  auto target_graph = target_main_graph->GetSubgraph("then");
  auto target_node = target_graph->FindNode("data");
  EXPECT_STREQ(target_node->GetTypePtr(), "Data");

  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();

  auto int32_scaler_const = EsCreateScalarInt32(pattern_graph_ptr, 0);
  ConstantWithValueMatcher matcher;
  EXPECT_TRUE(matcher.IsMatch(int32_scaler_const->GetProducer(), target_node));
}

class UtestDataNodeMatcher : public testing::Test {
 public:
  static void SetUpTestSuite() {
    graph_ = EsCreateGraph("target");

    int32_t int32_scaler_const_data = 2;
    node_2_tensor_["const"] = EsCreateScalarInt32(graph_, int32_scaler_const_data);
    node_2_tensor_["input"] = EsCreateGraphInput(graph_, 0);
    node_2_tensor_["add"] = EsAdd(node_2_tensor_["input"], node_2_tensor_["const"]);
  }
  static void TearDownTestSuite() {}

  NodePtr GetTargetNode(const std::string &case_name) {
    const auto esb_tensor = node_2_tensor_[case_name];
    if (esb_tensor != nullptr) {
      return esb_tensor->GetProducer();
    }
    return nullptr;
  }

 private:
  static EsbGraph *graph_;
  static std::unordered_map<std::string, EsbTensor *> node_2_tensor_;
};
EsbGraph *UtestDataNodeMatcher::graph_;
std::unordered_map<std::string, EsbTensor *> UtestDataNodeMatcher::node_2_tensor_;

TEST_F(UtestDataNodeMatcher, NormalNode_Match) {
  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();
  auto input_tensor = EsCreateGraphInput(pattern_graph_ptr, 0);

  auto target_node = GetTargetNode("add");
  DataMatcher matcher;
  EXPECT_TRUE(matcher.IsMatch(input_tensor->GetProducer(), target_node));
}

TEST_F(UtestDataNodeMatcher, Constant_Match) {
  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();
  auto input_tensor = EsCreateGraphInput(pattern_graph_ptr, 0);

  auto target_node = GetTargetNode("const");
  DataMatcher matcher;
  EXPECT_TRUE(matcher.IsMatch(input_tensor->GetProducer(), target_node));
}

class UtestNormalNodeMatcher : public testing::Test {
 public:
  static void SetUpTestSuite() {
    graph_ = EsCreateGraph("target");

    int32_t int32_scaler_const_data = 2;
    node_2_tensor_["const"] = EsCreateScalarInt32(graph_, int32_scaler_const_data);
    node_2_tensor_["input"] = EsCreateGraphInput(graph_, 0);
    node_2_tensor_["add"] = EsAdd(node_2_tensor_["input"], node_2_tensor_["const"]);
  }
  static void TearDownTestSuite() {}

  NodePtr GetTargetNode(const std::string &case_name) {
    const auto esb_tensor = node_2_tensor_[case_name];
    if (esb_tensor != nullptr) {
      return esb_tensor->GetProducer();
    }
    return nullptr;
  }

 private:
  static EsbGraph *graph_;
  static std::unordered_map<std::string, EsbTensor *> node_2_tensor_;
};
EsbGraph *UtestNormalNodeMatcher::graph_;
std::unordered_map<std::string, EsbTensor *> UtestNormalNodeMatcher::node_2_tensor_;

TEST_F(UtestNormalNodeMatcher, NormalNode_Match) {
  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();
  auto input_tensor = EsCreateGraphInput(pattern_graph_ptr, 0);
  auto input_tensor1 = EsCreateGraphInput(pattern_graph_ptr, 1);
  auto add_tensor = EsAdd(input_tensor, input_tensor1);

  auto target_node = GetTargetNode("add");
  NormalNodeMatcher matcher;
  EXPECT_TRUE(matcher.IsMatch(add_tensor->GetProducer(), target_node));
}

TEST_F(UtestNormalNodeMatcher, NormalNode_Miss) {
  auto pattern_graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("pattern"), EsDestroyGraph);
  auto pattern_graph_ptr = pattern_graph.get();
  auto input_tensor = EsCreateGraphInput(pattern_graph_ptr, 0);
  auto input_tensor1 = EsCreateGraphInput(pattern_graph_ptr, 1);
  auto add_tensor = EsAdd(input_tensor, input_tensor1);

  auto target_node = GetTargetNode("const");
  NormalNodeMatcher matcher;
  EXPECT_FALSE(matcher.IsMatch(add_tensor->GetProducer(), target_node));
}
} // namespace fusion
} // namespace ge