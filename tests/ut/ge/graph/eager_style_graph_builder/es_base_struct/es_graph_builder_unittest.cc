/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include <gtest/gtest.h>
#include "common/summary_checker.h"
#include "common/topo_checker.h"
#include "utils/graph_utils_ex.h"
#include "es_graph_builder.h"
#include "es_c_graph_builder.h"
#include "es_c_tensor_holder.h"
#include "esb_funcs.h"
#include "c_types.h"
using namespace ge::es;
class EsGraphBuilderLLT : public ::testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

TEST_F(EsGraphBuilderLLT, CreateInputs) {
  EsGraphBuilder builder("test_graph");
  auto t1 = builder.CreateInput(0, "input0", "Data");
  auto t2 = builder.CreateInput(1);
  auto t3 = builder.CreateInput(2, "input2");
  auto t4 = builder.CreateInput(3, "input3", ge::DT_INT32, ge::FORMAT_NCHW, {2, 2});
  EXPECT_NE(t1.GetCTensorHolder(), nullptr);
  EXPECT_NE(t2.GetCTensorHolder(), nullptr);
  EXPECT_NE(t3.GetCTensorHolder(), nullptr);
  EXPECT_NE(t4.GetCTensorHolder(), nullptr);
  ge::TensorDesc td1;
  t1.GetProducer()->GetOutputDesc(0, td1);
  EXPECT_EQ(td1.GetDataType(), ge::DT_FLOAT);
  EXPECT_EQ(td1.GetFormat(), ge::FORMAT_ND);
  EXPECT_EQ(td1.GetOriginFormat(), ge::FORMAT_ND);
  EXPECT_EQ(td1.GetShape().GetDims(), std::vector<int64_t>());
  EXPECT_EQ(td1.GetOriginShape().GetDims(), std::vector<int64_t>());

  ge::TensorDesc td4;
  t4.GetProducer()->GetOutputDesc(0, td4);
  EXPECT_EQ(td4.GetDataType(), ge::DT_INT32);
  EXPECT_EQ(td4.GetFormat(), ge::FORMAT_NCHW);
  EXPECT_EQ(td4.GetOriginFormat(), ge::FORMAT_NCHW);
  EXPECT_EQ(td4.GetShape().GetDims(), std::vector<int64_t>({2, 2}));
  EXPECT_EQ(td4.GetOriginShape().GetDims(), std::vector<int64_t>({2, 2}));
}

TEST_F(EsGraphBuilderLLT, CreateScalarAndVector) {
  EsGraphBuilder builder("test_graph");
  auto s1 = builder.CreateScalar(int64_t(42));
  auto s2 = builder.CreateScalar(int32_t(7));
  auto s3 = builder.CreateScalar(float(3.14f));
  auto s4 = builder.CreateScalar(uint32_t(8));
  std::vector<int64_t> vec = {1, 2, 3};
  auto v1 = builder.CreateVector(vec);
  EXPECT_NE(s1.GetCTensorHolder(), nullptr);
  EXPECT_NE(s2.GetCTensorHolder(), nullptr);
  EXPECT_NE(s3.GetCTensorHolder(), nullptr);
  EXPECT_NE(s4.GetCTensorHolder(), nullptr);
  EXPECT_NE(v1.GetCTensorHolder(), nullptr);
}

TEST_F(EsGraphBuilderLLT, CreateScalarValue) {
  EsGraphBuilder builder("test_graph");
  auto s1 = builder.CreateScalar(int64_t(42));
  EXPECT_NE(s1.GetCTensorHolder(), nullptr);
  auto graph = builder.Build();
  EXPECT_NE(graph, nullptr);
  auto compute_graph = ge::GraphUtilsEx::GetComputeGraph(*graph);
  EXPECT_NE(compute_graph, nullptr);
  auto node = compute_graph->FindNode("Const_0");
  EXPECT_NE(node, nullptr) << "Node 'Constd_0' not found in graph";

  ge::AnyValue av;
  auto op_desc = node->GetOpDesc();
  auto status = op_desc->GetAttr("value", av);
  EXPECT_EQ(status, ge::GRAPH_SUCCESS) << "Failed to get 'value' attr from node: " << node->GetName();
  EXPECT_FALSE(av.IsEmpty());
  auto tensor_attr = av.Get<ge::GeTensor>();
  EXPECT_TRUE(tensor_attr != nullptr);
  EXPECT_EQ(tensor_attr->GetTensorDesc().GetDataType(), ge::DT_INT64);
  EXPECT_EQ(tensor_attr->GetData().GetSize(), 8U);
  EXPECT_EQ(*(reinterpret_cast<const int64_t *>(tensor_attr->GetData().data())), 42);
}

TEST_F(EsGraphBuilderLLT, CreateVariable) {
  EsGraphBuilder builder("test_graph");
  auto v1 = builder.CreateVariable(0, "var0");
  EXPECT_TRUE(v1.GetProducer()->HasAttr("index"));
  EXPECT_FALSE(v1.GetProducer()->HasAttr("value"));
  EXPECT_FALSE(v1.GetProducer()->HasAttr("container"));
  EXPECT_FALSE(v1.GetProducer()->HasAttr("shared_name"));
  EXPECT_NE(v1.GetCTensorHolder(), nullptr);
}

TEST_F(EsGraphBuilderLLT, SetOutputAndBuild) {
  EsGraphBuilder builder("test_graph");
  auto t1 = builder.CreateInput(0, "input0", "Data");
  auto t2 = builder.CreateScalar(int64_t(10));
  builder.SetOutput(t1, 0);
  builder.SetOutput(t2, 1);
  auto graph = builder.Build();
  EXPECT_NE(graph, nullptr);
  auto compute_graph = ge::GraphUtilsEx::GetComputeGraph(*graph);
  EXPECT_NE(compute_graph, nullptr);
  gert::SummaryChecker checker(compute_graph);
  const std::map<std::string, size_t> &node_types_to_count = {{"Data", 1}, {"Const", 1}, {"NetOutput", 1}};
  checker.StrictDirectNodeTypes(node_types_to_count);
  STRICT_DIRECT_NODE_TYPES(compute_graph, node_types_to_count);
  for (const auto &node : compute_graph->GetDirectNode()) {
    if (node->GetType() == "NetOutput") {
      EXPECT_EQ(gert::NodeTopoChecker(node).StrictConnectFrom({{"Data"}, {"Const"}}), "success");
    }
  }
}

TEST_F(EsGraphBuilderLLT, BuildWithOutputsVector) {
  EsGraphBuilder builder("test_graph");
  auto t1 = builder.CreateInput(0, "input0", "Data");
  auto t2 = builder.CreateScalar(int64_t(10));
  std::vector<EsTensorHolder> outputs = {t1, t2};
  auto graph = builder.Build(outputs);
  EXPECT_NE(graph, nullptr);
}

TEST_F(EsGraphBuilderLLT, GetEsbGraph) {
  EsGraphBuilder builder("test_graph");
  EXPECT_NE(builder.GetCGraphBuilder(), nullptr);
}

TEST_F(EsGraphBuilderLLT, TensorsToEsCTensorHolders) {
  EsGraphBuilder builder("test_graph");
  auto t1 = builder.CreateScalar(int32_t(5));
  auto t2 = builder.CreateScalar(int64_t(6));
  std::vector<EsTensorHolder> tensors = {t1, t2};
  auto esb_tensors = ge::es::TensorsToEsCTensorHolders(tensors);
  EXPECT_EQ(esb_tensors.size(), 2);
  EXPECT_NE(esb_tensors[0], nullptr);
  EXPECT_NE(esb_tensors[1], nullptr);
}

// 异常用例1：测试Graph Input Indexes不连续的情况
TEST_F(EsGraphBuilderLLT, IsGraphValid_DiscontinuousInputIndexes) {
  EsGraphBuilder builder("test_graph");

  // 创建正常的输入0
  auto input0 = builder.CreateInput(0, "input0", "Data");
  EXPECT_NE(input0.GetCTensorHolder(), nullptr);

  auto input2 = builder.CreateInput(2, "input2", "Data");
  EXPECT_NE(input2.GetCTensorHolder(), nullptr);

  // 现在graph_input_indexes_包含{0, 2}，这是不连续的
  // 当调用BuildComputeGraph()时，内部会调用IsGraphValid()进行验证
  // 由于输入索引不连续，IsGraphValid应该返回false，导致构建失败

  auto compute_graph = builder.Build();
}

// 异常用例2：测试Output Indexes不连续的情况
TEST_F(EsGraphBuilderLLT, IsGraphValid_DiscontinuousOutputIndexes) {
  EsGraphBuilder builder("test_graph");

  // 创建两个输入
  auto input0 = builder.CreateInput(0, "input0", "Data");
  auto input1 = builder.CreateInput(1, "input1", "Data");
  EXPECT_NE(input0.GetCTensorHolder(), nullptr);
  EXPECT_NE(input1.GetCTensorHolder(), nullptr);

  // 设置输出索引0和2，跳过索引1，创建不连续的输出索引
  builder.SetOutput(input0, 0);
  builder.SetOutput(input1, 2);  // 直接设置索引2，跳过索引1

  // 当调用BuildComputeGraph()时，内部会调用IsGraphValid()进行验证
  // 由于输出索引不连续{0, 2}，IsGraphValid应该返回false，导致构建失败
  auto graph = builder.Build();
  EXPECT_TRUE(graph == nullptr);
}

// 测试EsCreateGraph和EsDestroyGraph函数
TEST_F(EsGraphBuilderLLT, EsCreateAndDestroyGraph) {
  // 测试使用默认名称创建图
  auto *graph1 = EsCreateGraphBuilder(nullptr);
  EXPECT_NE(graph1, nullptr);
  EXPECT_STREQ(graph1->GetGraph()->GetName().c_str(), "graph");
  EsDestroyGraphBuilder(graph1);

  // 测试使用自定义名称创建图
  auto *graph2 = EsCreateGraphBuilder("custom_graph");
  EXPECT_NE(graph2, nullptr);
  EXPECT_STREQ(graph2->GetGraph()->GetName().c_str(), "custom_graph");
  EsDestroyGraphBuilder(graph2);
}

// 测试EsCreateGraphInputWithDetails和EsCreateGraphInput函数
TEST_F(EsGraphBuilderLLT, EsCreateGraphInputFunctions) {
  auto *graph = EsCreateGraphBuilder("test_graph");
  ASSERT_NE(graph, nullptr);

  // 测试EsCreateGraphInputWithDetails
  auto *input1 = EsCreateGraphInputWithDetails(graph, 0, "input0", "Data", C_DT_BF16, C_FORMAT_C1HWC0, nullptr, 0);
  EXPECT_NE(input1, nullptr);

  // 测试EsCreateGraphInput（使用默认参数）
  auto *input2 = EsCreateGraphInput(graph, 1);
  EXPECT_NE(input2, nullptr);

  EsDestroyGraphBuilder(graph);
}

// EsGetProducer
TEST_F(EsGraphBuilderLLT, EsGetProducer) {
  auto *graph = EsCreateGraphBuilder("test_graph");
  ASSERT_NE(graph, nullptr);

  // 创建tensor
  auto *tensor = EsCreateGraphInput(graph, 0);
  EXPECT_NE(tensor, nullptr);

  // 获取tensor所属的图构建器
  auto *builder = EsGetOwnerBuilder(tensor);
  EXPECT_NE(builder, nullptr);

  // 获取tensor所属的节点
  auto *producer = EsGetProducer(tensor);
  EXPECT_NE(producer, nullptr);
  ge::AscendString type;
  static_cast<ge::GNode *>(producer)->GetType(type);
  EXPECT_EQ(type, "Data");
  EsDestroyGraphBuilder(graph);
}

// 测试EsCreateVector和EsCreateScalar系列函数
TEST_F(EsGraphBuilderLLT, EsCreateVectorAndScalarFunctions) {
  auto *graph = EsCreateGraphBuilder("test_graph");
  ASSERT_NE(graph, nullptr);

  // 测试EsCreateVectorInt64
  int64_t vec_data[] = {1, 2, 3, 4};
  auto *vector = EsCreateVectorInt64(graph, vec_data, 4);
  EXPECT_NE(vector, nullptr);

  // 测试EsCreateScalarInt64
  auto *scalar64 = EsCreateScalarInt64(graph, 42);
  EXPECT_NE(scalar64, nullptr);

  // 测试EsCreateScalarInt32
  auto *scalar32 = EsCreateScalarInt32(graph, 100);
  EXPECT_NE(scalar32, nullptr);

  // EsCreateScalarUInt32
  auto *scalaru32 = EsCreateScalarUInt32(graph, 100);
  EXPECT_NE(scalaru32, nullptr);

  // 测试EsCreateScalarFloat
  auto *scalarf = EsCreateScalarFloat(graph, 3.14f);
  EXPECT_NE(scalarf, nullptr);

  EsDestroyGraphBuilder(graph);
}

TEST_F(EsGraphBuilderLLT, EsSetInt64AttrForGraph) {
  EsGraphBuilder builder("test_graph");
  EXPECT_EQ(builder.SetAttr("int64_attr", static_cast<int64_t>(10)), ge::SUCCESS);
  auto graph = builder.Build();
  EXPECT_NE(graph, nullptr);
  ge::AnyValue av;
  EXPECT_EQ(ge::GraphUtilsEx::GetComputeGraph(*graph)->GetAttr("int64_attr", av), ge::GRAPH_SUCCESS);
  int64_t t{-1};
  av.GetValue(t);
  EXPECT_EQ(t, 10);
  EXPECT_NE(builder.SetAttr("int64_attr2", static_cast<int64_t>(10)), ge::SUCCESS);
}

TEST_F(EsGraphBuilderLLT, EsSetStringAndBoolAttrForGraph) {
  EsGraphBuilder builder("test_graph");

  EXPECT_EQ(builder.SetAttr("str_attr", "hello"), ge::SUCCESS);
  EXPECT_EQ(builder.SetAttr("bool_attr", true), ge::SUCCESS);

  auto graph = builder.Build();
  EXPECT_NE(graph, nullptr);

  ge::AnyValue av_str;
  EXPECT_EQ(ge::GraphUtilsEx::GetComputeGraph(*graph)->GetAttr("str_attr", av_str), ge::GRAPH_SUCCESS);
  std::string str_val;
  av_str.GetValue(str_val);
  EXPECT_EQ(str_val, "hello");

  ge::AnyValue av_bool;
  EXPECT_EQ(ge::GraphUtilsEx::GetComputeGraph(*graph)->GetAttr("bool_attr", av_bool), ge::GRAPH_SUCCESS);
  bool bool_val = false;
  av_bool.GetValue(bool_val);
  EXPECT_EQ(bool_val, true);

  EXPECT_NE(builder.SetAttr("str_attr", "world"), ge::SUCCESS);
  EXPECT_NE(builder.SetAttr("bool_attr", false), ge::SUCCESS);
}
