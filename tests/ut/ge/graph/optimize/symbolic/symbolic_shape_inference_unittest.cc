/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================
 */
#include <memory>
#include <gtest/gtest.h>
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/graph_utils.h"
#include "graph/debug/ge_util.h"
#include "common/plugin/ge_util.h"
#include "eager_style_graph_builder/esb_graph.h"
#include "eager_style_graph_builder/all_ops.h"
#include "eager_style_graph_builder/all_ops_cpp.h"
#include "compiler/graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_inference.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_utils.h"
#include "inc/framework/common/types.h"
#include "faker/space_registry_faker.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "graph/utils/tensor_adapter.h"
#include "symbolic_shape_test_utils.h"
#include "graph/operator_reg.h"
namespace ge {
REG_OP(Pow)
    .INPUT(x1, "T1")
    .INPUT(x2, "T2")
    .OUTPUT(y, "T3")
    .DATATYPE(T1, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT, DT_INT32, DT_INT64, DT_INT8, DT_INT16,
                              DT_UINT8, DT_DOUBLE, DT_COMPLEX64, DT_COMPLEX128}))
    .DATATYPE(T2, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT, DT_INT32, DT_INT64, DT_INT8, DT_INT16,
                              DT_UINT8, DT_DOUBLE, DT_COMPLEX64, DT_COMPLEX128}))
    .DATATYPE(T3, Promote({"T1", "T2"}))
    .OP_END_FACTORY_REG(Pow)
REG_OP(Neg)
    .INPUT(x, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT, DT_DOUBLE,
                          DT_INT8, DT_INT32, DT_INT64, DT_COMPLEX64, DT_COMPLEX128}))
    .OUTPUT(y, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT, DT_DOUBLE,
                           DT_INT8, DT_INT32, DT_INT64, DT_COMPLEX64, DT_COMPLEX128}))
    .OP_END_FACTORY_REG(Neg)
class SymbolicShapeInferenceUT : public testing::Test {
 public:
 protected:
  static void SetUpTestSuite() {
    SetUpInputsDataDependency();
  }
  void SetUp() override {
    gert::LoadDefaultSpaceRegistry();
    graph_ = EsCreateGraph("Hello");
  }
  void TearDown() override {
    gert::UnLoadDefaultSpaceRegistry();
    EsDestroyGraph(graph_);
    graph_ = nullptr;
  }
  EsbGraph *graph_{nullptr};
};

/**
 *      Data0     Data1
 *        |  \     /
 *        |   Add
 *        |   /
 *         Mul
 *          |
 *         Relu
 *          |
 *       NetOutput
 */

TEST_F(SymbolicShapeInferenceUT, InferShapeForSimpleGraph) {
  dlog_setlevel(0, 0, 0);
  auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data0", nullptr);
  auto data1 = EsCreateGraphInputWithDetails(graph_, 1, "data1", nullptr);
  ASSERT_EQ(EsSetSymbolShape(data0, std::vector<const char *>({"s2", "s1", "s0", "s0"}).data(), 4), 0);
  ASSERT_EQ(EsSetSymbolShape(data1, std::vector<const char *>({"s1", "1", "s0"}).data(), 3), 0);
  ASSERT_NE(data0, nullptr);
  ASSERT_NE(data1, nullptr);

  auto s0 = ge::Symbol("s0");
  auto s1 = ge::Symbol("s1");
  auto s2 = ge::Symbol("s2");
  auto one = ge::Symbol(1);

  auto add = EsAdd(data0, data1);
  auto mul = EsMul(data0, add);
  auto relu = EsRelu(mul);
  ASSERT_EQ(EsSetGraphOutput(relu, 0), 0);
  auto graph = std::unique_ptr<Graph>(static_cast<Graph *>(EsBuildGraph(graph_)));

  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);

  SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(cg), ge::SUCCESS);
  auto node = cg->FindNode("Relu_2");
  ASSERT_NE(node, nullptr);
  auto op_desc = node->GetOpDesc();
  ASSERT_NE(op_desc, nullptr);

  auto attr = op_desc->GetOutputDesc(0).GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr, nullptr);

  EXPECT_EQ(attr->symbolic_tensor.GetOriginSymbolShape(), gert::SymbolShape({s2, s1, s0, s0}));
  dlog_setlevel(0, 3, 0);
}

/**
 *      Data0     Const(scalar)
 *         \     /
 *        ReduceSum    Const(list_int)
 *              \       /
 *              ReduceMax
 *                  |
 *              NetOutput
 */

TEST_F(SymbolicShapeInferenceUT, InferShapeForGetConstInput) {
  auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data0", nullptr);
  auto const_scalar_int32 = EsCreateScalarInt32(graph_, 1);
  std::vector<int64_t> dims{0, 1, 2};
  int64_t dims_size = 3;
  auto const_int64_list = EsCreateConstInt64(graph_, dims.data(), &dims_size, 1);

  ASSERT_EQ(EsSetSymbolShape(data0, std::vector<const char *>({"s2", "s1", "s0", "s0"}).data(), 4), 0);
  ASSERT_NE(data0, nullptr);
  ASSERT_NE(const_scalar_int32, nullptr);

  auto s0 = ge::Symbol("s0");
  auto s1 = ge::Symbol("s1");
  auto s2 = ge::Symbol("s2");
  auto one = ge::Symbol(1);

  auto reduce_sum = EsReduceSum(data0, const_scalar_int32, true);
  reduce_sum->GetProducer()->GetOpDesc()->MutableInputDesc(1)->SetDataType(DT_INT32);

  auto reduce_max = EsReduceMax(reduce_sum, const_int64_list, true);
  reduce_max->GetProducer()->GetOpDesc()->MutableInputDesc(1)->SetDataType(DT_INT64);

  ASSERT_EQ(EsSetGraphOutput(reduce_max, 0), 0);
  auto graph = std::unique_ptr<Graph>(static_cast<Graph *>(EsBuildGraph(graph_)));

  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);

  SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(cg), ge::SUCCESS);
  auto sum_node = cg->FindFirstNodeMatchType("ReduceSum");
  ASSERT_NE(sum_node, nullptr);
  auto op_desc = sum_node->GetOpDesc();
  ASSERT_NE(op_desc, nullptr);

  auto attr = op_desc->GetOutputDesc(0).GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr, nullptr);

  EXPECT_EQ(attr->symbolic_tensor.GetOriginSymbolShape(), gert::SymbolShape({s2, one, s0, s0}));

  auto max_node = cg->FindFirstNodeMatchType("ReduceMax");
  ASSERT_NE(max_node, nullptr);
  op_desc = max_node->GetOpDesc();
  ASSERT_NE(op_desc, nullptr);

  attr = op_desc->GetOutputDesc(0).GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr, nullptr);

  EXPECT_EQ(attr->symbolic_tensor.GetOriginSymbolShape(), gert::SymbolShape({one, one, one, s0}));
}

ge::graphStatus InferShapeDoNothing(gert::InferShapeContext *context) {
  return ge::GRAPH_SUCCESS;
}
IMPL_OP(ReduceSum).InferShape(InferShapeDoNothing).InferOutDataTypeSameWithFirstInput();
IMPL_OP(Const).InferShape(InferShapeDoNothing).InferOutDataTypeSameWithFirstInput();
IMPL_OP(Sub).InferShape(InferShapeDoNothing).InferOutDataTypeSameWithFirstInput();
IMPL_OP(ReduceMax).InferShape(InferShapeDoNothing).InferOutDataTypeSameWithFirstInput();
IMPL_OP(Exp).InferShape(InferShapeDoNothing).InferOutDataTypeSameWithFirstInput();
IMPL_OP(Div).InferShape(InferShapeDoNothing).InferOutDataTypeSameWithFirstInput();
IMPL_OP(Cast).InferShape(InferShapeDoNothing).InferOutDataTypeSameWithFirstInput();
IMPL_OP(Data).InferShape(InferShapeDoNothing).InferOutDataTypeSameWithFirstInput();

/**
 *      Data0     Const(scalar)
 *         \     /
 *        ReduceSum    Const(list_int)
 *              \       /
 *              ReduceMax
 *                  |
 *              NetOutput
 */
TEST_F(SymbolicShapeInferenceUT, InferShapeForConst) {
  auto es_graph = std::unique_ptr<es::Graph>(new es::Graph("cpp_graph"));
  auto data0 = es_graph->CreateInput(0, "data0", nullptr);
  data0.SetSymbolShape({"s0", "s1", "s2", "s3"});
  auto const_scalar = es_graph->CreateScalar(1);
  auto const_list = es_graph->CreateVector({0, 1});
  auto reduce_sum = es::ReduceSum(data0, const_scalar, true);
  // 在infer symbol时，非decompose场景，图上节点的dtype在前面的infer shape流程处理过，ut时需要显示设置
  // decompose图中，infer symbol代码里面会调用infer dtype流程，因此要保证完成了decompose图中算子的infer dtype注册
  reduce_sum.GetEsbTensor()->GetProducer()->GetOpDesc()->MutableInputDesc(1)->SetDataType(DT_INT32);
  auto reduce_max = es::ReduceMax(reduce_sum, const_list, true);
  reduce_max.GetEsbTensor()->GetProducer()->GetOpDesc()->MutableInputDesc(1)->SetDataType(DT_INT64);
  ASSERT_EQ(es_graph->SetOutput(reduce_max, 0), 0);
  auto graph = es_graph->Build();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(cg), ge::SUCCESS);

  auto const0_node = cg->FindNode("Const0");
  ASSERT_NE(const0_node, nullptr);
  auto attr = const0_node->GetOpDescBarePtr()->GetOutputDescPtr(0)->GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr, nullptr);
  ASSERT_EQ(attr->symbolic_tensor.GetOriginSymbolShape().IsScalar(), true);

  auto const1_node = cg->FindNode("Const1");
  ASSERT_NE(const0_node, nullptr);
  attr = const1_node->GetOpDescBarePtr()->GetOutputDescPtr(0)->GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr, nullptr);
  ASSERT_EQ(attr->symbolic_tensor.GetOriginSymbolShape().GetDimNum(), 1);
  ASSERT_EQ(attr->symbolic_tensor.GetOriginSymbolShape().GetDim(0), ge::Symbol(2));
}

TEST_F(SymbolicShapeInferenceUT, InferShapeForVariable) {
  auto es_graph = std::unique_ptr<es::Graph>(new es::Graph("cpp_graph"));
  std::vector<int64_t> dims{4, 5, 6};
  auto var = ge::ComGraphMakeUnique<int64_t[]>(4 * 5 * 6);
  auto variable = es_graph->CreateVariable(0, var.get(), dims);
  auto relu = es::Relu(variable);
  ASSERT_EQ(es_graph->SetOutput(relu, 0), 0);
  auto graph = es_graph->Build();
  ASSERT_NE(variable.GetEsbTensor()->GetProducer()->GetOpDesc(), nullptr);
  ASSERT_NE(variable.GetEsbTensor()->GetProducer()->GetOpDesc()->MutableInputDesc(0), nullptr);
  // variable类节点存在输入的tensor_desc，但是输入上没有symbol_desc_attr
  //  variable.GetEsbTensor()->GetProducer()->GetOpDesc()->MutableInputDesc(0)->GetOrCreateAttrsGroup<SymbolicDescAttr>();

  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);
  SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(cg), ge::SUCCESS);
  auto var_node = cg->FindNode("Variable0");
  ASSERT_NE(var_node, nullptr);

  auto attr = var_node->GetOpDescBarePtr()->GetOutputDescPtr(0)->GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr, nullptr);
  std::cout << SymbolicInfoUtils::VectorExpressionToStr(attr->symbolic_tensor.GetOriginSymbolShape().GetDims())
            << std::endl;
  EXPECT_EQ(attr->symbolic_tensor.GetOriginSymbolShape(), gert::SymbolShape({Symbol(4), Symbol(5), Symbol(6)}));
}

/*
 * 如果未实现infer symbol shape，分两种情况：
 * 1. 输出为静态shape，则使用输出shape构造常量symbol继续推导
 * 2. 输出为动态shape，则报错
 * 后续该点需要废弃，当前属于静态shape网络的规避处理
 * */
namespace {
auto data = OP_CFG("Data")
                .TensorDesc(FORMAT_ND, DT_FLOAT, {1, 2, 3, 4})
                .InCnt(0)
                .OutCnt(1)
                .InNames({"x"})
                .OutNames({"y"})
                .Build("Data");
auto foo1 =
    OP_CFG("foo1").TensorDesc(FORMAT_ND, DT_FLOAT, {2, 2, 3, 4}).InCnt(1).OutCnt(1).OutNames({"y"}).Build("FOO1");
auto foo2 = OP_CFG("foo2")
                .TensorDesc(FORMAT_ND, DT_FLOAT, {-1, -1, 3, 4})
                .InCnt(1)
                .OutCnt(1)
                .InNames({"x"})
                .OutNames({"y"})
                .Build("FOO2");
}  // namespace

TEST_F(SymbolicShapeInferenceUT, InferShapeForNoInferFunc) {
  DEF_GRAPH(g1) {
    CHAIN(NODE(data)->EDGE(0, 0)->NODE(foo1));
    CHAIN(NODE(foo1)->EDGE(0, 0)->NODE(foo2)->EDGE(0, 0)->NODE("NetOutput", NETOUTPUT));
  };
  auto graph = ToComputeGraph(g1);
  auto data0 = graph->FindFirstNodeMatchType(ge::DATA);
  ASSERT_NE(data0, nullptr);
  gert::SymbolShape symbol_shape({
      Symbol("s0"),
      Symbol(1),
      Symbol("s1"),
      Symbol("s2"),
  });
  data0->GetOpDescBarePtr()
      ->MutableOutputDesc(0)
      ->GetOrCreateAttrsGroup<SymbolicDescAttr>()
      ->symbolic_tensor.SetSymbolShape(symbol_shape);
  SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(graph), ge::SUCCESS);

  auto foo1_node = graph->FindNode("FOO1");
  ASSERT_NE(foo1_node, nullptr);
  auto attr = foo1_node->GetOpDescBarePtr()->GetOutputDescPtr(0)->GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr, nullptr);
  EXPECT_EQ(attr->symbolic_tensor.GetOriginSymbolShape(),
            gert::SymbolShape({Symbol(2), Symbol(2), Symbol(3), Symbol(4)}));

  auto foo2_node = graph->FindNode("FOO2");
  ASSERT_NE(foo1_node, nullptr);
  attr = foo2_node->GetOpDescBarePtr()->GetOutputDescPtr(0)->GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_EQ(attr, nullptr);
}

namespace {
auto const11 = OP_CFG("Const").InCnt(0).OutCnt(1).OutNames({"y"}).Build("Const");
auto const22 = OP_CFG("Constant").InCnt(0).OutCnt(1).OutNames({"y"}).Build("Constant");

}  // namespace

// 如果不是按照IR注册的方式造的node，后续造context时拿不到IR属性
// infer symbol shape时，会尝试从IR中恢复IR属性，这对const\constant节点非常重要，此处添加ut校验
TEST_F(SymbolicShapeInferenceUT, InferShapeForConstantWithRecoverIrAttr) {
  DEF_GRAPH(g1) {
    CHAIN(NODE(const11)->EDGE(0, 0)->NODE(foo1))->EDGE(0, 0)->NODE("NetOutput", NETOUTPUT);
    CHAIN(NODE(const22)->EDGE(0, 0)->NODE(foo2))->EDGE(0, 1)->NODE("NetOutput", NETOUTPUT);
  };
  auto graph = ToComputeGraph(g1);
  auto const_node = graph->FindFirstNodeMatchType(ge::CONSTANT);
  GeShape shape({2, 2, 3, 4});
  GeTensorDesc desc(shape);
  desc.SetOriginShape(shape);
  GeTensor tensor(desc);
  float data_array[2 * 2 * 3 * 4] = {1.0f};
  tensor.SetData(reinterpret_cast<uint8_t *>(data_array), sizeof(float) * 48);
  AttrUtils::SetTensor(const_node->GetOpDesc(), "value", tensor);

  auto constant_node = graph->FindFirstNodeMatchType(ge::CONSTANTOP);
  AttrUtils::SetShareTensor(constant_node->GetOpDesc(), "value", tensor);

  SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(graph), ge::SUCCESS);

  auto const11_node = graph->FindNode("Const");
  ASSERT_NE(const11_node, nullptr);
  auto attr = const11_node->GetOpDescBarePtr()->GetOutputDescPtr(0)->GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr, nullptr);
  EXPECT_EQ(attr->symbolic_tensor.GetOriginSymbolShape(),
            gert::SymbolShape({Symbol(2), Symbol(2), Symbol(3), Symbol(4)}));

  auto const22_node = graph->FindNode("Constant");
  ASSERT_NE(const22_node, nullptr);
  attr = const22_node->GetOpDescBarePtr()->GetOutputDescPtr(0)->GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr, nullptr);
  EXPECT_EQ(attr->symbolic_tensor.GetOriginSymbolShape(),
            gert::SymbolShape({Symbol(2), Symbol(2), Symbol(3), Symbol(4)}));
}

/**
 *      Data0    Data1
 *        |    /   |
 *        |  /     |
 *       Pow     Tanh
 *        \       /
 *    SquaredDifference
 *           |
 *          Neg
 *           |
 *        NetOutput
 */
TEST_F(SymbolicShapeInferenceUT, InferShapeForDecomposedGraph) {
  auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data0", nullptr);
  auto data1 = EsCreateGraphInputWithDetails(graph_, 1, "data1", nullptr);
  ASSERT_EQ(EsSetSymbolShape(data0, std::vector<const char *>({"s2", "s1", "s0", "s0"}).data(), 4), 0);
  ASSERT_EQ(EsSetSymbolShape(data1, std::vector<const char *>({"s1", "1", "s0"}).data(), 3), 0);
  ASSERT_NE(data0, nullptr);
  ASSERT_NE(data1, nullptr);

  auto s0 = ge::Symbol("s0");
  auto s1 = ge::Symbol("s1");
  auto s2 = ge::Symbol("s2");
  auto one = ge::Symbol(1);

  auto pow = EsPow(data0, data1);
  auto tanh = EsTanh(data1);
  auto squaredD = EsSquaredDifference(pow, tanh);
  auto neg = EsNeg(squaredD);

  ASSERT_EQ(EsSetGraphOutput(neg, 0), 0);
  auto graph = std::unique_ptr<Graph>(static_cast<Graph *>(EsBuildGraph(graph_)));
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);

  SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(cg), ge::SUCCESS);
  auto node = cg->FindNode("Neg_3");
  ASSERT_NE(node, nullptr);
  auto op_desc = node->GetOpDesc();
  ASSERT_NE(op_desc, nullptr);

  auto attr = op_desc->GetOutputDesc(0).GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr, nullptr);

  EXPECT_EQ(attr->symbolic_tensor.GetOriginSymbolShape(), gert::SymbolShape({s2, s1, s0, s0}));
}

//
//                         ┌────────────┐
//                         │   const2   │ ────────────────────────────────────────────────────────────────────────┐
//                         └────────────┘                                                                         │
//                           │                                                                                    │
//                           │ (0,2)                                                                              │
//                           ∨                                                                                    │
//     ┌────────┐  (0,1)   ┌────────────┐  (0,0)   ┌────────────┐  (0,1)   ┌──────────┐  (0,0)   ┌─────────────┐  │
//     │ const1 │ ───────> │ gatherv2_1 │ ───────> │   pack1    │ ───────> │ reshape1 │ ───────> │ Node_Output │  │
//     └────────┘          └────────────┘          └────────────┘          └──────────┘          └─────────────┘  │
//       │                   ∧                       ∧                       ∧                                    │
//  ┌────┘                   │ (0,0)                 │                       │ (0,0)                              │
//  │                        │                       │                       │                                    │
//  │  ┌────────┐  (0,0)   ┌────────────┐            │                     ┌──────────┐                           │
//  │  │ data_1 │ ───────> │   shape1   │            │                     │  data_3  │                           │
//  │  └────────┘          └────────────┘            │                     └──────────┘                           │
//  │                                                │                                                            │
//  │                                                │ (0,1)                                                      │
//  │                                                │                                                            │
//  │  ┌────────┐  (0,0)   ┌────────────┐  (0,0)   ┌────────────┐  (0,2)                                          │
//  │  │ data_2 │ ───────> │   shape2   │ ───────> │ gatherv2_2 │ <───────────────────────────────────────────────┘
//  │  └────────┘          └────────────┘          └────────────┘
//  │   (0,1)                                        ∧
//  └────────────────────────────────────────────────┘
TEST_F(SymbolicShapeInferenceUT, simple_symbolic_kernel_compute) {
  auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data_0", nullptr);
  auto data1 = EsCreateGraphInputWithDetails(graph_, 1, "data_1", nullptr);
  auto data2 = EsCreateGraphInputWithDetails(graph_, 2, "data_2", nullptr);
  auto const1 = EsCreateScalarInt32(graph_, 0);

  ASSERT_EQ(EsSetSymbolShape(data0, std::vector<const char *>({"(s0 * s1)", "s2"}).data(), 2), 0);
  ASSERT_EQ(EsSetSymbolShape(data1, std::vector<const char *>({"(s3 * s4)", "s5"}).data(), 2), 0);
  ASSERT_EQ(EsSetSymbolShape(data1, std::vector<const char *>({"s0", "(s1 * s3 * s4)"}).data(), 2), 0);

  auto shape1 = EsShape(data0, 3);  // DT_INT32
  auto gather_1 = EsGatherV2(shape1, const1, const1, 0, false, false);

  auto shape2 = EsShape(data2, 3);  // DT_INT32
  auto gather_2 = EsGatherV2(shape2, const1, const1, 0, false, false);

  std::vector<EsbTensor *> esb;
  esb.push_back(gather_1);
  esb.push_back(gather_2);
  auto pack1 = EsPack(esb.data(), 2, 0, 2);

  auto reshape = EsReshape(data2, pack1, 0, -1);
  ASSERT_EQ(EsSetGraphOutput(reshape, 0), 0);
  auto graph = std::unique_ptr<Graph>(static_cast<Graph *>(EsBuildGraph(graph_)));

  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);

  // todo: 如果补充了gather、pack等的symbol kernel，继续完善该用例
}

//
// ┌────────┐  (0,0)   ┌──────────┐ (0,0)    ┌─────────────┐
// │ data_0 │ ───────> │ExpandDims│ ───────> │ Node_Output │
// └────────┘          └──────────┘          └─────────────┘
//                       ^
//                       |
// ┌────────┐  (0,1)     |
// │const_0 │ ———————————
// └────────┘
TEST_F(SymbolicShapeInferenceUT, test_expanddims_with_symbols_value) {
  const auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data_0", nullptr);
  ASSERT_EQ(EsSetSymbolShape(data0, std::vector<const char *>({"s0", "s1", "s2"}).data(), 3), 0);
  auto const0 = EsCreateScalarInt32(graph_, 1);
  ASSERT_NE(const0, nullptr);

  const auto expandDims = EsExpandDims(data0, const0);
  expandDims->GetProducer()->GetOpDesc()->MutableInputDesc(1)->SetDataType(DT_INT32);
  ASSERT_EQ(EsSetGraphOutput(expandDims, 0), 0);
  const auto graph = std::unique_ptr<Graph>(static_cast<Graph *>(EsBuildGraph(graph_)));
  const auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);

  const SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(cg), ge::SUCCESS);

  auto pad_node = cg->FindFirstNodeMatchType(EXPANDDIMS);
  ASSERT_NE(pad_node, nullptr);
  auto op_desc = pad_node->GetOpDesc();
  auto attr = op_desc->GetOutputDesc(0).GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr, nullptr);
  EXPECT_EQ(attr->symbolic_tensor.GetOriginSymbolShape(),
            gert::SymbolShape({Symbol("s0"), Symbol(1), Symbol("s1"), Symbol("s2")}));
}

//
// ┌────────┐  (0,0)   ┌──────────┐ (0,0)    ┌─────────────┐
// │ data_0 │ ───────> │ Pad      │ ───────> │ Node_Output │
// └────────┘          └──────────┘          └─────────────┘
//                       ^
//                       |
// ┌────────┐  (0,1)     |
// │const_0 │ ───────————
// └────────┘
TEST_F(SymbolicShapeInferenceUT, test_pad_with_symbols_value) {
  const auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data_0", nullptr);
  ASSERT_EQ(EsSetSymbolShape(data0, std::vector<const char *>({"s0", "s1", "s2"}).data(), 3), 0);

  std::vector<int32_t> const_data0 = {1, 2, 2, 1, 1, 1};
  std::vector<int64_t> const_dim = {3, 2};
  auto const0 = EsCreateConstInt32(graph_, const_data0.data(), const_dim.data(), const_dim.size());

  const auto pad = EsPad(data0, const0);

  ASSERT_EQ(EsSetGraphOutput(pad, 0), 0);
  const auto graph = std::unique_ptr<Graph>(static_cast<Graph *>(EsBuildGraph(graph_)));
  const auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);

  const SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(cg), ge::SUCCESS);

  auto pad_node = cg->FindFirstNodeMatchType(PAD);
  ASSERT_NE(pad_node, nullptr);
  auto op_desc = pad_node->GetOpDesc();
  auto attr = op_desc->GetOutputDesc(0).GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr, nullptr);
  EXPECT_EQ(attr->symbolic_tensor.GetOriginSymbolShape(),
            gert::SymbolShape({Symbol("s0") + Symbol(3), Symbol("s1") + Symbol(3), Symbol("s2") + Symbol(2)}));
}

//
// ┌────────┐  (0,0)   ┌──────────┐ (0,0)    ┌─────────────┐
// │ data_0 │ ───────> │ Pad      │ ───────> │ Node_Output │
// └────────┘          └──────────┘          └─────────────┘
//                       ^
//                       |
// ┌────────┐  (0,1)     |
// │const_0 │ ───────————
// └────────┘
TEST_F(SymbolicShapeInferenceUT, test_pad_with_symbols_value_but_error_shape) {
  const auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data_0", nullptr);
  ASSERT_EQ(EsSetSymbolShape(data0, std::vector<const char *>({"s0", "s1", "s2"}).data(), 3), 0);

  std::vector<int32_t> const_data0 = {1, 2, 2, 1, 1, 1};
  std::vector<int64_t> const_dim = {2, 3};  // error shape， paddings 的shape应该是{3, 2} 对应 {inputDimNum ,2}
  auto const0 = EsCreateConstInt32(graph_, const_data0.data(), const_dim.data(), const_dim.size());

  const auto pad = EsPad(data0, const0);

  ASSERT_EQ(EsSetGraphOutput(pad, 0), 0);
  const auto graph = std::unique_ptr<Graph>(static_cast<Graph *>(EsBuildGraph(graph_)));
  const auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);

  const SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(cg), ge::PARAM_INVALID);
}

TEST_F(SymbolicShapeInferenceUT, test_unsupport_subgraph) {
  const auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data_0", nullptr);
  ASSERT_EQ(EsSetSymbolShape(data0, std::vector<const char *>({"s0", "s1", "s2"}).data(), 3), 0);

  std::vector<int32_t> const_data0 = {1, 2, 2, 1, 1, 1};
  std::vector<int64_t> const_dim = {2, 3};  // error shape， paddings 的shape应该是{3, 2} 对应 {inputDimNum ,2}
  auto const0 = EsCreateConstInt32(graph_, const_data0.data(), const_dim.data(), const_dim.size());

  const auto pad = EsPad(data0, const0);

  ASSERT_EQ(EsSetGraphOutput(pad, 0), 0);
  const auto graph = std::unique_ptr<Graph>(static_cast<Graph *>(EsBuildGraph(graph_)));
  const auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);
  auto reshape_node = cg->FindFirstNodeMatchType(PAD);
  reshape_node->GetOpDesc()->AddSubgraphName("subgraph");
  const SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(cg), ge::SUCCESS);
}

TEST_F(SymbolicShapeInferenceUT, test_abnormal_reshape) {
  auto reshape = OP_CFG(RESHAPE).InCnt(1).OutCnt(1).OutNames({"y"}).Build("reshape1");
  GeTensorDesc in_desc(GeShape({1, 2, 3, 4}), FORMAT_ND, DT_FLOAT);
  GeTensorDesc out_desc(GeShape({1, 2, 3, 4}), FORMAT_ND, DT_FLOAT);

  DEF_GRAPH(g1) {
    CHAIN(NODE(data)->EDGE(0, 0)->NODE(reshape));
    CHAIN(NODE(reshape)->NODE("NetOutput", NETOUTPUT));
    CHAIN(NODE(data)->EDGE(0, 0)->NODE(reshape)->EDGE(0, 0)->NODE("NetOutput", NETOUTPUT));
  };
  auto graph = ToComputeGraph(g1);
  auto reshape_node = graph->FindFirstNodeMatchType(RESHAPE);
  ASSERT_NE(reshape_node, nullptr);
  reshape_node->GetOpDesc()->MutableInputDesc(0)->SetShape(GeShape({1, 2, 3, 4}));
  reshape_node->GetOpDesc()->MutableInputDesc(0)->SetOriginShape(GeShape({1, 2, 3, 4}));
  reshape_node->GetOpDesc()->MutableOutputDesc(0)->SetShape(GeShape({1, 24}));
  reshape_node->GetOpDesc()->MutableOutputDesc(0)->SetOriginShape(GeShape({1, 24}));
  reshape_node->GetOpDesc()->MutableInputDesc(0)->SetFormat(FORMAT_ND);
  reshape_node->GetOpDesc()->MutableOutputDesc(0)->SetFormat(FORMAT_ND);
  reshape_node->GetOpDesc()->MutableInputDesc(0)->SetOriginFormat(FORMAT_ND);
  reshape_node->GetOpDesc()->MutableOutputDesc(0)->SetOriginFormat(FORMAT_ND);

  auto data_node = graph->FindFirstNodeMatchType(DATA);
  ASSERT_NE(data_node, nullptr);
  gert::SymbolShape symol_shape({Symbol(1), Symbol(2), Symbol(3), Symbol(4)});
  data_node->GetOpDesc()
      ->MutableOutputDesc(0)
      ->GetOrCreateAttrsGroup<SymbolicDescAttr>()
      ->symbolic_tensor.SetSymbolShape(symol_shape);
  SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(graph), ge::SUCCESS);

  reshape_node = graph->FindFirstNodeMatchType(RESHAPE);
  ASSERT_NE(reshape_node, nullptr);
  auto op_desc = reshape_node->GetOpDesc();
  auto attr = op_desc->GetOutputDesc(0).GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr, nullptr);
  EXPECT_EQ(attr->symbolic_tensor.GetOriginSymbolShape(), gert::SymbolShape({Symbol(1), Symbol(24)}));
  std::vector<Expression> expect_symbolic_value(1, Symbol(1));
}

//         ┌────────┐  (0,0)
//         │ data_0 │ ────────
//         └────────┘         |
//                            |
// ┌────────┐  (0,1)   ┌─────────────┐ (0,0)    ┌─────────────┐
// │ data_1 │ ───────> │Stridedslice │ ───────> │ Node_Output │
// └────────┘          └─────────────┘          └─────────────┘
//                            |  |
//      ┌────────┐  (0,2)     |  |
//      │ data_2 │ ———————————   |
//      └────────┘               |
//                               |
//      ┌────────┐  (0,2)        |
//      │ data_3 │ ——————————————
//      └────────┘
TEST_F(SymbolicShapeInferenceUT, test_stridedslice_infershape) {
  const auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data_0", nullptr);
  ASSERT_EQ(EsSetSymbolShape(data0, std::vector<const char *>({"s0", "s1", "s2", "s3", "s4"}).data(), 5), 0);

  // begin
  std::vector<int64_t> data1_value = {0, 1, 2, 3};
  auto data1 = EsCreateVectorInt64(graph_, data1_value.data(), 4);
  // end
  std::vector<int64_t> data2_value = {5, 5, 5, 5};
  auto data2 = EsCreateVectorInt64(graph_, data2_value.data(), 4);
  // strides
  std::vector<int64_t> data3_value = {1, 1, 1, 1};
  auto data3 = EsCreateVectorInt64(graph_, data3_value.data(), 4);

  auto strided_slice =
      EsStridedSlice(data0, data1, data2, data3, static_cast<int64_t>(0b0010), static_cast<int64_t>(0b0010),
                     static_cast<int64_t>(0b0100), static_cast<int64_t>(0b1101), static_cast<int64_t>(0b0111));
  ASSERT_EQ(EsSetGraphOutput(strided_slice, 0), 0);

  auto graph = std::unique_ptr<Graph>(static_cast<Graph *>(EsBuildGraph(graph_)));
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);
  auto strided_slice_node = cg->FindFirstNodeMatchType(STRIDEDSLICE);
  ASSERT_NE(strided_slice_node, nullptr);
  auto op_desc = strided_slice_node->GetOpDesc();
  // 跳过hostcompute
  op_desc->MutableInputDesc(0)->SetShape(GeShape({-1}));
  op_desc->MutableInputDesc(1)->SetDataType(DT_INT64);
  op_desc->MutableInputDesc(2)->SetDataType(DT_INT64);
  op_desc->MutableInputDesc(3)->SetDataType(DT_INT64);

  SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(cg), SUCCESS);
  auto attr = op_desc->GetOutputDesc(0).GetAttrsGroup<SymbolicDescAttr>();
  auto out_shape = attr->symbolic_tensor.GetOriginSymbolShape();
  ASSERT_EQ(out_shape.GetDimNum(), 6);
  ASSERT_EQ(out_shape.GetDim(0), Symbol(1));
  ASSERT_EQ(out_shape.GetDim(1), Symbol("s1"));
  ASSERT_EQ(out_shape.GetDim(2), Symbol("s2"));
  ASSERT_EQ(out_shape.GetDim(3), Symbol("s3"));
  ASSERT_EQ(out_shape.GetDim(4), Symbol("s4"));
  ASSERT_EQ(out_shape.GetDim(5), Symbol(1));
}

/**
 *      Data0    Data1
 *        |    /   |
 *        |  /     |
 *       Pow     Tanh
 *        |       |
 *        |      Foo1
 *        \       /
 *    SquaredDifference
 *           |
 *          Neg
 *           |
 *        NetOutput
 */
TEST_F(SymbolicShapeInferenceUT, InferShapeForGraphWithNodeNotSupportSymbolInfer) {
  auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data0", nullptr);
  auto data1 = EsCreateGraphInputWithDetails(graph_, 1, "data1", nullptr);
  ASSERT_EQ(EsSetSymbolShape(data0, std::vector<const char *>({"s2", "s1", "s0", "s0"}).data(), 4), 0);
  ASSERT_EQ(EsSetSymbolShape(data1, std::vector<const char *>({"s1", "1", "s0"}).data(), 3), 0);
  ASSERT_NE(data0, nullptr);
  ASSERT_NE(data1, nullptr);

  auto s0 = ge::Symbol("s0");
  auto s1 = ge::Symbol("s1");
  auto s2 = ge::Symbol("s2");
  auto one = ge::Symbol(1);

  auto pow = EsPow(data0, data1);
  auto tanh = EsTanh(data1);
  auto squaredD = EsSquaredDifference(pow, tanh);
  auto neg = EsNeg(squaredD);

  ASSERT_EQ(EsSetGraphOutput(neg, 0), 0);
  auto graph = std::unique_ptr<Graph>(static_cast<Graph *>(EsBuildGraph(graph_)));
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);

  GeTensorDesc foo_input_desc(GeShape({-1, -1, 3, 6}), FORMAT_ND, DT_INT32);
  foo_input_desc.SetOriginShape(GeShape({-1, -1, 3, 6}));
  auto foo_op_desc = std::make_shared<OpDesc>("foo", "Foo");
  foo_op_desc->AddInputDesc(foo_input_desc);
  foo_op_desc->AddOutputDesc(foo_input_desc);
  auto foo_node = cg->AddNode(foo_op_desc);
  auto tanh_node = cg->FindFirstNodeMatchType("Tanh");
  ASSERT_NE(tanh_node, nullptr);

  auto squared_difference_node = cg->FindFirstNodeMatchType("SquaredDifference");
  ASSERT_NE(squared_difference_node, nullptr);

  ASSERT_EQ(GraphUtils::InsertNodeBetweenDataAnchors(tanh_node->GetOutDataAnchor(0),
                                                     squared_difference_node->GetInDataAnchor(1), foo_node),
            SUCCESS);

  SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(cg), ge::SUCCESS);
  auto foo_attr = foo_op_desc->GetOutputDesc(0).GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_EQ(foo_attr, nullptr);
  auto neg_node = cg->FindNode("Neg_3");
  ASSERT_NE(neg_node, nullptr);
  auto neg_op_desc = neg_node->GetOpDesc();
  ASSERT_NE(neg_op_desc, nullptr);
  auto neg_attr = neg_op_desc->GetOutputDesc(0).GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_EQ(neg_attr, nullptr);
  auto squared_difference_op_desc = squared_difference_node->GetOpDesc();
  ASSERT_NE(squared_difference_op_desc, nullptr);
  auto sd_input_attr_0 = squared_difference_op_desc->GetInputDesc(0).GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(sd_input_attr_0, nullptr);
  ASSERT_EQ(sd_input_attr_0->symbolic_tensor.GetOriginSymbolShape(), gert::SymbolShape({s2, s1, s0, s0}));
  auto sd_input_attr_1 = squared_difference_op_desc->GetInputDesc(1).GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_EQ(sd_input_attr_1, nullptr);
  auto sd_output_attr_0 = squared_difference_op_desc->GetOutputDesc(0).GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_EQ(sd_output_attr_0, nullptr);
}

//         ┌────────┐  (0,0)
//         │ data_0 │ ────────
//         └────────┘         |
//                            |
// ┌────────┐  (0,1)   ┌─────────────┐ (0,0)    ┌─────────────┐
// │ data_1 │ ───────> │BatchMatMulV2│ ───────> │ Node_Output │
// └────────┘          └─────────────┘          └─────────────┘
TEST_F(SymbolicShapeInferenceUT, test_batchmatmulv2_infershape) {
  const auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data_0", nullptr);
  ASSERT_EQ(EsSetSymbolShape(data0, std::vector<const char *>({"s0", "s1", "s2", "s3", "s4"}).data(), 5), 0);

  const auto data1 = EsCreateGraphInputWithDetails(graph_, 1, "data_1", nullptr);
  ASSERT_EQ(EsSetSymbolShape(data1, std::vector<const char *>({"s2", "s4", "s3"}).data(), 3), 0);

  auto bmmv2 = EsBatchMatMulV2(data0, data1, nullptr, nullptr, false, false, 0);
  ASSERT_EQ(EsSetGraphOutput(bmmv2, 0), 0);

  auto graph = std::unique_ptr<Graph>(static_cast<Graph *>(EsBuildGraph(graph_)));
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);
  auto bmmv2_node = cg->FindFirstNodeMatchType("BatchMatMulV2");
  ASSERT_NE(bmmv2_node, nullptr);
  auto op_desc = bmmv2_node->GetOpDesc();

  SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(cg), SUCCESS);
  auto attr = op_desc->GetOutputDesc(0).GetAttrsGroup<SymbolicDescAttr>();
  auto out_shape = attr->symbolic_tensor.GetOriginSymbolShape();
  ASSERT_EQ(out_shape.GetDimNum(), 5);
  ASSERT_EQ(out_shape.GetDim(0), Symbol("s0"));
  ASSERT_EQ(out_shape.GetDim(1), Symbol("s1"));
  ASSERT_EQ(out_shape.GetDim(2), Symbol("s2"));
  ASSERT_EQ(out_shape.GetDim(3), Symbol("s3"));
  ASSERT_EQ(out_shape.GetDim(4), Symbol("s3"));
}

TEST_F(SymbolicShapeInferenceUT, test_reshape_1) {
  auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data_0", nullptr);
  auto data1 = EsCreateGraphInputWithDetails(graph_, 1, "data_2", nullptr);

  ASSERT_EQ(EsSetSymbolShape(data0,
                             std::vector<const char *>({
                                                           "s3",
                                                           "(s1 * s2)",
                                                           "s0",
                                                       })
                                 .data(),
                             3),
            0);
  ASSERT_EQ(EsSetSymbolShape(data1, std::vector<const char *>({"2"}).data(), 1), 0);

  auto data_node = data1->GetProducer();
  auto sym0 = Symbol("s0");
  auto sym1 = Symbol("s1");
  auto sym2 = Symbol("s2");
  auto sym3 = Symbol("s3");
  auto ptr = std::make_unique<std::vector<ge::Expression>>();
  ASSERT_NE(ptr, nullptr);
  ptr->emplace_back(sym1 * sym3);
  ptr->emplace_back(sym2 * sym0);
  auto output_desc = data_node->GetOpDesc()->MutableOutputDesc(0);
  ASSERT_NE(output_desc, nullptr);
  auto out_desc_attr = output_desc->GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(out_desc_attr, nullptr);
  out_desc_attr->symbolic_tensor.SetSymbolicValue(std::move(ptr));
  output_desc->SetDataType(DT_INT32);

  // auto shape = EsShape(data0, 3);  // DT_INT32
  auto reshape = EsReshape(data0, data1, 0, -1);
  ASSERT_EQ(EsSetGraphOutput(reshape, 0), 0);
  auto graph = std::unique_ptr<Graph>(static_cast<Graph *>(EsBuildGraph(graph_)));

  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);

  SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(cg), ge::SUCCESS);

  auto s0 = ge::Symbol("s0");
  auto s1 = ge::Symbol("s1");
  auto s2 = ge::Symbol("s2");
  auto s3 = ge::Symbol("s3");
  auto reshape_node = cg->FindFirstNodeMatchType(RESHAPE);
  ASSERT_NE(reshape_node, nullptr);
  auto op_desc = reshape_node->GetOpDesc();
  ASSERT_NE(op_desc, nullptr);
  auto attr = op_desc->GetOutputDesc(0).GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr, nullptr);
  EXPECT_EQ(attr->symbolic_tensor.GetOriginSymbolShape(), gert::SymbolShape({s1 * s3, s0 * s2}));
}

}  // namespace ge
