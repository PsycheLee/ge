/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <memory>
#include <utility>
#include <gtest/gtest.h>
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/graph_utils.h"
#include "graph_metadef/graph/debug/ge_util.h"
#include "common/plugin/ge_make_unique_util.h"
#include "es_ge_test_ops_c.h"
#include "es_ge_test_ops.h"
#include "compiler/graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_inference.h"
#include "compiler/graph/optimize/symbolic/infer_symbolic_shape/symbolic_info_pre_processor.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_infer_util.h"
#include "attribute_group/attr_group_shape_env.h"
#include "framework/common/types.h"
#include "faker/space_registry_faker.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "graph/utils/tensor_adapter.h"
#include "graph/operator_reg.h"

#include "graph/optimize/symbolic/shape_env_guarder.h"
#include "graph/optimize/symbolic/symbolic_kernel_factory.h"
#include "attribute_group/attr_group_symbolic_desc.h"
#include "graph/optimize/autofuse/autofuse_optimize.h"
#include "common/env_path.h"
#include "mmpa/mmpa_api.h"
#include "ge_local_context.h"
#include "register/optimization_option_registry.h"
#include "ge_types.h"
#include "expect_node_info_check_test.h"
#include "ge_running_env/op_reg.h"
#include "common/share_graph.h"
#include "api/aclgrph/option_utils.h"
#include "common/context/local_context.h"

namespace ge {
bool EnableSliceSchedule() { // 桩函数
  return true;
}
class SymbolicShapeInferenceUT : public testing::Test {
 public:
 protected:
  static void SetUpTestSuite() {
    gert::SpaceRegistryFaker::CreateDefaultSpaceRegistry();
  }
  static void TearDownTestSuite() {

  }
  void SetUp() override {
    const auto env_ptr = getenv("LD_PRELOAD");
    if (env_ptr != nullptr) {
      env = env_ptr;
      unsetenv("LD_PRELOAD");
    }
    global_options_ = ge::GetThreadLocalContext().GetAllGlobalOptions();
    graph_options_ = ge::GetThreadLocalContext().GetAllGraphOptions();
    session_options_ = ge::GetThreadLocalContext().GetAllSessionOptions();

    std::map<std::string, std::string> tmp_global_option;
    tmp_global_option.insert(std::make_pair(ge::OPTION_TOPOSORTING_MODE, "0"));
    ge::GetThreadLocalContext().SetGlobalOption(tmp_global_option);
    GetThreadLocalContext().GetOo().Initialize(GetThreadLocalContext().GetAllOptions(),
                                               OptionRegistry::GetInstance().GetRegisteredOptTable());
    graph_ = EsCreateGraphBuilder("Hello");
  }
  void TearDown() override {
    ge::GetThreadLocalContext().SetGlobalOption(global_options_);
    ge::GetThreadLocalContext().SetGraphOption(graph_options_);
    ge::GetThreadLocalContext().SetSessionOption(session_options_);
    GetThreadLocalContext().GetOo().Initialize(GetThreadLocalContext().GetAllOptions(),
                                               OptionRegistry::GetInstance().GetRegisteredOptTable());
    EsDestroyGraphBuilder(graph_);
    graph_ = nullptr;
    if (!env.empty()) {
      setenv("LD_PRELOAD", env.c_str(), 1);
    }
  }
  EsCGraphBuilder *graph_{nullptr};
  std::string env;
 private:
  std::map<std::string, std::string> global_options_;
  std::map<std::string, std::string> graph_options_;
  std::map<std::string, std::string> session_options_;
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
  auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data0", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);
  auto data1 = EsCreateGraphInputWithDetails(graph_, 1, "data1", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);
  ASSERT_NE(data0, nullptr);
  ASSERT_NE(data1, nullptr);
  auto add = EsAdd(data0, data1);
  auto mul = EsMul(data0, add);
  auto relu = EsRelu(mul);
  ASSERT_EQ(EsSetGraphOutput(relu, 0), 0);
  auto graph = std::unique_ptr<Graph>(reinterpret_cast<Graph *>(EsBuildGraphAndReset(graph_)));
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);
  DataInfo di = {ge::FORMAT_ND, DT_INT32, {-1, -1, -1, -1}};
  SetNoStorage(cg, "data0", di, 0);
  di.shape = {-1, 1, -1};
  SetNoStorage(cg, "data1", di, 1);
  std::vector<ge::GeTensor> input_vec;
  std::vector<int64_t> dims_vec0 = {2, 3, 4, 4};
  ge::Shape shape0({dims_vec0});
  ge::TensorDesc td0{shape0, ge::FORMAT_ND, DT_INT32};
  td0.SetOriginShape(shape0);
  ge::Tensor tensor0{td0};
  input_vec.emplace_back(ge::TensorAdapter::AsGeTensor(tensor0));

  std::vector<int64_t> dims_vec1 = {3, 1, 4};
  ge::Shape shape1({dims_vec1});
  ge::TensorDesc td1{shape1, ge::FORMAT_ND, DT_INT32};
  td1.SetOriginShape(shape1);
  ge::Tensor tensor1{td1};
  input_vec.emplace_back(ge::TensorAdapter::AsGeTensor(tensor1));
  std::vector<Expression> expect_dims = {Symbol("s0"), Symbol("s4"), Symbol("s2"), Symbol("s5")};
  ExpectNodeInfo expect_node("Relu_2", expect_dims, {}, {}, {});
  std::vector<ExpectNodeInfo> expect_node_vec;
  expect_node_vec.push_back(expect_node);
  ASSERT_EQ(RunSymbolInferenceTest(cg, expect_node_vec, input_vec), SUCCESS);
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
  auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data0", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);
  auto const_scalar_int32 = EsCreateScalarInt32(graph_, 1);
  std::vector<int64_t> dims{0, 1, 2};
  int64_t dims_size = 3;
  auto const_int64_list = EsCreateConstInt64(graph_, dims.data(), &dims_size, 1);

  ASSERT_EQ(EsSetOriginSymbolShape(data0, std::vector<const char *>({"s2", "s1", "s0", "s0"}).data(), 4), 0);
  ASSERT_NE(data0, nullptr);
  ASSERT_NE(const_scalar_int32, nullptr);

  auto s0 = ge::Symbol("s0");
  auto s1 = ge::Symbol("s1");
  auto s2 = ge::Symbol("s2");
  auto one = ge::Symbol(1);

  auto reduce_sum = EsReduceSum(data0, const_scalar_int32, true, true);
  ge::TensorDesc reduce_sum_desc;
  reduce_sum->GetProducer().GetInputDesc(1, reduce_sum_desc);
  reduce_sum_desc.SetDataType(DT_INT32);
  reduce_sum->GetProducer().UpdateInputDesc(1, reduce_sum_desc);

  auto reduce_max = EsReduceMax(reduce_sum, const_int64_list, true, true);
  ge::TensorDesc reduce_max_desc;
  reduce_max->GetProducer().GetInputDesc(1, reduce_max_desc);
  reduce_max_desc.SetDataType(DT_INT64);
  reduce_max->GetProducer().UpdateInputDesc(1, reduce_max_desc);

  ASSERT_EQ(EsSetGraphOutput(reduce_max, 0), 0);
  auto graph = std::unique_ptr<Graph>(reinterpret_cast<Graph *>(EsBuildGraphAndReset(graph_)));

  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);

  ExpectNodeInfo expect_node1("ReduceSum", {s2, one, s0, s0}, {}, {}, {});
  ExpectNodeInfo expect_node2("ReduceMax", {one, one, one, s0}, {}, {}, {});
  std::vector<ExpectNodeInfo> expect_node_vec;
  expect_node_vec.push_back(expect_node1);
  expect_node_vec.push_back(expect_node2);
  ASSERT_EQ(RunSymbolInferenceTest(cg, expect_node_vec, {}), SUCCESS);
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
  auto es_graph = std::unique_ptr<es::EsGraphBuilder>(new es::EsGraphBuilder("cpp_graph"));
  auto data0 = es_graph->CreateInput(0, "data0");
  data0.SetOriginSymbolShape({"s0", "s1", "s2", "s3"});
  auto const_scalar = es_graph->CreateScalar(1);
  auto const_list = es_graph->CreateVector(std::vector<int64_t>{0, 1});
  auto reduce_sum = es::ReduceSum(data0, const_scalar, true);
  // 在infer symbol时，非decompose场景，图上节点的dtype在前面的infer shape流程处理过，ut时需要显示设置
  // decompose图中，infer symbol代码里面会调用infer dtype流程，因此要保证完成了decompose图中算子的infer dtype注册
  ge::TensorDesc reduce_sum_input_desc;
  reduce_sum.GetProducer()->GetInputDesc(1, reduce_sum_input_desc);
  reduce_sum_input_desc.SetDataType(DT_INT32);
  reduce_sum.GetProducer()->UpdateInputDesc(1, reduce_sum_input_desc);
  auto reduce_max = es::ReduceMax(reduce_sum, const_list, true);
  ge::TensorDesc reduce_max_input_desc;
  reduce_max.GetProducer()->GetInputDesc(1, reduce_max_input_desc);
  reduce_max_input_desc.SetDataType(DT_INT64);
  reduce_max.GetProducer()->UpdateInputDesc(1, reduce_max_input_desc);
  ASSERT_EQ(es::EsGraphBuilder::SetOutput(reduce_max, 0), 0);
  auto graph = es_graph->BuildAndReset();
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ExpectNodeInfo expect_node1("Const_0", {}, {}, {}, {});
  ExpectNodeInfo expect_node2("Const_1",{ge::Symbol(2)}, {}, {}, {});
  std::vector<ExpectNodeInfo> expect_node_vec;
  expect_node_vec.push_back(expect_node1);
  expect_node_vec.push_back(expect_node2);
  ASSERT_EQ(RunSymbolInferenceTest(cg, expect_node_vec, {}), SUCCESS);
}

TEST_F(SymbolicShapeInferenceUT, InferShapeForVariable) {
  auto es_graph = std::unique_ptr<es::EsGraphBuilder>(new es::EsGraphBuilder("cpp_graph"));
  std::vector<int64_t> dims{4, 5, 6};
  auto variable = es_graph->CreateVariable(0, "variable_0");
  auto relu = es::Relu(variable);
  ASSERT_EQ(es::EsGraphBuilder::SetOutput(relu, 0), 0);
  auto graph = es_graph->BuildAndReset();
  ASSERT_NE(variable.GetProducer(), nullptr);
  ge::TensorDesc variable_input_desc;
  ASSERT_EQ(variable.GetProducer()->GetInputDesc(0, variable_input_desc), ge::GRAPH_SUCCESS);

  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);
  auto var_node = cg->FindNode("variable_0");
  if (var_node != nullptr) {
    auto op_desc = var_node->GetOpDesc();
    if (op_desc != nullptr && op_desc->GetOutputsSize() > 0) {
      op_desc->MutableOutputDesc(0)->SetShape(GeShape({4, 5, 6}));
      op_desc->MutableOutputDesc(0)->SetOriginShape(GeShape({4, 5, 6}));
    }
  }
  ExpectNodeInfo expect_node("variable_0", {Symbol(4), Symbol(5), Symbol(6)}, {}, {}, {});
  std::vector<ExpectNodeInfo> expect_node_vec;
  expect_node_vec.push_back(expect_node);
  ASSERT_EQ(RunSymbolInferenceTest(cg, expect_node_vec, {}), SUCCESS);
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

namespace {
void SetBatchMatMulV2IrAttrs(const ComputeGraphPtr &cg) {
  for (const auto &node : cg->GetAllNodes()) {
    if (node->GetType() != "BatchMatMulV2") continue;
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) continue;
    op_desc->AppendIrAttrName("adj_x1");
    op_desc->AppendIrAttrName("adj_x2");
    op_desc->AppendIrAttrName("offset_x");
    AttrUtils::SetBool(op_desc, "adj_x1", false);
    AttrUtils::SetBool(op_desc, "adj_x2", false);
    AttrUtils::SetInt(op_desc, "offset_x", 0);
  }
}
void SetMatMulIrAttrs(const ComputeGraphPtr &cg) {
  for (const auto &node : cg->GetAllNodes()) {
    if (node->GetType() != "MatMul") continue;
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) continue;
    op_desc->AppendIrAttrName("trans_a");
    op_desc->AppendIrAttrName("trans_b");
    AttrUtils::SetBool(op_desc, "trans_a", false);
    AttrUtils::SetBool(op_desc, "trans_b", false);
    AttrUtils::SetBool(op_desc, "transpose_x1", false);
    AttrUtils::SetBool(op_desc, "transpose_x2", false);
  }
}
void SetMatMulV2IrAttrs(const ComputeGraphPtr &cg) {
  for (const auto &node : cg->GetAllNodes()) {
    if (node->GetType() != "MatMulV2") continue;
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) continue;
    op_desc->AppendIrAttrName("transpose_x1");
    op_desc->AppendIrAttrName("transpose_x2");
    op_desc->AppendIrAttrName("offset_x");
    if (!op_desc->HasAttr("transpose_x1")) {
      AttrUtils::SetBool(op_desc, "transpose_x1", false);
    }
    if (!op_desc->HasAttr("transpose_x2")) {
      AttrUtils::SetBool(op_desc, "transpose_x2", false);
    }
    if (!op_desc->HasAttr("offset_x")) {
      AttrUtils::SetInt(op_desc, "offset_x", 0);
    }
  }
}
void SetGatherIrAttrs(const ComputeGraphPtr &cg, int64_t batch_dims = 0) {
  for (const auto &node : cg->GetAllNodes()) {
    if (node->GetType() != "Gather") continue;
    auto op_desc = node->GetOpDesc();
    if (op_desc == nullptr) continue;
    op_desc->AppendIrAttrName("axis");
    op_desc->AppendIrAttrName("batch_dims");
    AttrUtils::SetInt(op_desc, "axis", 0);
    AttrUtils::SetInt(op_desc, "batch_dims", batch_dims);
  }
}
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
      ->template GetOrCreateAttrsGroup<SymbolicDescAttr>()
      ->symbolic_tensor.SetSymbolShape(symbol_shape);
  ExpectNodeInfo expect_node1("FOO1", {Symbol(2), Symbol(2), Symbol(3), Symbol(4)}, {}, {}, {});
  ExpectNodeInfo expect_node2("FOO2", {}, {}, {}, {});
  std::vector<ExpectNodeInfo> expect_node_vec;
  expect_node_vec.push_back(expect_node1);
  expect_node_vec.push_back(expect_node2);
  ASSERT_NE(RunSymbolInferenceTest(graph, expect_node_vec, {}), SUCCESS);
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
  const_node->GetOpDesc()->MutableOutputDesc(0)->SetShape(GeShape({2, 2, 3, 4}));
  const_node->GetOpDesc()->MutableOutputDesc(0)->SetOriginShape(GeShape({2, 2, 3, 4}));
  auto constant_node = graph->FindFirstNodeMatchType(ge::CONSTANTOP);
  constant_node->GetOpDesc()->MutableOutputDesc(0)->SetShape(GeShape({2, 2, 3, 4}));
  constant_node->GetOpDesc()->MutableOutputDesc(0)->SetOriginShape(GeShape({2, 2, 3, 4}));
  ExpectNodeInfo expect_node1("Const", {Symbol(2), Symbol(2), Symbol(3), Symbol(4)}, {}, {}, {});
  ExpectNodeInfo expect_node2("Constant", {Symbol(2), Symbol(2), Symbol(3), Symbol(4)}, {}, {}, {});
  std::vector<ExpectNodeInfo> expect_node_vec;
  expect_node_vec.push_back(expect_node1);
  expect_node_vec.push_back(expect_node2);
  ASSERT_EQ(RunSymbolInferenceTest(graph, expect_node_vec, {}), SUCCESS);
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
  auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data0", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);
  auto data1 = EsCreateGraphInputWithDetails(graph_, 1, "data1", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);
  ASSERT_EQ(EsSetOriginSymbolShape(data0, std::vector<const char *>({"s2", "s1", "s0", "s0"}).data(), 4), 0);
  ASSERT_EQ(EsSetOriginSymbolShape(data1, std::vector<const char *>({"s1", "1", "s0"}).data(), 3), 0);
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
  auto graph = std::unique_ptr<Graph>(reinterpret_cast<Graph *>(EsBuildGraphAndReset(graph_)));
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);
  ExpectNodeInfo expect_node1("Neg_3", {s2, s1, s0, s0}, {}, {}, {});
  std::vector<ExpectNodeInfo> expect_node_vec;
  expect_node_vec.push_back(expect_node1);
  ASSERT_EQ(RunSymbolInferenceTest(cg, expect_node_vec, {}), SUCCESS);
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
  auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data_0", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);
  auto data1 = EsCreateGraphInputWithDetails(graph_, 1, "data_1", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);
  auto data2 = EsCreateGraphInputWithDetails(graph_, 2, "data_2", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);
  auto const1 = EsCreateScalarInt32(graph_, 0);

  ASSERT_EQ(EsSetOriginSymbolShape(data0, std::vector<const char *>({"(s0 * s1)", "s2"}).data(), 2), 0);
  ASSERT_EQ(EsSetOriginSymbolShape(data1, std::vector<const char *>({"(s3 * s4)", "s5"}).data(), 2), 0);
  ASSERT_EQ(EsSetOriginSymbolShape(data1, std::vector<const char *>({"s0", "(s1 * s3 * s4)"}).data(), 2), 0);

  auto shape1 = EsShape(data0, 3);  // DT_INT32
  auto gather_1 = EsGatherV2(shape1, const1, const1, 0, false, false);

  auto shape2 = EsShape(data2, 3);  // DT_INT32
  auto gather_2 = EsGatherV2(shape2, const1, const1, 0, false, false);

  std::vector<EsCTensorHolder *> esb;
  esb.push_back(gather_1);
  esb.push_back(gather_2);
  auto pack1 = EsPack(esb.data(), 2, 0, 2);

  auto reshape = EsReshape(data2, pack1, 0, -1);
  ASSERT_EQ(EsSetGraphOutput(reshape, 0), 0);
  auto graph = std::unique_ptr<Graph>(reinterpret_cast<Graph *>(EsBuildGraphAndReset(graph_)));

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
  const auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data_0", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);
  ASSERT_EQ(EsSetOriginSymbolShape(data0, std::vector<const char *>({"s0", "s1", "s2"}).data(), 3), 0);
  auto const0 = EsCreateScalarInt32(graph_, 1);
  ASSERT_NE(const0, nullptr);

  const auto expandDims = EsExpandDims(data0, const0);
  ge::TensorDesc expandDims_input_desc;
  expandDims->GetProducer().GetInputDesc(1, expandDims_input_desc);
  expandDims_input_desc.SetDataType(DT_INT32);
  expandDims->GetProducer().UpdateInputDesc(1, expandDims_input_desc);
  ASSERT_EQ(EsSetGraphOutput(expandDims, 0), 0);
  const auto graph = std::unique_ptr<Graph>(reinterpret_cast<Graph *>(EsBuildGraphAndReset(graph_)));
  const auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);
  ExpectNodeInfo expect_node1(EXPANDDIMS, {Symbol("s0"), Symbol(1), Symbol("s1"), Symbol("s2")}, {}, {}, {});
  std::vector<ExpectNodeInfo> expect_node_vec;
  expect_node_vec.push_back(expect_node1);
  ASSERT_EQ(RunSymbolInferenceTest(cg, expect_node_vec, {}), SUCCESS);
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
  const auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data_0", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);
  ASSERT_EQ(EsSetOriginSymbolShape(data0, std::vector<const char *>({"s0", "s1", "s2"}).data(), 3), 0);

  std::vector<int32_t> const_data0 = {1, 2, 2, 1, 1, 1};
  std::vector<int64_t> const_dim = {3, 2};
  auto const0 = EsCreateConstInt32(graph_, const_data0.data(), const_dim.data(), const_dim.size());

  const auto pad = EsPad(data0, const0);

  ASSERT_EQ(EsSetGraphOutput(pad, 0), 0);
  const auto graph = std::unique_ptr<Graph>(reinterpret_cast<Graph *>(EsBuildGraphAndReset(graph_)));
  const auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);
  ExpectNodeInfo expect_node1(PAD, {Symbol("s0") + Symbol(3), Symbol("s1") + Symbol(3), Symbol("s2") + Symbol(2)},
                              {}, {}, {});
  std::vector<ExpectNodeInfo> expect_node_vec;
  expect_node_vec.push_back(expect_node1);
  ASSERT_EQ(RunSymbolInferenceTest(cg, expect_node_vec, {}), SUCCESS);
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
  const auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data_0", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);
  ASSERT_EQ(EsSetOriginSymbolShape(data0, std::vector<const char *>({"s0", "s1", "s2"}).data(), 3), 0);

  std::vector<int32_t> const_data0 = {1, 2, 2, 1, 1, 1, 1, 1};
  std::vector<int64_t> const_dim = {2, 4}; // paddings.size != data0.dims * 2 校验报错
  auto const0 = EsCreateConstInt32(graph_, const_data0.data(), const_dim.data(), const_dim.size());

  const auto pad = EsPad(data0, const0);

  ASSERT_EQ(EsSetGraphOutput(pad, 0), 0);
  const auto graph = std::unique_ptr<Graph>(reinterpret_cast<Graph *>(EsBuildGraphAndReset(graph_)));
  const auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);

  const SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(cg), ge::PARAM_INVALID);
}

TEST_F(SymbolicShapeInferenceUT, test_pad_with_vector) {
  const auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data_0", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);
  ASSERT_EQ(EsSetOriginSymbolShape(data0, std::vector<const char *>({"s0", "s1", "s2"}).data(), 3), 0);

  std::vector<int32_t> const_data0 = {1, 2, 2, 1, 1, 1};
  std::vector<int64_t> const_dim = {6};
  auto const0 = EsCreateConstInt32(graph_, const_data0.data(), const_dim.data(), const_dim.size());

  const auto pad = EsPad(data0, const0);

  ASSERT_EQ(EsSetGraphOutput(pad, 0), 0);
  const auto graph = std::unique_ptr<Graph>(reinterpret_cast<Graph *>(EsBuildGraphAndReset(graph_)));
  const auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);

  const SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(cg), ge::SUCCESS);
}

TEST_F(SymbolicShapeInferenceUT, test_unsupport_subgraph) {
  const auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data_0", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);
  ASSERT_EQ(EsSetOriginSymbolShape(data0, std::vector<const char *>({"s0", "s1", "s2"}).data(), 3), 0);

  std::vector<int32_t> const_data0 = {1, 2, 2, 1, 1, 1};
  std::vector<int64_t> const_dim = {2, 3};  // error shape， paddings 的shape应该是{3, 2} 对应 {inputDimNum, 2}
  auto const0 = EsCreateConstInt32(graph_, const_data0.data(), const_dim.data(), const_dim.size());

  const auto pad = EsPad(data0, const0);

  ASSERT_EQ(EsSetGraphOutput(pad, 0), 0);
  const auto graph = std::unique_ptr<Graph>(reinterpret_cast<Graph *>(EsBuildGraphAndReset(graph_)));
  const auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);
  auto reshape_node = cg->FindFirstNodeMatchType(PAD);
  reshape_node->GetOpDesc()->AddSubgraphName("subgraph");
  const SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(cg), ge::SUCCESS);
}

TEST_F(SymbolicShapeInferenceUT, test_abnormal_reshape) {
  auto ascend_install_path = EnvPath().GetAscendInstallPath();
  setenv("ASCEND_OPP_PATH", (ascend_install_path + "/opp").c_str(), 1);
  setenv("LD_LIBRARY_PATH", (ascend_install_path + "/runtime/lib64").c_str(), 1);
  EnableSliceScheduleEnv();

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
  reshape_node->GetOpDesc()->MutableInputDesc(0)->SetDataType(DT_FLOAT);
  reshape_node->GetOpDesc()->MutableOutputDesc(0)->SetDataType(DT_FLOAT);

  DataInfo di = {ge::FORMAT_ND, DT_FLOAT, {1, 2, 3, 4}};
  SetNoStorage(graph, "Data", di, 0);
  std::vector<GeTensor> inputs;
  GeTensorDesc td;
  td.SetShape((GeShape({1, 2, 3, 4})));
  td.SetOriginShape((GeShape({1, 2, 3, 4})));
  inputs.emplace_back(td);
  ge::GetThreadLocalContext().GetOo().Initialize(ge::GetThreadLocalContext().GetAllOptions(),
                                             OptionRegistry::GetInstance().GetRegisteredOptTable());
  AutofuseOptimize autofuser;
  ASSERT_EQ(autofuser.Run(graph, inputs), ge::GRAPH_SUCCESS);

  auto op_desc = reshape_node->GetOpDesc();
  auto attr = op_desc->GetOutputDesc(0).template GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr, nullptr);
  EXPECT_EQ(attr->symbolic_tensor.GetOriginSymbolShape(), gert::SymbolShape({Symbol(1), Symbol(24)}));
  unsetenv("ASCEND_OPP_PATH");
  unsetenv("LD_LIBRARY_PATH");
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
  const auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data_0", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);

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

  auto graph = std::unique_ptr<Graph>(reinterpret_cast<Graph *>(EsBuildGraphAndReset(graph_)));
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);
  // 跳过hostcompute
  DataInfo di = {ge::FORMAT_ND, DT_INT64, {-1, -1, -1, -1, -1}};
  SetNoStorage(cg, "data_0", di, 0);

  std::vector<ge::GeTensor> input_vec;
  std::vector<int64_t> dims_vec0 = {5, 6, 7, 8, 9};
  ge::Shape shape0({dims_vec0});
  ge::TensorDesc td0{shape0, ge::FORMAT_ND, DT_INT64};
  td0.SetOriginShape(shape0);
  ge::Tensor tensor0{td0};
  input_vec.emplace_back(ge::TensorAdapter::AsGeTensor(tensor0));

  const std::vector<Expression> expect_output_shape = {Symbol(1),
                                                       Symbol("s1"),
                                                       Symbol("s2"),
                                                       Symbol("s3"),
                                                       Symbol("s4"),
                                                       Symbol(1)};
  ExpectNodeInfo expect_node1(STRIDEDSLICE, expect_output_shape, {}, {}, {});
  std::vector<ExpectNodeInfo> expect_node_vec;
  expect_node_vec.push_back(expect_node1);
  ASSERT_EQ(RunSymbolInferenceTest(cg, expect_node_vec, input_vec), SUCCESS);
}

TEST_F(SymbolicShapeInferenceUT, test_stridedslicev2_infershape) {
  const auto data0 = EsCreateGraphInputWithDetails(
      graph_, 0, "data_0", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);

  // begin
  std::vector<int64_t> data1_value = {0, 1, 2, 3};
  auto data1 = EsCreateVectorInt64(graph_, data1_value.data(), data1_value.size());
  // end
  std::vector<int64_t> data2_value = {5, 5, 5, 5};
  auto data2 = EsCreateVectorInt64(graph_, data2_value.data(), data2_value.size());
  // axes
  std::vector<int64_t> data3_value = {0, 1, 2, 3};
  auto data3 = EsCreateVectorInt64(graph_, data3_value.data(), data3_value.size());
  // strides
  std::vector<int64_t> data4_value = {1, 1, 1, 1};
  auto data4 = EsCreateVectorInt64(graph_, data4_value.data(), data4_value.size());

  auto strided_slice =
      EsStridedSliceV2(data0, data1, data2, data3, data4, static_cast<int64_t>(0b0010), static_cast<int64_t>(0b0010),
                       static_cast<int64_t>(0b0100), static_cast<int64_t>(0b1101), static_cast<int64_t>(0b0111));
  ASSERT_EQ(EsSetGraphOutput(strided_slice, 0), 0);

  auto graph = std::unique_ptr<Graph>(reinterpret_cast<Graph *>(EsBuildGraphAndReset(graph_)));
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);
  // 跳过hostcompute
  DataInfo di = {ge::FORMAT_ND, DT_INT64, {-1, -1, -1, -1, -1}};
  SetNoStorage(cg, "data_0", di, 0);

  std::vector<ge::GeTensor> input_vec;
  std::vector<int64_t> dims_vec0 = {5, 6, 7, 8, 9};
  ge::Shape shape0({dims_vec0});
  ge::TensorDesc td0{shape0, ge::FORMAT_ND, DT_INT64};
  td0.SetOriginShape(shape0);
  ge::Tensor tensor0{td0};
  input_vec.emplace_back(ge::TensorAdapter::AsGeTensor(tensor0));

  const std::vector<Expression> expect_output_shape = {Symbol(1),
                                                       Symbol("s1"),
                                                       Symbol("s2"),
                                                       Symbol("s3"),
                                                       Symbol(1),
                                                       Symbol("s4")};
  ExpectNodeInfo expect_node(STRIDEDSLICEV2, expect_output_shape, {}, {}, {});
  std::vector<ExpectNodeInfo> expect_node_vec;
  expect_node_vec.push_back(expect_node);
  ASSERT_EQ(RunSymbolInferenceTest(cg, expect_node_vec, input_vec), SUCCESS);
}

TEST_F(SymbolicShapeInferenceUT, test_stridedslicev2_infershape_2) {
  const auto data0 = EsCreateGraphInputWithDetails(
      graph_, 0, "data_0", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);

  // begin
  std::vector<int64_t> data1_value = {0, 1, 2, 3};
  auto data1 = EsCreateVectorInt64(graph_, data1_value.data(), data1_value.size());
  // end
  std::vector<int64_t> data2_value = {5, 5, 5, 5};
  auto data2 = EsCreateVectorInt64(graph_, data2_value.data(), data2_value.size());
  // axes
  std::vector<int64_t> data3_value = {0, -1};
  auto data3 = EsCreateVectorInt64(graph_, data3_value.data(), data3_value.size());
  // strides
  std::vector<int64_t> data4_value = {1, 1, 1, 1};
  auto data4 = EsCreateVectorInt64(graph_, data4_value.data(), data4_value.size());

  auto strided_slice =
      EsStridedSliceV2(data0, data1, data2, data3, data4, static_cast<int64_t>(0b0010), static_cast<int64_t>(0b0010),
                       static_cast<int64_t>(0b0100), static_cast<int64_t>(0b1101), static_cast<int64_t>(0b0111));
  ASSERT_EQ(EsSetGraphOutput(strided_slice, 0), 0);

  auto graph = std::unique_ptr<Graph>(reinterpret_cast<Graph *>(EsBuildGraphAndReset(graph_)));
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);
  // 跳过hostcompute
  DataInfo di = {ge::FORMAT_ND, DT_INT64, {-1, -1, -1, -1, -1}};
  SetNoStorage(cg, "data_0", di, 0);

  std::vector<ge::GeTensor> input_vec;
  std::vector<int64_t> dims_vec0 = {5, 6, 7, 8, 9};
  ge::Shape shape0({dims_vec0});
  ge::TensorDesc td0{shape0, ge::FORMAT_ND, DT_INT64};
  td0.SetOriginShape(shape0);
  ge::Tensor tensor0{td0};
  input_vec.emplace_back(ge::TensorAdapter::AsGeTensor(tensor0));

  const std::vector<Expression> expect_output_shape = {Symbol(1),
                                                       Symbol("s1"),
                                                       Symbol("s2"),
                                                       Symbol("s3"),
                                                       Symbol(1),
                                                       Symbol(4)};
  ExpectNodeInfo expect_node(STRIDEDSLICEV2, expect_output_shape, {}, {}, {});
  std::vector<ExpectNodeInfo> expect_node_vec;
  expect_node_vec.push_back(expect_node);
  ASSERT_EQ(RunSymbolInferenceTest(cg, expect_node_vec, input_vec), SUCCESS);
}

TEST_F(SymbolicShapeInferenceUT, test_stridedslicev3_infershape) {
  const auto data0 = EsCreateGraphInputWithDetails(
      graph_, 0, "data_0", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);

  // begin
  std::vector<int64_t> data1_value = {0, 1, 2, 3};
  auto data1 = EsCreateVectorInt64(graph_, data1_value.data(), data1_value.size());
  // end
  std::vector<int64_t> data2_value = {5, 5, 5, 5};
  auto data2 = EsCreateVectorInt64(graph_, data2_value.data(), data2_value.size());
  // axes
  std::vector<int64_t> data3_value = {0, 1, 2, 3};
  auto data3 = EsCreateVectorInt64(graph_, data3_value.data(), data3_value.size());
  // strides
  std::vector<int64_t> data4_value = {1, 1, 1, 1};
  auto data4 = EsCreateVectorInt64(graph_, data4_value.data(), data4_value.size());

  auto strided_slice = EsStridedSliceV3(data0, data1, data2, data3, data4);
  ASSERT_EQ(EsSetGraphOutput(strided_slice, 0), 0);

  auto graph = std::unique_ptr<Graph>(reinterpret_cast<Graph *>(EsBuildGraphAndReset(graph_)));
  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);
  // 跳过hostcompute
  DataInfo di = {ge::FORMAT_ND, DT_INT64, {-1, -1, -1, -1, -1}};
  SetNoStorage(cg, "data_0", di, 0);

  std::vector<ge::GeTensor> input_vec;
  std::vector<int64_t> dims_vec0 = {5, 6, 7, 8, 9};
  ge::Shape shape0({dims_vec0});
  ge::TensorDesc td0{shape0, ge::FORMAT_ND, DT_INT64};
  td0.SetOriginShape(shape0);
  ge::Tensor tensor0{td0};
  input_vec.emplace_back(ge::TensorAdapter::AsGeTensor(tensor0));

  const std::vector<Expression> expect_output_shape = {Symbol("s0"),
                                                       Symbol(4),
                                                       Symbol(3),
                                                       Symbol(2),
                                                       Symbol("s4")};
  ExpectNodeInfo expect_node(STRIDEDSLICEV3, expect_output_shape, {}, {}, {});
  std::vector<ExpectNodeInfo> expect_node_vec;
  expect_node_vec.push_back(expect_node);
  ASSERT_EQ(RunSymbolInferenceTest(cg, expect_node_vec, input_vec), SUCCESS);
}

} // namespace ge
