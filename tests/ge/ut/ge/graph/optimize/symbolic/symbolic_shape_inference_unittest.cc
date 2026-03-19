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



namespace {
auto const11 = OP_CFG("Const").InCnt(0).OutCnt(1).OutNames({"y"}).Build("Const");
auto const22 = OP_CFG("Constant").InCnt(0).OutCnt(1).OutNames({"y"}).Build("Constant");

}  // namespace

// 如果不是按照IR注册的方式造的node，后续造context时拿不到IR属性
// infer symbol shape时，会尝试从IR中恢复IR属性，这对const\constant节点非常重要，此处添加ut校验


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
  dlog_setlevel(-1, 0, 0);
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
  dlog_setlevel(-1, 0, 0);
  const auto data0 = EsCreateGraphInputWithDetails(
      graph_, 0, "data_0", nullptr, C_DataType::C_DT_FLOAT, C_Format::C_FORMAT_ND, nullptr, 0);

  // begin
  std::vector<int64_t> data1_value = {0, 1, 2, 3};
  auto data1 = EsCreateVectorInt64(graph_, data1_value.data(), 4);
  // end
  std::vector<int64_t> data2_value = {5, 5, 5, 5};
  auto data2 = EsCreateVectorInt64(graph_, data2_value.data(), 4);
  // axes
  std::vector<int64_t> data3_value = {0, 1, 2, 3};
  auto data3 = EsCreateVectorInt64(graph_, data3_value.data(), 4);
  // strides
  std::vector<int64_t> data4_value = {1, 1, 1, 1};
  auto data4 = EsCreateVectorInt64(graph_, data4_value.data(), 4);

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
                                                       Symbol("s4"),
                                                       Symbol(1)};
  ExpectNodeInfo expect_node1(STRIDEDSLICEV2, expect_output_shape, {}, {}, {});
  std::vector<ExpectNodeInfo> expect_node_vec;
  expect_node_vec.push_back(expect_node1);
  ASSERT_EQ(RunSymbolInferenceTest(cg, expect_node_vec, input_vec), SUCCESS);
  dlog_setlevel(-1, 3, 0);
}

} // namespace ge
