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
#include <vector>
#include "ge_graph_dsl/graph_dsl.h"
#include "ge_graph_dsl/assert/graph_assert.h"
#include "ge/ge_api.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/op_desc_utils.h"
#include "ge_running_env/ge_running_env_faker.h"
#include "ge_running_env/fake_op.h"
#include "ge_running_env/op_reg.h"
#include "ge_running_env/tensor_utils.h"
#include "utils/mock_ops_kernel_builder.h"
#include "common/opskernel/ops_kernel_info_types.h"

namespace ge {
namespace {
constexpr char kAiCoreLib[] = "AiCoreLib";
constexpr char kAiCoreEngine[] = "AIcoreEngine";
constexpr char kGeLocalEngine[] = "DNN_VM_GE_LOCAL";
constexpr char kGeLocalOpStore[] = "DNN_VM_GE_LOCAL_OP_STORE";
constexpr char kDataPackNode[] = "pack_data";
constexpr char kConstPackNode[] = "pack_const";
constexpr int64_t kPackInputNum = 4;

GeTensorPtr MakeShapeTensor(const std::vector<int64_t> &shape_value) {
  GeTensorDesc desc(GeShape({static_cast<int64_t>(shape_value.size())}), FORMAT_ND, DT_INT64);
  auto data = std::vector<int64_t>(shape_value);
  return std::make_shared<GeTensor>(desc, reinterpret_cast<const uint8_t *>(data.data()),
                                    data.size() * sizeof(int64_t));
}

void MockGenerateTask() {
  auto aicore_func = [](const ge::Node &node, RunContext &, std::vector<domi::TaskDef> &tasks) -> Status {
    auto op_desc = node.GetOpDesc();
    op_desc->SetOpKernelLibName(kAiCoreLib);
    std::vector<uint8_t> args(64U, 0U);
    domi::TaskDef task_def;
    task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_KERNEL));
    auto kernel_info = task_def.mutable_kernel();
    kernel_info->set_args(args.data(), args.size());
    kernel_info->set_args_size(args.size());
    kernel_info->mutable_context()->set_kernel_type(2U);  // ccKernelType::TE
    kernel_info->set_kernel_name(node.GetName());
    kernel_info->set_block_dim(1U);
    uint16_t args_offset[2] = {0U};
    kernel_info->mutable_context()->set_args_offset(args_offset, sizeof(args_offset));
    kernel_info->mutable_context()->set_op_index(op_desc->GetId());
    tasks.emplace_back(task_def);
    return SUCCESS;
  };
  MockForGenerateTask(kAiCoreLib, aicore_func);
}

graphStatus ForwardInfer(Operator &op) {
  auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
  *op_desc->MutableOutputDesc(0) = *op_desc->GetInputDescPtr(0);
  return GRAPH_SUCCESS;
}

graphStatus PackInfer(Operator &op) {
  auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
  auto output_desc = *op_desc->GetInputDescPtr(0);
  auto output_dims = output_desc.GetShape().GetDims();

  int64_t axis = 0;
  int64_t n = 0;
  (void)AttrUtils::GetInt(op_desc, "axis", axis);
  (void)AttrUtils::GetInt(op_desc, "N", n);
  if (axis < 0) {
    axis += static_cast<int64_t>(output_dims.size()) + 1;
  }

  output_dims.insert(output_dims.begin() + axis, n);
  output_desc.SetShape(GeShape(output_dims));
  output_desc.SetOriginShape(GeShape(output_dims));
  *op_desc->MutableOutputDesc(0) = output_desc;
  return GRAPH_SUCCESS;
}

graphStatus BatchMatMulInfer(Operator &op) {
  auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
  auto output_desc = *op_desc->GetInputDescPtr(0);
  const auto input_y_dims = op_desc->GetInputDescPtr(1)->GetShape().GetDims();
  auto output_dims = output_desc.GetShape().GetDims();
  if ((output_dims.size() < 2U) || (input_y_dims.size() < 2U)) {
    return GRAPH_PARAM_INVALID;
  }
  output_dims.back() = input_y_dims.back();
  output_desc.SetShape(GeShape(output_dims));
  output_desc.SetOriginShape(GeShape(output_dims));
  *op_desc->MutableOutputDesc(0) = output_desc;
  return GRAPH_SUCCESS;
}

graphStatus SplitInfer(Operator &op) {
  auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
  auto output_desc = *op_desc->GetInputDescPtr(0);
  auto output_dims = output_desc.GetShape().GetDims();

  int64_t split_dim = 0;
  int64_t num_split = 1;
  (void)AttrUtils::GetInt(op_desc, "split_dim", split_dim);
  (void)AttrUtils::GetInt(op_desc, "num_split", num_split);
  if (split_dim < 0) {
    split_dim += static_cast<int64_t>(output_dims.size());
  }
  if ((split_dim < 0) || (static_cast<size_t>(split_dim) >= output_dims.size()) || (num_split <= 0)) {
    return GRAPH_PARAM_INVALID;
  }

  output_dims[static_cast<size_t>(split_dim)] /= num_split;
  output_desc.SetShape(GeShape(output_dims));
  output_desc.SetOriginShape(GeShape(output_dims));
  for (size_t i = 0U; i < op_desc->GetOutputsSize(); ++i) {
    *op_desc->MutableOutputDesc(i) = output_desc;
  }
  return GRAPH_SUCCESS;
}

graphStatus ReshapeInfer(Operator &op) {
  auto op_desc = OpDescUtils::GetOpDescFromOperator(op);
  op_desc->SetOpInferDepends({"shape"});

  Tensor shape_tensor;
  op.GetInputConstData("shape", shape_tensor);

  auto shape_desc = op_desc->MutableInputDesc("shape");
  const auto shape_dims = shape_desc->GetShape().GetDims();
  if (shape_dims.empty()) {
    return GRAPH_PARAM_INVALID;
  }

  const auto dim_num = shape_dims[0];
  const auto shape_data = reinterpret_cast<const int64_t *>(shape_tensor.GetData());
  std::vector<int64_t> output_dims;
  output_dims.reserve(static_cast<size_t>(dim_num));
  for (int64_t i = 0; i < dim_num; ++i) {
    output_dims.push_back(shape_data[i]);
  }

  auto output_desc = *op_desc->MutableInputDesc("x");
  output_desc.SetShape(GeShape(output_dims));
  output_desc.SetOriginShape(GeShape(output_dims));
  *op_desc->MutableOutputDesc("y") = output_desc;
  return GRAPH_SUCCESS;
}

class MockPackNotaskPassEnv {
 public:
  MockPackNotaskPassEnv() {
    auto ge_env = GeRunningEnvFaker();
    ge_env.Reset()
        .Install(FakeEngine(kGeLocalEngine).KernelInfoStore(kGeLocalOpStore))
        .Install(FakeEngine(kAiCoreEngine).KernelInfoStore(kAiCoreLib).GraphOptimizer(kAiCoreEngine))
        .Install(FakeEngine("DNN_VM_RTS").KernelInfoStore(kEngineNameRts))
        .Install(FakeOp(DATA).InfoStoreAndBuilder(kGeLocalOpStore))
        .Install(FakeOp(CONSTANTOP).InfoStoreAndBuilder(kGeLocalOpStore))
        .Install(FakeOp(CONSTANT).InfoStoreAndBuilder(kGeLocalOpStore))
        .Install(FakeOp(VARIABLE).InfoStoreAndBuilder(kGeLocalOpStore))
        .Install(FakeOp(SHAPE).InfoStoreAndBuilder(kGeLocalOpStore))
        .Install(FakeOp(IF).InfoStoreAndBuilder(kGeLocalOpStore))
        .Install(FakeOp(PARTITIONEDCALL).InfoStoreAndBuilder(kGeLocalOpStore))
        .Install(FakeOp(NETOUTPUT).InfoStoreAndBuilder(kGeLocalOpStore))
        .Install(FakeOp("PhonyConcat").InfoStoreAndBuilder(kGeLocalOpStore).InferShape(ForwardInfer))
        .Install(FakeOp("PhonySplit").InfoStoreAndBuilder(kGeLocalOpStore).InferShape(ForwardInfer))
        .Install(FakeOp("Identity").InfoStoreAndBuilder(kAiCoreLib).InferShape(ForwardInfer))
        .Install(FakeOp("Pack").InfoStoreAndBuilder(kAiCoreLib).InferShape(PackInfer))
        .Install(FakeOp(BATCHMATMUL).InfoStoreAndBuilder(kAiCoreLib).InferShape(BatchMatMulInfer))
        .Install(FakeOp("SplitD").InfoStoreAndBuilder(kAiCoreLib).InferShape(SplitInfer))
        .Install(FakeOp(RESHAPE)
                     .Inputs({"x", "shape"})
                     .Outputs({"y"})
                     .AttrsDef("axis", 0)
                     .AttrsDef("num_axes", -1)
                     .InfoStoreAndBuilder(kAiCoreLib)
                     .InferShape(ReshapeInfer))
        .Install(FakeOp(SEND).InfoStoreAndBuilder(kEngineNameRts))
        .Install(FakeOp(RECV).InfoStoreAndBuilder(kEngineNameRts))
        .Install(FakeOp(STREAMACTIVE).InfoStoreAndBuilder(kEngineNameRts));
  }

  ~MockPackNotaskPassEnv() {
    GeRunningEnvFaker().InstallDefault();
  }
};

void SetAiCoreEngine(const ComputeGraphPtr &compute_graph, const std::vector<std::string> &node_names) {
  for (const auto &node_name : node_names) {
    const auto node = compute_graph->FindNode(node_name);
    EXPECT_NE(node, nullptr);
    if (node != nullptr) {
      node->GetOpDesc()->SetOpEngineName(kAiCoreEngine);
    }
  }
}
}  // namespace

class PackNotaskPassTest : public testing::Test {
 protected:
  void SetUp() override {
    MockGenerateTask();
  }

  void TearDown() override {
    TearDownForGenerateTask(kAiCoreLib);
  }
};

/*
 * Graph topology under test:
 *
 *   data0[100x256] -> Identity(data_pre0) --\
 *   data1[100x256] -> Identity(data_pre1) ---\
 *   data2[100x256] -> Identity(data_pre2) ----> Pack(pack_data, axis=0) ----\
 *   data3[100x256] -> Identity(data_pre3) ---/   output:[4x100x256]         \
 *                                                                                BatchMatMul
 *   const0[256x192] -> Identity(const_pre0) --\                               /  output:[4x100x192]
 *   const1[256x192] -> Identity(const_pre1) ---\                             /
 *   const2[256x192] -> Identity(const_pre2) ----> Pack(pack_const, axis=0) -/
 *   const3[256x192] -> Identity(const_pre3) ---/   output:[4x256x192]
 *
 *   BatchMatMul -> SplitD(axis=0, num_split=4)
 *                |- y0[1x100x192] -> Reshape0(shape=[100,192]) -> out0[100x192]
 *                |- y1[1x100x192] -> Reshape1(shape=[100,192]) -> out1[100x192]
 *                |- y2[1x100x192] -> Reshape2(shape=[100,192]) -> out2[100x192]
 *                `- y3[1x100x192] -> Reshape3(shape=[100,192]) -> out3[100x192]
 *
 * Identity is inserted before Pack because PackNotaskPass does not optimize Pack fed directly by Data/Const.
 */
TEST_F(PackNotaskPassTest, pack_connect_batch_matmul_split_reshape_success) {
  MockPackNotaskPassEnv mock_env;
  DUMP_GRAPH_WHEN("PreRunAfterBuild");
  auto const_weight = GenerateTensor(DT_FLOAT16, {256, 192});
  auto reshape_shape = MakeShapeTensor({100, 192});

  DEF_GRAPH(g1) {
    auto data0 = OP_CFG(DATA).TensorDesc(FORMAT_ND, DT_FLOAT16, {100, 256}).Build("data0");
    auto data1 = OP_CFG(DATA).TensorDesc(FORMAT_ND, DT_FLOAT16, {100, 256}).Build("data1");
    auto data2 = OP_CFG(DATA).TensorDesc(FORMAT_ND, DT_FLOAT16, {100, 256}).Build("data2");
    auto data3 = OP_CFG(DATA).TensorDesc(FORMAT_ND, DT_FLOAT16, {100, 256}).Build("data3");

    auto const0 = OP_CFG(CONSTANT).Weight(const_weight)
        .TensorDesc(FORMAT_ND, DT_FLOAT16, {256, 192}).InCnt(0).OutCnt(1).Build("const0");
    auto const1 = OP_CFG(CONSTANT).Weight(const_weight)
        .TensorDesc(FORMAT_ND, DT_FLOAT16, {256, 192}).InCnt(0).OutCnt(1).Build("const1");
    auto const2 = OP_CFG(CONSTANT).Weight(const_weight)
        .TensorDesc(FORMAT_ND, DT_FLOAT16, {256, 192}).InCnt(0).OutCnt(1).Build("const2");
    auto const3 = OP_CFG(CONSTANT).Weight(const_weight)
        .TensorDesc(FORMAT_ND, DT_FLOAT16, {256, 192}).InCnt(0).OutCnt(1).Build("const3");

    auto data_pre0 = OP_CFG("Identity").TensorDesc(FORMAT_ND, DT_FLOAT16, {100, 256}).InCnt(1).OutCnt(1).Build("data_pre0");
    auto data_pre1 = OP_CFG("Identity").TensorDesc(FORMAT_ND, DT_FLOAT16, {100, 256}).InCnt(1).OutCnt(1).Build("data_pre1");
    auto data_pre2 = OP_CFG("Identity").TensorDesc(FORMAT_ND, DT_FLOAT16, {100, 256}).InCnt(1).OutCnt(1).Build("data_pre2");
    auto data_pre3 = OP_CFG("Identity").TensorDesc(FORMAT_ND, DT_FLOAT16, {100, 256}).InCnt(1).OutCnt(1).Build("data_pre3");

    auto const_pre0 = OP_CFG("Identity").TensorDesc(FORMAT_ND, DT_FLOAT16, {256, 192}).InCnt(1).OutCnt(1).Build("const_pre0");
    auto const_pre1 = OP_CFG("Identity").TensorDesc(FORMAT_ND, DT_FLOAT16, {256, 192}).InCnt(1).OutCnt(1).Build("const_pre1");
    auto const_pre2 = OP_CFG("Identity").TensorDesc(FORMAT_ND, DT_FLOAT16, {256, 192}).InCnt(1).OutCnt(1).Build("const_pre2");
    auto const_pre3 = OP_CFG("Identity").TensorDesc(FORMAT_ND, DT_FLOAT16, {256, 192}).InCnt(1).OutCnt(1).Build("const_pre3");

    auto pack_data = OP_CFG("Pack")
        .InCnt(kPackInputNum).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT16, {4, 100, 256}).Attr("axis", 0).Attr("N", kPackInputNum)
        .Build(kDataPackNode);
    auto pack_const = OP_CFG("Pack")
        .InCnt(kPackInputNum).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT16, {4, 256, 192}).Attr("axis", 0).Attr("N", kPackInputNum)
        .Build(kConstPackNode);
    auto batch_matmul = OP_CFG(BATCHMATMUL)
        .InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT16, {4, 100, 192}).Build("batch_matmul");
    auto split = OP_CFG("SplitD")
        .InCnt(1).OutCnt(kPackInputNum).TensorDesc(FORMAT_ND, DT_FLOAT16, {1, 100, 192})
        .Attr("split_dim", 0).Attr("num_split", kPackInputNum)
        .Build("split");

    auto shape0 = OP_CFG(CONSTANT).Weight(reshape_shape).TensorDesc(FORMAT_ND, DT_INT64, {2})
        .InCnt(0).OutCnt(1).Build("shape0");
    auto shape1 = OP_CFG(CONSTANT).Weight(reshape_shape).TensorDesc(FORMAT_ND, DT_INT64, {2})
        .InCnt(0).OutCnt(1).Build("shape1");
    auto shape2 = OP_CFG(CONSTANT).Weight(reshape_shape).TensorDesc(FORMAT_ND, DT_INT64, {2})
        .InCnt(0).OutCnt(1).Build("shape2");
    auto shape3 = OP_CFG(CONSTANT).Weight(reshape_shape).TensorDesc(FORMAT_ND, DT_INT64, {2})
        .InCnt(0).OutCnt(1).Build("shape3");

    auto reshape0 = OP_CFG(RESHAPE).InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT16, {100, 192}).Build("reshape0");
    auto reshape1 = OP_CFG(RESHAPE).InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT16, {100, 192}).Build("reshape1");
    auto reshape2 = OP_CFG(RESHAPE).InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT16, {100, 192}).Build("reshape2");
    auto reshape3 = OP_CFG(RESHAPE).InCnt(2).OutCnt(1).TensorDesc(FORMAT_ND, DT_FLOAT16, {100, 192}).Build("reshape3");

    CHAIN(NODE(data0)->NODE(data_pre0)->EDGE(0, 0)->NODE(pack_data));
    CHAIN(NODE(data1)->NODE(data_pre1)->EDGE(0, 1)->NODE(pack_data));
    CHAIN(NODE(data2)->NODE(data_pre2)->EDGE(0, 2)->NODE(pack_data));
    CHAIN(NODE(data3)->NODE(data_pre3)->EDGE(0, 3)->NODE(pack_data));

    CHAIN(NODE(const0)->NODE(const_pre0)->EDGE(0, 0)->NODE(pack_const));
    CHAIN(NODE(const1)->NODE(const_pre1)->EDGE(0, 1)->NODE(pack_const));
    CHAIN(NODE(const2)->NODE(const_pre2)->EDGE(0, 2)->NODE(pack_const));
    CHAIN(NODE(const3)->NODE(const_pre3)->EDGE(0, 3)->NODE(pack_const));

    CHAIN(NODE(pack_data)->EDGE(0, 0)->NODE(batch_matmul));
    CHAIN(NODE(pack_const)->EDGE(0, 1)->NODE(batch_matmul));
    CHAIN(NODE(batch_matmul)->NODE(split));

    CHAIN(NODE(split)->EDGE(0, 0)->NODE(reshape0));
    CHAIN(NODE(shape0)->EDGE(0, 1)->NODE(reshape0));
    CHAIN(NODE(split)->EDGE(1, 0)->NODE(reshape1));
    CHAIN(NODE(shape1)->EDGE(0, 1)->NODE(reshape1));
    CHAIN(NODE(split)->EDGE(2, 0)->NODE(reshape2));
    CHAIN(NODE(shape2)->EDGE(0, 1)->NODE(reshape2));
    CHAIN(NODE(split)->EDGE(3, 0)->NODE(reshape3));
    CHAIN(NODE(shape3)->EDGE(0, 1)->NODE(reshape3));

    ADD_OUTPUT(reshape0, 0);
    ADD_OUTPUT(reshape1, 0);
    ADD_OUTPUT(reshape2, 0);
    ADD_OUTPUT(reshape3, 0);
  };

  auto graph = ToGeGraph(g1);
  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);
  ASSERT_NE(compute_graph, nullptr);
  SetAiCoreEngine(compute_graph, {kDataPackNode, kConstPackNode,
                                  "data_pre0", "data_pre1", "data_pre2", "data_pre3",
                                  "const_pre0", "const_pre1", "const_pre2", "const_pre3",
                                  "batch_matmul", "split", "reshape0", "reshape1", "reshape2", "reshape3"});

  auto pack_data_node = compute_graph->FindNode(kDataPackNode);
  auto pack_const_node = compute_graph->FindNode(kConstPackNode);
  ASSERT_NE(pack_data_node, nullptr);
  ASSERT_NE(pack_const_node, nullptr);

  // Keep the const-side Pack node in graph and explicitly enable O3 so PackNotaskPass is exercised stably.
  std::map<AscendString, AscendString> options = {
      {ge::OO_LEVEL, "O3"},
      {ge::OO_CONSTANT_FOLDING, "false"}
  };
  Session session(options);
  ASSERT_EQ(session.AddGraph(1, graph, options), SUCCESS);

  std::vector<InputTensorInfo> inputs;
  ASSERT_EQ(session.BuildGraph(1, inputs), SUCCESS);
  CHECK_GRAPH(PreRunAfterBuild) {
    for (const auto &node_name : {kDataPackNode, kConstPackNode}) {
      const auto node = graph->FindNode(node_name);
      ASSERT_NE(node, nullptr);
      const auto op_desc = node->GetOpDesc();
      ASSERT_NE(op_desc, nullptr);

      bool notask = false;
      bool output_reuse_input = false;
      bool nopadding_continuous_input = false;
      int64_t reuse_input_dim = -1;
      EXPECT_TRUE(AttrUtils::GetBool(op_desc, ATTR_NAME_NOTASK, notask));
      EXPECT_TRUE(AttrUtils::GetBool(op_desc, ATTR_NAME_OUTPUT_REUSE_INPUT, output_reuse_input));
      EXPECT_TRUE(AttrUtils::GetBool(op_desc, ATTR_NAME_NOPADDING_CONTINUOUS_INPUT, nopadding_continuous_input));
      EXPECT_TRUE(AttrUtils::GetInt(op_desc, ATTR_NAME_REUSE_INPUT_ON_DIM_INDEX, reuse_input_dim));

      EXPECT_TRUE(notask);
      EXPECT_TRUE(output_reuse_input);
      EXPECT_TRUE(nopadding_continuous_input);
      EXPECT_EQ(reuse_input_dim, 0);

      for (const auto &input_anchor : node->GetAllInDataAnchors()) {
        ASSERT_NE(input_anchor, nullptr);
        const auto peer_out_anchor = input_anchor->GetPeerOutAnchor();
        ASSERT_NE(peer_out_anchor, nullptr);
        const auto peer_node = peer_out_anchor->GetOwnerNode();
        ASSERT_NE(peer_node, nullptr);
        const auto output_tensor_desc = peer_node->GetOpDesc()->MutableOutputDesc(peer_out_anchor->GetIdx());
        ASSERT_NE(output_tensor_desc, nullptr);

        bool can_reuse = true;
        EXPECT_TRUE(AttrUtils::GetBool(output_tensor_desc, "can_reused_for_pack_optimize", can_reuse));
        EXPECT_FALSE(can_reuse);
      }
    }
  };
}
}  // namespace ge
