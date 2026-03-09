/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "transpose_with_broadcast_eliminate_pass.h"
#include "common/checker.h"
#include "debug/ge_util.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/operator_reg.h"
#include "graph/ge_tensor.h"
#include "utils/autofuse_utils.h"

namespace ge {
namespace {
const std::unordered_set<std::string> kTransposeOpTypes = {"Transpose", "TransposeD"};
const char_t *const kZerosLike = "ZerosLike";
const char_t *const kFill = "Fill";
const char_t *const kBroadcastTo = "BroadcastTo";

// 更新节点 shape（不处理符号化 shape，因为此 Pass 在符号化推导之前执行）
void UpdateNodeShape(const NodePtr &node, const NodePtr &transpose_node) {
  const auto &transpose_output_shape = transpose_node->GetOpDesc()->GetOutputDesc(0U).GetShape();
  auto output_desc = node->GetOpDesc()->MutableOutputDesc(0U);
  output_desc->SetShape(transpose_output_shape);
  output_desc->SetOriginShape(transpose_output_shape);
}

// 创建 Constant 节点
NodePtr CreateConstantNode(const ComputeGraphPtr &graph, const std::string &name,
                           const GeShape &shape, DataType dtype,
                           const uint8_t *data, size_t data_size) {
  auto const_op = ge::OperatorFactory::CreateOperator(name.c_str(), "Constant");
  const_op.BreakConnect();
  auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(const_op);
  GE_ASSERT_NOTNULL(op_desc);

  auto tensor_desc = op_desc->MutableOutputDesc(0U);
  GE_ASSERT_NOTNULL(tensor_desc);
  tensor_desc->SetShape(shape);
  tensor_desc->SetOriginShape(shape);
  tensor_desc->SetDataType(dtype);
  tensor_desc->SetOriginDataType(dtype);
  tensor_desc->SetFormat(FORMAT_ND);
  tensor_desc->SetOriginFormat(FORMAT_ND);

  GeTensorPtr tensor = ge::ComGraphMakeShared<GeTensor>(*tensor_desc, data, data_size);
  GE_ASSERT_NOTNULL(tensor);
  GE_ASSERT_TRUE(AttrUtils::SetTensor(op_desc, "value", tensor));

  return graph->AddNode(op_desc);
}

NodePtr CreateBroadcastToNode(const ComputeGraphPtr &graph, const std::string &name,
                              const NodePtr &value_node, const NodePtr &shape_node,
                              const GeShape &output_shape, DataType dtype) {
  auto op_desc = std::make_shared<ge::OpDesc>(name, kBroadcastTo);
  GE_ASSERT_NOTNULL(op_desc);

  GE_ASSERT_SUCCESS(op_desc->AddInputDesc("x", value_node->GetOpDesc()->GetOutputDesc(0U)));
  GE_ASSERT_SUCCESS(op_desc->AddInputDesc("shape", shape_node->GetOpDesc()->GetOutputDesc(0U)));

  GeTensorDesc output_tensor_desc;
  output_tensor_desc.SetShape(output_shape);
  output_tensor_desc.SetOriginShape(output_shape);
  output_tensor_desc.SetDataType(dtype);
  output_tensor_desc.SetOriginDataType(dtype);
  output_tensor_desc.SetFormat(FORMAT_ND);
  output_tensor_desc.SetOriginFormat(FORMAT_ND);
  GE_ASSERT_SUCCESS(op_desc->AddOutputDesc("y", output_tensor_desc));

  auto brc_node = graph->AddNode(op_desc);
  GE_ASSERT_NOTNULL(brc_node);
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(value_node->GetOutDataAnchor(0U), brc_node->GetInDataAnchor(0U)));
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(shape_node->GetOutDataAnchor(0U), brc_node->GetInDataAnchor(1U)));

  return brc_node;
}

// 将 ZerosLike + Transpose 替换为 Constant + BroadcastTo
graphStatus ReplaceZerosLikeWithTranspose(const ComputeGraphPtr &graph,
                                          const NodePtr &transpose_node,
                                          const NodePtr &zeros_like_node,
                                          bool &changed) {
  const GeShape transpose_output_shape = transpose_node->GetOpDesc()->GetOutputDesc(0U).GetShape();
  const auto &input_dtype = zeros_like_node->GetOpDesc()->GetOutputDesc(0U).GetDataType();
  const std::string &base_name = zeros_like_node->GetName();

  auto dtype_size = GetSizeByDataType(input_dtype);
  if (dtype_size <= 0) {
    GELOGW("Invalid dtype %d for ZerosLike node %s, size=%d", input_dtype, base_name.c_str(), dtype_size);
    return GRAPH_FAILED;
  }

  // 1. 创建标量常量节点（值为 0）
  std::vector<uint8_t> zero_data(dtype_size, 0);
  auto value_node = CreateConstantNode(graph, base_name + "_const_value",
                                       GeShape(), input_dtype,
                                       zero_data.data(), zero_data.size());
  GE_ASSERT_NOTNULL(value_node);

  // 2. 创建 shape 常量节点
  const auto &dims = transpose_output_shape.GetDims();
  std::vector<int32_t> shape_int32(dims.begin(), dims.end());
  auto shape_node = CreateConstantNode(graph, base_name + "_const_shape",
                                       GeShape({static_cast<int64_t>(shape_int32.size())}),
                                       DT_INT32,
                                       reinterpret_cast<const uint8_t *>(shape_int32.data()),
                                       shape_int32.size() * sizeof(int32_t));
  GE_ASSERT_NOTNULL(shape_node);
  // 3. 创建 BroadcastTo 节点
  auto brc_to_node = CreateBroadcastToNode(graph, base_name + "_broadcast_to",
                                           value_node, shape_node, transpose_output_shape, input_dtype);
  GE_ASSERT_NOTNULL(brc_to_node);

  // 4. 替换 transpose_node 的输出边到 brc_to_node（移动输出关系）
  GE_ASSERT_SUCCESS(GraphUtils::ReplaceNodeAnchors(brc_to_node, transpose_node, {}, {0U}),
                    "Failed to replace anchors for transpose node %s", transpose_node->GetNamePtr());
  // 5. 移除旧的 transpose_node 和 zeros_like_node
  GE_ASSERT_SUCCESS(GraphUtils::IsolateNode(transpose_node, {0U}),
                    "Failed to isolate transpose node %s", transpose_node->GetNamePtr());
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveJustNode(graph, transpose_node),
                          "Failed to remove transpose node %s", transpose_node->GetNamePtr());

  GE_ASSERT_SUCCESS(GraphUtils::IsolateNode(zeros_like_node, {0U}),
                    "Failed to isolate zeros_like node %s", zeros_like_node->GetNamePtr());
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveJustNode(graph, zeros_like_node),
                          "Failed to remove zeros_like node %s", zeros_like_node->GetNamePtr());

  changed = true;
  return GRAPH_SUCCESS;
}

graphStatus EliminateFillWithTranspose(const ComputeGraphPtr &graph, const NodePtr &transpose_node,
                                       const NodePtr &fill_node, bool &changed) {
  // 更新 Fill 的输出 shape 为 Transpose 的输出 shape
  UpdateNodeShape(fill_node, transpose_node);
  GE_ASSERT_SUCCESS(GraphUtils::IsolateNode(transpose_node, {0U}), "Failed to isolate transpose node %s",
                    transpose_node->GetNamePtr());
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveJustNode(graph, transpose_node), "Failed to remove transpose node %s",
                          transpose_node->GetNamePtr());
  changed = true;
  return GRAPH_SUCCESS;
}
} // namespace

// 处理 Fill + Transpose 优化
static graphStatus ProcessFillWithTranspose(const ComputeGraphPtr &graph, const NodePtr &transpose_node,
                                            const NodePtr &fill_node, bool &changed) {
  const auto &fill_inputs = fill_node->GetInDataNodes();
  if (fill_inputs.size() < 2UL) {
    return GRAPH_SUCCESS;
  }

  auto value_node = fill_inputs.at(1U);
  const auto &value_shape = value_node->GetOpDesc()->GetOutputDesc(0U).GetShape();
  const auto &value_dims = value_shape.GetDims();
  if (!value_dims.empty() && value_dims != std::vector<int64_t>{1}) {
    return GRAPH_SUCCESS;
  }

  GE_ASSERT_SUCCESS(EliminateFillWithTranspose(graph, transpose_node, fill_node, changed),
                    "Failed to eliminate Fill with transpose %s", transpose_node->GetNamePtr());
  GELOGD("TransposeWithBroadcastEliminatePass: eliminated Fill + Transpose[%s]",
         transpose_node->GetNamePtr());
  return GRAPH_SUCCESS;
}

static graphStatus TryOptimizeTranspose(const ComputeGraphPtr &graph, const NodePtr &transpose_node, bool &changed) {
  auto input_nodes = transpose_node->GetInDataNodes();
  if (input_nodes.empty()) {
    return GRAPH_SUCCESS;
  }

  const auto &input_node = input_nodes.at(0U);
  GE_ASSERT_NOTNULL(input_node);
  if (input_node->GetOutDataNodesSize() != 1UL) {
    return GRAPH_SUCCESS;
  }
  const auto &input_type = input_node->GetType();
  if (input_type == kZerosLike) {
    GE_ASSERT_GRAPH_SUCCESS(ReplaceZerosLikeWithTranspose(graph, transpose_node, input_node, changed));
    GELOGD("TransposeWithBroadcastEliminatePass: replaced ZerosLike + Transpose[%s] with Constant + BroadcastTo",
           transpose_node->GetNamePtr());
    return GRAPH_SUCCESS;
  }

  // 处理 Fill 类型
  if (input_type == kFill) {
    ProcessFillWithTranspose(graph, transpose_node, input_node, changed);
  }

  return GRAPH_SUCCESS;
}

graphStatus TransposeWithBroadcastEliminatePass::Run(const ComputeGraphPtr &graph, bool &changed) {
  GE_ASSERT_NOTNULL(graph);

  // 收集所有 Transpose 节点
  std::vector<NodePtr> transpose_nodes;
  for (auto &node: graph->GetDirectNode()) {
    GE_ASSERT_NOTNULL(node);
    if (kTransposeOpTypes.find(node->GetType()) != kTransposeOpTypes.end()) {
      transpose_nodes.push_back(node);
    }
  }

  for (auto &transpose_node: transpose_nodes) {
    GE_ASSERT_GRAPH_SUCCESS(TryOptimizeTranspose(graph, transpose_node, changed));
  }

  return GRAPH_SUCCESS;
}
} // namespace ge
