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
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "attribute_group/attr_group_symbolic_desc.h"
#include "pattern_fusion_utils.h"
#include "framework/common/types.h"

namespace ge {
using namespace pattern_fusion;

namespace {
const std::unordered_set<std::string> kTransposeOpTypes = {"Transpose", "TransposeD"};
const char_t *const kZerosLike = "ZerosLike";
const char_t *const kFill = "Fill";
const char_t *const kBroadcastTo = "BroadcastTo";

// 更新节点shape和符号化shape
void UpdateNodeShapeAndSymbolShape(const NodePtr &node, const NodePtr &transpose_node) {
  const auto &transpose_output_shape = transpose_node->GetOpDesc()->GetOutputDesc(0U).GetShape();
  auto output_desc = node->GetOpDesc()->MutableOutputDesc(0U);
  output_desc->SetShape(transpose_output_shape);
  output_desc->SetOriginShape(transpose_output_shape);

  const auto &transpose_symbol_shape = GetNodeSymbolShape(transpose_node);
  if (!transpose_symbol_shape.GetDims().empty()) {
    auto sym_attr = output_desc->GetOrCreateAttrsGroup<SymbolicDescAttr>();
    if (sym_attr != nullptr) {
      sym_attr->symbolic_tensor.MutableOriginSymbolShape() = transpose_symbol_shape;
    }
  }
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
  // 初始化 SymbolicDescAttr（lowering 需要）
  auto sym_attr = tensor_desc->GetOrCreateAttrsGroup<SymbolicDescAttr>();
  GE_ASSERT_NOTNULL(sym_attr);

  GeTensorPtr tensor = ComGraphMakeShared<GeTensor>(*tensor_desc, data, data_size);
  GE_ASSERT_NOTNULL(tensor);
  GE_ASSERT_TRUE(AttrUtils::SetTensor(op_desc, "value", tensor));

  return graph->AddNode(op_desc);
}

NodePtr CreateBroadcastToNode(const ComputeGraphPtr &graph, const std::string &name,
                              const NodePtr &value_node, const NodePtr &shape_node,
                              const GeShape &output_shape, DataType dtype) {
  auto brc_op = ge::OperatorFactory::CreateOperator(name.c_str(), kBroadcastTo);
  auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(brc_op);
  GE_ASSERT_NOTNULL(op_desc);

  // 设置输入描述符（复制源节点的完整属性，包含 SymbolicDescAttr）
  GE_ASSERT_SUCCESS(op_desc->UpdateInputDesc(0U, value_node->GetOpDesc()->GetOutputDesc(0U)));
  GE_ASSERT_SUCCESS(op_desc->UpdateInputDesc(1U, shape_node->GetOpDesc()->GetOutputDesc(0U)));

  // 设置输出描述符
  GeTensorDesc output_tensor_desc;
  output_tensor_desc.SetShape(output_shape);
  output_tensor_desc.SetOriginShape(output_shape);
  output_tensor_desc.SetDataType(dtype);
  output_tensor_desc.SetOriginDataType(dtype);
  output_tensor_desc.SetFormat(FORMAT_ND);
  output_tensor_desc.SetOriginFormat(FORMAT_ND);
  // 初始化 SymbolicDescAttr（即使为空也需要创建）
  auto sym_attr = output_tensor_desc.GetOrCreateAttrsGroup<SymbolicDescAttr>();
  GE_ASSERT_NOTNULL(sym_attr);
  GE_ASSERT_SUCCESS(op_desc->UpdateOutputDesc(0U, output_tensor_desc));

  auto brc_node = graph->AddNode(op_desc);
  GE_ASSERT_NOTNULL(brc_node);

  // 连接边
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(value_node->GetOutDataAnchor(0U), brc_node->GetInDataAnchor(0U)));
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(shape_node->GetOutDataAnchor(0U), brc_node->GetInDataAnchor(1U)));

  return brc_node;
}

// 将 ZerosLike + Transpose 替换为 Constant + BroadcastTo
graphStatus ReplaceZerosLikeWithTranspose(const ComputeGraphPtr &graph,
                                          const NodePtr &transpose_node,
                                          const NodePtr &zeros_like_node,
                                          bool &changed) {
  const auto &transpose_output_shape = transpose_node->GetOpDesc()->GetOutputDesc(0U).GetShape();
  const auto &transpose_symbol_shape = GetNodeSymbolShape(transpose_node);
  const auto &input_dtype = zeros_like_node->GetOpDesc()->GetOutputDesc(0U).GetDataType();
  const std::string &base_name = zeros_like_node->GetName();

  // 1. 创建标量常量节点（值为 0）
  std::vector<uint8_t> zero_data(GetSizeByDataType(input_dtype), 0);
  auto value_node = ::CreateConstantNode(graph, base_name + "_const_value",
                                         GeShape(), input_dtype,
                                         zero_data.data(), zero_data.size());
  GE_ASSERT_NOTNULL(value_node);

  // 2. 创建 shape 常量节点
  std::vector<int32_t> shape_int32(transpose_output_shape.GetDims().begin(),
                                   transpose_output_shape.GetDims().end());
  auto shape_node = ::CreateConstantNode(graph, base_name + "_const_shape",
                                         GeShape({static_cast<int64_t>(shape_int32.size())}),
                                         DT_INT32,
                                         reinterpret_cast<const uint8_t *>(shape_int32.data()),
                                         shape_int32.size() * sizeof(int32_t));
  GE_ASSERT_NOTNULL(shape_node);

  // 3. 创建 BroadcastTo 节点
  auto brc_to_node = CreateBroadcastToNode(graph, base_name + "_broadcast_to",
                                           value_node, shape_node, transpose_output_shape, input_dtype);
  GE_ASSERT_NOTNULL(brc_to_node);

  // 4. 更新符号化 shape
  if (!transpose_symbol_shape.GetDims().empty()) {
    auto output_desc = brc_to_node->GetOpDesc()->MutableOutputDesc(0U);
    GE_ASSERT_NOTNULL(output_desc);
    auto sym_attr = output_desc->GetOrCreateAttrsGroup<SymbolicDescAttr>();
    if (sym_attr != nullptr) {
      sym_attr->symbolic_tensor.MutableOriginSymbolShape() = transpose_symbol_shape;
    }
  }

  // 5. 替换原有节点的输出边
  GE_ASSERT_SUCCESS(GraphUtils::ReplaceNodeAnchors(brc_to_node, transpose_node, {}, {0U}));

  // 6. 删除原有节点
  GE_ASSERT_GRAPH_SUCCESS(graph->RemoveNode(transpose_node));
  GE_ASSERT_GRAPH_SUCCESS(graph->RemoveNode(zeros_like_node));

  changed = true;
  return GRAPH_SUCCESS;
}

graphStatus EliminateFillWithTranspose(const ComputeGraphPtr &graph, const NodePtr &transpose_node,
                                       const NodePtr &fill_node, bool &changed) {
  // 更新 Fill 的输出 shape 为 Transpose 的输出 shape
  UpdateNodeShapeAndSymbolShape(fill_node, transpose_node);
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
  GE_CHECK_NOTNULL(input_node);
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
  GE_CHECK_NOTNULL(graph);

  // 收集所有 Transpose 节点
  std::vector<NodePtr> transpose_nodes;
  for (auto &node: graph->GetDirectNode()) {
    GE_CHECK_NOTNULL(node);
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
