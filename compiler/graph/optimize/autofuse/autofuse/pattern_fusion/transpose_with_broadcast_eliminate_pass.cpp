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

namespace ge {
using namespace pattern_fusion;
namespace {
const std::unordered_set<std::string> kTransposeOpTypes = {"Transpose", "TransposeD"};
const std::unordered_set<std::string> kScalarBroadcastOpTypes = {"ZerosLike", "OnesLike"};
const std::string kFillOpType = "Fill";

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

// 创建标量 Constant 节点
NodePtr CreateScalarConstantNode(const ComputeGraphPtr &graph, const std::string &name,
                                 float value, DataType dtype) {
  auto const_op = ge::OperatorFactory::CreateOperator(name.c_str(), "Constant");
  const_op.BreakConnect();
  auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(const_op);
  GE_ASSERT_NOTNULL(op_desc);

  auto tensor_desc = op_desc->MutableOutputDesc(0U);
  GE_ASSERT_NOTNULL(tensor_desc);
  tensor_desc->SetShape(GeShape());  // 标量
  tensor_desc->SetOriginShape(GeShape());
  tensor_desc->SetDataType(dtype);
  tensor_desc->SetOriginDataType(dtype);
  tensor_desc->SetFormat(FORMAT_ND);
  tensor_desc->SetOriginFormat(FORMAT_ND);

  GeTensorPtr tensor = ComGraphMakeShared<GeTensor>(*tensor_desc,
      reinterpret_cast<uint8_t *>(&value), sizeof(float));
  GE_ASSERT_NOTNULL(tensor);
  GE_ASSERT_TRUE(AttrUtils::SetTensor(op_desc, "value", tensor));

  return graph->AddNode(op_desc);
}

// 创建 shape 常量节点
NodePtr CreateShapeConstantNode(const ComputeGraphPtr &graph, const std::string &name,
                                const std::vector<int64_t> &shape) {
  auto const_op = ge::OperatorFactory::CreateOperator(name.c_str(), "Constant");
  const_op.BreakConnect();
  auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(const_op);
  GE_ASSERT_NOTNULL(op_desc);

  auto tensor_desc = op_desc->MutableOutputDesc(0U);
  GE_ASSERT_NOTNULL(tensor_desc);
  tensor_desc->SetShape(GeShape({static_cast<int64_t>(shape.size())}));
  tensor_desc->SetOriginShape(GeShape({static_cast<int64_t>(shape.size())}));
  tensor_desc->SetDataType(DT_INT32);
  tensor_desc->SetOriginDataType(DT_INT32);
  tensor_desc->SetFormat(FORMAT_ND);
  tensor_desc->SetOriginFormat(FORMAT_ND);

  std::vector<int32_t> shape_int32(shape.begin(), shape.end());
  GeTensorPtr tensor = ComGraphMakeShared<GeTensor>(*tensor_desc,
      reinterpret_cast<const uint8_t *>(shape_int32.data()), shape_int32.size() * sizeof(int32_t));
  GE_ASSERT_NOTNULL(tensor);
  GE_ASSERT_TRUE(AttrUtils::SetTensor(op_desc, "value", tensor));

  return graph->AddNode(op_desc);
}

// 创建 BroadcastTo 节点
NodePtr CreateBroadcastToNode(const ComputeGraphPtr &graph, const std::string &name,
                              const NodePtr &value_node, const NodePtr &shape_node,
                              const GeShape &output_shape, DataType dtype) {
  auto brc_op = ge::OperatorFactory::CreateOperator(name.c_str(), "BroadcastTo");
  brc_op.BreakConnect();
  auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(brc_op);
  GE_ASSERT_NOTNULL(op_desc);

  // 设置输入输出描述
  auto value_input_desc = op_desc->MutableInputDesc(0U);
  GE_ASSERT_NOTNULL(value_input_desc);
  *value_input_desc = value_node->GetOpDesc()->GetOutputDesc(0U);

  auto shape_input_desc = op_desc->MutableInputDesc(1U);
  GE_ASSERT_NOTNULL(shape_input_desc);
  *shape_input_desc = shape_node->GetOpDesc()->GetOutputDesc(0U);

  auto output_desc = op_desc->MutableOutputDesc(0U);
  GE_ASSERT_NOTNULL(output_desc);
  output_desc->SetShape(output_shape);
  output_desc->SetOriginShape(output_shape);
  output_desc->SetDataType(dtype);
  output_desc->SetOriginDataType(dtype);
  output_desc->SetFormat(FORMAT_ND);
  output_desc->SetOriginFormat(FORMAT_ND);

  auto brc_node = graph->AddNode(op_desc);

  // 连接边
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(value_node->GetOutDataAnchor(0U), brc_node->GetInDataAnchor(0U)));
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(shape_node->GetOutDataAnchor(0U), brc_node->GetInDataAnchor(1U)));

  return brc_node;
}

// 更新节点的符号化 shape
graphStatus UpdateSymbolShape(const NodePtr &node, const gert::SymbolShape &symbol_shape) {
  auto output_desc = node->GetOpDesc()->MutableOutputDesc(0U);
  GE_ASSERT_NOTNULL(output_desc);
  auto sym_attr = output_desc->GetOrCreateAttrsGroup<SymbolicDescAttr>();
  if (sym_attr != nullptr && !symbol_shape.GetDims().empty()) {
    sym_attr->symbolic_tensor.MutableOriginSymbolShape() = symbol_shape;
  }
  return GRAPH_SUCCESS;
}

// 将 ZerosLike/OnesLike + Transpose 替换为 Constant + BroadcastTo
graphStatus ReplaceScalarBroadcastWithConstAndBroadcastTo(const ComputeGraphPtr &graph,
                                                          NodePtr &transpose_node,
                                                          const NodePtr &brc_node,
                                                          bool is_zeros_like,
                                                          bool &changed) {
  const auto &transpose_output_shape = transpose_node->GetOpDesc()->GetOutputDesc(0U).GetShape();
  const auto &transpose_symbol_shape = GetNodeSymbolShape(transpose_node);

  // 获取原始 dtype
  const auto &brc_dtype = brc_node->GetOpDesc()->GetOutputDesc(0U).GetDataType();

  // 1. 创建标量常量节点
  const std::string value_node_name = brc_node->GetName() + "_const_value";
  float const_value = is_zeros_like ? 0.0f : 1.0f;
  auto value_node = CreateScalarConstantNode(graph, value_node_name, const_value, brc_dtype);
  GE_ASSERT_NOTNULL(value_node);

  // 2. 创建 shape 常量节点
  const std::string shape_node_name = brc_node->GetName() + "_const_shape";
  auto shape_node = CreateShapeConstantNode(graph, shape_node_name, transpose_output_shape.GetDims());
  GE_ASSERT_NOTNULL(shape_node);

  // 3. 创建 BroadcastTo 节点
  const std::string brc_to_name = brc_node->GetName() + "_broadcast_to";
  auto brc_to_node = CreateBroadcastToNode(graph, brc_to_name, value_node, shape_node,
                                           transpose_output_shape, brc_dtype);
  GE_ASSERT_NOTNULL(brc_to_node);

  // 4. 更新符号化 shape
  GE_ASSERT_SUCCESS(UpdateSymbolShape(brc_to_node, transpose_symbol_shape));

  // 5. 替换原有节点的输出边
  GE_ASSERT_SUCCESS(GraphUtils::ReplaceNodeAnchors(brc_to_node, transpose_node, {}, {0U}));

  // 6. 移动控制边
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::MoveInCtrlEdges(brc_node, brc_to_node));
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::MoveOutCtrlEdges(transpose_node, brc_to_node));

  // 7. 删除原有节点
  GE_ASSERT_GRAPH_SUCCESS(graph->RemoveNode(transpose_node));
  GE_ASSERT_GRAPH_SUCCESS(graph->RemoveNode(brc_node));

  changed = true;
  return GRAPH_SUCCESS;
}

// Fill + Transpose 消除（当前仅支持scalar value）- 保持原有逻辑
graphStatus EliminateFillWithTranspose(const ComputeGraphPtr &graph, const NodePtr &transpose_node,
                                       const NodePtr &fill_node, bool &changed) {
  // 获取value的shape
  const auto &fill_inputs = fill_node->GetInDataNodes();
  if (fill_inputs.size() < 2UL) {
    return GRAPH_SUCCESS;
  }

  auto value_node = fill_inputs.at(1U);
  const auto &value_shape = value_node->GetOpDesc()->GetOutputDesc(0U).GetShape();
  const auto &value_dims = value_shape.GetDims();

  // 只支持value是标量或者1dtensor的情况
  if (!value_dims.empty() && !(value_dims.size() == 1UL)) {
    // value是张量，暂不支持
    return GRAPH_SUCCESS;
  }

  UpdateNodeShapeAndSymbolShape(fill_node, transpose_node);
  GE_ASSERT_SUCCESS(GraphUtils::IsolateNode(transpose_node, {0U}), "Failed to isolate transpose node %s",
                    transpose_node->GetName().c_str());
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveJustNode(graph, transpose_node), "Failed to remove transpose node %s",
                          transpose_node->GetName().c_str());
  changed = true;
  return GRAPH_SUCCESS;
}

}  // namespace

graphStatus TransposeWithBroadcastEliminatePass::Run(const ComputeGraphPtr &graph, bool &changed) {
  GE_CHECK_NOTNULL(graph);

  for (auto &transpose_node : graph->GetDirectNode()) {
    GE_ASSERT_NOTNULL(transpose_node, "Transpose node is null");

    // 检查是否为Transpose类型
    if (kTransposeOpTypes.find(transpose_node->GetType()) == kTransposeOpTypes.end()) {
      continue;
    }

    auto brc_node = transpose_node->GetInDataNodes().at(0U);
    GE_ASSERT_NOTNULL(brc_node, "Input node of transpose %s is null", transpose_node->GetName().c_str());
    const auto &brc_type = brc_node->GetType();

    // 处理ScalarBroadcast类型 (ZerosLike, OnesLike)
    if (kScalarBroadcastOpTypes.find(brc_type) != kScalarBroadcastOpTypes.end()) {
      bool is_zeros_like = (brc_type == "ZerosLike");
      GE_ASSERT_SUCCESS(ReplaceScalarBroadcastWithConstAndBroadcastTo(graph, transpose_node, brc_node,
                                                                        is_zeros_like, changed),
                        "Failed to replace %s with Constant + BroadcastTo for transpose %s", brc_type.c_str(),
                        transpose_node->GetName().c_str());
      GELOGD("TransposeWithBroadcastEliminatePass: replaced %s + Transpose[%s] with Constant + BroadcastTo",
             brc_type.c_str(), transpose_node->GetName().c_str());
      continue;
    }

    // 处理 Fill 类型（仅支持 scalar value）
    if (brc_type == kFillOpType) {
      bool single_changed = false;
      GE_ASSERT_SUCCESS(EliminateFillWithTranspose(graph, transpose_node, brc_node, single_changed),
                        "Failed to eliminate Fill with transpose %s", transpose_node->GetName().c_str());

      if (single_changed) {
        changed = true;
        GELOGD("TransposeWithBroadcastEliminatePass: eliminated Fill + Transpose[%s]",
               transpose_node->GetName().c_str());
      }
    }
  }

  return GRAPH_SUCCESS;
}

}  // namespace ge
