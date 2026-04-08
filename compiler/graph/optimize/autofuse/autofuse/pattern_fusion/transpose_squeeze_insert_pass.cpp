/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "transpose_squeeze_insert_pass.h"
#include "common/checker.h"
#include "debug/ge_util.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/operator_reg.h"
#include "graph/ge_tensor.h"
#include "utils/autofuse_utils.h"
#include "attribute_group/attr_group_symbolic_desc.h"

namespace ge {
namespace {
constexpr const char *const kTranspose = "Transpose";
constexpr const char *const kTransposeD = "TransposeD";
constexpr const char *const kSqueeze = "Squeeze";
constexpr const char *const kAttrNameAxis = "axes";
constexpr uint32_t kTransposeInputX = 0U;
constexpr uint32_t kTransposeInputPerm = 1U;
constexpr uint32_t kSqueezeInputX = 0U;
constexpr uint32_t kSqueezeOutputY = 0U;

// 判断是否为大小为1的维度（支持符号化）
bool IsDimSizeOne(const ge::Expression &dim_expr, int64_t &hint_value) {
  if (dim_expr.GetHint(hint_value)) {
    return hint_value == 1;
  }
  return false;
}
}  // namespace

bool TransposeSqueezeInsertPass::GetSqueezeAxes(const NodePtr &transpose_node,
                                                std::vector<int64_t> &squeeze_axes,
                                                GeShape &squeeze_output_shape) {
  GE_ASSERT_NOTNULL(transpose_node);
  auto op_desc = transpose_node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);

  auto input_desc = op_desc->MutableInputDesc(kTransposeInputX);
  GE_ASSERT_NOTNULL(input_desc);

  squeeze_axes.clear();
  squeeze_output_shape = input_desc->GetShape();

  // 检查是否有维度大小为1的轴（静态shape或符号化信息中）
  const auto &input_shape = input_desc->GetShape();
  if (input_shape.GetDimNum() == 0) {
    return false;
  }

  bool has_dim_one = false;
  std::vector<int64_t> new_shape_dims;

  // 检查静态shape
  for (size_t i = 0; i < input_shape.GetDimNum(); ++i) {
    if (input_shape.GetDim(i) == 1) {
      has_dim_one = true;
    } else if (input_shape.GetDim(i) != -1) {  // -1表示未知维度
      new_shape_dims.emplace_back(input_shape.GetDim(i));
    } else {
      // 未知维度，保留为-1（运行时squeeze可能会删除它如果值为1）
      new_shape_dims.emplace_back(-1);
    }
  }

  // 检查符号化信息
  auto sym_attr = input_desc->GetAttrsGroup<SymbolicDescAttr>();
  if (sym_attr != nullptr && !has_dim_one) {
    const auto &symbolic_shape = sym_attr->symbolic_tensor.GetOriginSymbolShape();
    for (size_t i = 0; i < symbolic_shape.GetDimNum(); ++i) {
      int64_t hint_val = 0;
      if (IsDimSizeOne(symbolic_shape.GetDim(i), hint_val)) {
        has_dim_one = true;
        break;
      }
    }
  }

  // 如果有维度为1的轴，返回true（squeeze_axes为空，让Squeeze自动处理）
  if (has_dim_one) {
    // 由于不指定axes，无法精确知道输出shape，设置为未知shape
    // 使用最小可能维度数（假设所有-1的维度都可能被删除）
    squeeze_output_shape = GeShape(new_shape_dims);
    return true;
  }

  return false;
}

std::vector<int64_t> TransposeSqueezeInsertPass::AdjustPermAfterSqueeze(
    const std::vector<int64_t> &original_perm,
    const std::vector<int64_t> &squeeze_axes) {
  std::vector<int64_t> adjusted_perm;
  std::set<int64_t> squeeze_set(squeeze_axes.begin(), squeeze_axes.end());

  // 遍历原始perm，跳过被squeeze的轴，重新映射剩余轴的位置
  for (const auto &perm_val : original_perm) {
    if (squeeze_set.find(perm_val) != squeeze_set.end()) {
      // 该轴被squeeze掉了，跳过
      continue;
    }

    // 计算该轴在squeeze后的新位置
    // 新位置 = 原位置之前有多少轴没被squeeze
    int64_t new_pos = 0;
    for (int64_t old_pos = 0; old_pos < perm_val; ++old_pos) {
      if (squeeze_set.find(old_pos) == squeeze_set.end()) {
        ++new_pos;
      }
    }
    adjusted_perm.emplace_back(new_pos);
  }

  return adjusted_perm;
}

NodePtr TransposeSqueezeInsertPass::CreateSqueezeNode(const ComputeGraphPtr &graph,
                                                      const NodePtr &transpose_node,
                                                      const std::vector<int64_t> &squeeze_axes,
                                                      const GeShape &output_shape) {
  GE_ASSERT_NOTNULL(graph);
  GE_ASSERT_NOTNULL(transpose_node);

  const std::string squeeze_name = transpose_node->GetName() + "_squeeze";
  auto squeeze_op = ge::OperatorFactory::CreateOperator(squeeze_name.c_str(), kSqueeze);
  squeeze_op.BreakConnect();

  auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(squeeze_op);
  GE_ASSERT_NOTNULL(op_desc);

  // 设置输入描述
  auto transpose_input_desc = transpose_node->GetOpDesc()->GetInputDesc(kTransposeInputX);
  auto input_tensor_desc = op_desc->MutableInputDesc(0U);
  GE_ASSERT_NOTNULL(input_tensor_desc);
  input_tensor_desc->SetShape(transpose_input_desc.GetShape());
  input_tensor_desc->SetOriginShape(transpose_input_desc.GetOriginShape());
  input_tensor_desc->SetDataType(transpose_input_desc.GetDataType());
  input_tensor_desc->SetOriginDataType(transpose_input_desc.GetOriginDataType());
  input_tensor_desc->SetFormat(transpose_input_desc.GetFormat());
  input_tensor_desc->SetOriginFormat(transpose_input_desc.GetOriginFormat());

  // 设置输出描述（使用MutableOutputDesc修改已存在的描述）
  auto output_tensor_desc = op_desc->MutableOutputDesc(0U);
  GE_ASSERT_NOTNULL(output_tensor_desc);
  output_tensor_desc->SetShape(output_shape);
  output_tensor_desc->SetOriginShape(output_shape);
  output_tensor_desc->SetDataType(transpose_input_desc.GetDataType());
  output_tensor_desc->SetOriginDataType(transpose_input_desc.GetOriginDataType());
  output_tensor_desc->SetFormat(transpose_input_desc.GetFormat());
  output_tensor_desc->SetOriginFormat(transpose_input_desc.GetOriginFormat());

  // 不设置axes属性，让Squeeze自动删除所有大小为1的轴

  return graph->AddNode(op_desc);
}

graphStatus TransposeSqueezeInsertPass::InsertSqueezeBeforeTranspose(
    const NodePtr &transpose_node,
    const std::vector<int64_t> &squeeze_axes,
    const GeShape &squeeze_output_shape,
    bool &changed) {
  GE_ASSERT_NOTNULL(transpose_node);
  auto graph = transpose_node->GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(graph);

  // 1. 创建Squeeze节点（不指定axes，让它在运行时自动删除所有大小为1的轴）
  auto squeeze_node = CreateSqueezeNode(graph, transpose_node, squeeze_axes, squeeze_output_shape);
  GE_ASSERT_NOTNULL(squeeze_node);

  // 2. 获取transpose的输入数据边和perm边
  auto transpose_in_anchor = transpose_node->GetInDataAnchor(kTransposeInputX);
  GE_ASSERT_NOTNULL(transpose_in_anchor);
  auto peer_out_anchor = transpose_in_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(peer_out_anchor);

  auto transpose_perm_anchor = transpose_node->GetInDataAnchor(kTransposeInputPerm);
  NodePtr perm_node = nullptr;
  if (transpose_perm_anchor != nullptr) {
    perm_node = transpose_perm_anchor->GetPeerOutAnchor()->GetOwnerNode();
  }

  // 3. 断开原连接
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveEdge(peer_out_anchor, transpose_in_anchor));

  // 4. 建立新连接：输入 -> Squeeze
  GE_ASSERT_GRAPH_SUCCESS(
      GraphUtils::AddEdge(peer_out_anchor, squeeze_node->GetInDataAnchor(kSqueezeInputX)));

  // 5. 创建新的Transpose节点（使用原perm，让编译器在类型推导时自动处理）
  const std::string new_transpose_name = transpose_node->GetName() + "_after_squeeze";
  auto new_transpose_op = ge::OperatorFactory::CreateOperator(
      new_transpose_name.c_str(), transpose_node->GetType().c_str());
  new_transpose_op.BreakConnect();

  auto new_transpose_op_desc = ge::OpDescUtils::GetOpDescFromOperator(new_transpose_op);
  GE_ASSERT_NOTNULL(new_transpose_op_desc);

  // 复制原transpose的属性
  auto orig_op_desc = transpose_node->GetOpDesc();
  GE_ASSERT_NOTNULL(orig_op_desc);

  // 复制perm属性（如果有）
  if (perm_node != nullptr) {
    std::vector<int64_t> original_perm;
    if (AttrUtils::GetListInt(orig_op_desc, "perm", original_perm)) {
      GE_ASSERT_SUCCESS(AttrUtils::SetListInt(new_transpose_op_desc, "perm", original_perm));
    }
  }

  // 设置新transpose的输入描述（来自squeeze的输出）
  auto squeeze_output_desc = squeeze_node->GetOpDesc()->GetOutputDesc(0U);
  auto new_transpose_input_desc = new_transpose_op_desc->MutableInputDesc(0U);
  GE_ASSERT_NOTNULL(new_transpose_input_desc);
  new_transpose_input_desc->SetShape(squeeze_output_desc.GetShape());
  new_transpose_input_desc->SetOriginShape(squeeze_output_desc.GetOriginShape());
  new_transpose_input_desc->SetDataType(squeeze_output_desc.GetDataType());
  new_transpose_input_desc->SetOriginDataType(squeeze_output_desc.GetOriginDataType());
  new_transpose_input_desc->SetFormat(squeeze_output_desc.GetFormat());
  new_transpose_input_desc->SetOriginFormat(squeeze_output_desc.GetOriginFormat());

  // 设置新transpose的输出描述（保持原transpose的输出描述）
  auto orig_output_desc = orig_op_desc->GetOutputDesc(0U);
  auto new_transpose_output_desc = new_transpose_op_desc->MutableOutputDesc(0U);
  GE_ASSERT_NOTNULL(new_transpose_output_desc);
  new_transpose_output_desc->SetShape(orig_output_desc.GetShape());
  new_transpose_output_desc->SetOriginShape(orig_output_desc.GetOriginShape());
  new_transpose_output_desc->SetDataType(orig_output_desc.GetDataType());
  new_transpose_output_desc->SetOriginDataType(orig_output_desc.GetOriginDataType());
  new_transpose_output_desc->SetFormat(orig_output_desc.GetFormat());
  new_transpose_output_desc->SetOriginFormat(orig_output_desc.GetOriginFormat());

  auto new_transpose_node = graph->AddNode(new_transpose_op_desc);
  GE_ASSERT_NOTNULL(new_transpose_node);

  // 6. 连接Squeeze -> 新Transpose
  GE_ASSERT_GRAPH_SUCCESS(
      GraphUtils::AddEdge(squeeze_node->GetOutDataAnchor(kSqueezeOutputY),
                         new_transpose_node->GetInDataAnchor(kTransposeInputX)));

  // 7. 复制perm边（如果存在）
  if (perm_node != nullptr && transpose_perm_anchor != nullptr) {
    GE_ASSERT_GRAPH_SUCCESS(
        GraphUtils::AddEdge(perm_node->GetOutDataAnchor(0),
                           new_transpose_node->GetInDataAnchor(kTransposeInputPerm)));
  }

  // 8. 用新节点替换原transpose节点
  GE_ASSERT_GRAPH_SUCCESS(
      GraphUtils::ReplaceNodeAnchors(new_transpose_node, transpose_node, {}, {0U}));

  // 9. 删除原transpose节点
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::IsolateNode(transpose_node, {0U, 1U}));
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveJustNode(graph, transpose_node));

  GELOGI("TransposeSqueezeInsertPass: inserted Squeeze before Transpose[%s], created new Transpose[%s]",
         transpose_node->GetNamePtr(), new_transpose_node->GetNamePtr());

  changed = true;
  return GRAPH_SUCCESS;
}

graphStatus TransposeSqueezeInsertPass::Run(const ComputeGraphPtr &graph, bool &changed) {
  GE_ASSERT_NOTNULL(graph);

  // 收集所有Transpose节点，避免迭代过程中修改图结构
  std::vector<NodePtr> transpose_nodes;
  for (const auto &node : graph->GetDirectNode()) {
    GE_ASSERT_NOTNULL(node);
    const auto &type = node->GetType();

    if (type == kTranspose || type == kTransposeD) {
      transpose_nodes.emplace_back(node);
    }
  }

  // 处理每个Transpose节点
  for (const auto &node : transpose_nodes) {
    std::vector<int64_t> squeeze_axes;
    GeShape squeeze_output_shape;

    // 检查是否需要插入squeeze
    if (!GetSqueezeAxes(node, squeeze_axes, squeeze_output_shape)) {
      continue;
    }

    // 插入squeeze节点
    GE_ASSERT_GRAPH_SUCCESS(InsertSqueezeBeforeTranspose(node, squeeze_axes, squeeze_output_shape, changed),
                            "Failed to insert squeeze before transpose node %s", node->GetNamePtr());
  }

  return GRAPH_SUCCESS;
}
}  // namespace ge
