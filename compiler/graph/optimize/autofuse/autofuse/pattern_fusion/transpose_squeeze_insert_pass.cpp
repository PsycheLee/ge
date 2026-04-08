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

  // 首先尝试使用符号化信息
  auto sym_attr = input_desc->GetAttrsGroup<SymbolicDescAttr>();
  if (sym_attr != nullptr) {
    const auto &symbolic_shape = sym_attr->symbolic_tensor.GetOriginSymbolShape();
    std::vector<int64_t> new_shape_dims;

    for (size_t i = 0; i < symbolic_shape.GetDimNum(); ++i) {
      int64_t hint_val = 0;
      if (IsDimSizeOne(symbolic_shape.GetDim(i), hint_val)) {
        squeeze_axes.emplace_back(static_cast<int64_t>(i));
      } else {
        // 保留非1的维度
        new_shape_dims.emplace_back(squeeze_output_shape.GetDim(i));
      }
    }

    // 如果找到了需要squeeze的轴，更新输出shape
    if (!squeeze_axes.empty()) {
      squeeze_output_shape = GeShape(new_shape_dims);
      return true;
    }
  }

  // 如果符号化信息不存在或未找到维度为1的轴，尝试非符号化shape
  const auto &input_shape = input_desc->GetShape();
  if (input_shape.GetDimNum() == 0) {
    return false;
  }

  std::vector<int64_t> new_shape_dims;
  for (size_t i = 0; i < input_shape.GetDimNum(); ++i) {
    if (input_shape.GetDim(i) == 1) {
      squeeze_axes.emplace_back(static_cast<int64_t>(i));
    } else {
      new_shape_dims.emplace_back(input_shape.GetDim(i));
    }
  }

  if (!squeeze_axes.empty()) {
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

  // 设置axes属性
  GE_ASSERT_SUCCESS(AttrUtils::SetListInt(op_desc, kAttrNameAxis, squeeze_axes));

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

  // 1. 创建Squeeze节点
  auto squeeze_node = CreateSqueezeNode(graph, transpose_node, squeeze_axes, squeeze_output_shape);
  GE_ASSERT_NOTNULL(squeeze_node);

  // 2. 获取transpose的输入数据边
  auto transpose_in_anchor = transpose_node->GetInDataAnchor(kTransposeInputX);
  GE_ASSERT_NOTNULL(transpose_in_anchor);
  auto peer_out_anchor = transpose_in_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(peer_out_anchor);

  // 3. 断开原连接：输入 -> Transpose
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveEdge(peer_out_anchor, transpose_in_anchor));

  // 4. 建立新连接：输入 -> Squeeze -> Transpose
  GE_ASSERT_GRAPH_SUCCESS(
      GraphUtils::AddEdge(peer_out_anchor, squeeze_node->GetInDataAnchor(kSqueezeInputX)));
  GE_ASSERT_GRAPH_SUCCESS(
      GraphUtils::AddEdge(squeeze_node->GetOutDataAnchor(kSqueezeOutputY), transpose_in_anchor));

  // 5. 更新transpose的输入描述
  auto transpose_input_desc = transpose_node->GetOpDesc()->MutableInputDesc(kTransposeInputX);
  GE_ASSERT_NOTNULL(transpose_input_desc);
  transpose_input_desc->SetShape(squeeze_output_shape);
  transpose_input_desc->SetOriginShape(squeeze_output_shape);

  // 6. 更新transpose的perm属性（如果存在）
  auto perm_desc = transpose_node->GetOpDesc()->MutableInputDesc(kTransposeInputPerm);
  if (perm_desc != nullptr) {
    // 获取原始perm值
    std::vector<int64_t> original_perm;
    if (AttrUtils::GetListInt(transpose_node->GetOpDesc(), "perm", original_perm)) {
      auto adjusted_perm = AdjustPermAfterSqueeze(original_perm, squeeze_axes);

      // 创建新的perm常量节点
      const std::string perm_name = transpose_node->GetName() + "_adjusted_perm";
      auto perm_const_op = ge::OperatorFactory::CreateOperator(perm_name.c_str(), "Constant");
      perm_const_op.BreakConnect();
      auto perm_op_desc = ge::OpDescUtils::GetOpDescFromOperator(perm_const_op);
      GE_ASSERT_NOTNULL(perm_op_desc);

      // 使用MutableOutputDesc修改已存在的输出描述
      auto perm_output_desc = perm_op_desc->MutableOutputDesc(0U);
      GE_ASSERT_NOTNULL(perm_output_desc);
      perm_output_desc->SetShape(GeShape({static_cast<int64_t>(adjusted_perm.size())}));
      perm_output_desc->SetOriginShape(GeShape({static_cast<int64_t>(adjusted_perm.size())}));
      perm_output_desc->SetDataType(DT_INT64);
      perm_output_desc->SetOriginDataType(DT_INT64);
      perm_output_desc->SetFormat(FORMAT_ND);
      perm_output_desc->SetOriginFormat(FORMAT_ND);

      GeTensorPtr perm_tensor = ge::ComGraphMakeShared<GeTensor>(
          *perm_output_desc,
          reinterpret_cast<const uint8_t *>(adjusted_perm.data()),
          adjusted_perm.size() * sizeof(int64_t));
      GE_ASSERT_NOTNULL(perm_tensor);
      GE_ASSERT_TRUE(AttrUtils::SetTensor(perm_op_desc, "value", perm_tensor));

      auto perm_node = graph->AddNode(perm_op_desc);
      GE_ASSERT_NOTNULL(perm_node);

      // 更新transpose的perm输入边
      auto old_perm_in_anchor = transpose_node->GetInDataAnchor(kTransposeInputPerm);
      auto old_perm_peer_out = old_perm_in_anchor->GetPeerOutAnchor();
      if (old_perm_peer_out != nullptr) {
        GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveEdge(old_perm_peer_out, old_perm_in_anchor));
      }
      GE_ASSERT_GRAPH_SUCCESS(
          GraphUtils::AddEdge(perm_node->GetOutDataAnchor(0), transpose_node->GetInDataAnchor(kTransposeInputPerm)));

      // 更新perm输入描述
      perm_desc->SetShape(GeShape({static_cast<int64_t>(adjusted_perm.size())}));
      perm_desc->SetOriginShape(GeShape({static_cast<int64_t>(adjusted_perm.size())}));
    }
  }

  // 7. 更新符号化信息
  auto squeeze_sym_attr = squeeze_node->GetOpDesc()->MutableOutputDesc(0)->GetOrCreateAttrsGroup<SymbolicDescAttr>();
  if (squeeze_sym_attr != nullptr) {
    std::vector<ge::Expression> new_symbolic_dims;
    auto transpose_input_sym_attr = transpose_node->GetOpDesc()->GetInputDesc(kTransposeInputX).GetAttrsGroup<SymbolicDescAttr>();
    if (transpose_input_sym_attr != nullptr) {
      const auto &original_symbolic_shape = transpose_input_sym_attr->symbolic_tensor.GetOriginSymbolShape();
      std::set<int64_t> squeeze_set(squeeze_axes.begin(), squeeze_axes.end());
      for (size_t i = 0; i < original_symbolic_shape.GetDimNum(); ++i) {
        if (squeeze_set.find(static_cast<int64_t>(i)) == squeeze_set.end()) {
          new_symbolic_dims.emplace_back(original_symbolic_shape.GetDim(i));
        }
      }
      squeeze_sym_attr->symbolic_tensor.MutableOriginSymbolShape().MutableDims() = new_symbolic_dims;
    }
  }

  GELOGI("TransposeSqueezeInsertPass: inserted Squeeze before Transpose[%s], axes=%s",
         transpose_node->GetNamePtr(), AutofuseUtils::VectorToStr(squeeze_axes).c_str());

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
