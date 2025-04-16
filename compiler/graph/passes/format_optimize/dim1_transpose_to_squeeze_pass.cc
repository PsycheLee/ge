/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/passes/format_optimize/dim1_transpose_to_squeeze_pass.h"

#include <memory>
#include <string>
#include <vector>
#include "graph/utils/node_utils.h"
#include "inc/kernel.h"
#include "inc/kernel_factory.h"
#include "graph/common/trans_op_creator.h"
#include "attribute_group/attr_group_symbolic_desc.h"
#include "checker.h"
#include "graph_utils.h"

namespace ge {
namespace {
constexpr uint32_t kTransposeInputX = 0U;
constexpr uint32_t kTransposeInputPerm = 1U;
constexpr uint32_t kTransposeOutputY = 0U;
constexpr uint32_t kSqueezeOutputY = 0U;
constexpr uint32_t kUnsqueezeInputX = 0U;
constexpr size_t createdOpNum = 2;
}  // namespace

Status Dim1TransposeToSqueezePass::Run(NodePtr &node) {
  GE_CHECK_NOTNULL(node);

  if ((node->GetType() != TRANSPOSE) && (node->GetType() != TRANSPOSED)) {
    return SUCCESS;
  }

  const auto op_desc = node->GetOpDesc();
  GE_CHECK_NOTNULL(op_desc);

  std::vector<int64_t> perm;
  if (!GetPerm(node, perm)) {
    return SUCCESS;
  }
  std::vector<int64_t> squeeze_axis, unsqueeze_axis, squeeze_output_shape;
  const auto input_x_desc = op_desc->MutableInputDesc(kTransposeInputX);
  GE_CHECK_NOTNULL(input_x_desc);
  bool is_useless_trans =
      IsUselessTransposeByShape(input_x_desc, perm, squeeze_axis, unsqueeze_axis, squeeze_output_shape);
  if (!is_useless_trans && !input_x_desc->GetShape().IsUnknownShape()) {
    return SUCCESS;
  }

  // 当非符号化场景判断为false，尝试用符号化再次判断是否成立
  bool is_useless_trans_symbolic = false;
  std::vector<int64_t> shape_index;
  if (!is_useless_trans) {
    squeeze_axis.clear();
    unsqueeze_axis.clear();
    is_useless_trans_symbolic =
        IsUselessTransposeBySymbolicShape(input_x_desc, perm, squeeze_axis, unsqueeze_axis, shape_index);
  }

  if (!is_useless_trans && !is_useless_trans_symbolic) {
    return SUCCESS;
  }

  // 非符号化或符号化判断成立，
  auto input_tensor_desc = op_desc->GetInputDesc(kTransposeInputX);
  const auto squeeze_out_tensor = ge::ComGraphMakeShared<GeTensorDesc>(input_tensor_desc);
  GE_CHECK_NOTNULL(squeeze_out_tensor);
  if (is_useless_trans_symbolic) {
    GE_CHK_STATUS_RET(SetShapeForSymbolic(input_x_desc, shape_index, squeeze_output_shape, squeeze_out_tensor));
  }
  squeeze_out_tensor->SetShape(GeShape(squeeze_output_shape));
  GE_CHK_STATUS_RET(ReplaceTransposeToSqueeze(node, squeeze_out_tensor, squeeze_axis, unsqueeze_axis));
  return SUCCESS;
}

OpDescPtr Dim1TransposeToSqueezePass::CreateOpDescPtr(const NodePtr &node, const string &op_type,
                                                      const GeTensorDesc &input_desc_x, const GeTensorDesc &output_desc,
                                                      const std::vector<int64_t> &axis_value_vec) {
  const auto compute_graph = node->GetOwnerComputeGraph();
  const string origin_node_name = node->GetName();
  GE_ASSERT_NOTNULL(compute_graph);

  auto const insert_node_name = origin_node_name + "_replaced_" + op_type;

  auto op_desc = MakeShared<OpDesc>(insert_node_name, op_type);
  GE_ASSERT_NOTNULL(op_desc);

  auto ret = op_desc->AddInputDesc("x", input_desc_x);
  GE_ASSERT_GRAPH_SUCCESS(ret, "Add input desc to op:%s(%s) failed, name:x", insert_node_name.c_str(), op_type.c_str());

  ret = op_desc->AddOutputDesc("y", output_desc);
  GE_ASSERT_GRAPH_SUCCESS(ret, "Add output desc to op:%s(%s) failed, name:y", insert_node_name.c_str(),
                          op_type.c_str());

  if (op_type == SQUEEZE) {
    ret = op_desc->SetAttr("axis", GeAttrValue::CreateFrom<std::vector<int64_t>>(axis_value_vec));
  } else if (op_type == UNSQUEEZE) {
    ret = op_desc->SetAttr("axes", GeAttrValue::CreateFrom<std::vector<int64_t>>(axis_value_vec));
  }
  GE_ASSERT_GRAPH_SUCCESS(ret, "Add attr axis op:%s(%s) failed, name:y", insert_node_name.c_str(), op_type.c_str());

  return op_desc;
}

Status Dim1TransposeToSqueezePass::ReplaceTransposeToSqueeze(NodePtr &transpose_node, const GeTensorDescPtr &tensor,
                                                             const std::vector<int64_t> &squeeze_axis,
                                                             const std::vector<int64_t> &unsqueeze_axis) {
  GE_CHECK_NOTNULL(transpose_node);
  const auto op_desc = transpose_node->GetOpDesc();
  GE_CHECK_NOTNULL(op_desc);
  auto input_tensor_desc = op_desc->MutableInputDesc(kTransposeInputX);
  auto output_tensor_desc = op_desc->MutableOutputDesc(kTransposeOutputY);
  GE_CHECK_NOTNULL(tensor);
  auto graph = transpose_node->GetOwnerComputeGraph();

  // 创建squeeze和unsqueeze,并继承transpose节点的边
  auto squeeze_op_desc = CreateOpDescPtr(transpose_node, SQUEEZE, *input_tensor_desc, *tensor, squeeze_axis);
  auto unsqueeze_op_desc = CreateOpDescPtr(transpose_node, UNSQUEEZE, *tensor, *output_tensor_desc, unsqueeze_axis);
  const auto created_ops = graph->FuseNodeKeepTopo({transpose_node}, {squeeze_op_desc, unsqueeze_op_desc});
  // created_ops中应该正好包含squeeze和unsqueeze两个算子
  if (created_ops.size() != createdOpNum || created_ops.at(0) == nullptr || created_ops.at(1) == nullptr) {
    GELOGE(ge::FAILED, "Dim1TransposeToSqueezePass failed to create squeeze and unsqueeze op for %s",
           transpose_node->GetName().c_str());
    return FAILED;
  }
  auto squeeze = created_ops.at(0);
  auto unsqueeze = created_ops.at(1);

  GE_CHK_STATUS(GraphUtils::ReplaceNodesDataAnchors({squeeze, unsqueeze}, {transpose_node}, {0}, {-1, 0}));
  GE_CHK_STATUS(GraphUtils::InheritExecutionOrder({squeeze, unsqueeze}, {transpose_node}, graph));

  // 连接squeeze与unsqueeze
  GE_ASSERT_GRAPH_SUCCESS(
      GraphUtils::AddEdge(squeeze->GetOutDataAnchor(kSqueezeOutputY), unsqueeze->GetInDataAnchor(kUnsqueezeInputX)));

  // 删除无效节点
  GE_CHK_STATUS_RET(DeleteTranspose(transpose_node), "Dim1TransposeToSqueezePass failed");
  return SUCCESS;
}

Status Dim1TransposeToSqueezePass::DeleteTranspose(NodePtr &node) {
  GE_ASSERT_NOTNULL(node);
  auto node_name = node->GetName();
  auto node_type = node->GetType();
  if (node_type == TRANSPOSE) {
    auto perm_node = NodeUtils::GetInDataNodeByIndex(*node, kTransposeInputPerm);
    GE_ASSERT_NOTNULL(perm_node);
    auto perm_node_name = perm_node->GetName();
    GE_CHK_STATUS_RET(DeleteUselessConstAxisNode(perm_node), "Failed to remove const input node[%s] of node[%s]",
                      perm_node_name.c_str(), node_name.c_str());
  }
  std::vector<int32_t> data_relink_io_map = {kTransposeInputX};
  GE_CHK_STATUS_RET(IsolateAndDeleteNode(node, data_relink_io_map), "Failed to delete node:%s", node_name.c_str());
  GELOGI("The output of Node[%s][%s] is useless, success to remove useless transpose node", node_name.c_str(),
         node_type.c_str());
  return SUCCESS;
}

bool Dim1TransposeToSqueezePass::GetPerm(const NodePtr &node, std::vector<int64_t> &perm) {
  const auto op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);

  // Type TransposeD
  if (node->GetType() == TRANSPOSED) {
    return AttrUtils::GetListInt(op_desc, PERMUTE_ATTR_PERM, perm);
  }
  // Type Transpose
  const GeTensor *perm_tensor =
      OpDescUtils::GetInputConstData(OpDescUtils::CreateOperatorFromNode(node), kTransposeInputPerm);
  GE_ASSERT_NOTNULL(perm_tensor);
  const auto &tensor_desc = perm_tensor->GetTensorDesc();
  const auto shape_size = tensor_desc.GetShape().GetShapeSize();
  if (tensor_desc.GetDataType() == DT_INT32) {
    const auto *perm_data = reinterpret_cast<const int32_t *>(perm_tensor->GetData().data());
    for (int64_t i = 0L; i < shape_size; ++i) {
      perm.emplace_back(static_cast<int64_t>(perm_data[i]));
    }
    return true;
  }
  if (tensor_desc.GetDataType() == DT_INT64) {
    const auto *perm_data = reinterpret_cast<const int64_t *>(perm_tensor->GetData().data());
    for (int64_t i = 0L; i < shape_size; ++i) {
      perm.emplace_back(perm_data[i]);
    }
    return true;
  }
  GELOGW("The data type of perm should be DT_INT32 or DT_INT64");
  return false;
}

bool Dim1TransposeToSqueezePass::IsUselessTransposeByShape(const GeTensorDescPtr &input_x_desc,
                                                           const std::vector<int64_t> &perm,
                                                           std::vector<int64_t> &squeeze_axis,
                                                           std::vector<int64_t> &unsqueeze_axis,
                                                           std::vector<int64_t> &shape) {
  // 非符号化场景
  const auto &data_shape = input_x_desc->GetShape();
  int64_t current_largest_index = 0;
  for (size_t i = 0; i < perm.size(); ++i) {
    if (data_shape.GetDim(perm[i]) == 1) {
      squeeze_axis.emplace_back(perm[i]);
      unsqueeze_axis.emplace_back(i);
      continue;
    }
    if (perm[i] < current_largest_index) {
      return false;
    };
    current_largest_index = perm[i];
    shape.emplace_back(data_shape.GetDim(perm[i]));
  }
  return true;
}

bool Dim1TransposeToSqueezePass::IsUselessTransposeBySymbolicShape(const GeTensorDescPtr &input_x_desc,
                                                                   const std::vector<int64_t> &perm,
                                                                   std::vector<int64_t> &squeeze_axis,
                                                                   std::vector<int64_t> &unsqueeze_axis,
                                                                   std::vector<int64_t> &shape_index) {
  // 符号化场景
  int64_t current_largest_index = 0;
  const auto attr = input_x_desc->GetAttrsGroup<SymbolicDescAttr>();
  if (attr == nullptr) return false;
  const auto data_symbol_shape = attr->symbolic_tensor.GetOriginSymbolShape();
  for (size_t i = 0; i < perm.size(); ++i) {
    if (data_symbol_shape.GetDim(perm[i]) == Symbol(1)) {
      squeeze_axis.emplace_back(perm[i]);
      unsqueeze_axis.emplace_back(i);
      continue;
    }
    if (perm[i] < current_largest_index) {
      return false;
    };
    current_largest_index = perm[i];
    shape_index.emplace_back(perm[i]);
  }
  return true;
}

Status Dim1TransposeToSqueezePass::SetShapeForSymbolic(const GeTensorDescPtr &input_x_desc,
                                                       const std::vector<int64_t> &shape_index,
                                                       std::vector<int64_t> &squeeze_output_shape,
                                                       const GeTensorDescPtr &tensor) {
  const auto attr = input_x_desc->GetAttrsGroup<SymbolicDescAttr>();
  GE_ASSERT_NOTNULL(attr);
  const auto data_symbol_shape = attr->symbolic_tensor.GetOriginSymbolShape();

  // 非符号化shape判断失效，需要根据符号化shape信息反推非符号化shape,同时为符号化shape赋值
  squeeze_output_shape.clear();
  gert::SymbolShape squeeze_output_shape_symbolic;
  for (const int64_t i : shape_index) {
    squeeze_output_shape.emplace_back(input_x_desc->GetShape().GetDim(i));
    squeeze_output_shape_symbolic.AppendDim(data_symbol_shape.GetDim(i));
  }
  tensor->GetOrCreateAttrsGroup<SymbolicDescAttr>()->symbolic_tensor.SetSymbolShape(squeeze_output_shape_symbolic);
  return SUCCESS;
}

REG_PASS_OPTION("Dim1TransposeToSqueezePass").LEVELS(OoLevel::kO2);
}  // namespace ge
