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
#include "base/att_const_values.h"
#include "framework/common/types.h"

namespace ge {
using namespace pattern_fusion;

namespace {
const std::unordered_set<std::string> kTransposeOpTypes = {"Transpose", "TransposeD"};
const char_t *const kZerosLike = "ZerosLike";
const char_t *const kOnesLike = "OnesLike";
const char_t *const kFill = "Fill";
const char_t *const kBroadcastTo = "BroadcastTo";
// 各类型 1.0 的常量值
constexpr uint16_t kFP16_ONE = 0x3C00; // FP16 1.0
constexpr uint16_t kBF16_ONE = 0x3F80; // BF16 1.0（1.0f = 0x3F800000 → 高16位）
constexpr uint8_t kU8_ONE = 1;
constexpr int8_t kI8_ONE = 1;
constexpr uint16_t kU16_ONE = 1;
constexpr int16_t kI16_ONE = 1;
constexpr int32_t kI32_ONE = 1;
constexpr int64_t kI64_ONE = 1;
constexpr float kF32_ONE = 1.0f;
constexpr double kF64_ONE = 1.0;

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

// 创建 Constant 节点的通用辅助函数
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

  GeTensorPtr tensor = ComGraphMakeShared<GeTensor>(*tensor_desc, data, data_size);
  GE_ASSERT_NOTNULL(tensor);
  GE_ASSERT_TRUE(AttrUtils::SetTensor(op_desc, "value", tensor));

  return graph->AddNode(op_desc);
}

template<typename T>
std::vector<uint8_t> ToBytes(const T &val) {
  static thread_local std::vector<uint8_t> buf;
  buf.resize(sizeof(T));
  memcpy(buf.data(), &val, sizeof(T));
  return buf;
}

std::vector<uint8_t> CreateOnesData(DataType dtype) {
  // 用映射表替代 switch
  static const std::unordered_map<DataType, std::vector<uint8_t> > kDtypeToOneData = {
    {DT_FLOAT16, ToBytes(kFP16_ONE)},
    {DT_BF16, ToBytes(kBF16_ONE)},
    {DT_FLOAT, ToBytes(kF32_ONE)},
    {DT_DOUBLE, ToBytes(kF64_ONE)},
    {DT_INT8, ToBytes(kI8_ONE)},
    {DT_UINT8, ToBytes(kU8_ONE)},
    {DT_INT16, ToBytes(kI16_ONE)},
    {DT_UINT16, ToBytes(kU16_ONE)},
    {DT_INT32, ToBytes(kI32_ONE)},
    {DT_INT64, ToBytes(kI64_ONE)}
  };

  auto it = kDtypeToOneData.find(dtype);
  if (it == kDtypeToOneData.end()) {
    GELOGD("Unsupported dtype %d for CreateOnesData", dtype);
    return {};
  }

  return it->second;
}

// 创建标量 Constant 节点，支持所有 OnesLike/ZerosLike 的 dtype
NodePtr CreateScalarConstantNode(const ComputeGraphPtr &graph, const std::string &name,
                                 bool is_zero, DataType dtype) {
  std::vector<uint8_t> data;
  if (is_zero) {
    data.resize(GetSizeByDataType(dtype), 0);
  } else {
    data = CreateOnesData(dtype);
    if (data.empty()) {
      GELOGD("Skip OnesLike + Transpose optimization for unsupported dtype %d", dtype);
      return nullptr;
    }
  }

  return CreateConstantNode(graph, name, GeShape(), dtype, data.data(), data.size());
}

// 创建 shape 常量节点
NodePtr CreateShapeConstantNode(const ComputeGraphPtr &graph, const std::string &name,
                                const std::vector<int64_t> &shape) {
  std::vector<int32_t> shape_int32(shape.begin(), shape.end());
  return CreateConstantNode(graph, name,
                            GeShape({static_cast<int64_t>(shape.size())}),
                            DT_INT32,
                            reinterpret_cast<const uint8_t *>(shape_int32.data()),
                            shape_int32.size() * sizeof(int32_t));
}

// 创建 BroadcastTo 节点
NodePtr CreateBroadcastToNode(const ComputeGraphPtr &graph, const std::string &name,
                              const NodePtr &value_node, const NodePtr &shape_node,
                              const GeShape &output_shape, DataType dtype) {
  auto brc_op = ge::OperatorFactory::CreateOperator(name.c_str(), kBroadcastTo);
  auto op_desc = ge::OpDescUtils::GetOpDescFromOperator(brc_op);
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_SUCCESS(op_desc->UpdateInputDesc(0U, value_node->GetOpDesc()->GetOutputDesc(0U)));
  GE_ASSERT_SUCCESS(op_desc->UpdateInputDesc(1U, shape_node->GetOpDesc()->GetOutputDesc(0U)));

  GeTensorDesc output_tensor_desc;
  output_tensor_desc.SetShape(output_shape);
  output_tensor_desc.SetOriginShape(output_shape);
  output_tensor_desc.SetDataType(dtype);
  output_tensor_desc.SetOriginDataType(dtype);
  output_tensor_desc.SetFormat(FORMAT_ND);
  output_tensor_desc.SetOriginFormat(FORMAT_ND);
  GE_ASSERT_SUCCESS(op_desc->UpdateInputDesc(0U, output_tensor_desc));

  auto brc_node = graph->AddNode(op_desc);
  GE_ASSERT_NOTNULL(brc_node);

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
                                                          const NodePtr &transpose_node,
                                                          const NodePtr &input_node,
                                                          bool is_zeros_like,
                                                          bool &changed) {
  const auto &transpose_output_shape = transpose_node->GetOpDesc()->GetOutputDesc(0U).GetShape();
  const auto &transpose_symbol_shape = GetNodeSymbolShape(transpose_node);

  // 获取原始 dtype
  const auto &input_dtype = input_node->GetOpDesc()->GetOutputDesc(0U).GetDataType();

  // 1. 创建标量常量节点
  const std::string value_node_name = input_node->GetName() + "_const_value";
  auto value_node = CreateScalarConstantNode(graph, value_node_name, is_zeros_like, input_dtype);
  // 如果 dtype 不支持，跳过此优化
  if (value_node == nullptr) {
    GELOGD("Skip optimization for %s + Transpose due to unsupported dtype %s",
           input_node->GetType().c_str(), TypeUtils::DataTypeToSerialString(input_dtype).c_str());
    return GRAPH_SUCCESS;
  }

  // 2. 创建 shape 常量节点
  const std::string shape_node_name = input_node->GetName() + "_const_shape";
  auto shape_node = CreateShapeConstantNode(graph, shape_node_name, transpose_output_shape.GetDims());
  GE_ASSERT_NOTNULL(shape_node);

  // 3. 创建 BroadcastTo 节点
  const std::string brc_to_name = input_node->GetName() + "_broadcast_to";
  auto brc_to_node = CreateBroadcastToNode(graph, brc_to_name, value_node, shape_node,
                                           transpose_output_shape, input_dtype);
  GE_ASSERT_NOTNULL(brc_to_node);

  // 4. 更新符号化 shape
  GE_ASSERT_SUCCESS(UpdateSymbolShape(brc_to_node, transpose_symbol_shape));

  // 5. 替换原有节点的输出边
  GE_ASSERT_SUCCESS(GraphUtils::ReplaceNodeAnchors(brc_to_node, transpose_node, {}, {0U}));

  // 7. 删除原有节点
  GE_ASSERT_GRAPH_SUCCESS(graph->RemoveNode(transpose_node));
  GE_ASSERT_GRAPH_SUCCESS(graph->RemoveNode(input_node));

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

  bool single_changed = false;
  GE_ASSERT_SUCCESS(EliminateFillWithTranspose(graph, transpose_node, fill_node, single_changed),
                    "Failed to eliminate Fill with transpose %s", transpose_node->GetNamePtr());

  if (single_changed) {
    changed = true;
    GELOGD("TransposeWithBroadcastEliminatePass: eliminated Fill + Transpose[%s]",
           transpose_node->GetNamePtr());
  }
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
  if (input_type == kZerosLike || input_type == kOnesLike) {
    bool is_zeros_like = (input_type == kZerosLike);
    GE_ASSERT_GRAPH_SUCCESS(ReplaceScalarBroadcastWithConstAndBroadcastTo(graph, transpose_node, input_node,
      is_zeros_like, changed));
    GELOGD("TransposeWithBroadcastEliminatePass: replaced %s + Transpose[%s] with Constant + BroadcastTo",
           input_type.c_str(), transpose_node->GetNamePtr());
    return GRAPH_SUCCESS;
  }

  // 处理 Fill 类型（仅支持 scalar value)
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

  // 遍历并尝试优化每个 Transpose
  for (auto &transpose_node: transpose_nodes) {
    GE_ASSERT_GRAPH_SUCCESS(TryOptimizeTranspose(graph, transpose_node, changed));
  }

  return GRAPH_SUCCESS;
}
} // namespace ge
