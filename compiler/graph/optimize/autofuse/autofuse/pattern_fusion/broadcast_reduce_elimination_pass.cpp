/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "broadcast_reduce_elimination_pass.h"
#include <vector>
#include <algorithm>
#include <unordered_set>
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "operator_reg.h"
#include "common/checker.h"
#include "debug/ge_util.h"

namespace ge {
namespace {
// 广播操作类型
constexpr auto kOpTypeBroadcastTo = "BroadcastTo";
constexpr auto kOpTypeExpandDims = "ExpandDims";
constexpr auto kOpTypeFill = "Fill";
constexpr auto kOpTypeTile = "Tile";
constexpr auto kOpTypeTileD = "TileD";

// 归约操作类型（仅支持直接消除的操作，避免数值精度问题）
// 注意：ReduceSum 和 ReduceProd 不支持，因为：
// - Sum -> Mul: broadcast_size 很大时 x*size 可能溢出，而原始累加器更鲁棒
// - Prod -> Pow: Pow 运算比连乘更昂贵且精度波动更大
const std::unordered_set<std::string> kReduceOpTypes = {
  "ReduceMax", "ReduceMin", "ReduceMean",
  "ReduceMaxD", "ReduceMinD", "ReduceMeanD"
};

// 属性名
constexpr auto kAttrNameAxes = "axes";
constexpr auto kAttrNameAxis = "axis";
constexpr auto kAttrNameShape = "shape";
constexpr auto kAttrNameMultiples = "multiples";
constexpr auto kAttrNameKeepDims = "keep_dims";
constexpr auto kAttrNameKeepdims = "keepdims";

bool IsReduceNode(const NodePtr &node) {
  if (!node) {
    return false;
  }
  return kReduceOpTypes.count(node->GetType()) > 0;
}

bool IsBroadcastNode(const NodePtr &node) {
  if (!node) {
    return false;
  }
  const auto &op_type = node->GetType();
  return op_type == kOpTypeBroadcastTo || op_type == kOpTypeExpandDims ||
         op_type == kOpTypeFill || op_type == kOpTypeTile || op_type == kOpTypeTileD;
}

// 标准化轴索引（处理负数轴）
int64_t NormalizeAxis(int64_t axis, int64_t rank) {
  if (axis < 0) {
    return axis + rank;
  }
  return axis;
}

// 获取 BroadcastTo 操作的广播轴（通过 shape 推导）
// 使用标准广播语义：从右向左对齐
bool GetBroadcastToAxes(const NodePtr &brc_node, std::vector<int64_t> &brc_axes) {
  brc_axes.clear();
  const auto &op_desc = brc_node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);

  if (op_desc->GetInputsSize() == 0) {
    GELOGD("BroadcastTo node %s has no inputs", brc_node->GetNamePtr());
    return false;
  }

  const auto &input_shape = op_desc->GetInputDesc(0).GetShape().GetDims();
  const auto &output_shape = op_desc->GetOutputDesc(0).GetShape().GetDims();

  if (input_shape.size() > output_shape.size()) {
    GELOGW("BroadcastTo %s: input rank > output rank", brc_node->GetNamePtr());
    return false;
  }

  // 检查输入 shape 是否有动态维度（输出可以有 -1）
  // 输入有 -1 时无法确定是否是广播轴，不能优化
  for (auto dim: input_shape) {
    if (dim == -1) {
      GELOGW("BroadcastTo %s has dynamic input shape", brc_node->GetNamePtr());
      return false;
    }
  }

  // 从右向左对齐（标准广播语义）
  // 例如：input [c, d] -> output [a, b, c, d]
  // 实际上是 [1, 1, c, d] -> [a, b, c, d]
  int64_t input_rank = static_cast<int64_t>(input_shape.size());
  int64_t output_rank = static_cast<int64_t>(output_shape.size());
  int64_t rank_diff = output_rank - input_rank;

  for (int64_t i = 0; i < output_rank; ++i) {
    int64_t in_dim = (i >= rank_diff) ? input_shape[i - rank_diff] : 1;
    // in_dim=1 且 output_dim!=1 时是广播轴（output_dim 可以是 -1，表示动态广播）
    if (in_dim == 1 && output_shape[i] != 1) {
      brc_axes.push_back(i);
    }
  }

  return !brc_axes.empty();
}

// 获取 ExpandDims 的轴
bool GetExpandDimsAxis(const NodePtr &expand_node, int64_t &axis) {
  const auto &op_desc = expand_node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);

  if (!AttrUtils::GetInt(op_desc, kAttrNameAxis, axis)) {
    return false;
  }

  int64_t input_rank = op_desc->GetInputDesc(0).GetShape().GetDims().size();
  axis = NormalizeAxis(axis, input_rank + 1);

  if (axis < 0 || axis > input_rank) {
    GELOGW("ExpandDims %s: invalid axis=%ld", expand_node->GetNamePtr(), axis);
    return false;
  }

  return true;
}

// 获取 Fill 的广播轴（所有输出维度都是广播轴）
bool GetFillBroadcastAxes(const NodePtr &fill_node, std::vector<int64_t> &brc_axes) {
  brc_axes.clear();
  const auto &op_desc = fill_node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);

  if (op_desc->GetInputsSize() < 2) {
    GELOGD("Fill %s has less than 2 inputs", fill_node->GetNamePtr());
    return false;
  }

  // 检查 value 输入（index 1）是否有动态 shape
  // 如果 value shape 包含 -1，无法确定 reshape 目标，不能优化
  const auto &value_shape = op_desc->GetInputDesc(1).GetShape().GetDims();
  for (auto dim: value_shape) {
    if (dim == -1) {
      GELOGW("Fill %s has dynamic value shape, cannot optimize", fill_node->GetNamePtr());
      return false;
    }
  }

  const auto &output_shape = op_desc->GetOutputDesc(0).GetShape().GetDims();
  for (size_t i = 0; i < output_shape.size(); ++i) {
    brc_axes.push_back(static_cast<int64_t>(i));
  }

  return !brc_axes.empty();
}

// 获取 Tile 的广播轴（输入维度=1 且 multiples>1 的轴）
bool GetTileBroadcastAxes(const NodePtr &tile_node, std::vector<int64_t> &brc_axes) {
  brc_axes.clear();
  const auto &op_desc = tile_node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);

  std::vector<int64_t> multiples;
  if (!AttrUtils::GetListInt(op_desc, kAttrNameMultiples, multiples)) {
    // Tile 的 multiples 可能存在第二个输入 tensor 上，尝试从输入读取
    const auto op = ge::OpDescUtils::CreateOperatorFromNode(tile_node);
    ge::Tensor multiples_tensor;
    if (op.GetInputConstData(kAttrNameMultiples, multiples_tensor) != ge::SUCCESS) {
      GELOGD("Tile %s: cannot get multiples from attr or input", tile_node->GetNamePtr());
      return false;
    }
    if (multiples_tensor.GetData() == nullptr) {
      return false;
    }
    const auto &dims = multiples_tensor.GetTensorDesc().GetShape().GetDims();
    if (dims.size() != 1U) {
      return false;
    }
    const auto dtype = multiples_tensor.GetTensorDesc().GetDataType();
    for (int64_t i = 0L; i < dims[0]; ++i) {
      if (dtype == ge::DT_INT32) {
        multiples.push_back(reinterpret_cast<const int32_t *>(multiples_tensor.GetData())[i]);
      } else if (dtype == ge::DT_INT64) {
        multiples.push_back(reinterpret_cast<const int64_t *>(multiples_tensor.GetData())[i]);
      } else {
        return false;
      }
    }
  }

  const auto &input_shape = op_desc->GetInputDesc(0).GetShape().GetDims();

  // 边界检查
  if (multiples.size() != input_shape.size()) {
    GELOGW("Tile %s: multiples.size() != input_shape.size()", tile_node->GetNamePtr());
    return false;
  }

  // 检查动态 shape（输入维度和 multiples 都不能包含 -1）
  for (auto dim: input_shape) {
    if (dim == -1) {
      GELOGW("Tile %s has dynamic input shape", tile_node->GetNamePtr());
      return false;
    }
  }
  for (auto mult: multiples) {
    if (mult == -1) {
      GELOGW("Tile %s has dynamic multiples", tile_node->GetNamePtr());
      return false;
    }
  }

  // 找出广播轴（输入维度=1 且 multiples>1 的轴）
  for (size_t i = 0; i < input_shape.size(); ++i) {
    if (input_shape[i] == 1 && multiples[i] > 1) {
      brc_axes.push_back(static_cast<int64_t>(i));
    }
  }

  return !brc_axes.empty();
}

// 获取 Reduce 属性
bool GetReduceAttrs(const NodePtr &reduce_node, std::vector<int64_t> &reduce_axes, bool &keep_dims) {
  reduce_axes.clear();
  keep_dims = false;
  const auto &op_desc = reduce_node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);

  AttrUtils::GetBool(op_desc, kAttrNameKeepDims, keep_dims) || AttrUtils::GetBool(op_desc, kAttrNameKeepdims, keep_dims);

  if (AttrUtils::GetListInt(op_desc, kAttrNameAxes, reduce_axes)) return true;

  int64_t axis = 0;
  if (AttrUtils::GetInt(op_desc, kAttrNameAxis, axis)) {
    reduce_axes.push_back(axis);
    return true;
  }

  return false;
}

// 优化类型
enum class EliminationType {
  kFullElimination,
  kNoElimination
};

EliminationType AnalyzeBroadcastReduce(const std::vector<int64_t> &brc_axes,
                                       const std::vector<int64_t> &reduce_axes) {
  const std::unordered_set<int64_t> reduce_set(reduce_axes.begin(), reduce_axes.end());
  for (auto brc_ax: brc_axes) {
    if (reduce_set.find(brc_ax) == reduce_set.end()) {
      return EliminationType::kNoElimination;
    }
  }
  return EliminationType::kFullElimination;
}

// 检查是否有其他消费者
bool HasOtherConsumers(const NodePtr &brc_node, const NodePtr &reduce_node) {
  for (const auto &out_anchor: brc_node->GetAllOutDataAnchors()) {
    for (const auto &in_anchor: out_anchor->GetPeerInDataAnchors()) {
      if (in_anchor->GetOwnerNode() != reduce_node) {
        return true;
      }
    }
  }
  return false;
}

// 替换节点并清理
void ReplaceAndCleanup(const ComputeGraphPtr &graph, const NodePtr &brc_node,
                       const NodePtr &reduce_node, const NodePtr &replacement_node) {
  // 迁移数据边
  for (const auto &out_anchor: reduce_node->GetAllOutDataAnchors()) {
    for (const auto &in_anchor: out_anchor->GetPeerInDataAnchors()) {
      GraphUtils::RemoveEdge(out_anchor, in_anchor);
      GraphUtils::AddEdge(replacement_node->GetOutDataAnchor(0), in_anchor);
    }
  }

  // 迁移 Reduce 节点的入控制边
  for (const auto &ctrl_in: reduce_node->GetInControlNodes()) {
    GraphUtils::RemoveEdge(ctrl_in->GetOutControlAnchor(), reduce_node->GetInControlAnchor());
    GraphUtils::AddEdge(ctrl_in->GetOutControlAnchor(), replacement_node->GetInControlAnchor());
  }

  // 迁移 Broadcast 节点的入控制边（保持执行顺序依赖）
  for (const auto &ctrl_in: brc_node->GetInControlNodes()) {
    GraphUtils::RemoveEdge(ctrl_in->GetOutControlAnchor(), brc_node->GetInControlAnchor());
    GraphUtils::AddEdge(ctrl_in->GetOutControlAnchor(), replacement_node->GetInControlAnchor());
  }

  NodeUtils::UnlinkAll(*brc_node);
  NodeUtils::UnlinkAll(*reduce_node);
  graph->RemoveNode(brc_node);
  graph->RemoveNode(reduce_node);
}

// 创建 Reshape 节点
NodePtr CreateReshapeNode(const ComputeGraphPtr &graph, const NodePtr &input,
                          const std::vector<int64_t> &target_shape, const std::string &name) {
  auto op_desc = std::make_shared<OpDesc>(name, "Reshape");
  GE_ASSERT_NOTNULL(op_desc);

  GeTensorDesc input_desc = input->GetOpDesc()->GetOutputDesc(0);
  op_desc->AddInputDesc(input_desc);

  // 设置输出 shape
  GeTensorDesc output_desc(input_desc);
  output_desc.SetShape(GeShape(target_shape));
  op_desc->AddOutputDesc(output_desc);

  // 设置 shape 属性
  AttrUtils::SetListInt(op_desc, kAttrNameShape, target_shape);

  auto reshape_node = graph->AddNode(op_desc);
  GE_ASSERT_NOTNULL(reshape_node);

  if (GraphUtils::AddEdge(input->GetOutDataAnchor(0), reshape_node->GetInDataAnchor(0)) != GRAPH_SUCCESS) {
    GELOGE(FAILED, "Failed to add edge to Reshape node %s", reshape_node->GetNamePtr());
    return nullptr;
  }

  return reshape_node;
}

// 创建替换节点
NodePtr CreateReplacementNode(const ComputeGraphPtr &graph, const NodePtr &input,
                              const std::vector<int64_t> &target_shape,
                              const std::string &base_name) {
  auto input_dims = input->GetOpDesc()->GetOutputDesc(0).GetShape().GetDims();

  // shape 完全相同，直接用原始输入
  if (input_dims == target_shape) {
    return input;
  }

  // shape 不同，用 Reshape 节点
  return CreateReshapeNode(graph, input, target_shape, base_name + "_reshape");
}

// 处理 Broadcast + Reduce 优化
graphStatus ProcessBroadcastReduce(const NodePtr &brc_node, const NodePtr &reduce_node,
                                   const ComputeGraphPtr &graph, bool &changed) {
  // 1. 获取广播轴
  std::vector<int64_t> brc_axes;
  const auto &brc_type = brc_node->GetType();

  if (brc_type == kOpTypeBroadcastTo) {
    if (!GetBroadcastToAxes(brc_node, brc_axes)) return GRAPH_SUCCESS;
  } else if (brc_type == kOpTypeExpandDims) {
    int64_t axis = 0;
    if (!GetExpandDimsAxis(brc_node, axis)) return GRAPH_SUCCESS;
    brc_axes.push_back(axis);
  } else if (brc_type == kOpTypeFill) {
    if (!GetFillBroadcastAxes(brc_node, brc_axes)) return GRAPH_SUCCESS;
  } else if (brc_type == kOpTypeTile || brc_type == kOpTypeTileD) {
    if (!GetTileBroadcastAxes(brc_node, brc_axes)) return GRAPH_SUCCESS;
  }

  // 2. 获取归约属性
  std::vector<int64_t> reduce_axes;
  bool keep_dims = false;
  if (!GetReduceAttrs(reduce_node, reduce_axes, keep_dims)) return GRAPH_SUCCESS;

  // 3. 标准化 reduce 轴
  int64_t broadcast_output_rank = brc_node->GetOpDesc()->GetOutputDesc(0).GetShape().GetDims().size();
  for (auto &axis: reduce_axes) {
    axis = NormalizeAxis(axis, broadcast_output_rank);
  }

  // 4. 检查是否可优化
  if (AnalyzeBroadcastReduce(brc_axes, reduce_axes) == EliminationType::kNoElimination) return GRAPH_SUCCESS;
  if (HasOtherConsumers(brc_node, reduce_node)) return GRAPH_SUCCESS;

  // 5. 获取广播输入
  NodePtr brc_input = (brc_type == kOpTypeFill)
                        ? NodeUtils::GetInDataNodeByIndex(*brc_node, 1)
                        : NodeUtils::GetInDataNodeByIndex(*brc_node, 0);
  GE_ASSERT_NOTNULL(brc_input);

  // 6. 计算 reduce 后的输出 shape
  auto broadcast_output_dims = brc_node->GetOpDesc()->GetOutputDesc(0).GetShape().GetDims();
  std::vector<int64_t> reduce_output_dims;
  std::unordered_set<int64_t> reduce_axes_set(reduce_axes.begin(), reduce_axes.end());
  for (size_t i = 0; i < broadcast_output_dims.size(); ++i) {
    if (reduce_axes_set.find(static_cast<int64_t>(i)) != reduce_axes_set.end()) {
      if (keep_dims) {
        reduce_output_dims.push_back(1);
      }
    } else {
      reduce_output_dims.push_back(broadcast_output_dims[i]);
    }
  }

  // 7. 创建替换节点
  // - shape 相同：直接用原始输入
  // - shape 不同：创建 Reshape 节点
  auto replacement_node = CreateReplacementNode(graph, brc_input, reduce_output_dims,
                                                brc_input->GetNamePtr());
  if (!replacement_node) {
    GELOGW("Failed to create replacement node for %s + %s",
           brc_node->GetNamePtr(), reduce_node->GetNamePtr());
    return GRAPH_SUCCESS;
  }

  GELOGI("BroadcastReduceElimination: eliminating %s + %s (keep_dims=%d)",
         brc_type.c_str(), reduce_node->GetType().c_str(), keep_dims);

  ReplaceAndCleanup(graph, brc_node, reduce_node, replacement_node);
  changed = true;
  return GRAPH_SUCCESS;
}
} // namespace

graphStatus BroadcastReduceEliminationPass::Run(const ComputeGraphPtr &graph, bool &changed) const {
  GE_ASSERT_NOTNULL(graph);

  // 收集所有需要处理的 (broadcast, reduce) 节点对
  using NodePair = std::pair<NodePtr, NodePtr>;
  std::vector<NodePair> pairs_to_process;

  for (const auto &node: graph->GetDirectNode()) {
    GE_ASSERT_NOTNULL(node);

    if (!IsReduceNode(node)) {
      continue;
    }

    auto input_node = NodeUtils::GetInDataNodeByIndex(*node, 0);
    if (!input_node || !IsBroadcastNode(input_node)) {
      continue;
    }

    pairs_to_process.emplace_back(input_node, node);
  }

  // 处理所有收集到的节点对
  uint32_t optimized_count = 0U;
  for (const auto &pair: pairs_to_process) {
    bool old_changed = changed;
    auto ret = ProcessBroadcastReduce(pair.first, pair.second, graph, changed);
    if (ret != GRAPH_SUCCESS) {
      GELOGW("Failed to process broadcast-reduce pattern for %s + %s",
             pair.first->GetNamePtr(), pair.second->GetNamePtr());
      continue;
    }

    if (changed != old_changed) {
      optimized_count++;
    }
  }

  if (optimized_count > 0U) {
    GELOGI("BroadcastReduceEliminationPass: optimized %u patterns", optimized_count);
  }

  return GRAPH_SUCCESS;
}
} // namespace ge
