/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may use any file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "broadcast_reduce_elimination_pass.h"
#include <vector>
#include <set>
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

// 归约操作类型（使用 unordered_set 提升查找性能）
const std::unordered_set<std::string> kReduceOpTypes = {
  "ReduceSum", "ReduceMax", "ReduceMin", "ReduceMean", "ReduceProd",
  "ReduceSumD", "ReduceMaxD", "ReduceMinD", "ReduceMeanD", "ReduceProdD"
};

// 属性名
constexpr auto kAttrNameAxes = "axes";
constexpr auto kAttrNameAxis = "axis";
constexpr auto kAttrNameShape = "shape";

// Reduce 操作类型分类
enum class ReduceOpType {
  kDirectEliminate,  // Max/Min/Mean
  kMultiply,         // Sum - 需要乘以 size
  kPower,            // Prod - 需要幂运算
  kUnknown
};

ReduceOpType GetReduceOpType(const std::string &op_type) {
  if (op_type == "ReduceMax" || op_type == "ReduceMin" ||
      op_type == "ReduceMean" || op_type == "ReduceMaxD" ||
      op_type == "ReduceMinD" || op_type == "ReduceMeanD") {
    return ReduceOpType::kDirectEliminate;
  }
  if (op_type == "ReduceSum" || op_type == "ReduceSumD") {
    return ReduceOpType::kMultiply;
  }
  if (op_type == "ReduceProd" || op_type == "ReduceProdD") {
    return ReduceOpType::kPower;
  }
  return ReduceOpType::kUnknown;
}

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
  return op_type == kOpTypeBroadcastTo || op_type == kOpTypeExpandDims;
}

// 标准化轴索引（处理负数轴）
int64_t NormalizeAxis(int64_t axis, int64_t rank) {
  if (axis < 0) {
    return axis + rank;
  }
  return axis;
}

// 获取 BroadcastTo 操作的广播轴（通过 shape 推导）
// 输入 shape [M, 1]，输出 shape [M, N]，则广播轴为 [1]
bool GetBroadcastToAxes(const NodePtr &brc_node, std::vector<int64_t> &brc_axes) {
  brc_axes.clear();

  const auto &op_desc = brc_node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);

  // 获取输入和输出 shape
  if (op_desc->GetInputsSize() == 0) {
    GELOGD("BroadcastTo node %s has no inputs", brc_node->GetNamePtr());
    return false;
  }

  const auto &input_shape = op_desc->GetInputDesc(0).GetShape().GetDims();
  const auto &output_shape = op_desc->GetOutputDesc(0).GetShape().GetDims();

  GELOGI("BroadcastTo %s: input_shape dims=%zu, output_shape dims=%zu",
         brc_node->GetNamePtr(), input_shape.size(), output_shape.size());

  // 防御性检查：输入维度不应该大于输出维度
  if (input_shape.size() > output_shape.size()) {
    GELOGW("BroadcastTo node %s: input rank (%zu) > output rank (%zu), abnormal shape",
           brc_node->GetNamePtr(), input_shape.size(), output_shape.size());
    return false;
  }

  // 找出哪些维度发生了广播（从1变为N）
  // 注意：只有当输入维度为1且输出维度大于1时，才是真正的广播
  for (size_t i = 0; i < output_shape.size(); ++i) {
    int64_t in_dim = (i < input_shape.size()) ? input_shape[i] : 1;
    GELOGI("  axis %zu: in_dim=%ld, out_dim=%ld", i, in_dim, output_shape[i]);
    if (in_dim == 1 && output_shape[i] > 1) {
      brc_axes.push_back(static_cast<int64_t>(i));
    }
  }

  GELOGI("BroadcastTo %s: detected broadcast axes count=%zu", brc_node->GetNamePtr(), brc_axes.size());
  return !brc_axes.empty();
}

// 获取 ExpandDims 的轴
bool GetExpandDimsAxis(const NodePtr &expand_node, int64_t &axis) {
  const auto &op_desc = expand_node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);

  // 尝试从属性获取 axis
  if (AttrUtils::GetInt(op_desc, kAttrNameAxis, axis)) {
    // 验证 axis 的合法性
    int64_t input_rank = expand_node->GetOpDesc()->GetInputDesc(0).GetShape().GetDims().size();
    // ExpandDims 的 axis 范围是 [-input_rank-1, input_rank]
    // 标准化后是 [0, input_rank]
    int64_t normalized_axis = NormalizeAxis(axis, input_rank + 1);

    if (normalized_axis < 0 || normalized_axis > input_rank) {
      GELOGW("ExpandDims node %s: axis=%ld is out of valid range [-%ld, %ld] for input rank=%ld",
             expand_node->GetNamePtr(), axis, input_rank + 1, input_rank, input_rank);
      return false;
    }

    // 更新为标准化后的 axis
    axis = normalized_axis;
    return true;
  }

  GELOGD("Failed to get axis from ExpandDims node %s", expand_node->GetNamePtr());
  return false;
}

// 获取 Reduce 操作的轴和 keep_dims 属性
bool GetReduceAttrs(const NodePtr &reduce_node, std::vector<int64_t> &reduce_axes, bool &keep_dims) {
  reduce_axes.clear();
  keep_dims = false;  // 默认值

  const auto &op_desc = reduce_node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);

  // 获取 keep_dims 属性
  if (!AttrUtils::GetBool(op_desc, "keep_dims", keep_dims)) {
    // 如果没有 keep_dims 属性，尝试获取 keepdims（没有下划线的版本）
    AttrUtils::GetBool(op_desc, "keepdims", keep_dims);
  }

  // 尝试从 axes 属性获取（列表）
  std::vector<int64_t> axes;
  if (AttrUtils::GetListInt(op_desc, kAttrNameAxes, axes)) {
    reduce_axes = axes;
    return true;
  }

  // 尝试从 axis 属性获取（单个值）
  int64_t axis = 0;
  if (AttrUtils::GetInt(op_desc, kAttrNameAxis, axis)) {
    reduce_axes.push_back(axis);
    return true;
  }

  GELOGD("Failed to get axes from Reduce node %s", reduce_node->GetNamePtr());
  return false;
}

// 分析广播轴和归约轴的关系
enum class EliminationType {
  kFullElimination,      // 完全抵消：所有广播轴都被归约
  kNoElimination         // 无法抵消
};

EliminationType AnalyzeBroadcastReduce(const std::vector<int64_t> &brc_axes,
                                       const std::vector<int64_t> &reduce_axes) {
  // 使用 unordered_set 提升查找性能（O(1) vs O(n)）
  const std::unordered_set<int64_t> reduce_set(reduce_axes.begin(), reduce_axes.end());

  // 检查所有广播轴是否都被归约（完全消除）
  for (auto brc_ax : brc_axes) {
    if (reduce_set.find(brc_ax) == reduce_set.end()) {
      return EliminationType::kNoElimination;
    }
  }
  return EliminationType::kFullElimination;
}

// 检查是否有其他节点依赖 Broadcast 的输出
bool HasOtherConsumers(const NodePtr &brc_node, const NodePtr &reduce_node) {
  for (const auto &out_anchor : brc_node->GetAllOutDataAnchors()) {
    for (const auto &in_anchor : out_anchor->GetPeerInDataAnchors()) {
      const auto &consumer = in_anchor->GetOwnerNode();
      if (consumer != reduce_node) {
        GELOGD("Broadcast node %s has other consumer %s", brc_node->GetNamePtr(), consumer->GetNamePtr());
        return true;
      }
    }
  }
  return false;
}

// 计算广播轴的乘积大小
int64_t CalculateBroadcastSize(const NodePtr &brc_node, const std::vector<int64_t> &brc_axes) {
  int64_t broadcast_size = 1;

  if (brc_node->GetType() == kOpTypeBroadcastTo) {
    // 从输出 shape 获取广播轴的大小
    const auto &output_shape = brc_node->GetOpDesc()->GetOutputDesc(0).GetShape().GetDims();
    for (auto ax : brc_axes) {
      if (ax >= 0 && static_cast<size_t>(ax) < output_shape.size()) {
        broadcast_size *= output_shape[ax];
      }
    }
  } else if (brc_node->GetType() == kOpTypeExpandDims) {
    // ExpandDims 只插入维度为1，所以广播大小为1
    broadcast_size = 1;
  }

  return broadcast_size;
}

// 替换节点并清理：迁移边、删除节点
void ReplaceAndCleanup(ComputeGraphPtr &graph, const NodePtr &brc_node,
                       const NodePtr &reduce_node, const NodePtr &replacement_node) {
  // 迁移 reduce 的输出边到 replacement_node
  for (const auto &out_anchor : reduce_node->GetAllOutDataAnchors()) {
    for (const auto &in_anchor : out_anchor->GetPeerInDataAnchors()) {
      GraphUtils::RemoveEdge(out_anchor, in_anchor);
      GraphUtils::AddEdge(replacement_node->GetOutDataAnchor(0), in_anchor);
    }
  }

  // 迁移控制边
  for (const auto &ctrl_in : reduce_node->GetInControlNodes()) {
    GraphUtils::RemoveEdge(ctrl_in->GetOutControlAnchor(), reduce_node->GetInControlAnchor());
    GraphUtils::AddEdge(ctrl_in->GetOutControlAnchor(), replacement_node->GetInControlAnchor());
  }

  // 删除 broadcast 和 reduce 节点
  NodeUtils::UnlinkAll(*brc_node);
  NodeUtils::UnlinkAll(*reduce_node);
  graph->RemoveNode(brc_node);
  graph->RemoveNode(reduce_node);
}

// 创建常量节点（用于乘数）
NodePtr CreateConstNode(ComputeGraphPtr &graph, int64_t value, const std::string &name, DataType dt) {
  GeShape shape({1});
  GeTensorDesc desc(shape, FORMAT_ND, dt);
  desc.SetOriginShape(shape);
  desc.SetOriginDataType(dt);
  desc.SetOriginFormat(FORMAT_ND);

  std::vector<uint8_t> buffer(sizeof(int64_t));
  *reinterpret_cast<int64_t*>(buffer.data()) = value;
  auto tensor = ComGraphMakeShared<GeTensor>(desc, buffer);
  GE_ASSERT_NOTNULL(tensor);

  auto op_desc = ge::OpDescUtils::CreateConstOpZeroCopy(tensor);
  GE_ASSERT_NOTNULL(op_desc);
  op_desc->SetName(name);

  auto node = graph->AddNode(op_desc);
  GE_ASSERT_NOTNULL(node);
  return node;
}

// 创建 Squeeze 节点（用于 keep_dims=false 的情况）
NodePtr CreateSqueezeNode(ComputeGraphPtr &graph, const NodePtr &input,
                          const std::vector<int64_t> &axes, const std::string &name) {
  // 手动创建 OpDesc 而不是使用 OperatorFactory
  auto op_desc = std::make_shared<OpDesc>(name, "Squeeze");
  GE_ASSERT_NOTNULL(op_desc);

  // 设置 axes 属性
  AttrUtils::SetListInt(op_desc, "axes", axes);

  // 设置输入输出描述
  GeTensorDesc input_desc = input->GetOpDesc()->GetOutputDesc(0);
  op_desc->AddInputDesc(input_desc);

  // 计算输出 shape（移除 axes 中的维度）
  auto input_dims = input_desc.GetShape().GetDims();
  std::vector<int64_t> output_dims;
  for (size_t i = 0; i < input_dims.size(); ++i) {
    bool should_squeeze = false;
    for (auto ax : axes) {
      if (static_cast<size_t>(ax) == i) {
        should_squeeze = true;
        break;
      }
    }
    if (!should_squeeze) {
      output_dims.push_back(input_dims[i]);
    }
  }

  GeTensorDesc output_desc(input_desc);
  output_desc.SetShape(GeShape(output_dims));
  op_desc->AddOutputDesc(output_desc);

  // 添加节点到图中
  auto squeeze_node = graph->AddNode(op_desc);
  GE_ASSERT_NOTNULL(squeeze_node);

  // 连接输入边
  auto ret = GraphUtils::AddEdge(input->GetOutDataAnchor(0), squeeze_node->GetInDataAnchor(0));
  if (ret != GRAPH_SUCCESS) {
    GELOGE(FAILED, "Failed to add edge from %s to Squeeze node %s",
           input->GetNamePtr(), squeeze_node->GetNamePtr());
    return nullptr;
  }

  GELOGI("Created Squeeze node %s", squeeze_node->GetNamePtr());

  return squeeze_node;
}

// 创建 Mul 节点
NodePtr CreateMulNode(ComputeGraphPtr &graph, const NodePtr &input, const NodePtr &scalar,
                      const std::string &name) {
  // 手动创建 OpDesc
  auto op_desc = std::make_shared<OpDesc>(name, "Mul");
  GE_ASSERT_NOTNULL(op_desc);

  // 设置输入输出描述
  op_desc->AddInputDesc(input->GetOpDesc()->GetOutputDesc(0));
  op_desc->AddInputDesc(scalar->GetOpDesc()->GetOutputDesc(0));
  op_desc->AddOutputDesc(input->GetOpDesc()->GetOutputDesc(0));

  // 添加节点到图中
  auto mul_node = graph->AddNode(op_desc);
  GE_ASSERT_NOTNULL(mul_node);

  // 连接输入边
  auto ret = GraphUtils::AddEdge(input->GetOutDataAnchor(0), mul_node->GetInDataAnchor(0));
  if (ret != GRAPH_SUCCESS) {
    GELOGE(FAILED, "Failed to add edge from %s to Mul node %s",
           input->GetNamePtr(), mul_node->GetNamePtr());
    return nullptr;
  }

  ret = GraphUtils::AddEdge(scalar->GetOutDataAnchor(0), mul_node->GetInDataAnchor(1));
  if (ret != GRAPH_SUCCESS) {
    GELOGE(FAILED, "Failed to add edge from %s to Mul node %s",
           scalar->GetNamePtr(), mul_node->GetNamePtr());
    return nullptr;
  }

  GELOGI("Created Mul node %s", mul_node->GetNamePtr());

  return mul_node;
}

// 创建 Pow 节点
NodePtr CreatePowNode(ComputeGraphPtr &graph, const NodePtr &input, const NodePtr &exponent,
                      const std::string &name) {
  // 手动创建 OpDesc
  auto op_desc = std::make_shared<OpDesc>(name, "Pow");
  GE_ASSERT_NOTNULL(op_desc);

  // 设置输入输出描述
  op_desc->AddInputDesc(input->GetOpDesc()->GetOutputDesc(0));
  op_desc->AddInputDesc(exponent->GetOpDesc()->GetOutputDesc(0));
  op_desc->AddOutputDesc(input->GetOpDesc()->GetOutputDesc(0));

  // 添加节点到图中
  auto pow_node = graph->AddNode(op_desc);
  GE_ASSERT_NOTNULL(pow_node);

  // 连接输入边
  auto ret = GraphUtils::AddEdge(input->GetOutDataAnchor(0), pow_node->GetInDataAnchor(0));
  if (ret != GRAPH_SUCCESS) {
    GELOGE(FAILED, "Failed to add edge from %s to Pow node %s",
           input->GetNamePtr(), pow_node->GetNamePtr());
    return nullptr;
  }

  ret = GraphUtils::AddEdge(exponent->GetOutDataAnchor(0), pow_node->GetInDataAnchor(1));
  if (ret != GRAPH_SUCCESS) {
    GELOGE(FAILED, "Failed to add edge from %s to Pow node %s",
           exponent->GetNamePtr(), pow_node->GetNamePtr());
    return nullptr;
  }

  GELOGI("Created Pow node %s", pow_node->GetNamePtr());

  return pow_node;
}

// 创建替换节点（根据不同的 reduce 类型创建不同的计算图）
NodePtr CreateReplacementNode(ComputeGraphPtr &graph, const NodePtr &input,
                              const std::vector<int64_t> &squeeze_axes, bool need_squeeze,
                              ReduceOpType reduce_type, int64_t broadcast_size,
                              const std::string &base_name) {
  NodePtr result = input;

  // 获取输入数据类型，用于创建常量节点
  DataType input_dt = input->GetOpDesc()->GetOutputDesc(0).GetDataType();

  // 根据 reduce 类型创建不同的计算节点
  switch (reduce_type) {
    case ReduceOpType::kMultiply: {
      // ReduceSum: 需要乘以 broadcast_size
      if (broadcast_size > 1) {
        auto mul_const = CreateConstNode(graph, broadcast_size, base_name + "_broadcast_size", input_dt);
        if (!mul_const) {
          return nullptr;
        }
        result = CreateMulNode(graph, result, mul_const, base_name + "_mul");
        if (!result) {
          return nullptr;
        }
      }
      break;
    }
    case ReduceOpType::kPower: {
      // ReduceProd: 需要进行幂运算
      if (broadcast_size > 1) {
        auto pow_const = CreateConstNode(graph, broadcast_size, base_name + "_broadcast_size", input_dt);
        if (!pow_const) {
          return nullptr;
        }
        result = CreatePowNode(graph, result, pow_const, base_name + "_pow");
        if (!result) {
          return nullptr;
        }
      }
      break;
    }
    case ReduceOpType::kDirectEliminate:
      // Max/Min/Mean/Any/All: 直接使用输入，无需额外计算
      break;
    case ReduceOpType::kUnknown:
      GELOGW("Unknown reduce type for node %s", base_name.c_str());
      return nullptr;
  }

  // 如果需要 squeeze（keep_dims=false），添加 Squeeze 节点
  if (need_squeeze && !squeeze_axes.empty()) {
    result = CreateSqueezeNode(graph, result, squeeze_axes, base_name + "_squeeze");
    if (!result) {
      return nullptr;
    }
  }

  return result;
}

// 处理 Broadcast + Reduce 优化
graphStatus ProcessBroadcastReduce(const NodePtr &brc_node, const NodePtr &reduce_node,
                                   const ComputeGraphPtr &graph, bool &changed) {
  auto &mutable_graph = const_cast<ComputeGraphPtr&>(graph);

  // 1. 获取广播轴
  std::vector<int64_t> brc_axes;
  if (brc_node->GetType() == kOpTypeBroadcastTo) {
    if (!GetBroadcastToAxes(brc_node, brc_axes)) {
      GELOGD("Failed to get BroadcastTo axes for node %s", brc_node->GetNamePtr());
      return GRAPH_SUCCESS;
    }
  } else if (brc_node->GetType() == kOpTypeExpandDims) {
    int64_t axis = 0;
    if (!GetExpandDimsAxis(brc_node, axis)) {
      return GRAPH_SUCCESS;
    }
    brc_axes.push_back(axis);
  }

  // 2. 获取归约轴和 keep_dims 属性
  std::vector<int64_t> reduce_axes;
  bool keep_dims = false;
  if (!GetReduceAttrs(reduce_node, reduce_axes, keep_dims)) {
    return GRAPH_SUCCESS;
  }

  // 3. 标准化 reduce 轴（处理负数）
  // 注意：reduce 轴是相对于 reduce 的输入（即 broadcast 的输出）而言的
  // 当 keep_dims=false 时，reduce 输出 rank 会小于输入 rank，所以应该用 broadcast 输出 rank
  int64_t broadcast_output_rank = brc_node->GetOpDesc()->GetOutputDesc(0).GetShape().GetDims().size();
  for (auto &axis : reduce_axes) {
    axis = NormalizeAxis(axis, broadcast_output_rank);
  }

  // 4. 分析优化类型
  auto elim_type = AnalyzeBroadcastReduce(brc_axes, reduce_axes);
  if (elim_type == EliminationType::kNoElimination) {
    return GRAPH_SUCCESS;
  }

  // 5. 检查是否有其他消费者
  if (HasOtherConsumers(brc_node, reduce_node)) {
    return GRAPH_SUCCESS;
  }

  // 6. 获取广播节点的输入
  auto brc_input = NodeUtils::GetInDataNodeByIndex(*brc_node, 0);
  GE_ASSERT_NOTNULL(brc_input);

  // 7. 执行优化
  // 7a. 完全抵消：所有广播轴都被归约
  if (elim_type == EliminationType::kFullElimination) {
    auto reduce_type = GetReduceOpType(reduce_node->GetType());
    int64_t broadcast_size = CalculateBroadcastSize(brc_node, brc_axes);
    bool need_squeeze = !keep_dims;

    // 计算 squeeze 轴：只 squeeze 那些在 reduce 输出中维度为 1 的轴
    // 当 keep_dims=false 时，reduce 输出中维度为 1 的轴需要被 squeeze
    std::vector<int64_t> squeeze_axes;
    if (need_squeeze) {
      const auto &reduce_output_shape = reduce_node->GetOpDesc()->GetOutputDesc(0).GetShape().GetDims();
      const auto &broadcast_output_shape = brc_node->GetOpDesc()->GetOutputDesc(0).GetShape().GetDims();

      // 检查广播轴中哪些在 reduce 输出中维度为 1
      for (auto ax : brc_axes) {
        if (ax >= 0 && static_cast<size_t>(ax) < broadcast_output_shape.size()) {
          // 检查该轴是否在 reduce 输出中仍然存在（即 keep_dims=true 的情况）
          // 或者该轴是否在 broadcast 输出中维度为 1
          if (static_cast<size_t>(ax) < reduce_output_shape.size() && reduce_output_shape[ax] == 1) {
            squeeze_axes.push_back(ax);
          }
        }
      }

      GELOGI("Calculated squeeze_axes: original brc_axes count=%zu, squeeze_axes count=%zu",
             brc_axes.size(), squeeze_axes.size());
    }

    // 创建 replacement 节点
    std::string base_name = std::string(brc_input->GetNamePtr());
    auto replacement_node = CreateReplacementNode(mutable_graph, brc_input, squeeze_axes,
                                                   need_squeeze, reduce_type,
                                                   broadcast_size, base_name);
    if (replacement_node == nullptr) {
      GELOGW("Failed to create replacement node for %s + %s, skipping optimization",
             brc_node->GetNamePtr(), reduce_node->GetNamePtr());
      return GRAPH_SUCCESS;
    }

    GELOGI("BroadcastReduceElimination: FULL eliminating %s + %s, replace with %s",
           brc_node->GetType().c_str(), reduce_node->GetType().c_str(), replacement_node->GetNamePtr());

    // 替换节点并清理
    ReplaceAndCleanup(mutable_graph, brc_node, reduce_node, replacement_node);
    changed = true;
  }

  return GRAPH_SUCCESS;
}

} // namespace

graphStatus BroadcastReduceEliminationPass::Run(const ComputeGraphPtr &graph, bool &changed) const {
  GE_ASSERT_NOTNULL(graph);

  // 第一步：收集所有需要处理的 (broadcast, reduce) 节点对
  // 避免在迭代过程中删除节点导致迭代器失效
  struct NodePair {
    NodePtr broadcast_node;
    NodePtr reduce_node;
  };
  std::vector<NodePair> pairs_to_process;

  for (const auto &node : graph->GetDirectNode()) {
    GE_ASSERT_NOTNULL(node);

    if (!IsReduceNode(node)) {
      continue;
    }

    // 检查输入是否是 Broadcast 节点
    auto input_node = NodeUtils::GetInDataNodeByIndex(*node, 0);
    if (!input_node || !IsBroadcastNode(input_node)) {
      continue;
    }

    NodePair pair;
    pair.broadcast_node = input_node;
    pair.reduce_node = node;
    pairs_to_process.push_back(pair);
  }

  // 第二步：处理所有收集到的节点对
  uint32_t optimized_count = 0U;
  for (const auto &pair : pairs_to_process) {
    auto ret = ProcessBroadcastReduce(pair.broadcast_node, pair.reduce_node, graph, changed);
    if (ret != GRAPH_SUCCESS) {
      GELOGW("Failed to process broadcast-reduce pattern for %s + %s",
             pair.broadcast_node->GetNamePtr(), pair.reduce_node->GetNamePtr());
      continue;
    }

    optimized_count++;
  }

  if (optimized_count > 0U) {
    GELOGI("BroadcastReduceEliminationPass: optimized %u patterns", optimized_count);
  }

  return GRAPH_SUCCESS;
}
} // namespace ge
