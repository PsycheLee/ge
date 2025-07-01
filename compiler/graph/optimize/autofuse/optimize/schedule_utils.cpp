/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "schedule_utils.h"
#include <unordered_map>
#include <stack>
#include <optional>
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/compute_graph.h"
#include "util/mem_utils.h"
#include "graph_utils.h"
#include "ascir_utils.h"
#include "graph/symbolizer/symbolic_utils.h"

namespace optimize {
using NodePtr = std::shared_ptr<ge::Node>;
bool IsReduceType(const NodePtr &node) {
  static const std::unordered_set<std::string> reduce_types = {"Sum", "Mean", "Prod", "Max", "Min", "All", "Any"};
  return reduce_types.count(node->GetType()) > 0;
}

std::vector<NodePtr> GetParentNodesPtr(const NodePtr &node) {
  std::vector<NodePtr> parent_nodes;
  const auto &in_nodes = node->GetInNodes();
  for (const auto &parent_node : in_nodes) {
    if (parent_node != nullptr) {
      parent_nodes.push_back(parent_node);
    }
  }
  return parent_nodes;
}

std::vector<NodePtr> GetChildNodesPtr(const NodePtr &node) {
  std::vector<NodePtr> child_nodes;
  const auto &out_nodes = node->GetOutNodes();
  for (const auto &child_node : out_nodes) {
    if (child_node != nullptr) {
      child_nodes.push_back(child_node);
    }
  }
  return child_nodes;
}

bool IsMulConsumerStruct(const NodePtr &node) {
  std::unordered_set<NodePtr> visited;
  std::stack<NodePtr> stack;
  stack.push(node);

  while (!stack.empty()) {
    auto current = stack.top();
    stack.pop();

    const auto current_parents = GetParentNodesPtr(current);
    for (const auto &current_parent : current_parents) {
      if (visited.find(current_parent) == visited.end()) {
        visited.insert(current_parent);
        stack.push(current_parent);

        auto parent_childs = GetChildNodesPtr(current_parent);
        if (parent_childs.size() > 1) {
          return true;
        }
      }
    }
  }
  return false;
}

bool ScheduleUtils::IsNextNodeRemovePad(const ascir::NodeView &node) {
  // 如果当前节点是单输出多引用，则后继节点中只会有1个RemovePad，不会每个引用都单独去Pad。
  const auto &out_nodes = node->GetOutDataNodes();
  return out_nodes.size() == 1UL && IsRemovePad(out_nodes.at(0));
}

bool ScheduleUtils::IsContinuesBroadcast(const std::vector<ge::Expression> &in_repeats,
                                         const std::vector<ge::Expression> &out_repeats) {
  // 输入和输出size不同，认为不是连续的广播轴
  if (in_repeats.size() != out_repeats.size()) {
    return false;
  }

  std::optional<size_t> last_one_index;
  for (size_t i = 0UL; i < in_repeats.size(); ++i) {
    // 连续广播轴是只有一处repeat不同，其余全部相同，比如：(1,1,1,3) -> (1,4,2,3)，
    // 则是将中间的两个轴(1,1)->(4,2)，则是连续的。
    if (in_repeats[i] != out_repeats[i]) {
      if (last_one_index.has_value() && i != *last_one_index + 1) {
        return false;
      }
      last_one_index = i;
    }
  }
  return true;
}

bool ScheduleUtils::IsContinuesStrides(const std::vector<ge::Expression> &repeats,
                                       const std::vector<ge::Expression> &strides) {
  GE_ASSERT_EQ(repeats.size(), strides.size());
  ge::Expression size_product = ge::sym::kSymbolOne;
  bool is_first_non_zero = true;
  for (int64_t i = static_cast<int64_t>(strides.size()) - 1; i >= 0; i--) {
    // stride为0，则直接跳过
    if (strides[i] == ge::sym::kSymbolZero) {
      continue;
    }
    // inductor场景，右侧第一个不是0的stride，如果也不是1，则一定不连续。因为连续场景时，右侧第1个非0的stride一定是1开始。
    if (is_first_non_zero && strides[i] != ge::sym::kSymbolOne) {
      return false;
    }
    is_first_non_zero = false;
    // 非0时，应该等于累积
    if (ge::SymbolicUtils::StaticCheckEq(strides[i], size_product) != ge::TriBool::kTrue) {
      return false;
    }
    size_product = size_product * repeats[i];
  }
  return true;
}

bool ScheduleUtils::IsContinuesVecStrides(const ascir::NodeView &node) {
  std::vector<ge::Expression> vec_repeats;
  GE_WARN_ASSERT(GetNodeOutVectorRepeats(node, vec_repeats) == ge::SUCCESS);
  return IsContinuesStrides(vec_repeats, node->outputs[0].attr.vectorized_strides);
}

bool ScheduleUtils::IsVectorizedAxisContinuousInGM(const ge::AscTensorAttr &output_tensor) {
  auto &axis = output_tensor.axis;
  auto &repeats = output_tensor.repeats;
  auto &strides = output_tensor.strides;
  GE_ASSERT_TRUE(axis.size() == repeats.size(), "axis size:[%zu] mis match with repeat size:[%zu].", axis.size(),
                 repeats.size());
  GE_ASSERT_TRUE(axis.size() == strides.size(), "axis size:[%zu] mis match with repeat size:[%zu].", axis.size(),
                 strides.size());
  std::map<int64_t, ge::Expression> id_2_repeat_map;
  std::map<int64_t, ge::Expression> id_2_stride_map;
  for (size_t i = 0UL; i < axis.size(); ++i) {
    id_2_repeat_map[axis[i]] = repeats[i];
    id_2_stride_map[axis[i]] = strides[i];
  }

  std::vector<ge::Expression> vectorized_axis_repeats;
  std::vector<ge::Expression> vectorized_axis_strides;
  for (const auto &axis_id : output_tensor.vectorized_axis) {
    GE_ASSERT_TRUE(id_2_repeat_map.find(axis_id) != id_2_repeat_map.end(), "Not found axis=%ld", axis_id);
    vectorized_axis_repeats.push_back(id_2_repeat_map[axis_id]);
    vectorized_axis_strides.push_back(id_2_stride_map[axis_id]);
  }
  return IsContinuesStrides(vectorized_axis_repeats, vectorized_axis_strides);
}

bool ScheduleUtils::IsLastAxisSliceLoad(const ge::AscNodePtr &node) {
  if (!ge::ops::IsOps<ge::ascir_op::Load>(node)) {
    return false;
  }

  auto strides = node->outputs[0U].attr.strides;
  for (int64_t i = static_cast<int64_t>(strides.size() - 1); i >= 0; --i) {
    if (strides[i] == ge::sym::kSymbolZero) {
      continue;
    }
    return ge::SymbolicUtils::StaticCheckNe(strides[i], ge::sym::kSymbolOne) == ge::TriBool::kTrue;
  }
  return false;
}

/**
 * 当前只支持对Elementwise、Broadcast、等效成Load的节点做不对齐，其中Data、Output节点没有VectorStride
 */
bool ScheduleUtils::NotNeedAlignVectorStride(const ge::AscGraph &graph) {
  using func_type = std::function<bool(ge::AscNodePtr)>;
  static std::vector<func_type> support_list{IsElewise, IsBroadcast, IsLoad, IsStore, IsConcat};
  bool exist_concat_node = false;
  for (const auto &node : graph.GetAllNodes()) {
    if (IsIOBuffer(node)) {
      continue;
    }
    if (!std::any_of(support_list.begin(), support_list.end(), [&node](const auto &func) { return func(node); })) {
      GELOGD("Graph[%s], %s[%s] not support unaligned vector stride.", graph.GetName().c_str(), node->GetTypePtr(),
             node->GetNamePtr());
      return false;
    }
    GE_WARN_ASSERT(!node->outputs().empty(), "Node %s[%s] output is empty.", node->GetTypePtr(), node->GetNamePtr());
    GE_WARN_ASSERT(!node->inputs().empty(), "Node %s[%s] input is empty.", node->GetTypePtr(), node->GetNamePtr());
    // 若原图有Concat节点，会在GenerateTask阶段将Concat转成Store节点，因此要根据Store是否是连续的判断是否由Concat节点转换而来。
    // 存在Concat节点时以Concat的判断为准
    if (IsStore(node) && (!exist_concat_node)) {
      if (!IsContinuesStrides(node->outputs[0].attr.repeats, node->outputs[0].attr.strides)) {
        GELOGD("Graph[%s], %s[%s] is not continues Store, skip it.", graph.GetName().c_str(), node->GetTypePtr(),
               node->GetNamePtr());
        return false;
      }
    } else if (IsConcat(node)) {
      GE_CHK_BOOL_RET_SPECIAL_STATUS(!ascir::utils::UseSmallTailConcatApi(*node),
                                     false,
                                     "not small tail concat");
      exist_concat_node = true;
    } else {
      // do nothing
    }
  }
  return true;
}

/**
 * 判断两个级联的broadcast节点，是否是ABAB或BABA这种场景
 */
bool ScheduleUtils::IsIntervalBroadcast(const std::vector<ge::Expression> &in_repeats,
                                        const std::vector<ge::Expression> &out_repeats) {
  if (in_repeats.size() != out_repeats.size()) {
    return false;
  }
  constexpr int64_t api_support_brc_axes_cnt = 2L; // 目前api只支持同时广播两根轴
  constexpr int64_t api_support_vec_axes_cnt = 4L; // 目前api只支持ABAB、BABA、BAB 三种场景，最多支持4根向量化轴
  int64_t brc_cnt = 0L;
  int64_t pre_brc_index = -1L;

  for (size_t i = 0UL; i < in_repeats.size(); ++i) {
    if (in_repeats[i] == out_repeats[i]) {
      continue;
    }
    brc_cnt++;
    if (brc_cnt == 1L) {
      pre_brc_index = static_cast<int64_t>(i);
    } else if (brc_cnt == api_support_brc_axes_cnt) {
      if (static_cast<int64_t>(i) - pre_brc_index != api_support_brc_axes_cnt) {
        return false;
      }
    } else {
      return false;
    }
  }

  return brc_cnt == api_support_brc_axes_cnt && in_repeats.size() <= api_support_vec_axes_cnt;
}

bool ScheduleUtils::IsTailAxisLessThan(const ascir::NodeView &node, const uint32_t value) {
  GE_WARN_ASSERT(node != nullptr);
  GE_WARN_ASSERT(!node->outputs().empty());
  GE_WARN_ASSERT(!node->outputs[0].attr.repeats.empty());
  const auto &tail_axis_size = node->outputs[0].attr.repeats.back();
  if (!tail_axis_size.IsConstExpr()) {
    return false;
  }
  uint32_t last_dim = 0;
  GE_WARN_ASSERT(tail_axis_size.GetConstValue(last_dim));
  uint32_t dsize = static_cast<uint32_t>(ge::GetSizeByDataType(node->outputs[0].attr.dtype));
  return last_dim * dsize < value;
}

std::vector<NodePtr> FindNodeSequence(NodePtr start_node) {
  std::vector<NodePtr> sequence;
  if (start_node == nullptr) {
    return sequence;
  }
  NodePtr current = start_node;
  sequence.push_back(current);
  while (current) {
    auto current_childs = GetChildNodesPtr(current);
    if (current_childs.empty()) {
      break;
    }
    sequence.reserve(sequence.size() + current_childs.size());
    sequence.insert(sequence.end(), current_childs.begin(), current_childs.end());
    current = current_childs[0];
  }
  return sequence;
}

std::vector<NodePtr> FindReduceSequence(const std::vector<NodePtr> &nodes) {
  for (const NodePtr &node : nodes) {
    if (IsReduceType(node)) {
      return FindNodeSequence(node);
    }
  }
  return {};
}

Status ScheduleUtils::TopologicalSorting(ge::AscGraph &graph) {
  auto compute_graph = ge::AscGraphUtils::GetComputeGraph(graph);
  GE_ASSERT_NOTNULL(compute_graph);
  GE_ASSERT_GRAPH_SUCCESS(compute_graph->TopologicalSorting(ge::TopoSortingMode::kRDFS),
                          "TopologicalSorting failed, graph:[%s].", compute_graph->GetName().c_str());

  bool is_need_fix_topo = false;
  std::vector<NodePtr> nodes_sequence;
  for (auto node : compute_graph->GetAllNodes()) {
    if (!is_need_fix_topo && IsReduceType(node)) {
      is_need_fix_topo = is_need_fix_topo || IsMulConsumerStruct(node);
    }
    nodes_sequence.push_back(node);
  }

  if (is_need_fix_topo) {
    std::vector<NodePtr> reduce_sequence = FindReduceSequence(nodes_sequence);
    const auto func = [&reduce_sequence, &nodes_sequence](const NodePtr &node1, const NodePtr &node2) -> bool {
      bool is_node1_in_reduce_seq = std::find(reduce_sequence.begin(), reduce_sequence.end(), node1) != reduce_sequence.end();
      bool is_node2_in_reduce_seq = std::find(reduce_sequence.begin(), reduce_sequence.end(), node2) != reduce_sequence.end();
      if (is_node1_in_reduce_seq && !is_node2_in_reduce_seq) {
        return false;
      } else if (!is_node1_in_reduce_seq && is_node2_in_reduce_seq) {
        return true;
      } else {
        auto pos1 = std::find(nodes_sequence.begin(), nodes_sequence.end(), node1) - nodes_sequence.begin();
        auto pos2 = std::find(nodes_sequence.begin(), nodes_sequence.end(), node2) - nodes_sequence.begin();
        return pos1 < pos2;
      }
    };

    compute_graph->TopologicalSorting(func);
  }

  return ge::SUCCESS;
}

Status ScheduleUtils::RemoveUnusedAxes(ge::AscGraph &graph) {
  GELOGD("RemoveUnusedAxes start, graph = %s", graph.GetName().c_str());
  const auto graph_attr = ge::AscGraphUtils::GetComputeGraph(graph)->GetOrCreateAttrsGroup<ge::AscGraphAttr>();
  auto src_axes = graph_attr->axis; // copy
  std::map<ge::AxisId, ge::AxisId> prev_id_to_new_id;
  for (const auto &node : graph.GetAllNodes()) {
    for (auto &axis_id : node->attr.sched.axis) {
      if (prev_id_to_new_id.find(axis_id) == prev_id_to_new_id.cend()) {
        prev_id_to_new_id[axis_id] = static_cast<int64_t>(prev_id_to_new_id.size());
      }
      axis_id = prev_id_to_new_id[axis_id];
    }
    for (uint32_t i = 0U; i < node->GetAllOutDataAnchorsSize(); ++i) {
      for (auto &axis_id : node->outputs[i].attr.axis) {
        if (prev_id_to_new_id.find(axis_id) == prev_id_to_new_id.cend()) {
          prev_id_to_new_id[axis_id] = static_cast<int64_t>(prev_id_to_new_id.size());
        }
        axis_id = prev_id_to_new_id[axis_id];
      }
    }
  }
  std::vector<ge::AxisPtr> new_axes(prev_id_to_new_id.size());
  for (const auto &prev_id_and_new_id : prev_id_to_new_id) {
    const auto &src_axis = src_axes[prev_id_and_new_id.first];
    std::shared_ptr<ge::Axis> axis = ge::MakeShared<ge::Axis>();
    GE_CHECK_NOTNULL(axis, "create axis failed");
    axis->id = prev_id_and_new_id.second;
    axis->name = src_axis->name;
    axis->type = src_axis->type;
    axis->size = src_axis->size;
    new_axes[prev_id_and_new_id.second] = std::move(axis);
  }

  GELOGD("before: axes = %s", AxesToString(graph_attr->axis).c_str());
  graph_attr->axis = std::move(new_axes);
  GELOGD("after: axes = %s", AxesToString(graph_attr->axis).c_str());

  GELOGD("RemoveUnusedAxes success, graph = %s", graph.GetName().c_str());
  return ge::SUCCESS;
}

static void ReplaceAxisId(const std::unordered_map<int64_t, int64_t> &old_id_to_new_id,
                          std::vector<int64_t> &axis_ids) {
  for (int64_t &axis_id : axis_ids) {
    auto it = old_id_to_new_id.find(axis_id);
    if (it != old_id_to_new_id.cend()) {
      axis_id = it->second;
    }
  }
}

Status ScheduleUtils::GetVectorRepeats(const std::vector<ge::Expression> &repeats, const std::vector<int64_t> &axis,
                                       const std::vector<int64_t> &vector_axis,
                                       std::vector<ge::Expression> &vector_repeats) {
  GE_ASSERT_EQ(repeats.size(), axis.size());
  GE_ASSERT_TRUE(vector_axis.size() <= axis.size(), "Vector axis size(%zu) >= axis size(%zu)", vector_axis.size(), axis.size());
  if (vector_axis.empty()) {
    return ge::SUCCESS;
  }

  std::map<int64_t, ge::Expression> id_2_repeat_map;
  for (size_t i = 0UL; i < repeats.size(); ++i) {
    id_2_repeat_map[axis[i]] = repeats[i];
  }
  vector_repeats.clear();
  for (const auto &v_axis : vector_axis) {
    GE_ASSERT_TRUE(id_2_repeat_map.find(v_axis) != id_2_repeat_map.end(), "Not found axis=%ld", v_axis);
    vector_repeats.push_back(id_2_repeat_map.at(v_axis));
  }
  return ge::SUCCESS;
}

Status ScheduleUtils::GetNodeInputVectorRepeats(const ascir::NodeView &node,
                                                std::vector<ge::Expression> &vector_repeats) {
  GE_ASSERT_NOTNULL(node);
  GE_ASSERT_TRUE(!node->inputs().empty());
  const auto &attr = node->inputs[0].attr;
  return GetVectorRepeats(attr.repeats, attr.axis, attr.vectorized_axis, vector_repeats);
}

Status ScheduleUtils::GetNodeOutVectorRepeats(const ascir::NodeView &node, std::vector<ge::Expression> &vec_repeats) {
  GE_ASSERT_NOTNULL(node);
  GE_ASSERT_TRUE(!node->outputs().empty());
  const auto &attr = node->outputs[0].attr;
  return GetVectorRepeats(attr.repeats, attr.axis, attr.vectorized_axis, vec_repeats);
}

Status ScheduleUtils::GetConcatDim(const ge::AscNodePtr &node, size_t &concat_dim) {
  const std::vector<ascir::SizeExpr> &input_repeats = node->inputs[0].attr.repeats;
  const std::vector<ascir::SizeExpr> &output_repeats = node->outputs[0].attr.repeats;
  GE_ASSERT_TRUE((input_repeats.size() == output_repeats.size()),
                 "The output dim cnt [%zu] of concat mismatch with input dim cnt [%zu].", output_repeats.size(),
                 input_repeats.size());
  for (size_t i = 0UL; i < input_repeats.size(); ++i) {
    if (ge::SymbolicUtils::StaticCheckEq(input_repeats[i], output_repeats[i]) != ge::TriBool::kTrue) {
      concat_dim = i;
      break;
    }
  }
  for (size_t i = concat_dim + 1UL; i < input_repeats.size(); ++i) {
    GE_ASSERT_TRUE(ge::SymbolicUtils::StaticCheckEq(input_repeats[i], output_repeats[i]) == ge::TriBool::kTrue,
                   "The [%zu]th sizes of the non-concat_dim do not match.", i);
  }
  return ge::SUCCESS;
}

void ScheduleUtils::NormalizeAxisIds(const ge::AscGraph &graph) {
  auto all_axis = graph.GetAllAxis();
  std::unordered_map<int64_t, int64_t> origin_id_to_new_id;
  for (int64_t i = 0; i < static_cast<int64_t>(all_axis.size()); ++i) {
    const auto &cur_axis = all_axis[static_cast<size_t>(i)];
    if (cur_axis->id != i) {
      origin_id_to_new_id[cur_axis->id] = i;
      cur_axis->id = i;
    }
  }
  if (origin_id_to_new_id.empty()) {
    return;
  }
  for (const auto &node : graph.GetAllNodes()) {
    ReplaceAxisId(origin_id_to_new_id, node->attr.sched.axis);
    for (auto &output : node->outputs()) {
      ReplaceAxisId(origin_id_to_new_id, output->attr.axis);
    }
  }
}

std::string ScheduleUtils::AxesToString(const std::vector<ge::AxisPtr> &axes) {
  std::vector<std::string> axes_strs;
  axes_strs.reserve(axes.size());
  for (const auto &axis : axes) {
    axes_strs.emplace_back(axis == nullptr ? "nullptr" : axis->name);
  }
  return ge::ToString(axes_strs);
}

std::vector<ge::AscNodePtr> GetParentNodes(const ge::AscNodePtr &node) {
  std::vector<ge::AscNodePtr> parentNodes;
  const auto& inNodes = node->GetInNodes();
  for (const auto &parentNode : inNodes) {
    ge::AscNodePtr ascParentNode = std::dynamic_pointer_cast<ge::AscNode>(parentNode);
    if (ascParentNode != nullptr) {
      parentNodes.push_back(ascParentNode);
    }
  }
  return parentNodes;
}

std::vector<ge::AscNodePtr> GetChildNodes(const ge::AscNodePtr &node) {
  std::vector<ge::AscNodePtr> childNodes;
  const auto& outNodes = node->GetOutNodes();
  for (const auto &childNode : outNodes) {
    ge::AscNodePtr ascChildNode = std::dynamic_pointer_cast<ge::AscNode>(childNode);
    if (ascChildNode != nullptr) {
      childNodes.push_back(ascChildNode);
    }
  }
  return childNodes;
}

static bool DfsReduceNodeBetweenBA(const ge::AscNodePtr& current, const ge::AscNodePtr& target, bool hasReduce) {
  if (ScheduleUtils::IsReduce(current)) {
    hasReduce = true;
  }

  if (current == target) {
    return hasReduce;
  }

  const auto parents = GetParentNodes(current);
  for (const auto& parent : parents) {
    if (DfsReduceNodeBetweenBA(parent, target, hasReduce)) {
      return true;
    }
  }

  return false;
}

bool HasReduceNodeOnPath(const ge::AscNodePtr& b, const ge::AscNodePtr& a) {
  return DfsReduceNodeBetweenBA(b, a, false);
}

bool ScheduleUtils::IsLastAxisReduce(const ascir::ImplGraph &impl_graph) {
  for (const auto& node : impl_graph.GetAllNodes()) {
    if (ScheduleUtils::IsReduce(node)) {
      std::vector<ascir::SizeExpr> src_strides;
      ScheduleUtils::GetReduceInputStrides(*node, src_strides);
      const std::vector<ascir::SizeExpr> &dst_strides = node->outputs[0].attr.strides;
      auto last_index = src_strides.size() - 1;
      return (src_strides[last_index] != dst_strides[last_index]) && (dst_strides[last_index] == ge::sym::kSymbolZero);
    }
  }
  return false;
}

bool ScheduleUtils::IsNormStruct(const ascir::ImplGraph& implGraph) {
  for (const auto& node : implGraph.GetAllNodes()) {
    auto parents = GetParentNodes(node);
    if (parents.size() <= 1) {
      continue;
    }
    std::unordered_set<ge::AscNodePtr> allAncestors;
    std::vector<std::unordered_set<ge::AscNodePtr>> parentAncestors(parents.size());
    std::unordered_map<ge::AscNodePtr, int> ancestorDistances;
    for (size_t i = 0; i < parents.size(); ++i) {
      auto& ancestors = parentAncestors[i];
      std::stack<std::pair<ge::AscNodePtr, int>> stack;
      stack.push({parents[i], 1});

      while (!stack.empty()) {
        auto [current, distance] = stack.top();
        stack.pop();

        if (ancestors.count(current)) {
          continue;
        }
        ancestors.insert(current);

        if (!ancestorDistances.count(current) || distance < ancestorDistances[current]) {
          ancestorDistances[current] = distance;
        }

        const auto currentParents = GetParentNodes(current);
        for (const auto& currentParent : currentParents) {
          stack.push({currentParent, distance + 1});
        }
      }
      allAncestors.insert(ancestors.begin(), ancestors.end());
    }

    ge::AscNodePtr nearestCommonAncestor = nullptr;
    int32_t minDistance = std::numeric_limits<int>::max();
    for (const auto& potentialAncestor : allAncestors) {
      bool isCommon = true;
      for (const auto& ancestors : parentAncestors) {
        if (!ancestors.count(potentialAncestor)) {
          isCommon = false;
          break;
        }
      }

      if (isCommon) {
        int distance = ancestorDistances[potentialAncestor];
        if (distance < minDistance) {
          minDistance = distance;
          nearestCommonAncestor = potentialAncestor;
        }
      }
    }

    if (nearestCommonAncestor != nullptr) {
      if (IsCompute(nearestCommonAncestor) && !IsStore(nearestCommonAncestor)) {
        if (HasReduceNodeOnPath(node, nearestCommonAncestor)) {
          GELOGD("The node %s is norm struct.", node->GetName().c_str());
          return true;
        }
      }
    }
  }

  return false;
}

bool HasBroadcastDescendantNode(const ge::AscNodePtr& node) {
  const auto& outNodes = node->GetOutNodes();
  for (const auto& childNode : outNodes) {
    ge::AscNodePtr ascChildNode = std::dynamic_pointer_cast<ge::AscNode>(childNode);
    std::stack<ge::AscNodePtr> stack;
    stack.push(ascChildNode);
    while (!stack.empty()) {
      auto current = stack.top();
      stack.pop();
      if (ScheduleUtils::IsBroadcast(current)) {
        return true;
      }

      const auto currentChilds = GetChildNodes(current);
      for (const auto& currentChild : currentChilds) {
        stack.push(currentChild);
      }
    }
  }
  return false;
}

bool ScheduleUtils::IsReduceArFullLoad(const ascir::ImplGraph& implGraph) {
  for (const auto& node : implGraph.GetAllNodes()) {
    if (!ScheduleUtils::IsReduce(node)) {
      continue;
    }

    if (HasBroadcastDescendantNode(node)) {
      GELOGD("There is a broadcast node behind the reduced node %s.", node->GetName().c_str());
      return true;
    }

    auto parents = GetParentNodes(node);
    std::unordered_set<ge::AscNodePtr> allAncestors;
    std::vector<std::unordered_set<ge::AscNodePtr>> parentAncestors(parents.size());
    for (size_t i = 0; i < parents.size(); ++i) {
      auto& ancestors = parentAncestors[i];
      std::stack<std::pair<ge::AscNodePtr, int>> stack;
      stack.push({parents[i], 1});

      while (!stack.empty()) {
        auto [current, distance] = stack.top();
        stack.pop();

        if (ancestors.count(current)) {
          continue;
        }
        ancestors.insert(current);

        const auto currentParents = GetParentNodes(current);
        for (const auto& currentParent : currentParents) {
          stack.push({currentParent, distance + 1});
        }
      }
      allAncestors.insert(ancestors.begin(), ancestors.end());
    }

    for (const auto& potentialAncestor : allAncestors) {
      if (GetChildNodes(potentialAncestor).size() > 1) {
        GELOGD("The reduce node %s is multiref struct.", node->GetName().c_str());
        return true;
      }
    }
  }
  return false;
}

bool ScheduleUtils::HasComputeType(const ascir::ImplGraph &impl_graph, const ge::ComputeType compute_type) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (node->attr.api.compute_type == compute_type) {
      return true;
    }
  }
  return false;
}

bool ScheduleUtils::IsScalarBroadcastNode(const ascir::NodeView &node) {
  GELOGD("%s[%s] output_size=%u, input_size=%u", node->GetTypePtr(), node->GetNamePtr(), node->GetOutDataNodesSize(),
         node->GetInDataNodesSize());
  if (!IsBroadcast(node)) {
    return false;
  }
  // 当前只支持输入输入输出节点数是1的Scalar广播场景
  if (node->GetOutDataNodesSize() != 1UL || node->GetInDataNodesSize() != 1UL) {
    return false;
  }
  return IsScalarInput(node->inputs[0].attr.repeats);
}

bool ScheduleUtils::IsScalarInput(const std::vector<ge::Expression> &repeats) {
  return std::all_of(repeats.begin(), repeats.end(),
                     [](const ge::Expression &repeat) { return repeat == ge::sym::kSymbolOne; });
}

Status ScheduleUtils::SwapInputIndex(const ascir::NodeView &node, const int32_t idx1, const int32_t idx2) {
  GELOGD("Swap input %d and %d for node %s[%s].", idx1, idx2, node->GetTypePtr(), node->GetNamePtr());
  GE_ASSERT_TRUE(static_cast<uint32_t>(std::max(idx1, idx2)) < node->GetAllInDataAnchorsSize());
  const auto &first_in_anchor = node->GetInDataAnchor(idx1);
  const auto &second_in_anchor = node->GetInDataAnchor(idx2);
  GE_ASSERT_NOTNULL(first_in_anchor);
  GE_ASSERT_NOTNULL(second_in_anchor);
  const auto &first_out_anchor = first_in_anchor->GetPeerOutAnchor();
  const auto &second_out_anchor = second_in_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(first_out_anchor);
  GE_ASSERT_NOTNULL(second_out_anchor);

  GE_ASSERT_SUCCESS(ge::GraphUtils::RemoveEdge(first_out_anchor, first_in_anchor));
  GE_ASSERT_SUCCESS(ge::GraphUtils::RemoveEdge(second_out_anchor, second_in_anchor));
  GE_ASSERT_SUCCESS(ge::GraphUtils::AddEdge(first_out_anchor, second_in_anchor));
  GE_ASSERT_SUCCESS(ge::GraphUtils::AddEdge(second_out_anchor, first_in_anchor));
  return ge::SUCCESS;
}

Status ScheduleUtils::GetInputForTranspose(ge::AscNode &node, std::vector<ascir::AxisId> &input_axis) {
  vector<ge::AscNodePtr> node_to_explode;
  const auto begin_node = std::dynamic_pointer_cast<ge::AscNode>(node.shared_from_this());
  GE_ASSERT_NOTNULL(begin_node);
  auto parent_nodes = GetParentNodes(begin_node);
  node_to_explode.insert(node_to_explode.end(), parent_nodes.begin(), parent_nodes.end());
  while (node_to_explode.size() > 0UL) {
    const auto &current_node = node_to_explode.back();
    node_to_explode.pop_back();
    if (IsLoad(current_node) || IsTranspose(current_node)) {
      input_axis = current_node->outputs[0].attr.axis;
      GELOGD("Found transpose input from %s, the axis is %s.", current_node->GetNamePtr(),
             ge::ViewMemberToString(input_axis).c_str());
      return ge::SUCCESS;
    }
    parent_nodes = GetParentNodes(current_node);
    node_to_explode.insert(node_to_explode.end(), parent_nodes.begin(), parent_nodes.end());
  }
  GELOGE(ge::FAILED, "Failed to find transpose input for %s.", node.GetName().c_str());
  return ge::FAILED;
}

}  // namespace optimize
