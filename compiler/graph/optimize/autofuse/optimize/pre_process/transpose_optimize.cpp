/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pre_process/transpose_optimize.h"

#include <algorithm>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ascir_ops.h"
#include "schedule_utils.h"
#include "graph_properties_cache.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/ascendc_ir/ascendc_ir_core/ascendc_ir_def.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "pre_process/pre_process_utils.h"
#include "ascgen_log.h"

namespace optimize {
namespace pre_process {
namespace {
// ====================== Axis Swap Utilities ======================
Status MinSwapCount(const std::vector<int64_t> &in_axis, const std::vector<int64_t> &out_axis,
                    int64_t &swap_count, std::vector<std::pair<int64_t, int64_t> > &swaps) {
  swap_count = 0;
  swaps.clear();
  if (in_axis.size() != out_axis.size()) {
    return ge::SUCCESS;
  }
  std::unordered_set<int64_t> in_set(in_axis.begin(), in_axis.end());
  std::unordered_set<int64_t> out_set(out_axis.begin(), out_axis.end());
  if (in_set != out_set) {
    return ge::SUCCESS;
  }

  std::unordered_map<int64_t, size_t> out_index_map;
  for (size_t i = 0U; i < out_axis.size(); ++i) {
    out_index_map[out_axis[i]] = i;
  }
  std::vector<size_t> in_sorted_indices(in_axis.size());
  for (size_t i = 0U; i < in_axis.size(); ++i) {
    in_sorted_indices[i] = out_index_map[in_axis[i]];
  }

  std::vector<bool> visited(in_axis.size(), false);
  for (size_t i = 0U; i < in_sorted_indices.size(); ++i) {
    if (visited[i] || in_sorted_indices[i] == i) {
      continue;
    }
    size_t cycle_size = 0U;
    size_t j = i;
    while (!visited[j]) {
      visited[j] = true;
      j = in_sorted_indices[j];
      cycle_size++;
    }
    GE_ASSERT_TRUE(cycle_size > 0U);
    swap_count += static_cast<int64_t>(cycle_size - 1U);

    j = i;
    while (cycle_size > 1U) {
      size_t next_j = in_sorted_indices[j];
      swaps.emplace_back(in_axis[j], in_axis[next_j]);
      j = next_j;
      cycle_size--;
    }
  }
  return ge::SUCCESS;
}

// ====================== Strides Recalculation ======================

bool IsExpressionEqOne(const ge::Expression &expr) {
  return ge::SymbolicUtils::StaticCheckEq(expr, ge::Symbol(1)) == ge::TriBool::kTrue;
}

Status RecalculateStrides(const std::vector<ge::Expression> &repeats,
                          std::vector<ge::Expression> &strides) {
  if (repeats.empty()) {
    return ge::SUCCESS;
  }
  strides.resize(repeats.size());
  strides[repeats.size() - 1U] = ge::Symbol(1);
  for (size_t i = repeats.size() - 1U; i > 0U; --i) {
    strides[i - 1U] = repeats[i] * strides[i];
  }
  for (size_t i = 0U; i < repeats.size(); ++i) {
    if (IsExpressionEqOne(repeats[i])) {
      strides[i] = ge::Symbol(0);
    }
  }
  return ge::SUCCESS;
}

Status ApplySwapTensorInfo(std::vector<int64_t> &axis, std::vector<ge::Expression> &repeats,
                           std::vector<ge::Expression> &strides, std::vector<int64_t> &sched_axis,
                           const std::pair<int64_t, int64_t> &swap) {
  auto it1 = std::find(axis.begin(), axis.end(), swap.first);
  auto it2 = std::find(axis.begin(), axis.end(), swap.second);
  if (it1 != axis.end() && it2 != axis.end()) {
    std::swap(*it1, *it2);
    size_t index1 = static_cast<size_t>(std::distance(axis.begin(), it1));
    size_t index2 = static_cast<size_t>(std::distance(axis.begin(), it2));
    std::swap(repeats[index1], repeats[index2]);
    std::swap(sched_axis[index1], sched_axis[index2]);
    GE_ASSERT_SUCCESS(RecalculateStrides(repeats, strides));
  } else {
    return ge::FAILED;
  }
  return ge::SUCCESS;
}

Status ApplySwapsTensorInfo(std::vector<int64_t> &axis, std::vector<ge::Expression> &repeats,
                            std::vector<ge::Expression> &strides, std::vector<int64_t> &sched_axis,
                            const std::vector<std::pair<int64_t, int64_t> > &swaps) {
  for (const auto &swap: swaps) {
    GE_ASSERT_SUCCESS(ApplySwapTensorInfo(axis, repeats, strides, sched_axis, swap));
  }
  return ge::SUCCESS;
}

// Apply swaps to axis+repeats+strides only (no sched_axis), used in Phase 2 backward
Status ApplySwapAxisRepeatsStrides(std::vector<int64_t> &axis, std::vector<ge::Expression> &repeats,
                                   std::vector<ge::Expression> &strides,
                                   const std::pair<int64_t, int64_t> &swap) {
  auto it1 = std::find(axis.begin(), axis.end(), swap.first);
  auto it2 = std::find(axis.begin(), axis.end(), swap.second);
  if (it1 != axis.end() && it2 != axis.end()) {
    std::swap(*it1, *it2);
    size_t index1 = static_cast<size_t>(std::distance(axis.begin(), it1));
    size_t index2 = static_cast<size_t>(std::distance(axis.begin(), it2));
    std::swap(repeats[index1], repeats[index2]);
    GE_ASSERT_SUCCESS(RecalculateStrides(repeats, strides));
  } else {
    return ge::FAILED;
  }
  return ge::SUCCESS;
}

Status ApplySwapsAxisRepeatsStrides(std::vector<int64_t> &axis, std::vector<ge::Expression> &repeats,
                                    std::vector<ge::Expression> &strides,
                                    const std::vector<std::pair<int64_t, int64_t> > &swaps) {
  for (const auto &swap: swaps) {
    GE_ASSERT_SUCCESS(ApplySwapAxisRepeatsStrides(axis, repeats, strides, swap));
  }
  return ge::SUCCESS;
}

Status SwapGraphAxis(const std::vector<std::pair<int64_t, int64_t> > &transpose_info,
                     std::vector<ge::AxisPtr> &axis) {
  if (axis.empty()) {
    return ge::SUCCESS;
  }
  for (const auto &info: transpose_info) {
    auto find_index = [&axis](const auto &value) -> size_t {
      auto it = std::find_if(axis.begin(), axis.end(),
                             [value](const ge::AxisPtr &axis_ptr) { return axis_ptr->id == value; });
      return (it == axis.end()) ? (static_cast<size_t>(-1)) : (static_cast<size_t>(std::distance(axis.begin(), it)));
    };

    auto index1 = find_index(info.first);
    GE_ASSERT_TRUE(index1 != static_cast<size_t>(-1));
    auto index2 = find_index(info.second);
    GE_ASSERT_TRUE(index2 != static_cast<size_t>(-1));
    std::swap(axis[index1], axis[index2]);
  }
  return ge::SUCCESS;
}

// ====================== Transpose/Broadcast Deletion ======================

Status DelAllTransposeAndBroadcastNodes(ge::AscGraph &asc_graph) {
  for (const auto &node: asc_graph.GetAllNodes()) {
    if (ScheduleUtils::IsTranspose(node) || ScheduleUtils::IsBroadcast(node)) {
      GE_ASSERT_SUCCESS(pre_process::DelNode(asc_graph, node));
    }
  }
  return ge::SUCCESS;
}

// ====================== Unique Loop Axes ======================

std::string AxisVectorToString(const std::vector<int64_t> &axes) {
  std::string result = "[";
  for (size_t i = 0; i < axes.size(); ++i) {
    if (i > 0) { result += ", "; }
    result += std::to_string(axes[i]);
  }
  result += "]";
  return result;
}

void DeduplicateAxes(const std::vector<std::vector<int64_t> > &in_vector,
                     std::vector<std::vector<int64_t> > &out_vector) {
  std::unordered_set<std::string> unique_set;
  for (const auto &tmp_vector: in_vector) {
    std::string key = AxisVectorToString(tmp_vector);
    if (unique_set.find(key) == unique_set.end()) {
      unique_set.insert(key);
      out_vector.push_back(tmp_vector);
    }
  }
}

Status FindUniqueLoopAxesForLoadStore(ge::AscGraph &asc_graph,
                                      std::vector<std::vector<int64_t> > &unique_loop_axes) {
  std::vector<std::vector<int64_t> > all_loop_axes;
  for (const auto &node: asc_graph.GetAllNodes()) {
    if (ScheduleUtils::IsLoad(node) || ScheduleUtils::IsStore(node) || ScheduleUtils::IsGather(node)) {
      const auto node_opdesc = node->GetOpDesc();
      GE_ASSERT_NOTNULL(node_opdesc);
      const auto output_tensor_desc = node_opdesc->MutableOutputDesc(0);
      GE_ASSERT_NOTNULL(output_tensor_desc);
      auto output_attr = output_tensor_desc->GetAttrsGroup<ge::AscTensorAttr>();
      GE_ASSERT_NOTNULL(output_attr);
      all_loop_axes.push_back(output_attr->axis);
    }
  }
  DeduplicateAxes(all_loop_axes, unique_loop_axes);
  for (size_t i = 0; i < unique_loop_axes.size(); ++i) {
    GELOGI("find unique loop axes %zu: %s, in graph %s.", i,
           AxisVectorToString(unique_loop_axes[i]).c_str(), asc_graph.GetName().c_str());
  }
  return ge::SUCCESS;
}

// ====================== Count Transposes ======================

Status CountExpectedTransposesForLoad(const ge::NodePtr &load_node,
                                      const std::vector<std::vector<int64_t> > &unique_loop_axes,
                                      std::vector<std::pair<int64_t, int64_t> > &load_store_transpose_cnt) {
  const auto load_node_opdesc = load_node->GetOpDesc();
  GE_ASSERT_NOTNULL(load_node_opdesc);
  const auto load_output_tensor_desc = load_node_opdesc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(load_output_tensor_desc);
  auto load_output_attr = load_output_tensor_desc->GetAttrsGroup<ge::AscTensorAttr>();
  GE_ASSERT_NOTNULL(load_output_attr);
  for (size_t i = 0; i < unique_loop_axes.size(); ++i) {
    int64_t swap_count = 0;
    std::vector<std::pair<int64_t, int64_t> > swaps;
    GE_ASSERT_SUCCESS(MinSwapCount(load_output_attr->axis, unique_loop_axes[i], swap_count, swaps));
    load_store_transpose_cnt[i].first += swap_count > 0 ? 1 : 0;
  }
  return ge::SUCCESS;
}

Status CountExpectedTransposesForStore(const ge::NodePtr &store_node,
                                       const std::vector<std::vector<int64_t> > &unique_loop_axes,
                                       std::vector<std::pair<int64_t, int64_t> > &load_store_transpose_cnt) {
  const auto store_node_opdesc = store_node->GetOpDesc();
  GE_ASSERT_NOTNULL(store_node_opdesc);
  const auto store_output_tensor_desc = store_node_opdesc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(store_output_tensor_desc);
  auto store_output_attr = store_output_tensor_desc->GetAttrsGroup<ge::AscTensorAttr>();
  GE_ASSERT_NOTNULL(store_output_attr);
  for (size_t i = 0; i < unique_loop_axes.size(); ++i) {
    int64_t swap_count = 0;
    std::vector<std::pair<int64_t, int64_t> > swaps;
    GE_ASSERT_SUCCESS(MinSwapCount(unique_loop_axes[i], store_output_attr->axis, swap_count, swaps));
    load_store_transpose_cnt[i].second += swap_count > 0 ? 1 : 0;
  }
  return ge::SUCCESS;
}

Status CountExpectedTransposesForLoopAxis(ge::AscGraph &asc_graph,
                                          const std::vector<std::vector<int64_t> > &unique_loop_axes,
                                          std::vector<std::pair<int64_t, int64_t> > &load_store_transpose_cnt) {
  for (const auto &node: asc_graph.GetAllNodes()) {
    if (ScheduleUtils::IsLoad(node) || ScheduleUtils::IsGather(node)) {
      ge::NodePtr peer_out_node;
      GE_ASSERT_SUCCESS(pre_process::GetPeerOutNode(node, peer_out_node, 0));
      if (peer_out_node->GetType() != ge::ascir_op::Data::Type) {
        GELOGD("node %s %s, peer out node is %s %s, not data, in graph %s, don't count transpose number.",
               node->GetName().c_str(), node->GetType().c_str(), peer_out_node->GetName().c_str(),
               peer_out_node->GetType().c_str(), asc_graph.GetName().c_str());
        continue;
      }
      GE_ASSERT_SUCCESS(CountExpectedTransposesForLoad(node, unique_loop_axes, load_store_transpose_cnt));
    } else if (ScheduleUtils::IsStore(node)) {
      GE_ASSERT_SUCCESS(CountExpectedTransposesForStore(node, unique_loop_axes, load_store_transpose_cnt));
    }
  }
  return ge::SUCCESS;
}

// ====================== Select Optimal Axis ======================

size_t FindOptimalTransposeCount(const std::vector<std::pair<int64_t, int64_t> > &load_store_transpose_cnt) {
  size_t best_index = 0;
  int64_t best_sum = std::numeric_limits<int64_t>::max();
  bool found_zero_store = false;
  for (size_t i = 0; i < load_store_transpose_cnt.size(); ++i) {
    const auto &cnt = load_store_transpose_cnt[i];
    if (cnt.second == 0) {
      int64_t total = cnt.first + cnt.second;
      if (!found_zero_store || total < best_sum) {
        best_sum = total;
        best_index = i;
        found_zero_store = true;
      }
    }
  }
  if (found_zero_store) {
    return best_index;
  }
  best_sum = std::numeric_limits<int64_t>::max();
  int64_t best_first = std::numeric_limits<int64_t>::max();
  for (size_t i = 0; i < load_store_transpose_cnt.size(); ++i) {
    const auto &cnt = load_store_transpose_cnt[i];
    int64_t total = cnt.first + cnt.second;
    if (total < best_sum || (total == best_sum && cnt.first < best_first)) {
      best_sum = total;
      best_first = cnt.first;
      best_index = i;
    }
  }
  return best_index;
}

// ====================== Update Graph (Phase 1) ======================

bool IsInUpdateLoopAxisBlackList(const ge::NodePtr &node) {
  const auto &type = node->GetType();
  return type == ge::ascir_op::Data::Type || type == ge::ascir_op::Store::Type ||
         type == ge::ascir_op::Output::Type || type == ge::ascir_op::Load::Type ||
         type == ge::ascir_op::Scalar::Type || type == ge::ascir_op::Gather::Type;
}

Status UpdateAscGraphWithAppliedLoopAxis(ge::AscGraph &asc_graph, std::vector<int64_t> &graph_axis,
                                         const std::vector<int64_t> &optimal_loop_axes) {
  const auto graph_attr = ge::AscGraphUtils::GetComputeGraph(asc_graph)->GetAttrsGroup<ge::AscGraphAttr>();
  GE_ASSERT_NOTNULL(graph_attr);
  int64_t swap_count = 0;
  std::vector<std::pair<int64_t, int64_t> > transpose_info;
  GE_ASSERT_SUCCESS(MinSwapCount(graph_axis, optimal_loop_axes, swap_count, transpose_info));
  GE_ASSERT_SUCCESS(SwapGraphAxis(transpose_info, graph_attr->axis));

  for (const auto &node: asc_graph.GetAllNodes()) {
    if (IsInUpdateLoopAxisBlackList(node)) {
      continue;
    }
    const auto node_opdesc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(node_opdesc);
    auto node_attr = node_opdesc->GetAttrsGroup<ge::AscNodeAttr>();
    GE_ASSERT_NOTNULL(node_attr);
    for (size_t i = 0; i < node_opdesc->GetAllOutputsDescSize(); ++i) {
      const auto output_tensor_desc = node_opdesc->MutableOutputDesc(i);
      GE_ASSERT_NOTNULL(output_tensor_desc);
      auto output_attr = output_tensor_desc->GetAttrsGroup<ge::AscTensorAttr>();
      GE_ASSERT_NOTNULL(output_attr);
      if (output_attr->axis.size() != 0U) {
        GELOGD("node %s(%s) update loop axis from %s to %s.", node->GetName().c_str(), node->GetType().c_str(),
               AxisVectorToString(output_attr->axis).c_str(), AxisVectorToString(optimal_loop_axes).c_str());
        int64_t output_attr_swap_count = 0;
        std::vector<std::pair<int64_t, int64_t> > output_attr_transpose_info;
        GE_ASSERT_SUCCESS(MinSwapCount(output_attr->axis, optimal_loop_axes, output_attr_swap_count,
                                       output_attr_transpose_info));
        auto sched_axis = node_attr->sched.axis;
        GE_ASSERT_SUCCESS(ApplySwapsTensorInfo(output_attr->axis, output_attr->repeats, output_attr->strides,
                                               sched_axis, output_attr_transpose_info));
      }
    }
  }
  return ge::SUCCESS;
}

// ====================== Phase 2: Transpose Backward ======================

// Check if node is a terminal node (recursion stop condition)
bool IsTerminalNode(const ge::NodePtr &node) {
  const auto &type = node->GetType();
  return type == ge::ascir_op::Data::Type || type == ge::ascir_op::Load::Type ||
         type == ge::ascir_op::Scalar::Type || type == ge::ascir_op::Gather::Type;
}

// Get transpose info for a single Load/Store/Gather node
Status GetNodeTransposeInfo(const ge::NodePtr &node,
                            const std::vector<int64_t> &optimal_axis,
                            std::vector<std::pair<int64_t, int64_t> > &transpose_info) {
  const auto node_opdesc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(node_opdesc);
  const auto output_tensor_desc = node_opdesc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(output_tensor_desc);
  auto output_attr = output_tensor_desc->GetAttrsGroup<ge::AscTensorAttr>();
  GE_ASSERT_NOTNULL(output_attr);

  int64_t swap_count = 0;
  const auto &type = node->GetType();
  if (type == ge::ascir_op::Load::Type || type == ge::ascir_op::Gather::Type) {
    GE_ASSERT_SUCCESS(MinSwapCount(output_attr->axis, optimal_axis, swap_count, transpose_info));
  } else if (type == ge::ascir_op::Store::Type) {
    GE_ASSERT_SUCCESS(MinSwapCount(optimal_axis, output_attr->axis, swap_count, transpose_info));
  }
  return ge::SUCCESS;
}

// Collect transpose info for all Load/Store/Gather nodes
Status GetTransposeInfos(ge::AscGraph &asc_graph,
                         const std::vector<int64_t> &optimal_axis,
                         int64_t &transpose_count,
                         std::unordered_map<ge::NodePtr,
                                            std::vector<std::pair<int64_t, int64_t> > > &node_to_transpose_info) {
  transpose_count = 0;
  for (const auto &node: asc_graph.GetAllNodes()) {
    const auto &type = node->GetType();
    if (type != ge::ascir_op::Load::Type && type != ge::ascir_op::Store::Type &&
        type != ge::ascir_op::Gather::Type) {
      continue;
    }
    std::vector<std::pair<int64_t, int64_t> > transpose_info;
    GE_ASSERT_SUCCESS(GetNodeTransposeInfo(node, optimal_axis, transpose_info));
    if (transpose_info.empty()) {
      continue;
    }
    node_to_transpose_info.emplace(node, transpose_info);
    GELOGI("node %s(%s) needs transpose %s in graph %s.", node->GetName().c_str(),
           node->GetType().c_str(), AxisVectorToString(
               std::vector<int64_t>(transpose_info.size() * 2, 0)).c_str(),
           asc_graph.GetName().c_str());
    transpose_count++;
  }
  return ge::SUCCESS;
}

// Recursively find all Load/Gather nodes upstream of an output anchor
Status FindPrefaceLoadNodes(const ge::OutDataAnchorPtr &out_anchor,
                            std::vector<ge::NodePtr> &load_nodes) {
  GE_ASSERT_NOTNULL(out_anchor);
  auto node = out_anchor->GetOwnerNode();
  const auto &type = node->GetType();
  if ((type == ge::ascir_op::Load::Type || type == ge::ascir_op::Gather::Type) &&
      std::find(load_nodes.begin(), load_nodes.end(), node) == load_nodes.end()) {
    load_nodes.push_back(node);
    return ge::SUCCESS;
  }
  for (size_t i = 0U; i < node->GetInDataNodesSize(); ++i) {
    const auto in_anchor = node->GetInDataAnchor(static_cast<int32_t>(i));
    GE_ASSERT_NOTNULL(in_anchor);
    const auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(peer_out_anchor);
    GE_ASSERT_SUCCESS(FindPrefaceLoadNodes(peer_out_anchor, load_nodes));
  }
  return ge::SUCCESS;
}

// Check if all input loads have the same transpose
Status CheckAllInputsHaveTranspose(
    ge::AscGraph &asc_graph, const ge::NodePtr &node,
    const std::unordered_map<ge::NodePtr,
                             std::vector<std::pair<int64_t, int64_t> > > &node_to_transpose_info,
    bool &all_have_same_transpose,
    std::vector<std::pair<int64_t, int64_t> > &transpose_info) {
  all_have_same_transpose = true;
  transpose_info.clear();

  for (size_t i = 0U; i < node->GetInDataNodesSize(); ++i) {
    const auto in_anchor = node->GetInDataAnchor(static_cast<int32_t>(i));
    GE_ASSERT_NOTNULL(in_anchor);
    const auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(peer_out_anchor);
    const auto peer_out_node = peer_out_anchor->GetOwnerNode();
    GE_ASSERT_NOTNULL(peer_out_node);

    std::vector<ge::NodePtr> load_nodes;
    GE_ASSERT_SUCCESS(FindPrefaceLoadNodes(peer_out_anchor, load_nodes));
    if (load_nodes.empty()) {
      all_have_same_transpose = false;
      GELOGD("peer out node %s(%s) has no preface loads, graph %s, node %s(%s).",
             peer_out_node->GetName().c_str(), peer_out_node->GetType().c_str(),
             asc_graph.GetName().c_str(), node->GetName().c_str(), node->GetType().c_str());
      continue;
    }

    for (const auto &load_node: load_nodes) {
      auto it = node_to_transpose_info.find(load_node);
      if (it == node_to_transpose_info.end()) {
        all_have_same_transpose = false;
        GELOGD("peer load %s(%s) has no transpose info, graph %s, node %s(%s).",
               load_node->GetName().c_str(), load_node->GetType().c_str(),
               asc_graph.GetName().c_str(), node->GetName().c_str(), node->GetType().c_str());
      } else {
        transpose_info = it->second;
      }
    }
  }
  return ge::SUCCESS;
}

// Update one node's output tensor info with transpose swaps
Status UpdateOneNodeTensorInfo(const ge::NodePtr &node,
                               std::vector<std::pair<int64_t, int64_t> > &transpose_info,
                               std::unordered_set<ge::NodePtr> &updated_nodes) {
  const auto &op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  for (size_t i = 0U; i < op_desc->GetAllOutputsDescSize(); ++i) {
    const auto output_tensor_desc = op_desc->MutableOutputDesc(i);
    GE_ASSERT_NOTNULL(output_tensor_desc);
    auto tensor_attr = output_tensor_desc->GetAttrsGroup<ge::AscTensorAttr>();
    GE_ASSERT_NOTNULL(tensor_attr);
    GELOGI("node %s(%s) before apply swap: axis %s.", node->GetName().c_str(),
           node->GetType().c_str(), AxisVectorToString(tensor_attr->axis).c_str());
    GE_ASSERT_SUCCESS(ApplySwapsAxisRepeatsStrides(tensor_attr->axis, tensor_attr->repeats,
                                                   tensor_attr->strides, transpose_info));
    GELOGI("node %s(%s) after apply swap: axis %s.", node->GetName().c_str(),
           node->GetType().c_str(), AxisVectorToString(tensor_attr->axis).c_str());
  }
  updated_nodes.insert(node);
  return ge::SUCCESS;
}

// Forward declaration for recursive use
Status UpdateTensorInfoAfterInsertTranspose(const ge::NodePtr &node,
                                            std::vector<std::pair<int64_t, int64_t> > &transpose_info,
                                            std::unordered_set<ge::NodePtr> &updated_nodes,
                                            bool only_update_current);

Status UpdateTensorInfoAfterInsertTranspose(const ge::NodePtr &node,
                                            std::vector<std::pair<int64_t, int64_t> > &transpose_info,
                                            std::unordered_set<ge::NodePtr> &updated_nodes,
                                            bool only_update_current) {
  if (updated_nodes.find(node) != updated_nodes.end()) {
    return ge::SUCCESS;
  }
  if (IsTerminalNode(node)) {
    return ge::SUCCESS;
  }
  // Cast after Load is also a terminal
  if (node->GetType() == ge::ascir_op::Cast::Type) {
    ge::NodePtr peer_out_node;
    GE_ASSERT_SUCCESS(pre_process::GetPeerOutNode(node, peer_out_node, 0));
    if (peer_out_node->GetType() == ge::ascir_op::Load::Type ||
        peer_out_node->GetType() == ge::ascir_op::Gather::Type) {
      return ge::SUCCESS;
    }
  }
  // Scalar: only swap axis, not repeats/strides
  if (node->GetType() == ge::ascir_op::Scalar::Type) {
    const auto &op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    const auto output_tensor_desc = op_desc->MutableOutputDesc(0U);
    GE_ASSERT_NOTNULL(output_tensor_desc);
    auto tensor_attr = output_tensor_desc->GetAttrsGroup<ge::AscTensorAttr>();
    GE_ASSERT_NOTNULL(tensor_attr);
    for (const auto &swap: transpose_info) {
      auto it1 = std::find(tensor_attr->axis.begin(), tensor_attr->axis.end(), swap.first);
      auto it2 = std::find(tensor_attr->axis.begin(), tensor_attr->axis.end(), swap.second);
      if (it1 != tensor_attr->axis.end() && it2 != tensor_attr->axis.end()) {
        std::swap(*it1, *it2);
      }
    }
    updated_nodes.insert(node);
    return ge::SUCCESS;
  }
  // Non-Store: update tensor info
  if (node->GetType() != ge::ascir_op::Store::Type) {
    GE_ASSERT_SUCCESS(UpdateOneNodeTensorInfo(node, transpose_info, updated_nodes));
  }
  // Continue recursively to predecessors
  if (!only_update_current) {
    for (size_t i = 0U; i < node->GetInDataNodesSize(); ++i) {
      const auto in_anchor = node->GetInDataAnchor(static_cast<int32_t>(i));
      GE_ASSERT_NOTNULL(in_anchor);
      const auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
      GE_ASSERT_NOTNULL(peer_out_anchor);
      auto peer_out_node = peer_out_anchor->GetOwnerNode();
      GE_ASSERT_NOTNULL(peer_out_node);
      GE_ASSERT_SUCCESS(UpdateTensorInfoAfterInsertTranspose(peer_out_node, transpose_info,
                                                             updated_nodes, only_update_current));
    }
  }
  return ge::SUCCESS;
}

Status UpdatePreOutNodeTensorInfo(const ge::NodePtr &node,
                                  std::vector<std::pair<int64_t, int64_t> > &transpose_info,
                                  std::unordered_set<ge::NodePtr> &updated_nodes,
                                  bool only_update_current) {
  std::vector<ge::NodePtr> peer_out_nodes;
  GE_ASSERT_SUCCESS(pre_process::GetPeerOutNodes(node, peer_out_nodes));
  for (const auto &peer_out_node: peer_out_nodes) {
    GE_ASSERT_SUCCESS(UpdateTensorInfoAfterInsertTranspose(peer_out_node, transpose_info,
                                                           updated_nodes, only_update_current));
  }
  return ge::SUCCESS;
}

// Build and insert a Transpose node before the given node
ge::NodePtr BuildTransposeNode(ge::AscGraph &asc_graph, const ge::NodePtr &node) {
  ge::OpDescBuilder builder(std::string(node->GetName()) + "_transpose",
                            ge::ascir_op::Transpose::Type);
  builder.AddInput("x");
  builder.AddOutput("y");
  auto op_desc = builder.Build();
  GE_ASSERT_NOTNULL(op_desc);
  op_desc->AppendIrInput("x", ge::kIrInputRequired);
  op_desc->AppendIrOutput("y", ge::kIrOutputRequired);
  auto op = std::make_shared<ge::Operator>(ge::OpDescUtils::CreateOperatorFromOpDesc(op_desc));
  GE_ASSERT_NOTNULL(op);
  auto new_node = asc_graph.AddNode(*op);
  GE_ASSERT_NOTNULL(new_node);
  GE_ASSERT_SUCCESS(new_node->SetOwnerComputeGraph(ge::AscGraphUtils::GetComputeGraph(asc_graph)));
  return new_node;
}

// Insert Transpose before a node and update surrounding tensor info
Status InsertTransposeBeforeNode(ge::AscGraph &asc_graph, const ge::NodePtr &node,
                                 std::vector<std::pair<int64_t, int64_t> > &transpose_info,
                                 std::unordered_set<ge::NodePtr> &updated_nodes,
                                 std::unordered_set<ge::NodePtr> &found_nodes) {
  GELOGI("graph %s: insert transpose before node %s(%s).", asc_graph.GetName().c_str(),
         node->GetName().c_str(), node->GetType().c_str());

  // 1. Update current node's tensor info first
  GE_ASSERT_SUCCESS(UpdateTensorInfoAfterInsertTranspose(node, transpose_info, updated_nodes, true));

  // 2. Create Transpose node
  auto t_node = BuildTransposeNode(asc_graph, node);
  GE_ASSERT_NOTNULL(t_node);

  // 3. Get the upstream node from node's input[0]
  const auto node_in_anchor = node->GetInDataAnchor(0);
  GE_ASSERT_NOTNULL(node_in_anchor);
  const auto upstream_out_anchor = node_in_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(upstream_out_anchor);
  auto upstream_node = upstream_out_anchor->GetOwnerNode();
  GE_ASSERT_NOTNULL(upstream_node);

  // 4. Rewire: upstream -> transpose -> node
  GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::RemoveEdge(upstream_out_anchor, node_in_anchor));
  GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(upstream_out_anchor, t_node->GetInDataAnchor(0)));
  GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(t_node->GetOutDataAnchor(0), node_in_anchor));

  // 5. Copy dtype from upstream output
  const auto upstream_opdesc = upstream_node->GetOpDesc();
  GE_ASSERT_NOTNULL(upstream_opdesc);
  const auto upstream_output_desc = upstream_opdesc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(upstream_output_desc);

  const auto t_opdesc = t_node->GetOpDesc();
  GE_ASSERT_NOTNULL(t_opdesc);
  auto t_output_desc = t_opdesc->MutableOutputDesc(0);
  GE_ASSERT_NOTNULL(t_output_desc);
  t_output_desc->SetDataType(upstream_output_desc->GetDataType());

  // 6. Copy tensor attrs from upstream output to transpose output
  const auto upstream_tensor_attr = upstream_output_desc->GetAttrsGroup<ge::AscTensorAttr>();
  if (upstream_tensor_attr != nullptr) {
    auto t_tensor_attr = t_output_desc->GetOrCreateAttrsGroup<ge::AscTensorAttr>();
    GE_ASSERT_NOTNULL(t_tensor_attr);
    t_tensor_attr->axis = upstream_tensor_attr->axis;
    t_tensor_attr->repeats = upstream_tensor_attr->repeats;
    t_tensor_attr->strides = upstream_tensor_attr->strides;
  }

  // 7. Mark transpose as found to avoid duplicate insertion
  found_nodes.insert(t_node);

  // 8. Update all predecessors' tensor info
  GE_ASSERT_SUCCESS(UpdatePreOutNodeTensorInfo(node, transpose_info, updated_nodes, false));

  return ge::SUCCESS;
}

// Find branch point: first multi-input node or last multi-reference node upstream
Status FindSomePreNode(const ge::NodePtr &cur_node,
                       ge::NodePtr &first_multi_input_node,
                       ge::NodePtr &last_multi_ref_node,
                       std::unordered_set<ge::NodePtr> &found_nodes,
                       bool &already_found) {
  ge::NodePtr pre_node = cur_node;
  while (!IsTerminalNode(pre_node)) {
    std::vector<ge::NodePtr> peer_out_nodes;
    GE_ASSERT_SUCCESS(pre_process::GetPeerOutNodes(pre_node, peer_out_nodes));
    std::vector<ge::NodePtr> peer_in_nodes;
    GE_ASSERT_SUCCESS(pre_process::GetPeerInNodes(pre_node, peer_in_nodes, 0));

    if (peer_out_nodes.size() > 1U) {
      first_multi_input_node = pre_node;
      return ge::SUCCESS;
    }
    if (peer_in_nodes.size() > 1U) {
      last_multi_ref_node = pre_node;
    }
    if (peer_out_nodes.size() < 1U) {
      return ge::SUCCESS;
    }
    pre_node = peer_out_nodes[0];
    if (found_nodes.find(pre_node) != found_nodes.end()) {
      already_found = true;
      return ge::SUCCESS;
    }
    found_nodes.insert(pre_node);
  }
  return ge::SUCCESS;
}

// Forward declaration for recursive use
Status FindAndInsertTranspose(
    ge::AscGraph &asc_graph, const ge::NodePtr &node,
    const std::unordered_map<ge::NodePtr,
                             std::vector<std::pair<int64_t, int64_t> > > &node_to_transpose_info,
    std::unordered_set<ge::NodePtr> &updated_nodes,
    std::unordered_set<ge::NodePtr> &found_nodes);

Status FindAndInsertTranspose(
    ge::AscGraph &asc_graph, const ge::NodePtr &node,
    const std::unordered_map<ge::NodePtr,
                             std::vector<std::pair<int64_t, int64_t> > > &node_to_transpose_info,
    std::unordered_set<ge::NodePtr> &updated_nodes,
    std::unordered_set<ge::NodePtr> &found_nodes) {
  // Already processed or terminal
  if (found_nodes.find(node) != found_nodes.end() || IsTerminalNode(node)) {
    return ge::SUCCESS;
  }
  found_nodes.insert(node);

  // Check if all input loads have the same transpose
  bool all_have_same_transpose = true;
  std::vector<std::pair<int64_t, int64_t> > transpose_info;
  GE_ASSERT_SUCCESS(CheckAllInputsHaveTranspose(asc_graph, node, node_to_transpose_info,
                                                all_have_same_transpose, transpose_info));

  if (all_have_same_transpose) {
    GE_ASSERT_TRUE(!transpose_info.empty());
    auto it = node_to_transpose_info.find(node);

    if (it == node_to_transpose_info.end()) {
      // Node is not in map (not a Store) — need to insert transpose at branch point
      ge::NodePtr first_multi_input_node = nullptr;
      ge::NodePtr last_multi_ref_node = nullptr;
      bool already_found = false;
      GE_ASSERT_SUCCESS(FindSomePreNode(node, first_multi_input_node, last_multi_ref_node,
                                        found_nodes, already_found));

      if (first_multi_input_node != nullptr) {
        GE_ASSERT_SUCCESS(InsertTransposeBeforeNode(asc_graph, first_multi_input_node, transpose_info,
                                                     updated_nodes, found_nodes));
      } else if (last_multi_ref_node != nullptr) {
        GE_ASSERT_SUCCESS(InsertTransposeBeforeNode(asc_graph, last_multi_ref_node, transpose_info,
                                                     updated_nodes, found_nodes));
      } else if (already_found) {
        return ge::SUCCESS;
      } else {
        GE_ASSERT_SUCCESS(InsertTransposeBeforeNode(asc_graph, node, transpose_info,
                                                     updated_nodes, found_nodes));
      }
    } else if (node->GetType() == ge::ascir_op::Store::Type) {
      // Store has transpose — cancel out, just update predecessors
      GELOGI("graph %s: transpose cancels at store %s, updating predecessors.",
             asc_graph.GetName().c_str(), node->GetName().c_str());
      GE_ASSERT_SUCCESS(UpdatePreOutNodeTensorInfo(node, transpose_info, updated_nodes, false));
    }
  } else {
    // Not all inputs have same transpose — recurse into predecessors
    for (size_t i = 0U; i < node->GetInDataNodesSize(); ++i) {
      const auto in_anchor = node->GetInDataAnchor(static_cast<int32_t>(i));
      GE_ASSERT_NOTNULL(in_anchor);
      const auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
      GE_ASSERT_NOTNULL(peer_out_anchor);
      const auto peer_out_node = peer_out_anchor->GetOwnerNode();
      GE_ASSERT_NOTNULL(peer_out_node);
      GE_ASSERT_SUCCESS(FindAndInsertTranspose(asc_graph, peer_out_node, node_to_transpose_info,
                                               updated_nodes, found_nodes));
    }
  }
  return ge::SUCCESS;
}

// Phase 2 entry point: transpose backward propagation
Status TransposeBackward(ge::AscGraph &asc_graph,
                         int64_t transpose_count,
                         std::unordered_map<ge::NodePtr,
                                            std::vector<std::pair<int64_t, int64_t> > > &node_to_transpose_info) {
  if (transpose_count == 0) {
    GELOGI("graph %s has no residual transposes after Phase 1.", asc_graph.GetName().c_str());
    return ge::SUCCESS;
  }

  GELOGI("graph %s has %" PRId64 " residual transposes, starting backward propagation.",
         asc_graph.GetName().c_str(), transpose_count);

  if (transpose_count == 1) {
    // Single transpose: just insert at the node
    auto it = node_to_transpose_info.begin();
    GE_ASSERT_TRUE(it != node_to_transpose_info.end());
    std::unordered_set<ge::NodePtr> updated_nodes;
    std::unordered_set<ge::NodePtr> found_nodes;
    auto transpose_info = it->second;
    if (it->first->GetType() == ge::ascir_op::Load::Type ||
        it->first->GetType() == ge::ascir_op::Gather::Type) {
      // Insert after Load/Gather
      GE_ASSERT_SUCCESS(InsertTransposeBeforeNode(asc_graph, it->first, transpose_info,
                                                   updated_nodes, found_nodes));
    } else {
      // Insert before Store
      GE_ASSERT_SUCCESS(InsertTransposeBeforeNode(asc_graph, it->first, transpose_info,
                                                   updated_nodes, found_nodes));
    }
  } else {
    // Multiple transposes: backward propagation from Store nodes
    std::unordered_set<ge::NodePtr> updated_nodes;
    std::unordered_set<ge::NodePtr> found_nodes;
    for (const auto &node: asc_graph.GetAllNodes()) {
      if (node->GetType() == ge::ascir_op::Store::Type) {
        GELOGI("graph %s: starting backward from store %s.", asc_graph.GetName().c_str(),
               node->GetName().c_str());
        GE_ASSERT_SUCCESS(FindAndInsertTranspose(asc_graph, node, node_to_transpose_info,
                                                  updated_nodes, found_nodes));
      }
    }
  }
  return ge::SUCCESS;
}

} // namespace

ge::Status OptimizeTransposeForAscGraph(ge::AscGraph &asc_graph) {
  GraphPropertiesCache cache(asc_graph);
  if (cache.HasCube()) {
    GELOGI("Graph %s is cube type, skip transpose optimization.", asc_graph.GetName().c_str());
    return ge::SUCCESS;
  }

  // Count transpose nodes
  int64_t transpose_count = 0;
  for (const auto &node: asc_graph.GetAllNodes()) {
    if (ScheduleUtils::IsTranspose(node)) {
      transpose_count++;
    }
  }
  if (transpose_count <= 1) {
    GELOGI("Graph %s has %" PRId64 " transpose nodes, skip optimization.", asc_graph.GetName().c_str(),
           transpose_count);
    return ge::SUCCESS;
  }

  // 1. Delete all transpose and broadcast nodes
  GE_ASSERT_SUCCESS(DelAllTransposeAndBroadcastNodes(asc_graph));

  // 2. Collect graph axis
  const auto graph_attr = ge::AscGraphUtils::GetComputeGraph(asc_graph)->GetAttrsGroup<ge::AscGraphAttr>();
  GE_ASSERT_NOTNULL(graph_attr);
  std::vector<int64_t> graph_axis;
  graph_axis.reserve(graph_attr->axis.size());
  for (const auto &axis: graph_attr->axis) {
    graph_axis.push_back(axis->id);
  }

  // 3. Find unique loop axes from Load/Store/Gather
  std::vector<std::vector<int64_t> > unique_loop_axes;
  GE_ASSERT_SUCCESS(FindUniqueLoopAxesForLoadStore(asc_graph, unique_loop_axes));
  if (unique_loop_axes.size() <= 1U) {
    GELOGI("only one or zero unique loop axes in graph %s, don't need to optimize transpose count.",
           asc_graph.GetName().c_str());
    return ge::SUCCESS;
  }

  // 4. Count expected transposes for each candidate axis
  std::vector<std::pair<int64_t, int64_t> > load_store_transpose_cnt(unique_loop_axes.size(), {0, 0});
  GE_ASSERT_SUCCESS(CountExpectedTransposesForLoopAxis(asc_graph, unique_loop_axes, load_store_transpose_cnt));

  // 5. Select optimal loop axis
  auto optimal_index = FindOptimalTransposeCount(load_store_transpose_cnt);
  const auto &optimal_loop_axes = unique_loop_axes[optimal_index];
  GELOGI("graph %s select optimal loop axes: %s.", asc_graph.GetName().c_str(),
         AxisVectorToString(optimal_loop_axes).c_str());

  // 6. Phase 1: Apply optimal axis to graph
  GE_ASSERT_SUCCESS(UpdateAscGraphWithAppliedLoopAxis(asc_graph, graph_axis, optimal_loop_axes));

  // 7. Phase 2: Collect residual transpose info and do backward propagation
  int64_t residual_transpose_count = 0;
  std::unordered_map<ge::NodePtr, std::vector<std::pair<int64_t, int64_t> > > node_to_transpose_info;
  GE_ASSERT_SUCCESS(GetTransposeInfos(asc_graph, optimal_loop_axes, residual_transpose_count,
                                       node_to_transpose_info));
  GE_ASSERT_SUCCESS(TransposeBackward(asc_graph, residual_transpose_count, node_to_transpose_info));

  // 8. Topological sort
  pre_process::TopologicalSorting(ge::AscGraphUtils::GetComputeGraph(asc_graph));

  return ge::SUCCESS;
}
} // namespace pre_process
} // namespace optimize
