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

Status ApplySwap(std::vector<int64_t> &axis, std::vector<ge::Expression> &repeats,
                 std::vector<ge::Expression> &strides, std::vector<int64_t> &sched_axis,
                 const std::pair<int64_t, int64_t> &swap) {
  auto it1 = std::find(axis.begin(), axis.end(), swap.first);
  auto it2 = std::find(axis.begin(), axis.end(), swap.second);
  if (it1 != axis.end() && it2 != axis.end()) {
    std::swap(*it1, *it2);
    size_t index1 = static_cast<size_t>(std::distance(axis.begin(), it1));
    size_t index2 = static_cast<size_t>(std::distance(axis.begin(), it2));
    std::swap(repeats[index1], repeats[index2]);
    std::swap(strides[index1], strides[index2]);
    std::swap(sched_axis[index1], sched_axis[index2]);
  } else {
    return ge::FAILED;
  }
  return ge::SUCCESS;
}

Status ApplySwaps(std::vector<int64_t> &axis, std::vector<ge::Expression> &repeats,
                  std::vector<ge::Expression> &strides, std::vector<int64_t> &sched_axis,
                  const std::vector<std::pair<int64_t, int64_t> > &swaps) {
  for (const auto &swap: swaps) {
    GE_ASSERT_SUCCESS(ApplySwap(axis, repeats, strides, sched_axis, swap));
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
  // 优先选择 store_count == 0 的轴，其次 total 最小，再其次 load_count 最小
  size_t best_index = 0;
  // 第一轮：找 store_count == 0 且 total 最小的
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
  // 第二轮：没有 store_count == 0 的，找 total 最小且 load_count 最小的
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

// ====================== Update Graph ======================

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
        GE_ASSERT_SUCCESS(ApplySwaps(output_attr->axis, output_attr->repeats, output_attr->strides,
                                     sched_axis, output_attr_transpose_info));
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

  // 6. Apply optimal axis to graph
  GE_ASSERT_SUCCESS(UpdateAscGraphWithAppliedLoopAxis(asc_graph, graph_axis, optimal_loop_axes));

  // 7. Topological sort
  pre_process::TopologicalSorting(ge::AscGraphUtils::GetComputeGraph(asc_graph));

  return ge::SUCCESS;
}
} // namespace pre_process
} // namespace optimize
