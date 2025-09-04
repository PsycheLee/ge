/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "autoschedule.h"
#include <algorithm>
#include <cstddef>
#include <numeric>
#include <list>
#include <sstream>
#include <string>
#include <queue>
#include "ascir.h"
#include "ascir_utils.h"
#include "schedule_utils.h"
#include "common_utils.h"
#include "graph_utils.h"
#include "node_utils.h"
#include "ascendc_ir/core/ascendc_ir_impl.h"
#include "alignment_handler.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "autoschedule/template_generator_handler.h"

namespace {
bool CompareByOrderInTensorAxis(const int64_t &lhs, const int64_t &rhs, const std::vector<int64_t> &tensor_axes) {
  auto iter_lhs = std::find(tensor_axes.begin(), tensor_axes.end(), lhs);
  auto iter_rhs = std::find(tensor_axes.begin(), tensor_axes.end(), rhs);
  return iter_lhs < iter_rhs;
}

bool IsRedundantBroadcast(const ascir::ImplGraph &impl_graph, const ge::AscNodePtr &brc_node,
                          const ge::AscNodePtr &pre_node, const uint32_t pre_node_out_index) {
  std::vector<ge::Expression> in_vec_repeats;
  const auto &in_attr = pre_node->outputs[pre_node_out_index].attr;
  GE_WARN_ASSERT(optimize::ScheduleUtils::GetVectorRepeats(in_attr.repeats, in_attr.axis, in_attr.vectorized_axis,
                                                           in_vec_repeats) == ge::SUCCESS);
  std::vector<ge::Expression> out_vec_repeats;
  GE_WARN_ASSERT(optimize::ScheduleUtils::GetNodeOutVectorRepeats(brc_node, out_vec_repeats) == ge::SUCCESS);

  if (out_vec_repeats.size() != in_vec_repeats.size()) {
    GELOGD("Graph [%s] Broadcast [%s] output vector strides.size(%zu) != in vector strides.size(%zu), skip it",
           impl_graph.GetName().c_str(), brc_node->GetNamePtr(), out_vec_repeats.size(), in_vec_repeats.size());
    return false;
  }
  for (size_t idx = 0; idx < out_vec_repeats.size(); idx++) {
    if (ge::SymbolicUtils::StaticCheckEq(out_vec_repeats[idx], in_vec_repeats[idx]) != ge::TriBool::kTrue) {
      return false;
    }
  }

  return true;
}

/**
 *    pre_pre_node
 *        |
 *    pre_node(broadcast)
 *       |
 *    brc_node(broadcast)
 */
bool IsContinuesBroadcast(const ascir::ImplGraph &impl_graph, const ge::AscNodePtr &brc_node,
                          const ge::AscNodePtr &pre_node) {
  if (!optimize::ScheduleUtils::IsBroadcast(pre_node) || pre_node->GetOutNodesSize() != 1UL ||
      pre_node->GetInNodesSize() != 1UL) {
    return false;
  }
  const auto &in_nodes = pre_node->GetInDataNodes();
  if (ge::ops::IsOps<ge::ascir_op::Scalar>(in_nodes.at(0UL))) {
    GELOGD("Input of Broadcast[%s] is Scalar[%s], support.", brc_node->GetNamePtr(), in_nodes.at(0UL)->GetNamePtr());
    return true;
  }
  auto &in_vec_axis = pre_node->inputs[0].attr.vectorized_axis;
  auto &out_vec_axis = brc_node->outputs[0].attr.vectorized_axis;
  if (in_vec_axis.size() != out_vec_axis.size() || in_vec_axis.size() <= 1UL) {
    return false;
  }

  std::vector<ge::Expression> in_vec_repeats;
  if (optimize::ScheduleUtils::GetNodeInputVectorRepeats(pre_node, in_vec_repeats) != ge::SUCCESS) {
    GELOGD("Graph [%s], get [%s] input vector repeats failed.", impl_graph.GetName().c_str(), pre_node->GetNamePtr());
    return false;
  }
  std::vector<ge::Expression> out_vec_repeats;
  if (optimize::ScheduleUtils::GetNodeOutVectorRepeats(brc_node, out_vec_repeats) != ge::SUCCESS) {
    GELOGD("Graph [%s], get [%s] output vector repeats failed.", impl_graph.GetName().c_str(), brc_node->GetNamePtr());
    return false;
  }

  if (optimize::ScheduleUtils::IsContinuesBroadcast(in_vec_repeats, out_vec_repeats)) {
    GELOGD("Graph [%s], [%s] and [%s], find continues broadcast", impl_graph.GetName().c_str(), brc_node->GetNamePtr(),
           pre_node->GetNamePtr());
    return true;
  }

  if (optimize::ScheduleUtils::IsIntervalBroadcast(in_vec_repeats, out_vec_repeats)) {
    GELOGD("Graph [%s], [%s] and [%s], find interval broadcast(ABAB/BABA)", impl_graph.GetName().c_str(),
           brc_node->GetNamePtr(), pre_node->GetNamePtr());
    return true;
  }
  return false;
}

void AppendAxisOrder(const std::vector<size_t> &axes_order, size_t group_axis_size, size_t last_ub_size,
                     size_t current_ub_size, std::vector<size_t> &vectorized_axes_order) {
  const auto axis_count = static_cast<int64_t>(current_ub_size - last_ub_size);
  const auto inner_axis_begin_idx = static_cast<int64_t>(group_axis_size) - axis_count;
  const auto inner_axis_end_idx = inner_axis_begin_idx + axis_count;
  vectorized_axes_order.insert(vectorized_axes_order.end(), axes_order.begin() + inner_axis_begin_idx,
                               axes_order.begin() + inner_axis_end_idx);
}

void AdjustAxisOrderOffsets(std::vector<size_t> &axes_order, size_t start_idx, size_t end_idx, size_t offset) {
  for (size_t i = start_idx; i < end_idx; ++i) {
    axes_order[i] += offset;
  }
}
}  // namespace
namespace optimize::autoschedule {
// Ensure the axes order starts from 0 and increments sequentially.
static void NormalizeAxisOrder(AxisGroup &axes_group) {
  std::vector<size_t> temp = axes_group.axes_order;
  std::sort(temp.begin(), temp.end());
  auto last = std::unique(temp.begin(), temp.end());
  temp.erase(last, temp.end());
  for (auto &num : axes_group.axes_order) {
    auto it = std::lower_bound(temp.begin(), temp.end(), num);
    num = std::distance(temp.begin(), it);
  }
}

static void GetOuterAxes(const std::vector<ascir::AxisId> &axes_group, const ascir::AxisId &ub_tiling_id,
                         const ascir::Axis &ub_tiling_outer_axis, const std::vector<size_t> &axes_order,
                         std::vector<ascir::AxisId> &outer_axes, std::vector<size_t> &outer_axes_index,
                         size_t axes_orderindex) {
  for (const ascir::AxisId axis_id : axes_group) {
    if (axis_id != ub_tiling_id) {
      outer_axes.push_back(axis_id);
      outer_axes_index.push_back(axes_order[axes_orderindex++]);
    } else if (axis_id == ub_tiling_id) {
      outer_axes.push_back(ub_tiling_outer_axis.id);
      outer_axes_index.push_back(axes_order[axes_orderindex++]);
      break;
    }
  }
}

Status Scheduler::ReduceBlockTiling(std::vector<ascir::AxisId> &tile_out_axes,
                                    const std::vector<ascir::AxisId> &reduce_outer_axes,
                                    const std::vector<ascir::AxisId> &non_reduce_outer_axes) {
  // 计算所有A轴大小
  tiling_case_.a_org_size = ge::sym::kSymbolOne;
  for (auto y : axes_group_.y_group) {
    auto axis = graph_.FindAxis(y);
    GE_ASSERT_NOTNULL(axis, "Cannot find axis with id:[%ld].", y);
    tiling_case_.a_org_size = tiling_case_.a_org_size * axis->size;
  }

  if (reduce_outer_axes.size() > 1UL) {
    tiling_case_.reduce_block_tiling_id = graph_.MergeAxis(reduce_outer_axes)->id;
    tiling_case_.merge_reduce_id = tiling_case_.reduce_block_tiling_id;
  } else {
    GE_ASSERT_TRUE((reduce_outer_axes.size() == 1UL), "No reduce outer axis.");
    tiling_case_.reduce_block_tiling_id = reduce_outer_axes[0UL];
  }

  ascir::AxisId non_reduce_axis = kDefaultAxisId;
  if (non_reduce_outer_axes.size() > 1UL) {
    non_reduce_axis = graph_.MergeAxis(non_reduce_outer_axes)->id;
    tiling_case_.merge_no_reduce_id = non_reduce_axis;
  } else {
    GE_ASSERT_TRUE((non_reduce_outer_axes.size() == 1UL), "No non_reduce outer axis.");
    non_reduce_axis = non_reduce_outer_axes[0UL];
  }

  TileTiling(tiling_case_.reduce_block_tiling_id, tiling_case_.reduce_block_tiling);
  tiling_case_.rm_org_size = tiling_case_.reduce_block_tiling.first->size;
  auto block_axis = graph_.MergeAxis({non_reduce_axis, tiling_case_.reduce_block_tiling.first->id});
  tiling_case_.block_tiling_id = block_axis->id;
  tile_out_axes.push_back(block_axis->id);
  tile_out_axes.push_back(tiling_case_.reduce_block_tiling.second->id);
  return ge::SUCCESS;
}

Status Scheduler::Tiling(std::vector<ascir::AxisId> &tile_out_axes) {
  // split ub
  TileTiling(tiling_case_.ub_tiling_id_x, tiling_case_.ub_tiling_x);
  TileTiling(tiling_case_.ub_tiling_id_y, tiling_case_.ub_tiling_y);
  TileTiling(tiling_case_.ub_tiling_id_r, tiling_case_.ub_tiling_r);

  // reorder axes to original order, x group和y group都有值的时候才需要reorder
  std::vector<ascir::AxisId> non_reduce_outer_axes;
  std::vector<ascir::AxisId> reduce_outer_axes;
  std::vector<size_t> non_reduce_outer_axes_index;
  std::vector<size_t> reduce_outer_axes_index;
  size_t axes_orderindex = 0UL;
  if (HasXGroup()) {
    GetOuterAxes(axes_group_.x_group, tiling_case_.ub_tiling_id_x, *(tiling_case_.ub_tiling_x.first),
                 axes_group_.axes_order, non_reduce_outer_axes, non_reduce_outer_axes_index, axes_orderindex);
    axes_orderindex += axes_group_.x_group.size();
  }
  GetOuterAxes(axes_group_.y_group, tiling_case_.ub_tiling_id_y, *(tiling_case_.ub_tiling_y.first),
               axes_group_.axes_order, non_reduce_outer_axes, non_reduce_outer_axes_index, axes_orderindex);
  axes_orderindex += axes_group_.y_group.size();
  // todo: transpose reorder, 考虑transpose分组中轴相同的场景

  if (HasRGroup()) {
    GetOuterAxes(axes_group_.r_group, tiling_case_.ub_tiling_id_r, *(tiling_case_.ub_tiling_r.first),
                 axes_group_.axes_order, reduce_outer_axes, reduce_outer_axes_index, axes_orderindex);
  }
  // todo: transpose reorder

  if (tiling_case_.reduce_is_block) {
    return ReduceBlockTiling(tile_out_axes, reduce_outer_axes, non_reduce_outer_axes);
  }

  // fuse outer non reduce axes and reduce axes
  int64_t attr_axis = -1L;
  int64_t params_size = -1L;
  bool has_gather = ScheduleUtils::GetGatherParams(graph_, attr_axis, params_size);
  if (non_reduce_outer_axes.size() > 1UL) {
    if (has_gather) {
      // gather方案，尾轴(非单轴)和非尾轴场景暂时都使用同样的外轴切B、内轴切T的方案。
      if (!(attr_axis == params_size - 1 && attr_axis == 0)) {
        tiling_case_.block_tiling_id = non_reduce_outer_axes[0];
      }
    } else {
      auto new_axis = graph_.MergeAxis(non_reduce_outer_axes);
      tiling_case_.block_tiling_id = new_axis->id;
    }
  } else {
    GE_ASSERT_TRUE((non_reduce_outer_axes.size() == 1UL), "No block axis.");
    tiling_case_.block_tiling_id = non_reduce_outer_axes[0UL];
  }

  // fuse reduce axis
  if (reduce_outer_axes.size() > 1) {
    tiling_case_.reduce_outer_id = graph_.MergeAxis(reduce_outer_axes)->id;
    reduce_outer_axes = {tiling_case_.reduce_outer_id};
  } else if (reduce_outer_axes.size() == 1) {
    tiling_case_.reduce_outer_id = reduce_outer_axes.front();
  }

  // split block
  if (tiling_case_.block_tiling_id != kDefaultAxisId) {
    tiling_case_.block_tling = graph_.BlockSplit(tiling_case_.block_tiling_id);
    tile_out_axes.push_back(tiling_case_.block_tling.first->id);
    tile_out_axes.push_back(tiling_case_.block_tling.second->id);
    // todo only for gather
    if (has_gather) {
      if (non_reduce_outer_axes.size() > 1) {
        tile_out_axes.insert(tile_out_axes.end(), non_reduce_outer_axes.begin() + 1, non_reduce_outer_axes.end());
      }
    }
    if (HasRGroup()) {
      tile_out_axes.insert(tile_out_axes.end(), reduce_outer_axes.begin(), reduce_outer_axes.end());
    }
  }
  return ge::SUCCESS;
}

void Scheduler::ReorderAndAppendVectorizedAxes(const ascir::NodeView &node,
                                               const std::vector<ascir::AxisId> &vectorized_axes,
                                               const std::vector<size_t> &vectorized_axes_order,
                                               std::vector<ascir::AxisId> &node_new_sched_axes) const {
  std::vector<ascir::AxisId> node_vectorized_axes = vectorized_axes;
  std::vector<size_t> node_vectorized_axes_order = vectorized_axes_order;

  auto axes = node->attr.sched.axis;
  const auto &n_group = this->axes_group_.n_group;
  if (!(reduce_template_ == optimize::ReduceTemplateType::kAllLoad)) {
    for (size_t i = 0UL; i < axes.size(); ++i) {
      if (std::find(n_group.begin(), n_group.end(), axes[i]) != n_group.end()) {
        node_vectorized_axes.push_back(axes[i]);
        node_vectorized_axes_order.push_back(i);
      }
    }
  }

  // reorder vectorized axis by original node axis order
  std::vector<size_t> base_order(node_vectorized_axes_order.size());
  std::iota(base_order.begin(), base_order.end(), 0UL);
  std::sort(base_order.begin(), base_order.end(), [&node_vectorized_axes_order](size_t a, size_t b) {
    return node_vectorized_axes_order[a] < node_vectorized_axes_order[b];
  });

  std::vector<ascir::AxisId> sorted_node_vectorized_axes;
  sorted_node_vectorized_axes.reserve(base_order.size());
  for (const size_t index : base_order) {
    sorted_node_vectorized_axes.push_back(node_vectorized_axes[index]);
  }
  node_new_sched_axes.insert(node_new_sched_axes.end(), sorted_node_vectorized_axes.begin(),
                             sorted_node_vectorized_axes.end());
  for (auto &output : node->outputs()) {
    output->attr.vectorized_axis = sorted_node_vectorized_axes;
  }

  if (!sorted_node_vectorized_axes.empty()) {
    node->attr.sched.loop_axis = sorted_node_vectorized_axes[0UL];
  }
}

// R 切多核场景，reduce_block_id 是R用于切多核部分
Status Scheduler::ModifyStoreAfterReduce(ascir::NodeView &node, ascir::AxisId reduce_block_id) {
  auto reduce_block_axis = graph_.FindAxis(reduce_block_id);
  GE_ASSERT_NOTNULL(reduce_block_axis, "Cannot find reduce block axis with id:[%ld].", reduce_block_id);
  for (auto &output : node->outputs()) {
    GE_ASSERT_NOTNULL(output);
    auto &output_attr = output->attr;
    ascir::SizeExpr size_product = ge::sym::kSymbolOne;
    for (auto repeat : output_attr.repeats) {
      size_product = size_product * repeat;
    }
    auto iter = std::find(output_attr.axis.begin(), output_attr.axis.end(), reduce_block_id);
    GE_ASSERT_TRUE(iter != output_attr.axis.end(), "Can not find axis [%ld] from [%s]'s output tensor.",
                   reduce_block_id, node->GetNamePtr());
    size_t index = std::distance(output_attr.axis.begin(), iter);
    GE_ASSERT_TRUE(index < output_attr.repeats.size(), "Repeats of [%s]'s output tensor not greater than [%lu].",
                   node->GetNamePtr(), index);
    GE_ASSERT_TRUE(index < output_attr.strides.size(), "Strides of [%s]'s output tensor not greater than [%lu].",
                   node->GetNamePtr(), index);
    output_attr.repeats[index] = reduce_block_axis->size;
    output_attr.strides[index] = size_product;
  }
  return ge::SUCCESS;
}

Status Scheduler::ApplyTilingOneNode(ascir::NodeView &node, bool is_store_after_reduce) {
  ApplyTiling(node, tiling_case_.ub_tiling_id_x, tiling_case_.ub_tiling_x);
  ApplyTiling(node, tiling_case_.ub_tiling_id_y, tiling_case_.ub_tiling_y);
  ApplyTiling(node, tiling_case_.ub_tiling_id_r, tiling_case_.ub_tiling_r);

  if (tiling_case_.merge_reduce_id != kDefaultAxisId) {
    auto merged_axes = graph_.FindAxis(tiling_case_.merge_reduce_id);
    GE_ASSERT_NOTNULL(merged_axes, "Cannot find merged axis with id:[%ld].", tiling_case_.merge_reduce_id);
    graph_.ApplySchedAxisMerge(node, tiling_case_.merge_reduce_id);
    if (is_store_after_reduce) {
      graph_.ApplyTensorAxisMerge(node, tiling_case_.merge_reduce_id);
    }
  }
  if (tiling_case_.merge_no_reduce_id != kDefaultAxisId) {
    auto merged_axes = graph_.FindAxis(tiling_case_.merge_no_reduce_id);
    GE_ASSERT_NOTNULL(merged_axes, "Cannot find merged axis with id:[%ld].", tiling_case_.merge_no_reduce_id);
    graph_.ApplySchedAxisMerge(node, tiling_case_.merge_no_reduce_id);
  }
  ApplyTiling(node, tiling_case_.reduce_block_tiling_id, tiling_case_.reduce_block_tiling);

  auto tile_block_axis = graph_.FindAxis(tiling_case_.block_tiling_id);
  GE_ASSERT_NOTNULL(tile_block_axis, "Cannot find block out axis with id:[%ld].", tiling_case_.block_tiling_id);
  if (tile_block_axis->type == ascir::Axis::Type::kAxisTypeMerged) {
    graph_.ApplySchedAxisMerge(node, tiling_case_.block_tiling_id);
  }

  auto reduce_out_axis = graph_.FindAxis(tiling_case_.reduce_outer_id);
  if (reduce_out_axis != nullptr && reduce_out_axis->type == ascir::Axis::Type::kAxisTypeMerged) {
    graph_.ApplySchedAxisMerge(node, tiling_case_.reduce_outer_id);
  }

  if (tiling_case_.reduce_is_block) {
    // 替换 reduce_block_tiling_id 轴对应的repeat 和 stride
    if (is_store_after_reduce) {
      ModifyStoreAfterReduce(node, tiling_case_.reduce_block_tiling.first->id);
    }
  } else {
    // 多核切R场景，block_tiling_id 是merge出来的, 不需要ApplyTiling
    ApplyTiling(node, tiling_case_.block_tiling_id, tiling_case_.block_tling);
  }
  return ge::SUCCESS;
}

static void FindInnerAxes(vector<ascir::AxisId> &vectorize_axis, const std::vector<ascir::AxisId> &axis_group,
                          ascir::AxisId ub_tiling_id, const std::pair<ge::AxisPtr, ge::AxisPtr> &ub_tiling) {
  bool find_tile_in = false;
  for (const auto &axis : axis_group) {
    if (axis == ub_tiling_id) {
      find_tile_in = true;
      vectorize_axis.push_back(ub_tiling.second->id);
      continue;
    }

    if (find_tile_in) {
      vectorize_axis.push_back(axis);
    }
  }
}

void Scheduler::Vectorize(std::vector<ascir::AxisId> &vectorized_axes, std::vector<size_t> &vectorized_axes_order) {
  size_t last_ub_size = 0UL;
  size_t group_axis_size = 0UL;
  const auto &axes_order = axes_group_.axes_order;
  if (HasXGroup()) {
    FindInnerAxes(vectorized_axes, axes_group_.x_group, tiling_case_.ub_tiling_id_x, tiling_case_.ub_tiling_x);
    const size_t current_ub_size = vectorized_axes.size();
    group_axis_size += axes_group_.x_group.size();
    AppendAxisOrder(axes_order, group_axis_size, last_ub_size, current_ub_size, vectorized_axes_order);
    last_ub_size = current_ub_size;
  }
  // y_group 一定非空
  {
    const size_t prev_ub_size = last_ub_size;
    FindInnerAxes(vectorized_axes, axes_group_.y_group, tiling_case_.ub_tiling_id_y, tiling_case_.ub_tiling_y);
    const size_t current_ub_size = vectorized_axes.size();
    group_axis_size += axes_group_.y_group.size();
    AppendAxisOrder(axes_order, group_axis_size, prev_ub_size, current_ub_size, vectorized_axes_order);
    last_ub_size = current_ub_size;
  }

  if (HasRGroup()) {
    const size_t prev_ub_size = last_ub_size;
    group_axis_size += axes_group_.r_group.size();
    FindInnerAxes(vectorized_axes, axes_group_.r_group, tiling_case_.ub_tiling_id_r, tiling_case_.ub_tiling_r);
    const size_t current_ub_size = vectorized_axes.size();
    AppendAxisOrder(axes_order, group_axis_size, prev_ub_size, current_ub_size, vectorized_axes_order);

    // 带reduce 需要在ub内确保向量化轴是RA或者AR排布
    const size_t offset = axes_order.size();
    if (is_last_axis_reduce_) {
      AdjustAxisOrderOffsets(vectorized_axes_order, prev_ub_size, current_ub_size, offset);
    } else {
      AdjustAxisOrderOffsets(vectorized_axes_order, 0, prev_ub_size, offset);
    }
    last_ub_size = current_ub_size;
  }

  bool has_reduce = ScheduleUtils::HasComputeType(graph_, ge::ComputeType::kComputeReduce);
  if (has_reduce && !HasRGroup()) {
    vectorized_axes.insert(vectorized_axes.end(), axes_group_.n_group.begin(), axes_group_.n_group.end());

    const size_t prev_ub_size = last_ub_size;
    group_axis_size += axes_group_.n_group.size();
    const size_t current_ub_size = vectorized_axes.size();
    const auto axis_count = static_cast<int64_t>(current_ub_size - prev_ub_size);
    const auto inner_axis_begin_idx = static_cast<int64_t>(group_axis_size) - axis_count;
    for (int64_t i = inner_axis_begin_idx; i < inner_axis_begin_idx + axis_count; ++i) {
      vectorized_axes_order.push_back(i);
    }

    const size_t offset = axes_order.size();
    if (is_last_axis_reduce_) {
      AdjustAxisOrderOffsets(vectorized_axes_order, prev_ub_size, current_ub_size, offset);
    } else {
      AdjustAxisOrderOffsets(vectorized_axes_order, 0, prev_ub_size, offset);
    }
  }
}

Status Scheduler::RemoveRedundantBroadcastNode(const ascir::ImplGraph &impl_graph) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (!ScheduleUtils::IsBroadcast(node) || node->inputs.Size() != 1) {
      continue;
    }
    auto in_data_anchor = node->GetInDataAnchor(0);
    GE_CHECK_NOTNULL(in_data_anchor);
    auto pre_node_out_anchor = in_data_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(pre_node_out_anchor);
    auto pre_node = std::dynamic_pointer_cast<ge::AscNode>(pre_node_out_anchor->GetOwnerNode());
    GE_CHECK_NOTNULL(pre_node);
    auto pre_node_out_index = static_cast<uint32_t>(pre_node_out_anchor->GetIdx());
    GE_CHK_BOOL_RET_STATUS(pre_node_out_index < pre_node->GetAllOutDataAnchorsSize(), ge::FAILED,
                           "Broadcast input node %s[%s] output data anchor size is %u, but out anchor index is %u",
                           pre_node->GetTypePtr(), pre_node->GetNamePtr(), pre_node->GetAllOutDataAnchorsSize(),
                           pre_node_out_index);

    if (IsRedundantBroadcast(impl_graph, node, pre_node, pre_node_out_index)) {
      GELOGD("Graph [%s] Broadcast [%s] is redundant, remove it.", impl_graph.GetName().c_str(), node->GetNamePtr());
      GE_ASSERT_SUCCESS(ScheduleUtils::RemoveNode(impl_graph, node, pre_node_out_anchor));
    } else if (IsContinuesBroadcast(impl_graph, node, pre_node)) {
      GELOGD("Graph [%s] Broadcast [%s] is continues, remove it.", impl_graph.GetName().c_str(),
             pre_node->GetNamePtr());
      node->inputs[0].attr = pre_node->inputs[0].attr;
      GE_CHECK_NOTNULL(pre_node->GetInDataAnchor(0));
      auto pre_pre_node_out_anchor = pre_node->GetInDataAnchor(0)->GetPeerOutAnchor();
      GE_ASSERT_NOTNULL(pre_pre_node_out_anchor);
      GE_ASSERT_SUCCESS(ScheduleUtils::RemoveNode(impl_graph, pre_node, pre_pre_node_out_anchor));
    } else {
      GELOGD("Graph [%s] Broadcast [%s] is useful, keep it.", impl_graph.GetName().c_str(), node->GetNamePtr());
    }
  }
  return ge::SUCCESS;
}

Status Scheduler::DoScheduler() {
  RemoveDuplicatedAxisFromGroup();
  std::vector<ascir::AxisId> new_sched_axes;
  std::vector<ascir::AxisId> vectorized_axes;
  std::vector<size_t> vectorized_axes_order;
  GE_CHK_STATUS_RET(Tiling(new_sched_axes), "Failed to gen outer axis, graph:[%s].", graph_.GetName().c_str());
  Vectorize(vectorized_axes, vectorized_axes_order);
  GE_CHK_STATUS_RET(ApplyTiling(new_sched_axes, vectorized_axes, vectorized_axes_order));
  GE_CHK_STATUS_RET(RemoveRedundantBroadcastNode(graph_));
  GE_ASSERT_SUCCESS(AlignmentHandler::AlignVectorizedStrides(graph_));
  ascir::utils::DumpGraph(graph_, "AfterDoTiling");
  return ge::SUCCESS;
}

// 非reduce场景应该将向量化轴调整为tensor中的相对顺序, 带reduce场景由于tiling策略已经做了特别的reorder,需要跳过
// tiling策略暂时无法支持具有reduce和transpose融合的场景
void Scheduler::ReorderVectorizeAxes(ge::AscNodePtr &node, bool has_reduce) const {
  if (has_reduce) {
    return;
  }
  for (auto &output : node->outputs()) {
    auto origin_vectorized_axes = output->attr.vectorized_axis;
    auto tensor_axis = output->attr.axis;
    std::sort(origin_vectorized_axes.begin(), origin_vectorized_axes.end(),
              [&tensor_axis](const int64_t &lhs, const int64_t &rhs) {
                return CompareByOrderInTensorAxis(lhs, rhs, tensor_axis);
              });
    output->attr.vectorized_axis = origin_vectorized_axes;
  }
}

Status Scheduler::ApplyTiling(const std::vector<ascir::AxisId> &new_sched_axes,
                              const std::vector<ascir::AxisId> &vectorized_axes,
                              const std::vector<size_t> &vectorized_axes_order) {
  bool is_reduce_after = false;
  bool has_reduce = ScheduleUtils::HasComputeType(graph_, ge::ComputeType::kComputeReduce);
  for (auto node : graph_.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    if ((!is_reduce_after) && ScheduleUtils::IsReduce(node)) {
      is_reduce_after = true;
    }

    std::vector<ascir::AxisId> node_new_sched_axes = new_sched_axes;
    ReorderAndAppendVectorizedAxes(node, vectorized_axes, vectorized_axes_order, node_new_sched_axes);
    bool is_store_after_reduce = is_reduce_after && ScheduleUtils::IsStore(node);
    GE_ASSERT_SUCCESS(ApplyTilingOneNode(node, is_store_after_reduce));
    graph_.ApplySchedAxisReorder(node, node_new_sched_axes);
    ReorderVectorizeAxes(node, has_reduce);
  }
  return ge::SUCCESS;
}

void Scheduler::RemoveDuplicatedAxisFromGroup() {
  if (tiling_case_.ub_tiling_id_x != kDefaultAxisId) {
    auto it = std::find(axes_group_.y_group.begin(), axes_group_.y_group.end(), tiling_case_.ub_tiling_id_x);
    if (it != axes_group_.y_group.end()) {
      auto dis = std::distance(axes_group_.y_group.begin(), it);
      axes_group_.y_group.erase(axes_group_.y_group.begin() + dis);
      axes_group_.axes_order.erase(axes_group_.axes_order.begin() + static_cast<int64_t>(axes_group_.x_group.size()) +
                                   dis);
    }
  }

  if (tiling_case_.ub_tiling_id_y != kDefaultAxisId) {
    auto it = std::find(axes_group_.x_group.begin(), axes_group_.x_group.end(), tiling_case_.ub_tiling_id_y);
    if (it != axes_group_.x_group.end()) {
      auto dis = std::distance(axes_group_.x_group.begin(), it);
      axes_group_.x_group.erase(axes_group_.x_group.begin() + dis);
      axes_group_.axes_order.erase(axes_group_.axes_order.begin() + dis);
    }
  }

  // 从x中删除y中存在的id
  std::vector<int64_t> indices_to_remove;
  for (size_t i = 0UL; i < axes_group_.x_group.size(); ++i) {
    auto it = std::find(axes_group_.y_group.begin(), axes_group_.y_group.end(), axes_group_.x_group[i]);
    if (it != axes_group_.y_group.end()) {
      indices_to_remove.push_back(static_cast<int64_t>(i));
    }
  }

  for (int64_t i = static_cast<int64_t>(indices_to_remove.size() - 1); i >= 0; --i) {
    int64_t index = indices_to_remove[i];
    axes_group_.x_group.erase(axes_group_.x_group.begin() + index);
    // 从order中删除对应位置的值
    axes_group_.axes_order.erase(axes_group_.axes_order.begin() + index);
  }
}

static bool IsAxisContinuous(const ge::AscGraph &graph, const ascir::AxisId pre, const ascir::AxisId post) {
  for (auto node : graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    for (auto &out_tensor : node->outputs()) {
      auto pre_iter = std::find(out_tensor->attr.axis.begin(), out_tensor->attr.axis.end(), pre);
      auto post_iter = std::find(out_tensor->attr.axis.begin(), out_tensor->attr.axis.end(), post);
      if ((pre_iter == out_tensor->attr.axis.end()) || (post_iter == out_tensor->attr.axis.end())) {
        return false;
      }
      auto pre_idx = std::distance(out_tensor->attr.axis.begin(), pre_iter);
      auto post_idx = std::distance(out_tensor->attr.axis.begin(), post_iter);
      if ((post_idx == static_cast<int64_t>(out_tensor->attr.strides.size() - 1)) &&
          (ge::SymbolicUtils::StaticCheckGt(out_tensor->attr.strides[post_idx], ge::sym::kSymbolOne))) {
        return false;
      }
      auto post_stride = out_tensor->attr.strides[post_idx] * out_tensor->attr.repeats[post_idx];
      if ((pre_idx + 1 != post_idx) ||
          (ge::SymbolicUtils::StaticCheckEq(out_tensor->attr.strides[pre_idx], post_stride) != ge::TriBool::kTrue)) {
        return false;
      }
    }
  }
  return true;
}

Status AutoSchedule::MergeContinuousAxisInGroup(std::vector<ascir::AxisId> &group, std::vector<size_t> &axis_order,
                                                const size_t begin_axis_order,
                                                std::vector<ge::AxisPtr> &merged_axes) const {
  GE_ASSERT_TRUE((begin_axis_order + group.size() <= axis_order.size()),
                 "Axes group is invalid, end_idx:[%zu], order_size:[%zu].", begin_axis_order + group.size(),
                 axis_order.size());

  const size_t end_idx = begin_axis_order + group.size();
  std::vector<ascir::AxisId> new_group;
  new_group.reserve(group.size());
  std::vector<size_t> new_axis_order;
  new_axis_order.insert(new_axis_order.end(), axis_order.begin(),
                        axis_order.begin() + static_cast<int64_t>(begin_axis_order));

  size_t i = 0UL;
  while (i < group.size()) {
    size_t start = i;
    std::vector<ascir::AxisId> from_ids{group[i]};
    while (i + 1UL < group.size() && i + begin_axis_order + 1UL < axis_order.size() &&
           axis_order[i + begin_axis_order + 1UL] == axis_order[i + begin_axis_order] + 1UL) {
      if (!IsAxisContinuous(graph_, group[i], group[i + 1UL])) {
        break;
      }
      i++;
      from_ids.push_back(group[i]);
    }
    size_t end = i;

    if (end > start) {
      auto merged_axis = graph_.MergeAxis(from_ids);
      GE_CHECK_NOTNULL(merged_axis, "Merge axis failed, graph:[%s].", graph_.GetName().c_str());
      merged_axes.push_back(merged_axis);
      new_group.push_back(merged_axis->id);
      new_axis_order.push_back(axis_order[start + begin_axis_order]);
    } else {
      new_group.push_back(group[i]);
      new_axis_order.push_back(axis_order[i + begin_axis_order]);
    }
    i++;
  }
  new_axis_order.insert(new_axis_order.end(), axis_order.begin() + static_cast<int64_t>(end_idx), axis_order.end());
  std::swap(group, new_group);
  std::swap(axis_order, new_axis_order);
  return ge::SUCCESS;
}

Status AutoSchedule::MergeContinuousAxis() {
  std::vector<ge::AxisPtr> merged_axes;
  size_t begin_axis_order{0UL};
  if (!axes_group_.x_group.empty() && axes_group_.x_group[0] != kDefaultAxisId) {
    GE_CHK_STATUS_RET(
        MergeContinuousAxisInGroup(axes_group_.x_group, axes_group_.axes_order, begin_axis_order, merged_axes),
        "Merge continuous xgroup axis failed.");
    begin_axis_order += axes_group_.x_group.size();
  }

  if (!axes_group_.y_group.empty() && axes_group_.y_group[0] != kDefaultAxisId) {
    GE_CHK_STATUS_RET(
        MergeContinuousAxisInGroup(axes_group_.y_group, axes_group_.axes_order, begin_axis_order, merged_axes),
        "Merge continuous ygroup axis failed.");
    begin_axis_order += axes_group_.y_group.size();
  }

  if (!axes_group_.r_group.empty() && axes_group_.r_group[0] != kDefaultAxisId) {
    GE_CHK_STATUS_RET(
        MergeContinuousAxisInGroup(axes_group_.r_group, axes_group_.axes_order, begin_axis_order, merged_axes),
        "Merge continuous Rgroup axis failed.");
  }

  // normalize axis order
  NormalizeAxisOrder(axes_group_);
  // Do merge
  for (auto node : graph_.GetAllNodes()) {
    if (!ScheduleUtils::IsBuffer(node)) {
      for (const auto &axis : merged_axes) {
        graph_.ApplyMerge(node, axis->id);
      }
    }
  }
  return ge::SUCCESS;
}

void AutoSchedule::GenTilingCase(std::vector<TilingCase> &tiling_cases) {
  auto set_tiling_id = [](auto &field, auto tid) {
    if (tid != kDefaultAxisId) {
      field = tid;
    }
  };

  auto append_reduce_case = [&tiling_cases](const TilingCase &base_case, auto reduce_id) {
    auto reduce_case = base_case;
    reduce_case.block_tiling_id = 1;
    reduce_case.reduce_is_block = true;
    tiling_cases.push_back(reduce_case);
  };

  int64_t attr_axis = -1L;
  int64_t params_size = -1L;
  bool has_gather = ScheduleUtils::GetGatherParams(graph_, attr_axis, params_size);
  if (has_gather && !(attr_axis == params_size - 1 && attr_axis == 0)) {
    int64_t cnt = 0;
    for (const auto &y_id : axes_group_.y_group) {
      if (++cnt == 1) {
        continue;
      }
      TilingCase tiling_case;
      tiling_case.schedule_pattern = SchedulePattern::SCHEDULE_GENERAL;
      set_tiling_id(tiling_case.ub_tiling_id_y, y_id);
      tiling_case.block_tiling_id = 0;
      tiling_cases.push_back(tiling_case);
    }
    return;
  }

  // 生成通用pattern
  // 遍历所有的group，分别从每个group中取出1个值，组成所有的tiling case
  for (const auto &x_id : axes_group_.x_group) {
    for (const auto &y_id : axes_group_.y_group) {
      for (const auto &r_id : axes_group_.r_group) {
        TilingCase tiling_case;
        tiling_case.schedule_pattern = SchedulePattern::SCHEDULE_GENERAL;
        set_tiling_id(tiling_case.ub_tiling_id_x, x_id);
        set_tiling_id(tiling_case.ub_tiling_id_y, y_id);
        set_tiling_id(tiling_case.ub_tiling_id_r, r_id);
        tiling_case.block_tiling_id = 0;
        if (is_reduce_first_stage_ && r_id != kDefaultAxisId) {
          append_reduce_case(tiling_case, r_id);
        } else {
          tiling_cases.push_back(tiling_case);
        }
      }
    }
  }

  // 生成对齐pattern
  // todo

  // 生成UB内对齐pattern
  // todo
}

// 尽量不生成切size=1轴的tilingcase
Status AutoSchedule::PruneTilingCase(std::vector<TilingCase> &tiling_cases) const {
  auto all_axis = graph_.GetAllAxis();
  for (auto it = tiling_cases.begin(); it != tiling_cases.end();) {
    // 仅处理单切分场景
    if ((it->ub_tiling_id_r != kDefaultAxisId) || (it->ub_tiling_id_x != kDefaultAxisId)) {
      ++it;
      continue;
    }

    auto axis = graph_.FindAxis(it->ub_tiling_id_y);
    GE_ASSERT_NOTNULL(axis, "Tiling case is invalid axis_id:[%ld].", it->ub_tiling_id_y);
    if (ge::SymbolicUtils::StaticCheckEq(axis->size, ge::sym::kSymbolOne) == ge::TriBool::kTrue &&
        tiling_cases.size() > 1UL) {
      it = tiling_cases.erase(it);
      GELOGD("Axis [%s]'s size is 1, will skip to cut.", axis->name.c_str());
    } else {
      ++it;
    }
  }
  return ge::SUCCESS;
}

static std::string GetTilingCaseStr(const std::string &graph_name, const TilingCase &tiling_case) {
  std::stringstream ss;
  ss << graph_name;
  if (tiling_case.schedule_pattern == SchedulePattern::SCHEDULE_GENERAL) {
    ss << "_general";
  } else if (tiling_case.schedule_pattern == SchedulePattern::SCHEDULE_ALIGN) {
    ss << "_align";
  } else if (tiling_case.schedule_pattern == SchedulePattern::SCHEDULE_INNER_ALIGN) {
    ss << "_inner_align";
  }

  auto id_str = ascir::utils::IdentifierToStr;
  ss << "_" << id_str(tiling_case.block_tiling_id);
  ss << "_" << id_str(tiling_case.ub_tiling_id_x) << "_" << id_str(tiling_case.ub_tiling_id_y) << "_"
     << id_str(tiling_case.ub_tiling_id_r);
  return ss.str();
}

int32_t GetZeroStrideAxesNum(const ascir::ImplGraph &impl_graph) {
  int32_t zero_stride_num = INT_MAX;
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    for (auto output : node->outputs()) {
      int32_t one_node_size = 0;
      for (auto it = output->attr.strides.rbegin(); it != output->attr.strides.rend(); ++it) {
        if (ge::SymbolicUtils::StaticCheckEq(*it, ge::sym::kSymbolZero) != ge::TriBool::kTrue) {
          break;
        }
        one_node_size++;
      }
      zero_stride_num = std::min(zero_stride_num, one_node_size);
    }
  }
  return zero_stride_num;
}

Status AutoSchedule::DoAutoSchedule() {
  ScheduleUtils::SetAscGraphType(graph_, ge::AscGraphType::kImplGraph);
  bool is_reduce_fullload = (reduce_template_ == optimize::ReduceTemplateType::kAllLoad);
  GE_CHK_STATUS_RET(TilingGroup::GenTilingGroup(graph_, axes_group_, is_reduce_fullload), "Gen tiling group failed.");
  bool is_last_axis_reduce = ScheduleUtils::IsLastAxisReduce(graph_);
  // 判断如果有gather，就不能走这里的merge
  int64_t attr_axis = -1L;
  int64_t params_size = -1L;
  bool has_gather = ScheduleUtils::GetGatherParams(graph_, attr_axis, params_size);
  if (!has_gather) {
    GE_CHK_STATUS_RET(MergeContinuousAxis(), "Merge continuous axis failed.");
  }
  TilingGroup::NormGroup(axes_group_);
  std::vector<TilingCase> tiling_cases;
  this->GenTilingCase(tiling_cases);
  GE_ASSERT_SUCCESS(PruneTilingCase(tiling_cases), "Failed to prune tiling case graph:[%s].", graph_.GetName().c_str());
  int32_t zero_stride_num = GetZeroStrideAxesNum(this->graph_);
  GE_ASSERT_TRUE(!tiling_cases.empty(), "No valid tiling case. Please confirm whether the graph [%s] is legal.",
                 graph_.GetName().c_str());

  std::vector<ascir::ImplGraph> other_tiling_cases;
  size_t index = 0;
  for (auto &tiling_case : tiling_cases) {
    ascir::Graph optimize_graph(GetTilingCaseStr(ascgen_utils::GenValidName(graph_.GetName()), tiling_case).c_str());
    GE_ASSERT_TRUE(optimize_graph.CopyFrom(graph_));
    Scheduler scheduler(optimize_graph, axes_group_, tiling_case, zero_stride_num, is_last_axis_reduce, reduce_template_);
    GE_CHK_STATUS_RET(scheduler.DoScheduler(), "Gen tiling case failed, graph:[%s].", optimize_graph.GetName().c_str());
    if (tiling_case.reduce_is_block) {
      (void)optimize_graph.BindBlock(tiling_case.block_tiling_id, tiling_case.reduce_block_tiling.second->id);
      var_relations_[index]["Rm_org_size"] = tiling_case.rm_org_size;
      var_relations_[index]["A_org_size"] = tiling_case.a_org_size;
    }
    index++;
    this->sch_graphs_.emplace_back(optimize_graph);
  }
  GE_ASSERT_SUCCESS(TemplateGeneratorHandler::GenerateTemplates(graph_, this->sch_graphs_));
  return ge::SUCCESS;
}
}  // namespace optimize::autoschedule
