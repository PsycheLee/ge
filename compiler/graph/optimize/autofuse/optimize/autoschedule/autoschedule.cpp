/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "autoschedule.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <iostream>
#include <list>
#include <sstream>
#include <string>
#include <queue>
#include "ascir.h"
#include "ascir_utils.h"
#include "schedule_utils.h"
#include "common_utils.h"
#include "graph/ascend_ir/utils/asc_tensor_utils.h"

namespace optimize::autoschedule {
const size_t kTqueReuseThreshold = 2UL;

// Ensure the axes order starts from 0 and increments sequentially.
static void NormalizeAxisOrder(AxisGroup &axes_group_) {
  std::vector<size_t> temp = axes_group_.axes_order_;
  std::sort(temp.begin(), temp.end());
  auto last = std::unique(temp.begin(), temp.end());
  temp.erase(last, temp.end());
  for (auto &num : axes_group_.axes_order_) {
    auto it = std::lower_bound(temp.begin(), temp.end(), num);
    num = std::distance(temp.begin(), it);
  }
}

void GetOuterAxes(const std::vector<ascir::AxisId> &axes_group, const ascir::AxisId &ub_tiling_id,
                  const ascir::Axis &ub_tiling_outer_axis, const std::vector<size_t> &axes_order,
                  std::vector<ascir::AxisId> &outer_axes, std::vector<size_t> &outer_axes_index,
                  size_t axes_order_index) {
  for (const ascir::AxisId axis_id : axes_group) {
    if (axis_id != ub_tiling_id) {
      outer_axes.push_back(axis_id);
      outer_axes_index.push_back(axes_order[axes_order_index++]);
    } else if (axis_id == ub_tiling_id) {
      outer_axes.push_back(ub_tiling_outer_axis.id);
      outer_axes_index.push_back(axes_order[axes_order_index++]);
      break;
    }
  }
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
  size_t axes_order_index = 0UL;
  if (HasXGroup()) {
    GetOuterAxes(axes_group_.x_group_, tiling_case_.ub_tiling_id_x, *(tiling_case_.ub_tiling_x.first),
                 axes_group_.axes_order_, non_reduce_outer_axes, non_reduce_outer_axes_index, axes_order_index);
    axes_order_index += axes_group_.x_group_.size();
  }
  GetOuterAxes(axes_group_.y_group_, tiling_case_.ub_tiling_id_y, *(tiling_case_.ub_tiling_y.first),
               axes_group_.axes_order_, non_reduce_outer_axes, non_reduce_outer_axes_index, axes_order_index);
  axes_order_index += axes_group_.y_group_.size();
  // todo: transpose reorder, 考虑transpose分组中轴相同的场景

  if (HasRGroup()) {
    GetOuterAxes(axes_group_.r_group_, tiling_case_.ub_tiling_id_r, *(tiling_case_.ub_tiling_r.first),
                 axes_group_.axes_order_, reduce_outer_axes, reduce_outer_axes_index, axes_order_index);
  }
  // todo: transpose reorder

  // fuse outer non reduce axes and reduce axes
  if (non_reduce_outer_axes.size() > 1UL) {
    auto new_axis = graph_.MergeAxis(non_reduce_outer_axes);
    tiling_case_.block_tiling_id = new_axis->id;
  } else {
    GE_ASSERT_TRUE((non_reduce_outer_axes.size() == 1UL), "No block axis.");
    tiling_case_.block_tiling_id = non_reduce_outer_axes[0UL];
  }
  // 多核切分在reduce轴
  if (tiling_case_.reduce_is_block) {
    if (reduce_outer_axes.size() > 1UL) {
      reduce_outer_axes.insert(reduce_outer_axes.end(), non_reduce_outer_axes.begin(), non_reduce_outer_axes.end());
      auto new_axis = graph_.MergeAxis(reduce_outer_axes);
      tiling_case_.block_tiling_id = new_axis->id;
    } else {
      GE_ASSERT_TRUE((non_reduce_outer_axes.size() == 1UL), "No block axis.");
      tiling_case_.block_tiling_id = non_reduce_outer_axes[0UL];
    }
  }

  // split block
  if (tiling_case_.block_tiling_id != kDefaultAxisId) {
    tiling_case_.block_tling = graph_.BlockSplit(tiling_case_.block_tiling_id);
    tile_out_axes.push_back(tiling_case_.block_tling.first->id);
    tile_out_axes.push_back(tiling_case_.block_tling.second->id);
    if (!tiling_case_.reduce_is_block && HasRGroup()) {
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
  const auto &n_group = this->axes_group_.n_group_;
  for (size_t i = 0UL; i < axes.size(); ++i) {
    if (std::find(n_group.begin(), n_group.end(), axes[i]) != n_group.end()) {
      node_vectorized_axes.push_back(axes[i]);
      node_vectorized_axes_order.push_back(i);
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
  node->outputs[0UL].attr.vectorized_axis = sorted_node_vectorized_axes;
  if (!sorted_node_vectorized_axes.empty()) {
    node->attr.sched.loop_axis = sorted_node_vectorized_axes[0UL];
  }
}

void Scheduler::ApplyTilingOneNode(ascir::NodeView &node) {
  ApplyTiling(node, tiling_case_.ub_tiling_id_x, tiling_case_.ub_tiling_x);
  ApplyTiling(node, tiling_case_.ub_tiling_id_y, tiling_case_.ub_tiling_y);
  ApplyTiling(node, tiling_case_.ub_tiling_id_r, tiling_case_.ub_tiling_r);
  auto graph_axis = graph_.GetAllAxis();
  if (graph_axis[tiling_case_.block_tiling_id]->type == ascir::Axis::Type::kAxisTypeMerged) {
    graph_.ApplySchedAxisMerge(node, tiling_case_.block_tiling_id);
  }
  ApplyTiling(node, tiling_case_.block_tiling_id, tiling_case_.block_tling);
}

void FindInnerAxes(vector<ascir::AxisId> &vectorize_axis, const std::vector<ascir::AxisId> &axisGroup,
                   ascir::AxisId ubTilingId, const std::pair<ge::AxisPtr, ge::AxisPtr> &ubTiling) {
  bool findTileIn = false;
  for (const auto &axis : axisGroup) {
    if (axis == ubTilingId) {
      findTileIn = true;
      vectorize_axis.push_back(ubTiling.second->id);
      continue;
    }

    if (findTileIn) {
      vectorize_axis.push_back(axis);
    }
  }
}

void Scheduler::Vectorize(std::vector<ascir::AxisId> &vectorized_axes, std::vector<size_t> &vectorized_axes_order) {
  size_t last_ub_size = 0UL;
  size_t group_axis_size = 0UL;
  int64_t inner_axis_begin_idx = 0;
  int64_t inner_axis_end_idx = 0;
  if (this->HasXGroup()) {
    FindInnerAxes(vectorized_axes, axes_group_.x_group_, tiling_case_.ub_tiling_id_x, tiling_case_.ub_tiling_x);
    last_ub_size = vectorized_axes.size();
    group_axis_size += axes_group_.x_group_.size();
    inner_axis_begin_idx = static_cast<int64_t>(group_axis_size - last_ub_size);
    inner_axis_end_idx = static_cast<int64_t>(inner_axis_begin_idx + vectorized_axes.size());
    vectorized_axes_order.insert(vectorized_axes_order.end(),
                                 this->axes_group_.axes_order_.begin() + inner_axis_begin_idx,
                                 this->axes_group_.axes_order_.begin() + inner_axis_end_idx);
  }

  FindInnerAxes(vectorized_axes, axes_group_.y_group_, tiling_case_.ub_tiling_id_y, tiling_case_.ub_tiling_y);
  group_axis_size += axes_group_.y_group_.size();
  inner_axis_begin_idx = static_cast<int64_t>(group_axis_size - (vectorized_axes.size() - last_ub_size));
  inner_axis_end_idx = static_cast<int64_t>(inner_axis_begin_idx + (vectorized_axes.size() - last_ub_size));
  last_ub_size = vectorized_axes.size();
  vectorized_axes_order.insert(vectorized_axes_order.end(),
                               this->axes_group_.axes_order_.begin() + inner_axis_begin_idx,
                               this->axes_group_.axes_order_.begin() + inner_axis_end_idx);

  if (this->HasRGroup()) {
    group_axis_size += axes_group_.r_group_.size();
    FindInnerAxes(vectorized_axes, axes_group_.r_group_, tiling_case_.ub_tiling_id_r, tiling_case_.ub_tiling_r);
    inner_axis_begin_idx = static_cast<int64_t>(group_axis_size - (vectorized_axes.size() - last_ub_size));
    inner_axis_end_idx = static_cast<int64_t>(inner_axis_begin_idx + (vectorized_axes.size() - last_ub_size));
    vectorized_axes_order.insert(vectorized_axes_order.end(),
                                 this->axes_group_.axes_order_.begin() + inner_axis_begin_idx,
                                 this->axes_group_.axes_order_.begin() + inner_axis_end_idx);
  }
}

void Scheduler::UpdateUpGroupId(ge::AscNode &node, int32_t group_id, ascir::ComputeType stop_type) {
  if (node.attr.api.compute_type == stop_type) {
    return;
  }
  for (auto &input : node.inputs()) {
    tensor_attr_to_sch_attr_[&input->attr].group_id = group_id;
    const auto last_node = ge::ascir::AscTensorUtils::GetOwner(*input);
    auto asc_node = dynamic_cast<ge::AscNode *>(last_node);
    UpdateUpGroupId(*asc_node, group_id, stop_type);
  }
}

bool PreHasReduce(ge::AscNode &node) {
  if (node.attr.api.compute_type == ge::ComputeType::kComputeReduce) {
    return true;
  }
  for (auto &input : node.inputs()) {
    if (input == nullptr) {
      continue;
    }
    const auto last_node = ge::ascir::AscTensorUtils::GetOwner(*input);
    auto asc_node = dynamic_cast<ge::AscNode *>(last_node);
    if (PreHasReduce(*asc_node)) {
      return true;
    }
  }
  return false;
}

void Scheduler::UpdateDownGroupId(const ascir::NodeView &node, int32_t group_id, ascir::ComputeType stop_type) {
  if (ScheduleUtils::GetComputeType(node) == stop_type) {
    return;
  }
  for (auto &output : node->outputs()) {
    tensor_attr_to_sch_attr_[&output->attr].group_id = group_id;
    for (auto &peer_input : output->anchor.GetPeerInDataAnchors()) {
      auto next_node = std::dynamic_pointer_cast<ge::AscNode>(peer_input->GetOwnerNode());
      UpdateDownGroupId(next_node, group_id, stop_type);
    }
  }
}

void Scheduler::SetGroupId(const ascir::NodeView &node, int32_t group_id) {
  for (auto &output : node->outputs()) {
    tensor_attr_to_sch_attr_[&output->attr].group_id = group_id;
  }
}

void Scheduler::HasAllMark(const ascir::NodeView &node, bool &has_mark_group_id) {
  for (auto &output : node->outputs()) {
    if (tensor_attr_to_sch_attr_[&output->attr].group_id == kDefaultGroup) {
      has_mark_group_id = false;
      break;
    }
  }
}

bool IsWriteNode(const ascir::NodeView &node_view) {
  if (ScheduleUtils::IsStore(node_view) || ScheduleUtils::IsBuffer(node_view)) {
    return false;
  }
  for (auto &output : node_view->outputs()) {
    for (auto &peer_input : output->anchor.GetPeerInDataAnchors()) {
      auto next_node = std::dynamic_pointer_cast<ge::AscNode>(peer_input->GetOwnerNode());
      if (ScheduleUtils::IsStore(next_node)) {
        return true;
      }
    }
  }
  return false;
}

int64_t SetReuseIdByPriority(std::queue<int64_t> &free_budget, int64_t &cur_id) {
  int64_t reuse_id;
  if (!free_budget.empty()) {
    reuse_id = free_budget.front();
    free_budget.pop();
    return reuse_id;
  }
  reuse_id = cur_id++;
  return reuse_id;
}

int64_t SetReuseIdByDB(std::queue<int64_t> &free_budget, const size_t used_cnt, int64_t &cur_id) {
  int64_t reuse_id;
  if (free_budget.size() >= kTqueReuseThreshold || (!free_budget.empty() && used_cnt >= kTqueReuseThreshold)) {
    reuse_id = free_budget.front();
    free_budget.pop();
    return reuse_id;
  }
  reuse_id = cur_id++;
  return reuse_id;
}

void Scheduler::AssignGroupId() {
  std::queue<int64_t> vecin_free;
  std::array<std::queue<int64_t>, kQueueSize> vec_free;
  std::array<std::queue<int64_t>, kQueueSize> vecout_free;

  std::set<int64_t> vecin_used;
  std::set<int64_t> vecout_used;

  int64_t cur_id = 0;
  auto axis_ids = ScheduleUtils::GetAxisIdByAxisType(graph_.GetAllAxis(), ascir::Axis::Type::kAxisTypeTileInner);
  for (auto node : graph_.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    for (auto &output : node->outputs()) {
      if (ScheduleUtils::IsStore(node)) {
        continue;
      }
      tensor_attr_to_sch_attr_[&output->attr].depends = output->anchor.GetPeerInDataNodesSize();
      auto group = tensor_attr_to_sch_attr_[&output->attr].group_id;
      if (ScheduleUtils::IsLoad(node)) {
        if (ScheduleUtils::IsAxisStrideAllZero(output->attr.axis, output->attr.strides, axis_ids)) {
          output->attr.opt.reuse_id = cur_id;
          cur_id++;
          vecin_used.insert(output->attr.opt.reuse_id);
          continue;
        }
        // vecin复用vecin
        output->attr.opt.reuse_id = SetReuseIdByDB(vecin_free, vecin_used.size(), cur_id);
        vecin_used.insert(output->attr.opt.reuse_id);
      } else if (IsWriteNode(node)) {
        // vecout复用vecout
        output->attr.opt.reuse_id = SetReuseIdByPriority(vecout_free[group], cur_id);
        vecout_used.insert(output->attr.opt.reuse_id);
      } else {
        if (ScheduleUtils::IsBroadcast(node)) {
          bool mem_unique = ScheduleUtils::IsBroadcastNeedMemUnique(node, axis_ids);
          bool is_compute = ScheduleUtils::IsComputeNodes(node);
          if (mem_unique && is_compute) {
            output->attr.opt.reuse_id = cur_id++;
            continue;
          }
        }
        // vec复用vec
        output->attr.opt.reuse_id = SetReuseIdByPriority(vec_free[group], cur_id);
      }
    }
    for (auto &input : node->inputs()) {
      tensor_attr_to_sch_attr_[&input->attr].depends--;
      if (tensor_attr_to_sch_attr_[&input->attr].depends != 0) {
        continue;
      }
      auto group = tensor_attr_to_sch_attr_[&input->attr].group_id;
      auto reuse_id = input->attr.opt.reuse_id;
      if (vecin_used.count(reuse_id)) {
        vecin_free.push(reuse_id);
        vecin_used.erase(reuse_id);
      } else if (vecout_used.count(reuse_id)) {
        vecout_free[group].push(reuse_id);
      } else {
        vec_free[group].push(reuse_id);
      }
    }
  }
}

// broadcast前的节点分为一组
// reduce后braodcast前的节点分为一组
// gather和scatter的index分为一组
// 其他节点分为一组
// 定义一个数据结构，重新遍历所有节点，根据节点的size，将节点分为不同的group
// 从输入开始遍历图，找到节点所属的组，然后从那个组中获取编号，每个组维护一个队列。
// 按照节点顺序遍历计算图，通过GetAllNodes得到的即为此顺序。
void Scheduler::NodeNumber() {
  // 默认：0
  // broadcast前：1
  // reduce后broadcast前：2
  // gather和scatter的index：3
  for (const auto &node : graph_.GetAllNodes()) {
    SetGroupId(node, kDefaultGroup);
  }

  for (auto node : graph_.GetAllNodes()) {
    bool has_mark_group_id = true;
    HasAllMark(node, has_mark_group_id);
    if (has_mark_group_id) {
      continue;
    }

    if (ScheduleUtils::IsBroadcast(node)) {
      SetGroupId(node, kDefaultGid);
      if (!PreHasReduce(*node)) {
        UpdateUpGroupId(*node, kBeforeBrcGid, ge::ComputeType::kComputeInvalid);
      }
    } else if (ScheduleUtils::IsReduce(node)) {
      SetGroupId(node, kAfterReduceGid);
      UpdateDownGroupId(node, kAfterReduceGid, ge::ComputeType::kComputeBroadcast);
    } else if (!ScheduleUtils::IsStore(node) && !ScheduleUtils::IsBuffer(node)) {
      SetGroupId(node, kDefaultGid);
    }
    // todo gather and scatter
  }

  AssignGroupId();
}

Status Scheduler::DoScheduler() {
  std::vector<ascir::AxisId> new_sched_axes;
  std::vector<ascir::AxisId> vectorized_axes;
  std::vector<size_t> vectorized_axes_order;
  GE_CHK_STATUS_RET(Tiling(new_sched_axes), "Failed to gen outer axis, graph:[%s].", graph_.GetName().c_str());
  Vectorize(vectorized_axes, vectorized_axes_order);
  GE_CHK_STATUS_RET(ApplyTiling(new_sched_axes, vectorized_axes, vectorized_axes_order));
  NodeNumber();

  return ge::SUCCESS;
}

Status Scheduler::AlignVectorizedStrides(const ascir::NodeView &node) const {
  ascir::SizeExpr size_product = ge::Symbol(1);
  std::vector<ascir::SizeExpr> vectorized_strides;
  bool last_vec_axis_size = true;
  for (auto axis = node->outputs[0].attr.vectorized_axis.rbegin(); axis != node->outputs[0].attr.vectorized_axis.rend();
       ++axis) {
    auto iter = std::find(node->outputs[0].attr.axis.begin(), node->outputs[0].attr.axis.end(), *axis);
    GE_ASSERT_TRUE(iter != node->outputs[0].attr.axis.end(),
                   "Can not find vectorized axis [%ld] from [%s]'s output tensor, axis attr may be invalid.", *axis,
                   node->GetNamePtr());
    if (node->outputs[0].attr.strides[std::distance(node->outputs[0].attr.axis.begin(), iter)] == 0) {
      vectorized_strides.insert(vectorized_strides.begin(), ge::Symbol(0));
    } else {
      vectorized_strides.insert(vectorized_strides.begin(), ascir::SizeExpr{size_product});
      if (last_vec_axis_size) {
        last_vec_axis_size = false;
        auto size = ge::GetSizeByDataType((ge::DataType)node->outputs[0].attr.dtype);
        size_product = size_product * ge::sym::Align(graph_.FindAxis(*axis)->size, 32 / size);
      } else {
        size_product = size_product * graph_.FindAxis(*axis)->size;
      }
    }
  }
  node->outputs[0].attr.vectorized_strides = vectorized_strides;
  return ge::SUCCESS;
}

Status Scheduler::ApplyTiling(const std::vector<ascir::AxisId> &new_sched_axes,
                              const std::vector<ascir::AxisId> &vectorized_axes,
                              const std::vector<size_t> &vectorized_axes_order) {
  for (auto node : graph_.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    std::vector<ascir::AxisId> node_new_sched_axes = new_sched_axes;
    ReorderAndAppendVectorizedAxes(node, vectorized_axes, vectorized_axes_order, node_new_sched_axes);
    ApplyTilingOneNode(node);
    graph_.ApplySchedAxisReorder(node, node_new_sched_axes);

    GE_CHK_STATUS_RET(AlignVectorizedStrides(node), "Failed to apply vectorize stride for node :[%s].",
                      node->GetNamePtr());
  }
  return ge::SUCCESS;
}

bool IsAxisContinuous(const ge::AscGraph &graph, const ascir::AxisId pre, const ascir::AxisId post) {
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
      if (out_tensor->attr.strides[pre_idx] !=
          out_tensor->attr.strides[post_idx] * out_tensor->attr.repeats[post_idx]) {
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
  if (!axes_group_.x_group_.empty() && axes_group_.x_group_[0] != kDefaultAxisId) {
    GE_CHK_STATUS_RET(
        MergeContinuousAxisInGroup(axes_group_.x_group_, axes_group_.axes_order_, begin_axis_order, merged_axes),
        "Merge continuous xgroup axis failed.");
    begin_axis_order += axes_group_.x_group_.size();
  }

  if (!axes_group_.y_group_.empty() && axes_group_.y_group_[0] != kDefaultAxisId) {
    GE_CHK_STATUS_RET(
        MergeContinuousAxisInGroup(axes_group_.y_group_, axes_group_.axes_order_, begin_axis_order, merged_axes),
        "Merge continuous ygroup axis failed.");
    begin_axis_order += axes_group_.y_group_.size();
  }

  if (!axes_group_.r_group_.empty() && axes_group_.r_group_[0] != kDefaultAxisId) {
    GE_CHK_STATUS_RET(
        MergeContinuousAxisInGroup(axes_group_.r_group_, axes_group_.axes_order_, begin_axis_order, merged_axes),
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

  auto append_reduce_case = [&](const TilingCase &base_case, auto r_id, bool is_reduce_output = false) {
    if (is_reduce_output && r_id != kDefaultAxisId) {
      auto reduce_case = base_case;
      reduce_case.block_tiling_id = 1;
      reduce_case.reduce_is_block = true;
      tiling_cases.push_back(reduce_case);
    }
  };

  // 生成通用pattern
  // 遍历所有的group，分别从每个group中取出1个值，组成所有的tiling case
  for (const auto &x_id : axes_group_.x_group_) {
    for (const auto &y_id : axes_group_.y_group_) {
      for (const auto &r_id : axes_group_.r_group_) {
        TilingCase tiling_case;
        tiling_case.schedule_pattern = SchedulePattern::kScheduleGeneral;
        set_tiling_id(tiling_case.ub_tiling_id_x, x_id);
        set_tiling_id(tiling_case.ub_tiling_id_y, y_id);
        set_tiling_id(tiling_case.ub_tiling_id_r, r_id);
        tiling_case.block_tiling_id = 0;
        tiling_cases.push_back(tiling_case);
        // todo: 只有输出是reduce，并且中间没有reduce的情况才能block切分在多核轴
        // 或者在没有norm结构的reduce上可以切分reduce轴，此时需要生成软同步
        append_reduce_case(tiling_case, r_id);
      }
    }
  }

  // 生成对齐pattern
  // todo

  // 生成UB内对齐pattern
  // todo
}

std::string GetTilingCaseStr(const std::string &graph_name, const TilingCase &tiling_case) {
  std::stringstream ss;
  ss << graph_name;
  if (tiling_case.schedule_pattern == SchedulePattern::kScheduleGeneral) {
    ss << "_general";
  } else if (tiling_case.schedule_pattern == SchedulePattern::kScheduleAlign) {
    ss << "_align";
  } else if (tiling_case.schedule_pattern == SchedulePattern::kScheduleInnerAlign) {
    ss << "_inner_align";
  }

  auto IdStr = ascir::utils::IdentifierToStr;
  ss << "_" << IdStr(tiling_case.block_tiling_id);
  ss << "_" << IdStr(tiling_case.ub_tiling_id_x) << "_" << IdStr(tiling_case.ub_tiling_id_y) << "_"
     << IdStr(tiling_case.ub_tiling_id_r);
  return ss.str();
}

Status AutoSchedule::DoAutoSchedule() {
  ScheduleUtils::SetAscGraphType(graph_, ge::AscGraphType::kImplGraph);
  GE_CHK_STATUS_RET(TilingGroup::GenTilingGroup(graph_, axes_group_), "Gen tiling group failed.");
  GE_CHK_STATUS_RET(MergeContinuousAxis(), "Merge continuous axis failed.");
  ascir::utils::DumpGraph(this->graph_, "BeforeGenTilingCase");
  TilingGroup::NormGroup(axes_group_);
  std::vector<TilingCase> tiling_cases;
  this->GenTilingCase(tiling_cases);
  GE_ASSERT_TRUE(!tiling_cases.empty(), "No valid tiling case. Please confirm whether the graph [%s] is legal.",
                 graph_.GetName().c_str());
  for (auto &tiling_case : tiling_cases) {
    ascir::Graph optimize_graph(GetTilingCaseStr(ascgen_utils::GenValidName(graph_.GetName()), tiling_case).c_str());
    optimize_graph.CopyFrom(graph_);
    Scheduler scheduler(optimize_graph, axes_group_, tiling_case);
    GE_CHK_STATUS_RET(scheduler.DoScheduler(), "Gen tiling case failed, graph:[%s].", optimize_graph.GetName().c_str());
    this->sch_graphs_.emplace_back(optimize_graph);
  }
  return ge::SUCCESS;
}
}  // namespace optimize::autoschedule
