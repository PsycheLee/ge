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

#include "tiling_group.h"
#include "ascir_ops_utils.h"
#include "ascgraph_info_complete.h"
#include "schedule_utils.h"

namespace optimize::autoschedule {
namespace {
constexpr int64_t kDefaultGroup = -1;
void PrintGroup(std::stringstream &ss, const std::string &name, const std::vector<ge::AxisId> &group) {
  ss << name << "[";
  for (auto axis_id : group) {
    ss << axis_id << ",";
  }
  ss << "],";
}
}  // namespace

std::string AxisGroup::ToString() const {
  std::stringstream ss;
  PrintGroup(ss, "XGroup:", x_group_);
  PrintGroup(ss, "YGroup:", y_group_);
  PrintGroup(ss, "RGroup:", r_group_);
  PrintGroup(ss, "NGroup:", n_group_);

  ss << "Order:[";
  for (auto &axis : axes_order_) {
    ss << axis << ",";
  }
  ss << "]";
  return ss.str();
}

extern "C" {
int32_t GenAscGraphAxisGroup(const ge::AscGraph &graph, AxisGroup &axes_group) {
  GELOGD("Enter GenAscGraphAxisGroup, graph name: %s", graph.GetName().c_str());
  GE_CHK_STATUS_RET(AscGraphInfoComplete::CompleteApiInfo(graph));

  GE_CHK_STATUS_RET(TilingGroup::GenTilingGroup(graph, axes_group), "Gen axis map failed, graph[%s] may be invalid.",
                    graph.GetName().c_str());
  GELOGD("Finish GenAscGraphAxisGroup, graph name: %s", graph.GetName().c_str());
  return ge::SUCCESS;
}

bool CanMergeAxisGroup(const AxisGroup &lhs, const AxisGroup &rhs, AxisGroup &merged_group) {
  merged_group = lhs;
  AxisGroup new_rhs = rhs;
  auto ret = TilingGroup::MergeAxesGroup(merged_group, new_rhs, true);
  GELOGI("Merged axis group: %s to target: %s, res:[%d].", rhs.ToString().c_str(), lhs.ToString().c_str(), ret);
  return ret;
}
}  // extern "C"

static bool CheckYAndYR(const std::vector<ascir::AxisId> &cur_y_group, const std::vector<ascir::AxisId> &new_y_group,
                        const std::vector<ascir::AxisId> &new_r_group, const std::vector<size_t> &new_axes_order,
                        const bool is_disorder_mode) {
  if (cur_y_group.size() != (new_y_group.size() + new_r_group.size())) {
    return false;
  }

  if (is_disorder_mode) {
    std::set<int64_t> l_g(cur_y_group.begin(), cur_y_group.end());
    std::set<int64_t> r_g(new_y_group.begin(), new_y_group.end());
    r_g.insert(new_r_group.begin(), new_r_group.end());
    return l_g == r_g;
  }

  for (size_t i = 0UL; i < new_y_group.size(); i++) {
    if (cur_y_group[new_axes_order[i]] != new_y_group[i]) {
      return false;
    }
  }
  size_t y_size = new_y_group.size();
  for (size_t i = 0UL; i < new_r_group.size(); i++) {
    if (cur_y_group[new_axes_order[y_size + i]] != new_r_group[i]) {
      return false;
    }
  }
  return true;
}

static bool MergeYAndY(AxisGroup &lhs_group, AxisGroup &rhs_group, const bool is_disorder_mode) {
  if (lhs_group.y_group_.size() != rhs_group.y_group_.size()) {
    return false;
  }
  if (is_disorder_mode) {
    std::set<int64_t> lhs(lhs_group.y_group_.begin(), lhs_group.y_group_.end());
    std::set<int64_t> rhs(rhs_group.y_group_.begin(), rhs_group.y_group_.end());
    return lhs == rhs;
  }

  for (size_t i = 0UL; i < lhs_group.y_group_.size(); i++) {
    if (lhs_group.y_group_[i] != rhs_group.y_group_[i]) {
      return false;
    }
  }
  return true;
}

static bool MergeYAndYR(AxisGroup &lhs_group, AxisGroup &rhs_group, const bool is_disorder_mode) {
  if (!CheckYAndYR(lhs_group.y_group_, rhs_group.y_group_, rhs_group.r_group_, rhs_group.axes_order_,
                   is_disorder_mode)) {
    return false;
  }
  lhs_group = rhs_group;
  return true;
}

static bool MergeYRAndY(AxisGroup &lhs_group, AxisGroup &rhs_group, const bool is_disorder_mode) {
  return CheckYAndYR(rhs_group.y_group_, lhs_group.y_group_, lhs_group.r_group_, lhs_group.axes_order_,
                     is_disorder_mode);
}

static bool MergeYRAndYR(AxisGroup &lhs_group, AxisGroup &rhs_group, const bool is_disorder_mode) {
  // y0 == y1, r0 == r1，可以做融合
  if (is_disorder_mode) {
    std::set<int64_t> l_y(lhs_group.y_group_.begin(), lhs_group.y_group_.end());
    std::set<int64_t> r_y(rhs_group.y_group_.begin(), rhs_group.y_group_.end());
    std::set<int64_t> l_r(lhs_group.r_group_.begin(), lhs_group.r_group_.end());
    std::set<int64_t> r_r(rhs_group.r_group_.begin(), rhs_group.r_group_.end());
    return (l_y == r_y) && (l_r == r_r);
  }
  return (lhs_group == rhs_group);
}

GroupType TilingGroup::GetGroupType(const AxisGroup &axes_group) {
  GroupType type = GroupType::GROUP_INVALID;
  if (!axes_group.x_group_.empty()) {
    type = static_cast<GroupType>(type | GroupType::GROUP_X);
  }
  if (!axes_group.y_group_.empty()) {
    type = static_cast<GroupType>(type | GroupType::GROUP_Y);
  }
  if (!axes_group.r_group_.empty()) {
    type = static_cast<GroupType>(type | GroupType::GROUP_R);
  }
  return type;
}

static void RemoveNGroupAxisInXYRGroup(const std::set<ge::AxisId> &n_groups, AxisGroup &single_node_axes_group) {
  if (n_groups.empty()) {
    return;
  }
  single_node_axes_group.n_group_.assign(n_groups.begin(), n_groups.end());
  std::vector<size_t> new_axes_order;
  size_t idx = 0UL;
  for (auto iter = single_node_axes_group.x_group_.begin(); iter != single_node_axes_group.x_group_.end();) {
    if (n_groups.count(*iter) > 0UL) {
      iter = single_node_axes_group.x_group_.erase(iter);
    } else {
      ++iter;
      new_axes_order.push_back(single_node_axes_group.axes_order_[idx]);
    }
    ++idx;
  }

  for (auto iter = single_node_axes_group.y_group_.begin(); iter != single_node_axes_group.y_group_.end();) {
    if (n_groups.count(*iter) > 0UL) {
      iter = single_node_axes_group.y_group_.erase(iter);
    } else {
      ++iter;
      new_axes_order.push_back(single_node_axes_group.axes_order_[idx]);
    }
    ++idx;
  }

  for (auto iter = single_node_axes_group.r_group_.begin(); iter != single_node_axes_group.r_group_.end();) {
    if (n_groups.count(*iter) > 0UL) {
      iter = single_node_axes_group.r_group_.erase(iter);
    } else {
      ++iter;
      new_axes_order.push_back(single_node_axes_group.axes_order_[idx]);
    }
    ++idx;
  }

  single_node_axes_group.axes_order_ = new_axes_order;
}

static void MergeNGroup(AxisGroup &lhs_group, AxisGroup &rhs_group) {
  std::set<ge::AxisId> n_group_set(lhs_group.n_group_.begin(), lhs_group.n_group_.end());
  n_group_set.insert(rhs_group.n_group_.begin(), rhs_group.n_group_.end());
  RemoveNGroupAxisInXYRGroup(n_group_set, lhs_group);
  RemoveNGroupAxisInXYRGroup(n_group_set, rhs_group);
}

// 在此之前不应该做任何的合轴，否则很难推断出轴关系
// 1. (1, y0, 1) merge (1, y1, 1) ==> (1, max(y0, y1), 1), 如果节点2是broadcast节点，要求节点1的tiling
// group与节点2的输入节点的tiling group一致，否则应该满足y0 == y1
// 2. (1, y0, 1) merge (1, y1, r1) ==> (1, y1, r1), 要求y0 == y1 U r1
// 3. (1, y0, 1) merge (x1, y1, 1) ==> (x1, y1, 1)
// 4. (1, y0, 1) merge (x1, y1, r1) ==> (x1, y1, r1)
// 5. (1, y0, r0) merge (1, y1, 1) ==> (1, y0, r0), 要求y1 == y0 U r0
// 6. (1, y0, r0) merge (1, y1, r1) ==> (1, y0, r0), 要求y1 == y0, r1 == r0
// 7. (1, y0, r0) merge (x1, y1, 1) ==> (x2, y2, r0)
// 8. (1, y0, r0) merge (x1, y1, r1) ==> (x1, y1, r1)
// 9. (x0, y0, 1) merge (1, y1, 1) ==> (x0, y0, 1)
// 10. (x0, y0, 1) merge (1, y1, r1) ==> (x2, y2, r1)
// 11. (x0, y0, 1) merge (x1, y1, 1) ==> (x0, y0, 1)
// 12. (x0, y0, 1) merge (x1, y1, r1) ==> (x1, y1, r1)
// 13. (x0, y0, r0) merge (1, y1, 1) ==> (x0, y0, r0)
// 14. (x0, y0, r0) merge (1, y1, r1) ==> (x0, y0, r0)
// 15. (x0, y0, r0) merge (x1, y1, 1) ==> (x0, y0, r0)
// 16. (x0, y0, r0) merge (x1, y1, r1) ==> (x0, y0, r0)
bool TilingGroup::MergeAxesGroup(AxisGroup &target, AxisGroup &src, const bool is_disorder_mode) {
  // 先单独处理Ngroup 再做其他group的合并, 否则当前多套轴下无法做merge
  MergeNGroup(target, src);
  if (IsXYREmptyGroup(target)) {
    target = src;
    return true;
  }

  if (target == src) {
    return true;
  }

  static std::map<std::pair<GroupType, GroupType>, AxisGroupMergeFunc> type_to_merge_func_ = {
      {{GroupType::GROUP_Y, GroupType::GROUP_Y}, MergeYAndY},
      {{GroupType::GROUP_Y, GroupType::GROUP_YR}, MergeYAndYR},
      {{GroupType::GROUP_YR, GroupType::GROUP_Y}, MergeYRAndY},
      {{GroupType::GROUP_YR, GroupType::GROUP_YR}, MergeYRAndYR},
  };

  auto merge_type = std::make_pair(GetGroupType(target), GetGroupType(src));
  auto iter = type_to_merge_func_.find(merge_type);
  if (iter == type_to_merge_func_.end()) {
    return false;
  }
  return iter->second(target, src, is_disorder_mode);
}

Status TilingGroup::GenTilingGroup(const ascir::ImplGraph &impl_graph, AxisGroup &tiling_group) {
  std::vector<std::pair<std::string, AxisGroup>> node_name_to_tiling_group;
  std::set<ge::AxisId> n_group_set;
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (ScheduleUtils::IsBuffer(node)) {
      continue;
    }
    AxisGroup single_node_axes_group;
    GE_CHK_STATUS_RET(GenAxisGroupForSingleNode(*node, single_node_axes_group));
    n_group_set.insert(single_node_axes_group.n_group_.begin(), single_node_axes_group.n_group_.end());
    node_name_to_tiling_group.emplace_back(node->GetName(), single_node_axes_group);
  }
  tiling_group.n_group_.assign(n_group_set.begin(), n_group_set.end());

  // merge xyr groups.
  for (auto &iter : node_name_to_tiling_group) {
    GE_ASSERT_TRUE(MergeAxesGroup(tiling_group, iter.second),
                   "Merged axis group: %s to target: %s failed, the graph [%s] cannot be fused.",
                   iter.second.ToString().c_str(), tiling_group.ToString().c_str(), impl_graph.GetName().c_str());
  }

  return ge::SUCCESS;
}

Status TilingGroup::GenElewiseTilingGroup(ge::AscNode &node, AxisGroup &axes_group) {
  GE_CHK_STATUS_RET(ScheduleUtils::GetLoopAxis(node, axes_group.y_group_));
  axes_group.axes_order_.reserve(axes_group.y_group_.size());
  for (size_t i = 0UL; i < axes_group.y_group_.size(); ++i) {
    axes_group.axes_order_.push_back(i);
  }
  return ge::SUCCESS;
}

Status TilingGroup::GenReduceTilingGroup(ge::AscNode &node, AxisGroup &axes_group) {
  std::vector<ascir::AxisId> axes;
  GE_CHK_STATUS_RET(ScheduleUtils::GetLoopAxis(node, axes), "Get loop axis failed.");
  std::vector<ascir::SizeExpr> src_strides;
  GE_CHK_STATUS_RET(ScheduleUtils::GetLoopStrides(node, src_strides), "Get loop strides failed.");
  const std::vector<ascir::SizeExpr> &dst_strides = node.outputs[0].attr.strides;  // 前端保证
  GE_ASSERT_TRUE((src_strides.size() == dst_strides.size()),
                 "The output dim cnt [%zu] of reduce mismatch with input dim cnt [%zu].", dst_strides.size(),
                 src_strides.size());

  uint32_t reduce_dim{0U};
  for (uint32_t i = 0U; i < src_strides.size(); ++i) {
    if (src_strides[i] != dst_strides[i] && dst_strides[i] == 0) {
      reduce_dim = i;
      break;
    }
  }
  GE_ASSERT_TRUE((reduce_dim < axes.size()), "reduce dim is unsupported for ub_reduce.");
  axes_group.axes_order_.reserve(axes.size());
  for (size_t i = 0UL; i < axes.size(); ++i) {
    if (i < reduce_dim) {
      axes_group.y_group_.push_back(axes[i]);
      axes_group.axes_order_.push_back(i);
    } else {
      axes_group.n_group_.push_back(axes[i]);
    }
  }
  return ge::SUCCESS;
}

Status TilingGroup::GenConcatTilingGroup(ge::AscNode &node, AxisGroup &axes_group) {
  std::vector<ascir::AxisId> axes;
  GE_CHK_STATUS_RET(ScheduleUtils::GetLoopAxis(node, axes), "Get loop axis failed.");
  const std::vector<ascir::SizeExpr> &input_repeats = node.inputs[0].attr.repeats;    // 前端保证
  const std::vector<ascir::SizeExpr> &output_repeats = node.outputs[0].attr.repeats;  // 前端保证
  GE_ASSERT_TRUE((input_repeats.size() == output_repeats.size()),
                 "The output dim cnt [%zu] of concat mismatch with input dim cnt [%zu].", output_repeats.size(),
                 input_repeats.size());

  ascir::SizeExpr pre_size = ge::ops::One;
  uint32_t concat_dim{0U};
  for (uint32_t i = 0U; i < input_repeats.size(); ++i) {
    if (input_repeats[i] != output_repeats[i]) {
      concat_dim = i;
      break;
    }
    pre_size = pre_size * input_repeats[i];
  }
  // 首轴concat在schedule前会被替换成store，因此canfuse会按照elewise生成AxisGroup
  if (concat_dim == 0U || pre_size == (ge::ops::One)) {
    GE_CHK_STATUS_RET(ScheduleUtils::GetLoopAxis(node, axes_group.y_group_));
    axes_group.axes_order_.reserve(axes_group.y_group_.size());
    for (size_t i = 0UL; i < axes_group.y_group_.size(); ++i) {
      axes_group.axes_order_.push_back(i);
    }
    return ge::SUCCESS;
  }

  axes_group.axes_order_.reserve(axes.size());
  for (size_t i = 0UL; i < axes.size(); ++i) {
    if (i < concat_dim) {
      axes_group.y_group_.push_back(axes[i]);
      axes_group.axes_order_.push_back(i);
    } else {
      axes_group.n_group_.push_back(axes[i]);
    }
  }
  // 由于concat的输入和输出大小不同，codegen需要输入输出在concat_dim上用不同符号来表达
  // 因此需要同时将输入和输出的concat_dim的axis_id加到中ngroup中
  for (auto &input_view : node.inputs()) {
    if (input_view->attr.axis.size() > concat_dim) {
      axes_group.n_group_.push_back(input_view->attr.axis[concat_dim]);
    }
  }
  return ge::SUCCESS;
}

void TilingGroup::NormGroup(AxisGroup &group) {
  if (group.x_group_.empty()) {
    group.x_group_.push_back(kDefaultGroup);
  }
  if (group.r_group_.empty()) {
    group.r_group_.push_back(kDefaultGroup);
  }
}

bool TilingGroup::IsXYREmptyGroup(const AxisGroup &axis_group) {
  return axis_group.x_group_.empty() && axis_group.y_group_.empty() && axis_group.r_group_.empty();
}

// tiling group的生成应该考虑api的能力，特别是当api有明确的轴不可切时，应当放入Ngroup
Status TilingGroup::GenAxisGroupForSingleNode(ge::AscNode &node, AxisGroup &axes_group) {
  static std::map<ascir::ComputeType, AxisGroupGenFunc> compute_type_to_group_gen_func = {
      {ge::ComputeType::kComputeElewise, TilingGroup::GenElewiseTilingGroup},
      {ge::ComputeType::kComputeBroadcast, TilingGroup::GenElewiseTilingGroup},
      {ge::ComputeType::kComputeLoad, TilingGroup::GenElewiseTilingGroup},
      {ge::ComputeType::kComputeStore, TilingGroup::GenElewiseTilingGroup},
      {ge::ComputeType::kComputeReduce, TilingGroup::GenReduceTilingGroup},
      {ge::ComputeType::kComputeConcat, TilingGroup::GenConcatTilingGroup},
  };

  auto iter = compute_type_to_group_gen_func.find(node.attr.api.compute_type);
  GE_ASSERT_TRUE(iter != compute_type_to_group_gen_func.end(), "Unsupported compute type [%u].",
                 node.attr.api.compute_type);
  GE_CHK_STATUS_RET(iter->second(node, axes_group), "Gen tiling case failed, compute type [%u].",
                    static_cast<uint32_t>(node.attr.api.compute_type));
  return ge::SUCCESS;
}

}  // namespace optimize::autoschedule