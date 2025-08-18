/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "optimize/task_generator/concat_group_partitioner.h"

#include <queue>

#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "graph/utils/graph_utils.h"

#include "ascir_ops.h"
#include "ascir/meta/ascir_ops_utils.h"
#include "platform/platform_factory.h"

namespace optimize {
namespace {
constexpr uint32_t kMaxInputNum = 48U;
constexpr int32_t kAlignment = 32;
constexpr int32_t kMinSizeForSmallTail = kAlignment * 2;
}  // namespace

ConcatGroupPartitioner::ConcatGroupPartitioner(ge::AscNodePtr concat_node, size_t concat_dim)
    : concat_node_(std::move(concat_node)), concat_dim_(concat_dim) {
}

Status ConcatGroupPartitioner::Initialize() {
  constexpr uint32_t kLargeInputNum = 512;
  // 防止group过小
  GE_ASSERT_SUCCESS(IndexIo());
  const auto &output_attr = concat_node_->outputs[0].attr;
  dtype_size_ = ge::GetSizeByDataType(output_attr.dtype);
  GE_ASSERT_TRUE(dtype_size_ > 0,
                 "unsupported dtype: %d, size = %ld",
                 static_cast<int32_t>(output_attr.dtype),
                 dtype_size_);
  auto platform = PlatformFactory::GetInstance().GetPlatform();
  GE_ASSERT_NOTNULL(platform);
  if (platform->IsConcatSupportSmallTailKernel()) {
    const auto is_tail_concat = (concat_dim_ == output_attr.repeats.size() - 1UL);
    can_use_small_tail_ = is_tail_concat && (dtype_size_ == sizeof(uint16_t) || dtype_size_ == sizeof(uint32_t));
  }
  group_type_to_limit_[kGroupTypeDefault] = kMaxBlockSize / dtype_size_;
  group_type_to_limit_[kGroupTypeAligned] = kMaxBlockSize / dtype_size_;
  group_type_to_limit_[kGroupTypeSmallTail] = kMaxBlockSizeForSmallTail;
  const uint32_t num_inputs = concat_node_->inputs.Size();
  const uint32_t alignment = kAlignment / static_cast<uint32_t>(dtype_size_);
  max_input_num_per_group_ = (num_inputs / 2U + alignment - 1U) / alignment * alignment;
  const uint32_t max_input_num = num_inputs >= kLargeInputNum ? kMaxInputNum : 32U;
  const uint32_t min_input_num = alignment;  // 防止group过小
  max_input_num_per_group_ = std::max(std::min(max_input_num_per_group_, max_input_num), min_input_num);
  GELOGI("input_num = %u, max_input_num_per_group = %u", num_inputs, max_input_num_per_group_);
  return ge::SUCCESS;
}

Status ConcatGroupPartitioner::PartitionGroups(std::vector<ConcatGroup> &groups) {
  GE_ASSERT_SUCCESS(Initialize());
  const auto &output_attr = concat_node_->outputs[0].attr;
  for (size_t i = concat_dim_ + 1; i < output_attr.repeats.size(); ++i) {
    const auto &expr = output_attr.repeats[i];
    GE_CHK_BOOL_RET_SPECIAL_STATUS(!expr.IsConstExpr(), ge::SUCCESS, "contains non-static dim after concat dim");
    int64_t value = -1;
    GE_ASSERT_TRUE(expr.GetConstValue(value));
    GE_ASSERT_TRUE(value >= 0);
    stride_ *= value;
  }
  GELOGD("stride = %ld", stride_);
  const auto &all_in_data_anchors = concat_node_->GetAllInDataAnchorsPtr();
  for (size_t i = 0UL; i < all_in_data_anchors.size(); ++i) {
    const auto &repeats = concat_node_->inputs[i].attr.repeats;
    const auto &expr = repeats[concat_dim_];
    int64_t size = -1;
    if (expr.IsConstExpr()) {
      GE_ASSERT_TRUE(expr.GetConstValue(size));
      GE_ASSERT_TRUE(size >= 0);
      size *= stride_;
    }
    // 需要单独一组的case: 动态, 或存在输出多引用, 或大小超过阈值
    if (!expr.IsConstExpr() || (multi_ref_input_indices_.count(i) > 0)
        || ((size * dtype_size_) > kGroupEltSizeThreshold)) {
      if (index_start_ != -1) {
        GroupEnd(i, kGroupTypeNone);
      }
      groups_.emplace_back(ConcatGroup{i, i + 1, kGroupTypeNone, -1});
      continue;
    }
    auto new_group_type = GetGroupType(size);
    if (index_start_ == -1) {
      GroupStart(static_cast<int64_t>(i), new_group_type, size);
      continue;
    }
    if (NeedSubmit(i, size, new_group_type)) {
      GroupEnd(i, new_group_type);
      if (index_start_ == -1) {
        GroupStart(static_cast<int64_t>(i), new_group_type, size);
        continue;
      }
    }
    UpdateStatus(i, size);
  }
  if (index_start_ != -1) {
    GroupEnd(all_in_data_anchors.size(), kGroupTypeNone);
  }
  MergeSmallGroups(groups);
  return ge::SUCCESS;
}

bool ConcatGroupPartitioner::NeedSubmit(size_t i, int64_t size, int32_t new_group_type) const {
  // 以下场景需要提交当前group: 1. group_type不同；2. 超过size上限, 3. 超过数量上限
  return (group_type_ != new_group_type) ||
      ((cur_size_ + size) > GetSizeLimitByGroupType(group_type_)) ||
      (i - index_start_ >= max_input_num_per_group_);
}

void ConcatGroupPartitioner::UpdateStatus(size_t index, int64_t size) {
  cur_size_ += size;
  auto total_size = cur_size_ * dtype_size_;
  if ((group_type_ == kGroupTypeSmallTail) && (total_size % kAlignment == 0) && (total_size >= kMinSizeForSmallTail)) {
    last_aligned_index_ = index;
    last_aligned_size_ = cur_size_;
  }
}

void ConcatGroupPartitioner::GroupStart(int64_t index_start, int32_t group_type, int64_t size) {
  index_start_ = index_start;
  group_type_ = group_type;
  cur_size_ = size;
}

void ConcatGroupPartitioner::GroupEnd(size_t index_end, int32_t new_group_type) {
  if (group_type_ != kGroupTypeSmallTail) {
    groups_.emplace_back(ConcatGroup{static_cast<size_t>(index_start_), index_end, group_type_, cur_size_});
    index_start_ = -1;
    return;
  }

  // 小尾轴时，因为输出需要跳写且暂时不支持pad, 所以如果ub不对齐，只能退化到默认的Concat实现
  // 所以此处尽量对齐到32
  if (last_aligned_index_ > 0) {
    // 有足够多的输入组成对齐的小尾轴concat
    ConcatGroup group{static_cast<size_t>(index_start_), last_aligned_index_ + 1, group_type_, last_aligned_size_};
    groups_.emplace_back(group);
    cur_size_ -= last_aligned_size_;
    if (last_aligned_index_ + 1 != index_end) {
      index_start_ = static_cast<int64_t>(last_aligned_index_) + 1;
      // 如果对齐边界后还有剩下的，且group type切换，则转为Default
      if (new_group_type != group_type_) {
        group_type_ = kGroupTypeDefault;
      }
    } else {
      index_start_ = -1;
    }
  } else {
    // 没有足够多的输入组成对齐的小尾轴concat，则将该group进行拆分
    if ((!groups_.empty()) && (groups_.back().group_type == kGroupTypeDefault)) {
      // 可以与前一个group合并
      if (index_end - groups_.back().start < max_input_num_per_group_) {
        // 如果将当前小尾轴的inputs作为default加入到前一个group中后input未达到max, 则pop出来，继续累积
        index_start_ = static_cast<int64_t>(groups_.back().start);
        groups_.pop_back();
      } else {
        groups_.back().end = groups_.back().start + max_input_num_per_group_;
        index_start_ = static_cast<int64_t>(groups_.back().end);
      }
    }
    group_type_ = kGroupTypeDefault;
  }
  last_aligned_index_ = 0;
  last_aligned_size_ = -1;

  if ((index_start_ != -1) && (group_type_ != new_group_type)) {
    groups_.emplace_back(ConcatGroup{static_cast<size_t>(index_start_), index_end, group_type_, cur_size_});
    index_start_ = -1;
  }
}

ge::Status ConcatGroupPartitioner::IndexIo() {
  // 防止后续拆出同一个图有多个Concat，先简单处理，都转为Store
  for (const auto &in_data_anchor : concat_node_->GetAllInDataAnchorsPtr()) {
    GE_CHECK_NOTNULL(in_data_anchor);
    // 遍历到Load为止
    auto peer_anchor = in_data_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(peer_anchor);
    auto peer_node = peer_anchor->GetOwnerNodeBarePtr();
    GE_CHECK_NOTNULL(peer_node);
    auto root_nodes = FindRootNodes(peer_node);
    for (const auto &root_node : root_nodes) {
      root_to_in_[root_node->GetName()].emplace(in_data_anchor->GetIdx());
    }
  }
  for (const auto &root_and_in : root_to_in_) {
    if (root_and_in.second.size() > 1U) {
      for (auto index : root_and_in.second) {
        multi_ref_input_indices_.emplace(index);
      }
    }
  }
  return ge::SUCCESS;
}

std::vector<const ge::Node *> ConcatGroupPartitioner::FindRootNodes(const ge::Node *node) {
  std::vector<const ge::Node *> root_nodes;
  std::set<const ge::Node *> visited;
  std::vector<const ge::Node *> nodes{node};
  while (!nodes.empty()) {
    auto cur_node = nodes.back();
    nodes.pop_back();
    // 向上，到Load为止
    const auto &in_data_nodes = cur_node->GetInDataNodes();
    if ((!in_data_nodes.empty()) &&
        (ge::ops::IsOps<ge::ascir_op::Data>(in_data_nodes.at(0)) ||
            ge::ops::IsOps<ge::ascir_op::Scalar>(in_data_nodes.at(0)))) {
      root_nodes.emplace_back(cur_node);
      continue;
    }
    (void)visited.emplace(cur_node).second;
    for (const auto &in_data_node : cur_node->GetInDataNodes()) {
      if (in_data_node != nullptr && visited.find(in_data_node.get()) == visited.cend()) {
        nodes.emplace_back(in_data_node.get());
      }
    }
  }
  return root_nodes;
}

int64_t ConcatGroupPartitioner::GetSizeLimitByGroupType(int32_t group_type) const {
  return group_type_to_limit_.at(group_type);
}

int32_t ConcatGroupPartitioner::GetGroupType(int64_t size) const {
  if (((size * dtype_size_) % kAlignment) == 0) {
    return kGroupTypeAligned;
  }
  if (can_use_small_tail_ && (size <= kSmallTailLimit)) {
    return kGroupTypeSmallTail;
  }
  return kGroupTypeDefault;
}

void ConcatGroupPartitioner::MergeSmallGroups(std::vector<ConcatGroup> &groups) {
  // 将过小的group转为default, 供后续合并
  ConvertToDefaultIfTooSmall();
  for (size_t index = 0UL; index < groups_.size() - 1UL; ++index) {
    auto &lhs_group = groups_[index];
    auto &rhs_group = groups_[index + 1];
    if (CanMerge(lhs_group, rhs_group)) {
      // align + default -> default
      // default + default -> default
      if (((lhs_group.group_type == kGroupTypeAligned) || (lhs_group.group_type == kGroupTypeDefault)) &&
          (rhs_group.group_type == kGroupTypeDefault)) {
        rhs_group.start = lhs_group.start;
        rhs_group.size += lhs_group.size;
        lhs_group.size = 0;
        lhs_group.end = lhs_group.start;
      }
    }
  }
  for (const auto &group : groups_) {
    if (group.start != group.end) {
      groups.emplace_back(group);
    }
  }
}

bool ConcatGroupPartitioner::CanMerge(const ConcatGroupPartitioner::ConcatGroup &lhs,
                                      const ConcatGroupPartitioner::ConcatGroup &rhs) const {
  auto total_num = (lhs.end - lhs.start) + (rhs.end - rhs.start);
  return (total_num <= max_input_num_per_group_) && ((lhs.size + rhs.size) <= kMaxBlockSize);
}

void ConcatGroupPartitioner::ConvertToDefaultIfTooSmall() {
  for (auto &group : groups_) {
    if ((group.group_type == kGroupTypeSmallTail) && (group.end - group.start == 1)) {
      group.group_type = kGroupTypeDefault;
    }
  }
}
}  // namespace optimize