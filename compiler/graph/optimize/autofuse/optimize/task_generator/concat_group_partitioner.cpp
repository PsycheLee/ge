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
constexpr int32_t kConcatAlgTranspose = 0;
constexpr int64_t kVectorBlockSize = 256;
}  // namespace

ConcatGroupPartitioner::ConcatGroupPartitioner(ge::AscNodePtr concat_node, size_t concat_dim)
    : concat_node_(std::move(concat_node)), concat_dim_(concat_dim) {
}

Status ConcatGroupPartitioner::Initialize() {
  // 防止group过小
  ascir::ImplGraph graph("");
  GE_ASSERT_SUCCESS(ge::AscGraphUtils::FromComputeGraph(concat_node_->GetOwnerComputeGraph(), graph));
  GE_ASSERT_SUCCESS(DivideRootNodes(graph));
  GE_ASSERT_SUCCESS(IndexIo());
  const auto &output_attr = concat_node_->outputs[0].attr;
  dtype_size_ = ge::GetSizeByDataType(output_attr.dtype);
  GE_ASSERT_TRUE(dtype_size_ > 0,
                 "unsupported dtype: %d, size = %ld",
                 static_cast<int32_t>(output_attr.dtype),
                 dtype_size_);
  auto backend_spec = BackendSpec::GetInstance();
  GE_ASSERT_NOTNULL(backend_spec);
  concat_by_transpose_ = (backend_spec->concat_alg == kConcatAlgTranspose);
  if (concat_by_transpose_) {
    const auto is_tail_concat = (concat_dim_ == output_attr.repeats.size() - 1UL);
    can_use_small_tail_ = is_tail_concat && (dtype_size_ == sizeof(uint16_t) || dtype_size_ == sizeof(uint32_t));
  }
  group_type_to_limit_[kGroupTypeDefault] = kMaxBlockSize / dtype_size_;
  group_type_to_limit_[kGroupTypeAligned] = kMaxBlockSize / dtype_size_;
  group_type_to_limit_[kGroupTypeScalar] = kVectorBlockSize / dtype_size_;
  group_type_to_limit_[kGroupTypeSmallTailAndAligned] = kMaxBlockSize / dtype_size_;
  group_type_to_limit_[kGroupTypeSmallTail] = kMaxBlockSizeForSmallTail;
  int64_t known_rows = 1L;
  bool all_known = true;
  for (size_t i = 0; i < concat_dim_; ++i) {
    const auto &expr = output_attr.repeats[i];
    if (expr.IsConstExpr()) {
      int64_t value = -1;
      GE_ASSERT_TRUE(expr.GetConstValue(value) && (value >= 0));
      known_rows *= value;
    }
    all_known = all_known && expr.IsConstExpr();
  }
  if (known_rows < kGroupParallelRowThreshold) {
    constexpr uint32_t kLargeInputNum = 512;
    constexpr uint32_t kMinGroupNum = 2U;
    const uint32_t num_inputs = concat_node_->inputs.Size();
    max_input_num_per_group_ = num_inputs / kMinGroupNum;
    if (num_inputs % kMinGroupNum != 0) {
      max_input_num_per_group_ += 1;
    }
    const uint32_t max_input_num =
        num_inputs >= kLargeInputNum ? kMaxInputNum : (backend_spec->concat_alg == kConcatAlgTranspose) ? 32U : 16U;
    max_input_num_per_group_ = std::min(max_input_num_per_group_, max_input_num);
  }
  is_concat_scalar_ = all_known && (known_rows == 1);
  GELOGI("output_repeat = %s, concat_dim = %zu, input_num = %u, max_input_num_per_group = %u",
         ge::ToString(output_attr.repeats).c_str(), concat_dim_, concat_node_->inputs.Size(), max_input_num_per_group_);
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
    const auto new_group_type = GetGroupType(size);
    // 需要单独一组的case: 动态, 或存在输出多引用, 或大小超过阈值
    if (!expr.IsConstExpr() || (multi_ref_input_indices_.count(i) > 0)
        || ((size * dtype_size_) > kGroupEltSizeThreshold) || (new_group_type == kGroupTypeNone)) {
      if (index_start_ != -1) {
        GroupEnd(i);
      }
      groups_.emplace_back(ConcatGroup{i, i + 1, kGroupTypeNone, -1});
      continue;
    }
    if (index_start_ == -1) {
      GroupStart(static_cast<int64_t>(i), new_group_type, size);
      continue;
    }
    if (NeedSubmit(i, size, new_group_type)) {
      GroupEnd(i);
      GroupStart(static_cast<int64_t>(i), new_group_type, size);
    } else {
      UpdateStatus(i, size);
    }
  }
  if (index_start_ != -1) {
    GroupEnd(all_in_data_anchors.size());
  }
  MergeSmallGroups(groups);
  GE_ASSERT_SUCCESS(MergeRootNodes(groups));
  return ge::SUCCESS;
}

bool ConcatGroupPartitioner::NeedSubmit(size_t i, int64_t size, uint32_t new_group_type) {
  // 以下场景需要提交当前group: 1. 超过size上限, 2. 超过数量上限
  if (((cur_size_ + size) > GetSizeLimitByGroupType(group_type_)) ||
      (i - index_start_ >= max_input_num_per_group_)) {
    GELOGD("Size limit(%ld) or number limit(%u) reached, index = %zu, size = %ld, num = %zu",
           GetSizeLimitByGroupType(group_type_), max_input_num_per_group_,
           i, cur_size_ + size, i - index_start_);
    return true;
  }
  if (new_group_type == group_type_) {
    return false;
  }

  // 检查group type是否相容
  auto merged_group_type = group_type_ & new_group_type;
  if (merged_group_type == 0U) {
    // 防止过小的group
    if ((i - index_start_ == 1) && (group_type_ != kGroupTypeDefault) && (group_type_ != kGroupTypeScalar)) {
      GELOGD("group has only one element, convert to %s", GroupTypeToString(new_group_type).c_str());
      group_type_ = kGroupTypeDefault;
      return false;
    }
    GELOGD("Group type changed, index = %zu, group_type = [%s], new_group_type = [%s]",
           i, GroupTypeToString(group_type_).c_str(), GroupTypeToString(new_group_type).c_str());
    return true;
  }
  // small_and_algin & small -> small时，需要检查size是否会超过
  if ((merged_group_type == kGroupTypeSmallTail) && (cur_size_ + size) > GetSizeLimitByGroupType(kGroupTypeSmallTail)) {
    GELOGD("Size limit(%ld) reached, index = %zu, size = %ld",
           GetSizeLimitByGroupType(kGroupTypeSmallTail), i, cur_size_ + size);
    return true;
  }
  group_type_ = merged_group_type;
  return false;
}

void ConcatGroupPartitioner::UpdateStatus(size_t index, int64_t size) {
  cur_size_ += size;
  if ((group_type_ == kGroupTypeSmallTailAndAligned) && (cur_size_ >= GetSizeLimitByGroupType(kGroupTypeSmallTail))) {
    GELOGD("size(%ld) >= size limit(%ld), concat type from [AlignAndSmallTail] to [Aligned]",
           cur_size_, GetSizeLimitByGroupType(kGroupTypeSmallTail));
    group_type_ = kGroupTypeAligned;
  }
}

void ConcatGroupPartitioner::GroupStart(int64_t index_start, uint32_t group_type, int64_t size) {
  index_start_ = index_start;
  group_type_ = group_type;
  cur_size_ = size;
  GELOGD("group start, index = %zu, type = %s", index_start, GroupTypeToString(group_type).c_str());
}

void ConcatGroupPartitioner::GroupEnd(size_t index_end) {
  GELOGD("group end, start_index = %zu, end_index = %zu, type = [%s], size = %ld",
         index_start_, index_end, GroupTypeToString(group_type_).c_str(), cur_size_);
  groups_.emplace_back(ConcatGroup{static_cast<size_t>(index_start_), index_end, group_type_, cur_size_});
  index_start_ = -1;
  group_type_ = -1;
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

int64_t ConcatGroupPartitioner::GetSizeLimitByGroupType(uint32_t group_type) const {
  return group_type_to_limit_.at(group_type);
}

uint32_t ConcatGroupPartitioner::GetGroupType(int64_t size) const {
  if (is_concat_scalar_) {
    return (size == 1L) ? kGroupTypeScalar : kGroupTypeNone;
  }
  bool aligned = ((size * dtype_size_) % kAlignment) == 0;
  bool is_small_tail = (can_use_small_tail_ && (size <= kSmallTailLimit));
  if (aligned && is_small_tail) {
    return kGroupTypeSmallTailAndAligned;
  }
  if (aligned) {
    return kGroupTypeAligned;
  }
  if (is_small_tail) {
    return kGroupTypeSmallTail;
  }
  return kGroupTypeDefault;
}

void ConcatGroupPartitioner::MergeGroups(std::vector<ConcatGroup>::value_type &lhs_group,
                                         std::vector<ConcatGroup>::value_type &rhs_group) {
  rhs_group.start = lhs_group.start;
  rhs_group.size += lhs_group.size;
  lhs_group.size = 0;
  lhs_group.end = lhs_group.start;
}

void ConcatGroupPartitioner::MergeSmallGroups(std::vector<ConcatGroup> &groups) {
  // 将过小的group转为default, 供后续合并
  ConvertToDefaultIfTooSmall();
  for (size_t index = 0UL; index < groups_.size() - 1UL; ++index) {
    auto &lhs_group = groups_[index];
    auto &rhs_group = groups_[index + 1];
    if (CanMerge(lhs_group, rhs_group)) {
      // same mergeable group type
      // align + default -> default
      if (((lhs_group.group_type != kGroupTypeNone) && (lhs_group.group_type == rhs_group.group_type)) ||
          (IsAligned(lhs_group.group_type) && (rhs_group.group_type == kGroupTypeDefault))) {
        MergeGroups(lhs_group, rhs_group);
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
  auto any_group_has_single_item = (lhs.end - lhs.start == 1) || (rhs.end - rhs.start == 1);
  auto max_size = lhs.group_type == kGroupTypeScalar ? group_type_to_limit_.at(kGroupTypeScalar) : kMaxBlockSize;
  return (any_group_has_single_item || (total_num <= max_input_num_per_group_)) &&
         ((lhs.size + rhs.size) <= max_size);
}

void ConcatGroupPartitioner::ConvertToDefaultIfTooSmall() {
  for (auto &group : groups_) {
    if ((group.end - group.start == 1) &&
        (IsSmallTail(group.group_type) || ((!concat_by_transpose_) && IsAligned(group.group_type)))) {
      GELOGD("group start with index = %zu, size = 1, concat type from [%s] to [Default]", group.start,
             GroupTypeToString(group.group_type).c_str());
      group.group_type = kGroupTypeDefault;
    }
  }
}

std::string ConcatGroupPartitioner::GroupTypeToString(uint32_t group_type) {
  static const std::map<uint32_t, std::string> kGroupTypeToStr {
      {ConcatGroupPartitioner::kGroupTypeDefault, "Default"},
      {ConcatGroupPartitioner::kGroupTypeAligned, "Aligned"},
      {ConcatGroupPartitioner::kGroupTypeSmallTailAndAligned, "AlignAndSmallTail"},
      {ConcatGroupPartitioner::kGroupTypeSmallTail, "SmallTail"},
      {ConcatGroupPartitioner::kGroupTypeScalar, "Scalar"},
  };
  return kGroupTypeToStr.at(group_type);
}

bool ConcatGroupPartitioner::IsAligned(uint32_t group_type) {
  return (group_type & kGroupTypeAligned) != 0U;
}

bool ConcatGroupPartitioner::IsSmallTail(uint32_t group_type) {
  return (group_type & kGroupTypeSmallTail) != 0U;
}

ge::Status ConcatGroupPartitioner::DivideRootNodes(ascir::ImplGraph &graph) {
  for (const auto &node : graph.GetAllNodes()) {
    if (!ge::ops::IsOps<ge::ascir_op::Load>(node) || node->GetOutDataNodes().size() <= 1) {
      continue;
    }
    name_to_origin_name_[node->GetName()] = node->GetName();
    auto out_anchor = node->GetOutDataAnchor(0);
    GE_ASSERT_NOTNULL(out_anchor);
    auto peer_in_anchors = out_anchor->GetPeerInDataAnchors();
    auto in_data_nodes = node->GetInDataNodes();
    GE_ASSERT_EQ(in_data_nodes.size(), 1UL);
    const auto &data_node = in_data_nodes.at(0);
    for (size_t i = 1UL; i < peer_in_anchors.size(); ++i) {
      const auto &data_op_desc = ge::GraphUtils::CopyOpDesc(data_node->GetOpDesc(), nullptr);
      GE_CHECK_NOTNULL(data_op_desc);
      data_op_desc->SetName(data_node->GetName() + "_dup_" + std::to_string(i));
      ge::Operator data_op = ge::OpDescUtils::CreateOperatorFromOpDesc(data_op_desc);
      auto new_data_node = graph.AddNode(data_op);
      GE_ASSERT_TRUE(
          ge::AscGraph::CopyAscNodeTensorAttr(std::dynamic_pointer_cast<ge::AscNode>(data_node), new_data_node),
          "DoCopyAscNodeTensorAttr failed, node = %s[%s]", node->GetNamePtr(), node->GetTypePtr());
      auto &peer_anchor = peer_in_anchors.at(i);
      const auto &op_desc = ge::GraphUtils::CopyOpDesc(node->GetOpDesc(), nullptr);
      GE_CHECK_NOTNULL(op_desc);
      op_desc->SetName(node->GetName() + "_dup_" + std::to_string(i));
      ge::Operator op = ge::OpDescUtils::CreateOperatorFromOpDesc(op_desc);
      auto new_load_node = graph.AddNode(op);
      GE_ASSERT_TRUE(ge::AscGraph::CopyAscNodeTensorAttr(node, new_load_node),
                     "DoCopyAscNodeTensorAttr failed, node = %s[%s]",
                     node->GetNamePtr(), node->GetTypePtr());
      peer_anchor->UnlinkAll();
      GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(new_data_node->GetOutDataAnchor(0), new_load_node->GetInDataAnchor(0)));
      GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(new_load_node->GetOutDataAnchor(0), peer_anchor));
      name_to_origin_name_[new_load_node->GetName()] = node->GetName();
    }
  }
  return ge::SUCCESS;
}

ge::Status ConcatGroupPartitioner::MergeRootNodes(const std::vector<ConcatGroup> &groups) {
  const auto &owner_graph = concat_node_->GetOwnerComputeGraph();
  for (const auto &group : groups) {
    std::map<std::string, std::set<const ge::Node *>> grouped_nodes;
    for (size_t i = group.start; i < group.end; ++i) {
      const auto in_anchor = concat_node_->GetInDataAnchor(static_cast<int32_t>(i));
      const auto root_nodes = FindRootNodes(in_anchor->GetPeerOutAnchor()->GetOwnerNode().get());
      for (const auto &root_node : root_nodes) {
        const auto &it = name_to_origin_name_.find(root_node->GetName());
        if (it != name_to_origin_name_.end()) {
          grouped_nodes[it->second].emplace(root_node);
        }
      }
    }
    for (const auto &[unused, nodes] : grouped_nodes) {
      if (nodes.size() <= 1) {
        continue;
      }
      auto load_out_anchor = (*nodes.begin())->GetOutDataAnchor(0);
      for (auto it = std::next(nodes.begin()); it != nodes.end(); ++it) {
        const auto load_node_to_merge = *it;
        auto out_anchor = load_node_to_merge->GetOutDataAnchor(0);
        GE_ASSERT_NOTNULL(out_anchor);
        for (const auto &peer_anchor : out_anchor->GetPeerInDataAnchors()) {
          GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::RemoveEdge(out_anchor, peer_anchor));
          GE_ASSERT_GRAPH_SUCCESS(ge::GraphUtils::AddEdge(load_out_anchor, peer_anchor));
          GE_ASSERT_GRAPH_SUCCESS(owner_graph->RemoveNode(load_node_to_merge->GetInDataNodes().at(0)));
          GE_ASSERT_GRAPH_SUCCESS(owner_graph->RemoveNode(out_anchor->GetOwnerNode()));
        }
      }
    }
  }
  return ge::SUCCESS;
}

}  // namespace optimize