/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/utils/node_utils.h"
#include "can_fuse/backend/backend_utils.h"
#include "lowering/asc_lowerer/loop_common.h"
#include "graph/debug/ge_op_types.h"
#include "symbolizer/symbolic_utils.h"
#include "lower_split_helper.h"

namespace ge {
namespace {
constexpr int64_t kAlignment = 32;
constexpr uint32_t kMaxInputNum = 63U;
}  // namespace
LowerSplitHelper::LowerSplitHelper(NodePtr fused_asc_backend_node) :
    fused_asc_backend_node_(std::move(fused_asc_backend_node)) {
}

graphStatus LowerSplitHelper::LiftingPoorPerfFusedAscBackendOps(const ComputeGraphPtr &graph) {
  for (const auto &node : graph->GetAllNodes()) {
    if (node->GetType() == kFusedAscBackendType) {
      LowerSplitHelper lower_split_helper(node);
      GE_ASSERT_GRAPH_SUCCESS(lower_split_helper.LiftingPoorPerfFusedAscBackendOp(),
                              "Failed to process %s", node->GetNamePtr());
    }
  }
  return ge::GRAPH_SUCCESS;
}

graphStatus LowerSplitHelper::LiftingPoorPerfFusedAscBackendOp() {
  GE_CHK_BOOL_RET_SPECIAL_STATUS(!FindSplitAscBackendNode(), GRAPH_SUCCESS, "split node not found");
  bool need_lifting = false;
  GE_ASSERT_SUCCESS(NeedLifting(need_lifting));
  if (need_lifting) {
    GE_ASSERT_SUCCESS(UnfoldFusedAscBackend());
  }
  return GRAPH_SUCCESS;
}

bool LowerSplitHelper::FindSplitAscBackendNode() {
  bool found = false;
  GE_ASSERT_NOTNULL(fused_asc_backend_node_->GetOpDescBarePtr());
  const auto attr = fused_asc_backend_node_->GetOpDescBarePtr()->GetAttrsGroup<AutoFuseAttrs>();
  if (attr != nullptr) {
    graph_ = attr->GetFuseComputeGraph();
    GE_ASSERT_NOTNULL(graph_);
    for (const auto &node : graph_->GetAllNodes()) {
      GE_ASSERT_NOTNULL(node->GetOpDescBarePtr());
      const auto sub_attr = node->GetOpDescBarePtr()->GetAttrsGroup<AutoFuseAttrs>();
      if ((sub_attr != nullptr) && (sub_attr->GetFuseType() == loop::FuseType::kSplit)) {
        split_asc_backend_node_ = node;
        const auto &asc_graph = sub_attr->GetAscGraph();
        GE_ASSERT_NOTNULL(asc_graph);
        split_node_ = FindSplitNode(*asc_graph);
        GE_ASSERT_NOTNULL(split_node_);
        found = true;
        break;
      }
    }
  }
  return found;
}

AscNodePtr LowerSplitHelper::FindSplitNode(const AscGraph &asc_graph) {
  AscNodePtr split_node;
  for (const auto &n : asc_graph.GetAllNodes()) {
    if (n->GetType() == kSplitType) {
      split_node = n;
      break;
    }
  }
  return split_node;
}

graphStatus LowerSplitHelper::ParseSplitNode() {
  bool found = false;
  for (size_t i = 0U; i < split_node_->inputs.Size(); ++i) {
    input_shapes_.emplace_back(split_node_->inputs[i].attr.repeats);
  }
  output_shape_ = split_node_->outputs[0].attr.repeats;
  GE_ASSERT_EQ(input_shapes_.front().size(), output_shape_.size());
  for (size_t i = 0U; i < output_shape_.size(); ++i) {
    if (input_shapes_.front()[i] != output_shape_[i]) {
      split_dim_ = i;
      found = true;
      break;
    }
  }
  GE_ASSERT_TRUE(found,
                 "[%s] failed to find split dim, input_shape[0] = %s, output_shape = %s",
                 fused_asc_backend_node_->GetNamePtr(),
                 ToString(input_shapes_.front()).c_str(),
                 ToString(output_shape_).c_str());
  return GRAPH_SUCCESS;
}

graphStatus LowerSplitHelper::ParseSplitCase() {
  int64_t stride = ge::GetSizeByDataType(split_node_->GetOpDesc()->GetOutputDesc(0).GetDataType());
  for (size_t i = split_dim_ + 1U; i < output_shape_.size(); ++i) {
    auto &dim_expr = output_shape_[i];
    if (dim_expr.IsConstExpr()) {
      int64_t split_dim_size = -1;
      dim_expr.GetConstValue(split_dim_size);
      if (split_dim_size >= 0) {
        stride *= split_dim_size;
      }
    }
  }
  size_t num_aligned = 0;
  for (const auto in_anchor : split_asc_backend_node_->GetAllInDataAnchorsPtr()) {
    if (in_anchor != nullptr) {
      GE_ASSERT_TRUE(static_cast<size_t>(in_anchor->GetIdx()) < input_shapes_.size());
      auto &input_shape = input_shapes_[in_anchor->GetIdx()];
      GE_ASSERT_EQ(input_shape.size(), output_shape_.size());
      const auto dim_size = input_shape[split_dim_];
      GE_CHK_BOOL_RET_SPECIAL_STATUS((!dim_size.IsConstExpr()),
                                     ge::SUCCESS,
                                     "contains non-const dim: %s",
                                     SymbolicUtils::ToString(dim_size).c_str());
      int64_t split_dim_size_val = -1;
      (void) dim_size.GetConstValue(split_dim_size_val);
      GE_CHK_BOOL_RET_SPECIAL_STATUS(split_dim_size_val < 0, ge::SUCCESS,
                                     "input[%zu] contains %ld dim", in_anchor->GetIdx(), split_dim_size_val);
      GE_ASSERT_NOTNULL(in_anchor->GetPeerOutAnchor());
      const auto peer_node = in_anchor->GetPeerOutAnchor()->GetOwnerNodeBarePtr();
      GE_ASSERT_NOTNULL(peer_node);
      GELOGI("input[%d] connected to %s(%s)", in_anchor->GetIdx(), peer_node->GetNamePtr(), peer_node->GetTypePtr());
      if (peer_node->GetType() == kAscBackendType) {
        total_fused_dim_size_ += split_dim_size_val;
      }
      num_aligned += static_cast<int64_t>(stride * split_dim_size_val % kAlignment == 0);
    }
  }
  case_ = split_dim_ == 0 ? SplitCase::kFirstDim :
          (num_aligned == split_asc_backend_node_->GetInDataNodesSize() ? SplitCase::kAllAligned
                                                                         : SplitCase::kOther);
  return GRAPH_SUCCESS;
}
graphStatus LowerSplitHelper::NeedLifting(bool &need_lifting) {
  static const std::map<SplitCase, std::string> kCaseToName
      {{SplitCase::kFirstDim, "first_dim"}, {SplitCase::kAllAligned, "aligned"}, {SplitCase::kOther, "other"}};
  static const std::map<SplitCase, ge::float64_t> kCaseToRatio{
      {SplitCase::kFirstDim, 0.0},
      {SplitCase::kAllAligned, 0.3333},
      {SplitCase::kOther, 0.3333},
  };
  GE_CHK_BOOL_RET_SPECIAL_STATUS(split_asc_backend_node_->GetAllInDataAnchorsSize() > kMaxInputNum, GRAPH_SUCCESS,
                                 "num_inputs = %zu, do not lifting",
                                 split_asc_backend_node_->GetAllInDataAnchorsSize());
  GE_CHK_BOOL_RET_SPECIAL_STATUS(split_asc_backend_node_->GetOutDataNodesSize() == 1U, GRAPH_SUCCESS, "single output");
  GE_ASSERT_SUCCESS(ParseSplitNode());
  // 暂不处理split_dim后为动态shape的场景
  GE_CHK_BOOL_RET_SPECIAL_STATUS(!output_shape_[split_dim_].IsConstExpr(),
                                 GRAPH_SUCCESS,
                                 "split dim size is non-const");
  (void) output_shape_[split_dim_].GetConstValue(output_dim_size_);
  GE_CHK_BOOL_RET_SPECIAL_STATUS(output_dim_size_ <= 0,
                                 GRAPH_SUCCESS,
                                 "split dim size is not positive");
  GE_ASSERT_SUCCESS(ParseSplitCase());
  GE_CHK_BOOL_RET_SPECIAL_STATUS(case_ == SplitCase::kNoLifting, GRAPH_SUCCESS, "No need for lifting");
  auto buffer_ratio = static_cast<float64_t>(total_fused_dim_size_) / static_cast<float64_t>(output_dim_size_);
  auto threshold = kCaseToRatio.at(case_);
  need_lifting = buffer_ratio < threshold;
  GELOGI("FusedAscBackend: %s, split: %s, case = %s, ratio = %ld/%ld = %.15f, threshold = %f, need_lifting = %d",
         fused_asc_backend_node_->GetNamePtr(), split_node_->GetNamePtr(),
         kCaseToName.at(case_).c_str(), total_fused_dim_size_, output_dim_size_,
         buffer_ratio, threshold, need_lifting);
  return GRAPH_SUCCESS;
}

graphStatus LowerSplitHelper::UnfoldFusedAscBackend() const {
  auto is_valid_graph = CheckGraph();
  GE_LOGW_IF(!is_valid_graph, "[%s] skip unfold, graph is abnormal", fused_asc_backend_node_->GetNamePtr());
  if (is_valid_graph) {
    GELOGI("FusedAscBackend node name = [%s], AscBackend node name = [%s], split node name = [%s]",
           fused_asc_backend_node_->GetNamePtr(), split_asc_backend_node_->GetNamePtr(), split_node_->GetNamePtr());
    auto parent_graph = fused_asc_backend_node_->GetOwnerComputeGraph();
    GE_ASSERT_GRAPH_SUCCESS(GraphUtils::UnfoldGraph(graph_, parent_graph, fused_asc_backend_node_, nullptr),
                            "Failed to unfold graph");
    GE_ASSERT_GRAPH_SUCCESS(parent_graph->TopologicalSorting());
  }
  return GRAPH_SUCCESS;
}

bool LowerSplitHelper::CheckGraph() const {
  auto split_output_node = graph_->FindFirstNodeMatchType(NETOUTPUT);
  GE_WARN_ASSERT(split_output_node != nullptr);
  auto in_num = graph_->GetInputNodes().size();
  auto parent_in_num = static_cast<size_t>(fused_asc_backend_node_->GetAllInDataAnchorsSize());
  GE_WARN_ASSERT(in_num == parent_in_num, "[%s] input not match, in_num = %u, parent_node in_num = %u",
                 fused_asc_backend_node_->GetNamePtr(), in_num, parent_in_num);

  auto out_num = split_output_node->GetAllInDataAnchorsSize();
  auto parent_out_num = fused_asc_backend_node_->GetAllOutDataAnchorsSize();
  GE_WARN_ASSERT(out_num == parent_out_num, "[%s] output not match, out_num = %u, parent out_num = %u",
                 fused_asc_backend_node_->GetNamePtr(), out_num, parent_out_num);
  return true;
}
}  // namespace ge