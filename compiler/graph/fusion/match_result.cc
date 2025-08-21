/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/
#include "graph/fusion/match_result.h"
#include "graph/anchor.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/op_type_utils.h"
#include "common/checker.h"

#include "base/common/plugin/ge_util.h"
#include "framework/common/types.h"

namespace ge {
namespace fusion {
class MatchResultImpl {
 public:
  explicit MatchResultImpl(const Pattern *const pattern) : pattern_(pattern) {}

  MatchResultImpl(const MatchResultImpl &other) : pattern_(other.pattern_){
    if (&other != this) {
      this->pattern_node_2_target_node_ = other.pattern_node_2_target_node_;
      this->in_idx_2_out_data_anchor_ = other.in_idx_2_out_data_anchor_;
      this->out_idx_2_out_data_anchor_ = other.out_idx_2_out_data_anchor_;
    }
  }

  bool HasPatternNodeMatched(const NodePtr &pattern_node) const {
    const auto iter = pattern_node_2_target_node_.find(pattern_node);
    return iter != pattern_node_2_target_node_.cend();
  }

  NodePtr GetTargetNode(const NodePtr &pattern_node) const {
    const auto iter = pattern_node_2_target_node_.find(pattern_node);
    if (iter != pattern_node_2_target_node_.cend()) {
      return iter->second;
    }
    return nullptr;
  }

  std::vector<NodePtr> GetTargetNodes() const {
    std::vector<NodePtr> all_target_nodes_except_io;
    for (const auto &p_2_t : pattern_node_2_target_node_) {
      if (OpTypeUtils::IsDataNode(p_2_t.first->GetTypePtr())) {
        continue;
      }
      all_target_nodes_except_io.emplace_back(p_2_t.second);
    }
    return all_target_nodes_except_io;
  }

  Status AppendNodeMatchPair(const TensorAnchorDesc &p_out_anchor, const TensorAnchorDesc &t_out_anchor) {
    const auto p_node = p_out_anchor.node;
    const auto t_node = t_out_anchor.node;
    pattern_node_2_target_node_[p_node] = t_node;
    if (OpTypeUtils::IsDataNode(p_node->GetTypePtr())) {
      int32_t data_index = 0;
      GE_ASSERT_TRUE(AttrUtils::GetInt(p_node->GetOpDesc(), ATTR_NAME_INDEX, data_index));
      GELOGD("[MATCH][NODE] %s(%s) as %d input of match ret.", t_node->GetNamePtr(), t_node->GetTypePtr(), data_index);
      in_idx_2_out_data_anchor_[data_index] = t_out_anchor;
    }
    return SUCCESS;
  }

  Status AppendPatternOutputMatchPair(const TensorAnchorDesc &p_out_anchor, const TensorAnchorDesc &t_out_anchor,
                                      int32_t pattern_output_idx) {
    out_idx_2_out_data_anchor_[pattern_output_idx] = t_out_anchor;
    return AppendNodeMatchPair(p_out_anchor, t_out_anchor);
  }

  std::map<int32_t, TensorAnchorDesc> GetInputIdx2TDataAnchor() const {
    return in_idx_2_out_data_anchor_;
  }

  std::map<int32_t, TensorAnchorDesc> GetOutputIdx2TDataAnchor() const {
    return out_idx_2_out_data_anchor_;
  }

  std::string ToString() const {
    std::stringstream ss;
    AscendString pattern_name;
    pattern_->GetPatternGraph().GetName(pattern_name);
    ss << "[PatternName:" << pattern_name.GetString() << "]";
    ss << "[MatchNodesPair]{";
    for (const auto &pnode_2_tnode : pattern_node_2_target_node_) {
      ss << "{" << pnode_2_tnode.first->GetTypePtr() << ":" << pnode_2_tnode.second->GetNamePtr() << "}";
    }
    ss << "}";
    return ss.str();
  }

 private:
  const Pattern *const pattern_;
  std::map<NodePtr, NodePtr> pattern_node_2_target_node_;
  std::map<int32_t, TensorAnchorDesc> in_idx_2_out_data_anchor_; // match ret的input边界
  std::map<int32_t, TensorAnchorDesc> out_idx_2_out_data_anchor_; // match ret的output边界
};

MatchResult::MatchResult(const Pattern *const pattern) {
  impl_ = MakeUnique<MatchResultImpl>(pattern);
}

bool MatchResult::HasPatternNodeMatched(const NodePtr &pattern_node) const {
  return (impl_ != nullptr) ? impl_->HasPatternNodeMatched(pattern_node) : false;
}

NodePtr MatchResult::GetTargetNode(const NodePtr &pattern_node) const {
  return (impl_ != nullptr) ? impl_->GetTargetNode(pattern_node) : nullptr;
}

std::vector<NodePtr> MatchResult::GetTargetNodes() const {
  std::vector<NodePtr> empty;
  return (impl_ != nullptr) ? impl_->GetTargetNodes() : empty;
}

Status MatchResult::AppendNodeMatchPair(const TensorAnchorDesc &pattern_node_out_tensor,
                                        const TensorAnchorDesc &target_node_out_tensor) {
  return (impl_ != nullptr) ? impl_->AppendNodeMatchPair(pattern_node_out_tensor, target_node_out_tensor) : FAILED;
}

Status MatchResult::AppendPatternOutputMatchPair(const TensorAnchorDesc &pattern_node_out_tensor,
                                                 const TensorAnchorDesc &target_node_out_tensor,
                                                 int32_t pattern_output_idx) {
  return (impl_ != nullptr) ? impl_->AppendPatternOutputMatchPair(pattern_node_out_tensor, target_node_out_tensor, pattern_output_idx) : FAILED;
}

std::map<int32_t, TensorAnchorDesc> MatchResult::GetInputIdx2TargetTensorAnchor() const {
  std::map<int32_t, TensorAnchorDesc> empty;
  return (impl_ != nullptr) ? impl_->GetInputIdx2TDataAnchor() : empty;
}

std::map<int32_t, TensorAnchorDesc> MatchResult::GetOutputIdx2TargetTensorAnchor() const {
  std::map<int32_t, TensorAnchorDesc> empty;
  return (impl_ != nullptr) ? impl_->GetOutputIdx2TDataAnchor() : empty;
}

std::string MatchResult::ToString() const {
  return (impl_ != nullptr) ? impl_->ToString() : "MatchResult is not valid because of it was not fully constructed.";
}

MatchResult::MatchResult(const MatchResult &other) {
  if (other.impl_ != nullptr) {
    impl_ = MakeUnique<MatchResultImpl>(*other.impl_);
  }
}

MatchResult &MatchResult::operator=(const MatchResult &other) {
  if (this != &other) {
    impl_ = (other.impl_ != nullptr) ? MakeUnique<MatchResultImpl>(*other.impl_) : nullptr;
  }
  return *this;
}

MatchResult::MatchResult(MatchResult &&other) noexcept : impl_(std::move(other.impl_)) {}

MatchResult &MatchResult::operator=(MatchResult &&other) noexcept {
  if (this != &other) {
    impl_ = std::move(other.impl_);
  }
  return *this;
}

MatchResult::~MatchResult() = default;
} // namespace fusion
} // namespace ge