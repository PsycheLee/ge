// /* Copyright (c) 2025 Huawei Technologies Co., Ltd.
// * This file is a part of the CANN Open Software.
// * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
// * Please refer to the License for details. You may not use this file except in compliance with the License.
// * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// * See LICENSE in the root of the software repository for the full text of the License.
// * ===================================================================================================================*

#include <stack>
#include <queue>
#include "pattern_matcher.h"
#include "graph/compute_graph.h"
#include "graph/utils/graph_utils_ex.h"
#include "common/checker.h"
#include "node_matcher.h"
#include "base/common/plugin/ge_util.h"

namespace ge {
namespace fusion {
using OpType2Nodes = std::unordered_map<std::string, std::vector<Node *>>;
using PDataAnchor2TDataAnchor = std::pair<OutDataAnchorPtr, OutDataAnchorPtr>;
namespace {
bool IsGraphData(const NodePtr &node) {
  return strcmp(node->GetTypePtr(), DATA) == 0;
}

bool IsGraphNetOutput(const NodePtr &node) {
  return strcmp(node->GetTypePtr(), NETOUTPUT) == 0;
}

std::vector<OutDataAnchorPtr> GetAllOutDataAnchors(const ComputeGraphPtr &compute_graph) {
  std::vector<OutDataAnchorPtr> output_anchors;
  for (const auto &node : compute_graph->GetDirectNode()) {
    if (!IsGraphNetOutput(node)) {
      continue;
    }
    for (const auto &in_data_anchor : node->GetAllInDataAnchorsPtr()) {
      if (in_data_anchor == nullptr) {
        continue;
      }
      output_anchors.emplace_back(in_data_anchor->GetPeerOutAnchor());
    }
  }
  return output_anchors;
}

void CollectDirectOpTypeToNodes(const ge::ComputeGraphPtr &compute_graph, OpType2Nodes &optype_2_nodes) {
  for (const auto node : compute_graph->GetDirectNodePtr()) {
    optype_2_nodes[node->GetTypePtr()].emplace_back(node);
  }
}

std::vector<NodePtr> MatchOutNodes(const ge::ComputeGraphPtr &t_graph, const NodePtr &p_output_node) {
  OpType2Nodes t_optype_2_nodes;
  CollectDirectOpTypeToNodes(t_graph, t_optype_2_nodes);

  GE_ASSERT_NOTNULL(p_output_node);
  // todo add fuzzy node type
  auto op_type = p_output_node->GetTypePtr();
  auto iter = t_optype_2_nodes.find(op_type);
  if (iter == t_optype_2_nodes.cend()) {
    return {};
  }
  std::vector<NodePtr> out_nodes;
  for (const auto &node : iter->second) {
    if (IsNodeMatchWith(p_output_node, node->shared_from_this())) {
      out_nodes.emplace_back(node->shared_from_this());
    }
  }
  return out_nodes;
}

std::map<size_t, std::vector<NodePtr>> MatchedAllOutputNodes(
    const ComputeGraphPtr &t_graph, const std::vector<OutDataAnchorPtr> &p_idx_2_out_anchors) {
  std::map<size_t, std::vector<NodePtr>> t_idx_2_out_nodes;
  for (size_t i = 0U; i < p_idx_2_out_anchors.size(); ++i) {
    auto idx_of_output = i;
    auto &p_out_data_anchor = p_idx_2_out_anchors[i];
    auto p_out_node = p_out_data_anchor->GetOwnerNode();
    const auto t_nodes = MatchOutNodes(t_graph, p_out_node); // 可以挪到matchbranch里面做
    t_idx_2_out_nodes[idx_of_output] = t_nodes;
  }
  return t_idx_2_out_nodes;
}

/*
 * 若返回false表示其输入node不匹配
 */
bool ElectQualifiedInputsCandidate(const NodePtr &p_node, const NodePtr &t_node,
                                   std::queue<PDataAnchor2TDataAnchor> &anchor_pairs_queue) {
  const auto p_input_nodes_2_out_anchor = p_node->GetInDataNodesAndAnchors();
  const auto t_input_nodes_2_out_anchor = t_node->GetInDataNodesAndAnchors();
  // todo need check in data sequence is fine
  // todo data may match more than one node
  if (p_input_nodes_2_out_anchor.size() != t_input_nodes_2_out_anchor.size()) {
    GELOGD("[MATCH][SKIP]p node [%s] input nodes size[%zu], t node [%s] input nodes size[%zu]", p_node->GetTypePtr(),
           p_node->GetInDataNodesSize(), t_node->GetNamePtr(), t_node->GetInDataNodesSize());
    return false;
  }
  for (size_t i = 0U; i < p_input_nodes_2_out_anchor.size(); ++i) {
    const auto p_peer_in_out_anchor = p_input_nodes_2_out_anchor.at(i).second;
    const auto t_peer_in_out_anchor = t_input_nodes_2_out_anchor.at(i).second;
    if (!IsGraphData(p_peer_in_out_anchor->GetOwnerNode())) {
      if (p_peer_in_out_anchor->GetIdx() != t_peer_in_out_anchor->GetIdx()) {
        return false;
      }
    }
    anchor_pairs_queue.emplace(p_peer_in_out_anchor, t_peer_in_out_anchor);
  }
  return true;
}

bool MatchBranchByOutTensor(const NodePtr &t_out_node, const OutDataAnchorPtr &p_out_anchor, int32_t output_idx,
                            MatchResult &match_ret) {
  auto p_out_node = p_out_anchor->GetOwnerNode();
  if(!IsNodeMatchWith(p_out_node, t_out_node)) {
    return false;
  }
  // 本函数为回溯算法中的一次尝试，因此需要将match_ret备份
  MatchResult tmp_match = match_ret;
  // 这里使用p out anchor 的index来做索引
  auto t_out_anchor = t_out_node->GetOutDataAnchor(p_out_anchor->GetIdx());
  if (t_out_anchor == nullptr) {
    return false;
  }
  GE_ASSERT_SUCCESS(tmp_match.AppendPatternOutputMatchPair({p_out_anchor->GetOwnerNode(), p_out_anchor->GetIdx()},
                                                           {t_out_anchor->GetOwnerNode(), t_out_anchor->GetIdx()},
                                                           output_idx));
  std::queue<PDataAnchor2TDataAnchor> node_pairs_queue;
  node_pairs_queue.emplace(p_out_anchor, t_out_anchor);
  while (!node_pairs_queue.empty()) {
    const auto &p_anchor_2_t_anchor = node_pairs_queue.front();
    node_pairs_queue.pop();
    const auto p_node = p_anchor_2_t_anchor.first->GetOwnerNode();
    const auto t_node = p_anchor_2_t_anchor.second->GetOwnerNode();
    // 若pnode已被匹配过，说明pnode为图中汇点，若与当前匹配不一致，说明本次逆序匹配的match与之前的output tensor的逆序匹配match不是同一个
    if (tmp_match.HasPatternNodeMatched(p_node) && (tmp_match.GetTargetNode(p_node) != t_node)) {
      return false;
    }

    if(!IsNodeMatchWith(p_node, t_node)) {
      return false;
    }
    const TensorAnchorDesc pnode_out_tensor_anchor = {p_anchor_2_t_anchor.first->GetOwnerNode(),
                                                      p_anchor_2_t_anchor.first->GetIdx()};
    const TensorAnchorDesc tnode_out_tensor_anchor = {p_anchor_2_t_anchor.second->GetOwnerNode(),
                                                      p_anchor_2_t_anchor.second->GetIdx()};
    GE_ASSERT_SUCCESS(tmp_match.AppendNodeMatchPair(pnode_out_tensor_anchor, tnode_out_tensor_anchor));

    if (IsGraphData(p_node)) {
      continue;
    }
    if (!ElectQualifiedInputsCandidate(p_node, t_node, node_pairs_queue)) {
      return false;
    }
  }
  match_ret = tmp_match;
  return true;
}
} // namespace

class PatternMatcherImpl {
 public:
  PatternMatcherImpl() = delete;
  explicit PatternMatcherImpl(std::unique_ptr<Pattern> pattern) : pattern_(std::move(pattern)) {}

  std::vector<MatchResult> MatchByPattern(const ComputeGraphPtr &target_graph) const {
    auto pattern_graph = pattern_->GetPatternGraph();
    auto pattern_compute_graph = GraphUtilsEx::GetComputeGraph(pattern_graph);
    // todo pattern validation

    auto p_idx_2_outputs = GetAllOutDataAnchors(pattern_compute_graph);
    auto t_idx_2_out_nodes = MatchedAllOutputNodes(target_graph, p_idx_2_outputs);
    if (t_idx_2_out_nodes.size() != p_idx_2_outputs.size()) {
      return {};
    }

    std::vector<MatchResult> match_results;
    std::vector<size_t> candidate_idxs(p_idx_2_outputs.size(), 0);  // 每个图输出对应候选者的索引，下标为图输出索引
    std::stack<std::pair<int32_t, NodePtr>> candidates;
    const size_t p_output_count = p_idx_2_outputs.size();
    // 遍历pattern中输出0匹配的t_out_node, 输出0作为pattern的锚点
    for (const auto &t_out_node_0 : t_idx_2_out_nodes[0]) {
      GELOGD("[MATCH]Start match output [0] [%s][%s]", t_out_node_0->GetNamePtr(), t_out_node_0->GetTypePtr());
      MatchResult match(pattern_.get());
      candidates.emplace(0, t_out_node_0);
      while (!candidates.empty()) {
        const auto &idx_2_t_node = candidates.top();
        const auto curr_out_idx = idx_2_t_node.first; // 当前pattern图的图输出id
        if (MatchBranchByOutTensor(idx_2_t_node.second, p_idx_2_outputs[curr_out_idx], curr_out_idx, match)) {
          if (static_cast<size_t>(curr_out_idx + 1) < p_output_count) {
            // has next output anchor
            const int32_t next_out_idx = curr_out_idx + 1;
            const auto current_candidate_idx = candidate_idxs[next_out_idx];
            candidates.emplace(next_out_idx, t_idx_2_out_nodes[next_out_idx][current_candidate_idx]);
          } else {
            // found match 清空stack 进入下一个图实例匹配
            // 校验stack里node个数符合pattern中输出个数
            GE_ASSERT_TRUE(candidates.size() == p_output_count);
            match_results.emplace_back(match);
            GELOGD("[MATCH][FOUND] %s", match.ToString().c_str());
            while (!candidates.empty()) { //本次pattern匹配成功，清栈，进入下一个图实例匹配
              candidates.pop();
            }
          }
        } else {
          candidates.pop();  // 当前图输出的branch候选者出栈，下一个branch候选者入栈
          candidate_idxs[curr_out_idx]++;
          const auto current_candidate_idx = candidate_idxs[curr_out_idx];
          // no next branch candidate
          if (current_candidate_idx >= t_idx_2_out_nodes[curr_out_idx].size()) {
            // todo 当前的branch实例，所有候选者都匹配结束，此时要结束匹配吗？剪枝
            // clear all
            while (!candidates.empty()) {
              candidates.pop();
            }
          } else {
            // has next branch candidate
            if (curr_out_idx > 0) { // 非首个branch，推下一个branch candidate到栈中
              candidates.emplace(curr_out_idx, t_idx_2_out_nodes[curr_out_idx][current_candidate_idx]);
            }
          }
        }
      }
    }
    return match_results;
  }

 private:
  std::unique_ptr<Pattern> pattern_;
};

PatternMatcher::PatternMatcher(std::unique_ptr<Pattern> pattern) {
  impl_ = MakeUnique<PatternMatcherImpl>(std::move(pattern));
}

PatternMatcher::~PatternMatcher() = default;

std::vector<MatchResult> PatternMatcher::MatchAll(const GraphPtr &target_graph) const {
  if (impl_ != nullptr) {
    GE_ASSERT_NOTNULL(target_graph, "Target graph should be not null");
    return impl_->MatchByPattern(GraphUtilsEx::GetComputeGraph(*target_graph));
  }
  return {};
}
}  // namespace fusion
} // namespace ge