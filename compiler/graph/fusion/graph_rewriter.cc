/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#include "ge/fusion/graph_rewriter.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_type_utils.h"
#include "graph/utils/node_adapter.h"
#include "graph/debug/ge_attr_define.h"
#include "register/graph_optimizer/fusion_common/graph_pass_util.h"
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "common/types.h"
#include <queue>

namespace ge {
namespace fusion {
namespace {
constexpr int32_t kDataOutAnchorIdx = 0U;

struct InnerSubgraphBoundary {
  Status Init(const SubgraphBoundary &subgraph_boundary) {
    GE_ASSERT_SUCCESS(ToInnerBoundary(subgraph_boundary));
    GE_ASSERT_SUCCESS(CollectNodesInSubgraph());
    return SUCCESS;
  };
  /**
   * 子图输入tensor producer的个数，若一个tensor是单输出多引用的，算一个输入
   * producer本身不属于子图边界内
   */
  [[nodiscard]] size_t GetInputNum() const {
    return inputs_producer_out_anchor_.size();
  }
  /**
   * 子图输出tensor个数
   * @return
   */
  [[nodiscard]] size_t GetOutputNum() const {
    return outputs_out_anchor_.size();
  }

  [[nodiscard]] const std::vector<NodePtr> &GetNodes() const {
    return nodes_;
  }

  [[nodiscard]] OutDataAnchorPtr GetInputProducerOutAnchor(size_t input_index) const {
    GE_ASSERT_TRUE(input_index < inputs_producer_out_anchor_.size());
    return inputs_producer_out_anchor_[input_index];
  }

  [[nodiscard]] OutDataAnchorPtr GetOutputOutAnchor(size_t output_index) const {
    GE_ASSERT_TRUE(output_index < outputs_out_anchor_.size());
    return outputs_out_anchor_[output_index];
  }

  [[nodiscard]] ComputeGraphPtr GetOwnerGraph() const {
    if (nodes_.empty()) {
      return nullptr;
    }
    return nodes_[0]->GetOwnerComputeGraph();
  }

 private:
  Status ToInnerBoundary(const SubgraphBoundary &boundary) {
    std::vector<SubgraphInput> subgraph_inputs;
    GE_ASSERT_SUCCESS(boundary.GetAllInputs(subgraph_inputs));
    std::set<NodePtr> subgraph_input_producer;
    for (const auto &subgraph_input : subgraph_inputs) {
      auto node_inputs = subgraph_input.GetAllInputs();
      GE_ASSERT_TRUE(!node_inputs.empty());

      OutDataAnchorPtr producer_out_anchor = nullptr;
      for (const auto &node_input : subgraph_input.GetAllInputs()) {
        auto in_data_anchor =
            NodeAdapter::GNode2Node(node_input.node)->GetInDataAnchor(static_cast<int32_t>(node_input.index));
        if (producer_out_anchor == nullptr) {
          producer_out_anchor = in_data_anchor->GetPeerOutAnchor();
          inputs_producer_out_anchor_.emplace_back(producer_out_anchor);
        }
        producer_2_inputs_in_anchor_[producer_out_anchor].emplace_back(in_data_anchor);
      }
    }

    std::vector<SubgraphOutput> subgraph_outputs;
    GE_ASSERT_SUCCESS(boundary.GetAllOutputs(subgraph_outputs));
    for (const auto &subgraph_output : subgraph_outputs) {
      NodeIo node_output;
      GE_ASSERT_SUCCESS(subgraph_output.GetOutput(node_output));
      auto out_node = NodeAdapter::GNode2Node(node_output.node);
      GE_ASSERT_NOTNULL(out_node);
      outputs_out_anchor_.emplace_back(out_node->GetOutDataAnchor(static_cast<int32_t>(node_output.index)));
    }
    return SUCCESS;
  }

  bool IsSubgraphBoundaryValid(const std::set<NodePtr> &nodes_set,
                               const std::set<NodePtr> &output_nodes_set) {
    ComputeGraphPtr owner_graph = nullptr;
    // check output data in same graph
    for (const auto &out_data_anchor : outputs_out_anchor_) {
      const auto output_node = out_data_anchor->GetOwnerNode();
      if (owner_graph == nullptr) {
        owner_graph = output_node->GetOwnerComputeGraph();
      } else {
        if (output_node->GetOwnerComputeGraph() != owner_graph) {
          GELOGE(FAILED, "Node [%s][%s] as output node of boundary, is not in same graph with others.",
                 output_node->GetNamePtr(), output_node->GetTypePtr());
          return false;
        }
      }
    }

    // check subgraph is self contained
    for (const auto &node : nodes_) {
      if (output_nodes_set.count(node) > 0) {
        continue;
      }
      for (const auto &out_node : node->GetOutDataNodes()) {
        if (nodes_set.count(out_node) == 0) {
          GELOGE(FAILED,
                 "Node [%s][%s] as output of Node [%s][%s] is not inside boundary, Boundary is not self contained.",
                 out_node->GetNamePtr(), out_node->GetTypePtr(), node->GetNamePtr(), node->GetTypePtr());
          return false;
        }
      }
    }
    return true;
  }

  Status CollectNodesInSubgraph() {
    std::set<NodePtr> subgraph_input_producer;
    for (const auto &out_anchor : inputs_producer_out_anchor_) {
      subgraph_input_producer.emplace(out_anchor->GetOwnerNode());
    }

    std::set<NodePtr> output_nodes;
    std::queue<NodePtr> node_queue;
    for (const auto &out_anchor : outputs_out_anchor_) {
      node_queue.emplace(out_anchor->GetOwnerNode());
      output_nodes.emplace(out_anchor->GetOwnerNode());
    }

    std::set<NodePtr> nodes_set;
    while(!node_queue.empty()) {
      auto cur_node = node_queue.front();
      node_queue.pop();

      if (nodes_set.emplace(cur_node).second) {
        GELOGD("Node [%s][%s][topo_id: %ld] is in subgraph boundary.", cur_node->GetNamePtr(), cur_node->GetTypePtr(),
               cur_node->GetOpDesc()->GetId());
        nodes_.emplace_back(cur_node);
      }

      for (const auto &in_node : cur_node->GetInDataNodes()) {
        if (subgraph_input_producer.count(in_node) > 0) {
          continue;
        }
        node_queue.emplace(in_node);
      }
    }
    GE_ASSERT_TRUE(IsSubgraphBoundaryValid(nodes_set, output_nodes));
    return SUCCESS;
  }
  std::vector<OutDataAnchorPtr> inputs_producer_out_anchor_;
  std::map<OutDataAnchorPtr, std::vector<InDataAnchorPtr>> producer_2_inputs_in_anchor_;
  std::vector<OutDataAnchorPtr> outputs_out_anchor_;
  std::vector<NodePtr> nodes_;
};

std::vector<OutDataAnchorPtr> GetAllOutDataAnchors(const ComputeGraphPtr &compute_graph) {
  std::vector<OutDataAnchorPtr> output_anchors;
  for (const auto &node : compute_graph->GetDirectNode()) {
    if (strcmp(node->GetTypePtr(), NETOUTPUT) != 0) {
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

std::vector<NodePtr> CollectNodes(const ComputeGraphPtr &replacement) {
  std::vector<NodePtr> all_nodes_except_io;
  for (const auto &node : replacement->GetDirectNode()) {
    if (OpTypeUtils::IsDataNode(node->GetTypePtr()) || (strcmp(node->GetTypePtr(), NETOUTPUT) == 0)) {
      continue;
    }
    all_nodes_except_io.emplace_back(node);
  }
  return all_nodes_except_io;
}

Status CollectIO(const ComputeGraphPtr &replacement, std::map<int32_t, NodePtr> &index_2_data_node,
                 std::map<int32_t, OutDataAnchorPtr> &idx_2_out_anchor) {
  for (const auto &node : replacement->GetDirectNode()) {
    if (OpTypeUtils::IsDataNode(node->GetTypePtr())) {
      int32_t index = 0;
      AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_INDEX, index);
      GE_ASSERT_TRUE(index >= 0);
      index_2_data_node[index] = node;
    } else if (strcmp(node->GetTypePtr(), NETOUTPUT) == 0) {
      for(const auto in_anchor :node->GetAllInDataAnchorsPtr()) {
        if (in_anchor == nullptr) {
          continue;
        }
        idx_2_out_anchor[in_anchor->GetIdx()] = in_anchor->GetPeerOutAnchor();
      }
    }
  }
  return SUCCESS;
}

Status RecordOriginOpName(const std::vector<NodePtr> &nodes_before_fusion, const std::vector<NodePtr> &replacement_nodes) {
  for (const auto &node : replacement_nodes) {
    fe::GraphPassUtil::RecordOriginalNames(nodes_before_fusion, node);
  }
  return SUCCESS;
}

Status InheritedOriginAttrAndOpName(const InnerSubgraphBoundary &subgraph, const std::vector<NodePtr> &replacement_nodes) {
  const auto &nodes_before_fusion = subgraph.GetNodes();
  RecordOriginOpName(nodes_before_fusion, replacement_nodes);

  // todo need to replace with attr register mechanism
  fe::GraphPassUtil::InheritAttrFromOriNodes(nodes_before_fusion, replacement_nodes);

  auto tmp_opdesc = MakeShared<OpDesc>();
  GE_ASSERT_NOTNULL(tmp_opdesc);
  auto target_graph = subgraph.GetOwnerGraph();
  auto tmp_nodes = target_graph->FuseNodeKeepTopo(nodes_before_fusion, {tmp_opdesc});
  GE_ASSERT_TRUE(tmp_nodes.size() == 1U);

  const auto all_attrs = tmp_opdesc->GetAllAttrs();
  for (const auto &node : replacement_nodes) {
    for (const auto &attr : all_attrs) {
      GE_ASSERT_SUCCESS(node->GetOpDesc()->TrySetAttr(attr.first, attr.second));
    }
  }
  GE_ASSERT_SUCCESS(target_graph->RemoveNode(tmp_nodes[0]));
  return SUCCESS;
}

Status MakeSureReplacementNodeNameUnique(const ComputeGraphPtr &replacement) {
  thread_local int64_t new_node_count = 0;
  for (const auto &node : replacement->GetDirectNode()) {
    if (OpTypeUtils::IsDataNode(node->GetTypePtr()) || (strcmp(node->GetTypePtr(), NETOUTPUT) == 0)) {
      continue;
    }
    auto name = node->GetName();
    node->GetOpDesc()->SetName(name + to_string(new_node_count++));
  }
  return SUCCESS;
}

bool IsReplacementValid(const ComputeGraphPtr &replace_compute_graph, const SubgraphBoundary &boundary,
                        std::stringstream &invalid_reason) {
  size_t replace_input_size = 0U;
  for (const auto &node : replace_compute_graph->GetDirectNode()) {
    if (OpTypeUtils::IsDataNode(node->GetTypePtr())) {
      replace_input_size++;
    }
  }
  std::vector<SubgraphInput> all_inputs_of_subgraph;
  GE_ASSERT_SUCCESS(boundary.GetAllInputs(all_inputs_of_subgraph));
  if (replace_input_size != all_inputs_of_subgraph.size()) {
    invalid_reason << "Replacement input size: " << replace_input_size
                   << " not equal with Boundary input size: " << all_inputs_of_subgraph.size();
    return false;
  }

  std::vector<SubgraphOutput> all_outputs_of_subgraph;
  GE_ASSERT_SUCCESS(boundary.GetAllOutputs(all_outputs_of_subgraph));
  auto output_anchors = GetAllOutDataAnchors(replace_compute_graph);
  if (output_anchors.size() != all_outputs_of_subgraph.size()) {
    invalid_reason << "Replacement output size: " << output_anchors.size()
                   << " not equal with Boundary output size: " << all_outputs_of_subgraph.size();
    return false;
  }

  if (replace_compute_graph->TopologicalSorting() != SUCCESS) {
    invalid_reason << "Failed to topo sorting, There may exist cycle on replacement graph.";
    return false;
  }
  return true;
};

Status PruneUnusedNodes(const ComputeGraphPtr &target_graph, const std::vector<NodePtr> &subgraph_nodes) {
  Status remove_status = SUCCESS;
  std::unordered_set<NodePtr> removed_nodes;
  while (remove_status != NOT_CHANGED) {
    remove_status = NOT_CHANGED;
    for (const auto &node : subgraph_nodes) {
      if (node->GetOutDataNodesSize() == 0U && removed_nodes.insert(node).second) {
        GE_ASSERT_SUCCESS(GraphUtils::IsolateNode(node, {}));
        GE_ASSERT_SUCCESS(GraphUtils::RemoveNodeWithoutRelink(target_graph, node));
        GELOGI("[REPLACE]Remove node [%s][%s] from graph [%s] success", node->GetNamePtr(), node->GetTypePtr(), target_graph->GetName().c_str());
        remove_status = SUCCESS;
      }
    }
  }
  return SUCCESS;
}

Status ReplaceSubgraph(const ComputeGraphPtr &target_graph, const InnerSubgraphBoundary &subgraph,
                       const ComputeGraphPtr &replacement) {
  std::string unsupport_fuse_reason;
  // todo check subgraph is valid
  GE_ASSERT_TRUE(target_graph->IsSupportFuse(subgraph.GetNodes(), unsupport_fuse_reason),
                 unsupport_fuse_reason.c_str());

  std::vector<NodePtr> r_nodes_except_io = CollectNodes(replacement);
  GE_ASSERT_SUCCESS(InheritedOriginAttrAndOpName(subgraph, r_nodes_except_io));
  GE_ASSERT_SUCCESS(MakeSureReplacementNodeNameUnique(replacement));

  std::map<int32_t, NodePtr> r_index_2_data_node;
  std::map<int32_t, OutDataAnchorPtr> r_index_2_output_data_anchor;
  GE_ASSERT_SUCCESS(CollectIO(replacement, r_index_2_data_node, r_index_2_output_data_anchor));

  const auto &subgraph_nodes = subgraph.GetNodes();
  GE_ASSERT_SUCCESS(GraphUtils::MoveNodesToGraphAfterTargetNode(
      target_graph, subgraph_nodes.front(), replacement));

  // todo cycle search on replacement
  GE_ASSERT_TRUE(r_index_2_data_node.size() == subgraph.GetInputNum());
  for (const auto &idx_2_data : r_index_2_data_node) {
    const auto input_index = idx_2_data.first;
    const auto data_node = idx_2_data.second;

    const auto &m_out_data_anchor = subgraph.GetInputProducerOutAnchor(input_index);
    GE_ASSERT_NOTNULL(m_out_data_anchor);
    const auto match_node = m_out_data_anchor->GetOwnerNode();
    std::vector<int32_t> match_node_output_map(match_node->GetAllOutDataAnchorsSize(), -1);
    match_node_output_map[m_out_data_anchor->GetIdx()] = kDataOutAnchorIdx;
    if (GraphUtils::ReplaceNodeDataAnchors(match_node, data_node, {}, match_node_output_map) != SUCCESS) {
      return FAILED;
    }
  }
  // replacement outputs re connection
  GE_ASSERT_TRUE(r_index_2_output_data_anchor.size() == subgraph.GetOutputNum());
  for (const auto &idx_2_out_anchor : r_index_2_output_data_anchor) {
    const auto output_index = idx_2_out_anchor.first;
    const auto r_output_data_anchor = idx_2_out_anchor.second;
    const auto m_output_data_anchor = subgraph.GetOutputOutAnchor(output_index);
    std::vector<int32_t> r_node_output_map(r_output_data_anchor->GetOwnerNode()->GetAllOutDataAnchorsSize(), -1);
    r_node_output_map[r_output_data_anchor->GetIdx()] = m_output_data_anchor->GetIdx();
    if (GraphUtils::ReplaceNodeDataAnchors(r_output_data_anchor->GetOwnerNode(), m_output_data_anchor->GetOwnerNode(),
                                           {}, r_node_output_map) != SUCCESS) {
      return FAILED;
    }
  }

  // mv all ctrl from match to replacement io boundary, after that still need cycle search?
  GE_ASSERT_SUCCESS(GraphUtils::InheritExecutionOrder(r_nodes_except_io, subgraph_nodes, target_graph));
  // isolate and remove node in match
  GE_ASSERT_SUCCESS(PruneUnusedNodes(target_graph, subgraph_nodes));
  return SUCCESS;
};
} // namespace

Status SubgraphRewriter::Replace(const SubgraphBoundary &subgraph, const Graph &replacement) {
  InnerSubgraphBoundary inner_boundary;
  GE_ASSERT_SUCCESS(inner_boundary.Init(subgraph));

  const auto replacement_compute_graph = GraphUtilsEx::GetComputeGraph(replacement);
  GE_ASSERT_NOTNULL(replacement_compute_graph);
  std::stringstream invalid_reason;
  if (!IsReplacementValid(replacement_compute_graph, subgraph, invalid_reason)) {
    GELOGE(FAILED, "[REPLACE][INVALID] replacement[%s], Reason: %s", replacement_compute_graph->GetName().c_str(),
           invalid_reason.str().c_str());
    return FAILED;
  }

  // copy replacement
  ComputeGraphPtr replacement_backup = MakeShared<ComputeGraph>("replacment");
  GE_ASSERT_NOTNULL(replacement_backup);
  GE_ASSERT_SUCCESS(GraphUtils::CopyComputeGraph(replacement_compute_graph, replacement_backup));

  return ReplaceSubgraph(inner_boundary.GetOwnerGraph(), inner_boundary, replacement_backup);
}

Status SubgraphRewriter::Replace(const SubgraphBoundary &subgraph, Graph &&replacement) {
  return Replace(subgraph, replacement);
}
} // namespace fusion
}  // namespace ge
