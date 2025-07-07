/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/parallel_pipeline_partitioner.h"
#include <queue>
#include "common/checker.h"
#include "common/debug/log.h"
#include "common/plugin/ge_util.h"
#include "graph/utils/graph_utils.h"
#include "graph/partition/partition_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_type_utils.h"
namespace ge {
namespace {
const char_t *const kDefaultPipelineStageName = "default_stage_name";
const char_t *const kParallelPipelineName = "ParallelPipeline";
}
bool ParallelPipelinePartitioner::IsPartitionNeeded() const {
  auto check_attr = [](const OpDescPtr &op_desc) { return op_desc->HasAttr(ATTR_NAME_PIPELINE_STAGE); };
  for (const auto &node : root_graph_->GetDirectNode()) {
    const auto &op_desc = node->GetOpDesc();
    if (check_attr(op_desc)) {
      GELOGD("[%s] has %s attr", node->GetName().c_str(), ATTR_NAME_PIPELINE_STAGE.c_str());
      return true;
    }
  }
  return false;
}

graphStatus ParallelPipelinePartitioner::PreProcessGraph() {
  // check node attribute, if node do not have any stage attribute, not change
  if (!IsPartitionNeeded()) {
    GELOGI("Do not need parallel pipeline partition of graph:%s.", root_graph_->GetName().c_str());
    GE_ASSERT_TRUE(AttrUtils::SetBool(*root_graph_, ATTR_NAME_PARALLEL_SHARDED, false),
                   "[Set][Attr] parallel partitioned flag on root graph:%s failed.", root_graph_->GetName().c_str());
    return NOT_CHANGED;
  }
  GE_ASSERT_TRUE(AttrUtils::SetBool(*root_graph_, ATTR_NAME_PARALLEL_SHARDED, true),
                 "[Set][Attr] parallel partitioned flag on root graph:%s failed.", root_graph_->GetName().c_str());
  if (!is_auto_mode_) {
    GE_ASSERT_GRAPH_SUCCESS(PrepareForInputNodes(), "[Call][PrepareForInputNodes] failed, graph_name: %s.",
                            root_graph_->GetName().c_str());
    GE_ASSERT_GRAPH_SUCCESS(PrepareForUnMarkedNodes(), "[Call][PrepareForUnMarkedNodes] failed, graph_name: %s.",
                            root_graph_->GetName().c_str());
    GE_ASSERT_GRAPH_SUCCESS(PrepareForOutputNodes(), "[Call][PrepareForOutputNodes] failed, graph_name: %s.",
                            root_graph_->GetName().c_str());
  }
  GE_ASSERT_GRAPH_SUCCESS(PartitionUtils::CheckWritableVarNode(root_graph_),
                          "[Call][CheckWritableVarNode] failed, graph_name: %s.", root_graph_->GetName().c_str());
  GE_ASSERT_GRAPH_SUCCESS(PartitionUtils::CheckDtResourceNodes(root_graph_),
                          "[Call][CheckDtResourceNodes] failed, graph_name: %s.", root_graph_->GetName().c_str());
  GE_ASSERT_GRAPH_SUCCESS(MergeAllSingleStageNodes(), "[Call][MergeAllSingleStageNodes] failed, graph_name: %s.",
                          root_graph_->GetName().c_str());
  GE_ASSERT_GRAPH_SUCCESS(DuplicateNodesAndDataEdge(), "[Call][DuplicateNodesAndDataEdge] failed, graph_name: %s.",
                          root_graph_->GetName().c_str());
  GE_ASSERT_GRAPH_SUCCESS(root_graph_->TopologicalSorting(), "[Call][TopologicalSorting] failed, graph:%s.",
                          root_graph_->GetName().c_str());
  return GRAPH_SUCCESS;
}

graphStatus ParallelPipelinePartitioner::PostProcessGraph() {
  GE_ASSERT_GRAPH_SUCCESS(strategy_parser_.ParseGraphParallelStrategy(),
                          "[Call][ParseGraphParallelStrategy] failed, graph %s.", root_graph_->GetName().c_str());
  for (const auto &node : root_graph_->GetDirectNode()) {
    if (node->GetType() == PARTITIONEDCALL) {
      const auto &subgraph_name = node->GetOpDesc()->GetSubgraphInstanceName(0U);
      const auto &subgraph = root_graph_->GetSubgraph(subgraph_name);
      GE_ASSERT_NOTNULL(root_graph_->GetSubgraph(subgraph_name),
                        "[Get][Subgraph] failed, node[%s] subgraph[%s]", node->GetName().c_str(),
                        subgraph_name.c_str());
      GE_ASSERT_GRAPH_SUCCESS(ComplementStageNameToSubgraph(subgraph),
                              "[Call][ComplementStageNameToSubgraph] failed, graph[%s]", subgraph->GetName().c_str());
      GE_ASSERT_GRAPH_SUCCESS(SetLogicDevToSubgraph(subgraph), "[Call][SetLogicDevToSubgraph] failed, graph[%s].",
                              subgraph->GetName().c_str());
      GE_ASSERT_GRAPH_SUCCESS(PartitionUtils::SetSubgraphGraphId(root_graph_, subgraph),
                              "[Call][SetSubgraphGraphId] failed, graph[%s].",
                              subgraph->GetName().c_str());
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus ParallelPipelinePartitioner::PrepareForInputNodes() const {
  for (const auto &node : root_graph_->GetDirectNode()) {
    std::set<std::string> stage_set;
    if (PartitionUtils::IsDataLike(node) && node->GetInAllNodes().empty()) {
      std::vector<std::string> node_stages;
      (void)AttrUtils::GetListStr(node->GetOpDesc(), ATTR_NAME_PIPELINE_STAGE, node_stages);
      if (!node_stages.empty()) {
        GELOGD("Got input node %s, type %s, stages size %zu", node->GetName().c_str(), node->GetType().c_str(),
               node_stages.size());
        continue;
      }
      GELOGD("Loop node %s output size %zu.", node->GetName().c_str(), node->GetAllOutAnchors().size());
      // merge input to stages of all out node(if out node has no stages, no report error)
      for (const auto &out : node->GetAllOutAnchors()) {
        for (const auto in : out->GetPeerAnchorsPtr()) {
          const auto &in_node = in->GetOwnerNode();
          std::vector<std::string> stage_names;
          GELOGD("Get node %s attr %s, stage_names size %zu", in_node->GetName().c_str(),
                 ATTR_NAME_PIPELINE_STAGE.c_str(), stage_names.size());
          (void)AttrUtils::GetListStr(in_node->GetOpDesc(), ATTR_NAME_PIPELINE_STAGE, stage_names);
          for (const auto &stage : stage_names) {
            GELOGD("Set stage %s to node %s", stage.c_str(), node->GetName().c_str());
            stage_set.insert(stage);
          }
        }
      }
      std::vector<std::string> input_node_stages;
      std::string stage_set_names;
      input_node_stages.reserve(stage_set.size());
      for (const auto &stage : stage_set) {
        input_node_stages.emplace_back(stage);
        if (!stage_set_names.empty()) {
          stage_set_names += ",";
        }
        stage_set_names += stage;
      }
      GELOGD("Set attr %s(%s) to node %s.", ATTR_NAME_PIPELINE_STAGE.c_str(), stage_set_names.c_str(),
             node->GetName().c_str());
      GE_ASSERT_TRUE(AttrUtils::SetListStr(node->GetOpDesc(), ATTR_NAME_PIPELINE_STAGE, input_node_stages),
                     "[Set][ListAttr] stage names(size %zu) on node: %s failed.", input_node_stages.size(),
                     node->GetName().c_str());
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus ParallelPipelinePartitioner::PrepareForOutputNodes() const {
  for (const auto &node : root_graph_->GetDirectNode()) {
    std::set<std::string> stage_set;
    if ((node->GetType() == FRAMEWORK_OP_TYPE) && node->GetOutAllNodes().empty()) {
      std::vector<std::string> node_stages;
      (void)AttrUtils::GetListStr(node->GetOpDesc(), ATTR_NAME_PIPELINE_STAGE, node_stages);
      if (!node_stages.empty()) {
        GELOGD("Got output node %s, type %s, stages size %zu", node->GetName().c_str(), node->GetType().c_str(),
               node_stages.size());
        continue;
      }
      // merge output to stages of all in node(if out node has no stages, no report error)
      for (const auto &in : node->GetAllInAnchors()) {
        for (const auto out : in->GetPeerAnchorsPtr()) {
          const auto &out_node = out->GetOwnerNode();
          std::vector<std::string> stage_names;
          GE_ASSERT_GRAPH_SUCCESS(PartitionUtils::GetStageNames(out_node, stage_names),
                                  "[Call][GetStageNames] failed, out %s", out_node->GetName().c_str());
          for (const auto &stage : stage_names) {
            stage_set.insert(stage);
          }
        }
      }
      GELOGD("Set attr %s(%s) to node %s.", ATTR_NAME_PIPELINE_STAGE.c_str(), (stage_set.begin())->c_str(),
             node->GetName().c_str());
      GE_ASSERT_TRUE(AttrUtils::SetListStr(node->GetOpDesc(), ATTR_NAME_PIPELINE_STAGE, {*stage_set.begin()}),
                     "[Set][ListStr] stage names(%s) on node: %s failed.", (*stage_set.begin()).c_str(),
                     node->GetName().c_str());
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus ParallelPipelinePartitioner::PrepareForUnMarkedNodes() const {
  for (const auto &node : root_graph_->GetDirectNode()) {
    if (PartitionUtils::IsOutNode(node)) {
      continue;
    }
    std::vector<std::string> node_stages;
    (void)AttrUtils::GetListStr(node->GetOpDesc(), ATTR_NAME_PIPELINE_STAGE, node_stages);
    if (!node_stages.empty()) {
      GELOGD("Got in node %s, type %s, stages size %zu", node->GetName().c_str(), node->GetType().c_str(),
             node_stages.size());
      continue;
    }
    std::vector<std::string> stage_name_to_set;
    // check if node input stages are same, if not same, report error
    for (const auto &in : node->GetAllInAnchors()) {
      for (const auto out : in->GetPeerAnchorsPtr()) {
        const auto &out_node = out->GetOwnerNode();
        std::vector<std::string> stage_names;
        GE_ASSERT_GRAPH_SUCCESS(PartitionUtils::GetStageNames(out_node, stage_names),
                                "[Call][GetStageNames] failed, out %s", out_node->GetName().c_str());
        GE_ASSERT_TRUE(
            stage_name_to_set.empty() || (stage_name_to_set == stage_names),
            "[Check][StageName] of node[%s] failed, pre_stage size[%zu] and stage name size[%zu] is not same.",
            node->GetName().c_str(), stage_name_to_set.size(), stage_names.size());
        stage_name_to_set = stage_names;
      }
    }
    std::string stage_set_names;
    for (const auto &stage : stage_name_to_set) {
      if (!stage_set_names.empty()) {
        stage_set_names += ",";
      }
      stage_set_names += stage;
    }
    GELOGD("Set attr %s(%s) to node %s.", ATTR_NAME_PIPELINE_STAGE.c_str(), stage_set_names.c_str(),
           node->GetName().c_str());
    GE_ASSERT_TRUE(AttrUtils::SetListStr(node->GetOpDesc(), ATTR_NAME_PIPELINE_STAGE, stage_name_to_set),
                   "[Set][Attr] stage names(size %zu) on node: %s failed.", stage_name_to_set.size(),
                   node->GetName().c_str());
  }
  return GRAPH_SUCCESS;
}

graphStatus ParallelPipelinePartitioner::MergeAllSingleStageNodes() {
  for (const auto &data : root_graph_->GetDirectNode()) {
    if (OpTypeUtils::IsDataNode(data->GetType())) {
      std::queue<NodePtr> nodes;
      for (const auto &out : data->GetAllOutAnchors()) {
        const auto &out_node = out->GetOwnerNode();
        nodes.emplace(out_node);
        nodes_from_data_.insert(out_node);
      }
      while (!nodes.empty()) {
        const auto &node = nodes.front();
        nodes.pop();
        for (const auto &out : node->GetAllOutAnchors()) {
          for (const auto &peer_anchor : out->GetPeerAnchorsPtr()) {
            GE_ASSERT_NOTNULL(peer_anchor, "[Check][PeerAnchor] failed, node %s", node->GetName().c_str());
            const auto &peer_node = peer_anchor->GetOwnerNode();
            nodes.emplace(peer_node);
            nodes_from_data_.insert(peer_node);
          }
        }
      }
    }
  }
  return GRAPH_SUCCESS;
}

/*************************************************************************
 * Const1      Const2         Const1  Const2      Const1(clone)    Const2(clone)
      |         |              |         |           |              |
      |         |              |         |           |              |
      __      __               __________             --------------
          |           ---->        |         +              |
        Add1                     Add1                   Add1(clone)
        /  \                     /                           \
       /    \                   /                             \
      Conv1 Conv2             Conv1                          Conv2
*************************************************************************/
graphStatus ParallelPipelinePartitioner::DuplicateNodesAndDataEdge() {
  std::map<NodePtr, std::vector<NodePtr>> node_2_clone_nodes;
  // multi stages need duplicate nodes
  for (const auto &node : root_graph_->GetDirectNode()) {
    if (PartitionUtils::IsOutNode(node)) {
      continue; // out node(such as netoutput) no need duplicate
    }
    std::vector<std::string> stage_names = {kDefaultPipelineStageName};
    auto op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc, "[Get][OpDesc] OpDesc is nullptr");
    GE_ASSERT_TRUE(AttrUtils::GetListStr(op_desc, ATTR_NAME_PIPELINE_STAGE, stage_names),
                   "[Get][Attr] stage names on node: %s failed.", node->GetName().c_str());
    // all node will be mark stage, if without stage names, return error
    GE_ASSERT_TRUE(!stage_names.empty(), "[Get][Attr] empty stage_names on node: %s.", node->GetName().c_str());
    // check if node can be duplicated
    const auto can_be_reverse_to_data = nodes_from_data_.find(node) != nodes_from_data_.end();
    GE_ASSERT_TRUE((!can_be_reverse_to_data) || (stage_names.size() == kUniqueStageNameNum),
        "[Check][Valid] node %s can not be duplicated(stage size %zu), as it can be reverse to data node.",
        node->GetName().c_str(), stage_names.size());
    if (stage_names.size() == kUniqueStageNameNum) {
      // if stage names size is 1, it should be the last node, no need to clone node
      GE_ASSERT_GRAPH_SUCCESS(RelinkNodeAfterClone(node, node_2_clone_nodes),
                              "[Call][RelinkNodeAfterClone] failed, node %s.", node->GetName().c_str());
      continue;
    }
    // take the first stage name as the parent node
    std::vector<NodePtr> clone_nodes = {};
    std::vector<std::string> unique_name = {stage_names[0U]};
    GE_ASSERT_TRUE(AttrUtils::SetListStr(op_desc, ATTR_NAME_PIPELINE_STAGE, unique_name),
                   "[Set][Attr] stage names on node: %s failed.", node->GetName().c_str());
    GE_ASSERT_GRAPH_SUCCESS(DuplicateNodes(stage_names, node, clone_nodes),
                            "[Call][DuplicateNodes] failed, node %s.", node->GetName().c_str());
    (void)node_2_clone_nodes.insert({node, clone_nodes});
    // check inputs, if stage name are not same, relink edge(all link has been link to inputs of node)
    GE_ASSERT_GRAPH_SUCCESS(RelinkNodeAfterClone(node, node_2_clone_nodes),
                            "[Call][RelinkNodeAfterClone] failed, node %s.", node->GetName().c_str());
  }
  return GRAPH_SUCCESS;
}

graphStatus ParallelPipelinePartitioner::DuplicateNodes(const std::vector<std::string> &stage_names,
                                                        const NodePtr &clone_from,
                                                        std::vector<NodePtr> &clone_nodes) const {
  // if stage_names size > 1, need clone node and it's edges
  for (size_t idx = 1U; idx < stage_names.size(); idx++) {
    const auto &clone_op = AttrUtils::CloneOpDesc(clone_from->GetOpDesc());
    std::vector<std::string> clone_name = {stage_names[idx]};
    GE_ASSERT_TRUE(AttrUtils::SetListStr(clone_op, ATTR_NAME_PIPELINE_STAGE, clone_name),
                   "[Set][Attr] stage names %s on node: %s failed.", stage_names[idx].c_str(),
                   clone_op->GetName().c_str());
    clone_op->SetName(clone_op->GetName() + "_clone_" + stage_names[idx]);
    const auto &clone_node = root_graph_->AddNode(clone_op);
    clone_nodes.emplace_back(clone_node);
  }
  return GRAPH_SUCCESS;
}

graphStatus ParallelPipelinePartitioner::RelinkChildNode(const OutDataAnchorPtr &out_data_anchor,
                                                         const InDataAnchorPtr &input,
                                                         const std::vector<NodePtr> &out_clone_nodes) {
  const auto &parent_node = out_data_anchor->GetOwnerNode();
  const auto &current_node = input->GetOwnerNode();
  if (PartitionUtils::IsOutNode(current_node)) {
    return GRAPH_SUCCESS;
  }
  // if parent and current node has the same stage, do not need to relink
  if (CheckNodeSameStage(parent_node, current_node)) {
    return GRAPH_SUCCESS;
  }
  // if parent and current node has different stage, we need to remove parent->current node
  // and link the clone node with same stage to current node
  GE_ASSERT_GRAPH_SUCCESS(GraphUtils::RemoveEdge(out_data_anchor, input),
                          "[Remove][Edge] from node %s out %d to node %s in %d failed.",
                          out_data_anchor->GetOwnerNode()->GetName().c_str(), AnchorUtils::GetIdx(out_data_anchor),
                          input->GetOwnerNode()->GetName().c_str(), AnchorUtils::GetIdx(input));
  const auto out_data_idx = AnchorUtils::GetIdx(out_data_anchor);
  for (const auto &out_node : out_clone_nodes) {
    if (CheckNodeSameStage(out_node, current_node)) {
      GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(out_node->GetOutDataAnchor(out_data_idx), input),
                              "[Add][Edge] from node %s out %d to node %s in %d.", out_node->GetName().c_str(),
                              out_data_idx, current_node->GetName().c_str(), AnchorUtils::GetIdx(input));
      break;
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus ParallelPipelinePartitioner::RelinkNodeAfterClone(
    const NodePtr &prototype_node, const std::map<NodePtr, std::vector<NodePtr>> &node_2_clone_nodes) {
  std::vector<NodePtr> clone_nodes;
  const std::map<NodePtr, std::vector<NodePtr>>::const_iterator clone_prototype_iter =
      node_2_clone_nodes.find(prototype_node);
  if (clone_prototype_iter != node_2_clone_nodes.cend()) {
    clone_nodes = clone_prototype_iter->second;
  }
  // check inputs, if stage name are not same, relink edge(all link has been link to inputs of node)
  for (auto &input : prototype_node->GetAllInDataAnchors()) {
    const auto out_data_anchor = input->GetPeerOutAnchor();
    if (out_data_anchor == nullptr) {
      continue;
    }
    const auto &out_node = out_data_anchor->GetOwnerNode();
    const std::map<NodePtr, std::vector<NodePtr>>::const_iterator clone_nodes_iter = node_2_clone_nodes.find(out_node);
    // if out node do not has multi nodes, continue
    if (clone_nodes_iter == node_2_clone_nodes.cend()) {
      continue;
    }
    const auto &out_clone_nodes = clone_nodes_iter->second;
    if (clone_nodes.empty()) {
      // relink node without clone
      GE_ASSERT_GRAPH_SUCCESS(RelinkChildNode(out_data_anchor, input, out_clone_nodes),
                              "[Call][RelinkChildNode] failed.");
    } else {
      // relink clone out node to clone in node correspodingly
      const int32_t out_data_idx = AnchorUtils::GetIdx(out_data_anchor);
      const int32_t in_anchor_idx = AnchorUtils::GetIdx(input);
      GE_ASSERT_GRAPH_SUCCESS(RelinkCloneNode(out_data_idx, in_anchor_idx, out_clone_nodes, clone_nodes),
                              "[Call][RelinkCloneNode] failed");
    }
  }
  return GRAPH_SUCCESS;
}

Status ParallelPipelinePartitioner::RelinkCloneNode(const int32_t out_data_idx,
                                                    const int32_t in_anchor_idx,
                                                    const vector<NodePtr> &out_clone_nodes,
                                                    const vector<NodePtr> &clone_nodes) {
  // relink clone out node to clone in node correspodingly
  for (const auto &out_clone_node : out_clone_nodes) {
    for (const auto &clone_node : clone_nodes) {
      if (CheckNodeSameStage(out_clone_node, clone_node)) {
        GE_ASSERT_GRAPH_SUCCESS(GraphUtils::AddEdge(out_clone_node->GetOutDataAnchor(out_data_idx),
                                                    clone_node->GetInDataAnchor(in_anchor_idx)),
                                "[Add][Edge] from node %s out %d to node %s in %d.", out_clone_node->GetName().c_str(),
                                out_data_idx, clone_node->GetName().c_str(), in_anchor_idx);
        break;
      }
    }
  }
  return GRAPH_SUCCESS;
}

bool ParallelPipelinePartitioner::CheckNodeSameStage(const NodePtr &node1, const NodePtr &node2) {
  std::vector<std::string> node1_stage_names = {kDefaultPipelineStageName};
  std::vector<std::string> node2_stage_names = {kDefaultPipelineStageName};
  if (PartitionUtils::GetStageNames(node1, node1_stage_names) != GRAPH_SUCCESS) {
    GELOGW("[Call][GetStageNames] failed, node %s.", node1->GetName().c_str());
    return false;
  }
  if (PartitionUtils::GetStageNames(node2, node2_stage_names) != GRAPH_SUCCESS) {
    GELOGW("[Call][GetStageNames] failed, node %s.", node1->GetName().c_str());
    return false;
  }
  return PartitionUtils::CheckSameStageName(node1_stage_names, node2_stage_names);
}

graphStatus ParallelPipelinePartitioner::Partition() {
  if (PreProcessGraph() == NOT_CHANGED) {
    return GRAPH_SUCCESS;
  }
  auto partitioner = GeneratePartitioner();
  GE_ASSERT_NOTNULL(partitioner, "[Generate][Partitioner] failed, graph[%s]", root_graph_->GetName().c_str());
  GE_ASSERT_GRAPH_SUCCESS(partitioner->Partition(), "[Call][Partition] failed of graph[%s].",
                          root_graph_->GetName().c_str());
  GE_ASSERT_GRAPH_SUCCESS(PostProcessGraph(), "[Call][PostProcessGraph] failed of graph[%s].",
                          root_graph_->GetName().c_str());
  return GRAPH_SUCCESS;
}

std::unique_ptr<GraphPartitioner> ParallelPipelinePartitioner::GeneratePartitioner() {
  std::unique_ptr<BaseMergePolicy> merge_policy = MakeUnique<ParallelPipelineMergePolicy>();
  GE_ASSERT_NOTNULL(merge_policy, "[New][MergePolicy] failed, graph[%s].", root_graph_->GetName().c_str());
  std::unique_ptr<BaseSubgraphBuildPolicy> build_policy = MakeUnique<ParallelPipelineBuildPolicy>();
  GE_ASSERT_NOTNULL(build_policy, "[New][BuildPolicy] failed, graph[%s].", root_graph_->GetName().c_str());
  return partitioner_builder_.AppendMergePolicy(merge_policy)
                             .SetSubgraphBuilderPolicy(build_policy)
                             .Build(kParallelPipelineName);
}

graphStatus ParallelPipelinePartitioner::SetLogicDevToSubgraph(const ComputeGraphPtr &graph) const {
  const auto &partition_node = graph->GetParentNode();
  GE_ASSERT_NOTNULL(partition_node, "[Get][ParentNode] failed, subgraph[%s], root_graph[%s]",
                    graph->GetName().c_str(), root_graph_->GetName().c_str());
  GE_ASSERT_NOTNULL(partition_node->GetOpDesc());
  if (graph->GetDirectNodesSize() == 0UL) {
    return GRAPH_SUCCESS;
  }
  const auto node = graph->GetDirectNode().at(0);
  std::vector<std::string> stage_names;
  GE_ASSERT_GRAPH_SUCCESS(PartitionUtils::GetStageNames(node, stage_names), "[Get][StageName] failed, node[%s]",
                          node->GetName().c_str());
  GE_ASSERT_TRUE(stage_names.size() == kUniqueStageNameNum,
                 "[Check][Stages] failed, stage size[%zu] is not equal to [%zu], node[%s]", stage_names.size(),
                 kUniqueStageNameNum, node->GetName().c_str());
  const auto &stage_name = stage_names[0U];
  const auto logic_dev = strategy_parser_.GetLogicDevIdByStageName(stage_name);
  GE_ASSERT_TRUE(!logic_dev.empty(), "[Get][LogicDevId] failed, logic device is empty, stage name %s.",
                 stage_name.c_str());
  GE_ASSERT_TRUE(AttrUtils::SetStr(partition_node->GetOpDesc(), ATTR_NAME_LOGIC_DEV_ID, logic_dev),
                 "[Set][Attr] %s [%s] on node: %s failed.", ATTR_NAME_LOGIC_DEV_ID.c_str(), logic_dev.c_str(),
                 partition_node->GetName().c_str());
  const auto order_id = strategy_parser_.GetStageOrderByStageName(stage_name);
  GE_ASSERT_TRUE(AttrUtils::SetInt(partition_node->GetOpDesc(), ATTR_NAME_STAGE_ORDER_ID, order_id),
                 "[Set][Attr] %s [%d] on node: %s failed.", ATTR_NAME_STAGE_ORDER_ID.c_str(), order_id,
                 partition_node->GetName().c_str());
  GE_ASSERT_TRUE(AttrUtils::SetStr(graph, ATTR_NAME_LOGIC_DEV_ID, logic_dev),
                 "[Set][Attr] %s [%s] on graph: %s failed.", ATTR_NAME_LOGIC_DEV_ID.c_str(), logic_dev.c_str(),
                 graph->GetName().c_str());
  GE_ASSERT_TRUE(AttrUtils::SetInt(graph, ATTR_NAME_STAGE_ORDER_ID, order_id),
                 "[Set][Attr] %s [%d] on graph: %s failed.", ATTR_NAME_STAGE_ORDER_ID.c_str(), order_id,
                 graph->GetName().c_str());
  GELOGI("Set logic device id %s to node %s and graph %s.", logic_dev.c_str(), partition_node->GetName().c_str(),
         graph->GetName().c_str());
  return GRAPH_SUCCESS;
}

graphStatus ParallelPipelinePartitioner::ComplementStageNameToSubgraph(const ComputeGraphPtr &graph) const {
  // get graph stage name
  std::vector<std::string> graph_stage_names;
  for (const auto &node : graph->GetDirectNode()) {
    bool has_stage_names = AttrUtils::GetListStr(node->GetOpDesc(), ATTR_NAME_PIPELINE_STAGE, graph_stage_names);
    if (has_stage_names) {
      break;
    }
  }
  GE_ASSERT_TRUE(!graph_stage_names.empty(), "[Check][Graph] graph:%s stage is empty.", graph->GetName().c_str());
  // complement stage name
  std::vector<std::string> stage_names;
  for (const auto &node : graph->GetDirectNode()) {
    bool has_stage_names = AttrUtils::GetListStr(node->GetOpDesc(), ATTR_NAME_PIPELINE_STAGE, stage_names);
    if (!has_stage_names) {
      GE_ASSERT_TRUE(AttrUtils::SetListStr(node->GetOpDesc(), ATTR_NAME_PIPELINE_STAGE, graph_stage_names),
                     "[Set][ListStr] failed, node[%s], stage[%s]",
                     node->GetName().c_str(), graph_stage_names[0U].c_str());
    }
  }
  return GRAPH_SUCCESS;
}

int32_t ParallelPipelinePartitioner::GetPipeStagesNum() const {
  return strategy_parser_.GetPipeStagesNum();
}
} // namespace ge
