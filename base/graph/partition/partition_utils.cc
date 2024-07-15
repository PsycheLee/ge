/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/partition/partition_utils.h"
#include "graph/compute_graph.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_type_utils.h"
#include "framework/common/types.h"
#include "graph/debug/ge_attr_define.h"
#include "common/checker.h"

namespace ge {
bool PartitionUtils::IsDataLike(const NodePtr &node) {
  return (node->GetType() == CONSTANT) ||
         (node->GetType() == CONSTANTOP) ||
         OpTypeUtils::IsDataNode(node->GetType()) ||
         OpTypeUtils::IsVarLikeNode(node->GetType());
}

graphStatus PartitionUtils::GetStageNames(const NodePtr &node, vector<std::string> &stage_names) {
  const auto &op_desc = node->GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc, "[Get][OpDesc] OpDesc is nullptr");
  GE_ASSERT_TRUE(AttrUtils::GetListStr(op_desc, ATTR_NAME_PIPELINE_STAGE, stage_names),
                 "[Get][Attr] stage names on node: %s failed.", node->GetName().c_str());
  return SUCCESS;
}

graphStatus PartitionUtils::CheckWritableVarNode(const ComputeGraphPtr &root_graph) {
  constexpr int32_t kInvalidOutIndex = -1;
  for (const auto &node : root_graph->GetDirectNode()) {
    if (OpTypeUtils::IsVarLikeNode(node->GetType())) {
      const auto &op_desc = node->GetOpDesc();
      const auto &input_name_index = op_desc->GetAllInputName();
      for (const auto &name_index : input_name_index) {
        const int32_t out_index = op_desc->GetOutputIndexByName(name_index.first);
        GE_ASSERT_TRUE(out_index == kInvalidOutIndex, "[Check][Variable] node %s is ref of index %d.",
                       node->GetName().c_str(), out_index);
      }
    }
  }
  return SUCCESS;
}

bool PartitionUtils::CheckSameStageName(const vector<std::string> &name1, const vector<std::string> &name2) {
  if (name1.size() != name2.size()) {
    GELOGD("Stage names is not same, name1 size %zu, name2 size %zu.", name1.size(), name2.size());
    return false;
  }
  for (size_t idx = 0; idx < name1.size(); ++idx) {
    if (name1[idx] != name2[idx]) {
      GELOGD("Stage name1 %s is not same as stage name2 %s.", name1[idx].c_str(), name2[idx].c_str());
      return false;
    }
  }
  return true;
}

graphStatus PartitionUtils::CheckDtResourceNodes(const ComputeGraphPtr &root_graph) {
  std::unordered_set<std::string> unique_stage;
  for (const auto &node : root_graph->GetDirectNode()) {
    if (!NodeUtils::IsDtResourceNode(node)) {
      continue;
    }
    vector<std::string> stage_names;
    GE_ASSERT_GRAPH_SUCCESS(GetStageNames(node, stage_names), "[Call][GetStageNames] failed, node %s.",
                            node->GetName().c_str());
    GE_ASSERT_TRUE(stage_names.size() <= kUniqueStageNameNum,
                   "[Check][StageNum] of node %s failed, stage size %zu should < %zu", node->GetName().c_str(),
                   stage_names.size(), kUniqueStageNameNum);
    if (!stage_names.empty()) {
      unique_stage.insert(stage_names[0]);
    }
    GE_ASSERT_TRUE(unique_stage.size() <= kUniqueStageNameNum,
                   "[Check][StageNum] of node %s failed, got different stage names[size(%zu)]", node->GetName().c_str(),
                   unique_stage.size());
  }
  return SUCCESS;
}

graphStatus PartitionUtils::SetSubgraphGraphId(const ComputeGraphPtr &root_graph,
                                               const ComputeGraphPtr &subgraph) {
  std::string session_graph_id;
  GE_ASSERT_TRUE(AttrUtils::GetStr(*root_graph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id),
                 "[Get][Attr] %s on root graph:%s failed.", ATTR_NAME_SESSION_GRAPH_ID.c_str(),
                 root_graph->GetName().c_str());
  GE_ASSERT_TRUE(AttrUtils::SetStr(*subgraph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id),
                 "[Set][Attr] %s on subgraph:%s failed.", ATTR_NAME_SESSION_GRAPH_ID.c_str(),
                 subgraph->GetName().c_str());
  return GRAPH_SUCCESS;
}

bool PartitionUtils::IsOutNode(const NodePtr &node) {
  if ((node->GetType() == NETOUTPUT) ||
      (node->GetType() == NOOP)) {
    return true;
  }
  return false;
}

graphStatus PartitionUtils::SetSubgraphLogicDeviceId(const ComputeGraphPtr &root_graph,
                                                     const ComputeGraphPtr &subgraph) {
  if (!AttrUtils::HasAttr(*root_graph, ATTR_NAME_LOGIC_DEV_ID)) {
    return GRAPH_SUCCESS;
  }
  std::string logic_device_id;
  GE_ASSERT_TRUE(AttrUtils::GetStr(*root_graph, ATTR_NAME_LOGIC_DEV_ID, logic_device_id),
                 "[Get][Attr] %s on root graph:%s failed.", ATTR_NAME_LOGIC_DEV_ID.c_str(),
                 root_graph->GetName().c_str());
  GE_ASSERT_TRUE(AttrUtils::SetStr(*subgraph, ATTR_NAME_LOGIC_DEV_ID, logic_device_id),
                 "[Set][Attr] %s on subgraph:%s failed.", ATTR_NAME_LOGIC_DEV_ID.c_str(), subgraph->GetName().c_str());
  return GRAPH_SUCCESS;
}

graphStatus PartitionUtils::GetParentDataAndOutIdx(const NodePtr &sub_data,
                                                   int32_t &in_idx,
                                                   NodePtr &root_data,
                                                   int32_t &out_idx) {
  // 根据subgraph当中的sub_data节点，获取根图与之相连接的data和对应的output_index, 以及对应的partitionedcall的in_idx
  int32_t parent_index = -1;
  if (!AttrUtils::GetInt(sub_data->GetOpDesc(), ATTR_NAME_PARENT_NODE_INDEX, parent_index)) {
    GELOGE(GRAPH_FAILED, "[Get][Attr] %s on node: %s failed.",
           ATTR_NAME_PARENT_NODE_INDEX.c_str(),
           sub_data->GetName().c_str());
    return GRAPH_FAILED;
  }
  const ComputeGraphPtr &subgraph = sub_data->GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(subgraph);
  const auto &parent_node = subgraph->GetParentNode();
  GE_ASSERT_NOTNULL(parent_node);
  const auto &parent_graph = parent_node->GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(parent_graph);
  const auto &in_data_anchor = parent_node->GetInDataAnchor(parent_index);
  GE_ASSERT_NOTNULL(in_data_anchor);
  in_idx = in_data_anchor->GetIdx();
  GE_ASSERT_TRUE(parent_index == in_idx);
  const auto &peer_out_data_anchor = in_data_anchor->GetPeerOutAnchor();
  GE_ASSERT_NOTNULL(peer_out_data_anchor);
  out_idx = peer_out_data_anchor->GetIdx();
  root_data = peer_out_data_anchor->GetOwnerNode();
  GE_ASSERT_NOTNULL(root_data);
  GELOGI("sub_data: %s, in_idx: %d, root_graph data: %s, out_idx: %d.",
         sub_data->GetName().c_str(), in_idx,
         root_data->GetName().c_str(), out_idx);
  return GRAPH_SUCCESS;
}

graphStatus PartitionUtils::GetParentNetoutputAndInIdx(const NodePtr &sub_netoutput,
                                                       const uint32_t in_tensor_idx,
                                                       NodePtr &root_netoutput,
                                                       int32_t &in_idx) {
  // 根据子图当中的与netoutput连接的节点，获取对应根图netoutput节点，以及对应的input_idx
  int32_t parent_index = -1;
  if (!AttrUtils::GetInt(sub_netoutput->GetOpDesc()->GetInputDesc(in_tensor_idx), ATTR_NAME_PARENT_NODE_INDEX,
                         parent_index)) {
    GELOGE(GRAPH_FAILED, "[Get][Attr] %s on node: %s failed.",
           ATTR_NAME_PARENT_NODE_INDEX.c_str(),
           sub_netoutput->GetName().c_str());
    return GRAPH_FAILED;
  }
  const ComputeGraphPtr &subgraph = sub_netoutput->GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(subgraph);
  // parent_node is partitionedcall
  const auto &parent_node = subgraph->GetParentNode();
  GE_ASSERT_NOTNULL(parent_node);
  const auto &parent_graph = parent_node->GetOwnerComputeGraph();
  GE_ASSERT_NOTNULL(parent_graph);
  const auto &out_data_anchor = parent_node->GetOutDataAnchor(parent_index);
  GE_ASSERT_NOTNULL(out_data_anchor, "[Get][ParentNode] %s:%d failed", parent_node->GetNamePtr(), parent_index);
  //  暂时只考虑单输出单引用的情况
  const auto &peer_in_data_anchors = out_data_anchor->GetPeerInDataAnchors();
  GE_ASSERT_TRUE(!peer_in_data_anchors.empty(), "[Check][ParentNodeOut] failed, node[%s:%d] peer in data is empty.",
                 parent_node->GetNamePtr(), parent_index);
  const auto &peer_in_data_anchor = peer_in_data_anchors.at(0UL);
  GE_ASSERT_NOTNULL(peer_in_data_anchor);
  in_idx = peer_in_data_anchor->GetIdx();
  root_netoutput = peer_in_data_anchor->GetOwnerNode();
  GE_ASSERT_NOTNULL(root_netoutput);
  GELOGI("input_node: %s, parent_idx: %d. root_graph netoutput: %s, in_idx: %d.",
         sub_netoutput->GetName().c_str(), parent_index,
         root_netoutput->GetName().c_str(), in_idx);
  return GRAPH_SUCCESS;
}
} // namespace ge