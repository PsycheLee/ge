/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/flow_graph_partition/flow_graph_partitioner.h"
#include "common/checker.h"
#include "common/plugin/ge_make_unique_util.h"
#include "common/compile_profiling/ge_trace_wrapper.h"
#include "inc/common/util/trace_manager/trace_manager.h"
#include "graph/utils/anchor_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "dflow/compiler/partition/base/partition_utils.h"
#include "graph/utils/op_type_utils.h"

namespace ge {
namespace {
const char_t *const kFlowGraphName = "FlowGraph";

Status ChangeSubgraphsOwnerShip(const ComputeGraphPtr &old_root_graph,
                                                     const ComputeGraphPtr &new_root_graph,
                                                     const ComputeGraphPtr &partition_graph) {
  for (const auto &node : partition_graph->GetAllNodes()) {
    const auto &subgraph_names = node->GetOpDesc()->GetSubgraphInstanceNames();
    for (const auto &subgraph_name : subgraph_names) {
      const auto &subgraph = old_root_graph->GetSubgraph(subgraph_name);
      GE_CHK_BOOL_RET_STATUS(subgraph != nullptr, FAILED,
                             "[Check][Subgraph] from %s failed, subgraph name[%s], node[%s]",
                             old_root_graph->GetName().c_str(), subgraph_name.c_str(), node->GetNamePtr());
      if (subgraph == new_root_graph) {
        GELOGD("Subgraph %s is equal to new_root_graph:%s, no need change.", subgraph_name.c_str(),
               new_root_graph->GetName().c_str());
        continue;
      }
      const auto &parent_graph = subgraph->GetParentGraph();
      if (parent_graph != nullptr) {
        subgraph->SetParentGraph(node->GetOwnerComputeGraph());
        subgraph->SetParentNode(node);
      }
      GELOGD("Change subgraph %s owner ship to partition graph %s.", subgraph_name.c_str(),
             new_root_graph->GetName().c_str());
      GE_ASSERT_GRAPH_SUCCESS(old_root_graph->RemoveSubGraph(subgraph),
                              "[Remove][Subgraph] %s from root graph:%s failed.", subgraph_name.c_str(),
                              old_root_graph->GetName().c_str());
      GE_ASSERT_GRAPH_SUCCESS(new_root_graph->AddSubgraph(subgraph_name, subgraph),
                              "[Add][Subgraph] %s to graph:%s failed.", subgraph_name.c_str(),
                              new_root_graph->GetName().c_str());
    }
  }
  return SUCCESS;
}

Status SinkSubgraphsOwnerShipToPartitionGraph(const ComputeGraphPtr &root_graph) {
  for (const auto &node : root_graph->GetDirectNode()) {
    if (node->GetType() != PARTITIONEDCALL) {
      continue;
    }
    const auto &subgraph_names = node->GetOpDesc()->GetSubgraphInstanceNames();
    GE_ASSERT_TRUE(!subgraph_names.empty(), "[Get][SubgraphInstanceNames] failed, node:%s", node->GetNamePtr());
    const auto &partition_root_graph = root_graph->GetSubgraph(subgraph_names[0]);
    GE_ASSERT_NOTNULL(partition_root_graph, "[Get][SubRootGraph] %s from %s failed.", subgraph_names[0].c_str(),
                      root_graph->GetName().c_str());
    GE_ASSERT_SUCCESS(ChangeSubgraphsOwnerShip(root_graph, partition_root_graph, partition_root_graph),
        "[Sink][Subgraph] subgraphs in graph[%s] from %s into %s failed.", partition_root_graph->GetName().c_str(),
        root_graph->GetName().c_str(), partition_root_graph->GetName().c_str());
  }
  return SUCCESS;
}
}  // namespace

bool FlowGraphPartitioner::IsPartitionNeeded() const {
  auto check_attr = [](const OpDescPtr &op_desc) {
    auto check_tensor_attr = [](const OpDesc::Vistor<GeTensorDescPtr> &visitor) {
      return std::any_of(visitor.begin(), visitor.end(), [](const GeTensorDescPtr &tensor_desc) -> bool {
        return tensor_desc->HasAttr(ATTR_NAME_FLOW_ATTR);
      });
    };
    return op_desc->HasAttr(ATTR_NAME_FLOW_ATTR) || check_tensor_attr(op_desc->GetAllInputsDescPtr()) ||
           check_tensor_attr(op_desc->GetAllOutputsDescPtr());
  };
  for (const auto &node : root_graph_->GetDirectNode()) {
    const auto &op_desc = node->GetOpDesc();
    if (check_attr(op_desc)) {
      GELOGD("[%s] has flow attr", node->GetName().c_str());
      return true;
    }
  }
  return false;
}

graphStatus FlowGraphPartitioner::SupplementNodeFlowAttr(const NodePtr &node) {
  NamedAttrs node_attr;
  bool has_node_flow_attr = false;
  GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::GetFlowAttrRaw(node->GetOpDesc(), node_attr, has_node_flow_attr),
                          "[Get][FlowAttr] failed, node:%s.", node->GetName().c_str());
  // prepare for node input/output
  for (uint32_t idx = 0U; idx < node->GetOpDesc()->GetAllInputsSize(); idx++) {
    const auto &in_tensor = node->GetOpDesc()->MutableInputDesc(idx);
    bool has_edge_flow_attr = false;
    (void)ge::AttrUtils::GetBool(in_tensor, ATTR_NAME_FLOW_ATTR, has_edge_flow_attr);
    if (has_edge_flow_attr) {
      GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::CheckFlowAttr(in_tensor),
                              "[Check][FlowAttr] failed of node:%s in tensor:%u.", node->GetName().c_str(), idx);
    }
    if (!has_edge_flow_attr && has_node_flow_attr) {
      GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::SetFlowAttrRaw(node_attr, in_tensor),
                              "[Set][FlowAttr] of data:%s in tensor(in) %u failed.", node->GetName().c_str(), idx);
      GELOGD("Set node:%s _flow_attr in tensor:%u successfully.", node->GetName().c_str(), idx);
    }
  }
  for (uint32_t idx = 0U; idx < node->GetOpDesc()->GetAllOutputsDescSize(); idx++) {
    const auto &out_tensor = node->GetOpDesc()->MutableOutputDesc(idx);
    bool has_edge_flow_attr = false;
    (void)ge::AttrUtils::GetBool(out_tensor, ATTR_NAME_FLOW_ATTR, has_edge_flow_attr);
    if (has_edge_flow_attr) {
      GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::CheckFlowAttr(out_tensor),
                              "[Check][FlowAttr] failed of node:%s in tensor(out):%u.", node->GetName().c_str(), idx);
    }
    if (!has_edge_flow_attr && has_node_flow_attr) {
      GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::SetFlowAttrRaw(node_attr, out_tensor),
                              "[Set][FlowAttr] of data:%s in tensor %u failed.", node->GetName().c_str(), idx);
      GELOGD("Set flow attr of node[%s] output index:%u successfully.", node->GetName().c_str(), idx);
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus FlowGraphPartitioner::SupplementMismatchEdge(const DataAnchorPtr &peer_out_anchor, const NodePtr &node,
                                                         GeTensorDescPtr &in_tensor,
                                                         const int32_t def_fifo_depth,
                                                         const std::string &def_enqueue_policy) {
  bool has_in_tensor_attr = false;
  bool has_out_tensor_attr = false;
  const bool has_in_attr = AttrUtils::GetBool(in_tensor, ATTR_NAME_FLOW_ATTR, has_in_tensor_attr);
  NamedAttrs in_tensor_attr;
  if (has_in_attr) {
    GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::GetFlowAttrRaw(in_tensor, in_tensor_attr, has_in_tensor_attr),
                            "[Get][FlowAttr] failed, node = %s.", node->GetName().c_str());
  }
  auto out_node = peer_out_anchor->GetOwnerNode();
  auto out_tensor = out_node->GetOpDesc()->MutableOutputDesc(AnchorUtils::GetIdx(peer_out_anchor));
  if (out_tensor == nullptr) {
    GELOGD("Get out control anchor of node:%s is null.", node->GetName().c_str());
    return SUCCESS;
  }
  const bool has_out_attr = AttrUtils::GetBool(out_tensor, ATTR_NAME_FLOW_ATTR, has_out_tensor_attr);
  NamedAttrs out_tensor_attr;
  if (has_out_attr) {
    GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::GetFlowAttrRaw(out_tensor, out_tensor_attr, has_out_tensor_attr),
                            "[Get][FlowAttr] failed, node = %s.", node->GetName().c_str());
  }
  // 1) check set input/output valid
  if (has_in_attr && has_out_attr) {
    if (has_out_tensor_attr != has_in_tensor_attr) {
      GELOGE(FAILED, "[Check][Input] out_node:%s out:%d should be set same flow attr flag:%d to node:%s flow flag:%d",
             out_node->GetName().c_str(), AnchorUtils::GetIdx(peer_out_anchor), has_out_tensor_attr,
             node->GetName().c_str(), has_in_tensor_attr);
      REPORT_INNER_ERR_MSG("E19999",
                         "[Check][Input] out_node:%s out:%d should be set same flow attr flag:%d to node:%s"
                         " flow flag:%d",
                         out_node->GetName().c_str(), AnchorUtils::GetIdx(peer_out_anchor), has_out_tensor_attr,
                         node->GetName().c_str(), has_in_tensor_attr);
      return FAILED;
    }
  }
  // 2) if op/partitioncall input/output has been set flow attr, the peer tensor should been set flow attr
  if (has_in_tensor_attr && !has_out_tensor_attr) {
    GELOGD("node = %s has input and do not has output attr, set input attr -> output", node->GetName().c_str());
    GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::SetFlowAttr(in_tensor_attr, out_tensor, def_fifo_depth, def_enqueue_policy),
                            "[Set][Attr] of node:%s out:%u failed.", node->GetName().c_str(),
                            AnchorUtils::GetIdx(peer_out_anchor));
  }
  if (!has_in_tensor_attr && has_out_tensor_attr) {
    GELOGD("node = %s has output and do not has input attr, set output attr -> input", node->GetName().c_str());
    GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::SetFlowAttr(out_tensor_attr, in_tensor, def_fifo_depth, def_enqueue_policy),
                            "[Set][Attr] of node:%s of in tensor failed.", node->GetName().c_str());
  }
  return GRAPH_SUCCESS;
}

graphStatus FlowGraphPartitioner::SupplementFlowAttr(const ComputeGraphPtr &root_graph) {
  // if do not have graph attr, use global default attr
  int32_t default_queue_depth = kDefaultFifoDepth;
  std::string default_queue_policy = kDefaultEnqueuePolicy;
  (void)ge::AttrUtils::GetInt(root_graph, ATTR_NAME_FLOW_ATTR_DEPTH, default_queue_depth);
  (void)ge::AttrUtils::GetStr(root_graph, ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, default_queue_policy);
  GELOGI("Get default queue in supplement flow attr, default depth = %d, enqueue policy = %s, root graph = %s.",
         default_queue_depth, default_queue_policy.c_str(), root_graph->GetName().c_str());
  for (const auto &node : root_graph->GetDirectNode()) {
    // if op/partitioncall has been set flow attr, all input/output should been set flow attr.
    GE_ASSERT_GRAPH_SUCCESS(SupplementNodeFlowAttr(node),
                            "[Call][PrepareNodeFlowAttr] of node:%s failed.", node->GetName().c_str());
  }
  for (const auto &node : root_graph->GetDirectNode()) {
    for (auto &in_anchor : node->GetAllInDataAnchors()) {
      auto in_tensor = in_anchor->GetOwnerNode()->GetOpDesc()->MutableInputDesc(AnchorUtils::GetIdx(in_anchor));
      // if op/partitioncall input/output has been set flow attr, the peer tensor should been set flow attr as well.
      const auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
      if (peer_out_anchor == nullptr) {
        continue;
      }
      bool has_node_attr = false;
      NamedAttrs node_attr;
      int32_t node_queue_depth = kInvalidDepth;
      std::string node_queue_policy;
      GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::GetFlowAttrRaw(node->GetOpDesc(), node_attr, has_node_attr),
                              "[Get][FlowAttr] failed, node = %s.", node->GetName().c_str());
      (void)ge::AttrUtils::GetInt(node_attr, ATTR_NAME_FLOW_ATTR_DEPTH, node_queue_depth);
      (void)ge::AttrUtils::GetStr(node_attr, ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, node_queue_policy);
      if (has_node_attr) {
        if (node_queue_depth > 0) {
          default_queue_depth = node_queue_depth;
        }
        if (!node_queue_policy.empty()) {
          default_queue_policy = node_queue_policy;
        }
      }
      GE_ASSERT_GRAPH_SUCCESS(
          SupplementMismatchEdge(peer_out_anchor, node, in_tensor, default_queue_depth, default_queue_policy),
          "[Call][PrepareMismatchEdge] failed, node:%s, default depth = %d, policy = %s", node->GetName().c_str(),
          default_queue_depth, default_queue_policy.c_str());
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus FlowGraphPartitioner::CheckAlignAttr() const {
  for (const auto &node : root_graph_->GetDirectNode()) {
    int32_t interval = kDefaultAlignedInterval;
    const size_t input_num = node->GetOpDesc()->GetInputsSize();
    std::vector<int32_t> offsets(input_num, kDefaultAlignedOffset);
    (void)AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_INPUTS_ALIGN_INTERVAL, interval);
    const bool has_offsets = AttrUtils::GetListInt(node->GetOpDesc(), ATTR_NAME_INPUTS_ALIGN_OFFSET, offsets);
    if (has_offsets && (node->GetOpDesc()->GetAllInputsSize() != offsets.size())) {
      REPORT_INNER_ERR_MSG("E19999", "[Process][Graph] %s failed, node input size:%zu must be equal to offsets size:%zu",
                        root_graph_->GetName().c_str(), node->GetOpDesc()->GetAllInputsSize(), offsets.size());
      GELOGE(GRAPH_FAILED, "[Process][Graph] %s failed, node input size:%zu must be equal to offsets size:%zu",
             root_graph_->GetName().c_str(), node->GetOpDesc()->GetAllInputsSize(), offsets.size());
      return GRAPH_FAILED;
    }
    if (interval == kDefaultAlignedInterval) {
      GELOGD("Node:%s do not need set _inputs_align_attr.", node->GetName().c_str());
      continue;
    }
    bool all_inputs_has_flow_attr = true;
    for (uint32_t idx = 0U; idx < node->GetOpDesc()->GetAllInputsSize(); idx++) {
      const auto &in_tensor = node->GetOpDesc()->MutableInputDesc(idx);
      bool has_edge_flow_attr = false;
      (void)ge::AttrUtils::GetBool(in_tensor, ATTR_NAME_FLOW_ATTR, has_edge_flow_attr);
      if (!has_edge_flow_attr) {
        all_inputs_has_flow_attr = false;
        break;
      }
    }
    // need report error when not all input are flow when set aligned attr
    if (!all_inputs_has_flow_attr) {
      REPORT_INNER_ERR_MSG("E19999",
                        "[Process][Graph] failed, can not support aligned attr "
                        "when not all inputs has flow attr, graph_name:%s",
                        root_graph_->GetName().c_str());
      GELOGE(GRAPH_FAILED,
             "[Process][Graph] failed, can not support aligned attr "
             "when not all inputs has flow attr, graph_name:%s, node:%s",
             root_graph_->GetName().c_str(), node->GetName().c_str());
      return GRAPH_FAILED;
    }
    if (interval < 0) {
      REPORT_INNER_ERR_MSG("E19999",
                        "[Check][AlignAttr] _inputs_align_interval of node %s in graph %s failed,"
                        " interval %d must be equal to -1 or greater than -1",
                        node->GetName().c_str(), root_graph_->GetName().c_str(), interval);
      GELOGE(GRAPH_FAILED,
             "[Check][AlignAttr] _inputs_align_interval of node %s in graph %s failed,"
             " interval %d must be equal to -1 or greater than -1",
             node->GetName().c_str(), root_graph_->GetName().c_str(), interval);
      return GRAPH_FAILED;
    }
    for (size_t idx = 0U; idx < offsets.size(); idx++) {
      if (offsets[idx] < 0) {
        REPORT_INNER_ERR_MSG("E19999",
                          "[Check][AlignAttr] _inputs_align_offset of graph %s failed, offsets %d can not be"
                          " less than 0",
                          root_graph_->GetName().c_str(), interval);
        GELOGE(GRAPH_FAILED,
               "[Check][AlignAttr] _inputs_align_interval of graph %s failed, offsets[%zu] %d can not be"
               " less than 0",
               root_graph_->GetName().c_str(), idx, offsets[idx]);
        return GRAPH_FAILED;
      }
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus FlowGraphPartitioner::PreProcessGraph() {
  // 1) Check node attribute, if node do not have any stage attribute, not change
  if (!IsPartitionNeeded()) {
    GELOGI("Do not need flow graph partition of graph:%s.", root_graph_->GetName().c_str());
    GE_ASSERT_TRUE(AttrUtils::SetBool(root_graph_, ATTR_NAME_PARALLEL_SHARDED, false),
                   "[Set][Attr] parallel partitioned flag on root graph:%s failed.", root_graph_->GetName().c_str());
    return NOT_CHANGED;
  }
  GE_ASSERT_TRUE(AttrUtils::SetBool(root_graph_, ATTR_NAME_PARALLEL_SHARDED, true),
                 "[Set][Attr] parallel partitioned flag on root graph:%s failed.", root_graph_->GetName().c_str());
  // 2) Check variable is ref
  GE_ASSERT_GRAPH_SUCCESS(PartitionUtils::CheckWritableVarNode(root_graph_),
                          "[Call][CheckWritableVarNode] failed, graph_name: %s.", root_graph_->GetName().c_str());
  // 3) Complete flow attr for flow graph
  GE_ASSERT_GRAPH_SUCCESS(SupplementFlowAttr(root_graph_),
                          "[Call][SupplementFlowAttr] failed, graph_name: %s.", root_graph_->GetName().c_str());
  // 4) if node with aligned attr but not all input has flow attr, report ERROR(NOT SUPPORT)
  GE_ASSERT_GRAPH_SUCCESS(CheckAlignAttr());
  GELOGI("PreProcessGraph finished, graph_name[%s].", root_graph_->GetName().c_str());
  return GRAPH_SUCCESS;
}

graphStatus FlowGraphPartitioner::AddPartitionedCallInputDescAttr(const ComputeGraphPtr &graph) const {
  const auto &partition_node = graph->GetParentNode();
  GE_ASSERT_NOTNULL(partition_node, "[Get][ParentNode] failed, subgraph[%s]", graph->GetName().c_str());
  const auto &partition_op_desc = partition_node->GetOpDesc();
  GE_ASSERT_NOTNULL(partition_op_desc);
  for (auto &node : graph->GetDirectNode()) {
    if (node->GetType() == DATA) {
      uint32_t parent_index = 0;
      const auto &op_desc = node->GetOpDesc();
      GE_ASSERT_NOTNULL(op_desc);
      GE_ASSERT_TRUE(AttrUtils::GetInt(op_desc, ATTR_NAME_PARENT_NODE_INDEX, parent_index),
                     "[Get][Attr] %s on subgraph data node:%s failed.", ATTR_NAME_PARENT_NODE_INDEX.c_str(),
                     op_desc->GetName().c_str());
      if (parent_index >= partition_op_desc->GetAllInputsSize()) {
        GELOGE(GRAPH_FAILED, "Index:%d of partitioned call can not be equal or greater than %zu.",
               parent_index, partition_op_desc->GetAllInputsSize());
        return GRAPH_FAILED;
      }
      bool has_attr = false;
      NamedAttrs attrs;
      GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::GetFlowAttr(op_desc->GetOutputDesc(0), attrs, has_attr,
                                                          graph_queue_depth_,
                                                          graph_queue_policy_),
                              "[Call][GetFlowAttr] failed, node:%s.", node->GetName().c_str());
      auto frame_in_tensor = partition_op_desc->MutableInputDesc(parent_index);
      GE_ASSERT_NOTNULL(frame_in_tensor, "Add attribute failed, as input_desc is null, idx=%d.", parent_index);
      GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::SetFlowAttr(attrs, frame_in_tensor,
                                                          graph_queue_depth_,
                                                          graph_queue_policy_),
                              "[Set][NamedAttrs] of partitioned call input idx:%d failed.", parent_index);
      GELOGD("[Set][AlignAttr] %d of node:%s from node:%s in:%d", parent_index, partition_node->GetName().c_str(),
             node->GetName().c_str(), parent_index);
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus FlowGraphPartitioner::AddPartitionedCallOutputDescAttr(const ComputeGraphPtr &graph) const {
  const auto &partition_node = graph->GetParentNode();
  GE_ASSERT_NOTNULL(partition_node, "[Get][ParentNode] failed, subgraph[%s]", graph->GetName().c_str());
  const auto &partition_op_desc = partition_node->GetOpDesc();
  GE_ASSERT_NOTNULL(partition_op_desc);
  for (auto &node : graph->GetDirectNode()) {
    if (node->GetType() != NETOUTPUT) {
      continue;
    }
    const auto &op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    for (const auto &in_data_anchor : node->GetAllInDataAnchors()) {
      auto index = in_data_anchor->GetIdx();
      uint32_t parent_index = 0;
      GeTensorDesc desc_temp = op_desc->GetInputDesc(index);
      GE_ASSERT_TRUE(AttrUtils::GetInt(desc_temp, ATTR_NAME_PARENT_NODE_INDEX, parent_index),
                     "NetOutput input tensor %d, attr %s not found.", index, ATTR_NAME_PARENT_NODE_INDEX.c_str());
      if (parent_index >= partition_op_desc->GetOutputsSize()) {
        GELOGE(GRAPH_FAILED, "Index:%d of partitioned call can not be equal or greater than %zu.",
               parent_index, partition_op_desc->GetOutputsSize());
        return GRAPH_FAILED;
      }
      bool has_attr = false;
      NamedAttrs attrs;
      GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::GetFlowAttr(desc_temp, attrs, has_attr,
                                                          graph_queue_depth_,
                                                          graph_queue_policy_),
                              "[Call][GetFlowAttr] failed, node:%s.", node->GetName().c_str());
      auto frame_out_tensor = partition_op_desc->MutableOutputDesc(parent_index);
      GE_ASSERT_NOTNULL(frame_out_tensor, "Add attribute failed, as output_desc is null, idx=%d.", parent_index);
      GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::SetFlowAttr(attrs, frame_out_tensor,
                                                          graph_queue_depth_,
                                                          graph_queue_policy_),
                              "[Set][NamedAttrs] of partitioned call output idx:%d failed.", parent_index);
      GELOGD("[Set][AlignAttr] %d of node:%s from node:%s in:%d", parent_index, partition_node->GetName().c_str(),
             node->GetName().c_str(), index);
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus FlowGraphPartitioner::AddFlowAttrToParentNode(const ComputeGraphPtr &graph) const {
  // add flow attr to parent
  const auto &parent_partitioncall = graph->GetParentNode();
  if ((parent_partitioncall == nullptr) || (parent_partitioncall->GetType() != PARTITIONEDCALL)) {
    GELOGI("Do not need add flow attribute of graph %s.", graph->GetName().c_str());
    return GRAPH_SUCCESS;
  }
  for (const auto &node : graph->GetDirectNode()) {
    if (node->GetType() == DATA) {
      const auto &out_data_anchor = node->GetOutDataAnchor(0);
      GE_ASSERT_NOTNULL(out_data_anchor, "Get out data anchor failed, node:%s.", node->GetName().c_str());
      auto peer_in_anchors = out_data_anchor->GetPeerInDataAnchors();
      for (const auto &anchor : peer_in_anchors) {
        const auto &peer_in_node = anchor->GetOwnerNode();
        const auto &input_tensor = peer_in_node->GetOpDesc()->GetInputDesc(AnchorUtils::GetIdx(anchor));
        bool has_attr = false;
        NamedAttrs attrs;
        (void)(FlowGraphUtils::GetFlowAttr(input_tensor, attrs, has_attr,
                                           graph_queue_depth_,
                                           graph_queue_policy_), "[Get][FlowAttr] failed.");
        if (has_attr) {
          int32_t parent_node_index = -1;
          GE_ASSERT_TRUE(AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_PARENT_NODE_INDEX, parent_node_index),
                         "[Set][Attr] %s on subgraph data node:%s failed.", ATTR_NAME_PARENT_NODE_INDEX.c_str(),
                         node->GetName().c_str());
          auto parent_in_tensor = node->GetOpDesc()->MutableInputDesc(parent_node_index);
          GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::SetFlowAttr(attrs, parent_in_tensor,
                                                              graph_queue_depth_,
                                                              graph_queue_policy_),
                                  "[Set][FlowAttr] failed of parent node %s in %d.",
                                  parent_partitioncall->GetName().c_str(), parent_node_index);
        }
      }
      continue;
    }
    if (node->GetType() == NETOUTPUT) {
      for (const auto &anchor : node->GetAllInDataAnchors()) {
        const auto &peer_out_node = anchor->GetOwnerNode();
        const auto &output_tensor = peer_out_node->GetOpDesc()->GetOutputDesc(AnchorUtils::GetIdx(anchor));
        bool has_attr = false;
        NamedAttrs attrs;
        (void)(FlowGraphUtils::GetFlowAttr(output_tensor, attrs, has_attr,
                                           graph_queue_depth_,
                                           graph_queue_policy_), "[Get][FlowAttr] failed.");
        if (has_attr) {
          int32_t parent_node_index = -1;
          const auto &output_desc =
              node->GetOpDesc()->MutableInputDesc(static_cast<uint32_t>(AnchorUtils::GetIdx(anchor)));
          GE_ASSERT_TRUE(AttrUtils::GetInt(output_desc, ATTR_NAME_PARENT_NODE_INDEX, parent_node_index),
                         "[Set][Attr] %s on subgraph netoutput node:%s in %d failed.",
                         ATTR_NAME_PARENT_NODE_INDEX.c_str(), node->GetName().c_str(), AnchorUtils::GetIdx(anchor));
          auto parent_out_tensor = node->GetOpDesc()->MutableOutputDesc(parent_node_index);
          GE_ASSERT_NOTNULL(parent_out_tensor);
          GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::SetFlowAttr(attrs, parent_out_tensor,
                                                              graph_queue_depth_,
                                                              graph_queue_policy_),
                                  "[Set][FlowAttr] failed of parent node %s in %d.",
                                  parent_partitioncall->GetName().c_str(), parent_node_index);
        }
      }
    }
  }
  return GRAPH_SUCCESS;
}

graphStatus FlowGraphPartitioner::PostProcessGraph() {
  // Set flow attribute and align attribute to PartitionedCall
  for (const auto &node : root_graph_->GetDirectNode()) {
    if (node->GetType() == PARTITIONEDCALL) {
      const auto &subgraph_name = node->GetOpDesc()->GetSubgraphInstanceName(0U);
      const auto &subgraph = root_graph_->GetSubgraph(subgraph_name);
      GE_ASSERT_NOTNULL(root_graph_->GetSubgraph(subgraph_name),
                        "[Get][Subgraph] failed, node[%s] subgraph[%s]", node->GetName().c_str(),
                        subgraph_name.c_str());
      GE_ASSERT_GRAPH_SUCCESS(AddPartitionedCallInputDescAttr(subgraph),
                              "[Call][AddPartitionedCallInputDescAttr] failed, graph[%s].",
                              subgraph->GetName().c_str());
      GE_ASSERT_GRAPH_SUCCESS(AddPartitionedCallOutputDescAttr(subgraph),
                              "[Call][AddPartitionedCallInputDescAttr] failed, graph[%s].",
                              subgraph->GetName().c_str());
      GE_ASSERT_GRAPH_SUCCESS(PartitionUtils::SetSubgraphGraphId(root_graph_, subgraph),
                              "[Call][SetSubgraphGraphId] failed, graph[%s].",
                              subgraph->GetName().c_str());
      GE_ASSERT_GRAPH_SUCCESS(PartitionUtils::SetSubgraphLogicDeviceId(root_graph_, subgraph),
                              "[Call][SetSubgraphLogicDeviceId] failed, graph[%s].", subgraph->GetName().c_str());
    }

    if (OpTypeUtils::IsDataNode(node->GetType())) {
      // Set flow attr from data input tensor to data output tensor
      NamedAttrs in_attr;
      bool has_node_flow_attr = false;
      GE_ASSERT_GRAPH_SUCCESS(
          FlowGraphUtils::GetFlowAttr(node->GetOpDesc()->GetInputDesc(0), in_attr, has_node_flow_attr,
                                      graph_queue_depth_,
                                      graph_queue_policy_),
          "[Call][GetFlowAttr] failed, node=%s.", node->GetName().c_str());
      if (has_node_flow_attr) {
        GE_ASSERT_GRAPH_SUCCESS(FlowGraphUtils::SetFlowAttr(in_attr, *(node->GetOpDesc()->MutableOutputDesc(0)),
                                                            graph_queue_depth_,
                                                            graph_queue_policy_),
                                "[Set][FlowAttr] of data:%s out tensor 0 failed.", node->GetName().c_str());
        GELOGD("Set data:%s _flow_attr successfully.", node->GetName().c_str());
      }
    }
  }
  GE_ASSERT_GRAPH_SUCCESS(AddFlowAttrToParentNode(root_graph_), "[Call][AddFlowAttrToParentNode] failed, graph[%s].",
                          root_graph_->GetName().c_str());
  return GRAPH_SUCCESS;
}

graphStatus FlowGraphPartitioner::Partition() {
  auto ret = PreProcessGraph();
  if (ret == NOT_CHANGED) {
    return GRAPH_SUCCESS;
  }
  GE_ASSERT_GRAPH_SUCCESS(ret, "[Call][PreProcessGraph] failed of graph[%s].", root_graph_->GetName().c_str());
  auto partitioner = GeneratePartitioner();
  GE_ASSERT_NOTNULL(partitioner, "[Generate][Partitioner] failed, graph[%s]", root_graph_->GetName().c_str());
  GE_ASSERT_GRAPH_SUCCESS(partitioner->Partition(), "[Call][Partition] failed of graph[%s].",
                          root_graph_->GetName().c_str());
  GE_ASSERT_GRAPH_SUCCESS(PostProcessGraph(), "[Call][PostProcessGraph] failed of graph[%s].",
                          root_graph_->GetName().c_str());
  return GRAPH_SUCCESS;
}

graphStatus FlowGraphPartitioner::DoPartition() {
  // 2.flow graph partition
  bool is_flow_graph_partitioned = false;
  GE_TRACE_START(FlowGraphPartition);
  TraceOwnerGuard guard1("GE", "FlowGraphPartitioner", root_graph_->GetName());
  GE_CHK_STATUS_RET(Partition(), "[Call][Partition] for Graph:%s by flow graph Failed", root_graph_->GetName().c_str());
  GE_COMPILE_TRACE_TIMESTAMP_END(FlowGraphPartition, "OptimizeSubgraph::FlowGraphPartition");
  GE_DUMP(root_graph_, "AfterFlowGraphPartition");
  GE_CHK_BOOL_RET_STATUS(AttrUtils::GetBool(root_graph_, ATTR_NAME_PARALLEL_SHARDED, is_flow_graph_partitioned),
                        PARAM_INVALID, "[Get][Attr] parallel partitioned flag on root graph:%s failed.",
                        root_graph_->GetName().c_str());
  if (!is_flow_graph_partitioned) {
    GELOGD("Do not need flow graph partition, graph %s.", root_graph_->GetName().c_str());
    return SUCCESS;
  }
  GE_CHK_STATUS_RET(GraphUtils::UnfoldSubgraph(root_graph_, nullptr), "[Call][UnfoldGraph] failed, graph[%s].",
                    root_graph_->GetName().c_str());
  GE_ASSERT_SUCCESS(SinkSubgraphsOwnerShipToPartitionGraph(root_graph_),
                    "[Sink][Subgraph] for graph:%s failed.", root_graph_->GetName().c_str());
  GE_CHK_GRAPH_STATUS_RET(root_graph_->TopologicalSorting(), "[Call][TopologicalSorting] failed, graph %s.",
                          root_graph_->GetName().c_str());
  return SUCCESS;
}

std::unique_ptr<GraphPartitioner> FlowGraphPartitioner::GeneratePartitioner() {
  GELOGI("Init default queue depth = %d, enqueue policy = %s, root_graph = %s.", graph_queue_depth_,
         graph_queue_policy_.c_str(), root_graph_->GetName().c_str());
  std::unique_ptr<BaseMergePolicy> merge_policy =
      MakeUnique<FlowGraphMergePolicy>(graph_queue_depth_, graph_queue_policy_);
  GE_ASSERT_NOTNULL(merge_policy, "[New][MergePolicy] failed, graph[%s].", root_graph_->GetName().c_str());
  std::unique_ptr<BaseSubgraphBuildPolicy> build_policy = MakeUnique<FlowGraphBuildPolicy>();
  GE_ASSERT_NOTNULL(build_policy, "[New][BuildPolicy] failed, graph[%s].", root_graph_->GetName().c_str());
  return partitioner_builder_.AppendMergePolicy(merge_policy)
                             .SetSubgraphBuilderPolicy(build_policy)
                             .Build(kFlowGraphName);
}
}  // namespace ge
