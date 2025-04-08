/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_ADAPTION_COMPLETE_ASC_IO_INDEX_H
#define CANN_GRAPH_ENGINE_ADAPTION_COMPLETE_ASC_IO_INDEX_H

#include "common/checker.h"
#include "post_process/post_process_util.h"
#include "ascir_ops.h"
#include "graph/debug/ge_attr_define.h"

namespace ge {
namespace asc_adapt {
inline Status SetDataIndex(const NodePtr &data_node, int64_t index) {
  GE_ASSERT_NOTNULL(data_node);
  GE_ASSERT_NOTNULL(data_node->GetOpDesc());
  const auto &attr = data_node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(attr);
  auto *data_attr = dynamic_cast<AscDataIrAttrDef *>(attr->ir_attr.get());
  GE_ASSERT_NOTNULL(data_attr);
  GE_ASSERT_SUCCESS(data_attr->SetIndex(index));
  GELOGD("node: %s(%s) set index=%ld.", data_node->GetNamePtr(), data_node->GetType().c_str(), index);
  return SUCCESS;
}

inline Status SetOutputIndex(const NodePtr &output_node, int64_t index) {
  GE_ASSERT_NOTNULL(output_node);
  GE_ASSERT_NOTNULL(output_node->GetOpDesc());
  const auto &attr = output_node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
  GE_ASSERT_NOTNULL(attr);
  auto *output_attr = dynamic_cast<ascir_op::Output::AscOutputIrAttrDef *>(attr->ir_attr.get());
  GE_ASSERT_NOTNULL(output_attr);
  GE_ASSERT_SUCCESS(output_attr->SetIndex(index));
  GELOGD("node: %s(%s) set output index=%ld.", output_node->GetNamePtr(), output_node->GetType().c_str(), index);
  return SUCCESS;
}

inline Status UpdateFusedAscBackendInputIndex(const ComputeGraphPtr &fused_compute_graph) {
  /**
   * update input data node index in FusedAscBackend:
   * step 1: find input data node link to AscBackends
   * step 2: update AscGraph data node index by anchor i
   */
  for (const auto &input_node : fused_compute_graph->GetInputNodes()) {
    for (const auto &out_data_anchor : input_node->GetAllOutDataAnchors()) {
      GE_ASSERT_NOTNULL(out_data_anchor);
      for (const auto &peer_in_data_anchor : out_data_anchor->GetPeerInDataAnchors()) {
        GE_ASSERT_NOTNULL(peer_in_data_anchor);
        int32_t node_index = peer_in_data_anchor->GetIdx();
        const auto &asc_node = peer_in_data_anchor->GetOwnerNode();
        GE_ASSERT_NOTNULL(asc_node);
        GE_ASSERT_TRUE(asc_node->GetType() == kAscBackendType,
                       "peer out node:%s(%s) of input node:%s(%s) on FusedAscBackend subgraph is not AscBackend node",
                       asc_node->GetNamePtr(), asc_node->GetType().c_str(), input_node->GetNamePtr(),
                       input_node->GetType().c_str());
        const auto *sub_auto_fuse_attr = BackendUtils::GetNodeAutoFuseAttr(asc_node);
        GE_ASSERT_NOTNULL(sub_auto_fuse_attr);
        auto &sub_asc_graph = sub_auto_fuse_attr->GetAscGraph();
        GE_ASSERT_NOTNULL(sub_asc_graph);
        GE_ASSERT_TRUE((node_index >= 0) && (static_cast<size_t>(node_index) <
                                             AscGraphUtils::GetComputeGraph(*(sub_asc_graph))->GetInputNodes().size()),
                       "peer_in_data_anchor idx=%d is over peer_in_data_anchors size %d", node_index,
                       out_data_anchor->GetPeerInDataAnchors().size());
        auto sub_data_node = AscGraphUtils::GetComputeGraph(*(sub_asc_graph))->GetInputNodes().at(node_index);
        int64_t index = -1;
        AttrUtils::GetInt(input_node->GetOpDesc(), ATTR_NAME_PARENT_NODE_INDEX, index);
        GE_ASSERT_SUCCESS(SetDataIndex(sub_data_node, index));
      }
    }
  }
  return SUCCESS;
}

inline Status UpdateFusedAscBackendOutputIndex(const ComputeGraphPtr &fused_compute_graph) {
  /**
   * update output node index in FusedAscBackend:
   * step 1: find netoutput node in anchor index link to AscBackend
   * step 2: find out anchor through in anchor and eliminating duplicates
   * step 3: update AscGraph output node index by anchor id
   */
  const auto netoutput = fused_compute_graph->GetOrUpdateNetOutputNode();
  GE_ASSERT_NOTNULL(netoutput);
  std::vector<OutDataAnchorPtr> out_data_anchors;
  for (const auto &netoutput_in_anchor : netoutput->GetAllInDataAnchors()) {
    GE_ASSERT_NOTNULL(netoutput_in_anchor);
    const auto &netoutput_peer_out_anchor = netoutput_in_anchor->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(netoutput_peer_out_anchor);
    out_data_anchors.push_back(netoutput_peer_out_anchor);
  }

  // Eliminate Duplicates
  RemoveDuplicates(out_data_anchors);

  // set index
  int64_t index = -1;
  for (const auto &out_anchor : out_data_anchors) {
    GE_ASSERT_NOTNULL(out_anchor);
    auto asc_node = out_anchor->GetOwnerNode();
    GE_ASSERT_NOTNULL(asc_node);
    auto autofuse_attr = BackendUtils::GetNodeAutoFuseAttr(asc_node);
    GE_ASSERT_NOTNULL(autofuse_attr);
    auto outputs = GetInterAttrs(autofuse_attr).fused_subgraph_outputs;

    // Eliminate Duplicates
    RemoveDuplicates(outputs);
    GELOGD("out anchor owner node: %s(%s), outputs size after eliminate duplicates is %zu", asc_node->GetNamePtr(),
           asc_node->GetType().c_str(), outputs.size());
    auto idx = out_anchor->GetIdx();
    GE_ASSERT_TRUE((idx >= 0) && (static_cast<size_t>(idx) < outputs.size()),
                   "netoutput_peer_out_anchor idx=%d is over fused_subgraph_outputs size %zu", idx, outputs.size());
    GE_ASSERT_SUCCESS(SetOutputIndex(outputs[idx], ++index));
  }
  return SUCCESS;
}

inline Status CompleteAscIoIndex(AscGraph &asc_graph, const NodePtr &asc_node) {
  // asc graph输入输出index值对应设置
  int64_t index = -1;
  auto input_nodes = asc_graph.GetInputNodes();
  for (const auto &input_node : input_nodes) {
    if (input_node->GetType() != kDataType) {
      GELOGW("input_node %s(%s) is not data type", input_node->GetNamePtr(), input_node->GetType().c_str());
      continue;
    }
    // data添加index
    GE_ASSERT_SUCCESS(SetDataIndex(input_node, ++index));
  }
  auto &inter_attrs = GetInterAttrs(BackendUtils::GetNodeAutoFuseAttr(asc_node));
  auto output_nodes = inter_attrs.fused_subgraph_outputs;

  // Eliminate Duplicates
  RemoveDuplicates(output_nodes);

  index = -1;
  for (const auto &output_node : output_nodes) {
    if (output_node->GetType() != kOutputType) {
      GELOGW("output_node %s(%s) is not output type.", output_node->GetNamePtr(), output_node->GetType().c_str());
      continue;
    }
    // output添加index
    GE_ASSERT_SUCCESS(SetOutputIndex(output_node, ++index));
  }
  return SUCCESS;
}

inline Status UpdateIndexForFusedAscBackendNode(const ComputeGraphPtr &ge_or_fused_asc_backend_graph) {
  for (const auto &node : ge_or_fused_asc_backend_graph->GetDirectNode()) {
    if (node->GetType() != kFusedAscBackendType) {
      continue;
    }
    GELOGI("FusedAscBackend node(%s), type:%s.", node->GetName().c_str(), node->GetType().c_str());
    const auto *attr = BackendUtils::GetNodeAutoFuseAttr(node);
    GE_ASSERT_NOTNULL(attr);
    auto &fused_compute_graph = attr->GetFuseComputeGraph();
    GE_ASSERT_NOTNULL(fused_compute_graph);
    GE_ASSERT_SUCCESS(UpdateFusedAscBackendInputIndex(fused_compute_graph));
    GE_ASSERT_SUCCESS(UpdateFusedAscBackendOutputIndex(fused_compute_graph));
  }
  return SUCCESS;
}

inline Status CompleteIndexAttrForAscGraph(const ComputeGraphPtr &ge_or_fused_asc_backend_graph) {
  GE_ASSERT_SUCCESS(ProcessAscBackendNodes(ge_or_fused_asc_backend_graph, CompleteAscIoIndex, "complete_asc_io_index"));

  // 针对FusedAscBackendNode节点，同步其子图data节点index至图上其余AscBackend节点的AscGraph
  GE_ASSERT_SUCCESS(UpdateIndexForFusedAscBackendNode(ge_or_fused_asc_backend_graph));
  return SUCCESS;
}
}  // namespace asc_adapt
}  // namespace ge
#endif  // CANN_GRAPH_ENGINE_ADAPTION_COMPLETE_ASC_IO_INDEX_H
