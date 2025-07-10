/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/graph_slice/local_partition_state.h"
#include "common/checker.h"
#include "common/plugin/ge_util.h"
#include "common/util/mem_utils.h"
#include "graph/compute_graph.h"
#include "graph/debug/ge_attr_define.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"

namespace ge {
namespace tp {
Status LocalNodeConnections::RecordNodeConnection(const NodeIo &src_node, const NodeIo &dst_node) {
  GE_ASSERT_SUCCESS(DoAddConnection(src_node, dst_node, orig_connections_), "Failed to add original connection");
  GELOGD("[%s] -> [%s] original node connection added", ToString(src_node).c_str(), ToString(dst_node).c_str());
  return SUCCESS;
}

Status LocalNodeConnections::RecordSlicedNodeConnection(const NodeIo &src_node, const NodeIo &dst_node) {
  GE_ASSERT_SUCCESS(DoAddConnection(src_node, dst_node, sliced_connections_), "Failed to add sliced connection");
  GELOGD("[%s] -> [%s] sliced node connection added", ToString(src_node).c_str(), ToString(dst_node).c_str());
  return SUCCESS;
}

Status LocalNodeConnections::DoAddConnection(const NodeIo &src_node, const NodeIo &dst_node,
                                             std::map<NodeIo, NodeIo> &connections) {
  if (connections.emplace(dst_node, src_node).second) {
    GELOGD("Connection added: [%s] -> [%s]", ToString(src_node).c_str(), ToString(dst_node).c_str());
    return SUCCESS;
  }

  if (connections[dst_node] == src_node) {
    GELOGD("Connection already exists: [%s] -> [%s]", ToString(src_node).c_str(), ToString(dst_node).c_str());
    return SUCCESS;
  }

  GELOGE(INTERNAL_ERROR, "Failed to add connection [%s] -> [%s], already has input [%s]", ToString(src_node).c_str(),
         ToString(dst_node).c_str(), ToString(connections[dst_node]).c_str());
  return INTERNAL_ERROR;
}

void LocalNodeConnections::RemoveNodeConnection(const NodeIo &dst_node) {
  GELOGD("[%s] -> [%s] sliced node connection removed", ToString(orig_connections_[dst_node]).c_str(),
         ToString(dst_node).c_str());
  orig_connections_.erase(dst_node);
}

Status LocalNodeConnections::GetSourceInput(const NodeIo &orig_dst_node_input, const NodeIo &dst_node_input,
                                            NodeIo &src_node_output) const {
  std::map<NodeIo, NodeIo>::const_iterator it = sliced_connections_.find(dst_node_input);
  if (it == sliced_connections_.cend()) {
    GELOGD("[%s] input was not sliced", ToString(dst_node_input).c_str());
    // not sliced
    it = orig_connections_.find(orig_dst_node_input);
    GE_ASSERT_TRUE(it != orig_connections_.cend(), "[%s] src input node found", ToString(orig_dst_node_input).c_str());
  }
  src_node_output = it->second;
  return SUCCESS;
}

std::string LocalNodeConnections::ToString(const NodeIo &node_io) {
  return node_io.first + ":" + std::to_string(node_io.second);
}

Status LocalPartitionState::GetSourceNodeAndOutputIndex(const std::string &orig_name, const std::string &name,
                                                        uint32_t input_index, NodePtr &src_node,
                                                        uint32_t &output_index) {
  const NodeIo dst_node_io{name, input_index};
  const NodeIo orig_dst_node_io{orig_name, input_index};
  NodeIo src_node_io{};
  GE_ASSERT_SUCCESS(node_connections_.GetSourceInput(orig_dst_node_io, dst_node_io, src_node_io),
                    "[%s] Failed to get source input", LocalNodeConnections::ToString(dst_node_io).c_str());
  src_node = all_nodes_[src_node_io.first];
  GE_ASSERT_NOTNULL(src_node, "Failed to find node, name = %s", src_node_io.first.c_str());
  GELOGD("Got source node = %s, dst node io = %s", src_node->GetName().c_str(),
         LocalNodeConnections::ToString(dst_node_io).c_str());
  output_index = src_node_io.second;
  return SUCCESS;
}

bool LocalPartitionState::IsOriginalNodeSliced(const std::string &orig_node_name) {
  return sliced_orig_nodes_.find(orig_node_name) != sliced_orig_nodes_.cend();
}

NodePtr LocalPartitionState::GetSlicedNode(const string &node_name) {
  return all_nodes_[node_name];
}
}  // namespace tp
}  // namespace ge
