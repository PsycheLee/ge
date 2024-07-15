/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_GRAPH_SLICE_LOCAL_PARTITION_STATE_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_GRAPH_SLICE_LOCAL_PARTITION_STATE_H_

#include "graph/node.h"
#include "graph/parallelism/tensor_parallel_attrs.h"

namespace ge {
namespace tp {
using NodeIo = std::pair<std::string, uint32_t>;
class LocalNodeConnections {
 public:
  Status GetSourceInput(const NodeIo &orig_dst_node_input, const NodeIo &dst_node_input, NodeIo &src_node_output) const;

  Status RecordNodeConnection(const NodeIo &src_node, const NodeIo &dst_node);

  Status RecordSlicedNodeConnection(const NodeIo &src_node, const NodeIo &dst_node);

  void RemoveNodeConnection(const NodeIo &dst_node);

  static std::string ToString(const NodeIo &node_io);

 private:
  static Status DoAddConnection(const NodeIo &src_node, const NodeIo &dst_node, std::map<NodeIo, NodeIo> &connections);

  std::map<NodeIo, NodeIo> orig_connections_;
  mutable std::map<NodeIo, NodeIo> sliced_connections_;
};

class LocalPartitionState {
 public:
  Status GetSourceNodeAndOutputIndex(const std::string &orig_name, const std::string &name, uint32_t input_index,
                                     NodePtr &src_node, uint32_t &output_index);
  ComputeGraphPtr GetLocalGraph() const {
    return local_graph_;
  }

  void RecordOriginalNodeSliced(const std::string &orig_node_name) {
    (void)sliced_orig_nodes_.insert(orig_node_name);
  }

  NodePtr GetSlicedNode(const std::string &node_name);

  bool IsOriginalNodeSliced(const std::string &orig_node_name);

 private:
  friend class NodeSlicer;
  friend class SliceApplier;
  ComputeGraphPtr local_graph_ = nullptr;
  LocalNodeConnections node_connections_;
  std::unordered_map<std::string, NodePtr> all_nodes_;
  std::set<std::string> sliced_orig_nodes_;
  std::map<uint32_t, std::string> inserted_nodes_id_to_type_;
  std::set<PeerOutNodeInfo> all_sliced_node_out_info;
};
}  // namespace tp
}  // namespace ge

#endif  // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_GRAPH_SLICE_LOCAL_PARTITION_STATE_H_
