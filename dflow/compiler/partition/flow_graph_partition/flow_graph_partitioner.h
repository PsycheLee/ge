/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_GE_COMPILE_PNE_PARTITION_FLOW_GRAPH_PARTITIONER_H
#define D_GE_COMPILE_PNE_PARTITION_FLOW_GRAPH_PARTITIONER_H

#include "dflow/compiler/partition/base/graph_partitioner.h"
#include "dflow/compiler/partition/base/graph_partitioner_builder.h"
#include "dflow/compiler/partition/flow_graph_partition/flow_graph_merge_policy.h"
#include "dflow/compiler/partition/flow_graph_partition/flow_graph_build_policy.h"
namespace ge {
class FlowGraphPartitioner {
 public:
  explicit FlowGraphPartitioner(const ComputeGraphPtr &graph) : root_graph_(graph), partitioner_builder_(graph) {
    graph_queue_depth_ = kDefaultFifoDepth;
    graph_queue_policy_ = kDefaultEnqueuePolicy;
    (void)ge::AttrUtils::GetInt(root_graph_, ATTR_NAME_FLOW_ATTR_DEPTH, graph_queue_depth_);
    (void)ge::AttrUtils::GetStr(root_graph_, ATTR_NAME_FLOW_ATTR_ENQUEUE_POLICY, graph_queue_policy_);
  }
  graphStatus Partition();
  graphStatus DoPartition();
  static graphStatus SupplementFlowAttr(const ComputeGraphPtr &root_graph);
 private:
  std::unique_ptr<GraphPartitioner> GeneratePartitioner();
  bool IsPartitionNeeded() const;
  graphStatus PreProcessGraph();
  graphStatus CheckAlignAttr() const;
  graphStatus PostProcessGraph();

  static graphStatus SupplementNodeFlowAttr(const NodePtr &node);
  static graphStatus SupplementMismatchEdge(const DataAnchorPtr &peer_out_anchor, const NodePtr &node,
                                            GeTensorDescPtr &in_tensor, const int32_t def_fifo_depth,
                                            const std::string &def_enqueue_policy);

  // post process
  // set flow attribute and queue attribute to PartitionedCall
  graphStatus AddPartitionedCallInputDescAttr(const ComputeGraphPtr &graph) const;
  graphStatus AddPartitionedCallOutputDescAttr(const ComputeGraphPtr &graph) const;
  graphStatus AddFlowAttrToParentNode(const ComputeGraphPtr &graph) const;

  const ge::ComputeGraphPtr root_graph_;
  GraphPartitionerBuilder partitioner_builder_;
  int32_t graph_queue_depth_;
  std::string graph_queue_policy_;
};
}  // namespace ge

#endif  // D_GE_COMPILE_PNE_PARTITION_FLOW_GRAPH_PARTITIONER_H
