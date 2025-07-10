/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_GRAPH_SLICE_SLICE_APPLIER_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_GRAPH_SLICE_SLICE_APPLIER_H_

#include "external/ge/ge_api_error_codes.h"
#include "graph/anchor.h"
#include "graph/node.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/graph_slice/local_partition_state.h"

namespace ge {
namespace tp {
class SliceApplier {
 public:
  SliceApplier(const NodePtr &orig_node, LocalPartitionState *partition_state);

  Status ApplySlicing(const NodePtr &node, const int32_t sliced_id, const size_t output_index,
                      const OutputSlicedRes &sliced_info);

 private:
  Status ApplyCommSteps(const OutDataAnchorPtr &input_anchor, const int32_t sliced_id,
                        const std::vector<InsertedNodeInfo> &inserted_nodes_info,
                        std::map<InsertedNodeInput, OutDataAnchorPtr> &step_outputs);
  Status ApplyCommTask(const std::vector<OutDataAnchorPtr> &src_anchors, const CommTask &comm_task,
                       const uint32_t inserted_node_id, NodePtr &output_node) const;

  Status HandleSlicedNodeOutput(const int32_t sliced_id, const size_t output_index,
                                const PeerOutNodeInfo &peer_out_node,
                                std::map<InsertedNodeInput, OutDataAnchorPtr> &step_outputs);

  Status HandleInsertedNodeInfo(const std::map<int32_t, const InsertedNodeInfo *> &ordered_comm_steps,
                                std::map<InsertedNodeInput, OutDataAnchorPtr> &step_outputs) const;

  static Status CheckParams(const OutputSlicedRes &sliced_info, bool &need_sliced);

  NodePtr orig_node_;
  LocalPartitionState *partition_state_;
};
}  // namespace tp
}  // namespace ge
#endif  // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_GRAPH_SLICE_SLICE_APPLIER_H_
