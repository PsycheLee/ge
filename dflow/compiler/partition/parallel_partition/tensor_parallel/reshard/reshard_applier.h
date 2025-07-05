/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_RESHARD_APPLIER_H_
#define AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_RESHARD_APPLIER_H_

#include "external/ge/ge_api_error_codes.h"
#include "graph/anchor.h"
#include "graph/node.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/partition_state.h"

namespace ge {
namespace tp {
class ReshardApplier {
 public:
  ReshardApplier(const DeviceIndex *device_index, std::string graph_name, PartitionState *partition_state);

  Status ApplyReshard(const NodePtr &node,
                      const size_t output_index,
                      const OutputReshardRes &reshard_info);
 private:
  Status ApplyCommSteps(const OutDataAnchorPtr &input_anchor,
                        const std::vector<CommStep> &comm_steps,
                        std::map<CommStepInput, std::map<DeviceIndex, OutDataAnchorPtr>> &step_outputs);
  Status ApplyCommStep(const OutDataAnchorPtr &input_anchor,
                       const CommStep &comm_step,
                       std::map<CommStepInput, std::map<DeviceIndex, OutDataAnchorPtr>> &step_outputs);
  Status ApplyCommTask(const std::vector<OutDataAnchorPtr> &src_anchors,
                       const CommStep &comm_step,
                       NodePtr &output_node);
  void HandleStepOut(const NodePtr &node,
                     const std::map<CommStepInput, std::map<DeviceIndex, OutDataAnchorPtr>> &step_outputs,
                     const std::set<int32_t> &leaf_step_ids,
                     std::set<NodePtr> &reshard_leaf_nodes) const;
  static Status CheckSrcAnchors(const std::vector<OutDataAnchorPtr> &src_anchors,
                                ComputeGraphPtr &compute_graph);
  static Status CheckParams(const OutputReshardRes &reshard_info,
                            bool &need_reshard,
                            std::set<int32_t> &leaf_step_ids);

  const DeviceIndex *device_index_;
  std::string original_graph_name_;
  PartitionState *partition_state_;
};
}  // namespace tp
}  // namespace ge
#endif // AIR_COMPILER_PNE_PARTITION_PARALLEL_PARTITION_TENSOR_PARALLEL_RESHARD_RESHARD_APPLIER_H_
