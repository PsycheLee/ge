/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_GE_COMPILE_PNE_PARTITION_PARALLEL_PARTITION_PIPELINE_MERGE_POLICY_H_
#define D_GE_COMPILE_PNE_PARTITION_PARALLEL_PARTITION_PIPELINE_MERGE_POLICY_H_

#include "graph/partition/merge_adjacent_policy.h"
namespace ge {
class ParallelPipelineMergePolicy : public MergeAdjacentPolicy {
 public:
  ParallelPipelineMergePolicy() = default;
  ~ParallelPipelineMergePolicy() override = default;
  // define function on the begin of this merge turn
  Status OnTurnBegin(const GraphPartitionerClusterDict &cluster_dict) override;
  // CanMerge + OnMergeCluster = TryMerge
  bool TryMerge(const NodesCluster &src, const NodesCluster &dst) override;
  std::string PolicyDebugString(const NodesCluster &cluster) override;
 private:
  int32_t GetNodesClusterIndex(const NodesCluster &cluster) const;
  // index is stage id, value is stage name
  std::vector<std::string> stage_name_array_;
  std::unordered_map<const NodesCluster*, int32_t> cluster_to_index_;
};
} // namespace ge
#endif  // D_GE_COMPILE_PNE_PARTITION_PARALLEL_PARTITION_PIPELINE_MERGE_POLICY_H_
