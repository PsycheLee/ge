/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_GE_COMPILE_PNE_PARTITION_HETEROGENEOUS_PARTITION_HETEROGENEOUS_MERGE_POLICY_H_
#define D_GE_COMPILE_PNE_PARTITION_HETEROGENEOUS_PARTITION_HETEROGENEOUS_MERGE_POLICY_H_

#include "dflow/compiler/partition/base/merge_adjacent_policy.h"

namespace ge {
// This class merge clusters(on turn begin, only one node in cluster) into one or more clusters
// by identifying the engine attribute marked on the opDesc of the node.
class HeterogeneousMergePolicy : public MergeAdjacentPolicy {
 public:
  HeterogeneousMergePolicy() = default;
  ~HeterogeneousMergePolicy() override = default;

  // Define function on the begin of this merge turn
  graphStatus OnTurnBegin(const GraphPartitionerClusterDict &cluster_dict) override;

  // CanMerge + OnMergeCluster = TryMerge
  bool TryMerge(const NodesCluster &src, const NodesCluster &dst) override;
  std::string PolicyDebugString(const NodesCluster &cluster) override;
 private:
  // key: cluster, value: engine name
  std::unordered_map<const NodesCluster *, std::string> cluster_to_engine_;
};
}  // namespace ge
#endif  // D_GE_COMPILE_PNE_PARTITION_HETEROGENEOUS_PARTITION_HETEROGENEOUS_MERGE_POLICY_H_
