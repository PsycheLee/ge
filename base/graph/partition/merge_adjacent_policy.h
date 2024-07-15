/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_BASE_GRAPH_PARTITION_MERGE_ADJACENT_POLICY_H
#define D_BASE_GRAPH_PARTITION_MERGE_ADJACENT_POLICY_H

#include "graph/partition/base_merge_policy.h"
namespace ge {
class MergeAdjacentPolicy : public BaseMergePolicy {
 public:
  MergeAdjacentPolicy() = default;
  ~MergeAdjacentPolicy() override = default;
  // on the begin, record cluster min and max to rank
  graphStatus OnTurnBegin(const GraphPartitionerClusterDict &cluster_dict) override;
  // merge adjacent cluster
  bool TryMerge(const NodesCluster &src, const NodesCluster &dst) override;
  std::string PolicyDebugString(const NodesCluster &cluster) override {
    (void) cluster;
    return "";
  }
 private:
  std::unordered_map<const NodesCluster*, size_t> cluster_to_min_;
  std::unordered_map<const NodesCluster*, size_t> cluster_to_max_;
};
} // namespace ge
#endif  // D_BASE_GRAPH_PARTITION_MERGE_ADJACENT_POLICY_H
