/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_BASE_GRAPH_PARTITION_MERGE_POLICY_H
#define D_BASE_GRAPH_PARTITION_MERGE_POLICY_H

#include "graph/compute_graph.h"
#include "graph/partition/graph_partitioner_cluster_dict.h"

namespace ge {
// policy of merge clusters
class BaseMergePolicy {
 public:
  BaseMergePolicy() = default;
  virtual ~BaseMergePolicy() = default;
  // define function on the begin of this merge turn
  virtual graphStatus OnTurnBegin(const GraphPartitionerClusterDict &cluster_dict) {
    (void) cluster_dict;
    return SUCCESS;
  }
  // CanMerge + OnMergeCluster = TryMerge
  virtual bool TryMerge(const NodesCluster &src, const NodesCluster &dst) = 0;
  virtual std::string PolicyDebugString(const NodesCluster &cluster) {
    (void) cluster;
    return "";
  }
};
} // namespace ge

#endif  // D_BASE_GRAPH_PARTITION_MERGE_POLICY_H
