/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_BASE_GRAPH_PARTITION_SUBGRAPH_BUILDER_POLICY_H
#define D_BASE_GRAPH_PARTITION_SUBGRAPH_BUILDER_POLICY_H

#include "graph/partition/nodes_cluster.h"

namespace ge {
enum class PartitionSubgraphType {
  kDefaultSubgraph = 0,
  kSubgraphForOptimization,
  kUnsupportSubgraphType
};
// policy of build subgraphs
class BaseSubgraphBuildPolicy {
 public:
  BaseSubgraphBuildPolicy(const PartitionSubgraphType subgraph_type, const bool need_merge_inputs)
      : subgraph_type_(subgraph_type),
        need_merge_inputs_(need_merge_inputs) {}
  virtual ~BaseSubgraphBuildPolicy() = default;
  virtual bool IsNeedBuildSubgraph(const NodesClusterPtr &cluster) const {
    (void) cluster;
    return true;
  }
  // 生成子图名的策略
  virtual std::string GetSubgraphName(const NodesClusterPtr &cluster) const = 0;
  bool NeedMergeInputs() const {
    return need_merge_inputs_;
  }
  PartitionSubgraphType GetSubgraphType() const {
    return subgraph_type_;
  }
 private:
  PartitionSubgraphType subgraph_type_;
  bool need_merge_inputs_;
};
}  // namespace ge

#endif  // D_BASE_SUBGRAPH_BUILDER_POLICY_H
