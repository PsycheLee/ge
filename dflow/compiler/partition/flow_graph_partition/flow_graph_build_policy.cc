/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/flow_graph_partition/flow_graph_build_policy.h"

namespace ge {
bool FlowGraphBuildPolicy::IsNeedBuildSubgraph(const NodesClusterPtr &cluster) const {
  if (cluster->Nodes().empty()) {
    return false;
  }
  const auto &node = cluster->Nodes().front();
  if ((node->GetOpDesc()->GetType() == NETOUTPUT) ||
      (node->GetOpDesc()->GetType() == DATA)) {
    return false;
  }
  return true;
}

std::string FlowGraphBuildPolicy::GetSubgraphName(const NodesClusterPtr &cluster) const {
  return "FlowGraph" + std::to_string(cluster->Id());
}
}  // namespace ge
