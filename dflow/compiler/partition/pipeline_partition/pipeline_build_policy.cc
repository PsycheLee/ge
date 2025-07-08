/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/pipeline_partition/pipeline_build_policy.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/op_type_utils.h"

namespace ge {
bool PipelineBuildPolicy::IsNeedBuildSubgraph(const NodesClusterPtr &cluster) const {
  if (cluster->Nodes().empty()) {
    return false;
  }
  const auto &node = cluster->Nodes().front();
  if ((node->GetOpDesc()->GetType() == NETOUTPUT) || (OpTypeUtils::IsDataNode(node->GetType()))) {
    return false;
  }
  return true;
}

std::string PipelineBuildPolicy::GetSubgraphName(const NodesClusterPtr &cluster) const {
  return "Pipeline" + std::to_string(cluster->Id());
}
}  // namespace ge
