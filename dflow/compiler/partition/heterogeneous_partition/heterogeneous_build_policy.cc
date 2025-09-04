/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/heterogeneous_partition/heterogeneous_build_policy.h"
#include "framework/common/debug/ge_log.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/op_type_utils.h"
#include "dflow/compiler/partition/base/partition_utils.h"
#include "dflow/inc/data_flow/model/pne_model.h"

namespace ge {
bool HeterogeneousBuildPolicy::IsNeedBuildSubgraph(const NodesClusterPtr &cluster) const {
  if (cluster->Nodes().empty()) {
    return false;
  }
  // as from nodes merge to the end of to nodes, the minimum topological order is at the end of cluster nodes
  const auto &node = cluster->Nodes().back();
  if ((PartitionUtils::IsOutNode(node)) || OpTypeUtils::IsDataNode(node->GetType())) {
    GELOGD("Back node[%s], type[%s], do not need build subgraph, cluster id[%zu].",
           node->GetName().c_str(),
           node->GetType().c_str(),
           cluster->Id());
    return false;
  }
  GELOGD("Back node[%s], type[%s], need build subgraph, cluster id[%zu].",
         node->GetName().c_str(),
         node->GetType().c_str(),
         cluster->Id());
  return true;
}

std::string HeterogeneousBuildPolicy::GetPneEngineName(const NodesClusterPtr &cluster) const {
  std::string pne_engine;
  for (const auto &node : cluster->Nodes()) {
    if (node->GetType() != DATA && node->GetType() != NETOUTPUT) {
      if (!AttrUtils::GetStr(node->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, pne_engine)) {
        GELOGD("[Get][PneEngineName] empty, node name[%s].", node->GetName().c_str());
      }
      return pne_engine;
    }
  }
  GELOGW("[Get][PneEngineName] empty, cluster name[%s]", cluster->DebugString().c_str());
  return pne_engine;
}

std::string HeterogeneousBuildPolicy::GetSubgraphName(const NodesClusterPtr &cluster) const {
  string pne_engine = GetPneEngineName(cluster);
  pne_engine = pne_engine.empty() ? PNE_ID_NPU : pne_engine;
  return "HeterEngine_" + pne_engine + "_" + std::to_string(cluster->Id());
}
}  // namespace ge
