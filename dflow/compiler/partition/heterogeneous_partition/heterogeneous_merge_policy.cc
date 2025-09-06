/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/heterogeneous_partition/heterogeneous_merge_policy.h"
#include "dflow/compiler/partition/base/graph_partitioner_cluster_dict.h"
#include "common/checker.h"
#include "framework/common/types.h"
#include "graph/debug/ge_attr_define.h"
#include "dflow/compiler/partition/base/partition_utils.h"

namespace ge {
graphStatus HeterogeneousMergePolicy::OnTurnBegin(const GraphPartitionerClusterDict &cluster_dict) {
  GE_ASSERT_GRAPH_SUCCESS(MergeAdjacentPolicy::OnTurnBegin(cluster_dict),
                          "[Call][MergeAdjacentPolicy::OnTurnBegin] failed.");

  // on turn begin, only one node in cluster
  for (const auto &cluster : cluster_dict.GetAllClusters()) {
    const auto node = cluster->Nodes().front();
    if (node->GetType() == DATA) {
      continue;  // skip merge data node
    }
    string pne_engine;
    if (!AttrUtils::GetStr(node->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, pne_engine)) {
      GELOGI("Op[%s] does not have attr[%s].", node->GetOpDesc()->GetName().c_str(),
             ATTR_NAME_PROCESS_NODE_ENGINE_ID.c_str());
    }

    // init cluster_to_engine_
    if (cluster_to_engine_.find(cluster.get()) != cluster_to_engine_.end()) {
      continue;
    }
    cluster_to_engine_.emplace(cluster.get(), pne_engine);
    GELOGI("OnTurnBegin Cluster:[%zu] size:[%zu] pne_engine:[%s].",
           cluster->Id(),
           cluster->Nodes().size(),
           pne_engine.c_str());
  }

  return GRAPH_SUCCESS;
}

bool HeterogeneousMergePolicy::TryMerge(const NodesCluster &src, const NodesCluster &dst) {
  if (src.Nodes().front()->GetType() == DATA || src.Nodes().front()->GetType() == AIPPDATA) {
    GELOGD("Do not need to merge node:[%s], type:[%s].", src.Nodes().front()->GetName().c_str(),
           src.Nodes().front()->GetType().c_str());
    return false;
  }
  if (dst.Nodes().front()->GetType() == NETOUTPUT) {
    GELOGD("Do not need to merge node:[%s], type:[%s].", dst.Nodes().front()->GetName().c_str(),
           dst.Nodes().front()->GetType().c_str());
    return false;
  }
  // Check engine type
  if (cluster_to_engine_.at(&src) != cluster_to_engine_.at(&dst)) {
    GELOGD("The engine type is different between %zu and %zu.", src.Id(), dst.Id());
    return false;
  }
  // Check cycle
  bool can_merge = MergeAdjacentPolicy::TryMerge(src, dst);
  if (!can_merge) {
    GELOGD("There is a cycle between %zu and %zu.", src.Id(), dst.Id());
    return false;
  }
  GELOGD("Success merge cluster from %zu to %zu.", src.Id(), dst.Id());
  return true;
}

std::string HeterogeneousMergePolicy::PolicyDebugString(const NodesCluster &cluster) {
  if (cluster_to_engine_.count(&cluster) != 0) {
    string pne_engine = "ENGINE[";
    pne_engine.append(cluster_to_engine_.at(&cluster));
    pne_engine.append("]Cluster[");
    pne_engine.append(std::to_string(cluster.Id()));
    pne_engine.append("]");
    return pne_engine;
  }
  GELOGD("no engine attr is set for the clusterId:[%zu]", cluster.Id());
  return "";
}
}  // namespace ge
