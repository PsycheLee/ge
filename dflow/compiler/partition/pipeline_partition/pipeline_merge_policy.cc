/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/pipeline_partition/pipeline_merge_policy.h"
#include "graph/partition/graph_partitioner_cluster_dict.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/partition/partition_utils.h"
#include "graph/utils/op_type_utils.h"
#include "inc/common/checker.h"
#include "framework/common/types.h"
namespace ge {
namespace {
constexpr int32_t kInvalidSubModelIndex = -1;
constexpr char_t kAttrSubmodelIndex[] = "_submodel_index";
}  // namespace
graphStatus PipelineMergePolicy::OnTurnBegin(const GraphPartitionerClusterDict &cluster_dict) {
  // The code of "V1 control flow cluster, need merge to one Graph." was deleted during code reconstruction
  GE_ASSERT_GRAPH_SUCCESS(MergeAdjacentPolicy::OnTurnBegin(cluster_dict),
                          "[Call][MergeAdjacentPolicy::OnTurnBegin] failed.");
  // On turn begin, only one node in cluster
  std::set<int32_t> sub_models_index;
  for (const auto &cluster : cluster_dict.GetAllClusters()) {
    const auto node = cluster->Nodes().front();
    if ((OpTypeUtils::IsDataNode(node->GetType())) || (node->GetType() == NETOUTPUT)) {
      continue;  // Skip merge netoutput and data node
    }
    // Build struct cluster_to_sub_model_index_
    int32_t sub_model_index;
    GE_ASSERT_NOTNULL(node->GetOpDesc(), "[Check][Param] Input param op_desc not valid.");
    if (!AttrUtils::GetInt(node->GetOpDesc(), kAttrSubmodelIndex, sub_model_index)) {
      GELOGD("Op[%s] does not have attr:[%s].", node->GetName().c_str(), "_submodel_index");
      continue;
    }
    // Skip the duplicate cluster
    if (cluster_to_sub_model_index_.find(cluster.get()) != cluster_to_sub_model_index_.end()) {
      continue;
    }
    cluster_to_sub_model_index_.emplace(cluster.get(), sub_model_index);
    GELOGI("PipelineMergePolicy::OnTurnBegin Cluster[%s] size:[%zu] sub_model_index:[%d].",
           std::to_string(cluster->Id()).c_str(), cluster->Nodes().size(), sub_model_index);
    sub_models_index.emplace(sub_model_index);
  }
  return GRAPH_SUCCESS;
}

bool PipelineMergePolicy::TryMerge(const NodesCluster &src, const NodesCluster &dst) {
  // Check cycle
  bool can_merge = MergeAdjacentPolicy::TryMerge(src, dst);
  if (!can_merge) {
    GELOGD("There is a cycle between %zu and %zu.", src.Id(), dst.Id());
    return false;
  }
  // Check sub model index
  if ((GetNodesClusterIndex(&src) != kInvalidSubModelIndex) &&
      (GetNodesClusterIndex(&dst) != kInvalidSubModelIndex)) {
    return (GetNodesClusterIndex(&src) == GetNodesClusterIndex(&dst));
  }
  return false;
}

int32_t PipelineMergePolicy::GetNodesClusterIndex(const NodesCluster *cluster) const {
  const std::unordered_map<const NodesCluster *, int32_t>::const_iterator &cluster_iter =
      cluster_to_sub_model_index_.find(cluster);
  if (cluster_iter != cluster_to_sub_model_index_.end()) {
    return cluster_iter->second;
  }
  return kInvalidSubModelIndex;
}

std::string PipelineMergePolicy::PolicyDebugString(const NodesCluster &cluster) {
  const auto index = GetNodesClusterIndex(&cluster);
  if (index > 0) {
    return string("Pipeline_").append(std::to_string(index));
  }
  return "";
}
}  // namespace ge
