/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/utils/graph_utils.h"
#include "external/ge/ge_api_error_codes.h"
#include "framework/common/debug/log.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_partitioner.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/graph_slice/node_slicer.h"
#include "dflow/inc/data_flow/partition/graph_deployment_optimizer.h"

namespace ge {
namespace {
Status LinkControlDependency(
    const std::map<std::string, std::vector<std::vector<std::pair<std::string, uint32_t>>>> &sliced_nodes_dependencies,
    tp::LocalPartitionState &local_partition_state) {
  for (const auto &sliced_node_dependencies : sliced_nodes_dependencies) {
    for (size_t i = 0UL; i < sliced_node_dependencies.second.size(); ++i) {
      const std::string &current_node_name =
          sliced_node_dependencies.first + tp::kGraphSlicingSuffix + std::to_string(i);
      const auto &current_node = local_partition_state.GetSlicedNode(current_node_name);
      GE_CHECK_NOTNULL(current_node, "Not find node:%s in graph", current_node_name.c_str());
      if (sliced_node_dependencies.second[i].empty()) {
        GELOGD("Node[%s] has no control depend node", current_node_name.c_str());
        continue;
      }
      for (const auto &dependence : sliced_node_dependencies.second[i]) {
        const std::string &depend_node_name =
            dependence.first + tp::kGraphSlicingSuffix + std::to_string(dependence.second);
        const auto &depend_node = local_partition_state.GetSlicedNode(depend_node_name);
        GE_CHECK_NOTNULL(depend_node, " Not find node:%s in graph", depend_node_name.c_str());
        GE_CHK_GRAPH_STATUS_RET(
            GraphUtils::AddEdge(depend_node->GetOutControlAnchor(), current_node->GetInControlAnchor()),
            "Failed to add control edge, [%s]->[%s]", depend_node->GetNamePtr(), current_node->GetNamePtr());
        GELOGD("control edge added, [%s]->[%s]", depend_node->GetNamePtr(), current_node->GetNamePtr());
      }
    }
  }
  return SUCCESS;
}
}  // namespace

Status GraphDeploymentOptimizer::OptimizeByGraphSlicing(
    const std::vector<std::pair<NodePtr, tp::NodeSliceStrategy>> &nodes_sliced_infos,
    const ComputeGraphPtr &compute_graph) {
  std::map<std::string, std::vector<std::vector<std::pair<std::string, uint32_t>>>> sliced_nodes_dependencies;
  tp::LocalPartitionState local_partition_state;
  for (const auto &node_sliced_info : nodes_sliced_infos) {
    const auto &node = node_sliced_info.first;
    GE_CHECK_NOTNULL(node);
    if (node_sliced_info.second.size > 1U) {
      local_partition_state.RecordOriginalNodeSliced(node->GetName());
    }
  }
  for (const auto &node_sliced_info : nodes_sliced_infos) {
    const auto &node = node_sliced_info.first;
    GE_CHECK_NOTNULL(node);
    if (!node_sliced_info.second.dependencies.empty()) {
      sliced_nodes_dependencies.emplace(node->GetName(), node_sliced_info.second.dependencies);
    }
    tp::NodeSlicer node_slicer(node, node_sliced_info.second, &local_partition_state);
    GE_CHK_STATUS_RET(node_slicer.SliceNode(), "[%s] Failed to deploy node", node->GetNamePtr());
  }
  GE_CHK_STATUS_RET(LinkControlDependency(sliced_nodes_dependencies, local_partition_state),
                    "Link control dependence failed");
  for (const auto &node_sliced_info : nodes_sliced_infos) {
    if (node_sliced_info.second.size > 1) {
      compute_graph->RemoveNode(node_sliced_info.first);
    }
  }
  return SUCCESS;
}
}  // namespace ge
