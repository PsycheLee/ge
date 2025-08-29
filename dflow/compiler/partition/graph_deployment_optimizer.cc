/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/inc/data_flow/partition/graph_deployment_optimizer.h"

namespace ge {
  Status GraphDeploymentOptimizer::OptimizeForAutoDeploy(const ComputeGraphPtr &compute_graph,
                                                         ComputeGraphPtr &optimized_graph) {
    (void)compute_graph;
    (void)optimized_graph;
    return SUCCESS;
  }
  Status GraphDeploymentOptimizer::OptimizeByRecomputation(const ComputeGraphPtr &graph) {
    (void)graph;
    return SUCCESS;
  }
  Status GraphDeploymentOptimizer::OptimizeByGraphSlicing(
      const std::vector<std::pair<NodePtr, tp::NodeSliceStrategy>> &nodes_sliced_infos,
      const ComputeGraphPtr &compute_graph) {
    (void)nodes_sliced_infos;
    (void)compute_graph;
    return SUCCESS;
  }
}  // namespace ge