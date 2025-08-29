/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_INC_FRAMEWORK_PNE_GRAPH_DEPLOYMENT_OPTIMIZER_H_
#define AIR_INC_FRAMEWORK_PNE_GRAPH_DEPLOYMENT_OPTIMIZER_H_

#include "framework/common/ge_inner_error_codes.h"
#include "graph/compute_graph.h"
#include "graph/parallelism/tensor_parallel_attrs.h"

// 本文件被aoe依赖，在aoe将相关功能下线后同步删除
namespace ge {
class GraphDeploymentOptimizer {
 public:
  static Status OptimizeForAutoDeploy(const ComputeGraphPtr &compute_graph, ComputeGraphPtr &optimized_graph);
  static Status OptimizeByRecomputation(const ComputeGraphPtr &graph);
  static Status OptimizeByGraphSlicing(const std::vector<std::pair<NodePtr, tp::NodeSliceStrategy>> &nodes_sliced_infos,
                                       const ComputeGraphPtr &compute_graph);
};
}  // namespace ge

#endif  // AIR_INC_FRAMEWORK_PNE_GRAPH_DEPLOYMENT_OPTIMIZER_H_