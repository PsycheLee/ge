/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "plugin/graph_optimize/graph_optimize_o2_strategy.h"
#include "plugin/graph_optimize/aoe_graph_optimize_plugin.h"
namespace ge {
Status GraphOptimizeO2Strategy::ParallelOptimize(const map<std::string, std::string> &input_info,
                                                 GraphParallelOption &graph_options, ComputeGraphPtr &graph) {
  return AoeGraphOptimizePlugin().GenCustomDeployPlan(input_info, graph_options, graph);
}

Status GraphOptimizeO2Strategy::InferInitGraph(GraphParallelOption &graph_options, ComputeGraphPtr &graph) {
  // unused
  (void)graph_options;
  return AoeGraphOptimizePlugin().SuspendGraphSlicing(graph);
}
}  // namespace ge
