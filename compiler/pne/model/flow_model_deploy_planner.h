/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_GRAPH_PNE_MODEL_FLOW_MODEL_DEPLOY_PLANNER_H_
#define AIR_COMPILER_GRAPH_PNE_MODEL_FLOW_MODEL_DEPLOY_PLANNER_H_

#include <map>
#include <mutex>
#include "graph/compute_graph.h"
#include "graph/parallelism/graph_parallel_option.h"
#include "external/ge/ge_api_types.h"

namespace ge {
class FlowModelDeployPlanner {
 public:
  Status GenDeployPlan(const std::map<std::string, std::string> &options, ComputeGraphPtr &compute_graph) const;
  Status SliceSuspendGraph(ComputeGraphPtr &compute_graph) const;
  Status SliceGraph(const ComputeGraphPtr &compute_graph) const;

 private:
  Status AutoGenDeployPlan(const std::map<std::string, std::string> &options, ComputeGraphPtr &compute_graph) const;
};

using FlowModelDeployPlannerPtr = std::shared_ptr<FlowModelDeployPlanner>;
}  // namespace ge
#endif  // AIR_COMPILER_GRAPH_PNE_MODEL_FLOW_MODEL_DEPLOY_PLANNER_H_
