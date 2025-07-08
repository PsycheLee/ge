/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/model/flow_model_deploy_planner.h"

#include "external/graph/types.h"
#include "framework/common/util.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/ge_inner_error_codes.h"
#include "graph/utils/graph_utils.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"
#include "plugin/graph_optimize/aoe_graph_optimize_plugin.h"

namespace ge {
Status FlowModelDeployPlanner::GenDeployPlan(const std::map<std::string, std::string> &options,
                                             ComputeGraphPtr &compute_graph) const {
  GELOGI("GenDeployPlan for graph:%s.", compute_graph->GetName().c_str());
  std::map<std::string, std::string> parallel_options = options;
  ParallelOptionParser::Instance().GetOptions(parallel_options);
  GE_CHK_STATUS_RET_NOLOG(AutoGenDeployPlan(parallel_options, compute_graph));
  return SUCCESS;
}

Status FlowModelDeployPlanner::AutoGenDeployPlan(const std::map<std::string, std::string> &options,
                                                 ComputeGraphPtr &compute_graph) const {
  GELOGI("AutoGenDeployPlan for graph:%s.", compute_graph->GetName().c_str());
  auto &graph_parallel_option = ParallelOptionParser::Instance().MutableGraphParallelOption();
  GE_DUMP(compute_graph, "BeforeGenDeployPlan");
  const auto ret = AoeGraphOptimizePlugin().GenCustomDeployPlan(options, graph_parallel_option, compute_graph);
  if (ret == SUSPEND) {
    return SUSPEND;
  }
  GE_CHK_STATUS_RET(ret, "GenDeployPlan execute failed graph:%s.", compute_graph->GetName().c_str());
  return SUCCESS;
}

Status FlowModelDeployPlanner::SliceSuspendGraph(ComputeGraphPtr &compute_graph) const {
  GELOGI("SliceSuspendGraph for graph %s start", compute_graph->GetName().c_str());
  GE_DUMP(compute_graph, "BeforeSuspendGraphSlicing");
  GE_CHK_STATUS_RET(AoeGraphOptimizePlugin().SuspendGraphSlicing(compute_graph),
                    "Failed to invoke SliceSuspendGraph, graph: %s",
                    compute_graph->GetName().c_str());
  GELOGI("SliceSuspendGraph for graph %s ended successfully", compute_graph->GetName().c_str());
  return SUCCESS;
}

Status FlowModelDeployPlanner::SliceGraph(const ComputeGraphPtr &compute_graph) const {
  GELOGI("SliceGraph for graph %s start", compute_graph->GetName().c_str());
  GE_CHK_STATUS_RET(AoeGraphOptimizePlugin().GraphSlicing(compute_graph),
                    "Failed to invoke SliceGraph, graph: %s",
                    compute_graph->GetName().c_str());
  GELOGI("SliceGraph for graph %s ended successfully", compute_graph->GetName().c_str());
  return SUCCESS;
}
}  // namespace ge
