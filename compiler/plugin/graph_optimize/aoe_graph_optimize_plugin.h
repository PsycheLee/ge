/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_COMPILE_PLUGIN_AOE_GRAPH_OPTIMIZE_PLUGIN_H
#define D_COMPILE_PLUGIN_AOE_GRAPH_OPTIMIZE_PLUGIN_H

#include <mutex>
#include "graph/compute_graph.h"
#include "external/ge_common/ge_api_types.h"
#include "graph/parallelism/graph_parallel_option.h"
#include "common/plugin/plugin_caller.h"

namespace ge {
class AoeGraphOptimizePlugin {
 public:
  AoeGraphOptimizePlugin() : plugin_caller_("libauto_deploy.so") {}
  ~AoeGraphOptimizePlugin() = default;
  // semi auto deploy tp/ts/offload func
  Status GenCustomDeployPlan(const std::map<std::string, std::string> &input_options,
                                   GraphParallelOption &graph_parallel_option, ComputeGraphPtr &graph);
  // semi auto pipe stage func
  Status GenCustomPipelineDeployPlan(const std::map<std::string, std::string> &input_options,
                                     GraphParallelOption &graph_parallel_option, ComputeGraphPtr &graph) const;
  // auto deploy graph infer func(including tp/ts/offload/pipe stage)
  Status GenDeployPlan(const std::map<std::string, std::string> &input_options,
                       GraphParallelOption &graph_parallel_option, ComputeGraphPtr &graph);
  // init graph infer func
  Status SuspendGraphSlicing(ComputeGraphPtr &graph);
  // graph slice infer func
  Status GraphSlicing(const ComputeGraphPtr &graph);
  // graph slice infer func
  Status EngineParallelSlicing(const ComputeGraphPtr &graph, const EngineParallelOption &engine_parallel_option);
 private:
  PluginCaller plugin_caller_;
};
}  // namespace ge

#endif  // D_COMPILE_PLUGIN_AOE_GRAPH_OPTIMIZE_PLUGIN_H
