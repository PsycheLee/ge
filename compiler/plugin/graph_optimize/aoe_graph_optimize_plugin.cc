/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "plugin/graph_optimize/aoe_graph_optimize_plugin.h"
#include "framework/common/ge_types.h"
namespace ge {
namespace {
const char_t kGenCustomDeployPlanFuncName[] = "GenCustomDeployPlan";
const char_t kGenCustomPipelineDeployPlanFuncName[] = "GenCustomPipelineDeployPlan";
const char_t kSuspendGraphSlicingFuncName[] = "SuspendGraphSlicing";
const char_t kGenDeployPlanFuncName[] = "GenDeployPlan";
const char_t kGraphSlicingFuncName[] = "GraphSlicingImplement";
const char_t kEngineParallelSlicingName[] = "EngineParallelSlicing";
using GraphParallelOptimizeFunc = Status (*)(const std::map<std::string, std::string> &, const GraphParallelOption &,
                                             ComputeGraphPtr &);
using SuspendGraphSlicingFunc = Status (*)(ComputeGraphPtr &);
using GraphSlicingFunc = Status (*)(const ComputeGraphPtr &);
using EngineParallelSlicingFunc = Status (*)(const ComputeGraphPtr &, const EngineParallelOption &);
}  // namespace

Status AoeGraphOptimizePlugin::GenCustomDeployPlan(const map<std::string, std::string> &input_options,
                                                   GraphParallelOption &graph_parallel_option, ComputeGraphPtr &graph) {
  return plugin_caller_.CallFunction<Status, GraphParallelOptimizeFunc>(
      kGenCustomDeployPlanFuncName, std::ref(input_options), std::ref(graph_parallel_option), std::ref(graph));
}

Status AoeGraphOptimizePlugin::GenCustomPipelineDeployPlan(const map<std::string, std::string> &input_options,
                                                           GraphParallelOption &graph_parallel_option,
                                                           ComputeGraphPtr &graph) const {
  // 待AOE提供实现
  (void)input_options;
  (void)graph_parallel_option;
  (void)graph;
  return SUCCESS;
}

Status AoeGraphOptimizePlugin::GenDeployPlan(const map<std::string, std::string> &input_options,
                                             GraphParallelOption &graph_parallel_option, ComputeGraphPtr &graph) {
  return plugin_caller_.CallFunction<Status, GraphParallelOptimizeFunc>(
      kGenDeployPlanFuncName, std::ref(input_options), std::ref(graph_parallel_option), std::ref(graph));
}

Status AoeGraphOptimizePlugin::SuspendGraphSlicing(ComputeGraphPtr &graph) {
  return plugin_caller_.CallFunction<Status, SuspendGraphSlicingFunc>(kSuspendGraphSlicingFuncName, std::ref(graph));
}

Status AoeGraphOptimizePlugin::GraphSlicing(const ComputeGraphPtr &graph) {
  return plugin_caller_.CallFunction<Status, GraphSlicingFunc>(kGraphSlicingFuncName, std::ref(graph));
}

Status AoeGraphOptimizePlugin::EngineParallelSlicing(const ComputeGraphPtr &graph,
                                                     const EngineParallelOption &engine_parallel_option) {
  return plugin_caller_.CallFunction<Status, EngineParallelSlicingFunc>(kEngineParallelSlicingName, std::ref(graph),
                                                                        std::ref(engine_parallel_option));
}
}  // namespace ge
