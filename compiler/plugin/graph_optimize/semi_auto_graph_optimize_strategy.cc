/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "plugin/graph_optimize/semi_auto_graph_optimize_strategy.h"
#include "common/plugin/ge_util.h"
#include "framework/common/debug/log.h"
#include "plugin/graph_optimize/aoe_graph_optimize_plugin.h"
#include "plugin/graph_optimize/graph_optimize_o1_strategy.h"
#include "plugin/graph_optimize/graph_optimize_o2_strategy.h"
namespace ge {
namespace {
constexpr char_t kOptLevelO1[] = "O1";  // choose DP algorithm, default in semi-auto mode
constexpr char_t kOptLevelO2[] = "O2";  // choose ILP algorithm, default in auto mode
}  // namespace
std::unique_ptr<SemiAutoGraphOptimizeStrategy> SemiAutoGraphOptimizeStrategy::Create(const std::string &opt_level) {
  std::unique_ptr<SemiAutoGraphOptimizeStrategy> instance;
  if (opt_level == kOptLevelO1) {
    instance = MakeUnique<GraphOptimizeO1Strategy>();
  } else if ((opt_level == kOptLevelO2) || opt_level.empty()) {
    instance = MakeUnique<GraphOptimizeO2Strategy>();
  } else {
    GELOGE(FAILED, "Create instance failed, unsupported opt level = %s.", opt_level.c_str());
    REPORT_INNER_ERROR("E19999", "Create instance failed, unsupported opt level = %s.", opt_level.c_str());
  }
  return instance;
}

Status SemiAutoGraphOptimizeStrategy::PipelineOptimize(const map<std::string, std::string> &input_info,
                                                       GraphParallelOption &graph_options, ComputeGraphPtr &graph) {
  return AoeGraphOptimizePlugin().GenCustomPipelineDeployPlan(input_info, graph_options, graph);
}
}  // namespace ge
