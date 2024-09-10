/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/passes/feature/engine_parallel_slicing_pass.h"
#include "common/checker.h"
#include "plugin/graph_optimize/aoe_graph_optimize_plugin.h"

namespace ge {
EngineParallelSlicingPass::EngineParallelSlicingPass(EngineParallelOption option) : option_(std::move(option)) {
}

Status EngineParallelSlicingPass::Run(ComputeGraphPtr graph) {
  GE_CHK_STATUS_RET(AoeGraphOptimizePlugin().EngineParallelSlicing(graph, option_),
                    "Failed to invoke EngineParallelSlicing, graph: %s", graph->GetName().c_str());
  return SUCCESS;
}

REG_PASS_OPTION("EngineParallelSlicingPass").LEVELS(OoLevel::kO3);
}  // namespace ge
