/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/


#include "autofuser.h"
#include "ge_common/ge_api_error_codes.h"
#include "graph/debug/ge_attr_define.h"
#include "common/checker.h"
#include "graph/utils/graph_utils.h"
#include "operator_reg.h"

namespace ge {
REG_OP(AscBackend)
    .DYNAMIC_INPUT(inputs, TensorType::ALL())
    .DYNAMIC_OUTPUT(outputs, TensorType::ALL())
    .OP_END_FACTORY_REG(AscBackend);
REG_OP(FusedAscBackend)
    .DYNAMIC_INPUT(inputs, TensorType::ALL())
    .DYNAMIC_OUTPUT(outputs, TensorType::ALL())
    .OP_END_FACTORY_REG(FusedAscBackend);
REG_OP(AscGraph)
    .DYNAMIC_INPUT(inputs, TensorType::ALL())
    .DYNAMIC_OUTPUT(outputs, TensorType::ALL())
    .ATTR(ascgraph, String, "")
    .OP_END_FACTORY_REG(AscGraph);

ge::Status Autofuser::Fuse(const ge::ComputeGraphPtr &graph) const {
  GE_ASSERT_NOTNULL(graph);
  if (graph->GetParentGraph() != nullptr) {
    // 对整个根图进行融合，子图场景直接返回Success
    return ge::SUCCESS;
  }
  ge::PatternFusion patter_fusion;
  GE_ASSERT_SUCCESS(patter_fusion.RunAllPatternFusion(graph));
  GE_DUMP(graph, "AutoFuser_AfterPatternFusion");

  ge::AscIrLowerer lowerer;
  GE_ASSERT_SUCCESS(lowerer.Lowering(graph));
  GE_DUMP(graph, "AutoFuser_AfterLowering");

  ge::FusionStrategySolver fusion_strategy_solver;
  GE_ASSERT_SUCCESS(fusion_strategy_solver.Fuse(graph));
  GE_DUMP(graph, "AutoFuser_AfterFusionStrategySolve");

  GE_ASSERT_SUCCESS(lowerer.Lifting(graph));
  GE_DUMP(graph, "AutoFuser_AfterLifting");

  AscBackendPostProcessor post_processor;
  GE_ASSERT_SUCCESS(post_processor.Do(graph));
  GE_DUMP(graph, "AutoFuser_AscBackendPostProcess");
  return ge::SUCCESS;
}

extern "C" {
ge::Status LoweringAndCanFuse(const ge::ComputeGraphPtr &graph) {
  Autofuser autofuser;
  return autofuser.Fuse(graph);
}
}

}  // namespace ge
