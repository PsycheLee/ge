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
 #include "graph/symbolic.h"
 #include "graph/ge_context.h"
 #include "graph/utils/graph_utils.h"
 #include "graph/utils/op_type_utils.h"
 #include "graph/attribute_group/attr_group_symbolic_desc.h"
 #include "graph/attribute_group/attr_group_shape_env.h"
 #include "graph/utils/node_utils.h"
 #include "common/ge_types.h" 
 #include "mmpa/mmpa_api.h"
 
 namespace ge {
 namespace {
 const std::unordered_set<std::string> kAutofuseNodeSet = {"AscBackend", "FusedAscBackend"};
 constexpr int64_t iFeImplyType = 6;
 // 标记ascbc node的引擎为AiCoreEngine
 Status MarkEngineAttrForAutofuseNode(const ComputeGraphPtr &graph) {
   for (const auto &node : graph->GetDirectNode()) {
     const auto op_desc = node->GetOpDesc();
     GE_ASSERT_NOTNULL(op_desc);
     if (kAutofuseNodeSet.count(op_desc->GetType()) > 0) {
       op_desc->SetOpEngineName(kEngineNameAiCore);
       op_desc->SetOpKernelLibName(kEngineNameAiCore);
       // AscBacendOp复用Tbe流程，设置ImplyType为TVM
       AttrUtils::SetInt(op_desc, "_fe_imply_type", iFeImplyType);
       AttrUtils::SetInt(op_desc, ATTR_NAME_IMPLY_TYPE, static_cast<int32_t>(domi::ImplyType::TVM));
     }
   }
   return SUCCESS;
 }
 
 }  // namespace
 
 Status Autofuser::Fuse(const ComputeGraphPtr &graph) {
   GE_DUMP(graph, "AutoFuser_BeforeAutoFuse");

   GE_ASSERT_SUCCESS(lowerer_.Lowering(graph));
   GE_DUMP(graph, "AutoFuser_AfterLowering");

   GE_ASSERT_SUCCESS(fusion_strategy_solver_.Fuse(graph));
   GE_DUMP(graph, "AutoFuser_AfterFusionStrategySolver");

   GE_ASSERT_SUCCESS(lowerer_.Lifting(graph));
   GE_DUMP(graph, "AutoFuser_AfterLifting");
 
   GE_ASSERT_SUCCESS(post_processor_.Do(graph));
   GE_DUMP(graph, "AutoFuser_AfterAscBackendPostProcessor");
 
   GE_ASSERT_SUCCESS(MarkEngineAttrForAutofuseNode(graph));
   // todo: inner attrs 生命周期在自动融合结束时结束，外部只能看到公开的属性
   GE_DUMP(graph, "AutoFuser_AfterAllFuse");
   return SUCCESS;
 }
 } // namespace ge