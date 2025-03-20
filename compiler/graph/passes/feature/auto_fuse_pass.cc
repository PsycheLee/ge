/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/passes/feature/auto_fuse_pass.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_inference.h"
#include "graph/optimize/autofuse/autofuser.h"
#include "graph/optimize/symbolic/codegen/guard_codegen.h"
#include "common/checker.h"

 namespace ge {
 Status AutoFusePass::Run(ComputeGraphPtr graph) {
   SymbolicShapeInference symbolic_shape_inference;
   GE_ASSERT_SUCCESS(symbolic_shape_inference.Infer(graph));
   Autofuser autofuser{};
   GE_ASSERT_SUCCESS(autofuser.Fuse(graph));
   GuardCodegen guard_codegen{};
   GE_ASSERT_SUCCESS(guard_codegen.GuardFuncCodegenAndCompile(graph));
   return SUCCESS;
 }
 
 REG_PASS_OPTION("AutoFusePass").LEVELS(OoLevel::kO3);
 }  // namespace ge
 