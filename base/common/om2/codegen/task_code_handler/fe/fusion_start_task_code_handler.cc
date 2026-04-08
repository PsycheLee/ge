/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fusion_start_task_code_handler.h"
#include "common/om2/codegen/code_handler_factory.h"
#include "common/ge_common/debug/ge_log.h"
#include "common/opskernel/ops_kernel_info_types.h"

namespace ge {
Status FusionStartTaskCodeHandler::Contribute(const TaskSemanticContributeContext &context) {
  FillTaskSemanticHeader(context, header_);
  return SUCCESS;
}

Status FusionStartTaskCodeHandler::RenderDistribution(AstBuildContext &ast, std::vector<BodyItem> &items) {
  auto stream_list = ast.Var("std::vector<aclrtStream>", "stream_list_");
  items.push_back(ast.Comment("============================= FUSION_START ==============================="));
  items.push_back(ast.Call("OM2_CHK_STATUS", {ast.Call("KernelFusionStartDistribute", {stream_list[static_cast<int>(header_.stream_id)]})}));
  return SUCCESS;
}

Status FusionStartTaskCodeHandler::RenderDistHelper(AstBuildContext &ast, std::vector<DeclNode *> &items) {
  auto stream = ast.Var("aclrtStream", "stream");
  items.push_back(ast.DefineFunction("KernelFusionStartDistribute", {stream}, "aclError", {
      ast.CStyleCast("void", ast.Call("rtKernelFusionStart", {stream})),
      ast.Return("ACL_SUCCESS"),
  }));
  return SUCCESS;
}

REGISTER_TASK_CODE_HANDLER(MODEL_TASK_FUSION_START, FusionStartTaskCodeHandler);
}  // namespace ge
