/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "npu_get_float_status_task_code_handler.h"
#include "common/om2/codegen/code_handler_factory.h"

namespace ge {
Status NpuGetFloatStatusTaskCodeHandler::RenderDistribution(AstBuildContext &ast, std::vector<BodyItem> &items) {
  (void)ast;
  (void)items;
  return SUCCESS;
}

Status NpuGetFloatStatusTaskCodeHandler::RenderDistHelper(AstBuildContext &ast, std::vector<DeclNode *> &items) {
  (void)ast;
  (void)items;
  return SUCCESS;
}

int64_t NpuGetFloatStatusTaskCodeHandler::ParseOpIndex(const domi::TaskDef &task_def) {
  const auto &npu_get_float_status = task_def.npu_get_float_status();
  return static_cast<int64_t>(npu_get_float_status.op_index());
}

REGISTER_TASK_CODE_HANDLER(MODEL_TASK_NPU_GET_FLOAT_STATUS, NpuGetFloatStatusTaskCodeHandler);
}  // namespace ge
