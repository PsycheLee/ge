/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "end_graph_task_code_handler.h"
#include "common/om2/codegen/code_handler_factory.h"

namespace ge {
Status EndGraphTaskCodeHandler::Contribute(const TaskSemanticContributeContext &context) {
  FillTaskSemanticHeader(context, header_);
  return SUCCESS;
}

Status EndGraphTaskCodeHandler::RenderDistribution(AstBuildContext &ast, std::vector<BodyItem> &items) {
  auto model_handle = ast.Var("aclmdlRI", "model_handle_");
  auto stream_list = ast.Var("std::vector<aclrtStream>", "stream_list_");
  items.push_back(ast.Comment("EndGraph"));
  items.push_back(ast.Call("OM2_CHK_STATUS", {
      ast.Call("EndGraphTaskDistribute", {model_handle, stream_list[static_cast<int>(header_.stream_id)]}),
  }));
  return SUCCESS;
}

Status EndGraphTaskCodeHandler::RenderDistHelper(AstBuildContext &ast, std::vector<DeclNode *> &items) {
  auto mdl = ast.Var("aclmdlRI", "mdl");
  auto stream = ast.Var("aclrtStream", "stream");
  items.push_back(ast.DefineFunction("EndGraphTaskDistribute", {mdl, stream}, "aclError", {
      ast.Call("OM2_CHK_STATUS", {ast.Call("aclmdlRIEndTask", {mdl, stream})}),
      ast.Return("ACL_SUCCESS"),
  }));
  return SUCCESS;
}
REGISTER_TASK_CODE_HANDLER(MODEL_TASK_END_GRAPH, EndGraphTaskCodeHandler);
}  // namespace ge
