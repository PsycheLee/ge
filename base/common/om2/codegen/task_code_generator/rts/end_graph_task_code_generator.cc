/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "end_graph_task_code_generator.h"
#include "common/om2/codegen/code_generator_factory.h"

namespace ge {
Status EndGraphTaskCodeGenerator::GenTaskDistributionCode(TaskDistributionContext &context) {
  std::stringstream code_stream;
  code_stream << "  // EndGraph\n";
  code_stream << "  OM2_CHK_STATUS(EndGraphTaskDistribute(model_handle_, stream_list_[" << context.task_def.stream_id()
              << "]));\n";
  context.nodes.push_back(RawCodeStmt::Create(context.ast_ctx, {{RawCodeStmt::LANG_CPP, code_stream.str()}}));
  return SUCCESS;
}

Status EndGraphTaskCodeGenerator::GenDistributionImplCode(AstContext &ast_ctx, std::vector<AstNode *> &nodes) {
  std::stringstream code_stream;
  code_stream << R"(
aclError EndGraphTaskDistribute(aclmdlRI mdl, aclrtStream stream) {
 OM2_CHK_STATUS(aclmdlRIEndTask(mdl, stream));
 return ACL_SUCCESS;
}
)";
  nodes.push_back(RawCodeStmt::Create(ast_ctx, {{RawCodeStmt::LANG_CPP, code_stream.str()}}));
  return SUCCESS;
}
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_END_GRAPH, EndGraphTaskCodeGenerator);
}  // namespace ge