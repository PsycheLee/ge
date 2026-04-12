/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_HANDLER_FILE_CODE_HANDLER_LOAD_AND_RUN_FILE_CODE_HANDLER_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_HANDLER_FILE_CODE_HANDLER_LOAD_AND_RUN_FILE_CODE_HANDLER_H_

#include "common/om2/codegen/handler/om2_model_class_code_handler.h"
#include "common/om2/codegen/handler/task_code_handler_factory.h"

namespace ge {
class LoadAndRunFileCodeHandler : public Om2ModelClassCodeHandler {
 public:
  explicit LoadAndRunFileCodeHandler(AstBuildContext &ast);
  ~LoadAndRunFileCodeHandler() override = default;

  std::vector<DeclNode *> BuildAnonymousNamespaceItems(const Om2Document &om2_doc,
                                                       const std::vector<TaskCodeHandlerPtr> &task_code_handlers);
  MethodDef *BuildLoadMethod(const Om2Document &om2_doc, const std::vector<TaskCodeHandlerPtr> &task_code_handlers);
  MethodDef *BuildRunAsyncMethod(const Om2Document &om2_doc);
  MethodDef *BuildRunMethod(const Om2Document &om2_doc);

 private:
  StructDecl *BuildLaunchKernelCfgHolder();
  StructDecl *BuildLaunchKernelConfig();
  FunctionDef *BuildAssembleLaunchConfig();
  FunctionDef *BuildKernelTaskDistribute();
  FunctionDef *BuildUpdateExtInfoSession();
  FunctionDef *BuildAssembleAicpuExtInfo();
  FunctionDef *BuildAssembleAicpuArgs();
  FunctionDef *BuildAicpuKernelTaskDistribute();

  Status AppendTaskHelperDecls(std::vector<DeclNode *> &items,
                               const std::vector<TaskCodeHandlerPtr> &task_code_handlers);
  Status BuildLoadBody(std::vector<BodyItem> &body, const Om2Document &om2_doc,
                       const std::vector<TaskCodeHandlerPtr> &task_code_handlers);
  Status BuildRunAsyncBody(std::vector<BodyItem> &body, const Om2Document &om2_doc);
  Status BuildRunBody(std::vector<BodyItem> &body, const Om2Document &om2_doc);
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_HANDLER_FILE_CODE_HANDLER_LOAD_AND_RUN_FILE_CODE_HANDLER_H_
