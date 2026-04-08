/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_FILE_HANDLER_LOAD_AND_RUN_FILE_HANDLER_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_FILE_HANDLER_LOAD_AND_RUN_FILE_HANDLER_H_

#include "common/om2/codegen/file_handler/om2_model_file_handler.h"

namespace ge {
class LoadAndRunFileHandler : public Om2ModelFileHandler {
 public:
  LoadAndRunFileHandler(AstBuildContext &ast, const Om2Document &om2_doc,
                        const std::vector<TaskCodeHandlerPtr> &task_code_handlers);
  ~LoadAndRunFileHandler() override = default;

  std::vector<DeclNode *> BuildAnonymousNamespaceItems();
  MethodDef *BuildLoadMethod();
  MethodDef *BuildRunAsyncMethod();
  MethodDef *BuildRunMethod();

 private:
  StructDecl *BuildLaunchKernelCfgHolder();
  StructDecl *BuildLaunchKernelConfig();
  FunctionDef *BuildAssembleLaunchConfig();
  FunctionDef *BuildKernelTaskDistribute();
  FunctionDef *BuildUpdateExtInfoSession();
  FunctionDef *BuildAssembleAicpuExtInfo();
  FunctionDef *BuildAssembleAicpuArgs();
  FunctionDef *BuildAicpuKernelTaskDistribute();

  Status AppendTaskHelperDecls(std::vector<DeclNode *> &items);
  Status BuildLoadBody(std::vector<BodyItem> &body);
  Status BuildRunAsyncBody(std::vector<BodyItem> &body);
  Status BuildRunBody(std::vector<BodyItem> &body);
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_FILE_HANDLER_LOAD_AND_RUN_FILE_HANDLER_H_
