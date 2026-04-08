/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_FILE_HANDLER_INTERFACE_FILE_HANDLER_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_FILE_HANDLER_INTERFACE_FILE_HANDLER_H_

#include "common/om2/codegen/file_handler/file_handler.h"

namespace ge {
class InterfaceFileHandler : public FileHandler {
 public:
  InterfaceFileHandler(AstBuildContext &ast, const Om2Document &om2_doc,
                       const std::vector<TaskCodeHandlerPtr> &task_code_handlers)
      : FileHandler(ast, om2_doc, task_code_handlers) {}
  ~InterfaceFileHandler() override = default;

  TypeAliasDecl *BuildOm2ModelHandleAlias();
  StructDecl *BuildBinDataInfoStruct();
  StructDecl *BuildAicpuParamHeadStruct();
  StructDecl *BuildAicpuSessionInfoStruct();
  StructDecl *BuildArgsInfoStruct();
  ClassDecl *BuildOm2ArgsTableClass();
  ClassDecl *BuildOm2ModelClass();
  std::vector<DeclNode *> BuildExternalApiDecls();
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_FILE_HANDLER_INTERFACE_FILE_HANDLER_H_
