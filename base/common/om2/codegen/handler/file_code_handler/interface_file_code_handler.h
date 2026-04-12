/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_HANDLER_FILE_CODE_HANDLER_INTERFACE_FILE_CODE_HANDLER_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_HANDLER_FILE_CODE_HANDLER_INTERFACE_FILE_CODE_HANDLER_H_

#include "common/om2/codegen/handler/code_handler.h"

namespace ge {
class InterfaceFileCodeHandler : public CodeHandler {
 public:
  explicit InterfaceFileCodeHandler(AstBuildContext &ast) : CodeHandler(ast) {}
  ~InterfaceFileCodeHandler() override = default;

  TypeAliasDecl *BuildOm2ModelHandleAlias();
  StructDecl *BuildBinDataInfoStruct();
  StructDecl *BuildAicpuParamHeadStruct();
  StructDecl *BuildAicpuSessionInfoStruct();
  StructDecl *BuildArgsInfoStruct();
  ClassDecl *BuildOm2ArgsTableClass();
  ClassDecl *BuildOm2ModelClass(const Om2Document &om2_doc);
  std::vector<DeclNode *> BuildExternalApiDecls();
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_HANDLER_FILE_CODE_HANDLER_INTERFACE_FILE_CODE_HANDLER_H_
