/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_FILE_HANDLER_KERNEL_REG_FILE_HANDLER_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_FILE_HANDLER_KERNEL_REG_FILE_HANDLER_H_

#include "common/om2/codegen/file_handler/om2_model_file_handler.h"

namespace ge {
class KernelRegFileHandler : public Om2ModelFileHandler {
 public:
  KernelRegFileHandler(AstBuildContext &ast, const Om2Document &om2_doc,
                       const std::vector<TaskCodeHandlerPtr> &task_code_handlers);
  ~KernelRegFileHandler() override = default;

  StructDecl *BuildBinaryBufferStruct();
  StructDecl *BuildAicoreRegisterInfoStruct();
  StructDecl *BuildAicpuRegisterInfoStruct();
  StructDecl *BuildCustAicpuRegisterInfoStruct();
  FunctionDef *BuildAssembleAicpuLoadOptions();
  FunctionDef *BuildRegisterAicoreKernel();
  FunctionDef *BuildRegisterAicpuKernel();
  FunctionDef *BuildRegisterCustAicpuKernel();
  MethodDef *BuildRegisterKernels();

 private:
  ExprRef GenerateJsonFile(Arg register_info, Arg json_path);
  ExprRef ReadBinaryFileToBuffer(Arg file_path);
  ExprRef AssembleAicpuLoadOptionsCall(Arg load_options, Arg cpu_kernel_mode);
  ExprRef CallRegisterAicoreKernel(Arg bin_handle, Arg func_handle, Arg register_info, Arg bin_info_map);
  ExprRef CallRegisterAicpuKernel(Arg bin_handle, Arg func_handle, Arg register_info);
  ExprRef CallRegisterCustAicpuKernel(Arg bin_handle, Arg func_handle, Arg register_info);
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_FILE_HANDLER_KERNEL_REG_FILE_HANDLER_H_
