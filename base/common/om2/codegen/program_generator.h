/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_PROGRAM_GENERATOR_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_PROGRAM_GENERATOR_H_

#include "om2_codegen.h"
#include "framework/common/ge_inner_error_codes.h"

namespace ge {
#define EMIT_CODE(ss, code) (ss << code << '\n')

#define RAW_CODE_STMT(cpp_code) \
  RawCodeStmt::Create(context.ast_ctx, {{RawCodeStmt::LANG_CPP, (cpp_code)}})

Status GenerateInterfaceHeader(Om2CodegenContext &context, Program &program);

Status GenerateResourcesSource(Om2CodegenContext &context, Program &program);

Status GenerateKernelRegSource(Om2CodegenContext &context, Program &program);

Status GenerateLoadAndRunSource(Om2CodegenContext &context, Program &program);

Status GenerateCMakeLists(Om2CodegenContext &context, Program &program);
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_PROGRAM_GENERATOR_H_
