/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef BASE_COMMON_OM2_CODEGEN_EMITTER_CPP_EMITTER_H
#define BASE_COMMON_OM2_CODEGEN_EMITTER_CPP_EMITTER_H

#include "code_emitter.h"

namespace ge {
class CppEmitter final : public CodeEmitter {
 public:
  Status Emit(const VarDecl &node) override;
  Status Emit(const FunctionDecl &node) override;

  Status Emit(const CallExpr &node) override;
  Status Emit(const BinaryExpr &node) override;
  Status Emit(const UnaryExpr &node) override;
  Status Emit(const IdentifierExpr &node) override;

  Status Emit(const DeclStmt &node) override;
  Status Emit(const ExprStmt &node) override;
  Status Emit(const RawCodeStmt &node) override;
};

}  // namespace ge

#endif  // BASE_COMMON_OM2_CODEGEN_EMITTER_CPP_EMITTER_H
