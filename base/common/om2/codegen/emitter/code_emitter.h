/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef BASE_COMMON_OM2_CODEGEN_EMITTER_CODE_EMITTER_H
#define BASE_COMMON_OM2_CODEGEN_EMITTER_CODE_EMITTER_H

#include <string>
#include "ge_common/ge_api_types.h"

namespace ge {
class VarDecl;
class FunctionDecl;
class CallExpr;
class BinaryExpr;
class UnaryExpr;
class IdentifierExpr;
class DeclStmt;
class ExprStmt;
class RawCodeStmt;

class CodeEmitter {
 public:
  virtual ~CodeEmitter() = default;

  virtual Status Emit(const VarDecl &node, std::string &output) = 0;
  virtual Status Emit(const FunctionDecl &node, std::string &output) = 0;

  virtual Status Emit(const CallExpr &node, std::string &output) = 0;
  virtual Status Emit(const BinaryExpr &node, std::string &output) = 0;
  virtual Status Emit(const UnaryExpr &node, std::string &output) = 0;
  virtual Status Emit(const IdentifierExpr &node, std::string &output) = 0;

  virtual Status Emit(const DeclStmt &node, std::string &output) = 0;
  virtual Status Emit(const ExprStmt &node, std::string &output) = 0;
  virtual Status Emit(const RawCodeStmt &node, std::string &output) = 0;
};

}  // namespace ge
#endif  // BASE_COMMON_OM2_CODEGEN_EMITTER_CODE_EMITTER_H
