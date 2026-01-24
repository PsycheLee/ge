/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "cpp_emitter.h"

#include "common/om2/codegen/ast/ast_nodes.h"

namespace ge {
Status CppEmitter::Emit(const VarDecl &node) {
  (void)node;
  return FAILED;
}

Status CppEmitter::Emit(const FunctionDecl &node) {
  (void)node;
  return FAILED;
}

Status CppEmitter::Emit(const CallExpr &node) {
  (void)node;
  return FAILED;
}

Status CppEmitter::Emit(const BinaryExpr &node) {
  (void)node;
  return FAILED;
}

Status CppEmitter::Emit(const UnaryExpr &node) {
  (void)node;
  return FAILED;
}

Status CppEmitter::Emit(const IdentifierExpr &node) {
  (void)node;
  return FAILED;
}

Status CppEmitter::Emit(const DeclStmt &node) {
  (void)node;
  return FAILED;
}

Status CppEmitter::Emit(const ExprStmt &node) {
  (void)node;
  return FAILED;
}

Status CppEmitter::Emit(const RawCodeStmt &node) {
  const auto &raw_code = node.GetCode(RawCodeStmt::LANG_CPP);
  GE_ASSERT_TRUE(!raw_code.Empty(), "The code of RawCodeStmt is empty.");
  std::cout << raw_code.Data() << std::endl;
  return SUCCESS;
}

}  // namespace ge