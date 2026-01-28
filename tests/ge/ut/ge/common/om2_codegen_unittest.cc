/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/om2/codegen/emitter/cpp_emitter.h"
#include "common/om2/codegen/ast/ast_context.h"
#include "common/om2/codegen/ast/ast_nodes.h"

#include <gtest/gtest.h>
namespace ge {
class Om2CodegenUt : public testing::Test {
 public:
  void SetUp() override {}
  void TearDown() override {}
};

TEST_F(Om2CodegenUt, RawCodeStmt_Ok) {
  AstContext ctx;
  const char *cpp_code = R"(
int func(int a, int b) {
  return a + b;
}
)";

  const auto stmt = RawCodeStmt::Create(ctx, {{RawCodeStmt::LANG_CPP, cpp_code}});
  ASSERT_NE(stmt, nullptr);
  CppEmitter emitter;
  std::string output;
  stmt->Accept(emitter, output);
  std::cout << output << std::endl;
  std::cout << "Memory Usage: " << ctx.GetMemoryUsage() << std::endl;
}
}  // namespace ge