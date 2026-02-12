/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cpp_generator.h"

#include <gtest/gtest.h>

#include "graph/operator_reg.h"
#include "op_desc_utils.h"

using namespace ge;

TEST(CppGeneratorOverloadUT, GenOpKeepsSingleSignature) {
  es::CppGenerator generator;
  auto op_desc = OpDescUtils::GetOpDescFromOperator(
    ge::OperatorFactory::CreateOperator("phony_1i1opi_1o", "phony_1i1opi_1o"));
  generator.GenOp(op_desc);
  const auto &per_ops = generator.GetPerOpContents();
  auto it = per_ops.find("phony_1i1opi_1o");
  ASSERT_NE(it, per_ops.end());
  const std::string content = it->second.str();
  EXPECT_NE(content.find("phony_1i1opi_1o("), std::string::npos);
}
