/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "ambiguity_checker.h"

#include <gtest/gtest.h>

using namespace ge::es::history;

namespace {
Signature BuildSig(std::initializer_list<Param> params) {
  Signature sig;
  sig.params.assign(params.begin(), params.end());
  return sig;
}
}  // namespace

TEST(AmbiguityCheckerUT, CallRangeBasic) {
  const auto sig = BuildSig({{ParamCxxKind::kInt64, "axis", false, ""},
                             {ParamCxxKind::kBool, "flag", true, "=false"}});
  const auto range = AmbiguityChecker::CallRange(sig);
  EXPECT_EQ(range.first, 1);
  EXPECT_EQ(range.second, 2);
}

TEST(AmbiguityCheckerUT, CallRangeOverlap) {
  const auto a = BuildSig({{ParamCxxKind::kInt64, "a", false, ""},
                           {ParamCxxKind::kBool, "b", true, "=false"}});
  const auto b = BuildSig({{ParamCxxKind::kInt64, "a", false, ""}});
  EXPECT_TRUE(AmbiguityChecker::HasCallRangeOverlap(a, b));
}

TEST(AmbiguityCheckerUT, CallRangeNoOverlap) {
  const auto a = BuildSig({{ParamCxxKind::kInt64, "a", false, ""}});
  const auto b = BuildSig({{ParamCxxKind::kInt64, "a", false, ""},
                           {ParamCxxKind::kInt64, "b", false, ""},
                           {ParamCxxKind::kInt64, "c", false, ""}});
  EXPECT_FALSE(AmbiguityChecker::HasCallRangeOverlap(a, b));
}

TEST(AmbiguityCheckerUT, TypicalArgsAmbiguity) {
  const auto a = BuildSig({{ParamCxxKind::kInt64, "a", false, ""}});
  const auto b = BuildSig({{ParamCxxKind::kFloat, "b", false, ""}});
  EXPECT_TRUE(AmbiguityChecker::HasPotentialAmbiguityByTypicalArgs(a, b));
}

TEST(AmbiguityCheckerUT, TypicalArgsNoAmbiguity) {
  const auto a = BuildSig({{ParamCxxKind::kEsTensorLikeRef, "x", false, ""}});
  const auto b = BuildSig({{ParamCxxKind::kCString, "s", false, ""}});
  EXPECT_FALSE(AmbiguityChecker::HasPotentialAmbiguityByTypicalArgs(a, b));
}
