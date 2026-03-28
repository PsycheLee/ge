/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "graph/utils/padding_utils.h"

namespace ge {

class PaddingUtilsTest : public testing::Test {
 protected:
  void SetUp() {}
  void TearDown() {}
};

TEST_F(PaddingUtilsTest, ConstantsDefined) {
  EXPECT_STREQ(kSocSpecModuleAICore, "AICoreSpec");
  EXPECT_STREQ(kSocSpecKeyPaddingSize, "padding_size");
  EXPECT_EQ(kDefaultPaddingSize, 32);
  EXPECT_EQ(kDataMemAlignSize, 32);
}

TEST_F(PaddingUtilsTest, GetPaddingSizeReturnsValidValue) {
  const int64_t padding_size = GetPaddingSize();
  EXPECT_GE(padding_size, 0);
  EXPECT_LE(padding_size, 1024);  // reasonable upper limit
}

TEST_F(PaddingUtilsTest, GetPaddingSizeReturnsCachedValue) {
  const int64_t first = GetPaddingSize();
  const int64_t second = GetPaddingSize();
  EXPECT_EQ(first, second);
}

}  // namespace ge