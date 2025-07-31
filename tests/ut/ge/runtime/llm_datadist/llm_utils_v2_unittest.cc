/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/


#include <gtest/gtest.h>
#include "common/llm_utils.h"

using namespace std;
using namespace ::testing;

namespace llm {
class LLMUtilsTest : public ::testing::Test {
 protected:
  void SetUp() override {}
  // 在测试类中进行清理工作，如果需要的话
  void TearDown() override {}
};

TEST_F(LLMUtilsTest, CalcTensorMemSize) {
  int64_t mem_size = -1;
  EXPECT_EQ(LLMUtils::CalcTensorMemSize({1}, ge::DT_INT32, mem_size), ge::SUCCESS);
  EXPECT_EQ(mem_size, 4);
  EXPECT_EQ(LLMUtils::CalcTensorMemSize({1}, ge::DT_STRING, mem_size), ge::SUCCESS);
  EXPECT_EQ(mem_size, 16);
  EXPECT_EQ(LLMUtils::CalcTensorMemSize({1}, ge::DT_INT4, mem_size), ge::SUCCESS);
  EXPECT_EQ(mem_size, 1);
  EXPECT_EQ(LLMUtils::CalcTensorMemSize({3}, ge::DT_INT4, mem_size), ge::SUCCESS);
  EXPECT_EQ(mem_size, 2);
  EXPECT_EQ(LLMUtils::CalcTensorMemSize({3}, ge::DT_UNDEFINED, mem_size), ge::LLM_PARAM_INVALID);
}

TEST_F(LLMUtilsTest, SplitSuccess) {
  auto ret = LLMUtils::Split("", ',');
  EXPECT_EQ(ret.size(), 1);
  EXPECT_EQ(ret[0], "");
  ret = LLMUtils::Split("abcd", 'b');
  EXPECT_EQ(ret.size(), 2);
  EXPECT_EQ(ret[0], "a");
  EXPECT_EQ(ret[1], "cd");
  ret = LLMUtils::Split("abcd", 'd');
  EXPECT_EQ(ret.size(), 2);
  EXPECT_EQ(ret[0], "abc");
  EXPECT_EQ(ret[1], "");
}

TEST_F(LLMUtilsTest, CheckMultiplyOverflowInt64) {
  // Test case 1: a > 0, b > 0, no overflow
  EXPECT_FALSE(LLMUtils::CheckMultiplyOverflowInt64(100, 200));
  // Test case 2: a > 0, b > 0, overflow
  EXPECT_TRUE(LLMUtils::CheckMultiplyOverflowInt64(std::numeric_limits<int64_t>::max() / 2 + 1, 2));
  // Test case 3: a > 0, b < 0, no overflow
  EXPECT_FALSE(LLMUtils::CheckMultiplyOverflowInt64(100, -200));
  // Test case 4: a > 0, b < 0, overflow
  EXPECT_TRUE(LLMUtils::CheckMultiplyOverflowInt64(std::numeric_limits<int64_t>::max(), -2));
  // Test case 5: a < 0, b > 0, no overflow
  EXPECT_FALSE(LLMUtils::CheckMultiplyOverflowInt64(-100, 200));
  // Test case 6: a < 0, b > 0, overflow
  EXPECT_TRUE(LLMUtils::CheckMultiplyOverflowInt64(std::numeric_limits<int64_t>::min(), 2));
  // Test case 7: a < 0, b < 0, no overflow
  EXPECT_FALSE(LLMUtils::CheckMultiplyOverflowInt64(-100, -200));
  // Test case 8: a < 0, b < 0, overflow (a != 0, b < max/a)
  EXPECT_TRUE(LLMUtils::CheckMultiplyOverflowInt64(std::numeric_limits<int64_t>::min(), -1));
  // Test case 9: a == 0 (special case in last branch)
  EXPECT_FALSE(LLMUtils::CheckMultiplyOverflowInt64(0, std::numeric_limits<int64_t>::min()));
}
}  // namespace llm
