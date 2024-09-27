/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <vector>
#include <fstream>
#include <gtest/gtest.h>
#include "ge/ge_api_types.h"
#include "ge/ge_api.h"
#include "macro_utils/dt_public_scope.h"
#include "runtime/llm_datadist/decoder/decoder_manager.h"
#include "macro_utils/dt_public_unscope.h"

using namespace std;
using namespace ::testing;

namespace ge {
class DecoderManagerTest : public ::testing::Test {
 protected:
  void SetUp() override {
  }

  void TearDown() override {}
};

TEST_F(DecoderManagerTest, ParseBatchMode_ManualBatching) {
  std::map<ge::AscendString, ge::AscendString> options = {{llm::LLM_OPTION_BATCH_MODE, llm::LLM_BATCH_MODE_MANUAL}};
  bool is_auto_batching = true;
  EXPECT_EQ(llm::LLMUtils::ParseBatchMode(options, is_auto_batching), SUCCESS);
  EXPECT_FALSE(is_auto_batching);
}

TEST_F(DecoderManagerTest, ParseBatchMode_AutoBatching) {
  std::map<ge::AscendString, ge::AscendString> options = {{llm::LLM_OPTION_BATCH_MODE, llm::LLM_BATCH_MODE_AUTO}};
  bool is_auto_batching = true;
  EXPECT_EQ(llm::LLMUtils::ParseBatchMode(options, is_auto_batching), SUCCESS);
  EXPECT_TRUE(is_auto_batching);
}

TEST_F(DecoderManagerTest, ParseBatchMode_InvalidOption) {
  std::map<ge::AscendString, ge::AscendString> options = {{llm::LLM_OPTION_BATCH_MODE, "invalid"}};
  bool is_auto_batching = true;
  EXPECT_EQ(llm::LLMUtils::ParseBatchMode(options, is_auto_batching), LLM_PARAM_INVALID);
}
}  // namespace ge
