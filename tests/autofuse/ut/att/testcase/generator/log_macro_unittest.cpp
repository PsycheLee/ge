/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <cstdlib>
#include <string>

#define private public
#define protected public
#include "tiling_code_generator.h"
#include "tiling_code_gen_impl.h"
#undef private
#undef protected

#include "generator_config.h"
#include "base/att_const_values.h"

namespace att {
namespace {
constexpr int32_t kDefaultLogLevel = 2;

class LogMacroTest : public testing::Test {
 protected:
  void SetUp() override {
    unsetenv("ASCEND_GLOBAL_LOG_LEVEL");
  }

  void TearDown() override {
    unsetenv("ASCEND_GLOBAL_LOG_LEVEL");
  }
};

TEST_F(LogMacroTest, TestGetCachedLogLevel_Default) {
  int32_t level = GetCachedLogLevel(kDefaultLogLevel);
  EXPECT_EQ(level, kDefaultLogLevel);
}

TEST_F(LogMacroTest, TestGetCachedLogLevel_WithEnv) {
  setenv("ASCEND_GLOBAL_LOG_LEVEL", "3", 1);
  int32_t level = GetCachedLogLevel(kDefaultLogLevel);
  EXPECT_EQ(level, 3);
}

TEST_F(LogMacroTest, TestGetCachedLogLevel_Cached) {
  setenv("ASCEND_GLOBAL_LOG_LEVEL", "1", 1);
  int32_t level1 = GetCachedLogLevel(kDefaultLogLevel);
  EXPECT_EQ(level1, 1);

  setenv("ASCEND_GLOBAL_LOG_LEVEL", "3", 1);
  int32_t level2 = GetCachedLogLevel(kDefaultLogLevel);
  EXPECT_EQ(level2, 1);
}

TEST_F(LogMacroTest, TestGenLogDefine_AlwaysGenerate) {
  TilingCodeGenConfig config;
  config.tiling_data_type_name = "TestTilingData";

  TilingModelInfo model_info;
  ScoreFuncs score_funcs;

  TilingCodeGenImpl impl("TestOp", config, model_info, score_funcs, true);

  ge::CodePrinter printer;
  GenLogDefine(printer);

  std::string output = printer.GetOutputStr();

  EXPECT_NE(output.find("#define OP_LOGD"), std::string::npos);
  EXPECT_NE(output.find("#define OP_LOGI"), std::string::npos);
  EXPECT_NE(output.find("#define OP_LOGW"), std::string::npos);
  EXPECT_NE(output.find("#define OP_LOGE"), std::string::npos);
  EXPECT_NE(output.find("#define OP_EVENT"), std::string::npos);
}

TEST_F(LogMacroTest, TestGenLogDefine_WithCheckLogLevel) {
  TilingCodeGenConfig config;
  config.tiling_data_type_name = "TestTilingData";

  TilingModelInfo model_info;
  ScoreFuncs score_funcs;

  TilingCodeGenImpl impl("TestOp", config, model_info, score_funcs, true);

  ge::CodePrinter printer;
  GenLogDefine(printer);

  std::string output = printer.GetOutputStr();

  EXPECT_NE(output.find("CheckLogLevel"), std::string::npos);
  EXPECT_NE(output.find("DLOG_DEBUG"), std::string::npos);
  EXPECT_NE(output.find("DLOG_INFO"), std::string::npos);
  EXPECT_NE(output.find("DLOG_WARN"), std::string::npos);
  EXPECT_NE(output.find("DLOG_ERROR"), std::string::npos);
}

TEST_F(LogMacroTest, TestLogLevelEnable) {
  setenv("ASCEND_GLOBAL_LOG_LEVEL", "2", 1);

  EXPECT_TRUE(IsLogLevelEnable(DLOG_ERROR));
  EXPECT_TRUE(IsLogLevelEnable(DLOG_WARN));
  EXPECT_TRUE(IsLogLevelEnable(DLOG_INFO));
  EXPECT_FALSE(IsLogLevelEnable(DLOG_DEBUG));
}

TEST_F(LogMacroTest, TestLogLevelEnable_DebugLevel) {
  setenv("ASCEND_GLOBAL_LOG_LEVEL", "3", 1);

  EXPECT_TRUE(IsLogLevelEnable(DLOG_ERROR));
  EXPECT_TRUE(IsLogLevelEnable(DLOG_WARN));
  EXPECT_TRUE(IsLogLevelEnable(DLOG_INFO));
  EXPECT_TRUE(IsLogLevelEnable(DLOG_DEBUG));
}

}  // namespace
}  // namespace att
