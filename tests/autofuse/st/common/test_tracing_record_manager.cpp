/** Copyright (C) Huawei Technologies Co., Ltd. 2025 All rights reserved.
*
* Licensed unde the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
* http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the license is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and limitations under the License.
 */
#include <gtest/gtest.h>
#include <string>
#include <fstream>
#define private public
#include "atrace/tracing_recorder_manager.h"
#include "atrace/tracing_recorder.h"
#include "atrace/scope_tracing_recorder.h"
#undef private
using namespace ge;
namespace att
{
class TracingRecordManagerTest: public testing::Test {
 public:
  void SetUp() override {
  }
  void TearDown() override {
    for (int32_t i = 0; i < (static_cast<int32_t>(TracingModule::kTracingModuleEnd) - 1); ++i) {
      TracingRecorderManager::Instance().Report(static_cast<TracingModule>(i));
    }
  }
};

TEST_F(TracingRecordManagerTest, InitTracingRecordAndRecord) {
  TracingRecorderManager::Instance().Record(ge::TracingModule::kModelCompile, "Start", TracingEvent::kEventStart);
  TracingRecorderManager::Instance().Record(ge::TracingModule::kModelCompile, "End", TracingEvent::kEventEnd);
  auto compile_recorder = TracingRecorderManager::Instance().GetTracingRecorder(ge::TracingModule::kModelCompile);
  ASSERT_NE(compile_recorder, nullptr);
  EXPECT_EQ(compile_recorder->records_.size(), 2);
  ASSERT_EQ(compile_recorder->records_.back().tracing_msgs.size(), 1);
  EXPECT_EQ(compile_recorder->records_.back().tracing_msgs.back(), "End");
}

TEST_F(TracingRecordManagerTest, InitTracingRecordAndRecordDuration) {
  TRACING_DURATION_START();
  TRACING_DURATION_END(ge::TracingModule::kModelCompile, "InitTracingRecordAndRecordDuration");
  auto compile_recorder = TracingRecorderManager::Instance().GetTracingRecorder(ge::TracingModule::kModelCompile);
  ASSERT_NE(compile_recorder, nullptr);
  EXPECT_EQ(compile_recorder->records_.size(), 1);
  ASSERT_EQ(compile_recorder->records_.back().tracing_msgs.size(), 1);
  EXPECT_EQ(compile_recorder->records_.back().tracing_msgs.back(), "InitTracingRecordAndRecordDuration");
  const auto msg = compile_recorder->records_.back().Debug();
  EXPECT_NE(msg.find("event=2"), std::string::npos);
  // for cov
  compile_recorder->SubmitTraceMsgs(nullptr);
}

TEST_F(TracingRecordManagerTest, InitTracingRecordAndRecordDurationInvalid) {
  TRACING_DURATION_START();
  TRACING_DURATION_END(ge::TracingModule::kTracingModuleEnd, "Invalid");
  auto compile_recorder = TracingRecorderManager::Instance().GetTracingRecorder(ge::TracingModule::kModelCompile);
  ASSERT_NE(compile_recorder, nullptr);
  EXPECT_EQ(compile_recorder->records_.size(), 0);
}

TEST_F(TracingRecordManagerTest, InitTracingRecordAndRecordInvalid) {
  TRACING_TIMESTAMP_START(ge::TracingModule::kTracingModuleEnd, "Invalid");
  auto compile_recorder = TracingRecorderManager::Instance().GetTracingRecorder(ge::TracingModule::kModelCompile);
  ASSERT_NE(compile_recorder, nullptr);
  EXPECT_EQ(compile_recorder->records_.size(), 0);
}
} //namespace