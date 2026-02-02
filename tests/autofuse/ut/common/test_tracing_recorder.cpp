/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * TracingRecorder单元测试 - 覆盖commit 6057c8b1修改点
 */

#include <gtest/gtest.h>
#include "common/tracing_type.h"

#define private public
#include "atrace/tracing_recorder.h"
#undef private

// 声明stub控制函数
extern "C" {
  void SetTraceCreateReturn(int ret);
  void SetEventCreateReturn(int ret);
  void SetBindTraceReturn(int ret);
  void ResetTraceStubReturns();
}

namespace ge {
namespace {

class TracingRecorderUTest : public testing::Test {
public:
  void SetUp() override {
    ResetTraceStubReturns();
  }

  void TearDown() override {
    ResetTraceStubReturns();
  }
};

// 用例1: handle创建失败
TEST_F(TracingRecorderUTest, Initialize_CreateHandleFailed) {
  SetTraceCreateReturn(-1);
  SetEventCreateReturn(1);

  TracingRecorder recorder(TracingModule::kModelCompile);

  EXPECT_EQ(recorder.is_ready_, false);
  EXPECT_EQ(recorder.handles_.size(), 0);
}

// 用例2: event handle创建失败
TEST_F(TracingRecorderUTest, Initialize_CreateEventHandleFailed) {
  SetTraceCreateReturn(1);
  SetEventCreateReturn(-1);

  TracingRecorder recorder(TracingModule::kModelCompile);

  EXPECT_EQ(recorder.is_ready_, false);
  EXPECT_EQ(recorder.handles_.size(), 0);
}

// 用例3: 绑定失败
TEST_F(TracingRecorderUTest, Initialize_BindTraceFailed) {
  SetTraceCreateReturn(1);
  SetEventCreateReturn(1);
  SetBindTraceReturn(-1);  // TRACE_FAILURE

  TracingRecorder recorder(TracingModule::kModelCompile);

  EXPECT_EQ(recorder.is_ready_, false);
  EXPECT_EQ(recorder.handles_.size(), 0);
}

// 用例4: 全部成功
TEST_F(TracingRecorderUTest, Initialize_Success) {
  SetTraceCreateReturn(1);
  SetEventCreateReturn(1);
  SetBindTraceReturn(0);  // TRACE_SUCCESS

  TracingRecorder recorder(TracingModule::kModelCompile);

  EXPECT_EQ(recorder.is_ready_, true);
  EXPECT_EQ(recorder.handles_.size(), 1);
  EXPECT_EQ(recorder.finalize_event_handles_.size(), 1);
}

// 用例5: is_ready_=true时不记录
TEST_F(TracingRecorderUTest, RecordDuration_WhenReady) {
  SetTraceCreateReturn(1);
  SetEventCreateReturn(1);
  SetBindTraceReturn(0);
  TracingRecorder recorder(TracingModule::kModelCompile);
  recorder.is_ready_ = true;

  recorder.RecordDuration({"test_msg"}, 100, 200);

  EXPECT_EQ(recorder.records_.size(), 0);
}

// 用例6: is_ready_=false时正常记录
TEST_F(TracingRecorderUTest, RecordDuration_WhenNotReady) {
  SetTraceCreateReturn(1);
  SetEventCreateReturn(1);
  SetBindTraceReturn(0);
  TracingRecorder recorder(TracingModule::kModelCompile);
  recorder.is_ready_ = false;

  recorder.RecordDuration({"test_msg"}, 100, 200);

  EXPECT_EQ(recorder.records_.size(), 1);
  EXPECT_EQ(recorder.records_[0].tracing_msgs[0], "test_msg");
  EXPECT_EQ(recorder.records_[0].start, 100);
  EXPECT_EQ(recorder.records_[0].duration, 200);
}

// 用例7: 验证tracing_recorder.cpp:160行的逻辑问题
// 日志提示"Can not record as atrace is not ready"但条件是if (is_ready_)
// 实际行为：当is_ready_=true时不会记录，与日志矛盾
TEST_F(TracingRecorderUTest, RecordDuration_VerifyLogicIssue) {
  SetTraceCreateReturn(1);
  SetEventCreateReturn(1);
  SetBindTraceReturn(0);
  TracingRecorder recorder(TracingModule::kModelCompile);

  // is_ready_ = true: 实际不记录（与日志提示矛盾）
  recorder.is_ready_ = true;
  recorder.RecordDuration({"msg1"}, 100, 200);
  EXPECT_EQ(recorder.records_.size(), 0);

  // is_ready_ = false: 实际会记录
  recorder.is_ready_ = false;
  recorder.RecordDuration({"msg2"}, 100, 200);
  EXPECT_EQ(recorder.records_.size(), 1);
}

} // namespace
} // namespace ge
