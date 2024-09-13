/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "macro_utils/dt_public_scope.h"
#include "graph/load/model_manager/reusable_stream_allocator.h"
#include "depends/runtime/src/runtime_stub.h"

using namespace std;

namespace ge {
class UtestReusableStreamAllocator : public testing::Test {};

TEST_F(UtestReusableStreamAllocator, dynamic_graph_reuse_stream_succ) {
  g_runtime_stub_mock = "rtSupportModelStreamReuse";
  auto allocator = ReusableStreamAllocator::Create(true);
  ASSERT_NE(allocator, nullptr);
  EXPECT_EQ(allocator->is_support_reuse_stream_, true);

  rtStream_t rt_stream1 = nullptr;
  EXPECT_EQ(allocator->GetOrCreateRtStream(rt_stream1, 0, 0, RT_STREAM_DEFAULT, 2), 0);
  rtStream_t rt_stream2 = nullptr;
  // different model id, can reuse rt_stream1
  EXPECT_EQ(allocator->GetOrCreateRtStream(rt_stream2, 1, 0, RT_STREAM_DEFAULT, 2), 0);
  EXPECT_TRUE(rt_stream1 == rt_stream2);
  rtStream_t rt_stream3 = nullptr;
  // same model id with rt_stream1, can not reuse rt_stream1, create new stream
  EXPECT_EQ(allocator->GetOrCreateRtStream(rt_stream3, 0, 0, RT_STREAM_DEFAULT, 2), 0);
  rtStream_t rt_stream4 = nullptr;
  // task num exceed threshold, create new stream
  EXPECT_EQ(allocator->GetOrCreateRtStream(rt_stream4, 2, 0, RT_STREAM_DEFAULT, 1024), 0);
  EXPECT_EQ(allocator->rt_stream_list_.size(), 1);
  const auto iter = allocator->rt_stream_list_.find(std::make_pair(0, RT_STREAM_DEFAULT));
  ASSERT_NE(iter, allocator->rt_stream_list_.end());
  const auto stream_list = iter->second;
  EXPECT_EQ(stream_list.size(), 3);
  int32_t i = 0;
  for (const auto &one_stream : stream_list) {
    if (i == 0) {
      EXPECT_EQ(one_stream->task_num, 2);
    } else if (i == 1) {
      EXPECT_EQ(one_stream->task_num, 4);
    } else if (i == 2) {
      EXPECT_EQ(one_stream->task_num, 1024);
    }
    ++i;
  }

  EXPECT_EQ(allocator->DestroyStream(rt_stream1), 0);
  EXPECT_EQ(allocator->DestroyStream(rt_stream1), 0);
  EXPECT_EQ(allocator->DestroyStream(rt_stream2, true), 0);
  EXPECT_EQ(allocator->DestroyStream(rt_stream3), 0);
  EXPECT_EQ(allocator->DestroyStream(rt_stream4), 0);

  delete allocator;
  g_runtime_stub_mock = "";
}

TEST_F(UtestReusableStreamAllocator, can_not_reuse_when_model_num_overflow) {
  g_runtime_stub_mock = "rtSupportModelStreamReuse";
  auto allocator = ReusableStreamAllocator::Create(true);
  ASSERT_NE(allocator, nullptr);
  EXPECT_EQ(allocator->is_support_reuse_stream_, true);

  vector<rtStream_t> stream_list;
  // max model num is 256
  for (uint32_t i = 0; i < static_cast<uint32_t>(RT_MAX_MODELS_IN_ONE_STREAM) + 2U; ++i) {
    rtStream_t rt_stream = nullptr;
    EXPECT_EQ(allocator->GetOrCreateRtStream(rt_stream, i, 0, RT_STREAM_DEFAULT, 1), 0);
    stream_list.emplace_back(rt_stream);
  }

  EXPECT_EQ(allocator->rt_stream_list_.size(), 1);
  const auto iter = allocator->rt_stream_list_.find(std::make_pair(0, RT_STREAM_DEFAULT));
  ASSERT_NE(iter, allocator->rt_stream_list_.end());
  const auto stream_set = iter->second;
  EXPECT_EQ(stream_set.size(), 2);

  int32_t i = 0;
  for (const auto &one_stream : stream_set) {
    if (i == 0) {
      EXPECT_EQ(one_stream->task_num, 2);
    } else if (i == 1) {
      EXPECT_EQ(one_stream->task_num, static_cast<uint32_t>(RT_MAX_MODELS_IN_ONE_STREAM));
    }
    ++i;
  }

  for (auto one_stream : stream_list) {
    EXPECT_EQ(allocator->DestroyStream(one_stream), 0);
  }
  delete allocator;
  g_runtime_stub_mock = "";
}

TEST_F(UtestReusableStreamAllocator, Create_Fail_CallRuntimeErrorAndReleaseMem) {
  class MockRuntime : public RuntimeStub {
   public:
    rtError_t rtSupportModelStreamReuse(bool *bSupport) {
      (void)bSupport;
      return 1;
    }
  };
  RuntimeStub::SetInstance(std::make_shared<MockRuntime>());
  auto allocator = ReusableStreamAllocator::Create(true);
  ASSERT_EQ(allocator, nullptr);
  RuntimeStub::Reset();
}
}  // namespace ge
