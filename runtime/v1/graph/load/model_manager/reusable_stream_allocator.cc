/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "reusable_stream_allocator.h"

#include "runtime/rt_model.h"
#include "runtime/stream.h"
#include "common/math/math_util.h"

namespace ge {
namespace {
constexpr int32_t kInvalidStream = -1;
}  // namespace

ReusableStreamAllocator *ReusableStreamAllocator::Create(const bool need_reuse_stream) {
  ReusableStreamAllocator *reusable_stream_allocator = new (std::nothrow) ReusableStreamAllocator();
  GE_ASSERT_NOTNULL(reusable_stream_allocator);
  GE_DISMISSABLE_GUARD(reusable_stream_allocator_guard, [&reusable_stream_allocator]() {
    delete reusable_stream_allocator;
    reusable_stream_allocator = nullptr;
  });

  if (!need_reuse_stream) {
    reusable_stream_allocator->is_support_reuse_stream_ = false;
    GELOGD("Create reusable_stream_allocator which does not need to reuse stream.");
    GE_DISMISS_GUARD(reusable_stream_allocator_guard);
    return reusable_stream_allocator;
  }

  GE_ASSERT_RT_OK(rtSupportModelStreamReuse(&reusable_stream_allocator->is_support_reuse_stream_));

  uint32_t max_stream_num = 0U;
  GE_ASSERT_RT_OK(rtGetMaxStreamAndTask(RT_NORMAL_STREAM, &max_stream_num, &reusable_stream_allocator->max_task_num_));
  GELOGI("Create reusable_stream_allocator, if support stream reuse: %d, max task num per stream: %u.",
         static_cast<int32_t>(reusable_stream_allocator->is_support_reuse_stream_),
         reusable_stream_allocator->max_task_num_);
  GE_DISMISS_GUARD(reusable_stream_allocator_guard);

  return reusable_stream_allocator;
}

bool ReusableStreamAllocator::CanStreamBeReused(const RtStreamStatusPtr &stream_status, const uint32_t rt_model_id,
                                                const uint32_t task_num) const {
  if (stream_status->rt_model_id.size() >= static_cast<size_t>(RT_MAX_MODELS_IN_ONE_STREAM)) {
    GELOGD("Stream: %p, id: %d, reused model num exceed max model num: %d in one stream.", stream_status->stream,
           stream_status->rt_stream_id, static_cast<int32_t>(RT_MAX_MODELS_IN_ONE_STREAM));
    return false;
  }
  if (stream_status->rt_model_id.count(rt_model_id) > 0U) {
    GELOGD("Stream: %p, id: %d, current model id: %u, has already used this stream.", stream_status->stream,
           stream_status->rt_stream_id, rt_model_id);
    return false;
  }
  GE_ASSERT_SUCCESS(CheckUint32AddOverflow(stream_status->task_num, task_num));
  if (stream_status->task_num + task_num > max_task_num_) {
    GELOGD("Stream: %p, id: %d, current task num: %u, needed num: %u, exceed max num: %u.", stream_status->stream,
           stream_status->rt_stream_id, stream_status->task_num, task_num, max_task_num_);
    return false;
  }
  return true;
}

RtStreamStatusPtr ReusableStreamAllocator::CreateNewStream(rtStream_t &stream, const uint32_t rt_model_id,
                                                           const int32_t priority, const uint32_t stream_flag,
                                                           const uint32_t task_num) const {
  GE_ASSERT_RT_OK(rtStreamCreateWithFlags(&stream, priority, stream_flag));
  int32_t rt_stream_id = kInvalidStream;
  GE_ASSERT_RT_OK(rtGetStreamId(stream, &rt_stream_id));
  GELOGI("Create new stream: %p, rt stream id: %d, rt model id: %u, priority: %d, stream flag: %u, task num: %u.",
         stream, rt_stream_id, rt_model_id, priority, stream_flag, task_num);
  const auto stream_status = RtStreamStatus::Create(stream, rt_stream_id, rt_model_id, task_num);
  return stream_status;
}

Status ReusableStreamAllocator::GetOrCreateRtStream(rtStream_t &stream, const uint32_t rt_model_id,
                                                    const int32_t priority, const uint32_t stream_flag,
                                                    const uint32_t task_num) {
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto iter = rt_stream_list_.find(std::make_pair(priority, stream_flag));
  if ((!is_support_reuse_stream_) || (iter == rt_stream_list_.end())) {
    const auto stream_status = CreateNewStream(stream, rt_model_id, priority, stream_flag, task_num);
    GE_ASSERT_NOTNULL(stream_status);
    stream_ref_[stream] = stream_status;
    rt_stream_list_[std::make_pair(priority, stream_flag)].emplace(std::move(stream_status));
    return SUCCESS;
  }

  for (const auto &stream_status : iter->second) {
    if (!CanStreamBeReused(stream_status, rt_model_id, task_num)) {
      continue;
    }
    stream = stream_status->stream;
    stream_status->rt_model_id.emplace(rt_model_id);
    GELOGI("Reuse stream: %p, rt stream id: %d, rt model id: %u, priority: %d, stream flag: %u, current task num: %u, "
           "new task num: %u, total task num: %u.", stream, stream_status->rt_stream_id, rt_model_id, priority,
           stream_flag, stream_status->task_num, task_num, (stream_status->task_num + task_num));
    stream_status->task_num += task_num;
    return SUCCESS;
  }

  const auto stream_status = CreateNewStream(stream, rt_model_id, priority, stream_flag, task_num);
  GE_ASSERT_NOTNULL(stream_status);
  stream_ref_[stream] = stream_status;
  iter->second.emplace(std::move(stream_status));

  return SUCCESS;
}
Status ReusableStreamAllocator::DestroyStream(rtStream_t &stream, const bool is_force_destroy) {
  const std::lock_guard<std::mutex> lock(mutex_);
  GE_ASSERT_NOTNULL(stream);
  const auto iter = stream_ref_.find(stream);
  GE_ASSERT_TRUE(iter != stream_ref_.end());
  const auto &stream_status = iter->second;
  GE_ASSERT_NOTNULL(stream_status);
  if (!stream_status->is_valid) {
    GELOGD("Stream: %p, id: %d, has already been destroyed.", stream, stream_status->rt_stream_id);
    return SUCCESS;
  }

  if (is_force_destroy) {
    GE_ASSERT_RT_OK(rtStreamDestroyForce(stream));
  } else {
    GE_ASSERT_RT_OK(rtStreamDestroy(stream));
  }
  stream_status->is_valid = false;
  GELOGD("Succ to destroy stream: %p, id: %d, is_force_destroy: %d.", stream, stream_status->rt_stream_id,
         static_cast<int32_t>(is_force_destroy));

  return SUCCESS;
}
}  // namespace ge
