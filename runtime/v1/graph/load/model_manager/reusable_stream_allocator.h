/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_GRAPH_LOAD_MODEL_MANAGER_REUSABLE_STREAM_ALLOCATOR_H_
#define GE_GRAPH_LOAD_MODEL_MANAGER_REUSABLE_STREAM_ALLOCATOR_H_

#include <map>
#include <set>

#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "runtime/base.h"

namespace ge {
struct RtStreamStatus;
using RtStreamStatusPtr = std::shared_ptr<RtStreamStatus>;

struct RtStreamStatus {
  rtStream_t stream = nullptr;
  int32_t rt_stream_id;
  std::set<uint32_t> rt_model_id;  // can not reuse streams of its own model
  uint32_t task_num = 0U;
  bool is_valid = true;

  static RtStreamStatusPtr Create(rtStream_t &stream, const int32_t rt_stream_id, const uint32_t rt_model_id,
                                  const uint32_t task_num = 0U) {
    RtStreamStatusPtr stream_status = std::make_shared<RtStreamStatus>();
    GE_ASSERT_NOTNULL(stream_status);

    stream_status->stream = stream;
    stream_status->rt_stream_id = rt_stream_id;
    stream_status->rt_model_id.emplace(rt_model_id);
    stream_status->task_num = task_num;

    return stream_status;
  }
};

struct StreamCompareKey {
  bool operator()(const RtStreamStatusPtr &status1, const RtStreamStatusPtr &status2) const {
    if (status1->task_num == status2->task_num) {
      return status1->stream < status2->stream;
    }
    return (status1->task_num < status2->task_num);
  }
};

class ReusableStreamAllocator {
 public:
  static ReusableStreamAllocator *Create(const bool need_reuse_stream);
  Status GetOrCreateRtStream(rtStream_t &stream, const uint32_t rt_model_id, const int32_t priority,
                             const uint32_t stream_flag, const uint32_t task_num = 0U);
  Status DestroyStream(rtStream_t &stream, const bool is_force_destroy = false);

 private:
  ReusableStreamAllocator() = default;
  ReusableStreamAllocator(const ReusableStreamAllocator &) = delete;
  ReusableStreamAllocator(ReusableStreamAllocator &&) = delete;
  ReusableStreamAllocator operator=(const ReusableStreamAllocator &) = delete;
  ReusableStreamAllocator operator=(ReusableStreamAllocator &&) = delete;

  bool CanStreamBeReused(const RtStreamStatusPtr &stream_status, const uint32_t rt_model_id,
                         const uint32_t task_num) const;
  RtStreamStatusPtr CreateNewStream(rtStream_t &stream, const uint32_t rt_model_id, const int32_t priority,
                                    const uint32_t stream_flag, const uint32_t task_num = 0U) const;
  uint32_t max_task_num_{0U};
  bool is_support_reuse_stream_{false};
  // <<priority, stream_flag>, std::set<RtStreamStatus>>
  std::map<std::pair<int32_t, uint32_t>, std::set<RtStreamStatusPtr, StreamCompareKey>> rt_stream_list_{};
  // to get stream_status easier
  std::map<rtStream_t, RtStreamStatusPtr> stream_ref_;
  std::mutex mutex_;
};
}  // namespace ge
#endif  // GE_GRAPH_LOAD_MODEL_MANAGER_REUSABLE_STREAM_ALLOCATOR_H_
