/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef OPTIMIZE_BUFFER_ALLOCATE_BUFFER_POOL_H_
#define OPTIMIZE_BUFFER_ALLOCATE_BUFFER_POOL_H_

#include <queue>
#include "ascir.h"

namespace optimize {
constexpr int32_t kQueueSize = 4;
constexpr int64_t kInvalidSize = -1;
const std::map<ge::Position, size_t> kReuseThresholdMap = {
    {ge::Position::kPositionVecIn, 2UL},
    {ge::Position::kPositionVecOut, 2UL},
};

enum class BuffStatus : int32_t {
  kFree = 0,  // 当前空闲
  kUsed,      // 当前已使用
};

// Buff状态信息Map表，当前包括空闲和使用中两个队列，队列中元素是Buffer Id
using BuffStatusMap = std::map<BuffStatus, std::queue<int64_t>>;

// 1. map<GroupId, BuffStatusMap>，一级结构表示GroupId，GroupId相同的Buffer Id顺序递增，不同的Buffer Id从0开始。
// 2. Alloc分为TQue和TBuf两类，TQue的GroupId分为VecIn和VecOut；TBuf的GroupId参见本文件中`GroupAllNodes`函数中的定义。
using AllocBuffStatusMap = std::map<int64_t, BuffStatusMap>;

class BufferPool {
 public:
  ~BufferPool() = default;
  BufferPool();

  template <typename T>
  std::queue<int64_t> &GetBuffQueue(ge::AllocType type, T group_id, BuffStatus status);

  size_t GetTQueAllocatedIdCount(ge::Position pos);

  int64_t AllocateTQue(ge::Position pos, bool can_reuse_other, int64_t reuse_id, int64_t ref_count = 1);
  int64_t AllocateTBuf(int64_t group_id, bool can_reuse_other, bool pre_tensor_reusable, int64_t input_buf_id,
                       int64_t ref_count = 1);
  void ReleaseTQue(ge::Position pos, int64_t que_id);
  void ReleaseTBuf(int64_t group_id, int64_t buf_id);

 private:
  static void RemoveItem(std::queue<int64_t> &q, const int64_t &target);

  static size_t GetTQueReuseThreshold(ge::Position pos);

  static void EnQue(std::queue<int64_t> &que, int64_t que_id);
  static int64_t DeQue(std::queue<int64_t> &que, int64_t que_id = ge::kIdNone);

  template <typename T>
  int64_t ReuseId(ge::AllocType type, T group_id);
  template <typename T>
  int64_t AllocId(ge::AllocType type, T group_id);

  int64_t GetOrCreateIdRefCount(ge::AllocType type, int64_t id);
  void IncreaseIdRefCount(ge::AllocType type, int64_t id, int64_t ref_count);
  template <typename T>
  void DecreaseIdRefCount(ge::AllocType type, T group_id, int64_t que_id);

  std::map<int64_t, int64_t> *GetTQueSharedMap(ge::Position pos);
  int64_t GetSharedTQueIdByReuseId(ge::Position pos, int64_t reuse_id);
  void UpdateSharedTQueIdByReuseId(ge::Position pos, int64_t reuse_id, int64_t que_id);

  bool CanTQueReuse(ge::Position pos);

  std::map<ge::AllocType, int64_t> cur_id_map_;                           // 记录当前TQue和TBuf分配的ID最大值
  std::map<ge::AllocType, AllocBuffStatusMap> alloc_status_map_;          // TQue和TBuf分配的Id状态信息
  std::map<ge::AllocType, std::map<int64_t, int64_t>> id_ref_count_map_;  // TQue和TBuf分配的Id引用计数
  std::map<ge::Position, std::map<int64_t, int64_t>> que_id_shared_map_;  // TQue共用信息 记录
};
}  // namespace optimize

#endif  // OPTIMIZE_BUFFER_ALLOCATE_BUFFER_POOL_H_
