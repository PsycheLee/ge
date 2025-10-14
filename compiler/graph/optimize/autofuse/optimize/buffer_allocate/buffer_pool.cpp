/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "buffer_pool.h"

namespace optimize {
BufferPool::BufferPool() {
  // 初始化TQue和TBuf两种分配类型的id状态信息记录表
  alloc_status_map_[ge::AllocType::kAllocTypeQueue] = AllocBuffStatusMap();
  alloc_status_map_[ge::AllocType::kAllocTypeBuffer] = AllocBuffStatusMap();
  cur_id_map_[ge::AllocType::kAllocTypeBuffer] = 0;
  cur_id_map_[ge::AllocType::kAllocTypeQueue] = 0;

  // 初始化TQue之间的共用信息表，可分为VecIn和VecOut，但当前只支持VecIn之间共享，VecOut之间暂不支持共享
  que_id_shared_map_[ge::Position::kPositionVecIn] = std::map<int64_t, int64_t>();

  // 初始化TQue依赖引用计数表
  id_ref_count_map_[ge::AllocType::kAllocTypeQueue] = std::map<int64_t, int64_t>();   // TQue-VecIn引用计数
  id_ref_count_map_[ge::AllocType::kAllocTypeBuffer] = std::map<int64_t, int64_t>();  // TBuf引用计数
}

template <typename T>
std::queue<int64_t> &BufferPool::GetBuffQueue(const ge::AllocType type, const T group_id, const BuffStatus status) {
  if (alloc_status_map_.find(type) == alloc_status_map_.end()) {
    alloc_status_map_[type] = AllocBuffStatusMap();
  }
  const auto gid = static_cast<int64_t>(group_id);
  auto &alloc_map = alloc_status_map_[type];
  if (alloc_map.find(gid) == alloc_map.end()) {
    alloc_map[gid] = BuffStatusMap();
  }
  auto &group_id_map = alloc_map.find(gid)->second;
  if (group_id_map.find(status) == group_id_map.end()) {
    group_id_map[status] = std::queue<int64_t>();
  }
  return group_id_map.find(status)->second;
}

/**
 * 获取TQue总共分配的id数量，区分VecIn和VecOut
 */
size_t BufferPool::GetTQueAllocatedIdCount(const ge::Position pos) {
  const auto &free_que = GetBuffQueue(ge::AllocType::kAllocTypeQueue, pos, BuffStatus::kFree);
  const auto &used_que = GetBuffQueue(ge::AllocType::kAllocTypeQueue, pos, BuffStatus::kUsed);
  return free_que.size() + used_que.size();
}

/**
 * 对外接口，分配一个TQue ID
 */
int64_t BufferPool::AllocateTQue(const ge::Position pos, const bool can_reuse_other, const int64_t reuse_id,
                                 const int64_t ref_count) {
  constexpr auto tque = ge::AllocType::kAllocTypeQueue;
  // 优先考虑TQue共用
  int64_t que_id = GetSharedTQueIdByReuseId(pos, reuse_id);
  // 其次考虑TQue复用
  if (que_id == ge::kIdNone && can_reuse_other && CanTQueReuse(pos)) {
    que_id = ReuseId(tque, pos);
  }
  // 最后考虑分配新TQue
  if (que_id == ge::kIdNone) {
    que_id = AllocId(tque, pos);
  }
  UpdateSharedTQueIdByReuseId(pos, reuse_id, que_id);
  IncreaseIdRefCount(tque, que_id, ref_count);
  return que_id;
}
/**
 * 对外接口，分配一个TBuf ID
 */
int64_t BufferPool::AllocateTBuf(const int64_t group_id, const bool can_reuse_other, const bool pre_tensor_reusable,
                                 const int64_t input_buf_id, const int64_t ref_count) {
  constexpr auto tbuf = ge::AllocType::kAllocTypeBuffer;
  // 优先复用输入TBuf空间（inplace计算）
  int64_t buf_id = ge::kIdNone;
  if (pre_tensor_reusable && can_reuse_other) {
    buf_id = input_buf_id;
  }
  // 其次考虑复用空闲的TBuf空间
  if (buf_id == ge::kIdNone && can_reuse_other) {
    buf_id = ReuseId(tbuf, group_id);
  }
  // 最后考虑分配新TBuf
  if (buf_id == ge::kIdNone) {
    buf_id = AllocId(tbuf, group_id);
  }
  IncreaseIdRefCount(tbuf, buf_id, ref_count);
  return buf_id;
}

/**
 * 对外接口，释放指定的TQue ID
 */
void BufferPool::ReleaseTQue(const ge::Position pos, const int64_t que_id) {
  DecreaseIdRefCount(ge::AllocType::kAllocTypeQueue, pos, que_id);
}
/**
 * 对外接口，释放指定的TBuf ID
 */
void BufferPool::ReleaseTBuf(const int64_t group_id, const int64_t buf_id) {
  DecreaseIdRefCount(ge::AllocType::kAllocTypeBuffer, group_id, buf_id);
}

/**
 * 从队列中移除指定元素，保持队列顺序（效率低）
 */
void BufferPool::RemoveItem(std::queue<int64_t> &q, const int64_t &target) {
  std::deque<int64_t> temp;  // 临时容器

  // 将非目标元素转移到临时容器
  while (!q.empty()) {
    int64_t front = q.front();
    q.pop();
    if (front != target) {
      temp.push_back(front);
    }
  }

  // 将临时容器中的元素放回队列
  for (const int64_t &elem : temp) {
    q.push(elem);
  }
}

/**
 * 获取TQue复用阈值
 */
size_t BufferPool::GetTQueReuseThreshold(const ge::Position pos) {
  if (kReuseThresholdMap.find(pos) == kReuseThresholdMap.end()) {
    return 0UL;
  }
  return kReuseThresholdMap.find(pos)->second;
}

/**
 * 内部接口：将元素入队
 */
void BufferPool::EnQue(std::queue<int64_t> &que, const int64_t que_id) {
  if (que_id != ge::kIdNone) {
    que.push(que_id);
  }
}
/**
 * 内部接口：将元素出队
 */
int64_t BufferPool::DeQue(std::queue<int64_t> &que, const int64_t que_id) {
  if (que.empty()) {
    return ge::kIdNone;
  }
  int64_t used_que_id = que_id;
  if (used_que_id == ge::kIdNone) {
    used_que_id = que.front();
    que.pop();
  } else {
    RemoveItem(que, que_id);
  }
  return used_que_id;
}

/**
 * 内部接口：复用一个空闲的ID，若没有空闲的ID，则返回ge::kIdNone
 */
template <typename T>
int64_t BufferPool::ReuseId(const ge::AllocType type, const T group_id) {
  auto &free_que = GetBuffQueue(type, group_id, BuffStatus::kFree);
  auto &used_que = GetBuffQueue(type, group_id, BuffStatus::kUsed);
  const auto new_buff_id = DeQue(free_que);
  if (new_buff_id != ge::kIdNone) {
    EnQue(used_que, new_buff_id);
  }
  return new_buff_id;
}
/**
 * 内部接口：分配一个新的ID，并将其入队
 */
template <typename T>
int64_t BufferPool::AllocId(const ge::AllocType type, const T group_id) {
  auto &used_que = GetBuffQueue(type, group_id, BuffStatus::kUsed);
  const int64_t new_id = cur_id_map_[type]++;
  EnQue(used_que, new_id);
  return new_id;
}
/**
 * 内部接口：获取ID的引用计数，若ID不存在，则创建并返回0
 */
int64_t BufferPool::GetOrCreateIdRefCount(const ge::AllocType type, const int64_t id) {
  if (id_ref_count_map_.find(type) == id_ref_count_map_.end()) {
    id_ref_count_map_[type] = std::map<int64_t, int64_t>();
  }
  if (id_ref_count_map_[type].find(id) == id_ref_count_map_[type].end()) {
    id_ref_count_map_[type][id] = 0;
  }
  return id_ref_count_map_[type][id];
}
/**
 * 内部接口：增加ID的引用计数，若ID不存在，直接返回。
 */
void BufferPool::IncreaseIdRefCount(const ge::AllocType type, const int64_t id, const int64_t ref_count) {
  if (id == ge::kIdNone) {
    return;
  }
  (void)GetOrCreateIdRefCount(type, id);
  id_ref_count_map_[type][id] += ref_count;
}
/**
 * 内部接口：减少ID的引用计数，若引用计数为0，则将ID入队空闲队列。若ID不存在，直接返回。
 */
template <typename T>
void BufferPool::DecreaseIdRefCount(const ge::AllocType type, const T group_id, const int64_t que_id) {
  if (que_id == ge::kIdNone) {
    return;
  }
  if (GetOrCreateIdRefCount(type, que_id) > 0) {
    id_ref_count_map_[type][que_id]--;
  }
  if (id_ref_count_map_[type][que_id] == 0) {
    // 从使用队列中弹出，加入空闲队列
    auto &used_que = GetBuffQueue(type, group_id, BuffStatus::kUsed);
    DeQue(used_que, que_id);
    auto &free_que = GetBuffQueue(type, group_id, BuffStatus::kFree);
    EnQue(free_que, que_id);
  }
}

/**
 * 内部接口：获取TQue的共享ID映射表，若不存在，则返回nullptr
 */
std::map<int64_t, int64_t> *BufferPool::GetTQueSharedMap(const ge::Position pos) {
  if (que_id_shared_map_.find(pos) == que_id_shared_map_.end()) {
    return nullptr;
  }
  return &que_id_shared_map_[pos];
}
/**
 * 内部接口：根据复用ID获取共享的TQue ID，若不存在，则返回ge::kIdNone
 */
int64_t BufferPool::GetSharedTQueIdByReuseId(const ge::Position pos, const int64_t reuse_id) {
  const auto &shared_map_ptr = GetTQueSharedMap(pos);
  if (shared_map_ptr != nullptr && shared_map_ptr->find(reuse_id) != shared_map_ptr->end()) {
    return shared_map_ptr->find(reuse_id)->second;
  }
  return ge::kIdNone;
}
/**
 * 内部接口：根据复用ID更新共享的TQue ID，若映射表不存在或ID为ge::kIdNone，则直接返回。
 */
void BufferPool::UpdateSharedTQueIdByReuseId(const ge::Position pos, const int64_t reuse_id, const int64_t que_id) {
  const auto &shared_map_ptr = GetTQueSharedMap(pos);
  if (shared_map_ptr != nullptr && que_id != ge::kIdNone) {
    shared_map_ptr->emplace(reuse_id, que_id);
  }
}

/**
 * 内部接口：判断TQue是否可以复用，若空闲队列或使用队列大小超过复用阈值，则返回true
 */
bool BufferPool::CanTQueReuse(const ge::Position pos) {
  const auto &free_que = GetBuffQueue(ge::AllocType::kAllocTypeQueue, pos, BuffStatus::kFree);
  const auto &used_que = GetBuffQueue(ge::AllocType::kAllocTypeQueue, pos, BuffStatus::kUsed);
  const auto tque_reuse_threshold = GetTQueReuseThreshold(pos);
  return free_que.size() >= tque_reuse_threshold || used_que.size() >= tque_reuse_threshold;
}
}  // namespace optimize
