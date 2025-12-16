/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/model/external_allocator_manager.h"
#include "framework/common/debug/ge_log.h"

namespace ge {
std::mutex ExternalAllocatorManager::stream_to_external_allocator_Mutex_;
std::map<const void *const, AllocatorPtr> ExternalAllocatorManager::stream_to_external_allocator_;

void ExternalAllocatorManager::SetExternalAllocator(const void *const stream, AllocatorPtr allocator) {
  const std::unique_lock<std::mutex> lk(stream_to_external_allocator_Mutex_);
  stream_to_external_allocator_[stream] = allocator;
}

void ExternalAllocatorManager::DeleteExternalAllocator(const void *const stream) {
  const std::unique_lock<std::mutex> lk(stream_to_external_allocator_Mutex_);
  (void)stream_to_external_allocator_.erase(stream);
}

AllocatorPtr ExternalAllocatorManager::GetExternalAllocator(const void *const stream) {
  const std::unique_lock<std::mutex> lk(stream_to_external_allocator_Mutex_);
  const auto iter = stream_to_external_allocator_.find(stream);
  if (iter != stream_to_external_allocator_.end()) {
    GELOGI("Get external allocator success, stream:%p, allocator:%p.", stream, iter->second.get());
    return iter->second;
  }
  return nullptr;
}
}  // namespace ge
