/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "cached_exe_graph_resource_guard.h"
#include "exe_graph/runtime/kernel_context.h"

namespace gert {
void *CachedResourceGuard::ResetNodesFrozenIndgreeArray(std::unique_ptr<uint8_t[]> nodes_indgree_array) {
  nodes_frozen_indgree_array_guarder_ = std::move(nodes_indgree_array);
  return nodes_frozen_indgree_array_guarder_.get();
}
void *CachedResourceGuard::ResetNodesFrozenIndgreeBackupArray(std::unique_ptr<uint8_t[]> nodes_indgree_array) {
  nodes_frozen_indgree_array_backup_guarder_ = std::move(nodes_indgree_array);
  return nodes_frozen_indgree_array_backup_guarder_.get();
}
void *CachedResourceGuard::ResetIsFeedNodeWatchersArray(std::unique_ptr<uint8_t[]> is_feed_node_watchers_array) {
  is_feed_node_watchers_array_guarder_ = std::move(is_feed_node_watchers_array);
  return is_feed_node_watchers_array_guarder_.get();
}

void ResourceGuardWithCache::ResetAnyValue(std::unique_ptr<uint8_t[]> any_values, size_t count) {
  any_values_num_ = count;
  any_values_guard_ = std::move(any_values);
}

GraphExecutionCacheModule *ResourceGuardWithCache::GetCacheModule() {
  return &rcm_;
}

void ResourceGuardWithCache::PushCachedResourceGuard(std::unique_ptr<ResourceGuard> &resource_guard) {
  resource_guards_.emplace_back(std::move(resource_guard.release()));
}
}
