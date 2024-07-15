/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_INC_FRAMEWORK_RUNTIME_CACHED_EXE_GRAPH_RESOURCE_GUARD_H_
#define AIR_CXX_INC_FRAMEWORK_RUNTIME_CACHED_EXE_GRAPH_RESOURCE_GUARD_H_
#include "runtime/exe_graph_resource_guard.h"
#include "core/executor/host_cache/cache_module/graph_execution_cache_module.h"
namespace gert {
class VISIBILITY_EXPORT CachedResourceGuard : public TopologicalResourceGuard {
 public:
  void *ResetNodesFrozenIndgreeArray(std::unique_ptr<uint8_t[]> nodes_indgree_array);
  void *ResetNodesFrozenIndgreeBackupArray(std::unique_ptr<uint8_t[]> nodes_indgree_array);
  void *ResetIsFeedNodeWatchersArray(std::unique_ptr<uint8_t[]> is_feed_node_watchers_array);

 private:
  std::unique_ptr<uint8_t[]> nodes_frozen_indgree_array_guarder_;
  std::unique_ptr<uint8_t[]> nodes_frozen_indgree_array_backup_guarder_;
  std::unique_ptr<uint8_t[]> is_feed_node_watchers_array_guarder_;
};

class VISIBILITY_EXPORT ResourceGuardWithCache : public ResourceGuard {
 public:
  void ResetAnyValue(std::unique_ptr<uint8_t[]> any_values, size_t count);
  GraphExecutionCacheModule *GetCacheModule();
  void PushCachedResourceGuard(std::unique_ptr<ResourceGuard> &resource_guard);
 private:
  size_t any_values_num_;
  std::unique_ptr<uint8_t[]> any_values_guard_;

  std::vector<std::unique_ptr<ResourceGuard>> resource_guards_;
  gert::GraphExecutionCacheModule rcm_;
};
}
#endif  // AIR_CXX_INC_FRAMEWORK_RUNTIME_CACHED_EXE_GRAPH_RESOURCE_GUARD_H_
