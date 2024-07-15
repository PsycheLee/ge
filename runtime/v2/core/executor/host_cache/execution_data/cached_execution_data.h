/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_CORE_EXECUTOR_CACHED_EXECUTION_DATA_H_
#define AIR_CXX_RUNTIME_V2_CORE_EXECUTOR_CACHED_EXECUTION_DATA_H_
#include <stdlib.h>
#include <securec.h>
#include "core/executor/executor_base_def.h"
#include "core/executor/topological/execution_data/topological_execution_data.h"
#include "core/executor_error_code.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct CachedExecutionData {
  TopologicalExecutionData topo_ed;
  UINT32 cache_id;
  int64_t *node_frozen_indegrees;
  int64_t *node_frozen_indegrees_backup;
  // 长度为nodes_num的数组，里面非0的位置的index表示feed data的watcher
  int64_t *is_feed_node_watchers;
  KernelStatus DoAging() {
    cache_id = UINT32_MAX;
    auto total_size = topo_ed.base_ed.node_num * sizeof(int64_t);
    if (memcpy_s(node_frozen_indegrees, total_size, node_frozen_indegrees_backup, total_size) != EOK) {
      return kStatusFailed;
    }
    if (memcpy_s(topo_ed.node_indegrees, total_size, topo_ed.node_indegrees_backup, total_size) != EOK) {
      return kStatusFailed;
    }
    return kStatusSuccess;
  }
} CachedExecutionData;
#ifdef __cplusplus
}
#endif
#endif  // AIR_CXX_RUNTIME_V2_CORE_EXECUTOR_CACHED_EXECUTION_DATA_H_
