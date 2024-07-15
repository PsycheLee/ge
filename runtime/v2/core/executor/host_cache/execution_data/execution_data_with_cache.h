/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_CORE_EXECUTOR_EXECUTION_DATA_WITH_CACHE_H_
#define AIR_CXX_RUNTIME_V2_CORE_EXECUTOR_EXECUTION_DATA_WITH_CACHE_H_
#include <stdlib.h>
#include "core/executor/executor_base_def.h"
#include "core/executor/host_cache/cache_module/graph_execution_cache_module.h"
#include "cached_execution_data.h"
#include "cached_exe_graph_resource_guard.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef struct CachedExecutionDataWithCM {
  CachedExecutionData cache_ed;
  CachedExecutionData *current_cache_ed;
  UINT32 cache_capacity;
  gert::GraphExecutionCacheModule *rcm;
} CachedExecutionDataWithCM;
#ifdef __cplusplus
}
#endif
#endif  // AIR_CXX_RUNTIME_V2_CORE_EXECUTOR_EXECUTION_DATA_WITH_CACHE_H_
