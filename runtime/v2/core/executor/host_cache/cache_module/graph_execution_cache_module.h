/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_GRAPH_EXECUTION_CACHE_MODULE_H
#define AIR_CXX_RUNTIME_V2_GRAPH_EXECUTION_CACHE_MODULE_H
#include <cstdint>
#include <queue>
#include "core/executor/host_cache/execution_data/cached_execution_data.h"
#include "graph/cache_policy/cache_policy.h"
#include "runtime_cache_desc.h"

namespace gert {
using CachedExecutionDataPtr = std::shared_ptr<CachedExecutionData>;
using CacheExecutionDataId = uint64_t;
using RuntimeCacheDescPtr = std::shared_ptr<ge::RuntimeCacheDesc>;

class GraphExecutionCacheModule {
 public:
  GraphExecutionCacheModule() = default;
  void Initialize(CachedExecutionData **eds, size_t ed_num);
  void Finalize();

  CachedExecutionData *GetFreeCachedExecutionData();
  CachedExecutionData *FindCache(const CachedExecutionData *ed);
  ge::Status AddCache(CachedExecutionData *ed);

 private:
  ge::Status DoAging();
  ge::Status GetCurCacheDescFromExecutionData(const CachedExecutionData *ed, RuntimeCacheDescPtr &cache_desc) const;
  ge::Status GetShapesFromExecutionData(const CachedExecutionData *ed, std::vector<gert::Shape> &shapes) const;
  void LogCacheInfo(const CachedExecutionData *ed, ge::CacheItemId cache_item_id) const;

 private:
  std::unique_ptr<ge::CachePolicy> rcp_;
  std::unordered_map<ge::CacheItemId, CachedExecutionData *> id_2_eds_;
  std::queue<CachedExecutionData *> free_eds_;
};
}  // namespace gert

#endif  // AIR_CXX_RUNTIME_V2_GRAPH_EXECUTION_CACHE_MODULE_H
