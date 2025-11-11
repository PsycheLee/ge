/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef BUILT_IN_LLM_COMMON_CACHE_MANAGER_H_
#define BUILT_IN_LLM_COMMON_CACHE_MANAGER_H_

#include <mutex>
#include "flow_func/meta_multi_func.h"
#include "flow_func/meta_params.h"
#include "flow_func/meta_run_context.h"
#include "flow_func/tensor_data_type.h"
#include "llm_common/llm_common.h"
#include "llm_common/cluster_manager.h"

namespace FlowFunc {
using CacheIndex = std::pair<uint64_t, uint64_t>;  // reqId or prefixId, modelId

class CacheManager {
public:
    static CacheManager &GetInstance();
    FsmStatus AllocateCache(const std::shared_ptr<MetaRunContext> &run_context,
                            const AllocateCacheReqInfo &req_info,
                            uint64_t *data_addresses);
    FsmStatus DeallocateCache(int64_t cache_id);
    FsmStatus RemoveCacheIndex(const CacheIndex &cache_index,
                               bool is_prefix,
                               uint32_t num_tensor_indices = 0,
                               const TransferInfo *tensor_indices = nullptr);
    FsmStatus CopyBlockCache(const CopyCacheReqInfo &req_info) const;
    FsmStatus CopyCache(const CopyCacheReqInfo &req_info) const;
    FsmStatus PullCache(PullKvReqInfo *req_info, ClusterManager &cluster_manager, uint64_t start_tick) const;
    FsmStatus TransferCache(TransferKvReqInfo *req_info, ClusterManager &cluster_manager, uint64_t start_tick) const;
    bool GetCacheEntry(const CacheIndex &cache_index, CacheEntry &cache_entry, bool is_prefix) const;
    bool GetCacheEntry(int64_t cache_id, CacheEntry &cache_entry) const;
    bool GetCacheIndex(const std::pair<int64_t, uint32_t> &cache_id_and_batch_index, CacheIndex &cache_index) const;
    void Enable();
    bool IsEnabled() const;
    FsmStatus CheckAddr(uint64_t addr, uint64_t check_size);

private:
    void RemoveAddrToSize(const CacheEntry &cache_entry);
    static FsmStatus CheckCopyCacheParam(const CacheEntry &src_cache_entry, const CacheEntry &dst_cache_entry,
                                         const CopyCacheReqInfo &req_info, uint64_t &copy_size);
    void AddCacheIndices(CacheEntry &cache_entry, const AllocateCacheReqInfo &req_info,
                         const std::vector<CacheIndex> &cache_indices);
    void AddCacheIndicesForBlocks(const AllocateCacheReqInfo &req_info,
                                  const std::vector<CacheIndex> &cache_indices);
    FsmStatus CheckAndCreateCacheIndices(const AllocateCacheReqInfo &req_info,
                                         std::vector<CacheIndex> &cache_indices) const;
    const CacheEntry *DoGetCacheEntry(int64_t cache_id) const;
    static FsmStatus CheckTensorIndices(const PullKvReqInfo &req_info,
                                        const CacheEntry &cache_entry,
                                        bool enable_page_attention);
    static FsmStatus CheckReqInfo(const CacheEntry &cache_entry, PullKvReqInfo *req_info, bool &enable_page_attention);

    mutable std::mutex mu_;
    bool enabled_ = false;
    std::map<int64_t, CacheEntry> cache_id_to_entry_;
    std::map<CacheIndex, int64_t> cache_index_to_id_;
    std::map<CacheIndex, int64_t> prefix_index_to_id_;
    std::map<std::pair<int64_t, uint32_t>, CacheIndex> cache_id_and_batch_id_to_cache_index_;
    std::map<uint64_t, uint64_t> addr_to_size_;
};
}  // namespace FlowFunc

#endif  // BUILT_IN_LLM_COMMON_CACHE_MANAGER_H_