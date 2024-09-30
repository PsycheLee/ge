/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_COMMON_CACHE_ENGINE_H_
#define AIR_RUNTIME_LLM_ENGINE_COMMON_CACHE_ENGINE_H_

#include "common/llm_flow_service.h"

namespace llm {
class CacheEngine {
 public:
  explicit CacheEngine(LlmFlowService *llm_flow_service) : llm_flow_service_(llm_flow_service) {}
  ~CacheEngine() = default;
  ge::Status Allocate(const CacheDesc &cache_desc,
                      const std::vector<CacheKey> &cache_keys,
                      Cache &cache);
  ge::Status Deallocate(int64_t cache_id);
  ge::Status RemoveCacheKey(const CacheKey &cache_key);
  ge::Status PullCache(int64_t cache_id, const CacheKey &cache_key, const PullCacheParam &pull_cache_param);
  ge::Status CopyCache(const CopyCacheParam &copy_cache_param);
  ge::Status GetCacheTensors(int64_t cache_id,
                             std::vector<ge::Tensor> &outputs,
                             int32_t tensor_index);
  ge::Status SwapBlocks(const Cache &src, const Cache &dst, const uint64_t block_size, const uint32_t type,
                        const std::vector<std::pair<int64_t, int64_t>> &block_mapping);

  void SetSwapDeviceId(const int32_t device_id) {
    device_id_ = device_id;
  }

 private:
  ge::Status SwapInBlocks(const std::vector<uintptr_t> &src_addrs, const std::vector<uintptr_t> &dst_addrs,
                          const uint64_t block_size, const std::vector<std::pair<int64_t, int64_t>> &block_mapping);
  ge::Status SwapOutBlocks(const std::vector<uintptr_t> &src_addrs, const std::vector<uintptr_t> &dst_addrs,
                           const uint64_t block_size, const std::vector<std::pair<int64_t, int64_t>> &block_mapping);
  std::mutex mu_;
  std::atomic_int64_t cache_id_gen_{1};
  LlmFlowService *llm_flow_service_;
  std::map<int64_t, CacheDesc> cache_id_to_desc_;
  int32_t device_id_{0};
};
}  // namespace llm

#endif  // AIR_RUNTIME_LLM_ENGINE_COMMON_CACHE_ENGINE_H_
