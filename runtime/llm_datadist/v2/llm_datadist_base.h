/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_INC_LLM_DATADIST_BASE_H
#define AIR_RUNTIME_LLM_ENGINE_INC_LLM_DATADIST_BASE_H

#include <memory>
#include "llm_datadist/llm_engine_types.h"
#include "llm_datadist/llm_error_codes.h"
#include "common/llm_inner_types.h"
#include "common/common.h"

namespace llm {
class LLMDataDistBase {
 public:
  LLMDataDistBase() = default;
  virtual ~LLMDataDistBase() = default;
  virtual ge::Status LLMDataDistInitialize(const std::map<ge::AscendString, ge::AscendString> &options) = 0;

  virtual void LLMDataDistFinalize() = 0;

  virtual bool IsInitialized() const = 0;

  virtual ge::Status LinkClusters(const std::vector<ClusterInfo> &clusters, std::vector<ge::Status> &rets,
                                  const int32_t timeout) {
    (void) clusters;
    (void) rets;
    (void) timeout;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  virtual ge::Status UnlinkClusters(const std::vector<ClusterInfo> &clusters, std::vector<ge::Status> &rets,
                                    const int32_t timeout, bool force_flag = false) {
    (void) clusters;
    (void) rets;
    (void) timeout;
    (void) force_flag;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  virtual ge::Status AllocateCache(const CacheDesc &cache_desc,
                                   Cache &cache,
                                   const std::vector<CacheKey> &cache_keys = {}) {
    (void) cache_desc;
    (void) cache;
    (void) cache_keys;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  virtual ge::Status DeallocateCache(int64_t cache_id) {
    (void) cache_id;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  virtual ge::Status PullCache(int64_t cache_id, const CacheKey &cache_key, const PullCacheParam &pull_cache_param = {}) {
    (void) cache_id;
    (void) cache_key;
    (void) pull_cache_param;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  virtual ge::Status PullBlocks(int64_t cache_id, const CacheKey &cache_key, const PullCacheParam &pull_cache_param = {}) {
    (void) cache_id;
    (void) cache_key;
    (void) pull_cache_param;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  virtual ge::Status CopyCache(const CacheEntry &src_cache_entry, const CacheEntry &dst_cache_entry,
                               const CopyCacheParam &copy_cache_param, const std::vector<int32_t> &device_ids) {
    (void) src_cache_entry;
    (void) dst_cache_entry;
    (void) copy_cache_param;
    (void) device_ids;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  virtual ge::Status SwitchRole(const std::string &role, const std::map<std::string, std::string> &options) {
    (void) role;
    (void) options;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  virtual ge::Status SwapBlocks(const Cache &src, const Cache &dst, const uint64_t block_size, const uint32_t type,
                                const std::vector<std::pair<int64_t, int64_t>> &block_mapping) {
    (void) src;
    (void) dst;
    (void) block_size;
    (void) type;
    (void) block_mapping;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  virtual ge::Status Link(std::string &cluster_name,
                          const std::map<uint64_t, uint32_t> &cluster2rank, std::string &rank_table, uint64_t &comm_id) {
    (void) cluster_name;
    (void) cluster2rank;
    (void) rank_table;
    (void) comm_id;
    return ge::UNSUPPORTED;
  }

  virtual ge::Status Unlink(uint64_t comm_id) {
    (void) comm_id;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  virtual ge::Status QueryRegisterMemStatus(uint64_t comm_id, RegisterMemoryStatus &status) {
    (void) comm_id;
    (void) status;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  virtual ge::Status RegisterCache(const CacheDesc &cache_desc, Cache &cache, const std::vector<CacheKey> &cache_keys = {}) {
    (void) cache_desc;
    (void) cache;
    (void) cache_keys;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  virtual ge::Status RemoveCacheKey(const CacheKey &cache_key) {
    (void) cache_key;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  virtual ge::Status CopyCache(const CopyCacheParam &copy_cache_param) {
    (void) copy_cache_param;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  virtual ge::Status CheckCapacity(const size_t seq_len) {
    (void) seq_len;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  virtual ge::Status TransferCache(const uint64_t task_id, const TransferCacheConfig &transfer_cache_config,
                                   const TransferBlockConfig &transfer_block_config) {
    (void) task_id;
    (void) transfer_cache_config;
    (void) transfer_block_config;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  virtual ge::Status UnregisterCache(int64_t cache_id) {
    (void) cache_id;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  virtual ge::Status RemapRegisteredMemory(const std::vector<LLMMemInfo> &mem_infos) {
    (void) mem_infos;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }
};

class LLMDataDistFactory {
 public:
  static std::unique_ptr<LLMDataDistBase> Create(const ge::AscendString &local_comm_res, uint64_t cluster_id);
};
}  // namespace llm
#endif  // AIR_RUNTIME_LLM_ENGINE_INC_LLM_DATADIST_BASE_H
