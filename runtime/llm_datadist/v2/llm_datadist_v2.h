/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_RUNTIME_LLM_ENGINE_INC_LLM_V2_DATADIST_H
#define CANN_GRAPH_ENGINE_RUNTIME_LLM_ENGINE_INC_LLM_V2_DATADIST_H

#include "ge/ge_ir_build.h"
#include "common/llm_inner_types.h"
#include "llm_datadist_base.h"
#include "link_mgr/comm_link_manager.h"
#include "cache_mgr/data_cache_engine.h"
#include "hccl/hccl_adapter.h"
#include "link_mgr/comm_entity_manager.h"
#include "cache_mgr/cache_manager.h"

namespace llm {
class LLMDataDistV2 : public LLMDataDistBase {
 public:
  explicit LLMDataDistV2(uint64_t cluster_id) : cluster_id_(cluster_id) {};

  ~LLMDataDistV2() override;

  ge::Status LLMDataDistInitialize(const std::map<ge::AscendString, ge::AscendString> &options) override;

  void LLMDataDistFinalize() override;

  ge::Status Link(std::string &cluster_name,
                  const std::map<uint64_t, uint32_t> &cluster2rank, std::string &rank_table, uint64_t &comm_id) override;

  ge::Status Unlink(uint64_t comm_id) override;

  ge::Status QueryRegisterMemStatus(uint64_t comm_id, RegisterMemoryStatus &status) override;

  ge::Status RegisterCache(const CacheDesc &cache_desc, Cache &cache, const std::vector<CacheKey> &cache_keys = {}) override;

  ge::Status AllocateCache(const CacheDesc &cache_desc, Cache &cache, const std::vector<CacheKey> &cache_keys = {}) override;

  ge::Status DeallocateCache(int64_t cache_id) override;

  ge::Status RemoveCacheKey(const CacheKey &cache_key) override;

  ge::Status RemapRegisteredMemory(const std::vector<LLMMemInfo> &mem_infos) override;

  ge::Status PullCache(int64_t cache_id, const CacheKey &cache_key, const PullCacheParam &pull_cache_param = {}) override;

  ge::Status PullBlocks(int64_t cache_id, const CacheKey &cache_key, const PullCacheParam &pull_cache_param = {}) override;

  ge::Status CopyCache(const CopyCacheParam &copy_cache_param) override;

  ge::Status SwapBlocks(const Cache &src, const Cache &dst, const uint64_t block_size, const uint32_t type,
                        const std::vector<std::pair<int64_t, int64_t>> &block_mapping) override;

  ge::Status CheckCapacity(const size_t seq_len) override;

  ge::Status TransferCache(const uint64_t task_id, const TransferCacheConfig &transfer_cache_config,
                           const TransferBlockConfig &transfer_block_config) override;

  bool IsInitialized() const override;

 protected:
  uint64_t cluster_id_;
  std::atomic<bool> is_initialized_{false};
  std::mutex mutex_;
  std::unique_ptr<CommLinkManager> comm_link_mgr_;
  std::unique_ptr<DataCacheEngine> data_cache_engine_;
  std::unique_ptr<CommEntityManager> comm_entity_manager_;
  std::unique_ptr<CommMemManager> comm_mem_manager_;
  std::unique_ptr<CacheManager> cache_manager_;
  void *statistic_timer_handle_{nullptr};
  std::mutex transfer_mutex_;

 private:
  void DoInnerFinalize();
  virtual ge::Status DoInitialize(const std::map<ge::AscendString, ge::AscendString> &options);
  virtual void DoFinalize();

  std::atomic<bool> inner_initialized_{false};
};
}  // namespace llm
#endif  // CANN_GRAPH_ENGINE_RUNTIME_LLM_ENGINE_INC_LLM_V2_DATADIST_H
