/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_RUNTIME_LLM_ENGINE_INC_LLM_V3_DATADIST_H
#define CANN_GRAPH_ENGINE_RUNTIME_LLM_ENGINE_INC_LLM_V3_DATADIST_H

#include "llm_datadist_v2.h"
#include "link_mgr/llm_link_manager.h"
#include "link_mgr/link_entity_manager.h"
#include "cache_mgr/reg_mem_manager.h"

namespace llm {
class LLMDataDistV3 : public LLMDataDistV2 {
 public:
  explicit LLMDataDistV3(uint64_t cluster_id) : LLMDataDistV2(cluster_id) {};

  ~LLMDataDistV3() override;

  ge::Status Link(std::string &cluster_name,
      const std::map<uint64_t, uint32_t> &cluster2rank, std::string &rank_table, uint64_t &comm_id) override {
    (void) cluster_name;
    (void) cluster2rank;
    (void) rank_table;
    (void) comm_id;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  ge::Status Unlink(uint64_t comm_id) override {
    (void) comm_id;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  ge::Status QueryRegisterMemStatus(uint64_t comm_id, RegisterMemoryStatus &status) override {
    (void) comm_id;
    (void) status;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  ge::Status AllocateCache(const CacheDesc &cache_desc, Cache &cache,
                           const std::vector<CacheKey> &cache_keys = {}) override {
    (void) cache_desc;
    (void) cache;
    (void) cache_keys;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  ge::Status DeallocateCache(int64_t cache_id) override {
    (void) cache_id;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  ge::Status RemoveCacheKey(const CacheKey &cache_key) override {
    (void) cache_key;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  ge::Status CopyCache(const CopyCacheParam &copy_cache_param) override {
    (void) copy_cache_param;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  ge::Status SwapBlocks(const Cache &src, const Cache &dst, const uint64_t block_size, const uint32_t type,
                        const std::vector<std::pair<int64_t, int64_t>> &block_mapping) override {
    (void) src;
    (void) dst;
    (void) block_size;
    (void) type;
    (void) block_mapping;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  ge::Status CheckCapacity(const size_t seq_len) override {
    (void) seq_len;
    GELOGE(ge::UNSUPPORTED, "The feature is not supported.");
    return ge::UNSUPPORTED;
  }

  ge::Status LinkClusters(const std::vector<ClusterInfo> &clusters, std::vector<ge::Status> &rets,
                          const int32_t timeout) override;

  ge::Status UnlinkClusters(const std::vector<ClusterInfo> &clusters, std::vector<ge::Status> &rets,
                            const int32_t timeout, bool force_flag = false) override;

  ge::Status UnregisterCache(int64_t cache_id) override;

  ge::Status RemapRegisteredMemory(const std::vector<LLMMemInfo> &mem_infos) override;

  ge::Status SwitchRole(const std::string &role, const std::map<std::string, std::string> &options) override;

 private:
  ge::Status DoInitialize(const std::map<ge::AscendString, ge::AscendString> &options) override;
  void DoFinalize() override;
  void DoInnerFinalize();

  std::atomic<bool> inner_initialized_{false};
  std::string role_;
  std::unique_ptr<LLMLinkManager> llm_link_mgr_;
  std::unique_ptr<RegMemManager> reg_mem_manager_;
  std::unique_ptr<LinkEntityManager> link_entity_manager_;
};
}  // namespace llm
#endif  // CANN_GRAPH_ENGINE_RUNTIME_LLM_ENGINE_INC_LLM_V3_DATADIST_H
