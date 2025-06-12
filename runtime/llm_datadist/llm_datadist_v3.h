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

namespace llm {
class LLMDataDistV3 : public LLMDataDistV2 {
 public:
  explicit LLMDataDistV3(uint64_t cluster_id) : LLMDataDistV2(cluster_id) {};

  virtual ~LLMDataDistV3() = default;

  ge::Status LLMDataDistInitialize(const std::map<ge::AscendString, ge::AscendString> &options) override;

  void LLMDataDistFinalize() override;

  bool IsInitialized() const override {
    return true;
  }

  ge::Status Link(std::string &cluster_name,
      const std::map<uint64_t, uint32_t> &cluster2rank, std::string &rank_table, uint64_t &comm_id) override {
    return ge::UNSUPPORTED;
  }

  ge::Status Unlink(uint64_t comm_id) override {
    return ge::UNSUPPORTED;
  }

  ge::Status QueryRegisterMemStatus(uint64_t comm_id, RegisterMemoryStatus &status) override {
    return ge::UNSUPPORTED;
  }

  ge::Status AllocateCache(const CacheDesc &cache_desc, Cache &cache,
                           const std::vector<CacheKey> &cache_keys = {}) override {
    return ge::UNSUPPORTED;
  }

  ge::Status DeallocateCache(int64_t cache_id) override {
    return ge::UNSUPPORTED;
  }

  ge::Status RemoveCacheKey(const CacheKey &cache_key) override {
    return ge::UNSUPPORTED;
  }

  ge::Status CopyCache(const CopyCacheParam &copy_cache_param) override {
    return ge::UNSUPPORTED;
  }

  ge::Status SwapBlocks(const Cache &src, const Cache &dst, const uint64_t block_size, const uint32_t type,
                        const std::vector<std::pair<int64_t, int64_t>> &block_mapping) override {
    return ge::UNSUPPORTED;
  }

  ge::Status CheckCapacity(const size_t seq_len) override {
    return ge::UNSUPPORTED;
  }

  ge::Status LinkClustersWithCfg(const std::vector<ClusterInfo> &clusters,
                                 std::vector<ge::Status> &rets,
                                 const LinkCfg &cfg,
                                 const int32_t timeout = -1) override;

  ge::Status UnlinkClustersWithCfg(const std::vector<ClusterInfo> &clusters,
                                   std::vector<ge::Status> &rets,
                                   const LinkCfg &cfg,
                                   const int32_t timeout = -1) override;

  ge::Status UnregisterCache(int64_t cache_id) override;

  ge::Status RegisterCache(const CacheDesc &cache_desc, Cache &cache,
                           const std::vector<CacheKey> &cache_keys = {}) override;

 private:
};
}  // namespace llm
#endif  // CANN_GRAPH_ENGINE_RUNTIME_LLM_ENGINE_INC_LLM_V3_DATADIST_H
