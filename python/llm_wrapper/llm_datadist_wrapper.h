/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_PYTHON_LLM_WRAPPER_LLM_DATADIST_WRAPPER_H
#define AIR_PYTHON_LLM_WRAPPER_LLM_DATADIST_WRAPPER_H

#include "llm_datadist.h"
#include "llm_engine_wrapper.h"

namespace llm {
class LLMDataDistWrapper {
 public:
  explicit LLMDataDistWrapper(uint64_t cluster_id);
  ~LLMDataDistWrapper();

  ge::Status Init(const std::map<std::string, std::string> &options);
  void Finalize() const;

  // Cluster Functions
  std::pair<ge::Status, std::vector<ge::Status>> LinkClusters(const std::vector<llm::ClusterInfo> &clusters,
                                                              int32_t timeout);
  std::pair<ge::Status, std::vector<ge::Status>> UnLinkClusters(const std::vector<llm::ClusterInfo> &clusters,
                                                                int32_t timeout);
  // Cache Functions
  std::pair<ge::Status, Cache> AllocateCache(const CacheDesc &cache_desc,
                                             const std::vector<CacheKey> &cache_keys);

  ge::Status DeallocateCache(int64_t cache_id);

  ge::Status RemoveCacheKey(const CacheKey &cache_key);

  ge::Status PullCache(int64_t cache_id, const CacheKey &cache_key, const PullCacheParam &pull_cache_param);

  ge::Status CopyCache(const CopyCacheParam &copy_cache_param);

  std::pair<ge::Status, std::vector<ge::Tensor>> GetCacheTensors(int64_t cache_id,
                                                                 int32_t tensor_index);

  // Model Functions
  std::pair<ge::Status, int64_t> AddModel(const std::map<std::string, std::string> &options);

  ge::Status SwitchRole(const std::string &role, const std::map<std::string, std::string> &options);

  std::pair<ge::Status, std::vector<ge::Tensor>> RunModel(
      uint64_t model_id,
      const std::map<int32_t, std::vector<ge::Tensor>> &device_id_to_inputs,
      const std::string &req_desc);

 private:
  std::unique_ptr<LLMDataDist> llm_engine_;
};
}  // namespace llm

#endif  // D_AIR_PYTHON_LLM_WRAPPER_LLM_DATADIST_WRAPPER_H
