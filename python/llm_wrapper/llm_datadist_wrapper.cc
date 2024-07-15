/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "llm_datadist_wrapper.h"
#include "common/plugin/ge_util.h"
#include "framework/common/util.h"

namespace llm {
LLMDataDistWrapper::LLMDataDistWrapper(uint64_t cluster_id) {
  llm_engine_ = ge::MakeUnique<LLMDataDist>(cluster_id);
}

LLMDataDistWrapper::~LLMDataDistWrapper() = default;

ge::Status LLMDataDistWrapper::Init(const std::map<std::string, std::string> &options) {
  GE_CHECK_NOTNULL(llm_engine_);
  std::map<ge::AscendString, ge::AscendString> engine_options;
  for (const auto &option : options) {
    (void) engine_options.emplace(option.first.c_str(), option.second.c_str());
  }
  return llm_engine_->LLMDataDistInitialize(engine_options);
}

void LLMDataDistWrapper::Finalize() const {
  if (llm_engine_ != nullptr) {
    llm_engine_->LLMDataDistFinalize();
  }
}

std::pair<ge::Status, std::vector<ge::Status>> LLMDataDistWrapper::LinkClusters(
    const std::vector<llm::ClusterInfo> &clusters,
    int32_t timeout) {
  ge::Status ret = ge::FAILED;
  std::vector<ge::Status> rets;
  if (llm_engine_ != nullptr) {
    ret = llm_engine_->LinkClusters(clusters, rets, timeout);
  }
  return {ret, rets};
}

std::pair<ge::Status, std::vector<ge::Status>> LLMDataDistWrapper::UnLinkClusters(
    const vector<llm::ClusterInfo> &clusters,
    int32_t timeout) {
  ge::Status ret = ge::FAILED;
  std::vector<ge::Status> rets;
  if (llm_engine_ != nullptr) {
    ret = llm_engine_->UnlinkClusters(clusters, rets, timeout);
  }
  return {ret, rets};
}

std::pair<ge::Status, int64_t> LLMDataDistWrapper::AddModel(const std::map<std::string, std::string> &options) {
  ge::Status ret = ge::FAILED;
  uint64_t model_id = 0UL;
  if (llm_engine_ != nullptr) {
    std::map<ge::AscendString, ge::AscendString> model_options;
    for (const auto &option : options) {
      (void) model_options.emplace(option.first.c_str(), option.second.c_str());
    }
    ret = llm_engine_->AddLLMModel({}, model_options, model_id);
  }

  return {ret, model_id};
}

std::pair<ge::Status, std::vector<ge::Tensor>> LLMDataDistWrapper::RunModel(
    uint64_t model_id,
    const std::map<int32_t, std::vector<ge::Tensor>> &device_id_to_inputs,
    const std::string &req_desc) {
  std::vector<ge::Tensor> outputs;
  ge::Status ret = ge::FAILED;
  if (llm_engine_ != nullptr) {
    ret = llm_engine_->RunModelDistribute(device_id_to_inputs, outputs, model_id, req_desc);
  }
  return {ret, outputs};
}

std::pair<ge::Status, Cache> LLMDataDistWrapper::AllocateCache(const CacheDesc &cache_desc,
                                                               const std::vector<CacheKey> &cache_keys) {
  ge::Status ret = ge::FAILED;
  Cache cache;
  if (llm_engine_ != nullptr) {
    ret = llm_engine_->AllocateCache(cache_desc, cache, cache_keys);
  }
  return {ret, cache};
}

ge::Status LLMDataDistWrapper::DeallocateCache(int64_t cache_id) {
  GE_CHECK_NOTNULL(llm_engine_);
  return llm_engine_->DeallocateCache(cache_id);
}

ge::Status LLMDataDistWrapper::RemoveCacheKey(const CacheKey &cache_key) {
  GE_CHECK_NOTNULL(llm_engine_);
  return llm_engine_->RemoveCacheKey(cache_key);
}

ge::Status LLMDataDistWrapper::PullCache(int64_t cache_id,
                                         const CacheKey &cache_key,
                                         const PullCacheParam &pull_cache_param) {
  GE_CHECK_NOTNULL(llm_engine_);
  return llm_engine_->PullCache(cache_id, cache_key, pull_cache_param);
}

ge::Status LLMDataDistWrapper::CopyCache(const CopyCacheParam &copy_cache_param) {
  GE_CHECK_NOTNULL(llm_engine_);
  return llm_engine_->CopyCache(copy_cache_param);
}

std::pair<ge::Status, std::vector<ge::Tensor>> LLMDataDistWrapper::GetCacheTensors(int64_t cache_id,
                                                                                   int32_t tensor_index) {
  ge::Status ret = ge::FAILED;
  std::vector<ge::Tensor> tensors;
  if (llm_engine_ != nullptr) {
    ret = llm_engine_->GetCacheTensors(cache_id, tensors, tensor_index);
  }
  return {ret, tensors};
}

ge::Status LLMDataDistWrapper::SwitchRole(const std::string &role, const std::map<std::string, std::string> &options) {
  GE_CHECK_NOTNULL(llm_engine_);
  return llm_engine_->SwitchRole(role, options);
}
}  // namespace llm
