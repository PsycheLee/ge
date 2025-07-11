/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "llm_datadist_v2_wrapper.h"
#include "llm_datadist/llm_datadist.h"
#include "llm_datadist_v3.h"
#include "common/plugin/ge_util.h"
#include "framework/common/util.h"

namespace py = pybind11;

namespace llm {
std::unique_ptr<LLMDataDistBase> LLMDataDistV2Wrapper::llm_data_dist;

namespace {}  // namespace

ge::Status LLMDataDistV2Wrapper::Init(uint64_t cluster_id, const std::map<std::string, std::string> &options) {
  GE_CHK_BOOL_RET_STATUS(llm_data_dist == nullptr, ge::FAILED, "Repeat Init");
  const auto &it = options.find(llm_datadist::OPTION_LOCAL_COMM_RES);
  std::unique_ptr<LLMDataDistBase> instance = nullptr;
  if (it != options.cend()) {
    instance = ge::MakeUnique<LLMDataDistV3>(cluster_id);
  } else {
    instance = ge::MakeUnique<LLMDataDistV2>(cluster_id);
  }
  GE_CHECK_NOTNULL(instance);

  std::map<ge::AscendString, ge::AscendString> engine_options;
  for (const auto &option : options) {
    (void)engine_options.emplace(option.first.c_str(), option.second.c_str());
  }
  GE_CHK_STATUS_RET(instance->LLMDataDistInitialize(engine_options));
  llm_data_dist = std::move(instance);
  return ge::SUCCESS;
}

void LLMDataDistV2Wrapper::Finalize() {
  if (llm_data_dist != nullptr) {
    llm_data_dist->LLMDataDistFinalize();
    llm_data_dist.reset();
  }
}

std::pair<ge::Status, uint64_t> LLMDataDistV2Wrapper::Link(std::string &cluster_name,
                                                           const std::map<uint64_t, uint32_t> &cluster2rank,
                                                           std::string &rank_table) {
  ge::Status ret = ge::FAILED;
  uint64_t comm_id = 0UL;
  if (llm_data_dist != nullptr) {
    ret = llm_data_dist->Link(cluster_name, cluster2rank, rank_table, comm_id);
  }
  return {ret, comm_id};
}

ge::Status LLMDataDistV2Wrapper::Unlink(uint64_t comm_id) {
  return llm_data_dist->Unlink(comm_id);
}

std::pair<ge::Status, std::vector<ge::Status>> LLMDataDistV2Wrapper::LinkClusters(
    const vector<ClusterInfoTuple> &clusters, int32_t timeout) {
  ge::Status ret = ge::FAILED;
  std::vector<ge::Status> rets;
  if (llm_data_dist != nullptr) {
    auto cluster_infos = LLMDataDistWrapper::UnpackClusterInfos(clusters);
    ret = llm_data_dist->LinkClusters(cluster_infos, rets, timeout);
  }
  return {ret, rets};
}

std::pair<ge::Status, std::vector<ge::Status>> LLMDataDistV2Wrapper::UnlinkClusters(
    const vector<ClusterInfoTuple> &clusters, int32_t timeout, bool force_flag) {
  ge::Status ret = ge::FAILED;
  std::vector<ge::Status> rets;
  if (llm_data_dist != nullptr) {
    auto cluster_infos = LLMDataDistWrapper::UnpackClusterInfos(clusters);
    ret = llm_data_dist->UnlinkClusters(cluster_infos, rets, timeout, force_flag);
  }
  return {ret, rets};
}

std::pair<ge::Status, uint32_t> LLMDataDistV2Wrapper::QueryRegisterMemStatus(uint64_t comm_id) {
  RegisterMemoryStatus status;
  auto ret = llm_data_dist->QueryRegisterMemStatus(comm_id, status);
  return {ret, static_cast<uint32_t>(status)};
}

std::pair<ge::Status, CacheTuple> LLMDataDistV2Wrapper::RegisterCache(const CacheDescTuple &cache_desc,
                                                                      const std::vector<uintptr_t> &tensor_addrs,
                                                                      const std::vector<CacheKeyTuple> &cache_keys,
                                                                      bool remote_accessible) {
  ge::Status ret = ge::FAILED;
  CacheTuple result;
  if (llm_data_dist != nullptr) {
    Cache cache;
    cache.per_device_tensor_addrs = {tensor_addrs};
    auto real_cache_desc = LLMDataDistWrapper::UnpackCacheDesc(cache_desc);
    real_cache_desc.remote_accessible = remote_accessible;
    ret = llm_data_dist->RegisterCache(real_cache_desc, cache,
                                       LLMDataDistWrapper::UnpackCacheKeys(cache_keys));
    result = std::make_tuple(cache.cache_id, std::move(cache.per_device_tensor_addrs));
  }
  return {ret, result};
}

ge::Status LLMDataDistV2Wrapper::UnregisterCache(int64_t cache_id) {
  ge::Status ret = ge::FAILED;
  if (llm_data_dist != nullptr) {
    ret = llm_data_dist->UnregisterCache(cache_id);
  }
  return ret;
}

std::pair<ge::Status, CacheTuple> LLMDataDistV2Wrapper::AllocateCache(const CacheDescTuple &cache_desc,
                                                                      const std::vector<CacheKeyTuple> &cache_keys) {
  ge::Status ret = ge::FAILED;
  CacheTuple result;
  if (llm_data_dist != nullptr) {
    Cache cache;
    ret = llm_data_dist->AllocateCache(LLMDataDistWrapper::UnpackCacheDesc(cache_desc), cache,
                                       LLMDataDistWrapper::UnpackCacheKeys(cache_keys));
    result = std::make_tuple(cache.cache_id, std::move(cache.per_device_tensor_addrs));
  }
  return {ret, result};
}

ge::Status LLMDataDistV2Wrapper::DeallocateCache(int64_t cache_id) {
  GE_CHECK_NOTNULL(llm_data_dist);
  return llm_data_dist->DeallocateCache(cache_id);
}

ge::Status LLMDataDistV2Wrapper::PullCache(int64_t cache_id, const CacheKeyTuple &cache_key,
                                           const PullCacheParamTuple &pull_cache_param) {
  GE_CHECK_NOTNULL(llm_data_dist);
  return llm_data_dist->PullCache(cache_id, LLMDataDistWrapper::UnpackCacheKey(cache_key),
                                  LLMDataDistWrapper::UnpackPullCacheParam(pull_cache_param));
}

ge::Status LLMDataDistV2Wrapper::CopyCache(CopyCacheParamTuple copy_cache_param) {
  GE_CHECK_NOTNULL(llm_data_dist);
  return llm_data_dist->CopyCache(LLMDataDistWrapper::UnpackCopyCacheParam(std::move(copy_cache_param)));
}

ge::Status LLMDataDistV2Wrapper::RemoveCacheKey(const CacheKeyTuple &cache_key_tuple) {
  GE_CHECK_NOTNULL(llm_data_dist);
  return llm_data_dist->RemoveCacheKey(LLMDataDistWrapper::UnpackCacheKey(cache_key_tuple));
}

ge::Status LLMDataDistV2Wrapper::RemapRegisteredMemory(const std::vector<MemInfoTuple> &mem_infos) {
  GE_CHECK_NOTNULL(llm_data_dist);
  return llm_data_dist->RemapRegisteredMemory(LLMDataDistWrapper::UnpackMemInfos(mem_infos));
}

ge::Status LLMDataDistV2Wrapper::SwapBlocks(const CacheTuple &src, const CacheTuple &dst, const uint64_t block_size,
                                            const uint32_t type,
                                            const std::vector<std::pair<int64_t, int64_t>> &block_mapping) {
  GE_CHECK_NOTNULL(llm_data_dist);
  return llm_data_dist->SwapBlocks(LLMDataDistWrapper::UnpackCacheTuple(src), LLMDataDistWrapper::UnpackCacheTuple(dst),
                                   block_size, type, block_mapping);
}

ge::Status LLMDataDistV2Wrapper::CheckCapacity(const size_t seq_len) {
  GE_CHECK_NOTNULL(llm_data_dist);
  return llm_data_dist->CheckCapacity(seq_len);
}

ge::Status LLMDataDistV2Wrapper::TransferCache(const uint64_t task_id,
                                               const TransferCacheConfigTuple &transfer_cache_param,
                                               const TransferBlockConfigTuple &transfer_block_param) {
  GE_CHECK_NOTNULL(llm_data_dist);
  return llm_data_dist->TransferCache(task_id, LLMDataDistWrapper::UnpackTransferCacheConfig(transfer_cache_param),
                                      LLMDataDistWrapper::UnpackTransferBlockConfig(transfer_block_param));
}

ge::Status LLMDataDistV2Wrapper::SwitchRole(const string &role, map<std::string, std::string> &options) {
  GE_CHECK_NOTNULL(llm_data_dist);
  return llm_data_dist->SwitchRole(role, options);
}
}  // namespace llm
