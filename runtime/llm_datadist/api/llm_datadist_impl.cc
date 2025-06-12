/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "llm_datadist/llm_datadist.h"
#include "llm_datadist/llm_engine_types.h"
#include "common/llm_inner_types.h"
#include "common/helper/file_saver.h"
#include "common/plugin/ge_util.h"
#include "v2/common.h"
#include "v2/cache_manager.h"
#include "llm_datadist_base.h"
#include "llm_utils.h"
#include "llm_common.h"
#include "nlohmann/json.hpp"
#include "tensor_utils.h"
#include "runtime/rt.h"

namespace llm_datadist {
namespace {
constexpr std::pair<int32_t, int32_t> kDefaultLayerRange{-1, -1};

std::string RoleToString(LlmRole role) {
  static const std::map<LlmRole, std::string> kRoleToStr{
      {LlmRole::kPrompt, llm::kPrompt},
      {LlmRole::kDecoder, llm::kDecoder},
      {LlmRole::kMix, llm::kMix},
  };
  const auto it = kRoleToStr.find(role);
  return it != kRoleToStr.cend() ? it->second : "";
}

Status ConvertIpInfos(const std::vector<IpInfo> &ip_infos, std::vector<llm::IpInfo> &ret) {
  ret.reserve(ip_infos.size());
  for (const auto &ip_info : ip_infos) {
    llm::IpInfo llm_ip_info;
    GE_CHK_BOOL_RET_STATUS(ip_info.ip.GetLength() > 0, LLM_PARAM_INVALID, "ip not set");
    GE_CHK_STATUS_RET_NOLOG(llm::LLMUtils::IpToInt(ip_info.ip.GetString(), llm_ip_info.ip));
    llm_ip_info.port = ip_info.port;
    ret.emplace_back(llm_ip_info);
  }
  return LLM_SUCCESS;
}

Status ConvertClusterInfos(const std::vector<ClusterInfo> &cluster_infos, std::vector<llm::ClusterInfo> &ret) {
  for (size_t i = 0U; i < cluster_infos.size(); ++i) {
    const auto &cluster_info = cluster_infos[i];
    llm::ClusterInfo llm_cluster_info{};
    llm_cluster_info.remote_cluster_id = cluster_info.remote_cluster_id;
    llm_cluster_info.remote_role_type = cluster_info.remote_role_type;
    GE_CHK_STATUS_RET(ConvertIpInfos(cluster_info.remote_ip_infos, llm_cluster_info.remote_ip_infos),
                      "Failed to parse remote ip info, index = %zu", i);
    GE_CHK_STATUS_RET(ConvertIpInfos(cluster_info.local_ip_infos, llm_cluster_info.local_ip_infos),
                      "Failed to parse local ip info, index = %zu", i);
    ret.emplace_back(std::move(llm_cluster_info));
  }
  return LLM_SUCCESS;
}

Status ConvertLinkCfg(const LinkCfg &link_cfg, llm::LinkCfg &ret) {
  ret.force_unlink = link_cfg.force_unlink;
  return LLM_SUCCESS;
}

llm::CacheKey ToCacheKey(const CacheIndex &src_cache_index, bool dst_is_cache) {
  llm::CacheKey cache_key{};
  cache_key.prompt_cluster_id = src_cache_index.cluster_id;
  cache_key.prompt_cache_id = src_cache_index.cache_id;
  if (dst_is_cache) {
    cache_key.prompt_batch_index = src_cache_index.batch_index;
  }
  return cache_key;
}

Status ToCacheEntry(const Cache &cache, llm::CacheEntry &cache_entry, size_t device_num) {
  cache_entry.batch_size = cache.cache_desc.shape.empty() ? 1U : cache.cache_desc.shape.front();
  cache_entry.num_blocks = cache_entry.batch_size;
  int64_t tensor_size = -1;
  const auto ret = ge::TensorUtils::CalcTensorMemSize(ge::GeShape(cache.cache_desc.shape),
                                                      ge::FORMAT_ND,
                                                      static_cast<ge::DataType>(cache.cache_desc.data_type),
                                                      tensor_size);
  GE_CHK_BOOL_RET_STATUS((ret == ge::GRAPH_SUCCESS) && (tensor_size >= 0),
                         LLM_PARAM_INVALID,
                         "Failed to calc tensor size, dtype = %d, shape = %s",
                         static_cast<int32_t>(cache.cache_desc.data_type),
                         ge::ToString(cache.cache_desc.shape).c_str());
  GE_CHK_BOOL_RET_STATUS(tensor_size > 0, LLM_PARAM_INVALID,
                         "empty tensor is not supported, shape = %s",
                         ge::ToString(cache.cache_desc.shape).c_str());
  auto expect_num = cache.cache_desc.num_tensors * device_num;
  GE_CHK_BOOL_RET_STATUS(
      cache.tensor_addrs.size() == expect_num, LLM_PARAM_INVALID,
      "cache.tensor_addrs.size():%zu should be equal to cache.cache_desc.num_tensors:%u multiplied by device num:%zu",
      cache.tensor_addrs.size(), cache.cache_desc.num_tensors, device_num);
  cache_entry.tensor_size = static_cast<uint64_t>(tensor_size);
  cache_entry.stride = cache_entry.tensor_size / cache_entry.batch_size;  // non-empty tensor checked
  cache_entry.placement = static_cast<llm::CachePlacement>(cache.cache_desc.placement);
  cache_entry.cache_addrs.reserve(expect_num);
  for (uint32_t i = 0U; i < expect_num; ++i) {
    std::shared_ptr<void> tensor_addr(ge::ValueToPtr(cache.tensor_addrs[i]), [](void *) -> void {});
    cache_entry.cache_addrs.emplace_back(std::move(tensor_addr));
  }
  return LLM_SUCCESS;
}

llm::Cache ToLlmCache(const Cache &cache, size_t device_num) {
  llm::Cache llm_cache;
  llm_cache.cache_id = cache.cache_id;
  llm_cache.per_device_tensor_addrs.resize(device_num);
  auto per_device_num = cache.tensor_addrs.size() / device_num;
  for (size_t device_index = 0U; device_index < device_num; ++device_index) {
    auto begin = device_index * per_device_num;
    for (size_t i = 0U; i < per_device_num; ++i) {
      llm_cache.per_device_tensor_addrs[device_index].emplace_back(cache.tensor_addrs[begin + i]);
    }
  }
  return llm_cache;
}
}  // namespace

class LlmDataDist::LlmDataDistImpl {
 public:
  explicit LlmDataDistImpl(const uint64_t cluster_id, LlmRole role)
      : llm_data_dist_(nullptr), role_(role), cluster_id_(cluster_id) {}
  ~LlmDataDistImpl() = default;

  Status Initialize(const std::map<AscendString, AscendString> &options);
  void Finalize();

  Status SetRole(LlmRole role, const std::map<AscendString, AscendString> &options);

  Status LinkLlmClusters(const std::vector<ClusterInfo> &clusters,
                         std::vector<Status> &rets,
                         int32_t timeout);

  Status UnlinkLlmClusters(const std::vector<ClusterInfo> &clusters,
                           std::vector<Status> &rets,
                           int32_t timeout,
                           bool force_flag);

  Status AllocateCache(const CacheDesc &cache_desc, Cache &cache);

  Status DeallocateCache(int64_t cache_id);

  Status PullKvCache(const CacheIndex &src_cache_index,
                     const Cache &dst_cache,
                     uint32_t batch_index,
                     int64_t size,
                     const KvCacheExtParam &ext_param);

  Status PullKvBlocks(const CacheIndex &src_cache_index,
                      const Cache &dst_cache,
                      const std::vector<uint64_t> &src_blocks,
                      const std::vector<uint64_t> &dst_blocks,
                      const KvCacheExtParam &dst_param);

  Status CopyKvCache(const Cache &src_cache,
                     const Cache &dst_cache,
                     uint32_t src_batch_index,
                     uint32_t dst_batch_index,
                     uint64_t offset,
                     int64_t size);
  Status CopyKvBlocks(const Cache &src_cache,
                      const Cache &dst_cache,
                      const std::vector<uint64_t> &src_blocks,
                      const std::vector<std::vector<uint64_t>> &dst_blocks_list);

  Status PushKvCache(const Cache &src_cache,
                     const CacheIndex &dst_cache_index,
                     uint32_t src_batch_index = 0U,
                     int64_t size = -1,
                     const KvCacheExtParam &ext_param = {});

  Status PushKvBlocks(const Cache &src_cache,
                      const CacheIndex &dst_cache_index,
                      const std::vector<uint64_t> &src_blocks,
                      const std::vector<uint64_t> &dst_blocks,
                      const KvCacheExtParam &ext_param = {});

  Status RegisterKvCache(const CacheDesc &cache_desc,
                         const std::vector<uint64_t> &addrs,
                         const RegisterCfg &cfg,
                         Cache &cache);

  Status UnregisterKvCache(const Cache &cache);

  Status LinkClustersWithCfg(const std::vector<ClusterInfo> &clusters,
                             std::vector<ge::Status> &rets,
                             const LinkCfg &cfg,
                             const int32_t timeout = -1);

  Status UnlinkClustersWithCfg(const std::vector<ClusterInfo> &clusters,
                               std::vector<ge::Status> &rets,
                               const LinkCfg &cfg,
                               const int32_t timeout = -1);
 private:
  Status InitNumaConfig(std::map<AscendString, AscendString> &options);
  static Status ParseBufConfig(std::map<AscendString, AscendString> &options);
  Status SwapKvBlocks(const Cache &src_cache,
                      const Cache &dst_cache,
                      const std::vector<uint64_t> &src_blocks,
                      const std::vector<std::vector<uint64_t>> &dst_blocks_list,
                      uint64_t block_size);

  std::mutex mutex_;
  std::unique_ptr<llm::LLMDataDistBase> llm_data_dist_;
  LlmRole role_;
  uint64_t cluster_id_;
  std::vector<int32_t> device_ids_;
};

Status LlmDataDist::LlmDataDistImpl::Initialize(const std::map<AscendString, AscendString> &options) {
  std::lock_guard<std::mutex> lk(mutex_);
  GE_CHK_BOOL_RET_SPECIAL_STATUS((llm_data_dist_ != nullptr && llm_data_dist_->IsInitialized()),
                                  LLM_SUCCESS, "Already initialized");
  const auto &role_str = RoleToString(role_);
  GE_CHK_BOOL_RET_STATUS((!role_str.empty()),
                         LLM_PARAM_INVALID,
                         "Invalid role: %d",
                         static_cast<int32_t>(role_));
  GE_DISMISSABLE_GUARD(clear_guard, [this]() {
    device_ids_.clear();
  });
  GE_CHK_STATUS_RET(llm::LLMUtils::ParseDeviceId(options, device_ids_, llm_datadist::OPTION_DEVICE_ID),
                    "Failed to get device_id from options");
  GE_CHK_BOOL_RET_STATUS(!device_ids_.empty(), ge::LLM_PARAM_INVALID, "option %s can not be empty.",
                         llm_datadist::OPTION_DEVICE_ID);
  auto init_options = options;
  // set ge.exec.deviceId
  init_options[ge::OPTION_EXEC_DEVICE_ID] = init_options[llm_datadist::OPTION_DEVICE_ID];
  if (init_options.find(ge::OPTION_SESSION_DEVICE_ID) == init_options.end()) {
    // ensure array index before.
    init_options[ge::OPTION_SESSION_DEVICE_ID] = to_string(device_ids_[0U]).c_str();
  }
  init_options[llm::LLM_OPTION_ROLE] = role_str.c_str();
  ge::AscendString local_rank_info;
  constexpr const char kRankInfo[] = "llm.LocalRankInfo"; // under review
  const auto &rank_it = init_options.find(kRankInfo);
  if (rank_it != init_options.cend()) {
    local_rank_info = rank_it->second;
  }

  if (local_rank_info.GetLength() == 0U) {
    const auto it_cluster_info = init_options.find(llm::LLM_OPTION_CLUSTER_INFO);
    if (it_cluster_info == init_options.cend()) {
      bool need_listen_ip = role_ == LlmRole::kPrompt;
      GE_CHK_STATUS_RET(llm::LLMUtils::GenerateClusterInfo(cluster_id_, need_listen_ip, device_ids_.size(), init_options),
                        "Failed to generate cluster info");
    }
    const auto it_numa_config = init_options.find(ge::RESOURCE_CONFIG_PATH);
    if (it_numa_config == init_options.cend()) {
      GE_CHK_STATUS_RET(InitNumaConfig(init_options), "Failed to generate numa config");
    }
    GE_CHK_STATUS_RET(ParseBufConfig(init_options), "Failed to parse buf config");
  }
  llm_data_dist_ = llm::LLMDataDistFactory::Create(local_rank_info, cluster_id_);
  GE_CHECK_NOTNULL(llm_data_dist_);
  GE_CHK_STATUS_RET(llm_data_dist_->LLMDataDistInitialize(init_options), "Failed to initialize LLMDataDist.");
  GE_DISMISS_GUARD(clear_guard);
  return ge::SUCCESS;
}

void LlmDataDist::LlmDataDistImpl::Finalize() {
  if (llm_data_dist_ != nullptr) {
    llm_data_dist_->LLMDataDistFinalize();
    llm_data_dist_.reset();
  }
  device_ids_.clear();
}

Status LlmDataDist::LlmDataDistImpl::InitNumaConfig(std::map<AscendString, AscendString> &options) {
  const auto numa_config_str = llm::LLMUtils::GenerateNumaConfig(device_ids_);
  std::stringstream ss;
  ss << "/tmp/stub_numa_config_" << static_cast<int32_t>(role_) << "_";
  for (size_t i = 0; i < device_ids_.size(); ++i) {
    ss << device_ids_[i];
    if (i != device_ids_.size() - 1U) {
      ss << "_";
    }
  }
  ss << ".json";
  const auto path = ss.str();
  GE_CHK_STATUS_RET(ge::FileSaver::SaveToFile(path, numa_config_str.data(), numa_config_str.size()),
                    "Failed to write numa_config.json to path: %s", path.c_str());
  options[ge::RESOURCE_CONFIG_PATH] = path.c_str();
  GELOGI("numa_config save to %s", path.c_str());
  return LLM_SUCCESS;
}

Status LlmDataDist::LlmDataDistImpl::ParseBufConfig(std::map<AscendString, AscendString> &options) {
  constexpr char kKeyBufSize[] = "buf_pool_size";
  const auto it = options.find(OPTION_BUF_POOL_CFG);
  if (it == options.cend()) {
    GELOGI("Option %s not set.", OPTION_BUF_POOL_CFG);
    return LLM_SUCCESS;
  }

  const std::string buf_cfg_str = it->second.GetString();
  GE_CHK_BOOL_RET_STATUS(!buf_cfg_str.empty(),
                         LLM_PARAM_INVALID,
                         "Buffer pool config can not be empty while this option is set.");
  try {
    nlohmann::json cfg_json = nlohmann::json::parse(buf_cfg_str);
    if (cfg_json.contains(kKeyBufSize)) {
      GE_CHK_BOOL_RET_STATUS(cfg_json.at(kKeyBufSize).is_number_unsigned(), LLM_PARAM_INVALID,
                             "buf_pool_size is not an unsigned integer: config = %s", buf_cfg_str.c_str());
      const auto buf_size = cfg_json.at(kKeyBufSize).get<size_t>();
      GE_CHK_BOOL_RET_STATUS(buf_size > 0,
                             LLM_PARAM_INVALID,
                             "check buf_pool_size > 0 failed, config = %s",
                             buf_cfg_str.c_str());
      options[ge::OPTION_FLOW_GRAPH_MEMORY_MAX_SIZE] = std::to_string(buf_size).c_str();
      GELOGI("set %s by buf_pool_size = %zu", ge::OPTION_FLOW_GRAPH_MEMORY_MAX_SIZE, buf_size);
      (void) cfg_json.erase(kKeyBufSize);
      if (cfg_json.empty()) {
        GELOGI("only buf_pool_size was set, remove option: %s", OPTION_BUF_POOL_CFG);
        (void) options.erase(it);
      }
    }
  } catch (const nlohmann::json::exception &e) {
    GELOGE(LLM_PARAM_INVALID, "Parse option %s, exception = %s", OPTION_BUF_POOL_CFG, e.what());
    return LLM_PARAM_INVALID;
  }
  return LLM_SUCCESS;
}

Status LlmDataDist::LlmDataDistImpl::LinkLlmClusters(const std::vector<ClusterInfo> &clusters,
                                                     std::vector<Status> &rets,
                                                     int32_t timeout) {
  GE_CHK_BOOL_RET_STATUS((llm_data_dist_ != nullptr && llm_data_dist_->IsInitialized()),
                         ge::FAILED, "LlmDataDist is not initialized");
  GE_CHK_BOOL_RET_STATUS(timeout > 0, LLM_PARAM_INVALID, "Check timeout (%d) > 0 failed", timeout);
  std::vector<llm::ClusterInfo> cluster_infos;
  GE_CHK_STATUS_RET(ConvertClusterInfos(clusters, cluster_infos), "Failed to parse cluster info");
  return llm_data_dist_->LinkClusters(cluster_infos, rets, timeout);
}

Status LlmDataDist::LlmDataDistImpl::UnlinkLlmClusters(const std::vector<ClusterInfo> &clusters,
                                                       std::vector<Status> &rets,
                                                       int32_t timeout,
                                                       bool force_flag) {
  GE_CHK_BOOL_RET_STATUS((llm_data_dist_ != nullptr && llm_data_dist_->IsInitialized()),
                         ge::FAILED, "LlmDataDist is not initialized");
  GE_CHK_BOOL_RET_STATUS(timeout > 0, LLM_PARAM_INVALID, "Check timeout (%d) > 0 failed", timeout);
  std::vector<llm::ClusterInfo> cluster_infos;
  GE_CHK_STATUS_RET(ConvertClusterInfos(clusters, cluster_infos), "Failed to unlink clusters");
  return llm_data_dist_->UnlinkClusters(cluster_infos, rets, timeout, force_flag);
}

Status LlmDataDist::LlmDataDistImpl::AllocateCache(const CacheDesc &cache_desc, Cache &cache) {
  GE_CHK_BOOL_RET_STATUS((llm_data_dist_ != nullptr && llm_data_dist_->IsInitialized()),
                         ge::FAILED, "LlmDataDist is not initialized");
  GE_CHK_BOOL_RET_STATUS(cache_desc.num_tensors > 0, LLM_PARAM_INVALID, "num_tensors should be bigger than zero.");
  llm::CacheDesc internal_cache_desc{};
  internal_cache_desc.num_tensors = cache_desc.num_tensors;
  internal_cache_desc.data_type = static_cast<ge::DataType>(cache_desc.data_type);
  internal_cache_desc.shape = cache_desc.shape;
  internal_cache_desc.placement = static_cast<uint32_t>(cache_desc.placement);
  internal_cache_desc.seq_len_dim_index = 0;
  // is_blocks is only used in cache_manager, not cache_engine
  llm::Cache internal_cache{};
  GE_CHK_STATUS_RET_NOLOG(llm_data_dist_->AllocateCache(internal_cache_desc, internal_cache));
  cache.cache_id = internal_cache.cache_id;
  for (const auto &device_addrs : internal_cache.per_device_tensor_addrs) {
    cache.tensor_addrs.insert(cache.tensor_addrs.end(), device_addrs.begin(), device_addrs.end());
  }
  cache.cache_desc = cache_desc;
  return LLM_SUCCESS;
}

Status LlmDataDist::LlmDataDistImpl::DeallocateCache(int64_t cache_id) {
  GE_CHK_BOOL_RET_STATUS((llm_data_dist_ != nullptr && llm_data_dist_->IsInitialized()),
                         ge::FAILED, "LlmDataDist is not initialized");
  return llm_data_dist_->DeallocateCache(cache_id);
}

Status LlmDataDist::LlmDataDistImpl::CopyKvBlocks(const Cache &src_cache,
                                                  const Cache &dst_cache,
                                                  const vector<uint64_t> &src_blocks,
                                                  const vector<std::vector<uint64_t>> &dst_blocks_list) {
  GE_CHK_BOOL_RET_STATUS((llm_data_dist_ != nullptr && llm_data_dist_->IsInitialized()),
                         ge::FAILED, "LlmDataDist is not initialized");
  GE_CHK_BOOL_RET_STATUS((!src_blocks.empty()), LLM_PARAM_INVALID, "src_blocks is empty");
  GE_CHK_BOOL_RET_STATUS((!dst_blocks_list.empty()), LLM_PARAM_INVALID, "dst_blocks_list is empty");
  llm::CacheEntry src_cache_entry{};
  llm::CacheEntry dst_cache_entry{};
  GE_CHK_STATUS_RET(ToCacheEntry(src_cache, src_cache_entry, device_ids_.size()), "Failed to check src cache");
  GE_CHK_STATUS_RET(ToCacheEntry(dst_cache, dst_cache_entry, device_ids_.size()), "Failed to check dst cache");
  GE_CHK_BOOL_RET_STATUS(src_cache_entry.stride == dst_cache_entry.stride,
                         LLM_PARAM_INVALID,
                         "block size mismatches, src = %lu, dst = %lu",
                         src_cache_entry.stride, dst_cache_entry.stride);
  if (src_cache.cache_desc.placement == dst_cache.cache_desc.placement) {
    GE_CHK_BOOL_RET_STATUS(src_cache.cache_desc.placement != CachePlacement::kHost, LLM_PARAM_INVALID,
                           "H2H copy is not supported");
    llm::CopyCacheParam copy_cache_param{};
    copy_cache_param.src_cache_id = src_cache.cache_id;
    copy_cache_param.dst_cache_id = dst_cache.cache_id;
    copy_cache_param.mbuf_involved = true;
    for (size_t i = 0U; i < dst_blocks_list.size(); ++i) {
      const auto &dst_blocks = dst_blocks_list[i];
      GE_CHK_BOOL_RET_STATUS(src_blocks.size() == dst_blocks.size(),
                             LLM_PARAM_INVALID,
                             "number of blocks mismatches, src = %zu, dst = %zu, index = %zu",
                             src_blocks.size(), dst_blocks.size(), i);
      copy_cache_param.copy_block_infos.clear();
      for (size_t k = 0U; k < src_blocks.size(); ++k) {
        copy_cache_param.copy_block_infos.emplace_back(src_blocks[k], dst_blocks[k]);
      }
      GE_CHK_STATUS_RET(llm_data_dist_->CopyCache(src_cache_entry, dst_cache_entry, copy_cache_param, device_ids_),
                        "[Copy][%ld->%ld] failed", src_cache.cache_id, dst_cache.cache_id);
      GELOGI("dst_block_index = %zu copy blocks success", src_cache.cache_id, dst_cache.cache_id, i);
    }
  } else {
    GE_CHK_STATUS_RET(SwapKvBlocks(src_cache, dst_cache, src_blocks, dst_blocks_list, src_cache_entry.stride),
                      "CopyKvBlocks by swap blocks failed");
  }
  return LLM_SUCCESS;
}

Status LlmDataDist::LlmDataDistImpl::SwapKvBlocks(const Cache &src_cache,
                                                  const Cache &dst_cache,
                                                  const vector<uint64_t> &src_blocks,
                                                  const vector<std::vector<uint64_t>> &dst_blocks_list,
                                                  uint64_t block_size) {
  GE_CHK_BOOL_RET_STATUS((llm_data_dist_ != nullptr && llm_data_dist_->IsInitialized()),
                         ge::FAILED, "LlmDataDist is not initialized");
  constexpr uint32_t kSwapIn = 0;
  constexpr uint32_t kSwapOut = 1;
  auto swap_type = src_cache.cache_desc.placement == CachePlacement::kHost ? kSwapIn : kSwapOut;
  GE_CHK_BOOL_RET_STATUS(src_cache.tensor_addrs.size() % device_ids_.size() == 0, ge::LLM_PARAM_INVALID,
                         "Param invalid, tensor_addrs size:%zu of src cache should be a multiple of device num:%zu.",
                         src_cache.tensor_addrs.size(), device_ids_.size());
  GE_CHK_BOOL_RET_STATUS(dst_cache.tensor_addrs.size() % device_ids_.size() == 0, ge::LLM_PARAM_INVALID,
                         "Param invalid, tensor_addrs size:%zu of src cache should be a multiple of device num:%zu.",
                         dst_cache.tensor_addrs.size(), device_ids_.size());
  llm::Cache src_llm_cache = ToLlmCache(src_cache, device_ids_.size());
  llm::Cache dst_llm_cache = ToLlmCache(dst_cache, device_ids_.size());
  std::vector<std::pair<int64_t, int64_t>> block_mapping;
  block_mapping.reserve(src_blocks.size() * dst_blocks_list.size());
  for (size_t i = 0U; i < dst_blocks_list.size(); ++i) {
    const auto &dst_blocks = dst_blocks_list[i];
    GE_CHK_BOOL_RET_STATUS(src_blocks.size() == dst_blocks.size(),
                           LLM_PARAM_INVALID,
                           "number of blocks mismatches, "
                           "src = %zu, dst = %zu, dst_index = %zu",
                           src_blocks.size(), dst_blocks.size(), i);
    for (size_t k = 0U; k < src_blocks.size(); ++k) {
      block_mapping.emplace_back(src_blocks[k], dst_blocks[k]);
    }
  }
  const auto ret = llm_data_dist_->SwapBlocks(src_llm_cache, dst_llm_cache, block_size, swap_type, block_mapping);
  GE_CHK_BOOL_RET_STATUS(ret == LLM_SUCCESS, ret, "invoke SwapBlocks failed");
  return LLM_SUCCESS;
}

Status LlmDataDist::LlmDataDistImpl::CopyKvCache(const Cache &src_cache,
                                                 const Cache &dst_cache,
                                                 uint32_t src_batch_index,
                                                 uint32_t dst_batch_index,
                                                 uint64_t offset,
                                                 int64_t size) {
  GE_CHK_BOOL_RET_STATUS((llm_data_dist_ != nullptr && llm_data_dist_->IsInitialized()),
                         ge::FAILED, "LlmDataDist is not initialized");
  llm::CacheEntry src_cache_entry{};
  llm::CacheEntry dst_cache_entry{};
  GE_CHK_BOOL_RET_STATUS(src_cache.cache_desc.placement != CachePlacement::kHost, LLM_PARAM_INVALID,
                         "[Copy][%ld->%ld] failed, neither H2D nor H2H copy is not supported",
                         src_cache.cache_id, dst_cache.cache_id);
  GE_CHK_STATUS_RET(ToCacheEntry(src_cache, src_cache_entry, device_ids_.size()), "Failed to check src cache");
  GE_CHK_STATUS_RET(ToCacheEntry(dst_cache, dst_cache_entry, device_ids_.size()), "Failed to check dst cache");
  GE_CHK_BOOL_RET_STATUS((size == -1) || (size > 0),
                         LLM_PARAM_INVALID,
                         "size must > 0 or == -1, but size = %ld",
                         size);
  llm::CopyCacheParam copy_cache_param{};
  copy_cache_param.src_cache_id = src_cache.cache_id;
  copy_cache_param.src_batch_index = src_batch_index;
  copy_cache_param.dst_cache_id = dst_cache.cache_id;
  copy_cache_param.dst_batch_index = dst_batch_index;
  copy_cache_param.offset = offset;
  copy_cache_param.size = size;
  copy_cache_param.mbuf_involved = true;
  GE_CHK_STATUS_RET(llm_data_dist_->CopyCache(src_cache_entry, dst_cache_entry, copy_cache_param, device_ids_),
                    "[Copy][%ld->%ld] failed", src_cache.cache_id, dst_cache.cache_id);
  GELOGI("[CopyKvBlocks][%ld->%ld] success", src_cache.cache_id, dst_cache.cache_id);
  return LLM_SUCCESS;
}

Status LlmDataDist::LlmDataDistImpl::PullKvBlocks(const CacheIndex &src_cache_index,
                                                  const Cache &dst_cache,
                                                  const vector<uint64_t> &src_blocks,
                                                  const vector<uint64_t> &dst_blocks,
                                                  const KvCacheExtParam &dst_param) {
  GE_CHK_BOOL_RET_STATUS((llm_data_dist_ != nullptr && llm_data_dist_->IsInitialized()),
                         ge::FAILED, "LlmDataDist is not initialized");
                         llm::PullCacheParam pull_cache_param{};
  GE_CHK_BOOL_RET_STATUS(src_cache_index.batch_index == 0U,
                         LLM_PARAM_INVALID,
                         "invalid src_cache_index.batch_index (%u), only 0 is supported in pull block",
                         src_cache_index.batch_index);
  pull_cache_param.prompt_blocks = src_blocks;
  pull_cache_param.decoder_blocks = dst_blocks;
  return llm_data_dist_->PullBlocks(dst_cache.cache_id,
                                    ToCacheKey(src_cache_index, dst_blocks.empty()),
                                    pull_cache_param);
}

Status LlmDataDist::LlmDataDistImpl::PullKvCache(const CacheIndex &src_cache_index,
                                                 const Cache &dst_cache,
                                                 uint32_t batch_index,
                                                 int64_t size,
                                                 const KvCacheExtParam &ext_param) {
  GE_CHK_BOOL_RET_STATUS((llm_data_dist_ != nullptr && llm_data_dist_->IsInitialized()),
                         ge::FAILED, "LlmDataDist is not initialized");
  GE_CHK_BOOL_RET_STATUS((size == -1) || (size > 0),
                         LLM_PARAM_INVALID,
                         "Invalid size (%ld), size must = -1 or > 0",
                         size);
  llm::PullCacheParam pull_cache_param{};
  pull_cache_param.batch_index = batch_index;
  pull_cache_param.size = size;
  return llm_data_dist_->PullCache(dst_cache.cache_id, ToCacheKey(src_cache_index, true), pull_cache_param);
}

Status LlmDataDist::LlmDataDistImpl::SetRole(LlmRole role, const map<AscendString, AscendString> &options) {
  GE_CHK_BOOL_RET_STATUS((llm_data_dist_ != nullptr && llm_data_dist_->IsInitialized()),
                         ge::FAILED, "LlmDataDist is not initialized");
  const auto &role_str = RoleToString(role);
  GE_CHK_BOOL_RET_STATUS((!role_str.empty()),
                         LLM_PARAM_INVALID,
                         "Invalid role: %d",
                         static_cast<int32_t>(role));
  std::map<std::string, std::string> switch_options;
  for (const auto &key_and_value : options) {
    (void) switch_options.emplace(key_and_value.first.GetString(), key_and_value.second.GetString());
  }
  uint32_t ip_int = 0U;
  uint32_t port = 0U;
  if (role == LlmRole::kPrompt) {
    GE_CHK_STATUS_RET(llm::LLMUtils::ParseListenIpInfo(options, ip_int, port), "Failed to parse listen ip info");
    switch_options[llm::kLlmOptionListenIp] = std::to_string(ip_int);
    switch_options[llm::kLlmOptionListenPort] = std::to_string(port);
  }
  const auto ret = llm_data_dist_->SwitchRole(role_str, switch_options);
  GE_CHK_BOOL_RET_STATUS(ret == LLM_SUCCESS,
                         ret,
                         "[SetRole] failed, prev_role = %s, target_role = %s",
                         RoleToString(role_).c_str(), role_str.c_str());
  GELOGI("[SetRole] success, prev_role = %s, target_role = %s",
         RoleToString(role_).c_str(), role_str.c_str());
  role_ = role;
  return LLM_SUCCESS;
}

Status LlmDataDist::LlmDataDistImpl::PushKvCache(const Cache &src_cache,
                                                 const CacheIndex &dst_cache_index,
                                                 uint32_t src_batch_index,
                                                 int64_t size,
                                                 const KvCacheExtParam &ext_param) {
  GE_CHK_BOOL_RET_STATUS((llm_data_dist_ != nullptr && llm_data_dist_->IsInitialized()),
                         ge::FAILED, "LlmDataDist is not initialized");
  GE_CHK_BOOL_RET_STATUS((ext_param.src_layer_range.first == ext_param.src_layer_range.second) &&
                             (ext_param.dst_layer_range.first == ext_param.dst_layer_range.second),
                         LLM_PARAM_INVALID, "Invalid layer range size, which is currently limited to 1.");
  auto src_layer_index = ext_param.src_layer_range.first;
  auto dst_layer_index = ext_param.src_layer_range.first;
  GE_CHK_BOOL_RET_STATUS(src_layer_index == dst_layer_index, LLM_PARAM_INVALID,
                         "Src layer:%d should be equal to dst layer:%d.", src_layer_index, dst_layer_index);
  GE_CHK_BOOL_RET_STATUS(src_layer_index >= 0, LLM_PARAM_INVALID,
                         "Layer index:%d should be >= 0.", src_layer_index);
  GE_CHK_BOOL_RET_STATUS(src_cache.cache_desc.placement == CachePlacement::kDevice,
                         LLM_PARAM_INVALID, "Only support push to device cache");
  GE_CHK_BOOL_RET_STATUS((size == -1), LLM_PARAM_INVALID,
                         "Invalid size (%ld), size only support -1 currently.", size);
  constexpr uint64_t kCacheKeyByIdType = 2UL;
  llm::TransferCacheConfig transfer_cache_config{};
  transfer_cache_config.src_cache_id = src_cache.cache_id;
  transfer_cache_config.batch_index = src_batch_index;
  transfer_cache_config.layer_index = static_cast<uint64_t>(src_layer_index);
  transfer_cache_config.cluster_id = dst_cache_index.cluster_id;
  transfer_cache_config.dst_cache_id = dst_cache_index.cache_id;
  transfer_cache_config.model_id_or_cache_id = dst_cache_index.cache_id;
  transfer_cache_config.dst_batch_index = static_cast<uint64_t>(dst_cache_index.batch_index);
  transfer_cache_config.dst_layer_index = static_cast<uint64_t>(dst_layer_index);
  transfer_cache_config.type = kCacheKeyByIdType;
  transfer_cache_config.tensor_num_per_layer = ext_param.tensor_num_per_layer;
  llm::TransferBlockConfig transfer_block_config{};
  return llm_data_dist_->TransferCache(0U, transfer_cache_config, transfer_block_config);
}

Status LlmDataDist::LlmDataDistImpl::PushKvBlocks(const Cache &src_cache,
                                                  const CacheIndex &dst_cache_index,
                                                  const std::vector<uint64_t> &src_blocks,
                                                  const std::vector<uint64_t> &dst_blocks,
                                                  const KvCacheExtParam &ext_param) {
  GE_CHK_BOOL_RET_STATUS((llm_data_dist_ != nullptr && llm_data_dist_->IsInitialized()),
                         ge::FAILED, "LlmDataDist is not initialized");
  GE_CHK_BOOL_RET_STATUS(role_ == LlmRole::kPrompt, LLM_PARAM_INVALID,
                         "[PushKvBlocks] is not supported by %s", RoleToString(role_).c_str());
  GE_CHK_BOOL_RET_STATUS(src_cache.cache_desc.placement == CachePlacement::kDevice,
                         LLM_PARAM_INVALID, "Only support push to device cache");
  GE_CHK_BOOL_RET_STATUS((ext_param.src_layer_range.first == ext_param.src_layer_range.second) &&
                             (ext_param.dst_layer_range.first == ext_param.dst_layer_range.second),
                         LLM_PARAM_INVALID, "Invalid layer range size, which is currently limited to 1.");
  auto src_layer_index = ext_param.src_layer_range.first;
  auto dst_layer_index = ext_param.src_layer_range.first;
  GE_CHK_BOOL_RET_STATUS(src_layer_index >= 0, LLM_PARAM_INVALID,
                         "Layer index:%d should be >= 0.", src_layer_index);
  GE_CHK_BOOL_RET_STATUS(src_layer_index == dst_layer_index, LLM_PARAM_INVALID,
                         "Src layer:%d should be equal to dst layer:%d.", src_layer_index, dst_layer_index);
  GE_CHK_BOOL_RET_STATUS(!src_blocks.empty(),
                         LLM_PARAM_INVALID,
                         "src_blocks is empty, push from non-block cache is not supported yet");
  GE_CHK_BOOL_RET_STATUS(src_blocks.size() == dst_blocks.size(),
                         LLM_PARAM_INVALID,
                         "number of src_blocks (%zu) mismatches that of dst_blocks (%zu)",
                         src_blocks.size(), dst_blocks.size());
  GE_CHK_BOOL_RET_STATUS(dst_cache_index.batch_index == 0U,
                         LLM_PARAM_INVALID,
                         "invalid dst_cache_index.batch_index (%u), only 0 is supported in push block",
                         dst_cache_index.batch_index);
  constexpr uint64_t kBlocksCacheKey = 1UL;
  llm::TransferCacheConfig transfer_cache_config{};
  transfer_cache_config.src_cache_id = src_cache.cache_id;
  transfer_cache_config.layer_index = static_cast<uint64_t>(src_layer_index);
  transfer_cache_config.cluster_id = dst_cache_index.cluster_id;
  transfer_cache_config.dst_cache_id = dst_cache_index.cache_id;
  transfer_cache_config.model_id_or_cache_id = dst_cache_index.cache_id;
  transfer_cache_config.dst_layer_index = static_cast<uint64_t>(dst_layer_index);
  transfer_cache_config.type = kBlocksCacheKey;
  transfer_cache_config.tensor_num_per_layer = ext_param.tensor_num_per_layer;
  llm::TransferBlockConfig transfer_block_config{};
  transfer_block_config.src_blocks = src_blocks;
  transfer_block_config.dst_blocks = dst_blocks;
  return llm_data_dist_->TransferCache(0U, transfer_cache_config, transfer_block_config);
}

Status LlmDataDist::LlmDataDistImpl::RegisterKvCache(const CacheDesc &cache_desc,
                                                     const std::vector<uint64_t> &addrs,
                                                     const RegisterCfg &cfg,
                                                     Cache &cache) {
  GE_CHK_BOOL_RET_STATUS((llm_data_dist_ != nullptr && llm_data_dist_->IsInitialized()),
                         ge::FAILED, "LlmDataDist is not initialized");
  GE_CHK_BOOL_RET_STATUS(!addrs.empty(), LLM_PARAM_INVALID,  "addrs cann not be empty");
  GE_CHK_BOOL_RET_STATUS(addrs.size() == static_cast<size_t>(cache_desc.num_tensors), LLM_PARAM_INVALID,
                         "addrs length:%zu should be equal to num_tensors:%u",
                         addrs.size(), cache_desc.num_tensors);
  for (auto addr : addrs) {
    GE_CHK_BOOL_RET_STATUS(addr != 0UL, LLM_PARAM_INVALID,  "addr cann not be nullptr");
  }

  llm::CacheDesc internal_cache_desc{};
  internal_cache_desc.num_tensors = cache_desc.num_tensors;
  internal_cache_desc.data_type = static_cast<ge::DataType>(cache_desc.data_type);
  internal_cache_desc.shape = cache_desc.shape;
  internal_cache_desc.placement = static_cast<uint32_t>(cache_desc.placement);
  internal_cache_desc.seq_len_dim_index = 0;
  internal_cache_desc.remote_accessible = cfg.remote_access_flag;

  llm::Cache internal_cache{};
  std::vector<uintptr_t> per_device_tensor_addrs;
  for (auto addr : addrs) {
    per_device_tensor_addrs.emplace_back(reinterpret_cast<uintptr_t>(addr));
  }
  internal_cache.per_device_tensor_addrs = {per_device_tensor_addrs};
  GE_CHK_STATUS_RET(llm_data_dist_->RegisterCache(internal_cache_desc, internal_cache), "Failed to register cache");
  cache.cache_id = internal_cache.cache_id;
  for (const auto &device_addrs : internal_cache.per_device_tensor_addrs) {
    cache.tensor_addrs.insert(cache.tensor_addrs.end(), device_addrs.begin(), device_addrs.end());
  }
  cache.cache_desc = cache_desc;
  return LLM_SUCCESS;
}

Status LlmDataDist::LlmDataDistImpl::UnregisterKvCache(const Cache &cache) {
  GE_CHK_BOOL_RET_STATUS((llm_data_dist_ != nullptr && llm_data_dist_->IsInitialized()),
                         ge::FAILED, "LlmDataDist is not initialized");
  GE_CHK_STATUS_RET(llm_data_dist_->UnregisterCache(cache.cache_id),
                    "Failed to unregister cache, cache_id = %ld", cache.cache_id);
  return LLM_SUCCESS;
}

Status LlmDataDist::LlmDataDistImpl::LinkClustersWithCfg(const std::vector<ClusterInfo> &clusters,
                                                         std::vector<ge::Status> &rets,
                                                         const LinkCfg &cfg,
                                                         const int32_t timeout) {
  GE_CHK_BOOL_RET_STATUS((llm_data_dist_ != nullptr && llm_data_dist_->IsInitialized()),
                         ge::FAILED, "LlmDataDist is not initialized");
  GE_CHK_BOOL_RET_STATUS(timeout == -1 || timeout >= 0, LLM_PARAM_INVALID,
                         "Check timeout (%d) value failed, must == -1 or >= 0", timeout);
  std::vector<llm::ClusterInfo> cluster_infos;
  GE_CHK_STATUS_RET(ConvertClusterInfos(clusters, cluster_infos), "Failed to parse cluster info");
  llm::LinkCfg inner_link_cfg = {};
  GE_CHK_STATUS_RET(ConvertLinkCfg(cfg, inner_link_cfg), "Failed to parse link cfg");
  GE_CHK_STATUS_RET(llm_data_dist_->LinkClustersWithCfg(cluster_infos, rets, inner_link_cfg, timeout),
                    "Failed to link clusters with cfg");
  return LLM_SUCCESS;
}

Status LlmDataDist::LlmDataDistImpl::UnlinkClustersWithCfg(const std::vector<ClusterInfo> &clusters,
                                                           std::vector<ge::Status> &rets,
                                                           const LinkCfg &cfg,
                                                           const int32_t timeout) {
  GE_CHK_BOOL_RET_STATUS((llm_data_dist_ != nullptr && llm_data_dist_->IsInitialized()),
                         ge::FAILED, "LlmDataDist is not initialized");
  GE_CHK_BOOL_RET_STATUS(timeout == -1 || timeout >= 0, LLM_PARAM_INVALID,
                         "Check timeout (%d) value failed, must == -1 or >= 0", timeout);
  std::vector<llm::ClusterInfo> cluster_infos;
  GE_CHK_STATUS_RET(ConvertClusterInfos(clusters, cluster_infos), "Failed to parse cluster info");
  llm::LinkCfg inner_link_cfg = {};
  GE_CHK_STATUS_RET(ConvertLinkCfg(cfg, inner_link_cfg), "Failed to parse link cfg");
  GE_CHK_STATUS_RET(llm_data_dist_->UnlinkClustersWithCfg(cluster_infos, rets, inner_link_cfg, timeout),
                    "Failed to unlink clusters with cfg");
  return LLM_SUCCESS;
}

LlmDataDist::LlmDataDist(uint64_t cluster_id, LlmRole role) {
  GELOGD("Enter LlmDataDist construction.");
  impl_ = ge::MakeUnique<LlmDataDistImpl>(cluster_id, role);
  GE_LOGE_IF(impl_ == nullptr, "Create LlmDataDist failed");
}

LlmDataDist::~LlmDataDist() = default;

Status LlmDataDist::Initialize(const std::map<AscendString, AscendString> &options) {
  GELOGI("LlmDataDist initialize start");
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, LLM_FAILED, "impl is nullptr, check LlmDataDist construct");
  const auto ret = llm::TransRetToLlmCodes(impl_->Initialize(options));
  GE_CHK_BOOL_RET_STATUS(ret == LLM_SUCCESS, ret, "Failed to initialize LlmDataDist");
  GELOGI("LlmDataDist initialized successfully");
  return LLM_SUCCESS;
}

void LlmDataDist::Finalize() {
  GELOGI("LlmDataDist finalize start");
  if (impl_ != nullptr) {
    impl_->Finalize();
  }
  GELOGI("LlmDataDist finalized successfully");
}

Status LlmDataDist::SetRole(LlmRole role, const std::map<AscendString, AscendString> &options) {
  GELOGI("[SetRole] start");
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, LLM_FAILED, "impl is nullptr, check LlmDataDist construct");
  return impl_->SetRole(role, options);
}

Status LlmDataDist::LinkLlmClusters(const std::vector<ClusterInfo> &clusters,
                                    std::vector<Status> &rets,
                                    int32_t timeout) {
  GELOGI("[LinkLlmClusters] start");
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, LLM_FAILED, "impl is nullptr, check LlmDataDist construct");
  const auto ret = impl_->LinkLlmClusters(clusters, rets, timeout);
  GE_CHK_BOOL_RET_STATUS(ret == LLM_SUCCESS, ret,
                         "[LinkLlmClusters] failed, number of clusters = %zu, timeout = %d",
                         clusters.size(), timeout);
  GELOGI("[LinkLlmClusters] success, number of clusters = %zu", clusters.size());
  return ret;
}

Status LlmDataDist::UnlinkLlmClusters(const std::vector<ClusterInfo> &clusters,
                                      std::vector<Status> &rets,
                                      int32_t timeout,
                                      bool force_flag) {
  GELOGI("[UnlinkLlmClusters] start");
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, LLM_FAILED, "impl is nullptr, check LlmDataDist construct");
  const auto ret = impl_->UnlinkLlmClusters(clusters, rets, timeout, force_flag);
  GE_CHK_BOOL_RET_STATUS(ret == LLM_SUCCESS, ret,
                         "[UnlinkLlmClusters] failed, number of clusters = %zu, timeout = %d, force_flag = %d",
                         clusters.size(), timeout, static_cast<int32_t>(force_flag));
  GELOGI("[UnlinkLlmClusters] success, number of clusters = %zu", clusters.size());
  return ret;
}

Status LlmDataDist::AllocateCache(const CacheDesc &cache_desc, Cache &cache) {
  GELOGI("[AllocateCache] start");
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, LLM_FAILED, "impl is nullptr, check LlmDataDist construct");
  const auto ret = impl_->AllocateCache(cache_desc, cache);
  GE_CHK_BOOL_RET_STATUS(ret == LLM_SUCCESS, ret, "[AllocateCache] failed");
  GELOGI("[AllocateCache] success, cache_id = %ld", cache.cache_id);
  return LLM_SUCCESS;
}

Status LlmDataDist::DeallocateCache(int64_t cache_id) {
  GELOGI("[DeallocateCache] start");
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, LLM_FAILED, "impl is nullptr, check LlmDataDist construct");
  const auto ret = impl_->DeallocateCache(cache_id);
  GE_CHK_BOOL_RET_STATUS(ret == LLM_SUCCESS, ret, "[DeallocateCache] failed, cache_id = %ld", cache_id);
  GELOGI("[DeallocateCache] success, cache_id = %ld", cache_id);
  return LLM_SUCCESS;
}

Status LlmDataDist::PullKvCache(const CacheIndex &src_cache_index,
                                const Cache &dst_cache,
                                uint32_t batch_index,
                                int64_t size,
                                const KvCacheExtParam &ext_param) {
  GELOGI("[PullKvCache] start");
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, LLM_FAILED, "impl is nullptr, check LlmDataDist construct");
  const auto ret = impl_->PullKvCache(src_cache_index, dst_cache, batch_index, size, ext_param);
  GE_CHK_BOOL_RET_STATUS(ret == LLM_SUCCESS, ret,
                         "[PullKvCache] failed, src_cluster_id = %lu, src_cache_id = %ld, src_batch_index = %u, "
                         "dst_cache_id = %ld",
                         src_cache_index.cluster_id,
                         src_cache_index.cache_id,
                         src_cache_index.batch_index,
                         dst_cache.cache_id);
  GELOGI("[PullKvCache] success, src_cluster_id = %lu, src_cache_id = %ld, src_batch_index = %u, dst_cache_id = %ld",
         src_cache_index.cluster_id,
         src_cache_index.cache_id,
         src_cache_index.batch_index,
         dst_cache.cache_id);
  return LLM_SUCCESS;
}

Status LlmDataDist::PullKvBlocks(const CacheIndex &src_cache_index,
                                 const Cache &dst_cache,
                                 const std::vector<uint64_t> &src_blocks,
                                 const std::vector<uint64_t> &dst_blocks,
                                 const KvCacheExtParam &ext_param) {
  GELOGI("[PullKvCache] start");
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, LLM_FAILED, "impl is nullptr, check LlmDataDist construct");
  const auto ret = impl_->PullKvBlocks(src_cache_index, dst_cache, src_blocks, dst_blocks, ext_param);
  GE_CHK_BOOL_RET_STATUS(ret == LLM_SUCCESS, ret,
                         "[PullKvCache] failed, src_cluster_id = %lu, src_cache_id = %ld, dst_cache_id = %ld, "
                         "src_blocks = %s, dst_blocks = %s",
                         src_cache_index.cluster_id, src_cache_index.cache_id, dst_cache.cache_id,
                         ge::ToString(src_blocks).c_str(), ge::ToString(dst_blocks).c_str());
  GELOGI("[PullKvCache] success, src_cluster_id = %lu, src_cache_id = %ld, dst_cache_id = %ld, "
         "src_blocks = %s, dst_blocks = %s",
         src_cache_index.cluster_id, src_cache_index.cache_id, dst_cache.cache_id,
         ge::ToString(src_blocks).c_str(), ge::ToString(dst_blocks).c_str());
  return LLM_SUCCESS;
}

Status LlmDataDist::CopyKvCache(const Cache &src_cache,
                                const Cache &dst_cache,
                                uint32_t src_batch_index,
                                uint32_t dst_batch_index,
                                uint64_t offset,
                                int64_t size) {
  GELOGI("[CopyKvCache] start");
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, LLM_FAILED, "impl is nullptr, check LlmDataDist construct");
  rtContext_t user_ctx = nullptr;
  (void) rtCtxGetCurrent(&user_ctx);
  const auto ret = impl_->CopyKvCache(src_cache, dst_cache, src_batch_index, dst_batch_index, offset, size);
  if (user_ctx != nullptr) {
    (void) rtCtxSetCurrent(user_ctx);
  }
  GE_CHK_BOOL_RET_STATUS(ret == LLM_SUCCESS, ret,
                         "[CopyKvCache][%ld:%u->%ld:%u] failed, offset = %lu, size = %ld",
                         src_cache.cache_id, src_batch_index, dst_cache.cache_id, dst_batch_index, offset, size);
  GELOGI("[CopyKvCache][%ld:%u->%ld:%u] success, offset = %lu, size = %ld",
         src_cache.cache_id, src_batch_index, dst_cache.cache_id, dst_batch_index, offset, size);
  return ret;
}

Status LlmDataDist::CopyKvBlocks(const Cache &src_cache,
                                 const Cache &dst_cache,
                                 const std::vector<uint64_t> &src_blocks,
                                 const std::vector<std::vector<uint64_t>> &dst_blocks_list) {
  GELOGI("[CopyKvBlocks] start");
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, LLM_FAILED, "impl is nullptr, check LlmDataDist construct");
  rtContext_t user_ctx = nullptr;
  (void) rtCtxGetCurrent(&user_ctx);
  const auto ret = impl_->CopyKvBlocks(src_cache, dst_cache, src_blocks, dst_blocks_list);
  if (user_ctx != nullptr) {
    (void) rtCtxSetCurrent(user_ctx);
  }
  GE_CHK_BOOL_RET_STATUS(ret == LLM_SUCCESS,
                         ret,
                         "[CopyKvBlocks][%ld->%ld] failed",
                         src_cache.cache_id,
                         dst_cache.cache_id);
  GELOGI("[CopyKvBlocks][%ld->%ld] success", src_cache.cache_id, dst_cache.cache_id);
  return ret;
}

Status LlmDataDist::PushKvCache(const Cache &src_cache,
                                const CacheIndex &dst_cache_index,
                                uint32_t src_batch_index,
                                int64_t size,
                                const KvCacheExtParam &ext_param) {
  GELOGI("[PushKvCache] start");
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, LLM_FAILED, "impl is nullptr, check LlmDataDist construct");
  const auto ret = impl_->PushKvCache(src_cache, dst_cache_index, src_batch_index, size, ext_param);
  GE_CHK_BOOL_RET_STATUS(ret == LLM_SUCCESS, ret,
                         "[PushKvCache] failed, dst_cluster_id = %lu, dst_cache_id = %ld, dst_batch_index = %u, "
                         "src_cache_id = %ld",
                         dst_cache_index.cluster_id,
                         dst_cache_index.cache_id,
                         dst_cache_index.batch_index,
                         src_cache.cache_id);
  GELOGI("[PushKvCache] success, dst_cluster_id = %lu, dst_cache_id = %ld, dst_batch_index = %u, src_cache_id = %ld",
         dst_cache_index.cluster_id,
         dst_cache_index.cache_id,
         dst_cache_index.batch_index,
         src_cache.cache_id);
  return LLM_SUCCESS;
}

Status LlmDataDist::PushKvBlocks(const Cache &src_cache,
                                 const CacheIndex &dst_cache_index,
                                 const std::vector<uint64_t> &src_blocks,
                                 const std::vector<uint64_t> &dst_blocks,
                                 const KvCacheExtParam &ext_param) {
  GELOGI("[PushKvBlocks] start");
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, LLM_FAILED, "impl is nullptr, check LlmDataDist construct");
  const auto ret = impl_->PushKvBlocks(src_cache, dst_cache_index, src_blocks, dst_blocks, ext_param);
  GE_CHK_BOOL_RET_STATUS(ret == LLM_SUCCESS, ret,
                         "[PushKvBlocks] failed, dst_cluster_id = %lu, dst_cache_id = %ld, src_cache_id = %ld, "
                         "src_blocks = %s, dst_blocks = %s",
                         dst_cache_index.cluster_id, dst_cache_index.cache_id, src_cache.cache_id,
                         ge::ToString(src_blocks).c_str(), ge::ToString(dst_blocks).c_str());
  GELOGI("[PushKvBlocks] success, dst_cluster_id = %lu, dst_cache_id = %ld, src_cache_id = %ld, "
      "src_blocks = %s, dst_blocks = %s",
      dst_cache_index.cluster_id, dst_cache_index.cache_id, src_cache.cache_id,
      ge::ToString(src_blocks).c_str(), ge::ToString(dst_blocks).c_str());
  return LLM_SUCCESS;
}

Status LlmDataDist::RegisterKvCache(const CacheDesc &cache_desc,
                                    const std::vector<uint64_t> &addrs,
                                    const RegisterCfg &cfg,
                                    Cache &cache) {
  GELOGI("[RegisterKvCache] start");
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, LLM_FAILED, "impl is nullptr, check LlmDataDist construct");
  const auto ret = impl_->RegisterKvCache(cache_desc, addrs, cfg, cache);
  GE_CHK_BOOL_RET_STATUS(ret == LLM_SUCCESS, ret,  "[RegisterKvCache] failed, addr size = %zu", addrs.size());
  GELOGI("[RegisterKvCache] success, cache_id = %ld", cache.cache_id);
  return LLM_SUCCESS;
}

Status LlmDataDist::UnregisterKvCache(const Cache &cache) {
  GELOGI("[UnregisterKvCache] start");
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, LLM_FAILED, "impl is nullptr, check LlmDataDist construct");
  const auto ret = impl_->UnregisterKvCache(cache);
  GE_CHK_BOOL_RET_STATUS(ret == LLM_SUCCESS, ret,  "[UnregisterKvCache] failed");
  GELOGI("[UnregisterKvCache] success, cache_id = %ld", cache.cache_id);
  return LLM_SUCCESS;
}

Status LlmDataDist::LinkClustersWithCfg(const std::vector<ClusterInfo> &clusters,
                                        std::vector<ge::Status> &rets,
                                        const LinkCfg &cfg,
                                        const int32_t timeout) {
  GELOGI("[LinkClustersWithCfg] start");
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, LLM_FAILED, "impl is nullptr, check LlmDataDist construct");
  const auto ret = impl_->LinkClustersWithCfg(clusters, rets, cfg, timeout);
  GE_CHK_BOOL_RET_STATUS(ret == LLM_SUCCESS, ret,  "[LinkClustersWithCfg] failed, cluster size = %zu", clusters.size());
  GELOGI("[LinkClustersWithCfg] success, cluster size = %zu", clusters.size());
  return LLM_SUCCESS;
}


Status LlmDataDist::UnlinkClustersWithCfg(const std::vector<ClusterInfo> &clusters,
                                          std::vector<ge::Status> &rets,
                                          const LinkCfg &cfg,
                                          const int32_t timeout) {
  GELOGI("[UnlinkClustersWithCfg] start");
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, LLM_FAILED, "impl is nullptr, check LlmDataDist construct");
  const auto ret = impl_->UnlinkClustersWithCfg(clusters, rets, cfg, timeout);
  GE_CHK_BOOL_RET_STATUS(ret == LLM_SUCCESS, ret,  "[UnlinkClustersWithCfg] failed, cluster size = %zu", clusters.size());
  GELOGI("[UnlinkClustersWithCfg] success, cluster size = %zu", clusters.size());
  return LLM_SUCCESS;
}
}  // namespace llm_datadist