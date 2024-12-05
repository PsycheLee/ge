/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "v2/data_cache_engine.h"
#include "llm_datadist/llm_error_codes.h"
#include "graph/utils/tensor_utils.h"
#include "v2/statistic_manager.h"
#include "common.h"
#include "llm_utils.h"
#include "common/swap_impl.h"
#include "cache_manager.h"
#include "v2/d2h_data_transfer_job.h"

namespace llm {
namespace {
constexpr size_t kMaxDimNum = 32U;
constexpr uint32_t kDefaultNum = 1U;
constexpr size_t kSrcAndDstNum = 2U;
constexpr uint64_t kDefaultMetaMemSize = 1024U * 1024U;
constexpr uint32_t kFlagSize = 8U;

ge::Status FindContiguousBlocks(const std::vector<uint64_t> &src_blocks, const std::vector<uint64_t> &dst_blocks,
                                std::vector<std::vector<std::pair<int64_t, int64_t>>> &result) {
  GE_CHK_BOOL_RET_STATUS(src_blocks.size() == dst_blocks.size(), ge::LLM_PARAM_INVALID,
                         "src_block num:%zu not match dst_block num:%zu", src_blocks.size(), dst_blocks.size());
  std::vector<std::pair<int64_t, int64_t>> block_mapping;
  for (size_t i = 0UL; i < src_blocks.size(); ++i) {
    block_mapping.emplace_back(std::make_pair(src_blocks[i], dst_blocks[i]));
  }
  LLMUtils::FindContiguousBlockIndexPair(block_mapping, result);
  return ge::SUCCESS;
}

ge::Status SetBufferInfoCount(const PullCacheParam &pull_cache_param,
                              uint32_t &buffer_info_count,
                              uint32_t &is_pull_block,
                              std::vector<std::vector<std::pair<int64_t, int64_t>>> &contiguous_blocks_pair) {
  GE_CHK_BOOL_RET_STATUS(pull_cache_param.prompt_blocks.empty() || !pull_cache_param.decoder_blocks.empty(),
                         ge::LLM_PARAM_INVALID, "currently not support pull from discrete to continuous");
  if (pull_cache_param.decoder_blocks.empty()) {
    buffer_info_count = 1U;
    GELOGD("enter pull from contiguous to contiguous");
  } else if (pull_cache_param.prompt_blocks.empty()) {
    for (size_t i = 0UL; i < pull_cache_param.decoder_blocks.size(); ++i) {
      std::vector<std::pair<int64_t, int64_t>> block_pair{std::make_pair(i, pull_cache_param.decoder_blocks[i])};
      contiguous_blocks_pair.emplace_back(std::move(block_pair));
      buffer_info_count = contiguous_blocks_pair.size();
    }
    GELOGD("enter pull from contiguous to discrete");
  } else {
    is_pull_block = 1;
    GE_CHK_STATUS_RET(
        FindContiguousBlocks(pull_cache_param.prompt_blocks, pull_cache_param.decoder_blocks, contiguous_blocks_pair),
        "find contiguous blocks failed");
    buffer_info_count = contiguous_blocks_pair.size();
    GELOGD("enter pull from discrete to discrete");
  }

  GELOGI("transfer_cache_req set buffer info count is:%u", buffer_info_count);
  return ge::SUCCESS;
}

void SetDstAddr(const PullCacheParam &pull_cache_param, const CacheEntry &cache_entry,
                TransferCacheReq &transfer_cache_req) {
  for (uint32_t i = 0U; i < transfer_cache_req.dst_addr_count; ++i) {
    if (pull_cache_param.decoder_blocks.empty()) {
      transfer_cache_req.transfer_infos[i].dst_addr = ge::ValueToPtr(ge::PtrToValue(cache_entry.cache_addrs[i].get()) +
                                                                     pull_cache_param.batch_index * cache_entry.stride);
      // todo 地址打印上库删除
      GELOGI("transfer_cache_req set %uth dst_addr:%lu", i,
             reinterpret_cast<uintptr_t>(transfer_cache_req.transfer_infos[i].dst_addr));
    } else {
      transfer_cache_req.block_size = cache_entry.stride;
      transfer_cache_req.transfer_infos[i].dst_addr = cache_entry.cache_addrs[i].get();
      GELOGI("transfer_cache_req set block size is:%lu, set %uth dst_addr:%lu", cache_entry.stride, i,
             reinterpret_cast<uintptr_t>(transfer_cache_req.transfer_infos[i].dst_addr));
    }
  }
}

ge::Status SetBufferInfo(const PullCacheParam &pull_cache_param, const CacheEntry &cache_entry,
                         const std::vector<std::vector<std::pair<int64_t, int64_t>>> &contiguous_blocks_pair,
                         TransferCacheReq &transfer_cache_req) {
  const uint32_t dst_addr_count = transfer_cache_req.dst_addr_count;
  const uint64_t pull_size = transfer_cache_req.pull_size;
  for (uint32_t i = 0U; i < transfer_cache_req.buffer_info_count; ++i) {
    auto &src_buffer_info = transfer_cache_req.transfer_infos[dst_addr_count + i].buffer_info;
    auto &dst_buffer_info =
        transfer_cache_req.transfer_infos[dst_addr_count + transfer_cache_req.buffer_info_count + i].buffer_info;
    if (pull_cache_param.decoder_blocks.empty()) {
      dst_buffer_info.buffer_len = pull_size;
      dst_buffer_info.block_start_index = 0U;
      src_buffer_info.buffer_len = pull_size;
      src_buffer_info.block_start_index = 0U;
      GELOGI("transfer_cache_req:[] buffer_len is:%lu, block_start_index is:%lu", dst_buffer_info.buffer_len,
             dst_buffer_info.block_start_index);
      break;
    }
    const auto &contiguous_block_pair = contiguous_blocks_pair[i];
    const int64_t src_index = contiguous_block_pair.front().first;
    const int64_t dst_index = contiguous_block_pair.front().second;
    const bool is_contiguous =
        ((contiguous_block_pair.back().first - src_index) == static_cast<int64_t>(contiguous_block_pair.size() - 1U)) &&
        ((contiguous_block_pair.back().second - dst_index) == static_cast<int64_t>(contiguous_block_pair.size() - 1U));
    GE_CHK_BOOL_RET_STATUS(is_contiguous, ge::LLM_PARAM_INVALID, "aggregate contiguous block failed");
    const int64_t dst_end_index = contiguous_block_pair.back().second;
    GE_CHK_BOOL_RET_STATUS((static_cast<uint64_t>(dst_index) < cache_entry.num_blocks) &&
                               (static_cast<uint64_t>(dst_end_index) < cache_entry.num_blocks),
                           ge::LLM_PARAM_INVALID, "dst block index[%ld] or [%ld] is out of range[0, %lu)", dst_index,
                           dst_end_index, cache_entry.num_blocks);
    src_buffer_info.buffer_len = contiguous_block_pair.size() * cache_entry.stride;
    src_buffer_info.block_start_index = contiguous_blocks_pair[i].front().first;
    dst_buffer_info.buffer_len = contiguous_block_pair.size() * cache_entry.stride;
    dst_buffer_info.block_start_index = contiguous_blocks_pair[i].front().second;
    GELOGI("transfer_cache_req: buffer_len is:%lu, src block_start_index is:%lu, dst block_start_index is:%lu",
           src_buffer_info.buffer_len, src_buffer_info.block_start_index, dst_buffer_info.block_start_index);
  }
  return ge::SUCCESS;
}

ge::Status ConstructTransferInfo(const PullCacheParam &pull_cache_param, const CacheEntry &cache_entry,
                                 const CacheKey &cache_key, const EntityPtr &comm_entity, int32_t timeout) {
  auto &request = *ge::PtrToPtr<uint8_t, TransferCacheReq>(comm_entity->GetEntityInfo().send_buffer_req_ptr);
  std::vector<std::vector<std::pair<int64_t, int64_t>>> contiguous_blocks_pair;
  uint32_t buffer_info_count = 0U;
  uint32_t is_pull_block = 0U;
  GE_CHK_STATUS_RET(SetBufferInfoCount(pull_cache_param, buffer_info_count, is_pull_block, contiguous_blocks_pair),
                    "set buffer_info_count failed");
  uint64_t request_size =
      sizeof(TransferCacheReq) + sizeof(TransferInfo) * (static_cast<uint64_t>(buffer_info_count) * kSrcAndDstNum +
                                                         cache_entry.cache_addrs.size());
  GE_CHK_BOOL_RET_STATUS(request_size <= (kDefaultMetaMemSize - kFlagSize), ge::LLM_PARAM_INVALID,
                         "buffer info count[%u] is to large, request size[%lu] is out of range[0, %lu]",
                         buffer_info_count, request_size, (kDefaultMetaMemSize - kFlagSize));

  request.cache_id = cache_key.prompt_cache_id;
  request.batch_index = cache_key.prompt_batch_index;
  request.req_id = cache_key.req_id;
  request.prefix_id = cache_key.prefix_id;
  request.model_id = cache_key.model_id;
  request.dst_addr_count = static_cast<uint32_t>(cache_entry.cache_addrs.size());
  request.buffer_info_count = buffer_info_count;
  request.is_pull_block = is_pull_block;
  request.dst_placement = 1;
  request.timeout_in_ms = timeout;
  request.num_tensors = request.dst_addr_count;
  request.pull_size = pull_cache_param.size > 0 ? static_cast<uint64_t>(pull_cache_param.size) : cache_entry.stride;
  request.max_block_index = pull_cache_param.prompt_blocks.empty() ? 0UL :
                            *std::max_element(pull_cache_param.prompt_blocks.cbegin(),
                                              pull_cache_param.prompt_blocks.cend());

  SetDstAddr(pull_cache_param, cache_entry, request);
  GE_CHK_STATUS_RET(SetBufferInfo(pull_cache_param, cache_entry, contiguous_blocks_pair, request),
                    "Failed to set buffer info");
  return ge::SUCCESS;
}
}  // namespace
ge::Status DataCacheEngine::Register(const llm::CacheDesc &cache_desc, const std::vector<CacheKey> &cache_keys,
                                     llm::Cache &cache) {
  GE_CHK_BOOL_RET_STATUS(!cache_desc.shape.empty() && (cache_desc.shape.size() < kMaxDimNum), ge::LLM_PARAM_INVALID,
                         "Invalid shape: %s, dim_num (%zu) must be in range [1, 33)",
                         ge::ToString(cache_desc.shape).c_str(), cache_desc.shape.size());
  GE_CHECK_GE(cache.per_device_tensor_addrs.size(), 1);
  GE_CHK_BOOL_RET_STATUS(cache_desc.num_tensors == static_cast<uint32_t>(cache.per_device_tensor_addrs[0].size()),
                         ge::LLM_PARAM_INVALID, "cache addrs size[%zu] is not equal to num_tensors[%u] of cache_desc",
                         cache.per_device_tensor_addrs[0].size(), cache_desc.num_tensors);
  const auto cache_id = cache_id_gen_.fetch_add(1, std::memory_order::memory_order_relaxed);
  GE_CHECK_GE(cache_id, 1);
  int64_t tensor_size;
  GE_CHK_STATUS_RET(ge::TensorUtils::CalcTensorMemSize(ge::GeShape(cache_desc.shape), ge::FORMAT_ND,
                                                       cache_desc.data_type, tensor_size),
                    "Failed to calc tensor size, shape = %s, dtype = %d", ge::ToString(cache_desc.shape).c_str(),
                    static_cast<int32_t>(cache_desc.data_type));
  GELOGI("[Register] start, placement:%u", static_cast<uint32_t>(cache_desc.placement));
  if (cache_desc.placement == static_cast<uint32_t>(CachePlacement::DEVICE)) {
    auto addrs = cache.per_device_tensor_addrs[0LU];
    for (const auto &addr : addrs) {
      GE_CHK_BOOL_RET_STATUS(addr != 0U, ge::LLM_PARAM_INVALID, "The addr of cache can not be zero.");
      void *mem_ptr = ge::ValueToPtr(addr);
      GE_CHK_STATUS_RET(
          comm_entity_manager_->RegisterCommMemAddr(mem_ptr, tensor_size, HcclMemType::HCCL_MEM_TYPE_DEVICE));
    }
  }
  GE_CHK_STATUS_RET(cache_manager_->RegisterCacheEntry(cache_id, cache_keys, cache_desc,
                                                       cache.per_device_tensor_addrs[0U], tensor_size),
                    "Register cache entry failed.");
  cache.cache_id = cache_id;
  GELOGI("[cache_id:%ld][Register] success, num_tensors = %u, shape = %s", cache_id, cache_desc.num_tensors,
         ge::ToString(cache_desc.shape).c_str());
  return ge::SUCCESS;
}

ge::Status DataCacheEngine::GetResponseInfo(const EntityPtr &entity) {
  void *resp_addr = entity->GetEntityInfo().local_resp_ptr;
  const auto &response_info = ge::PtrToPtr<void, ResponseInfo>(resp_addr);
  GE_ASSERT_NOTNULL(response_info);
  // 校验response里面的数据
  auto ret = static_cast<ge::Status>(response_info->ret_code);
  GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret,
                         "pull cache failed, not find kv in remote cluster[%lu]", entity->GetClusterId());
  GELOGI("entity:%s success to receive cache", entity->GetDesc().c_str());
  return ge::SUCCESS;
}

ge::Status DataCacheEngine::SendCacheInfoToRemote(const EntityPtr &entity) const {
  const auto &entity_info = entity->GetEntityInfo();
  const auto &request = *ge::PtrToPtr<uint8_t, TransferCacheReq>(entity->GetEntityInfo().send_buffer_req_ptr);
  uint64_t request_size = sizeof(TransferCacheReq) +
                          sizeof(TransferInfo) * (static_cast<uint64_t>(request.buffer_info_count) * kSrcAndDstNum +
                                                  request.dst_addr_count);
  GELOGI("transfer_cache_req size:%lu", request_size);
  int8_t *local_flag_ptr = ge::PtrToPtr<void, int8_t>(entity_info.send_buffer_req_flag_ptr);
  *local_flag_ptr = 1;
  // put reqinfo
  std::vector<HcclOneSideOpDesc> cache_info_hccl_desc{HcclOneSideOpDesc{
      entity_info.send_buffer_req_ptr, entity_info.remote_req_ptr, request_size, HCCL_DATA_TYPE_INT8}};
  GE_CHK_STATUS_RET(entity->BatchPutAsync(cache_info_hccl_desc, req_stream_),
                    "put cache info to remote_cluster[%lu] failed", entity->GetClusterId());

  // put flag
  std::vector<HcclOneSideOpDesc> flag_hccl_desc{HcclOneSideOpDesc{
      entity_info.send_buffer_req_flag_ptr, entity_info.remote_flag_ptr, sizeof(int8_t), HCCL_DATA_TYPE_INT8}};
  GE_CHK_STATUS_RET(entity->BatchPutAsync(flag_hccl_desc, req_stream_),
                    "put cache info flag to remote_cluster[%lu] failed", entity->GetClusterId());

  auto &send_statistic_info = entity->GetSendStatisticInfo();
  send_statistic_info.req_info_put_times++;
  return ge::SUCCESS;
}

ge::Status DataCacheEngine::SynchronizeStreamTask(const EntityPtr &entity, const TimePoint &start_time) const {
  GE_ASSERT_RT_OK(rtStreamSynchronizeWithTimeout(req_stream_, sync_cache_timeout_));
  void *local_sync_flag_addr = entity->GetEntityInfo().local_resp_flag_ptr;
  int8_t *local_sync_flag = ge::PtrToPtr<void, int8_t>(local_sync_flag_addr);

  while (true) {
    const int8_t flag = *local_sync_flag;
    if (flag == 1) {
      auto &recv_statistic_info = entity->GetRecvStatisticInfo();
      recv_statistic_info.sync_flag_get_times++;
      GELOGI("entity:%s get sync flag success:%u", entity->GetDesc().c_str(), flag);
      break;
    }
    const auto &current_time = std::chrono::steady_clock::now();
    const uint64_t duration = std::chrono::duration_cast<std::chrono::milliseconds>(current_time - start_time).count();
    if (duration > static_cast<uint64_t>(sync_cache_timeout_)) {
      GELOGE(ge::LLM_TIMEOUT, "entity:%s synchronize timeout, time:%lu", entity->GetDesc().c_str(), duration);
      return ge::LLM_TIMEOUT;
    }
  }
  entity->ClearResponseFlags();
  GELOGI("entity:%s synchronize success", entity->GetDesc().c_str());
  return ge::SUCCESS;
}

ge::Status DataCacheEngine::PullCacheFromRemote(const EntityPtr &entity, const TimePoint &start_time) const {
  GE_CHK_STATUS_RET(SendCacheInfoToRemote(entity), "send cache info to remote cluster:%lu failed",
                    entity->GetClusterId());

  GE_CHK_STATUS_RET(SynchronizeStreamTask(entity, start_time), "pull cache timeout");

  GE_CHK_STATUS_RET(GetResponseInfo(entity), "get response failed from remote cluster:%lu", entity->GetClusterId());
  return ge::SUCCESS;
}

ge::Status DataCacheEngine::PullCache(int64_t cache_id, const CacheKey &cache_key,
                                      const PullCacheParam &pull_cache_param) {
  const auto start = std::chrono::steady_clock::now();
  // cache_id is local, find local addr by cache_id
  CacheEntry cache_entry;
  GE_CHK_BOOL_RET_STATUS(cache_manager_->GetCacheEntry(cache_id, cache_entry), ge::LLM_KV_CACHE_NOT_EXIST,
                         "cache id:%ld not found", cache_id);
  GE_CHK_STATUS_RET(CheckParam(cache_entry, pull_cache_param), "[cache_id:%ld] check param failed", cache_id);

  const auto entity = comm_entity_manager_->GetEntityByRemoteClusterId(cache_key.prompt_cluster_id);
  GE_CHK_BOOL_RET_STATUS(entity != nullptr, ge::LLM_NOT_YET_LINK,
                         "current cluster is not linked with remote cluster:%lu", cache_key.prompt_cluster_id);
  // in case of entity is erased here.
  std::lock_guard<std::mutex> pull_lock(entity->GetPullMutex());
  GE_CHK_BOOL_RET_STATUS((entity->GetCurState() != FsmState::FSM_DESTROYED_STATE), ge::LLM_NOT_YET_LINK,
                         "current cluster is not linked with remote cluster:%lu", cache_key.prompt_cluster_id);
  GELOGI("Get lock cost:%ld",
         std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());
  GE_CHK_RT_RET(rtCtxSetCurrent(entity->GetCurrentContext()));
  GE_CHK_BOOL_RET_STATUS(entity->CheckEntityInfo(), ge::LLM_NOT_YET_LINK,
                         "pull cache must wait until the query_register_mem_status return ok");
  entity->ClearResponseFlags();
  if (cache_entry.placement == CachePlacement::HOST) {
    D2HDataTransferClient client(*entity, req_stream_);
    return client.PullCache(cache_entry, cache_key, pull_cache_param, sync_cache_timeout_);
  }

  GE_CHK_STATUS_RET(ConstructTransferInfo(pull_cache_param, cache_entry, cache_key, entity, sync_cache_timeout_));
  GE_CHK_STATUS_RET(PullCacheFromRemote(entity, start), "Failed to pull kv from remote cluster:%lu",
                    cache_key.prompt_cluster_id);
  return ge::SUCCESS;
}

ge::Status DataCacheEngine::SwapBlocks(const Cache &src, const Cache &dst, const uint64_t block_size,
                                       const uint32_t type,
                                       const std::vector<std::pair<int64_t, int64_t>> &block_mapping) const {
  SwapImpl swap_impl(device_id_);
  GE_CHK_STATUS_RET(swap_impl.SwapBlocks(src, dst, block_size, type, block_mapping));
  return ge::SUCCESS;
}

ge::Status DataCacheEngine::Initialize(const std::map<ge::AscendString, ge::AscendString> &options) {
  DecoderWaitTimeInfo wait_time_info{};
  GE_CHK_STATUS_RET(LLMUtils::ParserWaitTimeInfo(options, wait_time_info), "parser wait time info failed");
  sync_cache_timeout_ = wait_time_info.sync_kv_wait_time;
  int32_t device_id;
  GE_CHK_STATUS_RET(LLMUtils::ParserDeviceId(options, device_id), "Failed to get device id");
  GE_CHK_STATUS_RET(InitializeMemoryPool(options), "Failed to initialize memory pool");
  GE_ASSERT_RT_OK(rtSetDevice(device_id));
  device_id_ = device_id;
  GE_ASSERT_RT_OK(rtCtxGetCurrent(&rt_context_));
  // create stream
  GE_ASSERT_RT_OK(
      rtStreamCreateWithFlags(&req_stream_, RT_STREAM_PRIORITY_DEFAULT, RT_STREAM_FAST_LAUNCH | RT_STREAM_FAST_SYNC));
  return ge::SUCCESS;
}

void DataCacheEngine::Finalize() const{
  if (npu_pool_memory_ != nullptr) {
    GE_CHK_RT(rtFree(npu_pool_memory_));
  }
  if (req_stream_ != nullptr) {
    (void)rtStreamDestroy(req_stream_);
  }
  if (device_id_ != -1) {
    (void)rtDeviceReset(device_id_);
  }
}

void DataCacheEngine::SetCommEntityManager(CommEntityManager *comm_entity_manager) {
  comm_entity_manager_ = comm_entity_manager;
}

void DataCacheEngine::SetCacheManager(CacheManager *cache_manager) {
  cache_manager_ = cache_manager;
}

ge::Status DataCacheEngine::InitializeMemoryPool(const std::map<ge::AscendString, ge::AscendString> &options) {
  const auto it = options.find(LLM_OPTION_MEM_POOL_CONFIG);
  if (it == options.cend()) {
    GELOGI("memory pool is not enabled");
    return ge::SUCCESS;
  }
  const std::string &json_str = it->second.GetString();
  nlohmann::json json_obj;
  size_t page_shift = 16U;  // 64KB by default
  try {
    json_obj = nlohmann::json::parse(json_str);
    GE_CHK_BOOL_RET_STATUS(json_obj.at("memory_size").is_number_unsigned(), ge::LLM_PARAM_INVALID,
                           "memory_size is not an unsigned integer: config = %s", json_str.c_str());
    npu_pool_size_ = json_obj.at("memory_size").get<size_t>();
    if (json_obj.contains("page_shift")) {
      GE_CHK_BOOL_RET_STATUS(json_obj.at("page_shift").is_number_unsigned(), ge::LLM_PARAM_INVALID,
                             "page_shift is not an unsigned integer: config = %s", json_str.c_str() );
      page_shift = json_obj.at("page_shift").get<size_t>();
    }
  } catch (nlohmann::json::exception &e) {
    REPORT_CALL_ERROR("E19999", "Failed to parse memory pool config: %s", json_str.c_str());
    GELOGE(ge::LLM_PARAM_INVALID, "Failed to parse memory pool config: \"%s\", exception = %s", json_str.c_str(), e.what());
    return ge::LLM_PARAM_INVALID;
  }
  gert::ScalableConfig config{};
  config.page_idem_num = page_shift;
  config.page_mem_size_total_threshold = npu_pool_size_;
  npu_mem_pool_ = ge::MakeUnique<LlmMemPool>(config);
  GE_CHECK_NOTNULL(npu_mem_pool_, "Failed to create memory pool");
  GE_CHK_BOOL_RET_STATUS(
      rtMalloc(&npu_pool_memory_, npu_pool_size_, RT_MEMORY_HBM, GE_MODULE_NAME_U16) == RT_ERROR_NONE,
      ge::LLM_DEVICE_OUT_OF_MEMORY,
      "Failed to allocate memory for memory_pool, config = %s", json_str.c_str());
  GE_CHK_STATUS_RET(npu_mem_pool_->Initialize(npu_pool_memory_, npu_pool_size_),
                    "Failed to initialize memory pool, config = %s", json_str.c_str());
  GE_CHK_STATUS(
      comm_entity_manager_->RegisterCommMemAddr(npu_pool_memory_, npu_pool_size_, HcclMemType::HCCL_MEM_TYPE_DEVICE));
  cache_manager_->SetLlmMemPool(npu_mem_pool_.get());
  GELOGI("memory_size = %lu B, page_shift = %zu, page_size = %lu B", npu_pool_size_, page_shift, (1UL << page_shift));
  return ge::SUCCESS;
}

ge::Status DataCacheEngine::Allocate(const CacheDesc &cache_desc, const vector<CacheKey> &cache_keys, Cache &cache) {
  GE_CHK_BOOL_RET_STATUS(npu_pool_memory_ != nullptr, ge::LLM_FEATURE_NOT_ENABLED, "memory pool is not enabled");
  GE_CHK_BOOL_RET_STATUS(cache_desc.placement == static_cast<uint32_t>(CachePlacement::DEVICE), ge::LLM_PARAM_INVALID,
                         "Allocating host cache is not supported");
  GE_CHK_BOOL_RET_STATUS(!cache_desc.shape.empty() && (cache_desc.shape.size() < kMaxDimNum), ge::LLM_PARAM_INVALID,
                         "Invalid shape: %s, dim_num (%zu) must be in range [1, 33)",
                         ge::ToString(cache_desc.shape).c_str(), cache_desc.shape.size());
  const auto cache_id = cache_id_gen_.fetch_add(1, std::memory_order::memory_order_relaxed);
  GE_CHECK_GE(cache_id, 1);
  GE_CHK_STATUS_RET(cache_manager_->Allocate(cache_id, cache_desc, cache_keys, cache));
  GELOGI("[cache_id:%ld][Allocate] success, num_tensors = %u, shape = %s", cache_id, cache_desc.num_tensors,
         ge::ToString(cache_desc.shape).c_str());
  return ge::SUCCESS;
}

ge::Status DataCacheEngine::Deallocate(int64_t cache_id) const{
  GE_CHK_BOOL_RET_STATUS(npu_pool_memory_ != nullptr, ge::LLM_FEATURE_NOT_ENABLED, "memory pool is not enabled");
  return cache_manager_->Deallocate(cache_id);
}

ge::Status DataCacheEngine::RemoveCacheKey(const CacheKey &cache_key) const {
  GE_CHK_BOOL_RET_STATUS(npu_pool_memory_ != nullptr, ge::LLM_FEATURE_NOT_ENABLED, "memory pool is not enabled");
  return cache_manager_->RemoveCacheKey(cache_key);
}

ge::Status DataCacheEngine::CopyCache(const CopyCacheParam &copy_cache_param) const {
  GE_CHK_RT_RET(rtCtxSetCurrent(rt_context_));
  return cache_manager_->CopyCache(copy_cache_param);
}

ge::Status DataCacheEngine::CheckCapacity(size_t size) {
  GE_CHK_BOOL_RET_STATUS(npu_mem_pool_ != nullptr, ge::LLM_FEATURE_NOT_ENABLED, "memory pool is not enabled");
  auto ret = (npu_mem_pool_->AllocShared(size) != nullptr) ? ge::SUCCESS : ge::LLM_DEVICE_OUT_OF_MEMORY;
  GELOGI("check size = %zu, check result = %u", size, ret);
  return ret;
}

ge::Status DataCacheEngine::CheckParam(const CacheEntry &cache_entry, const PullCacheParam &pull_cache_param) {
  GE_CHK_BOOL_RET_STATUS(pull_cache_param.batch_index < cache_entry.batch_size, ge::LLM_PARAM_INVALID,
                         "dst_batch_index:%u out of range [0, %u)",
                         pull_cache_param.batch_index, cache_entry.batch_size);
  if (pull_cache_param.decoder_blocks.empty()) {
    GE_CHK_BOOL_RET_STATUS(cache_entry.num_blocks == 0,
                           ge::LLM_PARAM_INVALID,
                           "check failed, request expect local cache is non-blocks");
    GE_CHK_BOOL_RET_STATUS((pull_cache_param.size < 0) ||
        (static_cast<uint64_t>(pull_cache_param.size) <= cache_entry.stride),
                           ge::LLM_PARAM_INVALID,
                           "pull_size(%ld) > cache stride(%lu)",
                           pull_cache_param.size, cache_entry.stride);
  } else {
    GE_CHK_BOOL_RET_STATUS(cache_entry.num_blocks > 0,
                           ge::LLM_PARAM_INVALID,
                           "check failed, request expect local cache is blocks");
  }
  if ((cache_entry.placement == CachePlacement::HOST) && (cache_entry.num_blocks > 0U)) {
    for (const auto block_index : pull_cache_param.decoder_blocks) {
      GE_CHK_BOOL_RET_STATUS(block_index < cache_entry.num_blocks,
                             ge::LLM_PARAM_INVALID,
                             "local block index out of bound, index = %lu, num_blocks = %lu",
                             block_index, cache_entry.num_blocks);
    }
    GE_CHK_BOOL_RET_STATUS(pull_cache_param.prompt_blocks.empty() ||
        (pull_cache_param.decoder_blocks.size() == pull_cache_param.prompt_blocks.size()),
                           ge::LLM_PARAM_INVALID,
                           "check failed, src_block_index.size() = %zu, dst_block_index.size() = %zu",
                           pull_cache_param.prompt_blocks.size(),
                           pull_cache_param.decoder_blocks.size());
  }
  return ge::SUCCESS;
}
}  // namespace llm
