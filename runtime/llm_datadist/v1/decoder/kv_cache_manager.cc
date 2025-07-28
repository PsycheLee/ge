/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "decoder/kv_cache_manager.h"
#include "common/llm_ge_api.h"

namespace llm {
namespace {
constexpr uint32_t kGraphId = 0U;
constexpr int32_t kMergeKvTimeoutInMills = 3000;
constexpr int32_t kEstimatedKvPullTimeInMs = 30;
constexpr int32_t kMillsToMicros = 1000;
}  // namespace

void KvCacheManager::Initialize(const ModelDesc &model_desc,
                                std::shared_ptr<PagedAttentionOptions> &paged_attention_options,
                                std::shared_ptr<BlockSpaceManager> &block_space_manager) {
  const std::vector<ModelDesc> model_desces = {model_desc};
  std::vector<std::shared_ptr<PagedAttentionOptions>> all_page_attention_options = {paged_attention_options};
  std::vector<std::shared_ptr<BlockSpaceManager>> all_block_space_managers = {block_space_manager};
  Initialize(model_desces, all_page_attention_options, all_block_space_managers);
}
void KvCacheManager::Initialize(const std::vector<ModelDesc> &model_desces,
                                std::vector<std::shared_ptr<PagedAttentionOptions>> &paged_attention_options,
                                std::vector<std::shared_ptr<BlockSpaceManager>> &block_space_manager) {
  timeout_in_sec_ = model_desces[0UL].wait_time_info.sync_kv_wait_time;
  batch_sizes_.resize(model_desces.size(), 0);
  batch_nums_.resize(model_desces.size(), 0);
  req_id_by_batch_idx_.resize(model_desces.size());
  for (size_t i = 0U; i < model_desces.size(); ++i) {
    batch_sizes_[i] = model_desces[i].batch_size;
    batch_nums_[i] = model_desces[i].batch_num;
    req_id_by_batch_idx_[i].resize(batch_nums_[i], std::vector<uint64_t>(batch_sizes_[i], UINT64_MAX));
  }
  pull_kv_indices_ = model_desces[0UL].pull_kv_indices;
  batch_indices_ = model_desces[0UL].batch_indices;
  pull_kv_out_indices_ = model_desces[0UL].pull_kv_out_indices;
  merge_kv_out_indices_ = model_desces[0UL].merge_kv_out_indices;
  all_paged_attention_options_ = paged_attention_options;
  all_block_space_managers_ = block_space_manager;

  // sizeof(SyncKvReqInfo) = 3 * sizeof(uint64_t)
  ge::TensorDesc pull_kv_tensor_desc(ge::Shape({sizeof(PullKvReqInfo)}), ge::FORMAT_ND, ge::DT_UINT8);
  pull_kv_inputs_.emplace_back(pull_kv_tensor_desc);

  // sizeof(MergeKvReqInfo) = 2 * sizeof(uint64_t)
  ge::TensorDesc merge_kv_tensor_desc(ge::Shape({sizeof(MergeKvReqInfo)}), ge::FORMAT_ND, ge::DT_UINT8);
  merge_kv_inputs_.emplace_back(merge_kv_tensor_desc);

  // 当前只支持一个cache
  idle_cache_ids_.resize(model_desces.size(), {0});
  req_id_to_cache_ids_.resize(model_desces.size());
  GELOGI("KvCacheManager initialized, timeout_in_ms = %d, num_batches = %s", timeout_in_sec_,
         ToString(batch_sizes_).c_str());
}

void KvCacheManager::FillPullKvReqInfo(const LLMReq &llm_req, const int32_t timeout_in_ms, const uint64_t model_id,
                                       PullKvReqInfo *sync_req_info) {
  sync_req_info->req_id = llm_req.GetReqId();
  sync_req_info->model_id = model_id;
  sync_req_info->cache_id = -1;
  sync_req_info->batch_index = 0;
  sync_req_info->prompt_cluster_id = llm_req.GetPromptClusterId();
  int64_t timeout = static_cast<int64_t>(timeout_in_ms);
  sync_req_info->timeout = static_cast<uint64_t>(timeout * kMillsToMicros);
  const auto &block_table = all_block_space_managers_[model_id]->GetBlockTable(llm_req);
  size_t idx = 0;
  for (auto iter = block_table.begin(); iter != block_table.end(); ++iter) {
    sync_req_info->block_indices[idx] = iter->get()->block_index;
    idx++;
  }
  sync_req_info->block_count = idx;
  sync_req_info->prompt_block_count = 0U;
  sync_req_info->is_pull_with_offset = 0U;
  sync_req_info->src_cache_offset = 0U;
  sync_req_info->dst_cache_offset = 0U;
}

ge::Status KvCacheManager::PullKv(const LLMReq &llm_req, const int32_t timeout_in_ms, uint64_t model_id) {
  const auto &paged_attention_options = all_paged_attention_options_[model_id];
  if (paged_attention_options->enable) {
    const auto ret = AllocateBlock(llm_req, model_id);
    GE_CHK_STATUS_RET(ret, "Request[%lu] allocate block failed, ret = %u", llm_req.GetReqId());
  }
  const auto req_id = llm_req.GetReqId();
  auto max_block_num_per_seq = static_cast<uint64_t>(std::ceil(
      static_cast<ge::float32_t>(paged_attention_options->max_seq_len) / paged_attention_options->block_size));
  uint64_t len = sizeof(PullKvReqInfo) + max_block_num_per_seq * sizeof(uint64_t);
  PullKvReqInfo* sync_req_info = (PullKvReqInfo*)malloc(len);
  GE_CHECK_NOTNULL(sync_req_info);
  FillPullKvReqInfo(llm_req, timeout_in_ms, model_id, sync_req_info);
  pull_kv_inputs_.front().SetShapeDim(0U, static_cast<int64_t>(len));
  pull_kv_inputs_.front().SetData(ge::PtrToPtr<PullKvReqInfo, uint8_t>(sync_req_info), len);
  ge::ScopeGuard guarder([&sync_req_info]() { free(sync_req_info); });
  GELOGD("Request[%lu] Feed push KV request start, prompt_cluster_id = %lu", req_id, llm_req.GetPromptClusterId());
  ge::DataFlowInfo data_flow_info;
  const auto tp_start = std::chrono::steady_clock::now();
  auto ret = GeApi::GetInstance().FeedDataFlowGraph(kGraphId, pull_kv_indices_, pull_kv_inputs_, data_flow_info,
                                                    timeout_in_ms);
  GE_CHK_STATUS_RET(ret, "Request [%lu] Failed to feed push kv request, prompt_cluster_id = %lu",
                    req_id, llm_req.GetPromptClusterId());

  const auto tp_feed_end = std::chrono::steady_clock::now();
  auto cost_in_us = std::chrono::duration_cast<std::chrono::microseconds>(tp_feed_end - tp_start);
  GEEVENT("[LlmPerf] Request [%lu] Feed PushKV ended, prompt_cluster_id = %lu, elapsed_us = %ld",
          req_id, llm_req.GetPromptClusterId(), cost_in_us.count());

  std::vector<ge::Tensor> outputs;
  GELOGD("Request [%lu] Fetch PullKv output start, indices = %s", llm_req.GetReqId(),
         ge::ToString(pull_kv_out_indices_).c_str());
  ret = GeApi::GetInstance().FetchDataFlowGraph(kGraphId, pull_kv_out_indices_, outputs, data_flow_info, timeout_in_ms);
  GE_CHK_STATUS_RET(ret, "Request [%lu] Failed to fetch sync kv response", req_id);
  GE_CHK_STATUS_RET(LLMUtils::CheckOutputsRetCode(outputs), "Request [%lu] failed to pull KV", req_id);
  const auto tp_fetch_end = std::chrono::steady_clock::now();
  cost_in_us = std::chrono::duration_cast<std::chrono::microseconds>(tp_fetch_end - tp_feed_end);
  GEEVENT("[LlmPerf] Request [%lu] Fetch PullKV ended, elapsed_us = %ld", req_id, cost_in_us.count());
  return ge::SUCCESS;
}

ge::Status KvCacheManager::AllocateBlock(const LLMReq &llm_req, uint64_t model_id) {
  const auto &paged_attention_options = all_paged_attention_options_[model_id];
  if (llm_req.GetPromptLength() > paged_attention_options->max_seq_len) {
    GELOGE(ge::LLM_PARAM_INVALID, "Req seq len %llu is bigger than max seq len %llu, req id:%llu",
           llm_req.GetPromptLength(), paged_attention_options->max_seq_len, llm_req.GetReqId());
    return ge::LLM_PARAM_INVALID;
  }
  LLMReq request = llm_req;
  request.SetSequenceLen(request.GetPromptLength());
  return all_block_space_managers_[model_id]->Allocate(request);
}

ge::Status KvCacheManager::MergeKv(const uint64_t request_id, const int32_t batch_id, const int32_t batch_index,
                                   uint64_t model_id) {
  if (all_paged_attention_options_[model_id]->enable) {
    return ge::SUCCESS;
  }
  const auto batch_index_value = static_cast<uint64_t>(batch_index);
  MergeKvReqInfo merge_req_info;
  merge_req_info.req_id = request_id;
  merge_req_info.model_id = model_id;
  merge_req_info.batch_index = batch_index_value;
  merge_req_info.batch_id = batch_id;
  merge_kv_inputs_.front().SetData(ge::PtrToPtr<MergeKvReqInfo, uint8_t>(&merge_req_info), sizeof(MergeKvReqInfo));
  GELOGD("Request[%lu] Feed sync KV request start, input index = %ld, batch_id = %d, batch index = %d",
         request_id,
         batch_indices_.front(),
         batch_id,
         batch_index);
  ge::DataFlowInfo data_flow_info;
  const auto tp_start = std::chrono::steady_clock::now();
  auto ret = GeApi::GetInstance().FeedDataFlowGraph(kGraphId,
                                                    batch_indices_,
                                                    merge_kv_inputs_,
                                                    data_flow_info,
                                                    kMergeKvTimeoutInMills);
  GE_CHK_STATUS_RET(ret, "Failed to feed sync kv request, request = %lu", request_id);
  const auto tp_feed_end = std::chrono::steady_clock::now();
  auto cost_in_us = std::chrono::duration_cast<std::chrono::microseconds>(tp_feed_end - tp_start);
  GEEVENT("[LlmPerf] Request [%lu] Feed MergeKV ended, elapsed_us = %ld", request_id, cost_in_us.count());

  std::vector<ge::Tensor> outputs;
  GELOGD("Request [%lu] finish out indices size:%zu, index0:%u",
         request_id, merge_kv_out_indices_.size(), merge_kv_out_indices_.front());
  ret = GeApi::GetInstance().FetchDataFlowGraph(kGraphId,
                                                merge_kv_out_indices_,
                                                outputs,
                                                data_flow_info,
                                                kMergeKvTimeoutInMills);
  GE_CHK_STATUS_RET(ret, "Failed to fetch sync kv response, request = %lu", request_id);
  GE_CHK_STATUS_RET(LLMUtils::CheckOutputsRetCode(outputs), "Request [%lu] failed to merge KV", request_id);
  const auto tp_fetch_end = std::chrono::steady_clock::now();
  cost_in_us = std::chrono::duration_cast<std::chrono::microseconds>(tp_fetch_end - tp_feed_end);
  GEEVENT("[LlmPerf] Request [%lu] Fetch MergeKV ended, elapsed_us = %ld", request_id, cost_in_us.count());
  return ge::SUCCESS;
}

ge::Status KvCacheManager::BatchPullKv(const std::vector<LLMReq> &llm_reqs,
                                       uint64_t model_id,
                                       const int32_t timeout_in_ms,
                                       std::vector<ge::Status> &statuses) {
  ReleaseAllCaches(model_id); // 支持多kv cache前, 每次pull覆盖同一个cache
  statuses.clear();
  statuses.reserve(llm_reqs.size());
  GELOGI("Batch pull kv start, number of requests = %zu, model id = %lu.", llm_reqs.size(), model_id);
  int32_t fail_count = 0;
  for (const auto &req : llm_reqs) {
    const auto ret = PullKvWithCache(req, model_id, timeout_in_ms);
    statuses.emplace_back(ret);
    fail_count += (ret != ge::SUCCESS) ? 1U : 0U;
  }
  GE_CHK_BOOL_RET_STATUS(fail_count == 0,
                         ge::FAILED,
                         "Error occurred while pulling KV, failure/total = %d/%zu",
                         fail_count, llm_reqs.size());
  GELOGI("Batch pull kv ended successfully, number of requests = %zu, model id = %lu.", llm_reqs.size(), model_id);
  return ge::SUCCESS;
}

ge::Status KvCacheManager::PullKvWithCache(const LLMReq &req, uint64_t model_id, const int32_t timeout_in_ms) {
  std::lock_guard<std::mutex> lk(mu_);
  const auto request_id = req.GetReqId();
  const auto it = req_id_to_cache_ids_[model_id].find(request_id);
  GE_CHK_BOOL_RET_STATUS(it == req_id_to_cache_ids_[model_id].cend(),
                         ge::LLM_REPEAT_REQUEST,
                         "Request [%lu] already pulled KV, occupying cache [%d]",
                         request_id, it->second);
  GE_CHK_BOOL_RET_STATUS(!idle_cache_ids_[model_id].empty(),
                         ge::FAILED,
                         "Insufficient idle caches available, num_idle_caches = %zu, current requests = %s",
                         idle_cache_ids_[model_id].size(), ge::ToString(CurrentRequestIds()).c_str());
  const auto cache_id = idle_cache_ids_[model_id].back();
  GE_CHK_STATUS_RET(PullKv(req, timeout_in_ms, model_id), "Request [%lu] failed to pull KV", request_id);
  GEEVENT("Request [%lu] occupy KV cache id [%d]", request_id, cache_id);
  idle_cache_ids_[model_id].pop_back();
  req_id_to_cache_ids_[model_id][request_id] = cache_id;
  return ge::SUCCESS;
}

ge::Status KvCacheManager::BatchMergeKv(const std::vector<uint64_t> &req_ids,
                                        const std::vector<int32_t> &batch_ids,
                                        const std::vector<int32_t> &batch_indices,
                                        uint64_t model_id,
                                        std::vector<ge::Status> &statuses) {
  statuses.clear();
  statuses.reserve(req_ids.size());
  GELOGI("Batch merge kv start, number of requests = %zu, model id = %lu.", req_ids.size(), model_id);
  GE_CHK_BOOL_RET_STATUS(req_ids.size() == batch_indices.size(), ge::LLM_PARAM_INVALID,
                         "Number of req_ids (%zu) mismatches that of batch_indices (%zu)",
                         req_ids.size(), batch_indices.size());
  int32_t fail_count = 0;
  for (size_t i = 0U; i < req_ids.size(); ++i) {
    const auto ret = MergeKvWithCache(req_ids[i], batch_ids[i], batch_indices[i], model_id);
    statuses.emplace_back(ret);
    fail_count += (ret == ge::SUCCESS ? 0 : 1);
  }
  GE_CHK_BOOL_RET_STATUS(fail_count == 0, ge::FAILED, "Error occurred while merging KV, failure/total = %d/%zu",
                         fail_count, req_ids.size());
  GELOGI("Batch merge kv ended successfully, number of requests = %zu, model id = %lu.", req_ids.size(), model_id);
  return ge::SUCCESS;
}

ge::Status KvCacheManager::MergeKvWithCache(const uint64_t request_id,
                                            const int32_t batch_id,
                                            const int32_t batch_index,
                                            uint64_t model_id) {
  GE_CHK_BOOL_RET_STATUS((batch_id >= 0) && (batch_id < batch_nums_[model_id]),
                         ge::LLM_PARAM_INVALID,
                         "Request [%lu] check param failed, batch id (%d) out of range [0, %d)",
                         request_id, batch_id, batch_nums_[model_id]);
  GE_CHK_BOOL_RET_STATUS((batch_index >= 0) && (batch_index < batch_sizes_[model_id]),
                         ge::LLM_PARAM_INVALID,
                         "Request [%lu] check param failed, batch index (%d) out of range [0, %d)",
                         request_id, batch_index, batch_sizes_[model_id]);
  std::lock_guard<std::mutex> lk(mu_);
  const auto it = req_id_to_cache_ids_[model_id].find(request_id);
  GE_CHK_BOOL_RET_STATUS(it != req_id_to_cache_ids_[model_id].cend(),
                         ge::LLM_KV_CACHE_NOT_EXIST,
                         "Request [%lu] failed to merge KV, cache does not exist", request_id);
  GE_CHK_STATUS_RET_NOLOG(MergeKv(request_id, batch_id, batch_index, model_id));
  const auto cache_id = it->second;
  req_id_to_cache_ids_[model_id].erase(it);
  idle_cache_ids_[model_id].emplace_back(cache_id);
  GEEVENT("KV cache [%d] was freed", cache_id);

  std::lock_guard<std::mutex> lock(mu_req_id_by_batch_idx_);
  req_id_by_batch_idx_[model_id][batch_id][batch_index] = request_id;
  return ge::SUCCESS;
}

void KvCacheManager::ReleaseAllCaches(uint64_t model_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto &req_id_and_cache_id_one_model = req_id_to_cache_ids_[model_id];
  for (const auto &req_id_and_cache_id : req_id_and_cache_id_one_model) {
    GEEVENT("Request [%lu] kv cache (%d) freed before merging", req_id_and_cache_id.first,
            req_id_and_cache_id.second);
    (void)idle_cache_ids_[model_id].emplace_back(req_id_and_cache_id.second);
  }
  req_id_and_cache_id_one_model.clear();
}

std::vector<uint64_t> KvCacheManager::CurrentRequestIds() const {  // guarded by mu_ in PullKvWithCache
  std::vector<uint64_t> request_ids;
  for (auto &req_id_and_cache_id_one_model : req_id_to_cache_ids_) {
    for (const auto req_id_and_cache_id : req_id_and_cache_id_one_model) {
      request_ids.emplace_back(req_id_and_cache_id.first);
    }
  }
  return request_ids;
}

ge::Status KvCacheManager::CheckRequests(const std::vector<uint64_t> &req_ids, const int32_t batch_id,
                                         uint64_t model_id) {
  std::lock_guard<std::mutex> lk(mu_req_id_by_batch_idx_);
  GE_CHK_BOOL_RET_STATUS(req_ids.size() == static_cast<size_t>(batch_sizes_[model_id]),
                         ge::LLM_PARAM_INVALID,
                         "Number of request ids (%zu) mismatches batch size (%zu)",
                         req_ids.size(), req_id_by_batch_idx_[model_id].size());
  const auto &cur_model_req_id_by_batch_idx = req_id_by_batch_idx_[model_id];
  for (size_t batch_idx = 0U; batch_idx < req_ids.size(); ++batch_idx) {
    const auto req_id = req_ids[batch_idx];
    GE_CHK_BOOL_RET_STATUS((req_id == UINT64_MAX) || (req_id == cur_model_req_id_by_batch_idx[batch_id][batch_idx]),
                           ge::LLM_PARAM_INVALID,
                           "Request [%lu] not in batch [%d:%zu], batch already occupied by Request [%lu], "
                           "req_ids = %s, batch_state = %s",
                           req_id, batch_id, batch_idx, cur_model_req_id_by_batch_idx[batch_id][batch_idx],
                           ge::ToString(req_ids).c_str(), BatchStateToString().c_str());
  }
  return ge::SUCCESS;
}

ge::Status KvCacheManager::CheckAndGetBatchId(const vector<uint64_t> &req_ids, int32_t &batch_id, uint64_t model_id) {
  // find first valid req_id and corresponding batch index
  const auto it = std::find_if(req_ids.cbegin(), req_ids.cend(), [](const uint64_t req_id) -> bool {
    return req_id != UINT64_MAX;
  });
  GE_CHK_BOOL_RET_STATUS(it != req_ids.cend(), ge::LLM_PARAM_INVALID, "All requests are invalid");
  const auto req_id = *it;
  const auto batch_idx = static_cast<size_t>(it - req_ids.cbegin());

  for (int32_t i = 0; i < batch_nums_[model_id]; ++i) {
    if (req_id_by_batch_idx_[model_id][static_cast<size_t>(i)][batch_idx] == req_id) {
      batch_id = i;
      GELOGD("Got batch id = %d by first valid request [%lu]", batch_id, req_id);
      return ge::SUCCESS;
    }
  }
  GELOGE(ge::LLM_PARAM_INVALID, "Request [%lu] not in any batch", req_id);
  return ge::LLM_PARAM_INVALID;
}

std::string KvCacheManager::BatchStateToString() const {
  std::vector<std::string> batch_states;
  for (const auto &batch_state : req_id_by_batch_idx_) {
    batch_states.emplace_back(ToString(batch_state));
  }
  return ge::StringUtils::Join(batch_states.cbegin(), batch_states.cend(), ";");
}
}  // namespace llm
