/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_DECODER_KV_CACHE_MANAGER_H_
#define AIR_RUNTIME_LLM_ENGINE_DECODER_KV_CACHE_MANAGER_H_

#include "common/blocking_queue.h"
#include "common/llm_inner_types.h"
#include "common/llm_utils.h"
#include "dflow/inc/data_flow/data_flow_operators.h"
#include "common/llm_blocking_queue.h"
#include "decoder/batch_manager.h"
#include "decoder/decoder_model_executor.h"
#include "common/llm_req_queue.h"
#include "common/block_space_manager.h"

namespace llm {
class KvCacheManager {
 public:
  void Initialize(const ModelDesc &model_desc,
                  std::shared_ptr<PagedAttentionOptions> &paged_attention_options,
                  std::shared_ptr<BlockSpaceManager> &block_space_manager);
  void Initialize(const std::vector<ModelDesc> &model_desces,
                  std::vector<std::shared_ptr<PagedAttentionOptions>> &paged_attention_options,
                  std::vector<std::shared_ptr<BlockSpaceManager>> &block_space_manager);
  ge::Status PullKv(const LLMReq &llm_req, const int32_t timeout_in_ms, uint64_t model_id = 0UL);
  ge::Status MergeKv(const uint64_t request_id, const int32_t batch_id, const int32_t batch_index,
                     uint64_t model_id = 0UL);

  ge::Status BatchPullKv(const std::vector<LLMReq> &llm_reqs,
                         uint64_t model_id,
                         const int32_t timeout_in_ms,
                         std::vector<ge::Status> &statuses);
  ge::Status BatchMergeKv(const std::vector<uint64_t> &req_ids,
                          const std::vector<int32_t> &batch_ids,
                          const std::vector<int32_t> &batch_indices,
                          uint64_t model_id,
                          std::vector<ge::Status> &statuses);
  ge::Status CheckRequests(const std::vector<uint64_t> &req_ids, const int32_t batch_id, uint64_t model_id);
  ge::Status CheckAndGetBatchId(const std::vector<uint64_t> &req_ids, int32_t &batch_id, uint64_t model_id);
 private:
  void ReleaseAllCaches(uint64_t model_id);
  std::vector<uint64_t> CurrentRequestIds() const;
  ge::Status PullKvWithCache(const LLMReq &req, uint64_t model_id, const int32_t timeout_in_ms);
  ge::Status MergeKvWithCache(const uint64_t request_id, const int32_t batch_id, const int32_t batch_index,
                              uint64_t model_id);
  std::string BatchStateToString() const;

  ge::Status AllocateBlock(const LLMReq &llm_req, uint64_t model_id);
  void FillPullKvReqInfo(const LLMReq &llm_req, const int32_t timeout_in_ms, const uint64_t model_id,
                         PullKvReqInfo *sync_req_info);

  int32_t timeout_in_sec_ = 0;
  std::vector<int32_t> batch_sizes_;
  std::vector<int32_t> batch_nums_;
  std::unordered_map<uint64_t, uint32_t> cluster_id_to_flow_send_index_;
  std::vector<uint32_t> batch_indices_;
  std::vector<uint32_t> merge_kv_out_indices_;
  std::vector<uint32_t> pull_kv_out_indices_;

  ge::TensorDesc pull_kv_tensor_desc_;
  std::vector<ge::Tensor> pull_kv_inputs_;
  std::vector<uint32_t> pull_kv_indices_{0};

  std::vector<ge::Tensor> merge_kv_inputs_;
  std::vector<uint32_t> merge_kv_indices_{0};

  std::mutex mu_;
  std::mutex mu_req_id_by_batch_idx_;
  std::vector<std::vector<int32_t>> idle_cache_ids_;
  std::vector<std::map<uint64_t, int32_t>> req_id_to_cache_ids_;
  std::vector<std::vector<std::vector<uint64_t>>> req_id_by_batch_idx_;

  std::vector<std::shared_ptr<PagedAttentionOptions>> all_paged_attention_options_;
  std::vector<std::shared_ptr<BlockSpaceManager>> all_block_space_managers_;
};
}  // namespace llm


#endif  // AIR_RUNTIME_LLM_ENGINE_DECODER_KV_CACHE_MANAGER_H_
