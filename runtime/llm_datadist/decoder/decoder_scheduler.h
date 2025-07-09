/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_DECODER_DECODER_SCHEDULER_H_
#define AIR_RUNTIME_LLM_ENGINE_DECODER_DECODER_SCHEDULER_H_

#include <condition_variable>
#include <thread>
#include "common/blocking_queue.h"
#include "common/llm_inner_types.h"
#include "common/llm_utils.h"
#include "dflow/inc/data_flow/data_flow_operators.h"
#include "common/llm_blocking_queue.h"
#include "decoder/batch_manager.h"
#include "decoder/decoder_model_executor.h"
#include "decoder/kv_cache_manager.h"
#include "common/llm_req_queue.h"

namespace llm {

struct DecoderPagedAttentionInputsData {
  void Init(size_t size, int64_t max_block_num) {
    batch_size = size;
    max_block_num_per_seq = static_cast<size_t>(max_block_num);
    indices.resize(batch_size, Slot());
    actual_seq_len.resize(batch_size, 0);
    block_table.resize(batch_size * max_block_num_per_seq, -1);
    GELOGI("batch_size:%zu, max_block_num_per_seq:%zu", batch_size, max_block_num);
  }
  ge::Status InitBatchData(size_t batch_index) {
    indices[batch_index] = Slot();
    actual_seq_len[batch_index] = 0L;
    GE_ASSERT_TRUE(batch_index * max_block_num_per_seq + max_block_num_per_seq <= block_table.size(),
                   "batch_index:%zu * max_block_num_per_seq:%zu + max_block_num_per_seq bigger than block_table:%zu",
                   batch_index, max_block_num_per_seq, block_table.size());
    std::for_each(block_table.begin() + batch_index * max_block_num_per_seq,
                  block_table.begin() + batch_index * max_block_num_per_seq + max_block_num_per_seq,
                  [](int32_t &ele) { ele = -1; });
    GELOGI("Init batch_index:%zu", batch_index);
    return ge::SUCCESS;
  }
  void UpdateBlockTable(const size_t batch_index, const BlockTable &table) {
    const size_t original_offset = batch_index * max_block_num_per_seq;
    size_t index = 0UL;
    for (const auto &token_block : table) {
      block_table[original_offset + index] = token_block->block_index;
      index++;
    }
  }
  std::string GetInfo() {
    std::stringstream ss;
    ss << "batch_size:" << batch_size << ", indices: (" << indices.size() << ") ";
    for (const auto &item : indices) {
      ss << item.x_ << "," << item.y_ << ",";
    }
    ss << ", actual_seq_len: (" << actual_seq_len.size() << ") "
       << ge::StringUtils::Join(actual_seq_len.begin(), actual_seq_len.end(), ",") << ", block_table: ("
       << block_table.size() << ") " << ge::StringUtils::Join(block_table.begin(), block_table.end(), ",");
    return ss.str();
  }
  size_t batch_size{0};
  size_t max_block_num_per_seq{0};
  std::vector<Slot> indices{}; // size: batch_size
  std::vector<int64_t> actual_seq_len{}; // size: batch_size
  std::vector<int32_t> block_table{}; // size: batch_size * max_block_num_per_seq
};

class DecoderScheduler {
 public:
  ge::Status Initialize(const ModelDesc &model_desc, std::shared_ptr<PagedAttentionOptions> &paged_attention_options,
                        std::shared_ptr<BlockSpaceManager> &block_space_manager);
  void Finalize();
  ge::Status DispatchRequest(DecoderRequest request);
  ge::Status CompleteRequest(const uint64_t request_id);
  size_t GetPrepareQueueSize() const {
    return prepare_q_.Size();
  }

  ge::Status InitPagedAttentionInput();

  ge::Status UpdatePagedAttentionInputTensor(std::vector<DecoderRequest> &requests);

 private:
  void InferenceThread();
  void PipelineInferenceThread();
  void SyncKvThread();
  void TimeoutRequestEvictThread();

  ge::Status SyncKv(DecoderRequest &request);
  ge::Status MergeKv(DecoderRequest &request, const int32_t batch_id, const int32_t batch_index);
  bool WaitIdleBatchIndex(int32_t &batch_id, int32_t &batch_index, const int32_t timeout_in_ms);

  bool CollectCurrentBatch(std::unique_lock<std::mutex> &lock,
                           std::vector<DecoderRequest> &batched_requests);
  bool CollectCurrentBatch(std::unique_lock<std::mutex> &lock,
                           BatchManager &batch_state,
                           std::vector<DecoderRequest> &batched_requests);
  ge::Status ExecuteModel(const std::vector<DecoderRequest> &requests,
                          std::vector<ge::Tensor> &outputs,
                          std::map<int32_t, std::vector<ge::Tensor>> &batch_index_to_output_tensors);
  static ge::Status GetOutputTensors(const std::vector<ge::Tensor> &outputs,
                                     const int32_t batch_index,
                                     const std::map<int32_t, std::vector<ge::Tensor>> &batch_index_to_output_tensors,
                                     std::vector<ge::Tensor> &single_batch_outputs);
  ge::Status CallbackOutputs(const std::vector<DecoderRequest> &requests,
                             const ge::Status status,
                             const std::vector<ge::Tensor> &outputs,
                             std::map<int32_t, std::vector<ge::Tensor>> &batch_index_to_output_tensors);

  ge::Status ApendSlotForReq(const LLMReq &req, std::vector<DecoderRequest> &requests);

  static ge::Status CallbackIfError(const std::vector<DecoderRequest> &requests, const ge::Status status);
  static ge::Status CallbackIfError(const DecoderRequest &requests, const ge::Status status);
  static void CallbackOnError(const std::vector<DecoderRequest> &requests, const ge::Status status);
  static int32_t GetLeftTimeInMs(const DecoderRequest &decoder_request);

  bool WaitForAnyRequest();
  bool HasAnyRequest() const;
  bool HasAnyIdleBatch() const;
  ge::Status ExecuteModelAsync(const BatchManager &batch_state,
                               const int32_t batch_id,
                               std::vector<DecoderRequest> &requests,
                               std::unique_lock<std::mutex> &&lk);

  bool IsDynamicBatch() const {
    return batch_size_ == -1L;
  }

  std::mutex mu_;
  std::vector<std::mutex> merge_kv_mu_per_batch_;
  std::condition_variable cv_;
  std::atomic_bool running_{true};

  std::vector<BatchManager> batch_states_;
  KvCacheManager kv_cache_manager_;
  DecoderModelExecutor model_executor_;

  LlmReqQueue prepare_q_;
  DecoderWaitTimeInfo wait_time_info_;

  std::thread pull_kv_thread_;
  std::thread inference_thread_;
  std::thread callback_thread_;
  std::thread timeout_request_evict_thread_;

  std::map<uint64_t, std::pair<int32_t, int32_t>> req_id_to_step_id_and_batch_id_;
  std::condition_variable batch_full_cv_;

  DecoderPagedAttentionInputsData paged_attention_inputs_data_;
  std::vector<ge::Tensor> paged_attention_inputs_{};
  int32_t batch_size_;
  int64_t max_block_num_per_seq_{0};
  std::shared_ptr<PagedAttentionOptions> paged_attention_options_;
  std::shared_ptr<BlockSpaceManager> block_space_manager_;
  uint32_t inference_input_num_ = 0U;
};
}  // namespace llm

#endif  // AIR_RUNTIME_LLM_ENGINE_DECODER_DECODER_SCHEDULER_H_
