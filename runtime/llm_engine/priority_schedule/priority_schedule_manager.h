/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_PRIORITY_SCHEDULE_PRIORITY_SCHEDULE_MANAGER_H
#define AIR_RUNTIME_LLM_ENGINE_PRIORITY_SCHEDULE_PRIORITY_SCHEDULE_MANAGER_H

#include <thread>
#include <mutex>
#include <array>
#include "common/block_space_manager.h"
#include "common/llm_blocking_queue.h"
#include "common/llm_utils.h"
#include "graph/compute_graph.h"

namespace llm {
constexpr size_t kSlotsCoordSize = 2U;
struct CacheInfo {
  enum class CacheStatus : uint32_t { kIdle = 0, kOccupied };
  struct BatchInfo {
    CacheStatus cache_status;
    std::chrono::steady_clock::time_point enqueue_time;
  };

  void Init(size_t capacity) {
    std::lock_guard<std::mutex> lock_guard(mutex_);
    batch_index_to_req_.resize(capacity, {{CacheStatus::kIdle, std::chrono::steady_clock::now()}, LLMReq()});
    idle_size_ = capacity;
  }

  bool IsIdle() {
    std::lock_guard<std::mutex> lock_guard(mutex_);
    return (idle_size_ > 0);
  }

  std::pair<bool, size_t> Insert(const RunArgs &run_arg) {
    std::lock_guard<std::mutex> lock_guard(mutex_);
    if (idle_size_ == 0UL) {
      GELOGW("[CacheInfo][Insert] Insert failed, as Cash has no idle index with capacity:%zu",
             batch_index_to_req_.size());
      return {false, SIZE_MAX};
    }

    for (size_t i = 0; i < batch_index_to_req_.size(); ++i) {
      if (batch_index_to_req_[i].first.cache_status == CacheStatus::kIdle) {
        batch_index_to_req_[i] = {{CacheStatus::kOccupied, run_arg.enqueue_time}, run_arg.req};
        idle_size_--;
        return {true, i};
      }
    }
    return {false, SIZE_MAX};
  }

  std::pair<bool, size_t> Erase(const LLMReq &req) {
    std::lock_guard<std::mutex> lock_guard(mutex_);
    auto it = std::find_if(batch_index_to_req_.begin(), batch_index_to_req_.end(),
                           [req](const std::pair<BatchInfo, LLMReq> &cache) -> bool { return (cache.second == req); });
    if (it == batch_index_to_req_.cend()) {
      GELOGW("Can not find req id:%lu in cache info", req.GetReqId());
      return {false, SIZE_MAX};
    }
    it->first = {CacheStatus::kIdle, std::chrono::steady_clock::now()};
    it->second = LLMReq();
    idle_size_++;
    return {true, it - batch_index_to_req_.cbegin()};
  }

  const LLMReq &GetLastEnqueueReq() {
    std::lock_guard<std::mutex> lock_guard(mutex_);
    const auto &last_ele = *std::max_element(
        batch_index_to_req_.cbegin(), batch_index_to_req_.cend(),
        [](const std::pair<BatchInfo, LLMReq> &req_0, const std::pair<BatchInfo, LLMReq> &req_1) -> bool {
          return (req_0.first.enqueue_time.time_since_epoch() < req_1.first.enqueue_time.time_since_epoch());
        });
    return last_ele.second;
  }

  size_t GetBatchSize() {
    std::lock_guard<std::mutex> lock_guard(mutex_);
    return batch_index_to_req_.size();
  }

  std::vector<std::pair<BatchInfo, LLMReq>> batch_index_to_req_;
  size_t idle_size_;
  std::mutex mutex_;
};

enum class RoleType : uint32_t { PROMPT = 0, DECODER, ROLE_TYPE_END };

class PriorityScheduleManager {
 public:
  PriorityScheduleManager();
  ~PriorityScheduleManager() {
    Finalize();
  };
  ge::Status Initialize(const std::map<ge::AscendString, ge::AscendString> &options);
  ge::Status Finalize();
  ge::Status RunPriorityScheduleAsync(const RoleType role_type, const LLMReq &req,
                                      const std::vector<ge::Tensor> &inputs, ge::RunAsyncCallback callback);
  ge::Status RunPrioritySchedule(const RoleType role_type, const LLMReq &req, const std::vector<ge::Tensor> &inputs,
                                 std::vector<ge::Tensor> &outputs);
  ge::Status LLMReqComplete(const LLMReq &req);
  size_t GetNumFreeBlock();

 private:
  void InitThread();
  void LlmPriorityScheduleInputThread();
  void ExecutePrompt(const size_t prompt_index);
  ge::Status DoExecutePrompt(const RunArgs &run_args, const size_t prompt_index);
  ge::Status ExecuteDecoder(const size_t decoder_index,
                            std::map<size_t, std::pair<RunArgs, ge::Status>> &active_batch_index_callback);
  ge::Status AssembleDecoderInputs(std::map<size_t, std::pair<RunArgs, ge::Status>> &active_batch_index_callback,
                                   std::vector<int32_t> &batch_occupied_info);
  ge::Status OutputDecoderResult(const std::map<size_t, std::pair<RunArgs, ge::Status>> &active_batch_index_callback,
                                 std::vector<ge::Tensor> &outputs);
  void StopQueue();
  void ReturnPriorityScheduleError(const RunArgs &args, const ge::Status &ret, const std::string &log);
  ge::Status InitShapesAndDtypes(const std::map<ge::AscendString, ge::AscendString> &options);
  ge::Status InitPromptAndDecoderInterleavedStep(const std::map<ge::AscendString, ge::AscendString> &options);
  ge::Status InitOptions(const std::map<ge::AscendString, ge::AscendString> &options);
  ge::Status InitGraphs(const std::map<ge::AscendString, ge::AscendString> &options);
  ge::Status InitBatch(const std::map<ge::AscendString, ge::AscendString> &options);
  ge::Status InitBatchInputTensors();
  ge::Status InitDistributedRefDataTensors(
      const std::map<std::string, std::map<int32_t, ge::Shape>> &refdata_device_to_dim_slices);
  ge::Status InitDeviceIdToRefDataTensors(int32_t device_id, ge::Shape shape, ge::DataType dt);
  ge::Status BuildGraphAndInitRefDataTensor();
  ge::Status FrontShardInitRefDataTensor();
  ge::Status CheckOptions() const;
  ge::Status ConstructPromptInputs(const RunArgs &run_args, const int64_t &batch_index);
  ge::Status ConstructDecoderInputs(
      const std::map<size_t, std::pair<RunArgs, ge::Status>> &active_batch_index_callback);
  ge::Status AppendSlotForReq(const LLMReq &req,
                              std::map<size_t, std::pair<RunArgs, ge::Status>> &active_batch_index_callback);
  ge::Status ConstructNonUserInputTensorDesc();
  bool DecoderInputsCheck(size_t batch_index, RunArgs &run_args);
  bool PopFreedReq(const LLMReq &req);
  bool IsDynamicBatch() const {
    return batch_size_ == -1L;
  }
  ge::Status ConstructDecoderNonUserInputsPageAttention(
      const std::map<size_t, std::pair<RunArgs, ge::Status>> &active_batch_index_callback);
  ge::Status BuildPromptGraphAndInitRefTensor();
  ge::Status BuildDecoderGraphAndInitRefTensor();

  std::array<std::vector<std::vector<int64_t>>, static_cast<size_t>(RoleType::ROLE_TYPE_END)> input_shapes_;
  std::array<std::vector<ge::DataType>, static_cast<size_t>(RoleType::ROLE_TYPE_END)> input_dtypes_{};
  std::vector<std::vector<int64_t>> kv_shapes_{};
  std::vector<ge::DataType> kv_dtypes_{};
  std::vector<int64_t> inputs_batch_dim_index_{};
  std::vector<int64_t> inputs_batch_padding_{};
  int64_t batch_size_{0UL};
  std::vector<ge::Tensor> batch_input_tensors_{};
  std::vector<ge::Tensor> refdata_tensors_{};
  std::map<int32_t, std::vector<ge::Tensor>> device_id_to_refdata_tensors_{};
  std::thread priority_schedule_thread_;
  std::atomic_bool thread_run_flag_{false};
  std::atomic_bool is_finalized_{false};
  std::array<DecoderRequestQueue, static_cast<size_t>(RoleType::ROLE_TYPE_END)> role_type_to_thread_args_q_;
  size_t prompt_m_{0};
  size_t decoder_n_{0};
  std::map<LLMReq, RequestState> prompt_request_to_states_;
  std::mutex prompt_request_mtx_;
  CacheInfo cache_info_;
  DecoderWaitTimeInfo wait_time_info_;
  bool is_prompt_already_warmup_{false};
  std::map<int32_t, std::vector<ge::Tensor>> prompt_device_to_inputs_{};
  std::map<int32_t, std::vector<ge::Tensor>> decoder_device_to_inputs_{};
  std::vector<int32_t> input_node_deployment_{};
  bool front_end_sharding_{false};
  bool is_dynamic_model_{false};
  PagedAttentionOptions paged_attention_options_;
  BlockSpaceManager block_space_manager_;
  int64_t max_block_num_per_seq_{0};
  std::vector<int64_t> batch_index_data_{0, 0};
  std::vector<ge::Tensor> prompt_non_user_inputs_{};
  std::vector<ge::Tensor> decoder_user_inputs_{};
  std::vector<ge::Tensor> decoder_non_user_inputs_{};

  struct DecoderNonUserInputsData {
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
      size_t i = 0UL;
      for (const auto &iter : table) {
        block_table[batch_index * max_block_num_per_seq + i] = iter->block_index;
        ++i;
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
    std::vector<Slot> indices{};
    std::vector<int64_t> actual_seq_len{};
    std::vector<int32_t> block_table{};
  };
  DecoderNonUserInputsData decoder_non_user_inputs_data_;

  std::mutex free_req_mtx_;
  std::vector<LLMReq> freed_reqs_;
};
}  // namespace llm

#endif  // AIR_RUNTIME_LLM_ENGINE_PRIORITY_SCHEDULE_PRIORITY_SCHEDULE_MANAGER_H
