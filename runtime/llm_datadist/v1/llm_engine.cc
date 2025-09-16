/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "llm_datadist/llm_engine.h"
#include <map>
#include <vector>
#include "ge/ge_api.h"
#include "ge/ge_api_types.h"
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "common/llm_inner_types.h"
#include "common/llm_ge_api.h"
#include "common/llm_common.h"
#include "common/llm_engine_impl.h"
#include "common/plugin/ge_make_unique_util.h"
#include "prompt/prompt_manager.h"
#include "priority_schedule/priority_schedule_manager.h"
#include "decoder/decoder_manager.h"
namespace llm {
namespace {
const std::map<std::string, llm::RunMode> run_mode_map = {{"PrioritySchedule", RunMode::kPrioritySchedule},
                                                          {"SeparateSchedule", RunMode::kSeparateSchedule}};
constexpr size_t kMaxModelSize = 2UL;
}  // namespace

LLMEngine::LlmEngineImpl::LlmEngineImpl(const uint64_t cluster_id) : cluster_id_(cluster_id) {}

LLMEngine::LlmEngineImpl::~LlmEngineImpl() {
  if (is_finalized_.load()) {
    return;
  }
  (void)LLMEngineFinalize();
  is_finalized_.store(true);
}

ge::Status LLMEngine::LlmEngineImpl::LLMEngineInitializeV2(
    const std::map<ge::AscendString, vector<ge::ModelBufferData>> &model_type_to_buffer_datas,
    const std::map<ge::AscendString, ge::AscendString> &options) {
  GELOGI("cluster:%lu, model_buffer_datas size:%zu.", cluster_id_, model_type_to_buffer_datas.size());
  if (!is_initialized_.exchange(true)) {
    run_mode_ = RunMode::kSeparateSchedule;  // default mode : SeparateSchedule
    auto iter = options.find(LLM_OPTION_RUN_MODE);
    if (iter != options.cend()) {
      const auto &run_mode_iter = run_mode_map.find(iter->second.GetString());
      GE_ASSERT_TRUE(run_mode_iter != run_mode_map.cend(), "[LLMEngine]Runmode is invalid.");
      run_mode_ = run_mode_iter->second;
    }
    if (run_mode_ == RunMode::kPrioritySchedule) {
      return InitializePrioritySchedule(options);
    }

    if (model_defines_.empty()) {
      model_defines_.emplace_back(model_type_to_buffer_datas);
      model_options_.emplace_back(options);
    } else if (!model_type_to_buffer_datas.empty()) {
      GELOGE(ge::LLM_PARAM_INVALID, "AddLLMModel is already called, can not add model by initilize again.");
      return ge::LLM_PARAM_INVALID;
    }
    iter = options.find(LLM_OPTION_ROLE);
    GE_ASSERT_TRUE(iter != options.end(), "[LLMEngine] not find %s.", LLM_OPTION_ROLE);
    role_ = iter->second.GetString();
    GELOGI("LLMEngine role: %s.", role_.c_str());
    GE_ASSERT_TRUE((role_ == kDecoder) || (role_ == kPrompt), "role should be Prompt or Decoder!");

    GE_CHK_STATUS_RET(GeApi::GetInstance().Initialize(options));
    ge::Status ret = ge::SUCCESS;
    for (auto &model_option : model_options_) {
      model_option.insert(options.begin(), options.end());
    }
    if (role_ == kPrompt) {
      prompt_manager_ = ge::MakeShared<PromptManager>(cluster_id_);
      GE_CHECK_NOTNULL(prompt_manager_);
      ret = prompt_manager_->Initialize(model_defines_, model_options_, options);
    } else if (role_ == kDecoder) {
      decoder_manager_ = ge::MakeShared<DecoderManager>(cluster_id_);
      GE_CHECK_NOTNULL(decoder_manager_);
      ret = decoder_manager_->Initialize(model_defines_, model_options_, options);
    }
    if (ret != ge::SUCCESS) {
      GE_CHK_STATUS_RET(GeApi::GetInstance().Finalize(), "[LLMEngine] cluster:%lu GEFinalize failed", cluster_id_);
      GELOGE(ret, "[Manager] initialize failed.");
      return ret;
    }
  }
  GELOGI("[LLMEngine] role:[%s] cluster:[%lu] llm engine init success", role_.c_str(), cluster_id_);
  return ge::SUCCESS;
}

ge::Status LLMEngine::LlmEngineImpl::LLMEngineFinalize() {
  if (!is_initialized_.load()) {
    GELOGW("[LLMEngine] cluster:%lu llm engine is not initialized", cluster_id_);
    return ge::SUCCESS;
  }
  ge::Status ret = ge::SUCCESS;
  if (run_mode_ == RunMode::kPrioritySchedule) {
    GE_CHECK_NOTNULL(priority_schedule_manager_);
    ret = priority_schedule_manager_->Finalize();
  } else {
    if (role_ == kPrompt) {
      GE_CHECK_NOTNULL(prompt_manager_);
      ret = prompt_manager_->Finalize();
    } else {
      GE_CHECK_NOTNULL(decoder_manager_);
      ret = decoder_manager_->Finalize();
    }
  }
  GE_CHK_STATUS_RET(ret, "[LLMEngine] cluster:%lu finalize failed", cluster_id_);
  GE_CHK_STATUS_RET(GeApi::GetInstance().Finalize(), "[LLMEngine] cluster:%lu GEFinalize failed", cluster_id_);
  is_initialized_.store(false);
  GELOGI("LLMEngineFinalize Finalize end.");
  return ge::SUCCESS;
}

ge::Status LLMEngine::LlmEngineImpl::RunPromptAsync(const LLMReq &req, const std::vector<ge::Tensor> &inputs,
                                                    ge::RunAsyncCallback callback, uint64_t model_id) {
  GELOGI(
      "Begin to async run prompt, req_id:%lu, prefix_id:%lu, prompt_cluster_id:%lu, decoder_cluster_id:%lu, "
      "inputs tensor size:%zu.",
      req.GetReqId(), req.GetPrefixId(), req.GetPromptClusterId(), req.GetDecoderClusterId(), inputs.size());
  if (!is_initialized_.load()) {
    GELOGE(ge::FAILED, "Llm engine is not initialized, cluster_id:%lu.", cluster_id_);
    return ge::FAILED;
  }
  if (run_mode_ == RunMode::kPrioritySchedule) {
    return priority_schedule_manager_->RunPriorityScheduleAsync(RoleType::PROMPT, req, inputs, callback);
  }

  if (role_ != kPrompt) {
    GELOGE(ge::FAILED, "Role is invalid, current cluster role:%s, cluster_id:%lu.", role_.c_str(), cluster_id_);
    return ge::FAILED;
  }
  GE_CHK_STATUS_RET(CheckValidityOfRequest(req, cluster_id_, role_, model_id), "[LLMEngine] req is invalid");
  GELOGI("[LLMEngine] run prompt async begin, req_id: %lu, input_size:%ld", req.GetReqId(), inputs.size());
  GE_CHK_STATUS_RET(prompt_manager_->RunPromptAsync(req, inputs, callback, model_id),
                    "[LLMEngine] req id:%llu run prompt async failed in cluster:%lu", req.GetReqId(), cluster_id_);
  GELOGI("Success to async run prompt, req_id:%lu, prefix_id:%lu, prompt_cluster_id:%lu, decoder_cluster_id:%lu",
         req.GetReqId(), req.GetPrefixId(), req.GetPromptClusterId(), req.GetDecoderClusterId());
  return ge::SUCCESS;
}

ge::Status LLMEngine::LlmEngineImpl::RunPrompt(const LLMReq &req, const std::vector<ge::Tensor> &inputs,
                                               std::vector<ge::Tensor> &output, uint64_t model_id) {
  GELOGI(
      "Begin to run prompt, req_id:%lu, prefix_id:%lu, prompt_cluster_id:%lu, decoder_cluster_id:%lu, "
      "inputs tensor size:%zu.",
      req.GetReqId(), req.GetPrefixId(), req.GetPromptClusterId(), req.GetDecoderClusterId(), inputs.size());
  if (!is_initialized_.load()) {
    GELOGE(ge::FAILED, "Llm engine is not initialized, cluster_id:%lu.", cluster_id_);
    return ge::FAILED;
  }
  if (run_mode_ == RunMode::kPrioritySchedule) {
    return priority_schedule_manager_->RunPrioritySchedule(RoleType::PROMPT, req, inputs, output);
  }

  if (role_ != kPrompt) {
    GELOGE(ge::FAILED, "Role is invalid, current cluster role:%s, cluster_id:%lu.", role_.c_str(), cluster_id_);
    return ge::FAILED;
  }
  GE_CHK_STATUS_RET(CheckValidityOfRequest(req, cluster_id_, role_, model_id), "[LLMEngine] req is invalid");
  GE_CHK_STATUS_RET(prompt_manager_->RunPrompt(req, inputs, output, model_id),
                    "Fail to run prompt, req_id:%lu, prefix_id:%lu, cluster_id:%lu.", req.GetReqId(), req.GetPrefixId(),
                    cluster_id_);
  GELOGI("Success to run prompt, req_id:%lu, prefix_id:%lu, prompt_cluster_id:%lu, decoder_cluster_id:%lu.",
         req.GetReqId(), req.GetPrefixId(), req.GetPromptClusterId(), req.GetDecoderClusterId());
  return ge::SUCCESS;
}

ge::Status LLMEngine::LlmEngineImpl::RunPrompt(const std::vector<LLMReq> &reqs, const std::vector<ge::Tensor> &inputs,
                                               std::vector<ge::Tensor> &output, uint64_t model_id) {
  GELOGI("Begin to run prompt, model_id = %lu", model_id);
  GE_CHK_BOOL_RET_STATUS(is_initialized_.load(), ge::FAILED, "Llm engine is not initialized, cluster_id:%lu.",
                         cluster_id_);
  GE_CHK_BOOL_RET_STATUS(role_ == kPrompt, ge::FAILED, "Role is invalid, current cluster role:%s, cluster_id:%lu.",
                         role_.c_str(), cluster_id_);
  GE_CHK_STATUS_RET(CheckValidityOfRequest(reqs, cluster_id_, role_, model_id), "[LLMEngine] req is invalid");
  GE_CHK_STATUS_RET(prompt_manager_->RunPrompt(reqs, inputs, output, model_id), "Fail to run prompt");
  GELOGI("Success to run prompt");
  return ge::SUCCESS;
}

ge::Status LLMEngine::LlmEngineImpl::RunDecoderAsync(const LLMReq &req, const std::vector<ge::Tensor> &inputs,
                                                     ge::RunAsyncCallback callback) {
  GELOGI("req_id:%lu, prompt_cluster_id:%lu, decoder_cluster_id:%lu, inputs tensor size:%zu.", req.GetReqId(),
         req.GetPromptClusterId(), req.GetDecoderClusterId(), inputs.size());
  if (!is_initialized_.load()) {
    GELOGE(ge::FAILED, "[LLMEngine] cluster:%lu llm engine is not initialized", cluster_id_);
    return ge::FAILED;
  }
  if (run_mode_ == RunMode::kPrioritySchedule) {
    return priority_schedule_manager_->RunPriorityScheduleAsync(RoleType::DECODER, req, inputs, callback);
  }

  if (role_ != kDecoder) {
    GELOGE(ge::FAILED, "[LLMEngine] role is %s, not match RunDecoderAsync", role_.c_str());
    return ge::FAILED;
  }

  GE_CHK_STATUS_RET(CheckValidityOfRequest(req, cluster_id_, role_), "[LLMEngine] req is invalid");
  GELOGI("[LLMEngine] run decoder async begin, req_id: %lu, input_size:%ld", req.GetReqId(), inputs.size());
  GE_CHK_STATUS_RET(decoder_manager_->RunDecoderAsync(req, inputs, callback),
                    "[LLMEngine] req id:%lu run decoder async failed in cluster:%lu", req.GetReqId(), cluster_id_);

  GELOGI("[LLMEngine] req_id:%lu run decoder async success in cluster:%lu", req.GetReqId(), cluster_id_);
  return ge::SUCCESS;
}

ge::Status LLMEngine::LlmEngineImpl::RunDecoder(const LLMReq &req, const std::vector<ge::Tensor> &inputs,
                                                std::vector<ge::Tensor> &output) {
  GELOGI("[LLMEngine] run decoder, req_id:%lu, prompt_cluster_id:%lu, decoder_cluster_id:%lu, inputs tensor size:%zu.",
         req.GetReqId(), req.GetPromptClusterId(), req.GetDecoderClusterId(), inputs.size());
  if (!is_initialized_.load()) {
    GELOGE(ge::FAILED, "[LLMEngine] cluster:%lu llm engine is not initialized", cluster_id_);
    return ge::FAILED;
  }
  if (run_mode_ == RunMode::kPrioritySchedule) {
    return priority_schedule_manager_->RunPrioritySchedule(RoleType::DECODER, req, inputs, output);
  }

  if (role_ != kDecoder) {
    GELOGE(ge::FAILED, "[LLMEngine] role is %s, not match RunDecoderAsync", role_.c_str());
    return ge::FAILED;
  }

  GE_CHK_STATUS_RET(CheckValidityOfRequest(req, cluster_id_, role_), "[LLMEngine] req is invalid");
  GELOGI("[LLMEngine] run decoder begin, req_id: %lu, input_size:%ld", req.GetReqId(), inputs.size());
  GE_CHK_STATUS_RET(decoder_manager_->RunDecoder(req, inputs, output),
                    "[LLMEngine] req id:%lu run decoder failed in cluster:%lu", req.GetReqId(), cluster_id_);
  GELOGI("[LLMEngine] req_id:%lu run decoder success in cluster:%lu", req.GetReqId(), cluster_id_);
  return ge::SUCCESS;
}

ge::Status LLMEngine::LlmEngineImpl::LLMReqComplete(const LLMReq &req) {
  GELOGI("[LLMEngine] complete req_id:%lu, prompt_cluster_id:%lu, decoder_cluster_id:%lu.", req.GetReqId(),
         req.GetPromptClusterId(), req.GetDecoderClusterId());
  if (!is_initialized_.load()) {
    GELOGE(ge::FAILED, "[LLMEngine] cluster:%lu llm engine is not initialized", cluster_id_);
    return ge::FAILED;
  }
  if (run_mode_ == RunMode::kPrioritySchedule) {
    return priority_schedule_manager_->LLMReqComplete(req);
  }

  GE_CHK_STATUS_RET(CheckValidityOfRequest(req, cluster_id_, role_), "[LLMEngine] req is invalid");
  GE_ASSERT_TRUE((role_ == kDecoder) || (role_ == kPrompt), "role should be Prompt or Decoder!");
  ge::Status ret = (role_ == kPrompt) ? prompt_manager_->LLMReqComplete(req) : decoder_manager_->LLMReqComplete(req);
  GE_CHK_STATUS_RET(ret, "[LLMEngine] complete req_id:%lu failed in cluster:%lu", req.GetReqId(), cluster_id_);

  return ge::SUCCESS;
}

LLMEngineStatus LLMEngine::LlmEngineImpl::FetchLLMEngineStatus() {
  LLMEngineStatus llm_engine_status{};
  llm_engine_status.empty_max_prompt_kv = 0U;

  if ((run_mode_ == RunMode::kPrioritySchedule) && (priority_schedule_manager_ != nullptr)) {
    llm_engine_status.num_free_blocks = priority_schedule_manager_->GetNumFreeBlock();
  }
  if ((run_mode_ == RunMode::kSeparateSchedule) && (decoder_manager_ != nullptr)) {
    llm_engine_status.num_free_blocks = decoder_manager_->GetNumFreeBlock();
  }
  return llm_engine_status;
}

ge::Status LLMEngine::LlmEngineImpl::PreloadPromptPrefix(const LLMReq &req, const std::vector<ge::Tensor> &inputs,
                                                         uint64_t model_id) {
  GELOGD("Begin to preload prompt prefix kv cache, prefix_id:%lu, cluster_id:%lu.", req.GetPrefixId(), cluster_id_);
  GE_CHK_BOOL_RET_STATUS(is_initialized_.load(), ge::FAILED, "Llm engine of cluster:%lu is not initialized.",
                         cluster_id_);
  GE_CHK_BOOL_RET_STATUS(role_ == kPrompt, ge::LLM_PARAM_INVALID, "Role should be Prompt!");
  GE_CHK_BOOL_RET_STATUS(req.GetPrefixId() != kInvalidPrefixId, ge::LLM_PARAM_INVALID,
                         "Prefix_id:%lu is invalid, valid range is [0, %lu).", req.GetPrefixId(), kInvalidPrefixId);
  GE_CHK_STATUS_RET(CheckValidityOfRequest(req, cluster_id_, role_, model_id), "[LLMEngine] req is invalid");
  ge::Status ret = prompt_manager_->PreloadPromptPrefix(req, inputs, model_id);
  GE_CHK_STATUS_RET(ret, "Fail to preload prompt prefix kv cache, prefix_id:%lu, cluster_id:%lu.", req.GetPrefixId(),
                    cluster_id_);
  GELOGD("Success to preload prompt prefix kv cache, prefix_id:%lu, cluster_id:%lu.", req.GetPrefixId(), cluster_id_);
  return ge::SUCCESS;
}

ge::Status LLMEngine::LlmEngineImpl::ReleasePromptPrefix(const LLMReq &req, uint64_t model_id) {
  GELOGD("Begin to release prompt prefix kv cache, prefix_id:%lu, cluster_id:%lu.", req.GetPrefixId(), cluster_id_);
  GE_CHK_BOOL_RET_STATUS(is_initialized_.load(), ge::FAILED, "Llm engine of cluster:%lu is not initialized.",
                         cluster_id_);
  GE_CHK_BOOL_RET_STATUS(role_ == kPrompt, ge::LLM_PARAM_INVALID, "Role should be Prompt!");
  GE_CHK_BOOL_RET_STATUS(req.GetPrefixId() != kInvalidPrefixId, ge::LLM_PARAM_INVALID,
                         "Prefix_id:%lu is invalid, valid range is [0, %lu).", req.GetPrefixId(), kInvalidPrefixId);
  GE_CHK_STATUS_RET(CheckValidityOfRequest(req, cluster_id_, role_, model_id), "[LLMEngine] req is invalid");
  ge::Status ret = prompt_manager_->ReleasePromptPrefix(req, model_id);
  GE_CHK_STATUS_RET(ret, "Fail to release prompt prefix kv cache, prefix_id:%d, cluster_id:%lu.", req.GetPrefixId(),
                    cluster_id_);
  GELOGD("Success to release prompt prefix kv cache, prefix_id:%lu, clustr_id:%lu.", req.GetPrefixId(), cluster_id_);
  return ge::SUCCESS;
}

ge::Status LLMEngine::LlmEngineImpl::PullKv(const LLMReq &req, uint64_t model_id) {
  GE_CHK_BOOL_RET_STATUS(is_initialized_.load(), ge::FAILED, "Llm engine of cluster:%lu is not initialized.",
                         cluster_id_);
  GE_CHK_BOOL_RET_STATUS(role_ == kDecoder, ge::LLM_PARAM_INVALID,
                         "PullKv can only be used by Decoder, current_role is %s, ", role_.c_str());
  GE_CHK_STATUS_RET(CheckValidityOfRequest(req, cluster_id_, role_, model_id), "Request [%lu] is invalid",
                    req.GetReqId());
  std::vector<ge::Status> rets;
  const auto ret = decoder_manager_->PullKvToCache({req}, model_id, rets);
  GE_CHK_BOOL_RET_STATUS_NOLOG((ret == ge::SUCCESS) || (ret == ge::LLM_PARAM_INVALID), rets.front());
  return ret;
}

ge::Status LLMEngine::LlmEngineImpl::MergeKv(const uint64_t req_id, const int32_t batch_index, const int32_t batch_id,
                                             uint64_t model_id) {
  GE_CHK_BOOL_RET_STATUS(is_initialized_.load(), ge::FAILED, "Llm engine of cluster:%lu is not initialized.",
                         cluster_id_);
  GE_CHK_BOOL_RET_STATUS(role_ == kDecoder, ge::LLM_PARAM_INVALID,
                         "MergeKv can only be used by Decoder, current_role is %s, ", role_.c_str());
  LLMReq req;
  req.SetReqId(req_id);
  req.SetDecoderClusterId(cluster_id_);
  GE_CHK_STATUS_RET(CheckValidityOfRequest(req, cluster_id_, role_, model_id), "[LLMEngine] req is invalid");
  std::vector<ge::Status> rets;
  const auto ret = decoder_manager_->MergeKvFromCacheToBatch({req_id}, {batch_id}, {batch_index}, model_id, rets);
  GE_CHK_BOOL_RET_STATUS_NOLOG((ret == ge::SUCCESS) || (ret == ge::LLM_PARAM_INVALID), rets.front());
  return ret;
}

ge::Status LLMEngine::LlmEngineImpl::RunDecoder(const std::vector<uint64_t> &req_ids,
                                                const std::vector<ge::Tensor> &inputs,
                                                std::vector<ge::Tensor> &outputs) {
  GE_CHK_BOOL_RET_STATUS(is_initialized_.load(), ge::FAILED, "Llm engine of cluster:%lu is not initialized.",
                         cluster_id_);
  GE_CHK_BOOL_RET_STATUS(role_ == kDecoder, ge::LLM_PARAM_INVALID,
                         "RunDecoder can only be used by Decoder, current_role is %s, ", role_.c_str());
  const auto tp_start = std::chrono::steady_clock::now();
  outputs.clear();
  GE_CHK_STATUS_RET(decoder_manager_->RunDecoder(req_ids, inputs, outputs, 0UL),
                    "Request %s Failed to run decoder model", ge::ToString(req_ids).c_str());
  GEEVENT("Request %s FetchOutput ended, elapsed_us = %ld", ge::ToString(req_ids).c_str(),
          (std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - tp_start)).count());
  return ge::SUCCESS;
}

ge::Status LLMEngine::LlmEngineImpl::RunDecoder(const std::vector<LLMReq> &requests,
                                                const std::vector<ge::Tensor> &inputs, std::vector<ge::Tensor> &outputs,
                                                uint64_t model_id) {
  GE_CHK_BOOL_RET_STATUS(is_initialized_.load(), ge::FAILED, "Llm engine of cluster:%lu is not initialized.",
                         cluster_id_);
  GE_CHK_BOOL_RET_STATUS(role_ == kDecoder, ge::LLM_PARAM_INVALID,
                         "RunDecoder can only be used by Decoder, current_role is %s, ", role_.c_str());

  const auto tp_start = std::chrono::steady_clock::now();
  outputs.clear();
  GE_CHK_STATUS_RET(decoder_manager_->RunDecoder(requests, inputs, outputs, model_id), "Failed to run decoder model");
  std::vector<uint64_t> req_ids;
  std::transform(requests.begin(), requests.end(), std::back_inserter(req_ids),
                 [](const LLMReq &req) { return req.GetReqId(); });
  GEEVENT("Request %s FetchOutput ended, elapsed_us = %ld", ge::ToString(req_ids).c_str(),
          (std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - tp_start)).count());
  return ge::SUCCESS;
}

ge::Status LLMEngine::LlmEngineImpl::LinkClusters(const std::vector<ClusterInfo> &clusters,
                                                  std::vector<ge::Status> &rets, const int32_t timeout) {
  GE_CHK_BOOL_RET_STATUS(is_initialized_.load(), ge::FAILED, "Llm engine of cluster:%lu is not initialized.",
                         cluster_id_);
  GE_CHK_BOOL_RET_STATUS(role_ == kDecoder, ge::LLM_PARAM_INVALID,
                         "LinkCluster can only be used by Decoder, current_role is %s, ", role_.c_str());
  rets.clear();
  const auto ret = decoder_manager_->LinkClusters(clusters, rets, timeout);
  GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "link clusters failed");
  return ret;
}

ge::Status LLMEngine::LlmEngineImpl::UnlinkClusters(const std::vector<ClusterInfo> &clusters,
                                                    std::vector<ge::Status> &rets, const int32_t timeout) {
  GE_CHK_BOOL_RET_STATUS(is_initialized_.load(), ge::FAILED, "Llm engine of cluster:%lu is not initialized.",
                         cluster_id_);
  rets.clear();
  ge::Status ret = ge::SUCCESS;
  if (role_ == kPrompt) {
    GE_CHECK_NOTNULL(prompt_manager_);
    ret = prompt_manager_->UnlinkClusters(clusters, rets, timeout);
  } else {
    GE_CHECK_NOTNULL(decoder_manager_);
    ret = decoder_manager_->UnlinkClusters(clusters, rets, timeout);
  }
  GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "Unlink clusters failed");
  return ret;
}

ge::Status LLMEngine::LlmEngineImpl::AddLLMModel(
    const map<ge::AscendString, std::vector<ge::ModelBufferData>> &model_type_to_buffer_datas,
    const map<ge::AscendString, ge::AscendString> &options, uint64_t &model_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (is_initialized_.load()) {
    GELOGE(ge::FAILED, "Can not call AddLLMModel after initialized.");
    return ge::FAILED;
  }
  if (model_defines_.size() >= kMaxModelSize) {
    GELOGE(ge::LLM_PARAM_INVALID, "Model num is over limit.");
    return ge::LLM_PARAM_INVALID;
  }
  (void)model_defines_.emplace_back(model_type_to_buffer_datas);
  (void)model_options_.emplace_back(options);
  model_id = model_id_++;
  return ge::SUCCESS;
}

ge::Status LLMEngine::LlmEngineImpl::InitializePrioritySchedule(
    const std::map<ge::AscendString, ge::AscendString> &options) {
  GELOGD("Begin to init in PrioritySchedule run mode");
  std::map<ge::AscendString, ge::AscendString> options_copy = options;
  const auto &iter = options.find(LLM_OPTION_GRAPH_COMPILER_CACHE_DIR);
  if (iter != options.cend()) {
    options_copy[ge::OPTION_GRAPH_COMPILER_CACHE_DIR] = iter->second;
  }
  GE_CHK_STATUS_RET(GeApi::GetInstance().Initialize(options_copy));
  priority_schedule_manager_ = ge::MakeShared<PriorityScheduleManager>();
  GE_ASSERT_NOTNULL(priority_schedule_manager_);
  return priority_schedule_manager_->Initialize(options);
}
ge::Status LLMEngine::LlmEngineImpl::CheckValidityOfRequest(const LLMReq &req, uint64_t cluster_id,
                                                            const std::string &role, uint64_t model_id) {
  std::vector<LLMReq> llm_reqs = {req};
  return CheckValidityOfRequest(llm_reqs, cluster_id, role, model_id);
}

ge::Status LLMEngine::LlmEngineImpl::CheckValidityOfRequest(const std::vector<LLMReq> &reqs, uint64_t cluster_id,
                                                            const std::string &role, uint64_t model_id) {
  for (const auto &req : reqs) {
    const uint64_t req_cluster_id = (role == kPrompt) ? req.GetPromptClusterId() : req.GetDecoderClusterId();
    if (req_cluster_id != cluster_id) {
      GELOGE(ge::LLM_PARAM_INVALID,
             "The cluster:%lu where the req_id:%lu is located is invalid, the valid cluster is:%lu", req_cluster_id,
             req.GetReqId(), cluster_id);
      return ge::LLM_PARAM_INVALID;
    }
  }
  if (model_id >= model_defines_.size()) {
    GELOGE(ge::LLM_PARAM_INVALID, "model id is over limit.");
    return ge::LLM_PARAM_INVALID;
  }
  return ge::SUCCESS;
}

LLMEngine::LLMEngine(const uint64_t cluster_id) {
  GELOGD("Enter LLMEngine construct");
  impl_ = ge::MakeUnique<LlmEngineImpl>(cluster_id);
  if (impl_ == nullptr) {
    GELOGW("Create LlmEngineImpl failed");
  }
}

LLMEngine::~LLMEngine() = default;

ge::Status LLMEngine::LLMEngineInitializeV2(
    const std::map<ge::AscendString, vector<ge::ModelBufferData>> &model_type_to_buffer_datas,
    const std::map<ge::AscendString, ge::AscendString> &options) {
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, ge::LLM_PARAM_INVALID, "impl is nullptr, check LLMEngine construct");
  return TransRetToLlmCodes(impl_->LLMEngineInitializeV2(model_type_to_buffer_datas, options));
}

ge::Status LLMEngine::LLMEngineInitialize(const std::vector<ge::ModelBufferData> &model_buffer_datas,
                                          const std::map<ge::AscendString, ge::AscendString> &options) {
  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_type_to_model_buffer_datas;
  model_type_to_model_buffer_datas[LLM_MODEL_TYPE_INFERENCE] = model_buffer_datas;
  return LLMEngineInitializeV2(model_type_to_model_buffer_datas, options);
}

ge::Status LLMEngine::RunPromptAsync(const LLMReq &req, const std::vector<ge::Tensor> &inputs,
                                     ge::RunAsyncCallback callback, uint64_t model_id) {
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, ge::LLM_PARAM_INVALID, "impl is nullptr, check LLMEngine construct");
  return TransRetToLlmCodes((impl_->RunPromptAsync(req, inputs, callback, model_id)));
}

ge::Status LLMEngine::RunPrompt(const LLMReq &req, const std::vector<ge::Tensor> &inputs,
                                std::vector<ge::Tensor> &output, uint64_t model_id) {
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, ge::LLM_PARAM_INVALID, "impl is nullptr, check LLMEngine construct");
  return TransRetToLlmCodes((impl_->RunPrompt(req, inputs, output, model_id)));
}

ge::Status LLMEngine::RunPrompt(const std::vector<LLMReq> &reqs, const std::vector<ge::Tensor> &inputs,
                                std::vector<ge::Tensor> &output, uint64_t model_id) {
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, ge::LLM_PARAM_INVALID, "impl is nullptr, check LLMEngine construct");
  return TransRetToLlmCodes((impl_->RunPrompt(reqs, inputs, output, model_id)));
}

ge::Status LLMEngine::RunDecoderAsync(const LLMReq &req, const std::vector<ge::Tensor> &inputs,
                                      ge::RunAsyncCallback callback) {
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, ge::LLM_PARAM_INVALID, "impl is nullptr, check LLMEngine construct");
  return TransRetToLlmCodes((impl_->RunDecoderAsync(req, inputs, callback)));
}

ge::Status LLMEngine::RunDecoder(const LLMReq &req, const std::vector<ge::Tensor> &inputs,
                                 std::vector<ge::Tensor> &output) {
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, ge::LLM_PARAM_INVALID, "impl is nullptr, check LLMEngine construct");
  return TransRetToLlmCodes((impl_->RunDecoder(req, inputs, output)));
}

ge::Status LLMEngine::LLMReqComplete(const LLMReq &req) {
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, ge::LLM_PARAM_INVALID, "impl is nullptr, check LLMEngine construct");
  return TransRetToLlmCodes((impl_->LLMReqComplete(req)));
}

ge::Status LLMEngine::LLMEngineFinalize() {
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, ge::LLM_PARAM_INVALID, "impl is nullptr, check LLMEngine construct");
  return TransRetToLlmCodes((impl_->LLMEngineFinalize()));
}

LLMEngineStatus LLMEngine::FetchLLMEngineStatus() {
  LLMEngineStatus llm_engine_status{};
  if (impl_ == nullptr) {
    return llm_engine_status;
  }
  return impl_->FetchLLMEngineStatus();
}

LLMModelStatus LLMEngine::FetchLLMModelStatus(uint64_t model_id) {
  LLMModelStatus llm_model_status{};
  if (impl_ == nullptr) {
    return llm_model_status;
  }
  return impl_->FetchLLMModelStatus(model_id);
}

ge::Status LLMEngine::PreloadPromptPrefix(const LLMReq &req, const std::vector<ge::Tensor> &inputs, uint64_t model_id) {
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, ge::LLM_PARAM_INVALID, "impl is nullptr, check LLMEngine construct");
  return TransRetToLlmCodes((impl_->PreloadPromptPrefix(req, inputs, model_id)));
}

ge::Status LLMEngine::ReleasePromptPrefix(const LLMReq &req, uint64_t model_id) {
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, ge::LLM_PARAM_INVALID, "impl is nullptr, check LLMEngine construct");
  return TransRetToLlmCodes((impl_->ReleasePromptPrefix(req, model_id)));
}

ge::Status LLMEngine::PullKv(const LLMReq &req, uint64_t model_id) {
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, ge::LLM_PARAM_INVALID, "impl is nullptr, check LLMEngine construct");
  return TransRetToLlmCodes((impl_->PullKv(req, model_id)));
}

ge::Status LLMEngine::MergeKv(const uint64_t req_id, const int32_t batch_index, const int32_t batch_id,
                              uint64_t model_id) {
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, ge::LLM_PARAM_INVALID, "impl is nullptr, check LLMEngine construct");
  return TransRetToLlmCodes((impl_->MergeKv(req_id, batch_index, batch_id, model_id)));
}

ge::Status LLMEngine::RunDecoder(const std::vector<uint64_t> &req_ids, const std::vector<ge::Tensor> &inputs,
                                 std::vector<ge::Tensor> &outputs) {
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, ge::LLM_PARAM_INVALID, "impl is nullptr, check LLMEngine construct");
  return TransRetToLlmCodes((impl_->RunDecoder(req_ids, inputs, outputs)));
}

ge::Status LLMEngine::RunDecoder(const std::vector<LLMReq> &requests, const std::vector<ge::Tensor> &inputs,
                                 std::vector<ge::Tensor> &outputs, uint64_t model_id) {
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, ge::LLM_PARAM_INVALID, "impl is nullptr, check LLMEngine construct");
  return TransRetToLlmCodes((impl_->RunDecoder(requests, inputs, outputs, model_id)));
}

ge::Status LLMEngine::LinkClusters(const std::vector<ClusterInfo> &clusters, std::vector<ge::Status> &rets,
                                   const int32_t timeout) {
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, ge::LLM_PARAM_INVALID, "impl is nullptr, check LLMEngine construct");
  return TransRetToLlmCodes((impl_->LinkClusters(clusters, rets, timeout)));
}

ge::Status LLMEngine::UnlinkClusters(const std::vector<ClusterInfo> &clusters, std::vector<ge::Status> &rets,
                                     const int32_t timeout) {
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, ge::LLM_PARAM_INVALID, "impl is nullptr, check LLMEngine construct");
  return TransRetToLlmCodes((impl_->UnlinkClusters(clusters, rets, timeout)));
}

ge::Status LLMEngine::AddLLMModel(
    const map<ge::AscendString, std::vector<ge::ModelBufferData>> &model_type_to_buffer_datas,
    const map<ge::AscendString, ge::AscendString> &options, uint64_t &model_id) {
  GE_CHK_BOOL_RET_STATUS(impl_ != nullptr, ge::LLM_PARAM_INVALID, "impl is nullptr, check LLMEngine construct");
  return TransRetToLlmCodes((impl_->AddLLMModel(model_type_to_buffer_datas, options, model_id)));
}

LLMModelStatus LLMEngine::LlmEngineImpl::FetchLLMModelStatus(uint64_t model_id) {
  LLMModelStatus llm_model_status{};
  if (decoder_manager_ != nullptr) {
    llm_model_status.num_free_blocks = decoder_manager_->GetNumFreeBlock(model_id);
  }
  return llm_model_status;
}
}  // namespace llm
