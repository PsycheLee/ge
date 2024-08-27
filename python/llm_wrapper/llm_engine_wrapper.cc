/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "llm_engine_wrapper.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/util.h"
namespace llm {
namespace {
void ConvertReq(const LLMReqWrapper &req, LLMReq &llm_req) {
  llm_req.SetReqId(req.req_id);
  llm_req.SetPromptLength(req.prompt_length);
  llm_req.SetDecoderClusterId(req.decoder_cluster_id);
  llm_req.SetPromptClusterId(req.prompt_cluster_id);
  llm_req.SetPrefixId(req.prefix_id);
  llm_req.SetSequenceLen(req.sequence_length);
}
void ConvertReq(const std::vector<LLMReqWrapper> &reqs, std::vector<LLMReq> &llm_reqs) {
  for (const auto &req : reqs) {
    LLMReq llm_req;
    ConvertReq(req, llm_req);
    (void)llm_reqs.emplace_back(llm_req);
  }
}
}  // namespace
LLMEngineWrapper::LLMEngineWrapper(uint64_t cluster_id) {
  llm_engine_ = std::make_shared<LLMEngine>(cluster_id);
}
ge::Status LLMEngineWrapper::AddModel(const std::map<std::string, std::string> &options, uint64_t &model_id) {
  GE_CHECK_NOTNULL(llm_engine_);
  std::map<ge::AscendString, ge::AscendString> option_strs;
  for (const auto &option : options) {
    (void)option_strs.emplace(option.first.c_str(), option.second.c_str());
  }
  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_type_to_buffer_datas;
  auto ret = llm_engine_->AddLLMModel(model_type_to_buffer_datas, option_strs, model_id);
  return ret;
}

ge::Status LLMEngineWrapper::Init(const std::map<std::string, std::string> &options) {
  GE_CHECK_NOTNULL(llm_engine_);
  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_type_to_buffer_datas;
  std::map<ge::AscendString, ge::AscendString> option_strs;
  for (const auto &option : options) {
    (void)option_strs.emplace(option.first.c_str(), option.second.c_str());
  }
  return llm_engine_->LLMEngineInitializeV2(model_type_to_buffer_datas, option_strs);
}

ge::Status LLMEngineWrapper::Finalize() const {
  GE_CHECK_NOTNULL(llm_engine_);
  return llm_engine_->LLMEngineFinalize();
}

LLMEngineStatus LLMEngineWrapper::FetchStatus() {
  if (llm_engine_ == nullptr) {
    return LLMEngineStatus();
  }
  return llm_engine_->FetchLLMEngineStatus();
}

ge::Status LLMEngineWrapper::LinkClusters(const std::vector<ClusterInfo> &clusters, std::vector<ge::Status> &rets,
                                          int32_t timeout) {
  GE_CHECK_NOTNULL(llm_engine_);
  return llm_engine_->LinkClusters(clusters, rets, timeout);
}

ge::Status LLMEngineWrapper::UnLinkClusters(const std::vector<ClusterInfo> &clusters, std::vector<ge::Status> &rets,
                                            int32_t timeout) {
  GE_CHECK_NOTNULL(llm_engine_);
  return llm_engine_->UnlinkClusters(clusters, rets, timeout);
}

ge::Status LLMEngineWrapper::CompleteRequest(const LLMReqWrapper &req) {
  GE_CHECK_NOTNULL(llm_engine_);
  LLMReq llm_req;
  ConvertReq(req, llm_req);
  return llm_engine_->LLMReqComplete(llm_req);
}

llm::LLMModelStatus LLMEngineWrapper::FetchStatus(uint64_t model_id) {
  return llm_engine_ != nullptr ? llm_engine_->FetchLLMModelStatus(model_id) : llm::LLMModelStatus{};
}

std::shared_ptr<LLMEngine> LLMEngineWrapper::GetLLMEngine() const {
  return llm_engine_;
}

ge::Status LLMModelWrapper::RunPrompt(const LLMReqWrapper &req, const std::vector<ge::Tensor> &inputs,
                                      std::vector<ge::Tensor> &outputs) {
  GE_CHECK_NOTNULL(engine_impl_);
  LLMReq llm_req;
  ConvertReq(req, llm_req);
  return engine_impl_->RunPrompt(llm_req, inputs, outputs, model_id_);
}

ge::Status LLMModelWrapper::RunPromptBatch(const std::vector<LLMReqWrapper> &reqs,
                                           const std::vector<ge::Tensor> &inputs, std::vector<ge::Tensor> &outputs) {
  GE_CHECK_NOTNULL(engine_impl_);
  std::vector<LLMReq> llm_reqs;
  ConvertReq(reqs, llm_reqs);
  return engine_impl_->RunPrompt(llm_reqs, inputs, outputs, model_id_);
}

ge::Status LLMModelWrapper::RunDecoderAutoBatch(const LLMReqWrapper &req, const std::vector<ge::Tensor> &inputs,
                                                std::vector<ge::Tensor> &outputs) {
  GE_CHECK_NOTNULL(engine_impl_);
  LLMReq llm_req;
  ConvertReq(req, llm_req);
  return engine_impl_->RunDecoder(llm_req, inputs, outputs);
}

ge::Status LLMModelWrapper::RunDecoderBatch(const std::vector<LLMReqWrapper> &reqs,
                                            const std::vector<ge::Tensor> &inputs, std::vector<ge::Tensor> &outputs) {
  GE_CHECK_NOTNULL(engine_impl_);
  std::vector<LLMReq> llm_reqs;
  ConvertReq(reqs, llm_reqs);
  return engine_impl_->RunDecoder(llm_reqs, inputs, outputs, model_id_);
}

ge::Status LLMModelWrapper::PreloadPromptPrefix(const LLMReqWrapper &req, const std::vector<ge::Tensor> &inputs) {
  GE_CHECK_NOTNULL(engine_impl_);
  LLMReq llm_req;
  ConvertReq(req, llm_req);
  return engine_impl_->PreloadPromptPrefix(llm_req, inputs, model_id_);
}

ge::Status LLMModelWrapper::ReleasePromptPrefix(const LLMReqWrapper &req) {
  GE_CHECK_NOTNULL(engine_impl_);
  LLMReq llm_req;
  ConvertReq(req, llm_req);
  return engine_impl_->ReleasePromptPrefix(llm_req, model_id_);
}

ge::Status LLMModelWrapper::PullKv(const LLMReqWrapper &req) {
  GE_CHECK_NOTNULL(engine_impl_);
  LLMReq llm_req;
  ConvertReq(req, llm_req);
  return engine_impl_->PullKv(llm_req, model_id_);
}

ge::Status LLMModelWrapper::MergeKv(const LLMReqWrapper &req, int32_t batch_index, int32_t batch_id) {
  GE_CHECK_NOTNULL(engine_impl_);
  LLMReq llm_req;
  ConvertReq(req, llm_req);
  return engine_impl_->MergeKv(llm_req.GetReqId(), batch_index, batch_id, model_id_);
}

llm::LLMModelStatus LLMModelWrapper::FetchStatus() {
  return engine_impl_->FetchLLMModelStatus(model_id_);
}

void LLMModelWrapper::SetModelId(uint64_t model_id) {
  model_id_ = model_id;
}

uint64_t LLMModelWrapper::GetModelId() const {
  return model_id_;
}

void LLMModelWrapper::SetLLMEngine(const std::shared_ptr<LLMEngine> &llm_engine) {
  engine_impl_ = llm_engine;
}
}  // namespace llm
