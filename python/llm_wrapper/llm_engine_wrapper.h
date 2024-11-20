/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_LLM_ENGINE_WRAPPER_H
#define AIR_CXX_LLM_ENGINE_WRAPPER_H
#include "string"
#include "ge/ge_api.h"
#include "llm_datadist/llm_engine.h"
#include "llm_datadist/llm_engine_types.h"

namespace llm {
struct LLMReqWrapper {
  uint64_t req_id = UINT64_MAX;
  uint64_t prompt_length = 0UL;
  uint64_t prompt_cluster_id = 0UL;
  uint64_t decoder_cluster_id = 0UL;
  uint64_t prefix_id = UINT64_MAX;
  uint64_t sequence_length = 0UL;
};

using LLMReqTuple = std::tuple<uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t>;

class LLMEngineWrapper {
 public:
  explicit LLMEngineWrapper(uint64_t cluster_id);
  ~LLMEngineWrapper() = default;
  ge::Status AddModel(const std::map<std::string, std::string> &options, uint64_t &model_id);
  ge::Status Init(const std::map<std::string, std::string> &options);

  ge::Status Finalize() const;
  llm::LLMEngineStatus FetchStatus();
  ge::Status LinkClusters(const std::vector<llm::ClusterInfo> &clusters, std::vector<ge::Status> &rets,
                          int32_t timeout = -1);
  ge::Status UnLinkClusters(const std::vector<llm::ClusterInfo> &clusters, std::vector<ge::Status> &rets,
                            int32_t timeout = -1);
  ge::Status CompleteRequest(const LLMReqWrapper &req);
  std::shared_ptr<llm::LLMEngine> GetLLMEngine() const;
  llm::LLMModelStatus FetchStatus(uint64_t model_id);

 private:
  std::shared_ptr<llm::LLMEngine> llm_engine_;
};

class LLMModelWrapper {
 public:
  LLMModelWrapper() = default;
  ~LLMModelWrapper() = default;
  ge::Status RunPrompt(const LLMReqWrapper &req, const std::vector<ge::Tensor> &inputs,
                       std::vector<ge::Tensor> &outputs);
  ge::Status RunPromptBatch(const std::vector<LLMReqWrapper> &reqs, const std::vector<ge::Tensor> &inputs,
                            std::vector<ge::Tensor> &outputs);
  ge::Status RunDecoderAutoBatch(const LLMReqWrapper &req, const std::vector<ge::Tensor> &inputs,
                                 std::vector<ge::Tensor> &outputs);
  ge::Status RunDecoderBatch(const std::vector<LLMReqWrapper> &reqs, const std::vector<ge::Tensor> &inputs,
                             std::vector<ge::Tensor> &outputs);
  ge::Status PreloadPromptPrefix(const LLMReqWrapper &req, const std::vector<ge::Tensor> &inputs);
  ge::Status ReleasePromptPrefix(const LLMReqWrapper &req);
  ge::Status PullKv(const LLMReqWrapper &req);
  ge::Status MergeKv(const LLMReqWrapper &req, int32_t batch_index, int32_t batch_id);
  void SetModelId(uint64_t model_id);
  uint64_t GetModelId() const;
  void SetLLMEngine(const std::shared_ptr<llm::LLMEngine> &llm_engine);
  llm::LLMModelStatus FetchStatus();

 private:
  uint64_t model_id_ = 0UL;
  std::shared_ptr<llm::LLMEngine> engine_impl_ = nullptr;
};
}  // namespace llm
#endif  // AIR_CXX_LLM_ENGINE_WRAPPER_H
