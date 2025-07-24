/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_TESTS_DEPENDS_LLM_ENGINE_SRC_LLM_ENGINE_LLM_ENGINE_TEST_HELPER_H_
#define AIR_TESTS_DEPENDS_LLM_ENGINE_SRC_LLM_ENGINE_LLM_ENGINE_TEST_HELPER_H_

#include <vector>
#include <cstdlib>
#include <gtest/gtest.h>
#include "llm_datadist/llm_error_codes.h"
#include "ge/ge_api_types.h"
#include "ge/ge_api.h"
#include "framework/common/ge_types.h"
#include "dflow/inc/data_flow/model/flow_model_helper.h"
#include "easy_graph/include/easy_graph/graph/graph.h"
#include "ge_graph_dsl/include/ge_graph_dsl/op_desc/op_desc_cfg_box.h"
#include "ge_graph_dsl/include/ge_graph_dsl/graph_dsl.h"
#define private public
#include "common/llm_ge_api.h"
#undef private
#include "common/llm_utils.h"
#include "common/llm_notification.h"
#include "common/util/mem_utils.h"
#include "common/opskernel/ops_kernel_builder.h"
#include "dflow/base/model/flow_model_om_saver.h"
#include "register/ops_kernel_builder_registry.h"
#include "slog/toolchain/slog.h"
#include "ge_running_env/ge_running_env_faker.h"
#include "base/common/fp16_t.h"
#include "macro_utils/dt_public_scope.h"
#include "graph/manager/graph_manager.h"
#include "graph/manager/graph_manager_utils.h"
#include "decoder/decoder_manager.h"
#include "prompt/prompt_manager.h"
#include "inc/external/llm_datadist/llm_engine.h"
#include "priority_schedule/priority_schedule_manager.h"
#include "tests/ut/ge/graph/passes/graph_builder_utils.h"
#include "macro_utils/dt_public_unscope.h"

namespace ge {
class LlmEngineOptionBuilder {
 public:
  std::map<AscendString, AscendString> &Build();
  const map<ge::AscendString, std::vector<ge::ModelBufferData>> &GetModelTypeToModelBufferDatas() const;

  LlmEngineOptionBuilder &Role(llm::RoleType role_type);
  LlmEngineOptionBuilder &BatchMode(const std::string &batch_mode);
  LlmEngineOptionBuilder &PipelineExecution(bool enabled);
  LlmEngineOptionBuilder &PostProcess(bool enabled);
  LlmEngineOptionBuilder &NumStages(int32_t num_stages);
  LlmEngineOptionBuilder &InputShapes(const std::vector<std::vector<int64_t>> &input_shapes);
  LlmEngineOptionBuilder &InputDataTypes(const std::vector<DataType> &input_dtypes);
  LlmEngineOptionBuilder &InputBatchDimIndices(const std::vector<int64_t> &batch_dim_indices);

  const vector<std::vector<int64_t>> &GetInputShapes() const;
  const vector<DataType> &GetInputDtypes() const;

 private:
  void SetDeployInfoOptions();
  void SetKvCacheOptions();
  void SetModelIoOptions();
  void SetPostProcessOptions();
  void SetPipelineOptions();
  void InitModels();

  int32_t num_stages_ = 1;
  bool enable_post_process_ = false;
  bool enable_pipeline_execution_ = true;
  std::string role_;
  std::string batch_model_ = "auto";
  std::atomic_uint64_t req_id_{0UL};
  std::map<ge::AscendString, ge::AscendString> llm_options_;
  std::map<ge::AscendString, std::vector<ge::ModelBufferData>> model_type_to_model_buffer_datas_;
  std::vector<std::vector<int64_t>> input_shapes_ = {{2, 8192}, {2, 8192}, {2, 8192}, {2, 8192}};
  std::vector<DataType> input_dtypes_ = {DT_FLOAT, DT_FLOAT, DT_FLOAT, DT_FLOAT};
  std::vector<int64_t> batch_dim_indices_;
  std::vector<int64_t> default_batch_dim_indices_ = {0, 0, 0, 0};
};

class LlmEngineRequestBuilder {
 public:
  static std::vector<Tensor> BuildInputTensors(const std::vector<std::vector<int64_t>> &input_shapes,
                                               const std::vector<DataType> &input_dtypes) {

    std::vector<Tensor> inputs;
    for (size_t i = 0U; i < input_shapes.size(); ++i) {
      ge::Tensor input_tensor;
      llm::LLMUtils::BuildInput(input_tensor,
                                input_shapes[i],
                                GeShape(input_shapes[i]).GetShapeSize() * GetSizeByDataType(input_dtypes[i]));
      TensorDesc tensor_desc = input_tensor.GetTensorDesc();
      tensor_desc.SetDataType(input_dtypes[i]);
      input_tensor.SetTensorDesc(tensor_desc);
      inputs.emplace_back(std::move(input_tensor));
    }
    return inputs;
  }

  static llm::LLMReq BuildLlmReq(uint64_t req_id, uint64_t seq_len) {
    llm::LLMReq req;
    req.SetReqId(req_id);
    req.SetPromptLength(seq_len);
    req.SetPromptClusterId(1);
    req.SetSequenceLen(seq_len);
    return req;
  }

  static std::vector<llm::LLMReq> BuildLlmReqs(const std::vector<uint64_t> &req_ids,
                                               const std::vector<uint64_t> &seq_lens) {
    std::vector<llm::LLMReq> llm_reqs;
    auto lengths = seq_lens;
    if (lengths.empty()) {
      lengths.resize(req_ids.size(), 4096);
    }
    for (size_t i = 0; i < req_ids.size(); ++i) {
      llm_reqs.emplace_back(BuildLlmReq(req_ids[i], seq_lens[i]));
    }
    return llm_reqs;
  }
};

class DefaultGeApiStub : public llm::GeApi {
 public:
  DefaultGeApiStub(int64_t session_id = 0);
  ~DefaultGeApiStub();
  ge::Status Initialize(const std::map<ge::AscendString, ge::AscendString> &options) override;
  ge::Status Finalize() override;
  ge::Status AddGraph(uint32_t graph_id, const ge::Graph &graph,
                      const std::map<ge::AscendString, ge::AscendString> &options) override;
  ge::Status BuildGraph(uint32_t graph_id, const std::vector<ge::Tensor> &inputs) override;
  ge::Status FeedDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indices,
                               const std::vector<ge::Tensor> &inputs, const ge::DataFlowInfo &info,
                               int32_t timeout) override;
  ge::Status FeedRawData(uint32_t graph_id, const uint32_t &index, const std::vector<ge::Tensor> &inputs,
                         const ge::DataFlowInfo &info, int32_t timeout) override;
  ge::Status FetchDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                std::vector<ge::Tensor> &outputs, ge::DataFlowInfo &info, int32_t timeout) override;
  ge::Status RunGraph(uint32_t graph_id, const std::vector<ge::Tensor> &inputs,
                      std::vector<ge::Tensor> &outputs) override;

  ge::CompiledGraphSummaryPtr GetCompiledGraphSummary(uint32_t graph_id);

  ge::Status RunGraphDistribute(uint32_t graph_id,
                                const std::map<int32_t, std::vector<ge::Tensor>> &device_to_inputs,
                                std::map<int32_t, std::vector<ge::Tensor>> &device_to_outputs);
  ge::Status LoadGraph(const uint32_t graph_id, const std::map<ge::AscendString, ge::AscendString> &options,
                       const std::string &om_file_path);
  unique_ptr<GeApi> NewSession(const map<ge::AscendString, ge::AscendString> &options) override;

  size_t NumSessions() const override;

  void DestroySession() override;
 private:
  int64_t session_id_gen_ = 0;
  int64_t session_id_ = 0;
};
}  // namespace ge

#endif  // AIR_TESTS_DEPENDS_LLM_ENGINE_SRC_LLM_ENGINE_LLM_ENGINE_TEST_HELPER_H_
