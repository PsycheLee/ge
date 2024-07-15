/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "llm_ge_api.h"
#include "llm_utils.h"
#include "ge_log.h"
#include "common/plugin/ge_util.h"
#include "external/graph/operator_factory.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/operator_factory_impl.h"
#include "common/llm_inner_types.h"
#include "tensor_utils.h"
#include "cache_engine_stubs.h"

namespace llm {
static void RegisterOpCreatorV2(const std::string &op_type, const std::vector<std::string> &input_names,
                                const std::vector<std::string> &output_names,
                                const std::vector<std::string> &tag_names) {
  ge::OpCreatorV2 op_creator_v2 = [op_type, input_names, output_names,
                               tag_names](const ge::AscendString &name) -> ge::Operator {
    auto op_desc = std::make_shared<ge::OpDesc>(name.GetString(), op_type);
    for (const auto &tensor_name : input_names) {
      op_desc->AppendIrInput(tensor_name, {});
    }
    for (const auto &tensor_name : output_names) {
      op_desc->AppendIrOutput(tensor_name, {});
    }
    for (const auto &tag_name : tag_names) {
      op_desc->AppendIrAttrName(tag_name);
    }
    op_desc->SetOpEngineName(ge::PNE_ID_NPU);
    return ge::OpDescUtils::CreateOperatorFromOpDesc(op_desc);
  };
  (void)ge::OperatorFactoryImpl::RegisterOperatorCreator(op_type, op_creator_v2);
}

ge::Status GeApi::Initialize(const std::map<ge::AscendString, ge::AscendString> &options) {
  GELOGI("Stub GE Initialize");
  RegisterOpCreatorV2("FlowSend", {"x"}, {"y"}, {"tag_names"});
  RegisterOpCreatorV2("FlowRecv", {"x"}, {"y"}, {"tag_names"});
  RegisterOpCreatorV2("FlowNode", {"x"}, {"y"}, {});
  RegisterOpCreatorV2("MatMul", {"x"}, {"y"}, {});
  RegisterOpCreatorV2("Data", {"x"}, {"y"}, {});
  return ge::SUCCESS;
}

ge::Status GeApi::Finalize() {
  return ge::SUCCESS;
}

ge::Status GeApi::AddGraph(uint32_t graph_id, const ge::Graph &graph,
                           const std::map<ge::AscendString, ge::AscendString> &options) {
  GELOGI("Stub AddGraph");
  return ge::SUCCESS;
}

GeApi &GeApi::GetInstance() {
  if (instance_ != nullptr) {
    return *instance_;
  }
  static GeApi instance;
  return instance;
}

ge::Status GeApi::BuildGraph(uint32_t graph_id, const std::vector<ge::Tensor> &inputs) {
  GELOGI("Stub BuildGraph");
  return ge::SUCCESS;
}

ge::Status GeApi::FeedDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indices,
                                    const std::vector<ge::Tensor> &inputs, const ge::DataFlowInfo &info,
                                    int32_t timeout) {
  GELOGI("Stub FeedDataFlowGraph");
  return ge::SUCCESS;
}

ge::Status GeApi::FetchDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                     std::vector<ge::Tensor> &outputs, ge::DataFlowInfo &info, int32_t timeout) {
  GELOGI("Stub FetchDataFlowGraph");
  for (size_t i = 0; i < indexes.size(); i++) {
    ge::Tensor output_tensor;
    llm::LLMUtils::BuildInput(output_tensor, {1, 256}, 1 * 256);
    outputs.push_back(output_tensor);
  }
  return ge::SUCCESS;
}

ge::Status GeApi::RunGraph(uint32_t graph_id, const std::vector<ge::Tensor> &inputs, std::vector<ge::Tensor> &outputs) {
  GELOGI("Stub RunGraph");
  ge::Tensor output_tensor;
  llm::LLMUtils::BuildInput(output_tensor, {1, 256}, 1 * 256);
  outputs.push_back(output_tensor);
  return ge::SUCCESS;
}

ge::Status GeApi::RunGraphDistribute(uint32_t graph_id,
                                     const std::map<int32_t, std::vector<ge::Tensor>> &device_to_inputs,
                                     std::map<int32_t, std::vector<ge::Tensor>> &device_to_outputs) {
  ge::Tensor output_tensor;
  llm::LLMUtils::BuildInput(output_tensor, {1, 256}, 1 * 256);
  device_to_outputs[-1].push_back(output_tensor);
  return ge::SUCCESS;
}

ge::CompiledGraphSummaryPtr GeApi::GetCompiledGraphSummary(uint32_t graph_id) {
  ge::CompiledGraphSummaryPtr summary = nullptr;
  return summary;
}

ge::Status GeApi::LoadGraph(const uint32_t graph_id, const std::map<ge::AscendString, ge::AscendString> &options,
                             const std::string &om_file_path) {
  return ge::SUCCESS;
}

std::unique_ptr<GeApi> GeApi::NewSession(const std::map<ge::AscendString, ge::AscendString> &options) {
  dlog_setlevel(0, 0, 1);
  auto new_ge_api = ge::MakeUnique<CacheEngineGeApi>();
  return new_ge_api;
}
}  // namespace llm
