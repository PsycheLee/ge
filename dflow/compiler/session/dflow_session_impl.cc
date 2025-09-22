/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow_session_impl.h"

#include <map>
#include <memory>
#include <vector>
#include "dflow/compiler/model/flow_model_builder.h"
#include "graph/ge_global_options.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/ge_local_context.h"
#include "graph/ge_context.h"
#include "graph/utils/tensor_adapter.h"
#include "exec_runtime/execution_runtime.h"

namespace ge {
DFlowSessionImpl::DFlowSessionImpl(uint64_t session_id, const std::map<std::string, std::string> &options)
    : is_initialized_(false), session_id_(session_id), options_(options) {}

static std::mutex run_mutex_;  // BuildGraph and RunGraph use
Status DFlowSessionImpl::Initialize(GraphManager *graph_manager) {
  if (is_initialized_) {
    GELOGI("[DFlowSessionImpl:%lu] session already initialize.", session_id_);
    return SUCCESS;
  }
  // todo pure inner session construct
  GE_CHK_STATUS_RET(InitializeExecutionRuntime(options_), "Failed to init execution runtime");
  GE_CHK_STATUS_RET(dflow_graph_manager_.Initialize(options_, graph_manager), "Failed to init graph manager");
  is_initialized_ = true;
  return SUCCESS;
}

Status DFlowSessionImpl::Finalize() {
  std::lock_guard<std::mutex> lock(resource_mutex_);
  if (!is_initialized_) {
    GELOGW("[DFlowSessionImpl:%lu] session does not initialize.", session_id_);
    return SUCCESS;
  }
  // todo pure inner session destruct
  dflow_graph_manager_.Finalize();

  is_initialized_ = false;
  return SUCCESS;
}

Status DFlowSessionImpl::AddGraph(uint32_t graph_id, const dflow::FlowGraph &graph,
                                  const std::map<std::string, std::string> &options) {
  std::lock_guard<std::mutex> lock(resource_mutex_);
  for (const auto &item : options) {
    GELOGI("DFlow option: %s, value: %s, dflowInnerSession:%lu, graph id: %u.", item.first.c_str(), item.second.c_str(),
           session_id_, graph_id);
  }
  const auto ge_graph = graph.ToGeGraph();
  auto compute_graph = GraphUtilsEx::GetComputeGraph(ge_graph);
  GE_CHECK_NOTNULL(compute_graph);
  compute_graph->SetSessionID(session_id_);
  std::string session_graph_id = std::to_string(session_id_) + "_" + std::to_string(graph_id);
  (void)AttrUtils::SetStr(*compute_graph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
  for (auto sub_graph : compute_graph->GetAllSubgraphs()) {
    sub_graph->SetSessionID(session_id_);
    (void)AttrUtils::SetStr(*sub_graph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
  }
  UpdateThreadContext(options);
  GE_CHK_STATUS_RET(dflow_graph_manager_.AddGraph(graph_id, ge_graph, options),
      "[Add][Graph] failed, DFlowSessionImpl:%lu graph id: %u.", session_id_, graph_id);
  GELOGI("[DFlowSessionImpl:%lu] Add graph success, graph_id=%u.", session_id_, graph_id);
  return SUCCESS;
}

Status DFlowSessionImpl::AddGraph(uint32_t graph_id, const Graph &graph,
                                  const std::map<std::string, std::string> &options) {
  std::lock_guard<std::mutex> lock(resource_mutex_);
  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);
  GE_CHECK_NOTNULL(compute_graph);
  compute_graph->SetSessionID(session_id_);
  std::string session_graph_id = std::to_string(session_id_) + "_" + std::to_string(graph_id);
  (void)AttrUtils::SetStr(*compute_graph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
  for (auto sub_graph : compute_graph->GetAllSubgraphs()) {
    sub_graph->SetSessionID(session_id_);
    (void)AttrUtils::SetStr(*sub_graph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
  }
  UpdateThreadContext(options);
  GE_CHK_STATUS_RET(dflow_graph_manager_.AddGraph(graph_id, graph, options), 
    "FlowGraphManager AddGraph failed, DFlowInnerSession:%lu graph id: %u.", session_id_, graph_id);
  GELOGI("[DFlowInnerSession:%lu] Add graph success, graph_id=%u.", session_id_, graph_id);
  return SUCCESS;
}

Status DFlowSessionImpl::RemoveGraph(uint32_t graph_id) {
  std::lock_guard<std::mutex> lock(resource_mutex_);
  Status ret = dflow_graph_manager_.RemoveGraph(graph_id);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Remove][Graph] failed, DFlowSessionImpl:%lu graph id: %u.", session_id_, graph_id);
    REPORT_INNER_ERR_MSG("E19999", "FlowGraphManager RemoveGraph failed, DFlowSessionImpl:%lu graph id: %u.", session_id_, graph_id);
    return ret;
  }
  GELOGI("[DFlowSessionImpl:%lu] Remove graph success, graph_id=%u.", session_id_, graph_id);
  return SUCCESS;
}

FlowModelPtr DFlowSessionImpl::CompileAndLoadGraph(uint32_t graph_id, const std::vector<GeTensor> &inputs) {
  (void)inputs;
  std::lock_guard<std::mutex> lock(build_run_mutex_);
  auto flow_model = dflow_graph_manager_.GetFlowModel(graph_id);
  if (flow_model == nullptr) {
    const auto ret = dflow_graph_manager_.CompileGraph(graph_id, inputs);
    if (ret != SUCCESS) {
      GELOGE(ret, "Dflow graph manager compile graph failed.");
      return nullptr;
    }
    flow_model = dflow_graph_manager_.GetFlowModel(graph_id);
  }
  uint32_t model_id = INVALID_MODEL_ID;
  dflow_graph_manager_.GetGraphModelId(graph_id, model_id);
  if (model_id == INVALID_MODEL_ID) {
    GELOGI("Start to load dflow model.");
    // todo load dflow model
   }
  return flow_model;
}


Status DFlowSessionImpl::BuildGraph(uint32_t graph_id, const std::vector<Tensor> &inputs, bool is_compatibility_mode) {
  UpdateThreadContext(graph_id);
  std::vector<ge::GeTensor> ge_inputs;
  for (const auto &input : inputs) {
    ge_inputs.emplace_back(TensorAdapter::AsGeTensor(input));
  }
  if (is_compatibility_mode) {
    return dflow_graph_manager_.BuildGraph(graph_id, ge_inputs);
  }
  const auto flow_model = CompileAndLoadGraph(graph_id, ge_inputs);
  if (flow_model == nullptr) {
    GELOGE(FAILED, "[Compile][Load] failed, DFlowSessionImpl:%lu graph_id=%u.", session_id_, graph_id);
    REPORT_INNER_ERR_MSG("E19999", "FlowGraphManager BuildGraph failed, DFlowSessionImpl:%lu graph_id=%u.", session_id_, graph_id);
    return FAILED;
  }
  GELOGI("[DFlowSessionImpl:%lu] Build graph success, graph_id=%u.", session_id_, graph_id);
  return SUCCESS;
}

Status DFlowSessionImpl::FeedDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                            const std::vector<Tensor> &inputs, const DataFlowInfo &info, int32_t timeout) {
  UpdateThreadContext(graph_id);
  std::vector<GeTensor> ge_inputs;
  ge_inputs.reserve(inputs.size());
  for (auto &item : inputs) {
    ge_inputs.emplace_back(TensorAdapter::AsGeTensor(item));
  }
  const auto flow_model = CompileAndLoadGraph(graph_id, ge_inputs);
  GE_CHK_BOOL_RET_STATUS(flow_model != nullptr, FAILED,
                         "[Build][Graph] failed, DFlowSessionImpl:%lu graph_id=%u.", session_id_, graph_id);
  if (!dflow_graph_manager_.GetOptionsRunGraphFlag()) {
    GEEVENT("Skip loading model result of run flag obtained is false.");
    return SUCCESS;
  }
  // todo FeedGraph
  (void)indexes;
  (void)info;
  (void)timeout;
  GELOGI("[DFlowSessionImpl:%lu] Feed data flow graph success, graph_id=%u.", session_id_, graph_id);
  return SUCCESS;
}

FlowModelPtr DFlowSessionImpl::GetFlowModel(uint32_t graph_id) const {
  return dflow_graph_manager_.GetFlowModel(graph_id);
}

Status DFlowSessionImpl::FeedDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                            const std::vector<FlowMsgPtr> &inputs, int32_t timeout) {
  UpdateThreadContext(graph_id);
  const std::vector<GeTensor> input_no_use = {};
  const auto flow_model = CompileAndLoadGraph(graph_id, input_no_use);
  GE_CHK_BOOL_RET_STATUS(flow_model != nullptr, FAILED,
                         "[Build][Graph] failed, DFlowSessionImpl:%lu graph_id=%u.", session_id_, graph_id);
  if (!dflow_graph_manager_.GetOptionsRunGraphFlag()) {
    GEEVENT("Skip loading model result of run flag obtained is false.");
    return SUCCESS;
  }
  // todo FeedGraph
  (void)inputs;
  (void)indexes;
  (void)timeout;
  GELOGI("[DFlowSessionImpl:%lu] feed data flow graph success, graph_id=%u.", session_id_, graph_id);
  return SUCCESS;
}

Status DFlowSessionImpl::FetchDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                             std::vector<Tensor> &outputs, DataFlowInfo &info, int32_t timeout) {
  (void)indexes;
  (void)info;
  (void)outputs;
  (void)timeout;
  uint32_t model_id = INVALID_MODEL_ID;
  Status ret = dflow_graph_manager_.GetGraphModelId(graph_id, model_id);
  if ((ret != SUCCESS) || (model_id == INVALID_MODEL_ID)) {
    GELOGE(ret, "[Get][model] failed, DFlowSessionImpl:%lu graph_id=%u.", session_id_, graph_id);
    REPORT_INNER_ERR_MSG("E19999", "Get model failed, DFlowSessionImpl:%lu graph_id=%u.", session_id_, graph_id);
    return FAILED;
  }
  // todo FetchDataFlowGraph 具体实现
  return ret;
}

Status DFlowSessionImpl::FetchDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                              std::vector<FlowMsgPtr> &outputs, int32_t timeout) {
  (void)indexes;
  (void)outputs;
  (void)timeout;
  uint32_t model_id = INVALID_MODEL_ID;
  Status ret = dflow_graph_manager_.GetGraphModelId(graph_id, model_id);
  if ((ret != SUCCESS) || (model_id == INVALID_MODEL_ID)) {
    GELOGE(ret, "[Get][model] failed, DFlowSessionImpl:%lu graph_id=%u.", session_id_, graph_id);
    REPORT_INNER_ERR_MSG("E19999", "Get model failed, DFlowSessionImpl:%lu graph_id=%u.", session_id_, graph_id);
    return FAILED;
  }
  // todo FetchDataFlowGraph具体实现
  return ret;
}

Status DFlowSessionImpl::FeedRawData(uint32_t graph_id, const std::vector<RawData> &raw_data_list, const uint32_t index,
                                       const DataFlowInfo &info, int32_t timeout) const {
  (void)raw_data_list;
  (void)index;
  (void)info;
  (void)timeout;
  FlowModelPtr flow_model = dflow_graph_manager_.GetFlowModel(graph_id);
  if (flow_model == nullptr) {
    GELOGE(FAILED, "[Get][FlowModel] failed. Please make sure graph has been build before feed raw data, "
                   "DFlowSessionImpl:%lu graph_id=%u.", session_id_, graph_id);
    REPORT_INNER_ERR_MSG("E19999", "[Get][FlowModel] failed. Please make sure graph has been build before feed raw data, "
                       "DFlowSessionImpl:%lu graph_id=%u.", session_id_, graph_id);
    return FAILED;
  }
  GE_CHECK_NOTNULL(flow_model, ", DFlowSessionImpl:%lu graph_id=%u.", session_id_, graph_id);
  // todo FeedRawData具体实现
  GELOGI("[DFlowSessionImpl:%lu] feed raw data flow graph success, graph_id=%u.", session_id_, graph_id);
  return SUCCESS;
}

Status DFlowSessionImpl::InitializeExecutionRuntime(const std::map<std::string, std::string> &options) {
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  if (ExecutionRuntime::GetInstance() == nullptr) {
    GE_CHK_STATUS_RET_NOLOG(ExecutionRuntime::InitHeterogeneousRuntime(options));
  }
  return SUCCESS;
}

void DFlowSessionImpl::UpdateThreadContext(const std::map<std::string, std::string> &options) const {
  UpdateGlobalSessionContext();
  GetThreadLocalContext().SetGraphOption(options);
}

void DFlowSessionImpl::UpdateGlobalSessionContext() const {
  {
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    GetThreadLocalContext().SetGlobalOption(GetMutableGlobalOptions());
  }
  GetThreadLocalContext().SetSessionOption(options_);
  GetContext().SetSessionId(session_id_);
  domi::GetContext().train_flag = false;
  SetRtSocVersion();
}

void DFlowSessionImpl::UpdateThreadContext(uint32_t graph_id) {
  auto options = dflow_graph_manager_.GetGraphOptions(graph_id);
  if (options == nullptr) {
    GELOGW("graph level options is null.");
    UpdateThreadContext(std::map<std::string, std::string>{});
  } else {
    UpdateThreadContext(*options);
  }
}

void DFlowSessionImpl::SetRtSocVersion() const {
  auto &global_options_mutex = GetGlobalOptionsMutex();
  const std::lock_guard<std::mutex> lock(global_options_mutex);
  const auto &global_options = GetMutableGlobalOptions();
  auto it = global_options.find(ge::SOC_VERSION);
  if (it != global_options.end()) {
    rtError_t rt_ret = rtSetSocVersion(it->second.c_str());
    if (rt_ret != RT_ERROR_NONE) {
      GELOGW("Set soc version %s failed. ret:0x%X", it->second.c_str(), rt_ret);
    }
    GELOGI("Set soc version %s success.", it->second.c_str());
  }
}
}  // namespace ge
