/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <regex>
#include <sstream>
#include "graph/ge_context.h"
#include "common/compile_profiling/ge_call_wrapper.h"
#include "common/model/external_allocator_manager.h"
#include "graph/manager/graph_var_manager.h"
#include "graph/manager/mem_manager.h"
#include "graph/manager/active_memory_allocator.h"
#include "graph/load/graph_loader.h"
#include "graph/load/model_manager/model_manager.h"
#include "graph/load/model_manager/model_utils.h"
#include "hybrid/common/npu_memory_allocator.h"
#include "exec_runtime/execution_runtime.h"
#include "graph/utils/tensor_adapter.h"
#include "graph/execute/model_executor.h"
#include "dflow/inc/data_flow/model/graph_model.h"
namespace ge {
namespace {
constexpr uint8_t kNeverLoaded = 0U;
constexpr uint32_t kExecuteStreamNumPerModel = 1U;
const std::string kAttrNameIsDataFlowGraph = "_dflow_is_data_flow_graph";

bool IsNeedHeterogeneousLoad(const FlowModelPtr &flow_model) {
  if (ge::ExecutionRuntime::IsHeterogeneousHost()) {
    return true;
  }
  bool is_parallel_partitioned = false;
  if (AttrUtils::GetBool(flow_model->GetRootGraph(), ATTR_NAME_PARALLEL_SHARDED, is_parallel_partitioned) &&
      is_parallel_partitioned) {
    GELOGD("Root graph is parallel partitioned: %s", flow_model->GetRootGraph()->GetName().c_str());
    return true;
  }

  bool is_data_flow_graph = false;
  (void)AttrUtils::GetBool(flow_model->GetRootGraph(), kAttrNameIsDataFlowGraph, is_data_flow_graph);
  if (is_data_flow_graph) {
    GELOGD("Data flow graph is: %s", flow_model->GetRootGraph()->GetName().c_str());
    return true;
  }

  for (auto &pne_model_pair : flow_model->GetSubmodels()) {
    const auto pne_model = pne_model_pair.second;
    if ((pne_model != nullptr) &&
        AttrUtils::GetBool(pne_model->GetRootGraph(), ATTR_NAME_PARALLEL_SHARDED, is_parallel_partitioned) &&
        is_parallel_partitioned) {
      GELOGD("contains parallel partitioned subgraph: %s", pne_model->GetRootGraph()->GetName().c_str());
      return true;
    }
    if ((pne_model != nullptr) && (!pne_model->GetSubmodels().empty())) {
      return true;
    }
  }
  if (flow_model->GetSubmodels().size() > 1U) {
    return true;
  }
  return false;
}

ge::GeModelPtr GetGeModel(const std::shared_ptr<ge::PneModel> &pne_model) {
  auto graph_model = std::dynamic_pointer_cast<GraphModel>(pne_model);
  if (graph_model == nullptr) {
    return nullptr;
  }
  const auto ge_root_model = graph_model->GetGeRootModel();
  if (ge_root_model == nullptr) {
    return nullptr;
  }
  const auto &root_graph = ge_root_model->GetRootGraph();
  if (root_graph == nullptr) {
    return nullptr;
  }
  const auto &name_to_model = ge_root_model->GetSubgraphInstanceNameToModel();
  const auto it = name_to_model.find(root_graph->GetName());
  const GeModelPtr ge_model = (it != name_to_model.end()) ? it->second : nullptr;
  return ge_model;
}

bool IsSetOneDevice(const std::string &device_id_list_str) {
  const auto normalized = StringUtils::ReplaceAll(device_id_list_str, " ", "");
  if (normalized.empty()) {
    return false;
  }

  const std::regex remove_brackets(R"(\[?([0-9,]+)\]?)");
  std::smatch match_result;
  GE_CHK_BOOL_EXEC(std::regex_match(normalized, match_result, remove_brackets), return false,
                   "Invalid logical_device_id: %s", device_id_list_str.c_str());
  const auto id_list = StringUtils::Split(match_result.str(1), ',');
  if (id_list.size() == 1U) {
    return true;
  }
  return false;
}

bool IsOneDeviceSpmdDeployMode() {
  std::string mode;
  (void)GetContext().GetOption(OPTION_EXEC_MODEL_DEPLOY_MODE, mode);
  if (mode == kModelDeployModeSpmd) {
    GELOGI("Get deploy mode option value, %s = %s", OPTION_EXEC_MODEL_DEPLOY_MODE, mode.c_str());
    std::string device_id_list_str;
    (void)GetContext().GetOption(OPTION_EXEC_MODEL_DEPLOY_DEVICELIST, device_id_list_str);
    return IsSetOneDevice(device_id_list_str);
  }
  return false;
}

std::string ToString(const std::vector<FeatureMemoryPtr> &all_feature_mem) {
  std::stringstream ss;
  for (const auto &feature_mem : all_feature_mem) {
    ss << "[type: " << MemTypeUtils::ToString(feature_mem->GetType()) << ", size: " << feature_mem->GetSize()
       << ", is_fixed: " << feature_mem->IsFixed() << "]";
  }
  if (all_feature_mem.empty()) {
    return "[empty]";
  }
  return ss.str();
}

}  // namespace

///
/// @ingroup ge
/// @brief graph executor init
/// @param [in] options user config params
/// @return Status result of function
///
Status ModelExecutor::Initialize(const std::map<std::string, std::string> &options, const uint64_t session_id) {
  if (init_flag_) {
    GELOGW("ModelExecutor has already initialized.");
    return SUCCESS;
  }

  session_id_ = session_id;
  const auto var_manager = VarManager::Instance(session_id);
  GE_ASSERT_NOTNULL(var_manager);
  if (!ExecutionRuntime::IsHeterogeneousHost()) {
    size_t free_mem = 0U;
    size_t total_mem_size = 0U;
    GE_CHK_STATUS_RET_NOLOG(GetDeviceMemorySize(free_mem, total_mem_size));
    const Status status = var_manager->SetMemoryMallocSize(options, total_mem_size);
    if (status != SUCCESS) {
      GELOGE(status, "[Set][MemoryMallocSize] failed.");
      REPORT_CALL_ERROR("E19999", "VarManager SetMemoryMallocSize failed, InnerSession:%" PRIu64 ".", session_id_);
      return status;
    }
  } else {
    const Status status = var_manager->SetAllMemoryMaxValue(options);
    if (status != SUCCESS) {
      GELOGE(status, "[Set][MemoryMallocSize] failed.");
      REPORT_CALL_ERROR("E19999", "VarManager SetAllMemoryMaxValue failed, InnerSession:%" PRIu64 ".", session_id_);
      return status;
    }
  }

  thread_run_flag_.store(true);

  init_flag_ = true;
  return SUCCESS;
}

///
/// @ingroup ge
/// @brief graph executor finalize
/// @return Status result of function
///
Status ModelExecutor::Finalize() {
  if (!init_flag_) {
    GELOGW("ModelExecutor has not been initialized.");
    return SUCCESS;
  }

  StopQueue();
  if (run_thread_.joinable()) {
    run_thread_.join();
  }

  GELOGI("VarManager free var memory.");
  const auto var_manager = VarManager::Instance(session_id_);
  GE_ASSERT_NOTNULL(var_manager);
  (void)var_manager->FreeVarMemory();
  MemManager::Instance().FreeSessionMemory(session_id_);

  ModelManager::GetInstance().DestroyAicpuSession(session_id_);
  return SUCCESS;
}

Status ModelExecutor::GetDeviceMemorySize(size_t &free_mem, size_t &total_mem_size) {
  GE_CHK_RT_RET(rtSetDevice(static_cast<int32_t>(GetContext().DeviceId())));
  GE_CHK_RT_RET(rtMemGetInfoEx(RT_MEMORYINFO_HBM, &free_mem, &total_mem_size));
  if (total_mem_size == 0U) {
    GE_CHK_RT_RET(rtMemGetInfoEx(RT_MEMORYINFO_DDR, &free_mem, &total_mem_size));
  }
  GE_CHK_RT_RET(rtDeviceReset(static_cast<int32_t>(GetContext().DeviceId())));

  return SUCCESS;
}

void ModelExecutor::AddGraphNode(const GraphId graph_id, const GraphNodePtr &graph_node) {
  const std::lock_guard<std::mutex> lk(mutex_);
  graph_nodes_[graph_id] = graph_node;
}

void ModelExecutor::RemoveGraphNode(const GraphId graph_id) {
  const std::lock_guard<std::mutex> lk(mutex_);
  (void)graph_nodes_.erase(graph_id);
}

///
/// @ingroup ge
/// @brief Load mode for graph.
/// @param [in] FlowModel: root model of graph compiled.
/// @param [in] GraphNode: node of graph.
/// @return Status result of function
///
Status ModelExecutor::LoadGraph(const FlowModelPtr &flow_model, const GraphNodePtr &graph_node,
                                const rtStream_t stream) {
  GE_CHECK_NOTNULL(graph_node);
  GE_CHECK_NOTNULL(flow_model);
  auto het_var_manager = HeterogeneousVarManager::GetInstance(session_id_);
  if (het_var_manager != nullptr) {
    if (het_var_manager->IsSuspended(graph_node->GetGraphId())) {
      if (flow_model->GetSubmodels().empty()) {
        // suspended, and not built yet
        AddGraphNode(graph_node->GetGraphId(), graph_node);
        graph_node->SetLoaded();
        GELOGI("Record suspend graph successfully, graph_id = %u", graph_node->GetGraphId());
        return SUCCESS;
      }
      // suspended, and built already, load in original way
    } else {
      // non-suspended graph, try load pending suspended graph first
      GE_CHK_STATUS_RET_NOLOG(TryCompleteSuspendedGraph(*het_var_manager));
    }
  }

  if (flow_model->GetSubmodels().empty()) {
    return SUCCESS;
  }
  return ModelLoad(flow_model, graph_node, stream);
}

///
/// @ingroup ge
/// @brief Unload mode for graph.
/// @param [in] GeRootModel: root model of graph compiled.
/// @param [in] graph_id: graph identifier.
/// @return Status result of function
///
Status ModelExecutor::UnloadGraph(const FlowModelPtr &flow_model, const uint32_t graph_id) {
  GE_CHECK_NOTNULL(flow_model);
  GE_CHK_RT_RET(rtSetDevice(static_cast<int32_t>(GetContext().DeviceId())));
  RemoveGraphNode(graph_id);
  const auto het_var_manager = HeterogeneousVarManager::GetInstance(session_id_);
  if ((het_var_manager != nullptr) && (het_var_manager->IsSuspended(graph_id))) {
    const Status ret = het_var_manager->UnloadGraph(graph_id, &UnloadModel);
    GE_CHK_RT_RET(rtDeviceReset(static_cast<int32_t>(GetContext().DeviceId())));
    GE_CHK_STATUS_RET(ret, "Failed to unload suspended models, graph_id = %u", graph_id);
    return SUCCESS;
  }
  const Status ret = UnloadModel(flow_model, graph_id);
  if (ret != SUCCESS) {
    GELOGW("[GraphExecutor] unload model failed, graph_id=%u.", graph_id);
  }

  GE_CHK_RT_RET(rtDeviceReset(static_cast<int32_t>(GetContext().DeviceId())));
  return ret;
}

Status ModelExecutor::UnloadModel(const FlowModelPtr &flow_model, const uint32_t graph_id) {
  if (ModelManager::GetInstance().IsHeterogeneous(flow_model->GetModelId())) {
    const auto ret = GraphLoader::UnloadModel(flow_model->GetModelId());
    return ret;
  }

  for (auto &pne_model_pair : flow_model->GetSubmodels()) {
    const auto pne_model = pne_model_pair.second;
    if (pne_model != nullptr) {
      auto graph_model = std::dynamic_pointer_cast<GraphModel>(pne_model);
      if (graph_model == nullptr) {
        (void)GraphLoader::UnloadModel(pne_model->GetModelId());
      } else {
        const auto ge_root_model = graph_model->GetGeRootModel();
        // GeRootModel process
        for (const uint32_t &model_id : ge_root_model->GetAllModelId()) {
          GELOGI("Unload model %u.", model_id);
          GE_CHK_STATUS_RET(GraphLoader::UnloadModel(model_id),
                            "[GraphExecutor] unload model failed, modelId=%u, graphId=%u.",
                            model_id, graph_id);
        }
        GE_ASSERT_SUCCESS(FreeFixedFeatureMemoryIfNeed(ge_root_model));
      }
    }
  }

  return SUCCESS;
}

Status ModelExecutor::UnloadPneModel(const uint32_t model_id, const uint64_t session_id, const uint32_t graph_id) {
  const auto model = ModelManager::GetInstance().GetModel(model_id);
  if ((model != nullptr) && (model->GetAsyncMode())) {
    GELOGI("Unload model, async mode, start to synchronize stream before unload model, modelId[%u]", model_id);
    (void)rtStreamSynchronize(model->GetModelExecuteStream());
    GELOGI("Unload model, async mode, synchronize stream finished.");
  }
  if (ModelManager::GetInstance().DestroyAicpuKernel(session_id, model_id, 0U) != SUCCESS) {
    GELOGW("[GraphExecutor:] destroy aicpu kernel failed when unload model, modelId=%u, graphId=%u.", model_id,
           graph_id);
  }

  GE_CHK_STATUS_RET(GraphLoader::UnloadModel(model_id), "[GraphExecutor:] unload model failed, modelId=%u, graphId=%u.",
                    model_id, graph_id);

  GEEVENT("UnloadGraph[%u], model[%u] success.", graph_id, model_id);
  return SUCCESS;
}

void ModelExecutor::StopQueue() {
  thread_run_flag_.store(false);
  run_args_q_.Stop();
}

void ModelExecutor::ReturnError(const RunAsyncCallback &callback, const Status ret, const std::string &log_info) const {
  GELOGE(ret, "%s.", log_info.c_str());
  if (callback != nullptr) {
    std::vector<Tensor> outputs;
    callback(ret, outputs);
  }
}

///
/// @ingroup ge
/// @brief Push model execution params to queue.
/// @param [in] RunArgs of for model execution.
/// @return Status result of function
///
Status ModelExecutor::PushRunArgs(const std::shared_ptr<RunArgs> &args) {
  return run_args_q_.Push(args) ? SUCCESS : FAILED;
}

void ModelExecutor::RunThread() {
  SET_THREAD_NAME(pthread_self(), "ge_mdlexecrun");
  ErrorManager::GetInstance().SetStage(error_message::kModelExecute, error_message::kModelExecute);
  if (mmSetCurrentThreadName("GE_Run") != EN_OK) {
    GELOGW("Set thread name failed.");
  }

  GELOGI("[RunThread] GE_Run start");
  while (thread_run_flag_) {
    std::shared_ptr<RunArgs> args;
    if (!run_args_q_.Pop(args)) {
      continue;
    }

    GELOGI("[RunThread] run graph async start, graph_id:%u.", args->graph_id);
    GE_MAKE_GUARD(args, [args]() { args->graph_node->Unlock(); });
    ErrorManager::GetInstance().SetErrorContext(args->error_context);
    GetContext().SetSessionId(args->session_id);
    GetThreadLocalContext() = args->context;
    bool is_continue = false;
    if (HandleHetVarInit(args, is_continue) != SUCCESS) {
      ReturnError(args->callback, FAILED, "Handle heterogeneous var initialization failed, thread exit.");
      continue;
    }
    if (is_continue) {
      GELOGI("graph [%u] is suspended, return success", args->graph_id);
      std::vector<Tensor> outputs;
      args->callback(SUCCESS, outputs);
      args->graph_node->SetRunFlag(false);
      continue;
    }

    FlowModelPtr flow_model = args->graph_node->GetFlowModel();
    if ((flow_model == nullptr) || flow_model->GetSubmodels().empty()) {
      ReturnError(args->callback, PARAM_INVALID, "flow_model is invalid, thread exit.");
      continue;
    }
    Status ret = SUCCESS;
    args->graph_node->UpdateLoadFlag();
    if (!args->graph_node->GetLoadFlag()) {
      ErrorManager::GetInstance().SetStage(error_message::kModelLoad, error_message::kModelLoad);
      args->graph_node->SetAsync(true);
      ret = ModelLoad(flow_model, args->graph_node);
      if (ret != SUCCESS) {
        ReturnError(args->callback, ret, "LoadGraphAsync failed, thread exit.");
        continue;
      }
      GELOGI("LoadGraph[%u], model[%u] success and set LoadFlag to true.", args->graph_node->GetGraphId(),
             flow_model->GetModelId());
    }

    ErrorManager::GetInstance().SetStage(error_message::kModelExecute, error_message::kModelExecute);
    const auto model_id = flow_model->GetModelId();
    // callback should have same life with shared_args
    // input should release when callback is called
    const auto wrapper_callback = [args](Status status, std::vector<ge::Tensor> &outputs) mutable {
      args->callback(status, outputs);
      args->input_tensor.clear();
    };

    if (ModelManager::GetInstance().IsHeterogeneous(model_id)) {
      GELOGD("Execute by HeterogeneousModelExecutor, graph id = %u, model_id = %u", args->graph_id, model_id);
      const auto executor = ModelManager::GetInstance().GetHeterogeneousModelExecutor(model_id);
      if (executor != nullptr) {
        ret = executor->ExecuteAsync(args->graph_id, args->input_tensor, wrapper_callback);
      }
    } else {
      auto graph_model = std::dynamic_pointer_cast<GraphModel>(flow_model->GetSubmodels().begin()->second);
      if (graph_model != nullptr) {
        const auto ge_root_model = graph_model->GetGeRootModel();
        ret = graph_executor_.ExecuteGraphAsync(ge_root_model, args);
      }
    }
    args->graph_node->SetRunFlag(false);
    if (ret != SUCCESS) {
      ReturnError(args->callback, ret, "ExecuteGraphAsync failed, thread exit.");
      continue;
    }
    GELOGI("[GraphExecutor] Run graph async success, graph_id=%u.", args->graph_id);
  }
  GELOGI("[RunThread] GE_Run end");
}

///
/// @ingroup ge
/// @brief Run graph for synchronize model.
/// @param [in] graph_node: node of graph.
/// @param [in] graph_id: graph identifier.
/// @param [in] inputs: input data for the graph running.
/// @param [out] outputs: output data of the graph running
/// @return Status result of function
///
Status ModelExecutor::RunGraph(const GraphNodePtr &graph_node, const GraphId graph_id,
                               const std::vector<GeTensor> &inputs, std::vector<GeTensor> &outputs) {
  const auto &flow_model = graph_node->GetFlowModel();
  const bool has_model = (flow_model != nullptr) && (!flow_model->GetSubmodels().empty());
  auto het_var_manager = HeterogeneousVarManager::GetInstance(session_id_);
  if ((het_var_manager != nullptr) && het_var_manager->IsSuspended(graph_id) && (!has_model)) {
    GELOGD("graph [%u] was suspended, record init operation", graph_id);
    GE_CHK_STATUS_RET(het_var_manager->RecordInitOp(graph_id, inputs), "failed to record init operation.");
    GELOGD("graph is handled by het var executor, graph_id = %u", graph_id);
    graph_node->SetRunFlag(false);
    return SUCCESS;
  }

  if (!has_model) {
    GELOGW("ge_root_model is null, graph_id:%u", graph_id);
    return FAILED;
  }

  Status ret = SUCCESS;
  const auto model_id = flow_model->GetModelId();
  if (ModelManager::GetInstance().IsHeterogeneous(model_id)) {
    GELOGI("[ExecuteGraph] SyncExecuteModel via heterogeneous model executor, modelId=%u", model_id);
    ret = ModelManager::GetInstance().ExecuteHeterogeneousModel(graph_id, model_id, inputs, outputs);
  } else {
    auto graph_model = std::dynamic_pointer_cast<GraphModel>(flow_model->GetSubmodels().begin()->second);
    GE_CHECK_NOTNULL(graph_model);
    const auto ge_root_model = graph_model->GetGeRootModel();
    GE_CHECK_NOTNULL(ge_root_model);
    ret = graph_executor_.ExecuteGraph(graph_id, ge_root_model, inputs, outputs);
  }
  graph_node->SetRunFlag(false);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Execute][Graph] failed, graph_id = %u.", graph_id);
  }
  return ret;
}

///
/// @ingroup ge
/// @brief Run graph for synchronize model.
/// @param [in] graph_node: node of graph.
/// @param [in] graph_id: graph identifier.
/// @param [in] inputs: input data for the graph running.
/// @param [out] outputs: output data of the graph running
/// @return Status result of function
///
Status ModelExecutor::RunGraphDistribute(const GraphNodePtr &graph_node, const GraphId graph_id,
                                         const std::map<int32_t, std::vector<Tensor>> &device_to_inputs,
                                         std::map<int32_t, std::vector<Tensor>> &device_to_outputs) {
  const auto &flow_model = graph_node->GetFlowModel();
  GE_ASSERT_TRUE((flow_model != nullptr) && (!flow_model->GetSubmodels().empty()), "ge_root_model is null, graph_id:%u",
                 graph_id);

  const auto model_id = flow_model->GetModelId();
  if (ModelManager::GetInstance().IsHeterogeneous(model_id)) {
    GE_ASSERT_SUCCESS(
        ModelManager::GetInstance().ExecuteHeterogeneousModel(graph_id, model_id, device_to_inputs, device_to_outputs));
  } else {
    auto graph_model = std::dynamic_pointer_cast<GraphModel>(flow_model->GetSubmodels().begin()->second);
    GE_CHECK_NOTNULL(graph_model);
    const auto ge_root_model = graph_model->GetGeRootModel();
    GE_CHECK_NOTNULL(ge_root_model);
    GE_ASSERT_TRUE(((device_to_inputs.size() == 1UL) && (device_to_inputs.find(-1) != device_to_inputs.cend())),
                   "Input check valid, only support the size of device_to_inputs is 1 and key is -1");
    std::vector<GeTensor> ge_inputs;
    std::vector<GeTensor> ge_outputs;
    for (const auto &item : device_to_inputs.at(-1)) {
      ge_inputs.emplace_back(TensorAdapter::AsGeTensor(item));
    }
    GE_ASSERT_SUCCESS(graph_executor_.ExecuteGraph(graph_id, ge_root_model, ge_inputs, ge_outputs));
    for (const auto &item : ge_outputs) {
      device_to_outputs[-1].emplace_back(TensorAdapter::AsTensor(item));
    }
  }
  graph_node->SetRunFlag(false);
  return SUCCESS;
}

///
/// @ingroup ge
/// @brief Run graph for NN synchronize model.
/// @param [in] graph_node: node of graph.
/// @param [in] graph_id: graph identifier.
/// @param [in] stream: Stream for model running.
/// @param [in] inputs: input data for the graph running.
/// @param [out] outputs: output data of the graph running
/// @return Status result of function
///
Status ModelExecutor::RunGraphWithStream(const GraphNodePtr &graph_node, const GraphId graph_id,
                                         rtStream_t const stream, const std::vector<GeTensor> &inputs,
                                         std::vector<GeTensor> &outputs) {
  if ((graph_node->GetFlowModel() == nullptr) || (graph_node->GetFlowModel()->GetSubmodels().empty())) {
    GELOGW("ge_root_model is null, graph_id:%u", graph_id);
    return FAILED;
  }

  const auto graph_model = std::dynamic_pointer_cast<GraphModel>(graph_node->GetFlowModel()->GetSubmodels().begin()->second);
  GE_CHECK_NOTNULL(graph_model);
  const auto ge_root_model = graph_model->GetGeRootModel();
  const auto ret = graph_executor_.ExecuteGraphWithStream(stream, graph_node, ge_root_model, inputs, outputs);
  graph_node->SetRunFlag(false);
  graph_node->SetIsSpecificStream(false);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Execute][Graph] With Stream failed, graph id = %u, stream = %p.", graph_id, stream);
    return ret;
  }
  return SUCCESS;
}

Status ModelExecutor::ExecuteGraphWithStream(const GraphNodePtr &graph_node, const GraphId graph_id,
                                         rtStream_t const stream, const std::vector<gert::Tensor> &inputs,
                                         std::vector<gert::Tensor> &outputs) {
  if ((graph_node->GetFlowModel() == nullptr) || (graph_node->GetFlowModel()->GetSubmodels().empty())) {
    GELOGW("ge_root_model is null, graph_id:%u", graph_id);
    return FAILED;
  }
  const auto graph_model =
      std::dynamic_pointer_cast<GraphModel>(graph_node->GetFlowModel()->GetSubmodels().begin()->second);
  GE_CHECK_NOTNULL(graph_model);
  auto ge_root_model = graph_model->GetGeRootModel();
  GE_CHECK_NOTNULL(ge_root_model);
  auto model_id = ge_root_model->GetModelId();
  const auto ret = ModelManager::GetInstance().ExecuteModelWithStreamAsync(model_id, graph_node, inputs,
    outputs, stream);
  graph_node->SetRunFlag(false);
  graph_node->SetIsSpecificStream(false);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Execute][Graph] With Stream failed, graph id = %u, stream = %p.", graph_id, stream);
    return ret;
  }
  return SUCCESS;
}

Status ModelExecutor::UpdateFeatureMemoryBase(const GraphNodePtr &graph_node, const uintptr_t mem_base,
                                              const size_t size) {
  const auto graph_id = graph_node->GetGraphId();
  const auto &flow_model = graph_node->GetFlowModel();
  GE_ASSERT_NOTNULL(flow_model);
  GE_ASSERT(!flow_model->GetSubmodels().empty());
  auto graph_model = std::dynamic_pointer_cast<GraphModel>(flow_model->GetSubmodels().begin()->second);
  GE_ASSERT_NOTNULL(graph_model);
  const auto &ge_root_model = graph_model->GetGeRootModel();
  GE_ASSERT_NOTNULL(ge_root_model);
  const auto model_id = ge_root_model->GetModelId();
  GE_ASSERT_SUCCESS(ModelManager::GetInstance().UpdateFeatureMemoryBase(model_id, mem_base, size),
                    "Failed to update feature memory base, graph_id = %u, model_id = %u", graph_id, model_id);
  return SUCCESS;
}

/*
 * 5种不申请fix优先内存的情况：
 * 1.动态图，不在这里申请，在init图中申请
 * 2.fix优先内存size为0，fixed_feature_mem->GetSize() == 0U
 * 3.用户设置了feature memory base，user_has_set_feature_memory_base为true
 * 4.用户关闭GE申请fix优先内存。GeRootModel::IsNeedMallocFixedFeatureMemByType
 * 5.没有配置staticMemoryPolicy=4/2，也没有配置了OPTION_FEATURE_BASE_REFRESHABLE=1
 *
 * 2种申请fix优先内存的情况：
 * 1.配置了staticMemoryPolicy=4/2，一定要申请fix优先内存。如果注册了外置allocator，用外置allocator申请；
 *   如果没注册，使用Session级内存池，图间共用fix优先内存。
 * 2.没有配置staticMemoryPolicy=4/2，但是配置了OPTION_FEATURE_BASE_REFRESHABLE=1，申请fix优先内存。
 *   如果注册了外置allocator，就用外置allocator，否则用普通的内存分配器。
 */
Status ModelExecutor::MallocFixedFeatureMemoryIfNeed(const GraphNodePtr &graph_node,
                                                     const GeRootModelPtr &ge_root_model,
                                                     const rtStream_t stream) const {
  if (!ge_root_model->IsNeedMallocFixedFeatureMem()) {
    return SUCCESS;
  }

  std::vector<FeatureMemoryPtr> all_feature_mem;
  size_t hbm_fixed_size;
  GE_ASSERT_SUCCESS(ge_root_model->GetSummaryFeatureMemory(all_feature_mem, hbm_fixed_size),
                    "get summary feature memory failed, graph_id: %s", ge_root_model->GetModelName().c_str());
  (void)hbm_fixed_size;
  GELOGI("graph[%s] all fixed_feature_memory info: %s",
         ge_root_model->GetModelName().c_str(), ToString(all_feature_mem).c_str());
  for (const auto &fixed_feature_mem : all_feature_mem) {
    if (!fixed_feature_mem->IsFixed() || (fixed_feature_mem->GetSize() == 0U)) {
      continue;
    }
    const bool user_has_set_feature_memory_base = (fixed_feature_mem->GetType() == MemoryType::MEMORY_TYPE_DEFAULT) &&
                                                  graph_node->IsAppRefreshFeatureMemory() &&
                                                  (graph_node->GetFeatureMemoryBase().first != nullptr);
    if (user_has_set_feature_memory_base) {
      GELOGI("user has set feature memory base, no need to malloc fixed_feature_memory");
      continue;
    }
    rtMemType_t rt_mem_type;
    GE_ASSERT_SUCCESS(MemTypeUtils::ExternalMemTypeToRtMemType(fixed_feature_mem->GetType(), rt_mem_type));
    if (!ge_root_model->IsNeedMallocFixedFeatureMemByType(rt_mem_type)) {
      GELOGI("no need to malloc fixed_feature_memory base, type:%s", MemTypeUtils::ToString(rt_mem_type).c_str());
      continue;
    }

    GE_ASSERT_SUCCESS(MallocByDiffAllocator(session_id_, stream, fixed_feature_mem, rt_mem_type, ge_root_model));
  }
  return SUCCESS;
}

Status ModelExecutor::MallocByDiffAllocator(const uint64_t session_id,
                                            const rtStream_t stream,
                                            const FeatureMemoryPtr &fixed_feature_mem,
                                            const rtMemType_t rt_mem_type,
                                            const GeRootModelPtr &ge_root_model) {
  void *addr = nullptr;
  MemBlock *block = nullptr;
  AllocatorPtr external_allocator = ExternalAllocatorManager::GetExternalAllocator(stream);
  if ((external_allocator!= nullptr) && (fixed_feature_mem->GetType() == MemoryType::MEMORY_TYPE_DEFAULT)) {
    block = external_allocator->Malloc(fixed_feature_mem->GetSize());
    GE_ASSERT_NOTNULL(block, "malloc %zu bytes failed using external allocator", fixed_feature_mem->GetSize());
    addr = block->GetAddr();
    GE_ASSERT_NOTNULL(addr, "malloc %zu bytes failed using external allocator", fixed_feature_mem->GetSize());
    GELOGI("malloc %zu bytes success using external allocator", addr, fixed_feature_mem->GetSize());
    (void)ge_root_model->MutableFixedFeatureMemory().insert(
        {rt_mem_type, {rt_mem_type, addr, fixed_feature_mem->GetSize(), false, true, false, 0, block}});
    return SUCCESS;
  }

  if (VarManager::IsGeUseExtendSizeMemory(false)) {
    auto session_allocator = SessionMemAllocator<FixedBaseExpandableAllocator>::Instance().
        GetMemAllocator(session_id, GetContext().DeviceId(), rt_mem_type);
    GE_ASSERT_NOTNULL(session_allocator);
    GE_CHK_RT_RET(rtSetDevice(static_cast<int32_t>(GetContext().DeviceId())));
    const auto mem_block = session_allocator->Malloc(fixed_feature_mem->GetSize());
    GE_CHK_RT_RET(rtDeviceReset(static_cast<int32_t>(GetContext().DeviceId())));
    if ((mem_block != nullptr) && (mem_block->GetAddr() != nullptr)) {
      (void)ge_root_model->MutableFixedFeatureMemory().insert(
          {rt_mem_type, {rt_mem_type, mem_block->GetAddr(), fixed_feature_mem->GetSize(), false, true, true,
                         session_id, mem_block}});
      GELOGI("get fixed_feature_memory success, type: %s, addr: %p, size: %zu, session_id: %llu, using session"
          " allocator", MemTypeUtils::ToString(rt_mem_type).c_str(), mem_block->GetAddr(), fixed_feature_mem->GetSize(),
          session_id);
      return SUCCESS;
    } else {
      // 有些版本DRV不支持预留虚拟内存，需要再使用普通allocator申请内存
      GELOGW("malloc %zu bytes failed using inner session allocator", fixed_feature_mem->GetSize());
    }
  }

  const std::string purpose = MemTypeUtils::ToString(rt_mem_type) + " fixed feature base";
  auto &mem_instance = MemManager::Instance().MemInstance(rt_mem_type);
  GE_CHK_RT_RET(rtSetDevice(static_cast<int32_t>(GetContext().DeviceId())));
  addr = mem_instance.MallocMemory(purpose,
                                   fixed_feature_mem->GetSize(), GetContext().DeviceId());
  GE_CHK_RT_RET(rtDeviceReset(static_cast<int32_t>(GetContext().DeviceId())));
  GE_ASSERT_NOTNULL(addr, "malloc %zu bytes failed using inner allocator", fixed_feature_mem->GetSize());
  GELOGI("malloc fixed_feature_memory success, type: %s, addr: %p, size: %zu",
         MemTypeUtils::ToString(rt_mem_type).c_str(), addr, fixed_feature_mem->GetSize());
  (void)ge_root_model->MutableFixedFeatureMemory().insert(
      {rt_mem_type, {rt_mem_type, addr, fixed_feature_mem->GetSize(), false, true, false, 0, block}});
  return SUCCESS;
}

Status ModelExecutor::FreeFixedFeatureMemoryIfNeed(const GeRootModelPtr &ge_root_model) {
  auto &all_fixed_mems = ge_root_model->MutableFixedFeatureMemory();
  for (auto iter = all_fixed_mems.begin(); iter != all_fixed_mems.end();) {
    if (!iter->second.ge_alloc) {
      ++iter;
      continue;
    }
    if (iter->second.block != nullptr) {
      iter->second.block->Free();
      if (iter->second.is_session_allocator) {
        GELOGI("free fixed_feature_memory by session allocator, %s", iter->second.ToString().c_str());
      } else {
        GELOGI("free fixed_feature_memory by external allocator success, addr: %p, size: %zu",
               iter->second.addr, iter->second.size);
      }
    } else {
      auto &mem_instance = MemManager::Instance().MemInstance(iter->second.type);
      GE_CHK_RT_RET(rtSetDevice(static_cast<int32_t>(GetContext().DeviceId())));
      GE_ASSERT_SUCCESS(mem_instance.FreeMemory(iter->second.addr, GetContext().DeviceId()));
      GE_CHK_RT_RET(rtDeviceReset(static_cast<int32_t>(GetContext().DeviceId())));
      GELOGI("free fixed_feature_memory by inner allocator success, %s", iter->second.ToString().c_str());
    }
    iter = all_fixed_mems.erase(iter);
  }
  return SUCCESS;
}

Status ModelExecutor::ModelLoad(const FlowModelPtr &flow_model, const GraphNodePtr &graph_node,
                                const rtStream_t stream) {
  Status ret;
  uint32_t model_id = INVALID_MODEL_ID;
  if (IsNeedHeterogeneousLoad(flow_model)) {
    if (IsOneDeviceSpmdDeployMode()) {
      (void)CheckAndReleaseMemory(flow_model, graph_node);
    }
    ret = FlowModelLoad(flow_model, graph_node);
  } else {
    auto graph_model = std::dynamic_pointer_cast<GraphModel>(flow_model->GetSubmodels().begin()->second);
    GE_CHECK_NOTNULL(graph_model);
    const auto ge_root_model = graph_model->GetGeRootModel();
    GE_CHECK_NOTNULL(ge_root_model);
    const auto root_graph = ge_root_model->GetRootGraph();
    bool is_unknown_shape = false;
    GE_CHK_STATUS_RET(ge_root_model->CheckIsUnknownShape(is_unknown_shape));
    if (!is_unknown_shape) {
      GE_CHK_STATUS_RET(CheckAndReleaseMemory(flow_model, graph_node));
      GE_CHK_STATUS_RET(CheckAndReleaseStream(flow_model, graph_node));
      GE_CHK_STATUS_RET(CheckAndReleaseEvent(flow_model, graph_node));
    }

    // 申请fix feature内存
    GE_ASSERT_SUCCESS(MallocFixedFeatureMemoryIfNeed(graph_node, ge_root_model, stream));

    if (!graph_node->IsAsync()) {
      ge_root_model->SetIsSpecificStream(graph_node->IsSpecificStream());
    }

    GE_TIMESTAMP_START(LoadModelOnline);
    std::vector<NamedAttrs> deploy_info;
    if (AttrUtils::GetListNamedAttrs(root_graph, ATTR_NAME_DEPLOY_INFO, deploy_info) && (!deploy_info.empty())) {
      ret = GraphLoader::MultiLoadModelOnline(ge_root_model, graph_node, deploy_info);
    } else {
      ret = GraphLoader::LoadModelOnline(model_id, ge_root_model, graph_node, GetContext().DeviceId(),
                                         ErrorManager::GetInstance().GetErrorManagerContext(),
                                         std::numeric_limits<int64_t>::max(), stream);
    }
    GE_TIMESTAMP_EVENT_END(LoadModelOnline, "GraphLoader::LoadModelOnline");
  }
  if (ret != SUCCESS) {
    if (!IsNeedHeterogeneousLoad(flow_model)) {
      auto graph_model = std::dynamic_pointer_cast<GraphModel>(flow_model->GetSubmodels().begin()->second);
      GE_CHECK_NOTNULL(graph_model);
      const auto ge_root_model = graph_model->GetGeRootModel();
      if (ge_root_model != nullptr) {
        (void)FreeFixedFeatureMemoryIfNeed(ge_root_model);
      }
    }
    GELOGE(ret, "[Load][ModelOnline] Failed, model_id:%u", model_id);
    graph_node->SetRunFlag(false);
    return ret;
  }
  graph_node->SetLoaded();
  AddGraphNode(graph_node->GetGraphId(), graph_node);
  return SUCCESS;
}

void ModelExecutor::ReleaseFlowModelMemory(const GraphNodePtr &loaded_graph_node) const {
  const uint32_t model_id = loaded_graph_node->GetFlowModel()->GetModelId();
  const auto &heterogeneous_executor = ModelManager::GetInstance().GetHeterogeneousModelExecutor(model_id);
  if (heterogeneous_executor != nullptr) {
    (void)heterogeneous_executor->SynchronizeFlowModel();
    const uint32_t graph_id = loaded_graph_node->GetGraphId();
    if (GraphLoader::UnloadModel(model_id) != SUCCESS) {
      GELOGW("[GraphExecutor:] unload model failed, modelId=%u, graphId=%u.", model_id, graph_id);
    }
    GELOGI("UnloadGraph[%u], model[%u] success.", graph_id, model_id);
  }
}

bool ModelExecutor::ReleaseMemory(const FlowModelPtr &current_flow_model, const GraphNodePtr &loaded_graph_node) const {
  auto graph_model =
      std::dynamic_pointer_cast<GraphModel>(loaded_graph_node->GetFlowModel()->GetSubmodels().begin()->second);
  if (graph_model == nullptr) {
    return false;
  }
  const auto loaded_model = graph_model->GetGeRootModel();
  if (loaded_model == nullptr) {
    return false;
  }

  // unload model not release
  bool is_unknown_shape = false;
  (void)loaded_model->CheckIsUnknownShape(is_unknown_shape);
  if (is_unknown_shape) {
    return false;
  }

  // unload static shape model
  const auto current_ge_model = GetGeModel(current_flow_model->GetSubmodels().begin()->second);
  if (current_ge_model == nullptr) {
    return false;
  }

  int64_t value = 0;
  uint64_t session_id =
      AttrUtils::GetInt(current_ge_model, MODEL_ATTR_SESSION_ID, value) ? static_cast<uint64_t>(value) : 0U;
  GEEVENT("Start to release static model memory.");
  const auto &model_ids = loaded_model->GetAllModelId();
  const uint32_t graph_id = loaded_graph_node->GetGraphId();

  // 如果model中包含有hccl task，不做卸载
  for (const auto &model_id : model_ids) {
    const auto &model = ModelManager::GetInstance().GetModel(model_id);
    if ((model != nullptr) && (model->HasHcclTask())) {
      GELOGI("Cannot unload graph[%u], model[%u] which has hccl task.", graph_id, model_id);
      return false;
    }
  }

  for (const auto &model_id : model_ids) {
    uint64_t max_memory_size = 0U;
    Status result = ModelManager::GetInstance().GetMaxUsedMemory(model_id, max_memory_size);
    if (result != SUCCESS) {
      continue;
    }
    GELOGI("try to UnloadGraph[%u], model[%u] which MaxUsedMemory[%" PRIu64 "].", graph_id, model_id, max_memory_size);
    if (model_ids.size() > 1U) {
      result = current_ge_model->GetSessionId(model_id, session_id);
      if (result != SUCCESS) {
        GELOGW("[GraphExecutor:] get session failed when dynamic memory, modelId=%u, graphId=%u.", model_id, graph_id);
        continue;
      }
    }

    (void)UnloadPneModel(model_id, session_id, graph_id);
  }
  return true;
}

bool ModelExecutor::ReleaseModel(const FlowModelPtr &current_flow_model, const GraphNodePtr &loaded_graph_node) const {
  auto graph_model =
      std::dynamic_pointer_cast<GraphModel>(loaded_graph_node->GetFlowModel()->GetSubmodels().begin()->second);
  if (graph_model == nullptr) {
    return false;
  }
  const auto loaded_model = graph_model->GetGeRootModel();
  if (loaded_model == nullptr) {
    return false;
  }

  const auto current_ge_model = GetGeModel(current_flow_model->GetSubmodels().begin()->second);
  if (current_ge_model == nullptr) {
    return false;
  }
  const auto &model_ids = loaded_model->GetAllModelId();
  const uint32_t graph_id = loaded_graph_node->GetGraphId();

  // 如果model中包含有hccl task，不做卸载
  for (const auto &model_id : model_ids) {
    const auto &davinci_model = ModelManager::GetInstance().GetModel(model_id);
    if ((davinci_model != nullptr) && (davinci_model->HasHcclTask())) {
      GELOGI("Cannot unload graph[%u], model[%u] which has hccl task.", graph_id, model_id);
      return false;
    }
  }

  for (const auto &model_id : model_ids) {
    const auto &davinci_model = ModelManager::GetInstance().GetModel(model_id);
    if (davinci_model == nullptr) {
      continue;
    }
    GELOGI("Unload graph[%u], model[%u] which stream num[%" PRIu64 "] event num[%" PRIu64 "].",
           graph_id, model_id, davinci_model->GetAllStreamNum(), davinci_model->GetEventList().size());

    if (davinci_model->GetAsyncMode()) {
      (void)rtStreamSynchronize(davinci_model->GetModelExecuteStream());
      GELOGI("Unload model, async mode, synchronize stream finished.");
    }

    (void)GraphLoader::UnloadModel(model_id);
    GEEVENT("Unload graph[%u], model[%u] finished.", graph_id, model_id);
  }
  loaded_model->ClearAllModelId();

  return true;
}

Status ModelExecutor::GetMemoryInfo(size_t &free) {
  size_t total_mem = 0U;
  size_t free_mem = 0U;
  GE_CHK_STATUS_RET_NOLOG(GetDeviceMemorySize(free_mem, total_mem));

  const size_t limited_max_size = static_cast<size_t>(static_cast<float64_t>(total_mem) * kMaxMemorySizeRatio);
  free = ((free_mem + limited_max_size) > total_mem) ? (free_mem + limited_max_size - total_mem) : 0U;
  GELOGI("GetMemoryInfo free[%zu], total[%zu], limited_max_size[%zu], return free[%zu]",
         free_mem, total_mem, limited_max_size, free);
  return SUCCESS;
}

Status ModelExecutor::GetMemorySizeAfterReuse(const std::vector<GeModelPtr> &ge_models, const GraphNodePtr &graph_node,
                                              int64_t &sum_size, bool &reuse) const {
  auto mem_instance =
      SessionMemAllocator<ActiveMemoryAllocator>::Instance().GetMemAllocator(session_id_, GetContext().DeviceId());
  GE_ASSERT_NOTNULL(mem_instance);
  const int64_t malloced_feature_mem_size = mem_instance->MemorySize();
  const bool is_reuse_zero_copy_memory = ModelUtils::IsReuseZeroCopyMemory();

  int64_t total_non_zero_copy_mem_size = 0;
  int64_t total_weight_size = 0;
  for (const auto &ge_model : ge_models) {
    int64_t value = 0;
    const int64_t memory_size = AttrUtils::GetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, value) ? value : 0;
    const int64_t weight_size = AttrUtils::GetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, value) ? value : 0;
    const int64_t zero_copy_size = AttrUtils::GetInt(ge_model, ATTR_MODEL_ZERO_COPY_MEMORY_SIZE, value) ? value : 0;
    int64_t non_zero_copy_mem_size = memory_size;
    if (is_reuse_zero_copy_memory) {
      if (memory_size < zero_copy_size) {
            REPORT_CALL_ERROR("E19999", "total mem size[%" PRId64 "] is less than zero copy size[%" PRId64 "] ",
                              memory_size, zero_copy_size);
        GELOGE(FAILED, "[Check] failed, total mem size[%" PRId64 "] is less than zero copy size[%" PRId64 "]",
               memory_size, zero_copy_size);
        return FAILED;
      }
      non_zero_copy_mem_size = memory_size - zero_copy_size;
    }
    GE_CHK_STATUS_RET(CheckInt64AddOverflow(total_non_zero_copy_mem_size, non_zero_copy_mem_size),
                      "total_non_zero_copy_mem_size[%" PRId64 "] and non_zero_copy_mem_size[%" PRId64
                      "] will overflow after add",
                      total_non_zero_copy_mem_size, non_zero_copy_mem_size);
    GE_CHK_STATUS_RET(CheckInt64AddOverflow(total_weight_size, weight_size),
                      "total_weight_size[%" PRId64 "] and weight_size[%" PRId64 "] will overflow after add",
                      total_weight_size, weight_size);
    total_non_zero_copy_mem_size += non_zero_copy_mem_size;
    total_weight_size += weight_size;
    GELOGI(
        "Graph[%u] non_zero_copy_mem_size[%" PRId64 "], memory_size[%" PRId64 "], zero_copy_size[%" PRId64 "], "
        "is_reuse_zero_copy_memory[%d], weight_size[%" PRId64 "], Device[%u]",
        graph_node->GetGraphId(), non_zero_copy_mem_size, memory_size, zero_copy_size,
        static_cast<int32_t>(is_reuse_zero_copy_memory), weight_size, GetContext().DeviceId());
  }

  if (total_non_zero_copy_mem_size <= malloced_feature_mem_size) {
    reuse = true;
  }
  GE_CHK_STATUS_RET(CheckInt64AddOverflow(total_weight_size, total_non_zero_copy_mem_size),
                    "total_weight_size[%" PRId64 "] and total_non_zero_copy_mem_size[%" PRId64
                    "] will overflow after add", total_weight_size, total_non_zero_copy_mem_size);
  sum_size = total_weight_size + (reuse ? 0 : total_non_zero_copy_mem_size - malloced_feature_mem_size);

  GELOGI("Graph[%u] reuse[%d], total_non_zero_copy_mem_size[%" PRId64 "], malloced_feature_mem_size[%" PRId64 "], "
         "sum_size[%" PRId64 "], total_weight_size[%" PRId64 "], Device[%u]",
         graph_node->GetGraphId(), static_cast<int32_t>(reuse), total_non_zero_copy_mem_size, malloced_feature_mem_size,
         sum_size, total_weight_size, GetContext().DeviceId());
  return SUCCESS;
}

Status ModelExecutor::CheckFreeMemory(const FlowModelPtr &flow_model, const GraphNodePtr &graph_node,
                                      bool &is_enough, bool &release_all) const {
  is_enough = false;
  release_all = false;
  size_t free_memory = 0U;
  GE_CHK_STATUS_RET(GetMemoryInfo(free_memory));

  std::vector<std::shared_ptr<PneModel>> pne_models;
  ModelUtils::GetGeRootModels(flow_model, pne_models);
  std::vector<GeModelPtr> ge_models;
  for (const auto &pne_model : pne_models) {
    const GeModelPtr ge_model = GetGeModel(pne_model);
    GE_CHECK_NOTNULL(ge_model);
    ge_models.emplace_back(ge_model);
  }
  auto graph_model = std::dynamic_pointer_cast<GraphModel>(flow_model->GetSubmodels().begin()->second);
  GE_CHECK_NOTNULL(graph_model);
  const auto ge_root_model = graph_model->GetGeRootModel();
  GE_CHECK_NOTNULL(ge_root_model);
  int64_t sum_size = 0;
  const auto feature_mem = graph_node->GetFeatureMemoryBase();
  const auto const_mem = graph_node->GetConstMemoryBase();

  void *hbm_fixed_mem = nullptr;
  const auto fixed_feature_mem = ge_root_model->GetFixedFeatureMemory();
  const auto hbm_fixed_mem_iter = fixed_feature_mem.find(RT_MEMORY_HBM);
  if (hbm_fixed_mem_iter != fixed_feature_mem.end()) {
    hbm_fixed_mem = hbm_fixed_mem_iter->second.addr;
  }

  const auto refreshable_feature_mem = graph_node->GetRefreshableFeatureMemoryBase();
  const bool not_set_fm_and_const_mem = ((feature_mem.first == nullptr) && (const_mem.first == nullptr) &&
      (hbm_fixed_mem == nullptr) && (refreshable_feature_mem.first == nullptr));
  if (ModelUtils::IsGeUseExtendSizeMemory() && not_set_fm_and_const_mem) {
    bool reuse = false;
    GE_CHK_STATUS_RET(GetMemorySizeAfterReuse(ge_models, graph_node, sum_size, reuse));
    release_all = false;
    GELOGI("use static memory, release_all[%d], reuse[%d]", static_cast<int32_t>(release_all),
           static_cast<int32_t>(reuse));
  } else {
    const auto &ge_model = *ge_models.begin();
    int64_t value = 0;
    int64_t memory_size = AttrUtils::GetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, value) ? value : 0;
    int64_t weight_size = AttrUtils::GetInt(ge_model, ATTR_MODEL_WEIGHT_SIZE, value) ? value : 0;
    const int64_t zero_copy_size = AttrUtils::GetInt(ge_model, ATTR_MODEL_ZERO_COPY_MEMORY_SIZE, value) ? value : 0;

    // 外部设置fm地址(fm, fixed fm, refreshable fm), IO内存均由外部分配
    if ((feature_mem.first != nullptr) || (refreshable_feature_mem.first != nullptr)) {
      memory_size = 0;
    } else if (hbm_fixed_mem != nullptr) {
      std::vector<FeatureMemoryPtr> all_feature_mem;
      size_t required_hbm_fixed_size;
      GE_ASSERT_SUCCESS(ge_root_model->GetSummaryFeatureMemory(all_feature_mem, required_hbm_fixed_size),
                        "get summary feature memory failed, graph_id: %s", ge_root_model->GetModelName().c_str());
      (void)all_feature_mem;
      GE_ASSERT_SUCCESS(CheckInt64SubOverflow(memory_size, zero_copy_size),
                        "sub overflow, memory_size: %lld, zero_copy_size: %lld", memory_size, zero_copy_size);
      GE_ASSERT_SUCCESS(CheckInt64SubOverflow(memory_size - zero_copy_size,
                                              static_cast<int64_t>(required_hbm_fixed_size)),
                        "sub overflow, memory_size - zero_copy_size: %lld, required_hbm_fixed_size: %lld",
                        memory_size - zero_copy_size, required_hbm_fixed_size);
      memory_size = memory_size - zero_copy_size - static_cast<int64_t>(required_hbm_fixed_size);
    } else {
      // misra
    }

    weight_size = (const_mem.first != nullptr) ? 0 : weight_size;
    GE_ASSERT_SUCCESS(CheckInt64AddOverflow(memory_size, weight_size),
        "memory_size[%" PRId64 "] and weight_size[%" PRId64 "] will overflow after add", memory_size, weight_size);
    sum_size = memory_size + weight_size;
    const auto var_manager = VarManager::Instance(session_id_);
    GE_ASSERT_NOTNULL(var_manager);
    const int64_t var_total_size = var_manager->GetVarMemSize(RT_MEMORY_HBM);
    const int64_t var_malloc_size = var_manager->GetVarMallocMemSize();
    const int64_t var_size = var_total_size - var_malloc_size;
    GE_ASSERT_TRUE(var_size >= 0LL, "var mem size[%" PRId64 "] "
        "should larger than var malloc size[%" PRId64 "], check invalid",
        var_total_size, var_malloc_size);
    GE_ASSERT_SUCCESS(CheckInt64AddOverflow(var_size, sum_size),
        "var_size[%" PRId64 "] and sum_size[%" PRId64 "] will overflow after add", var_size, sum_size);
    sum_size += var_size;
    GELOGI("Graph[%u] need memory_size[%" PRId64 "], "
        "weight_size[%" PRId64 "], var_size[%" PRId64 "], Device[%u] free_memory_size[%zu]",
        graph_node->GetGraphId(), memory_size, weight_size,
        var_size, GetContext().DeviceId(), free_memory);
  }

  if (free_memory >= static_cast<size_t>(sum_size)) {
    is_enough = true;
  }
  return SUCCESS;
}

Status ModelExecutor::CheckAndReleaseMemory(const FlowModelPtr &flow_model, const GraphNodePtr &graph_node) {
  bool is_enough = false;
  bool release_all = false;
  GE_CHK_STATUS_RET(CheckFreeMemory(flow_model, graph_node, is_enough, release_all));
  if ((!release_all) && is_enough) {
    GELOGI("graph id[%u] no need to unload other models, release_all[%d], is_enough[%d]",
           graph_node->GetGraphId(), static_cast<int32_t>(release_all), static_cast<int32_t>(is_enough));
    return SUCCESS;
  }
  GEEVENT("graph id[%u] need to unload other models, if have any, release_all[%d], is_enough[%d]",
          graph_node->GetGraphId(), static_cast<int32_t>(release_all), static_cast<int32_t>(is_enough));

  const std::lock_guard<std::mutex> lk(mutex_);
  for (const auto &it : graph_nodes_) {
    if ((it.second == nullptr) || (!it.second->GetLoadFlag())) {  // not loaded,no need unload
      GELOGI("CheckAndReleaseMemory graph[%u] has not been loaded.", it.first);
      continue;
    }
    if (!DoReleaseModel(flow_model, it.second)) {
      continue;
    }
    it.second->SetLoadFlag(false);
    // Allow model to be loaded agagin without adding graph again
    it.second->SetLoadCount(it.second->GetLoadRecord());
    it.second->SetLoadRecord(kNeverLoaded);
    for (const auto &iter : it.second->GetFlowModel()->GetSubmodels()) {
      const auto graph_model = std::dynamic_pointer_cast<GraphModel>(iter.second);
      if (graph_model != nullptr) {
        const auto loaded_submodel = graph_model->GetGeRootModel();
        if (loaded_submodel != nullptr) {
          loaded_submodel->ClearAllModelId();
        }
      }
    }

    if ((!release_all)) {
      GE_CHK_STATUS_RET(CheckFreeMemory(flow_model, graph_node, is_enough, release_all));
    }
    if ((!release_all) && is_enough) {
      return SUCCESS;
    }
  }

  // unload unknown shape model
  (void)MemManager::Instance().CachingInstance(RT_MEMORY_HBM).TryFreeBlocks();
  (void)hybrid::NpuMemoryAllocator::FreeCachedMem();
  return SUCCESS;
}

bool ModelExecutor::DoReleaseModel(const FlowModelPtr &current_flow_model,
                                   const GraphNodePtr &loaded_graph_node) const {
  const auto het_var_manager = HeterogeneousVarManager::GetInstance(session_id_);
  if ((het_var_manager != nullptr) && het_var_manager->IsSuspended(loaded_graph_node->GetGraphId())) {
    GELOGI("Release suspended init graph models, graph_id = %u", loaded_graph_node->GetGraphId());
    GE_CHK_STATUS(het_var_manager->UnloadPartialModels(loaded_graph_node->GetGraphId(), &UnloadModel));
    return true;
  }

  const auto &flow_model = loaded_graph_node->GetFlowModel();
  if ((flow_model == nullptr) || flow_model->GetSubmodels().empty()) {
    return false;
  }

  if (IsNeedHeterogeneousLoad(flow_model)) {
    ReleaseFlowModelMemory(loaded_graph_node);
    return true;
  }
  return ReleaseMemory(current_flow_model, loaded_graph_node);
}

Status ModelExecutor::GetStreamNum(const FlowModelPtr &flow_model, uint32_t &stream_num,
                                   uint64_t &hccl_follow_stream) const {
  const auto ge_model = GetGeModel(flow_model->GetSubmodels().begin()->second);
  GE_CHECK_NOTNULL(ge_model);

  uint32_t model_stream_num = 0U;
  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_STREAM_NUM, model_stream_num);

  const Status status = ModelUtils::CalculateFollowStream(ge_model, hccl_follow_stream);
  if (status != SUCCESS) {
    GELOGE(FAILED, "[Calculate][stream] Calculate follow stream num failed");
    return FAILED;
  }
  stream_num = model_stream_num + static_cast<uint32_t>(hccl_follow_stream) + kExecuteStreamNumPerModel;
  GELOGI("model total stream num: %u, model stream num: %u, hccl follow stream num: %zu", stream_num, model_stream_num,
         hccl_follow_stream);

  return SUCCESS;
}

Status ModelExecutor::CheckAndReleaseStream(const FlowModelPtr &flow_model, const GraphNodePtr &graph_node) {
  uint32_t required_stream_num = 0U;
  uint64_t hccl_follow_stream_num = 0U;
  if (GetStreamNum(flow_model, required_stream_num, hccl_follow_stream_num) != SUCCESS) {
    return FAILED;
  }

  uint32_t free_stream_num = 0U;
  GE_CHK_RT_RET(rtSetDevice(static_cast<int32_t>(GetContext().DeviceId())));
  GE_CHK_RT_RET(rtGetAvailStreamNum(RT_NORMAL_STREAM, &free_stream_num));

  if (required_stream_num <= free_stream_num) {
    GELOGI("Graph id[%u] no need to unload other models, required stream num[%u], free stream num[%u]",
           graph_node->GetGraphId(), required_stream_num, free_stream_num);
    GE_CHK_RT_RET(rtDeviceReset(static_cast<int32_t>(GetContext().DeviceId())));
    return SUCCESS;
  }

  GEEVENT("Graph id[%u] need to unload other models, if have any, required stream num[%u], free stream num[%u]",
          graph_node->GetGraphId(), required_stream_num, free_stream_num);

  const std::lock_guard<std::mutex> lk(mutex_);
  for (const auto &it : graph_nodes_) {
    if ((it.second == nullptr) || (!it.second->GetLoadFlag())) {  // not loaded,no need unload
      GELOGI("Check and release stream resource, graph[%u] has not been loaded.", it.first);
      continue;
    }

    if (!ReleaseModel(flow_model, it.second)) {
      continue;
    }

    it.second->SetLoadFlag(false);
    // Allow model to be loaded agagin without adding graph again
    it.second->SetLoadCount(it.second->GetLoadRecord());
    it.second->SetLoadRecord(kNeverLoaded);

    GE_CHK_RT_RET(rtGetAvailStreamNum(RT_NORMAL_STREAM, &free_stream_num));
    if (required_stream_num <= free_stream_num) {
      GE_CHK_RT_RET(rtDeviceReset(static_cast<int32_t>(GetContext().DeviceId())));
      return SUCCESS;
    }
  }

  GE_CHK_RT_RET(rtDeviceReset(static_cast<int32_t>(GetContext().DeviceId())));
  GELOGE(FAILED,
         "Graph id[%u] check and release stream failed, required total stream num[%u], required hccl follow stream "
         "num[%u], free stream num[%u]",
         graph_node->GetGraphId(), required_stream_num, hccl_follow_stream_num, free_stream_num);

  return FAILED;
}

Status ModelExecutor::GetEventNum(const FlowModelPtr &flow_model, uint32_t &event_num) const {
  const auto ge_model = GetGeModel(flow_model->GetSubmodels().begin()->second);
  GE_CHECK_NOTNULL(ge_model);

  (void)AttrUtils::GetInt(ge_model, ATTR_MODEL_EVENT_NUM, event_num);

  uint32_t aicpu_blocking_event_num = 0U;
  GE_ASSERT_SUCCESS(ModelUtils::CalculateAicpuBlockingEventNum(ge_model, aicpu_blocking_event_num),
                    "Calculate aicpu blocking event num failed");

  uint32_t hccl_group_ordered_event_num = 0U;
  GE_ASSERT_SUCCESS(ModelUtils::CalculateHcclGroupOrderedEventNum(ge_model, hccl_group_ordered_event_num),
    "Calculate hccl group ordered event num failed");
  GELOGI("Model event num[%u] aicpu blocking event num[%u], hccl group ordered event num[%u].",
    event_num, aicpu_blocking_event_num, hccl_group_ordered_event_num);
  event_num = event_num + aicpu_blocking_event_num + hccl_group_ordered_event_num;
  return SUCCESS;
}

Status ModelExecutor::CheckAndReleaseEvent(const FlowModelPtr &flow_model, const GraphNodePtr &graph_node) {
  uint32_t required_event_num = 0U;
  if (GetEventNum(flow_model, required_event_num) != SUCCESS) {
    return FAILED;
  }

  uint32_t free_event_num = 0U;
  GE_CHK_RT_RET(rtSetDevice(static_cast<int32_t>(GetContext().DeviceId())));
  GE_CHK_RT_RET(rtGetAvailEventNum(&free_event_num));

  if (required_event_num <= free_event_num) {
    GELOGI("Graph id[%u] no need to unload other models, required event nums[%u], free event nums[%u]",
           graph_node->GetGraphId(), required_event_num, free_event_num);
    GE_CHK_RT_RET(rtDeviceReset(static_cast<int32_t>(GetContext().DeviceId())));
    return SUCCESS;
  }

  GEEVENT("Graph id[%u] need to unload other models, if have any, required event nums[%u], free event nums[%u]",
          graph_node->GetGraphId(), required_event_num, free_event_num);

  const std::lock_guard<std::mutex> lk(mutex_);
  for (const auto &it : graph_nodes_) {
    if ((it.second == nullptr) || (!it.second->GetLoadFlag())) {  // not loaded,no need unload
      GELOGI("Check and release event resource, graph[%u] has not been loaded.", it.first);
      continue;
    }

    if (!ReleaseModel(flow_model, it.second)) {
      continue;
    }

    it.second->SetLoadFlag(false);
    // Allow model to be loaded agagin without adding graph again
    it.second->SetLoadCount(it.second->GetLoadRecord());
    it.second->SetLoadRecord(kNeverLoaded);

    GE_CHK_RT_RET(rtGetAvailEventNum(&free_event_num));
    if (required_event_num <= free_event_num) {
      GE_CHK_RT_RET(rtDeviceReset(static_cast<int32_t>(GetContext().DeviceId())));
      return SUCCESS;
    }
  }

  GE_CHK_RT_RET(rtDeviceReset(static_cast<int32_t>(GetContext().DeviceId())));
  GELOGE(FAILED, "Graph id[%u] check and release event failed, required event nums[%u], free event nums[%u]",
         graph_node->GetGraphId(), required_event_num, free_event_num);

  return FAILED;
}

Status ModelExecutor::FlowModelLoad(const FlowModelPtr &flow_model, const GraphNodePtr &graph_node) {
  uint32_t model_id = INVALID_MODEL_ID;
  auto &model_mgr = ModelManager::GetInstance();
  GE_CHK_STATUS_RET(model_mgr.LoadFlowModelOnline(model_id, flow_model, graph_node),
                    "Failed to load model: %s", flow_model->GetModelName().c_str());
  flow_model->SetModelId(model_id);
  const auto ret = model_mgr.Start(model_id);
  if (ret != SUCCESS) {
    GE_CHK_STATUS(model_mgr.Unload(model_id), "[Unload][Model] failed after start failed, model_id:%u.", model_id);
    GELOGE(ret, "[Start][Model] failed, model_id:%u.", model_id);
    return ret;
  }
  GELOGI("Load model online success, model_id:%u.", model_id);
  return SUCCESS;
}

Status ModelExecutor::HandleHetVarInit(const std::shared_ptr<RunArgs> &args, bool &is_suspended) {
  auto het_var_manager = HeterogeneousVarManager::GetInstance(session_id_);
  GE_CHK_BOOL_RET_STATUS_NOLOG(het_var_manager != nullptr, SUCCESS);
  is_suspended = het_var_manager->IsSuspended(args->graph_id);
  if (!is_suspended) {
    // run pending init operations, if got any
    GE_CHK_STATUS_RET_NOLOG(TryCompleteSuspendedGraph(*het_var_manager));
    return SUCCESS;
  }

  const auto &graph_node = args->graph_node;
  if (!graph_node->GetLoadFlag()) {
    AddGraphNode(graph_node->GetGraphId(), graph_node);
  }

  // record init operations
  std::vector<GeTensor> inputs;
  for (const auto &input_tensor : args->input_tensor) {
    inputs.emplace_back(TensorAdapter::AsGeTensor(input_tensor));
  }
  GELOGD("graph [%u] was suspended, record init operation", args->graph_id);
  GE_CHK_STATUS_RET(het_var_manager->RecordInitOp(args->graph_id, inputs), "failed to record init operation.");
  GE_CHK_STATUS_RET_NOLOG(TryCompleteSuspendedGraph(*het_var_manager));
  return SUCCESS;
}

Status ModelExecutor::TryCompleteSuspendedGraph(HeterogeneousVarManager &het_var_manager) {
  GE_CHK_STATUS_RET_NOLOG(TryLoadSuspendedGraph(het_var_manager));
  GE_CHK_STATUS_RET_NOLOG(TryRunSuspendedGraph(het_var_manager));
  return SUCCESS;
}

Status ModelExecutor::TryLoadSuspendedGraph(HeterogeneousVarManager &het_var_manager) {
  const auto &load_model_func = [this](const FlowModelPtr &flow_model, const GraphNodePtr &graph_node) -> Status {
    return ModelLoad(flow_model, graph_node);
  };
  GE_CHK_STATUS_RET(het_var_manager.LoadPendingModels(load_model_func), "Failed to load pending models");
  return SUCCESS;
}

Status ModelExecutor::TryRunSuspendedGraph(HeterogeneousVarManager &het_var_manager) {
  const auto &exec_model_func = [](const GraphNodePtr &graph_node, const std::vector<GeTensor> &inputs) -> Status {
    const auto graph_id = graph_node->GetGraphId();
    std::vector<GeTensor> outputs;
    const auto &flow_model = graph_node->GetFlowModel();
    GE_CHK_BOOL_RET_STATUS((flow_model != nullptr) && (!flow_model->GetSubmodels().empty()),
                           FAILED, "ge_root_model is null, graph_id:%u", graph_id);

    const auto model_id = flow_model->GetModelId();
    GE_CHK_BOOL_RET_STATUS(ModelManager::GetInstance().IsHeterogeneous(model_id), FAILED, "not a heterogeneous model");
    GELOGI("[ExecuteGraph] SyncExecuteModel via heterogeneous model executor, modelId=%u", model_id);
    GE_CHK_STATUS_RET(ModelManager::GetInstance().ExecuteHeterogeneousModel(graph_id, model_id, inputs, outputs),
                      "Failed to execute model, graph_id = %u, model_id = %u", graph_id, model_id);
    GELOGI("[ExecuteGraph] SyncExecuteModel via heterogeneous model executor success, modelId=%u", model_id);
    return SUCCESS;
  };

  // run pending init operations
  GE_CHK_STATUS_RET(het_var_manager.ExecutePendingInitOps(exec_model_func), "Failed to execute pending init ops");
  return SUCCESS;
}

void ModelExecutor::StartRunThread() {
  run_thread_ = std::thread(&ModelExecutor::RunThread, this);
}

Status ModelExecutor::PaRemapped(const GraphNodePtr &graph_node, const uint64_t va, const uint64_t new_pa,
                                 const uint64_t len, std::vector<std::pair<uint64_t, uint64_t>> &cross_ranges) {
  const auto &flow_model = graph_node->GetFlowModel();
  GE_ASSERT_NOTNULL(flow_model);
  GE_ASSERT(!flow_model->GetSubmodels().empty());
  auto graph_model = std::dynamic_pointer_cast<GraphModel>(flow_model->GetSubmodels().begin()->second);
  GE_ASSERT_NOTNULL(graph_model);
  const auto &ge_root_model = graph_model->GetGeRootModel();
  GE_ASSERT_NOTNULL(ge_root_model);
  const auto model_id = ge_root_model->GetModelId();
  if (model_id == INVALID_MODEL_ID) {
    GELOGW("[GraphExecutor] model do not load, graphId=%u.", graph_node->GetGraphId());
    return PARAM_INVALID;
  }
  return ModelManager::GetInstance().PaRemapped(model_id, va, new_pa, len, cross_ranges);
}

} // namespace ge
