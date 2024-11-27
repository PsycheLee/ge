/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "session/inner_session.h"

#include <map>
#include <memory>
#include <vector>

#include "analyzer/analyzer.h"
#include "adx_datadump_server.h"
#include "common/checker.h"
#include "common/dump/dump_properties.h"
#include "common/dump/dump_manager.h"
#include "framework/common/util.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/helper/model_helper.h"
#include "graph/ge_context.h"
#include "graph/ge_global_options.h"
#include "graph/ge_local_context.h"
#include "common/context/local_context.h"
#include "graph/manager/graph_var_manager.h"
#include "graph/utils/tensor_adapter.h"
#include "graph/utils/graph_utils_ex.h"
#include "runtime/mem.h"
#include "ir_build/option_utils.h"
#include "common/profiling/profiling_manager.h"
#include "common/profiling/profiling_init.h"
#include "graph/load/model_manager/model_manager.h"
#include "common/model/external_allocator_manager.h"
#include "graph/manager/active_memory_allocator.h"
#include "graph/load/graph_loader.h"
#include "exec_runtime/execution_runtime.h"
#include "runtime/local_execution_runtime.h"

namespace ge {
void CopyGeOutputsMemToUserOutputs(const rtStream_t stream, const std::vector<GeTensor> &ge_outputs,
                                   std::vector<Tensor> &outputs) {
  // if alloc output memory by external allocator, should copy to user.
  AllocatorPtr external_allocator = ExternalAllocatorManager::GetExternalAllocator(stream);
  if (external_allocator == nullptr) {
    return;
  }

  if (outputs.size() == 0U) {
    outputs.reserve(ge_outputs.size());
    for (size_t i = 0UL; i < ge_outputs.size(); i++) {
      outputs.emplace_back(TensorAdapter::AsTensor(ge_outputs[i]));
      GELOGI("Return outputs memory malloc by external allocator success, mem:%p, size:%u", outputs[i].GetData(),
             outputs[i].GetSize());
    }
  }
}
namespace {
const int32_t kDumpStatus = 0;
const int32_t kDecimalSystem = 10;

Status CheckReuseMemoryOption(const std::map<std::string, std::string> &options) {
  auto iter = options.find(OPTION_EXEC_DISABLE_REUSED_MEMORY);
  if (iter != options.end()) {
    if (iter->second == "0") {
      GELOGD("%s=0, reuse memory is open", OPTION_EXEC_DISABLE_REUSED_MEMORY);
    } else if (iter->second == "1") {
      GELOGD("%s=1, reuse memory is close", OPTION_EXEC_DISABLE_REUSED_MEMORY);
    } else {
      GELOGE(PARAM_INVALID, "[CheckReuse][MemoryOption]option %s=%s is invalid",
             OPTION_EXEC_DISABLE_REUSED_MEMORY, iter->second.c_str());
      REPORT_INNER_ERROR("E19999", "CheckReuseMemoryOption failed because option %s=%s is invalid.",
                         OPTION_EXEC_DISABLE_REUSED_MEMORY, iter->second.c_str());
      return FAILED;
    }
  }
  return SUCCESS;
}

Status CheckAutoTuneMode(const std::map<std::string, std::string> &options) {
  auto option_key = options.find("ge.autoTuneMode");
  if (option_key != options.end() && !option_key->second.empty()) {
    REPORT_INNER_ERROR(
        "E19999",
        "Check parameter's options[%s] unsupport, The Auto Tune function has been discarded. Please use the "
        "AOE tool for tuning.",
        option_key->first.c_str());
    GELOGE(
        FAILED,
        "[Check][Param]Options[%s] unsupport, The Auto Tune function has been discarded. Please use the AOE tool for "
        "tuning.",
        option_key->first.c_str());
    return FAILED;
  }
  return SUCCESS;
}

Status CheckOpPrecisionMode(const std::map<std::string, std::string> &options) {
  auto iter = options.find(ge::OP_PRECISION_MODE);
  if (iter != options.end() && !iter->second.empty() && !ge::CheckInputPathValid(iter->second)) {
    REPORT_INPUT_ERROR("E10001", std::vector<std::string>({"parameter", "value", "reason"}),
                       std::vector<std::string>({ge::OP_PRECISION_MODE, iter->second, "path is not found"}));
    GELOGE(PARAM_INVALID, "[Check][OP_PRECISION_MODE] %s not found", iter->second.c_str());
    return FAILED;
  }
  if (iter != options.end()) {
    GELOGI("Option set successfully, option = %s, value=%s",
           ge::OP_PRECISION_MODE.c_str(), iter->second.c_str());
  }
  return CheckPrecisionModeParamValid(options);
}

void SetSessionDeviceId() {
  std::string str_session_device_id;
  if (GetContext().GetOption("ge.session_device_id", str_session_device_id) == SUCCESS) {
    GELOGI("Option session device id has set, value is %s.", str_session_device_id.c_str());
    try {
      uint32_t session_device_id = static_cast<uint32_t>(std::stoi(str_session_device_id.c_str()));
      GetContext().SetCtxDeviceId(session_device_id);
    } catch (...) {
      GELOGW("Option session device id is invalid, value is %s.", str_session_device_id.c_str());
    }
  }
}
}

static std::mutex mutex_;  // BuildGraph and RunGraph use
bool InnerSession::is_dump_server_inited_ = false;
InnerSession::InnerSession(uint64_t session_id, const std::map<std::string, std::string> &options)
    : init_flag_(false), session_id_(session_id), options_(options) {}

Status InnerSession::InitializeVarManager() {
  int32_t version = static_cast<int32_t>(SessionVersion::ClOUD_VERSION);
  const int32_t DEFAULT_JOB_ID = 0;
  GE_CHECK_NOTNULL(VarManager::Instance(session_id_));
  Status ret = VarManager::Instance(session_id_)->Init(version, session_id_, GetContext().DeviceId(), DEFAULT_JOB_ID);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Init][VarManager] failed.");
    REPORT_CALL_ERROR("E19999", "VarManager init failed, InnerSession:%lu.", session_id_);
    GE_CHK_STATUS(RemoveDumpProperties(), "[Remove][DumpProperties] failed.");
  }
  return ret;
}

Status InnerSession::Initialize() {
  if (init_flag_) {
    GELOGW("[InnerSession:%lu] session already initialize.", session_id_);
    return SUCCESS;
  }
  
  logLevel_ = dlog_getlevel(GE_MODULE_NAME, nullptr);
  // If the global options and the session options are duplicated, the session options is preferred.
  auto all_options = options_;
  {
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    all_options.insert(GetMutableGlobalOptions().cbegin(), GetMutableGlobalOptions().cend());
  }

  GE_ASSERT_SUCCESS(CheckAutoTuneMode(all_options));

  Status ret = CheckReuseMemoryOption(all_options);
  if (ret != SUCCESS) {
    GELOGE(ret, "[CheckReuse][MemoryOption] failed, [InnerSession:%lu].", session_id_);
    REPORT_CALL_ERROR("E19999", "CheckReuseMemoryOption failed, InnerSession=%lu.", session_id_);
    return ret;
  }

  GE_ASSERT_SUCCESS(CheckOpPrecisionMode(all_options));

  // Check option modify_mixlist
  if (ge::CheckModifyMixlistParamValid(all_options) != ge::SUCCESS) {
    return FAILED;
  }
  GE_ASSERT_SUCCESS(CheckOptionValidValues(all_options, OPTION_FEATURE_BASE_REFRESHABLE, kFeatureMapRefreshOptions));
  GE_ASSERT_SUCCESS(CheckOptionValidValues(all_options, OPTION_CONST_LIFECYCLE, kConstLifecycleOptions));
  GE_ASSERT_SUCCESS(CheckOptionValidThreshold(all_options, OPTION_HOST_SCHEDULING_MAX_THRESHOLD));
  GE_ASSERT_SUCCESS(CheckOptionValidValues(all_options, TILING_SCHEDULE_OPTIMIZE, kStateOptions));
  GE_ASSERT_GRAPH_SUCCESS(CheckOptimizationOptionValid(all_options));

  UpdateThreadContext(std::map<std::string, std::string>{});

  SetSessionDeviceId();
  GE_CHK_STATUS_RET(rtSetDevice(GetContext().DeviceId()), "Set device failed.");

  DumpProperties dump_properties;
  GE_CHK_STATUS_RET(dump_properties.InitByOptions(), "Init dump properties failed.");
  GE_CHK_STATUS_RET(AddDumpProperties(dump_properties), "[Add][DumpProperties] failed.");

  ret = InnerInitialize();
  if (ret != SUCCESS) {
    GELOGE(ret, "[Init][GraphManager] failed, InnerSession:%lu.", session_id_);
    REPORT_CALL_ERROR("E19999", "GraphManager initialize failed, InnerSession:%lu.", session_id_);
    GE_CHK_STATUS(RemoveDumpProperties(), "[Remove][DumpProperties] failed.");
    return ret;
  }

  GE_ASSERT_SUCCESS(InitializeVarManager());
  init_flag_ = true;
  return SUCCESS;
}

Status InnerSession::Finalize() {
  std::lock_guard<std::mutex> lock(resource_mutex_);
  if (!init_flag_) {
    GELOGW("[InnerSession:%lu] session does not initialize.", session_id_);
    return SUCCESS;
  }
  UpdateThreadContext(std::map<std::string, std::string>{});
  Status ret = InnerFinalize();
  if (ret != SUCCESS) {
    // Subsequent code execution is required, so no return is required
    GELOGE(ret, "[Finalize][GraphManager] failed, InnerSession:%lu.", session_id_);
    REPORT_CALL_ERROR("E19999", "GraphManager Finalize failed, InnerSession:%lu.", session_id_);
  }

  init_flag_ = false;

  // release analyzer saved info(Session Level)
  Analyzer::GetInstance()->DestroySessionJsonObject(session_id_);

  GE_CHK_RT(rtDeviceReset(static_cast<int32_t>(GetContext().DeviceId())));
  GE_CHK_STATUS_RET(RemoveDumpProperties(), "[Remove][DumpProperties] failed.");
  VarManagerPool::Instance().RemoveVarManager(session_id_);
  SessionMemAllocator<ExpandableActiveMemoryAllocator>::Instance().RemoveAllocator(session_id_);
  SessionMemAllocator<ActiveMemoryAllocator>::Instance().RemoveAllocator(session_id_);
  return ret;
}

Status InnerSession::InitializeExecutionRuntime(const std::map<std::string, std::string> &options) {
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  auto is_heterogeneous = ExecutionRuntime::IsHeterogeneous();
  if (ExecutionRuntime::GetInstance() == nullptr) {
    if (is_heterogeneous) {
      GE_CHK_STATUS_RET_NOLOG(ExecutionRuntime::InitHeterogeneousRuntime(options));
    } else {
      const auto local_execution_runtime = MakeShared<LocalExecutionRuntime>();
      GE_CHECK_NOTNULL(local_execution_runtime);
      ExecutionRuntime::SetExecutionRuntime(local_execution_runtime);
    }
    GELOGI("Execution runtime initialize success, is_heterogeneous = %d.", static_cast<int32_t>(is_heterogeneous));
  } else {
    auto *const runtime = ExecutionRuntime::GetInstance();
    // local runtime will be replaced in hete session
    if ((is_heterogeneous) && (!runtime->GetModelDeployer().EverDeployedModel())) {
      GE_CHK_STATUS_RET(ExecutionRuntime::InitHeterogeneousRuntime(options), "Failed to init hete runtime");
    }
  }
  return SUCCESS;
}

Status InnerSession::InnerInitialize() {
  GE_CHK_STATUS_RET(InitializeExecutionRuntime(options_), "Failed to init execution runtime");
  Status ret = model_executor_.Initialize(options_, session_id_);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Init][GraphExecutor] failed, InnerSession:%lu.", session_id_);
    REPORT_CALL_ERROR("E19999", "GraphExecutor initialize failed, InnerSession:%lu.", session_id_);
    GE_CHK_STATUS(RemoveDumpProperties(), "[Remove][DumpProperties] failed.");
    return ret;
  }

  ret = graph_manager_.Initialize(options_, &model_executor_);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Init][GraphManager] failed, InnerSession:%lu.", session_id_);
    REPORT_CALL_ERROR("E19999", "GraphManager initialize failed, InnerSession:%lu.", session_id_);
    GE_CHK_STATUS(RemoveDumpProperties(), "[Remove][DumpProperties] failed.");
    return ret;
  }
  // model executor thread should run later, in case graph_manager init failed.
  model_executor_.StartRunThread();
  return SUCCESS;
}

Status InnerSession::InnerFinalize() {
  Status ret = graph_manager_.Finalize();
  if (ret != SUCCESS) {
    // Subsequent code execution is required, so no return is required
    GELOGE(ret, "[Finalize][GraphManager] failed, InnerSession:%lu.", session_id_);
    REPORT_CALL_ERROR("E19999", "GraphManager Finalize failed, InnerSession:%lu.", session_id_);
  }

  ret = model_executor_.Finalize();
  if (ret != SUCCESS) {
    // Subsequent code execution is required, so no return is required
    GELOGE(ret, "[Finalize][GraphExecutor] failed, InnerSession:%lu.", session_id_);
    REPORT_CALL_ERROR("E19999", "GraphExecutor Finalize failed, InnerSession:%lu.", session_id_);
  }

  return SUCCESS;
}

Status InnerSession::AddGraph(uint32_t graph_id, const Graph &graph) {
  std::map<std::string, std::string> options;
  return AddGraph(graph_id, graph, options);
}

Status InnerSession::AddGraph(uint32_t graph_id, const Graph &graph,
                              const std::map<std::string, std::string> &options) {
  std::lock_guard<std::mutex> lock(resource_mutex_);

  auto iter = options.find("ge.autoTuneMode");
  if ((iter != options.end()) && (!iter->second.empty())) {
    REPORT_INNER_ERROR(
        "E19999",
        "Check parameter's options[%s] unsupport, The Auto Tune function has been discarded. Please use the "
        "AOE tool for tuning.",
        iter->first.c_str());
    GELOGE(
        FAILED,
        "[Check][Param]Options[%s] unsupport, The Auto Tune function has been discarded. Please use the AOE tool for "
        "tuning.",
        iter->first.c_str());
    return FAILED;
  }
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED, "[Add][Graph] failed because GraphManager not init, InnerSession:%lu, graph_id:%u.",
           session_id_, graph_id);
    REPORT_INNER_ERROR("E19999", "AddGraph failed because GraphManager not init, InnerSession:%lu, graph_id:%u.",
                       session_id_, graph_id);
    return GE_SESS_INIT_FAILED;
  }
  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);
  GE_CHECK_NOTNULL(compute_graph);
  std::string session_graph_id = std::to_string(session_id_) + "_" + std::to_string(graph_id);
  if (!AttrUtils::SetStr(*compute_graph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id)) {
    GELOGW("Set graph session_graph_id attr failed.");
  } else {
    GELOGD("Set graph session_graph_id attr to [%s]", session_graph_id.c_str());
  }
  for (auto sub_graph : compute_graph->GetAllSubgraphs()) {
    AttrUtils::SetStr(*sub_graph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
  }
  UpdateThreadContext(options);
  Status ret = graph_manager_.AddGraph(graph_id, graph, options, domi::GetContext());
  if (ret != SUCCESS) {
    GELOGE(ret, "[Add][Graph] failed, InnerSession:%lu graphid: %u.", session_id_, graph_id);
    REPORT_CALL_ERROR("E19999", "GraphManager AddGraph failed, InnerSession:%lu graphid: %u.", session_id_, graph_id);
    return ret;
  }
  const uint32_t device_id = GetContext().DeviceId();
  GELOGD("The device id is %u", device_id);
  ProfilingInit::Instance().SetDeviceIdByModelId(graph_id, device_id);
  ProfilingManager::Instance().SetGraphIdToDeviceMap(graph_id, device_id);
  GELOGI("[InnerSession:%lu] Add graph success, graph_id=%u.", session_id_, graph_id);
  return SUCCESS;
}

Status InnerSession::LoadGraph(const uint32_t graph_id, 
                               const std::map<AscendString, AscendString> &options, void *stream) {
  GELOGI("[InnerSession] Load graph by graph_id=%u, stream = %p", graph_id, stream);
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED, "[Load][Graph] failed because GraphManager not init, InnerSession:%lu, graph_id:%u.",
           session_id_, graph_id);
    REPORT_INNER_ERROR("E19999", "LoadGraph failed because GraphManager not init, InnerSession:%lu, graph_id:%u.",
                       session_id_, graph_id);
    return GE_SESS_INIT_FAILED;
  }

  GraphNodePtr graph_node = nullptr;
  GE_ASSERT_SUCCESS(graph_manager_.GetGraphNode(graph_id, graph_node), "get graph failed, graph_id:%u.", graph_id);
  GE_ASSERT_NOTNULL(graph_node, "graph_node is nullptr, graph_id:%u.", graph_id);

  if (graph_node->GetRunFlag()) {
    REPORT_INNER_ERROR("E19999", "Graph is already running, can't be run again, graph_id:%u, check invalid", graph_id);
    GELOGE(GE_GRAPH_ALREADY_RUNNING, "[Get][RunFlag] graph already running, graph id = %u", graph_id);
    return GE_GRAPH_ALREADY_RUNNING;
  }

  if (!graph_node->GetCompiledFlag()) {
    REPORT_INNER_ERROR("E19999", "Graph must be compiled before loaded, graph_id = %u", graph_id);
    GELOGE(GE_GRAPH_NOT_BUILT, "[Check][CompileFlag] Graph must be compiled before loaded, graph_id = %u", graph_id);
    return GE_GRAPH_NOT_BUILT;
  }
  
  if (graph_node->GetLoadFlag()) {
    REPORT_INNER_ERROR("E19999", "Graph has been loaded, graph_id = %u", graph_id);
    GELOGE(GE_GRAPH_REPEAT_OPERATION, "[Check][LoadFlag] Graph has been loaded, graph_id = %u", graph_id);
    return GE_GRAPH_REPEAT_OPERATION;
  }
  
  auto &graph_options = const_cast<std::map<std::string, std::string>&>(graph_node->GetOptions());
  for (const auto &iter : options) {
    GELOGI("Get option key[%s] value[%s].", iter.first.GetString(), iter.second.GetString());
    if (graph_options.find(iter.first.GetString()) == graph_options.end()) {
      graph_options.emplace(iter.first.GetString(), iter.second.GetString());
    }
  }
  
  FlowModelPtr ge_root_model = graph_node->GetFlowModel();
  GE_CHECK_NOTNULL(ge_root_model);
  UpdateThreadContext(graph_options);
  auto ret = graph_manager_.LoadGraph(graph_id, ge_root_model, graph_node, stream);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Load][Graph] Failed, graph_id:%u.", graph_node->GetGraphId());
    for (const auto &iter : options) {
      graph_options.erase(iter.first.GetString());
    }
    return ret;
  }

  graph_node->SetLoadFlag(true);
  return SUCCESS;
}

Status InnerSession::LoadGraph(const uint32_t graph_id, const std::map<std::string, std::string> &options,
                               const std::string &om_file_path) {
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED, "[Add][Graph] failed because GraphManager not init, InnerSession:%lu, graph_id:%u.",
           session_id_, graph_id);
    REPORT_INNER_ERROR("E19999", "AddGraph failed because GraphManager not init, InnerSession:%lu, graph_id:%u.",
                       session_id_, graph_id);
    return GE_SESS_INIT_FAILED;
  }
  if (!ExecutionRuntime::IsHeterogeneous()) {
    GELOGE(FAILED, "LoadGraph interface is only used for heterogeneous model in heterogeneous deploy mode. "
                    "Please check soc version or env is set as expected.");
    return FAILED;
  }
  const std::string real_path = RealPath(om_file_path.c_str());
  GE_CHK_BOOL_RET_STATUS(!real_path.empty(), FAILED, "Failed to get real path of %s", om_file_path.c_str());
  ModelData model;
  GE_MAKE_GUARD(model_guard, [&model]() {
    if (model.model_data != nullptr) {
      delete[] static_cast<char_t *>(model.model_data);
      model.model_data = nullptr;
    }
  });
  GE_CHK_STATUS_RET(GraphLoader::LoadDataFromFile(om_file_path, 0, model), "[Load][File] load model failed.");
  const ModelFileHeader *mdl_file_header = nullptr;
  GE_CHK_STATUS_RET(ModelHelper::GetModelFileHead(model, mdl_file_header), "[Get][Head] Get model header failed.");
  if (mdl_file_header->modeltype != MODEL_TYPE_FLOW_MODEL) {
    GELOGE(FAILED, "Session load Graph interface is not support load ge root model.");
    return FAILED;
  }
  model.om_path = real_path;
  uint32_t model_id;
  UpdateThreadContext(options);
  // only support load FlowModel. All om should be loaded by acl interface finally
  GE_CHK_STATUS_RET(ModelManager::GetInstance().LoadFlowModelOffline(model, model_id, session_id_, graph_id),
                    "Load flow model offline failed, model id:%u graph id:%u", model_id, graph_id);
  return graph_manager_.CreateGraphNode(graph_id, options, ModelManager::GetInstance().GetFlowModelByModelId(model_id));
}

Status InnerSession::AddGraphWithCopy(uint32_t graph_id, const Graph &graph,
                                      const std::map<std::string, std::string> &options) {
  std::lock_guard<std::mutex> lock(resource_mutex_);
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED, "[Add][Graph] failed because GraphManager not init, InnerSession:%lu, graph_id:%u.",
        session_id_, graph_id);
    REPORT_INNER_ERROR("E19999",
        "AddGraphWithCopy failed because GraphManager not init, InnerSession:%lu, graph_id:%u.",
        session_id_, graph_id);
    return GE_SESS_INIT_FAILED;
  }
  auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);
  GE_CHECK_NOTNULL(compute_graph);
  std::string session_graph_id = std::to_string(session_id_) + "_" + std::to_string(graph_id);
  if (!AttrUtils::SetStr(*compute_graph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id)) {
    GELOGW("Set graph session_graph_id attr failed.");
  } else {
    GELOGD("Set graph session_graph_id attr to [%s]", session_graph_id.c_str());
  }
  for (auto sub_graph : compute_graph->GetAllSubgraphs()) {
    AttrUtils::SetStr(*sub_graph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
  }
  UpdateThreadContext(options);
  Status ret = graph_manager_.AddGraphWithCopy(graph_id, graph, options, domi::GetContext());
  if (ret != SUCCESS) {
    GELOGE(ret, "[Add][Graph] failed, InnerSession:%lu graphid: %u.", session_id_, graph_id);
    REPORT_CALL_ERROR("E19999",
                      "GraphManager AddGraphWithCopy failed, InnerSession:%lu graphid: %u.", session_id_, graph_id);
    return ret;
  }

  GELOGI("[InnerSession:%lu] add graph success, graph_id=%u.", session_id_, graph_id);
  return SUCCESS;
}

Status InnerSession::RunGraph(uint32_t graph_id, const std::vector<Tensor> &inputs, std::vector<Tensor> &outputs) {
  GELOGI("[InnerSession:%lu] Run graph on session, graph_id=%u.", session_id_, graph_id);
  if (mutex_.try_lock()) {
    std::lock_guard<std::mutex> lock(mutex_, std::adopt_lock);
    if (!init_flag_) {
      GELOGE(GE_SESS_INIT_FAILED, "[Run][Graph]failed because GraphManager not Init, InnerSession:%lu, graph_id:%u.",
             session_id_, graph_id);
      REPORT_INNER_ERROR("E19999", "RunGraph failed because GraphManager not Init, InnerSession:%lu, graph_id:%u.",
                         session_id_, graph_id);
      return GE_SESS_INIT_FAILED;
    }
    UpdateThreadContext(graph_id);
    std::vector<GeTensor> geInputs;
    for (auto &item : inputs) {
      geInputs.push_back(TensorAdapter::AsGeTensor(item));
    }
    std::vector<GeTensor> geOutputs;
    Status ret = graph_manager_.RunGraph(graph_id, geInputs, geOutputs, session_id_);
    domi::GetContext().out_nodes_map.clear();
    domi::GetContext().user_out_nodes.clear();
    if (ret != SUCCESS) {
      GELOGE(ret, "[Run][Graph]failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
      REPORT_CALL_ERROR("E19999",
                        "GraphManager RunGraph failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
      return ret;
    }
    outputs.clear();
    for (auto &item : geOutputs) {
      outputs.push_back(TensorAdapter::AsTensor(item));
    }

    GELOGI("[InnerSession:%lu] run graph success, graph_id=%u.", session_id_, graph_id);
    return SUCCESS;
  } else {
    GELOGE(GE_SESS_ALREADY_RUNNING, "[Run][Graph]failed, InnerSession:%lu, graph_id=%u.", session_id_, graph_id);
    REPORT_INNER_ERROR("E19999",
                       "RunGraph failed because mutex try_lock false, InnerSession:%lu, graph_id=%u.",
                       session_id_, graph_id);
    return GE_SESS_ALREADY_RUNNING;
  }
}

Status InnerSession::RunGraph(uint32_t graph_id, const ContinuousTensorList &inputs, std::vector<Tensor> &outputs) {
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED, "[Run][Graph]failed because GraphManager not Init, InnerSession:%lu, graph_id:%u.",
           session_id_, graph_id);
    REPORT_INNER_ERROR("E19999", "RunGraph failed because GraphManager not Init, InnerSession:%lu, graph_id:%u.",
                       session_id_, graph_id);
    return GE_SESS_INIT_FAILED;
  }

  std::vector<GeTensor> ge_outputs;
  int32_t heterogeneous_flag = 0;
  if (rtGetIsHeterogenous(&heterogeneous_flag) == RT_ERROR_NONE && heterogeneous_flag == 1) {
    GE_CHK_STATUS_RET(BuildGraph(graph_id, inputs), "[Run][Graph] build graph failed.");
    uint32_t model_id = 0U;
    auto ret = graph_manager_.GetGraphModelId(graph_id, model_id);
    if (ret != SUCCESS) {
      GELOGE(ret, "[Get][model] failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
      REPORT_CALL_ERROR("E19999", "Get model failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
      return FAILED;
    }
    auto heterogeneous_executor = ModelManager::GetInstance().GetHeterogeneousModelExecutor(model_id);
    GE_CHECK_NOTNULL(heterogeneous_executor, ",  model_id:%u.", model_id);
    ret = heterogeneous_executor->Execute(graph_id, inputs, ge_outputs);
    GE_CHK_STATUS_RET(ret, "[Run][Graph]failed, InnerSession:%lu, graph_id=%u, model_id=%u.", session_id_, graph_id,
                      model_id);
  } else {
    UpdateThreadContext(graph_id);
    std::vector<GeTensor> ge_inputs;
    const auto &input_list = inputs.GetTensorList();
    for (auto &item : input_list) {
      ge_inputs.push_back(TensorAdapter::AsGeTensor(item));
    }
    Status ret = graph_manager_.RunGraph(graph_id, ge_inputs, ge_outputs, session_id_);
    domi::GetContext().out_nodes_map.clear();
    domi::GetContext().user_out_nodes.clear();
    if (ret != SUCCESS) {
      GELOGE(ret, "[Run][Graph]failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
      REPORT_CALL_ERROR("E19999",
                        "GraphManager RunGraph failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
      return ret;
    }
  }
  outputs.clear();
  for (auto &item : ge_outputs) {
    outputs.push_back(TensorAdapter::AsTensor(item));
  }

  GELOGI("[InnerSession:%lu] run graph success, graph_id=%u.", session_id_, graph_id);
  return SUCCESS;
}

void InnerSession::UpdateThreadContextOptimize(uint32_t graph_id) {
  auto options = graph_manager_.GetGraphOptions(graph_id);
  if (options == nullptr) {
    GELOGW("graph level options is null.");
    GetThreadLocalContext().SetGraphOption(std::map<std::string, std::string>{});
  } else {
    GetThreadLocalContext().SetGraphOption(*options);
  }

  auto &global_options_mutex = GetGlobalOptionsMutex();
  const std::lock_guard<std::mutex> lock(global_options_mutex);
  const auto &global_options = GetMutableGlobalOptions();
  GetThreadLocalContext().SetGlobalOption(global_options);
  auto it = global_options.find(ge::SOC_VERSION);
  if (it != global_options.end()) {
    rtError_t rt_ret = rtSetSocVersion(it->second.c_str());
    if (rt_ret != RT_ERROR_NONE) {
      GELOGW("Set soc version %s failed. ret:0x%X", it->second.c_str(), rt_ret);
    }
    GELOGI("Set soc version %s success.", it->second.c_str());
  }

  GetThreadLocalContext().SetSessionOption(options_);
  GetContext().SetSessionId(session_id_);
  SetTrainFlagOption();
}

Status InnerSession::ExecuteGraphWithStreamAsync(uint32_t graph_id, const rtStream_t stream,
                                                 const std::vector<gert::Tensor> &inputs,
                                                 std::vector<gert::Tensor> &outputs) {
  if (logLevel_ <= DLOG_INFO) {
    GELOGI("Execute graph with stream begin, session id = %lu, graph id = %u,"
          "stream = %p, input size = %zu, output size = %zu",
          session_id_, graph_id, stream, inputs.size(), outputs.size());
  }
  std::lock_guard<std::mutex> lock(build_run_mutex_);
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED, "[Execute][GraphWithStream]failed because GraphManager not Init,"
            "session id = %lu, graph id = %u, stream = %p.", session_id_, graph_id, stream);
    REPORT_INNER_ERROR("E19999", "ExecuteGraphWithStreamAsync failed because GraphManager not Init,"
                        "session id = %lu, graph id = %u, stream = %p.", session_id_, graph_id, stream);
    return GE_SESS_INIT_FAILED;
  }
  UpdateThreadContextOptimize(graph_id);
  const Status res = graph_manager_.ExecuteGraphWithStreamAsync(graph_id, stream, inputs, outputs);
  domi::GetContext().out_nodes_map.clear();
  domi::GetContext().user_out_nodes.clear();
  if (res != SUCCESS) {
    GELOGE(res, "[Execute][GraphWithStreamAsync]failed,"
            "session id = %lu, graph id = %u, stream = %p.", session_id_, graph_id, stream);
    REPORT_CALL_ERROR("E19999", "GraphManager ExecuteGrapWithStreamhAsync failed,"
                      "session id = %lu, graph id = %u, stream = %p.", session_id_, graph_id, stream);
    return res;
  }

  if (logLevel_ <= DLOG_INFO) {
    GELOGI("Execute graph with stream async success, session id = %lu, graph id = %u, stream = %p.",
          session_id_, graph_id, stream);
  }

  return SUCCESS;
}

Status InnerSession::RunGraphWithStreamAsync(uint32_t graph_id, rtStream_t stream,
                                             const std::vector<Tensor> &inputs, std::vector<Tensor> &outputs) {
  if (logLevel_ <= DLOG_INFO) {
    GELOGI("Run graph with stream begin, session id = %lu, graph id = %u,"
          "stream = %p, input size = %zu, output size = %zu",
          session_id_, graph_id, stream, inputs.size(), outputs.size());
  }
  std::lock_guard<std::mutex> lock(build_run_mutex_);
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED, "[Run][GraphWithStream]failed because GraphManager not Init,"
            "session id = %lu, graph id = %u, stream = %p.", session_id_, graph_id, stream);
    REPORT_INNER_ERROR("E19999", "RunGraphWithStreamAsync failed because GraphManager not Init,"
                        "session id = %lu, graph id = %u, stream = %p.", session_id_, graph_id, stream);
    return GE_SESS_INIT_FAILED;
  }
  UpdateThreadContext(graph_id);
  std::vector<GeTensor> ge_inputs;
  ge_inputs.reserve(inputs.size());
  for (auto &item : inputs) {
    ge_inputs.emplace_back(TensorAdapter::AsGeTensorShared(item));
  }
  std::vector<GeTensor> ge_outputs;
  ge_outputs.reserve(outputs.size());
  for (auto &item : outputs) {
    ge_outputs.emplace_back(TensorAdapter::AsGeTensorShared(item));
  }
  const Status res = graph_manager_.RunGraphWithStreamAsync(graph_id, stream, session_id_, ge_inputs, ge_outputs);
  domi::GetContext().out_nodes_map.clear();
  domi::GetContext().user_out_nodes.clear();
  if (res != SUCCESS) {
    GELOGE(res, "[Run][GraphWithStreamAsync]failed,"
            "session id = %lu, graph id = %u, stream = %p.", session_id_, graph_id, stream);
    REPORT_CALL_ERROR("E19999", "GraphManager RunGrapWithStreamhAsync failed,"
                      "session id = %lu, graph id = %u, stream = %p.", session_id_, graph_id, stream);
    return res;
  }

  // if alloc output memory by external allocator, should return to user.
  CopyGeOutputsMemToUserOutputs(stream, ge_outputs, outputs);
  if (logLevel_ <= DLOG_INFO) {
    GELOGI("Run graph with stream async success, session id = %lu, graph id = %u, stream = %p.",
          session_id_, graph_id, stream);
  }
  return SUCCESS;
}

Status InnerSession::RunGraphDistribute(uint32_t graph_id,
                                        const std::map<int32_t, std::vector<Tensor>> &device_to_inputs,
                                        std::map<int32_t, std::vector<Tensor>> &device_to_outputs) {
  GELOGI("[InnerSession:%lu] Run graph on session, graph_id=%u.", session_id_, graph_id);
  if (mutex_.try_lock()) {
    std::lock_guard<std::mutex> lock(mutex_, std::adopt_lock);
    if (!init_flag_) {
      GELOGE(GE_SESS_INIT_FAILED, "[Run][Graph]failed because GraphManager not Init, InnerSession:%lu, graph_id:%u.",
             session_id_, graph_id);
      REPORT_INNER_ERROR("E19999", "RunGraph failed because GraphManager not Init, InnerSession:%lu, graph_id:%u.",
                         session_id_, graph_id);
      return GE_SESS_INIT_FAILED;
    }
    UpdateThreadContext(graph_id);
    device_to_outputs.clear();
    const Status ret = graph_manager_.RunGraphDistribute(graph_id, device_to_inputs, device_to_outputs);
    domi::GetContext().out_nodes_map.clear();
    domi::GetContext().user_out_nodes.clear();
    if (ret != SUCCESS) {
      GELOGE(ret, "[Run][Graph]failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
      REPORT_CALL_ERROR("E19999", "GraphManager RunGraph failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
      return ret;
    }
    GELOGI("[InnerSession:%lu] run graph success, graph_id=%u.", session_id_, graph_id);
    return SUCCESS;
  } else {
    GELOGE(GE_SESS_ALREADY_RUNNING, "[Run][Graph]failed, InnerSession:%lu, graph_id=%u.", session_id_, graph_id);
    REPORT_INNER_ERROR("E19999",
                       "RunGraphDistribute failed because mutex try_lock false, InnerSession:%lu, graph_id=%u.",
                       session_id_, graph_id);
    return GE_SESS_ALREADY_RUNNING;
  }
}

Status InnerSession::RemoveGraph(uint32_t graph_id) {
  std::lock_guard<std::mutex> lock(resource_mutex_);
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED,
           "[Remove][Graph] failed because GraphManager not init, InnerSession:%lu, graph_id=%u.",
           session_id_, graph_id);
    REPORT_INNER_ERROR("E19999",
                       "RemoveGraph failed, because GraphManager not init, InnerSession:%lu, graph_id=%u.",
                       session_id_, graph_id);
    return GE_SESS_INIT_FAILED;
  }
  auto device_id = GetContext().DeviceId();
  GELOGD("Remove device id %u", device_id);
  ProfilingInit::Instance().UnsetDeviceIdByModelId(graph_id, device_id);
  UpdateThreadContext(graph_id);
  Status ret = graph_manager_.RemoveGraph(graph_id);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Remove][Graph] failed, InnerSession:%lu, graph_id=%u.", session_id_, graph_id);
    REPORT_CALL_ERROR("E19999",
                      "GraphManager RemoveGraph failed, InnerSession:%lu, graph_id=%u.", session_id_, graph_id);
    return ret;
  }

  GELOGI("[InnerSession:%lu] Remove graph success, graph_id=%u.", session_id_, graph_id);
  return SUCCESS;
}

Status InnerSession::RegisterCallBackFunc(
    const std::string &key,
    const std::function<Status(uint32_t, const std::map<std::string, ge::Tensor> &)> &callback) {
  std::lock_guard<std::mutex> lock(resource_mutex_);
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED,
           "[Register][CallBackFunc] failed because GraphManager not initialize, InnerSession:%lu.", session_id_);
    REPORT_INNER_ERROR("E19999",
                       "RegisterCallBackFunc failed because GraphManager not init, InnerSession:%lu.", session_id_);
    return GE_SESS_INIT_FAILED;
  }
  UpdateThreadContext(std::map<std::string, std::string>{});
  Status ret = graph_manager_.RegisterCallBackFunc(key, callback);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Register][CallBackFunc] failed, InnerSession:%lu register %s.", session_id_, key.c_str());
    REPORT_CALL_ERROR("E19999",
                      "GraphManager RegisterCallBackFunc failed, InnerSession:%lu register %s.",
                      session_id_, key.c_str());
    return ret;
  }

  GELOGI("[InnerSession:%lu] register %s callback function success.", session_id_, key.c_str());
  return SUCCESS;
}

Status InnerSession::RegisterCallBackFunc(
    const std::string &key,
    const std::function<Status(uint32_t, const std::map<AscendString, ge::Tensor> &)> &callback) {
  std::lock_guard<std::mutex> lock(resource_mutex_);
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED,
           "[Register][CallBackFunc]failed because GraphManager not initialize, InnerSession:%lu.", session_id_);
    REPORT_INNER_ERROR("E19999",
                       "RegisterCallBackFunc failed because GraphManager not initialize, InnerSession:%lu.",
                       session_id_);
    return GE_SESS_INIT_FAILED;
  }
  UpdateThreadContext(std::map<std::string, std::string>{});
  Status ret = graph_manager_.RegisterCallBackFunc(key, callback);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Register][CallBackFunc] failed, InnerSession:%lu register %s.", session_id_, key.c_str());
    REPORT_CALL_ERROR("E19999",
                      "GraphManager RegisterCallBackFunc failed, InnerSession:%lu register %s.",
                      session_id_, key.c_str());
    return ret;
  }

  GELOGI("[InnerSession:%lu] register %s callback function success.", session_id_, key.c_str());
  return SUCCESS;
}

Status InnerSession::BuildGraph(uint32_t graph_id, const std::vector<InputTensorInfo> &inputs) {
  GELOGI("[InnerSession:%lu] Build graph on session, graph_id=%u.", session_id_, graph_id);
  UpdateThreadContext(graph_id);
  std::vector<ge::GeTensor> ge_inputs;
  for (auto const &input : inputs) {
    std::vector<int64_t> input_dims;
    std::transform(input.dims.begin(), input.dims.end(), std::back_inserter(input_dims),
                   [](int64_t x) -> int64_t { return x; });
    GeShape input_shape(input_dims);
    GeTensorDesc input_tensor_desc;
    input_tensor_desc.SetShape(input_shape);
    input_tensor_desc.SetDataType(static_cast<ge::DataType>(input.data_type));
    ge_inputs.emplace_back(input_tensor_desc);
  }
  FlowModelPtr flow_model = nullptr;
  Status ret = graph_manager_.BuildGraph(graph_id, ge_inputs, flow_model, session_id_, true);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Build][Graph] failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
    REPORT_CALL_ERROR("E19999",
                      "GraphManager BuildGraph failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
    return ret;
  }
  GELOGI("[InnerSession:%lu] build graph success, graph_id=%u.", session_id_, graph_id);
  return ret;
}

Status InnerSession::BuildGraph(uint32_t graph_id, const std::vector<ge::Tensor> &inputs) {
  GELOGI("[InnerSession:%lu] build graph on session, graph_id=%u.", session_id_, graph_id);
  UpdateThreadContext(graph_id);
  std::vector<ge::GeTensor> ge_inputs;
  for (const auto &input : inputs) {
    ge_inputs.emplace_back(TensorAdapter::AsGeTensor(input));
  }
  FlowModelPtr flow_model = nullptr;
  Status ret = graph_manager_.BuildGraph(graph_id, ge_inputs, flow_model, session_id_, true);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Build][Graph] failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
    REPORT_CALL_ERROR("E19999",
                      "GraphManager BuildGraph failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
    return ret;
  }
  GELOGI("[InnerSession:%lu] build graph success, graph_id=%u.", session_id_, graph_id);
  return ret;
}

Status InnerSession::RunGraphAsync(uint32_t graph_id, const std::vector<ge::Tensor> &inputs,
                                   RunAsyncCallback callback) {
  GELOGI("[InnerSession:%lu] run graph on session, graph_id=%u.", session_id_, graph_id);
  UpdateThreadContext(graph_id);
  Status ret = graph_manager_.RunGraphAsync(graph_id, inputs, session_id_, callback);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Run][GraphAsync]failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
    REPORT_CALL_ERROR("E19999",
                      "GraphManager RunGraphAsync failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
    return ret;
  }
  GELOGI("[InnerSession:%lu] run graph async submit success, graph_id=%u.", session_id_, graph_id);
  return ret;
}

Status InnerSession::BuildGraph(uint32_t graph_id, const ContinuousTensorList &inputs) {
  Status ret = SUCCESS;
  if (IsGraphNeedRebuild(graph_id)) {
    FlowModelPtr flow_model = nullptr;
    UpdateThreadContext(graph_id);
    std::vector<GeTensor> ge_inputs;
    const auto &input_list = inputs.GetTensorList();
    for (auto &item : input_list) {
      ge_inputs.push_back(TensorAdapter::AsGeTensor(item));
    }
    {
      // build is not support parallel
      std::lock_guard<std::mutex> lock(mutex_);
      ret = graph_manager_.BuildGraph(graph_id, ge_inputs, flow_model, session_id_, true);
    }
    if (ret != SUCCESS) {
      GELOGE(ret, "[Build][Graph] failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
      REPORT_CALL_ERROR("E19999",
                        "GraphManager BuildGraph failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
      return ret;
    }
  }
  return ret;
}

Status InnerSession::RunGraphAsync(uint32_t graph_id, const ContinuousTensorList &inputs,
                                   RunAsyncCallback callback) {
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED, "[Run][GraphAsync]failed, GraphManager not Init, InnerSession=%lu, graph_id=%u.",
           session_id_, graph_id);
    REPORT_INNER_ERROR("E19999", "GraphAsync failed because GraphManager not Init, InnerSession=%lu, graph_id=%u.",
                       session_id_, graph_id);
    return GE_SESS_INIT_FAILED;
  }
  GELOGI("[InnerSession:%lu] run graph on session, graph_id=%u.", session_id_, graph_id);
  int32_t heterogeneous_flag = 0;
  if (rtGetIsHeterogenous(&heterogeneous_flag) == RT_ERROR_NONE && heterogeneous_flag == 1) {
    GE_CHK_STATUS_RET(BuildGraph(graph_id, inputs), "[Run][GraphAsync] build graph failed.");
    uint32_t model_id = 0U;
    auto ret = graph_manager_.GetGraphModelId(graph_id, model_id);
    if (ret != SUCCESS) {
      GELOGE(ret, "[Get][model] failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
      REPORT_CALL_ERROR("E19999", "Get model failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
      return FAILED;
    }
    auto heterogeneous_executor = ModelManager::GetInstance().GetHeterogeneousModelExecutor(model_id);
    GE_CHECK_NOTNULL(heterogeneous_executor, ",  model_id:%u.", model_id);

    ret = heterogeneous_executor->ExecuteAsync(graph_id, inputs, callback);
    GE_CHK_STATUS_RET(ret, "[Run][GraphAsync]failed, InnerSession:%lu, graph_id=%u, model_id=%u.",
                      session_id_, graph_id, model_id);
  } else {
    UpdateThreadContext(graph_id);
    const auto &input_list = inputs.GetTensorList();
    Status ret = graph_manager_.RunGraphAsync(graph_id, input_list, session_id_, callback);
    if (ret != SUCCESS) {
      GELOGE(ret, "[Run][GraphAsync]failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
      REPORT_CALL_ERROR("E19999",
                        "GraphManager RunGraphAsync failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
      return ret;
    }
  }
  GELOGI("[InnerSession:%lu] run graph async submit success, graph_id=%u.", session_id_, graph_id);
  return SUCCESS;
}

const GraphManager &InnerSession::getGraphManagerObj() const { return graph_manager_; }

void InnerSession::UpdateThreadContext(const std::map<std::string, std::string> &options) const {
  UpdateGlobalSessionContext();
  GetThreadLocalContext().SetGraphOption(options);
}

void InnerSession::UpdateGlobalSessionContext() const {
  {
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    GetThreadLocalContext().SetGlobalOption(GetMutableGlobalOptions());
  }
  GetThreadLocalContext().SetSessionOption(options_);
  GetContext().SetSessionId(session_id_);
  SetTrainFlagOption();
  SetRtSocVersion();
}

void InnerSession::UpdateThreadContext(uint32_t graph_id) {
  auto options = graph_manager_.GetGraphOptions(graph_id);
  if (options == nullptr) {
    GELOGW("graph level options is null.");
    UpdateThreadContext(std::map<std::string, std::string>{});
  } else {
    UpdateThreadContext(*options);
  }
}

bool InnerSession::IsGraphNeedRebuild(uint32_t graph_id) {
  UpdateThreadContext(graph_id);
  return graph_manager_.IsGraphNeedRebuild(graph_id);
}

Status InnerSession::GetAllVariables(std::map<std::string, GeTensorDesc> &all_variables) {
  return VarManager::Instance(session_id_)->GetAllVariables(all_variables);
}

Status InnerSession::GenCheckPointGraph(const std::map<std::string, GeTensorDesc> &all_variables, Graph &graph) {
  return graph_manager_.GenCheckPointGraph(all_variables, graph);
}

Status InnerSession::SaveVariables(const Graph &graph, const std::vector<std::string> &var_names,
                                   const std::vector<Tensor> &outputs, std::vector<Tensor> &var_values) {
  return graph_manager_.SaveVariables(graph, var_names, outputs, var_values);
}

Status InnerSession::AddDumpProperties(const DumpProperties &dump_properties) {
  if (!is_dump_server_inited_) {
    if (dump_properties.IsNeedDumpPath() && (dump_properties.IsDumpOpen() || dump_properties.IsOpDebugOpen())) {
      GE_IF_BOOL_EXEC(AdxDataDumpServerInit() != kDumpStatus,
                      GELOGE(PARAM_INVALID, "[Init][AdxDataDumpServer] failed, session_id:%lu.", session_id_);
                      return PARAM_INVALID)
      GELOGI("Init adx data dump server success");
      is_dump_server_inited_ = true;
    }
  }
  if ((!dump_properties.GetEnableDump().empty()) || (!dump_properties.GetEnableDumpDebug().empty())) {
    // if dump option set, add dump property
    DumpManager::GetInstance().AddDumpProperties(session_id_, dump_properties);
    if (DumpManager::GetInstance().CheckIfAclDumpSet()) {
      GELOGW("Set dump by options and acl simultaneously, will use the option setting.");
    }
    DumpManager::GetInstance().ClearAclDumpSet();
  }
  return SUCCESS;
}

Status InnerSession::RemoveDumpProperties() {
  DumpManager::GetInstance().RemoveDumpProperties(session_id_);
  if (is_dump_server_inited_ && DumpManager::GetInstance().GetDumpPropertiesMap().empty()) {
    GE_IF_BOOL_EXEC(AdxDataDumpServerUnInit() != kDumpStatus,
                    GELOGE(PARAM_INVALID, "[UnInit][AdxDataDumpServer] failed, session_id:%lu.", session_id_);
                    REPORT_INNER_ERROR("E19999", "RemoveDumpProperties failed because AdxDataDumpServerUnInit failed,"
                                       "session_id:%lu", session_id_);
                    return PARAM_INVALID)
    GELOGI("UnInit adx data dump server success");
    is_dump_server_inited_ = false;
  }
  return SUCCESS;
}

void InnerSession::SetRtSocVersion() {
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

void InnerSession::SetTrainFlagOption() {
  auto train_flag = false;
  std::string run_mode;
  if ((GetContext().GetOption(ge::OPTION_GRAPH_RUN_MODE, run_mode) == SUCCESS) && (!run_mode.empty())) {
    if (GraphRunMode(std::strtol(run_mode.c_str(), nullptr, kDecimalSystem)) >= TRAIN) {
      train_flag = true;
    }
  }
  domi::GetContext().train_flag = train_flag;
  GELOGI("train flag is %d in session", train_flag);
}

Status InnerSession::FeedDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                       const std::vector<Tensor> &inputs, const DataFlowInfo &info, int32_t timeout) {
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED, "[Feed][Data]failed because GraphManager not Init, InnerSession:%lu, graph_id:%u.",
           session_id_, graph_id);
    REPORT_INNER_ERROR("E19999",
                       "FeedDataFlowGraph failed because GraphManager not Init, InnerSession:%lu, graph_id:%u.",
                       session_id_, graph_id);
    return GE_SESS_INIT_FAILED;
  }
  UpdateThreadContext(graph_id);
  std::vector<GeTensor> ge_inputs;
  ge_inputs.reserve(inputs.size());
  for (auto &item : inputs) {
    ge_inputs.emplace_back(TensorAdapter::AsGeTensor(item));
  }
  FlowModelPtr flow_model = nullptr;
  Status ret = SUCCESS;
  {
    // build is not support parallel
    std::lock_guard<std::mutex> lock(build_run_mutex_);
    ret = graph_manager_.BuildGraph(graph_id, ge_inputs, flow_model, session_id_, true);
  }
  if (ret != SUCCESS) {
    GELOGE(ret, "[Build][Graph] failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
    REPORT_CALL_ERROR("E19999",
                      "GraphManager BuildGraph failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
    return ret;
  }

  if (!graph_manager_.GetOptionsRunGraphFlag()) {
    GEEVENT("Skip do load model result of get run flag is false.");
    return SUCCESS;
  }
  GE_CHECK_NOTNULL(flow_model, ", InnerSession:%lu graph_id=%u.", session_id_, graph_id);
  auto model_id = flow_model->GetModelId();
  auto heterogeneous_executor = ModelManager::GetInstance().GetHeterogeneousModelExecutor(model_id);
  GE_CHECK_NOTNULL(heterogeneous_executor, ",  model_id:%u.", model_id);
  ret = heterogeneous_executor->FeedData(indexes, ge_inputs, info, timeout);
  if (ret != SUCCESS && ret != ACL_ERROR_GE_REDEPLOYING && ret != ACL_ERROR_GE_SUBHEALTHY) {
    GELOGE(FAILED, "[Feed][Data]failed, InnerSession:%lu, graph_id=%u, model_id=%u.", session_id_, graph_id, model_id);
    return ret;
  }

  GELOGI("[InnerSession:%lu] feed data flow graph success, graph_id=%u, model_id=%u.", session_id_, graph_id, model_id);
  return ret;
}

Status InnerSession::FeedDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                       const std::vector<FlowMsgPtr> &inputs, int32_t timeout) {
  GE_CHK_BOOL_RET_STATUS(init_flag_, GE_SESS_INIT_FAILED,
                         "[Feed][FlowMsg]failed because GraphManager not Init, InnerSession:%lu, graph_id:%u.",
                         session_id_, graph_id);
  UpdateThreadContext(graph_id);
  std::vector<GeTensor> inputs_for_build;
  FlowModelPtr flow_model = nullptr;
  Status ret = SUCCESS;
  {
    // build is not support parallel
    std::lock_guard<std::mutex> lock(build_run_mutex_);
    ret = graph_manager_.BuildGraph(graph_id, inputs_for_build, flow_model, session_id_, true);
  }
  GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, ret,
                         "[Build][Graph] failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);

  if (!graph_manager_.GetOptionsRunGraphFlag()) {
    GEEVENT("Skip do load model result of get run flag is false.");
    return SUCCESS;
  }
  GE_CHECK_NOTNULL(flow_model, ", InnerSession:%lu graph_id=%u.", session_id_, graph_id);
  auto model_id = flow_model->GetModelId();
  auto heterogeneous_executor = ModelManager::GetInstance().GetHeterogeneousModelExecutor(model_id);
  GE_CHECK_NOTNULL(heterogeneous_executor, ",  model_id:%u.", model_id);
  ret = heterogeneous_executor->FeedFlowMsg(indexes, inputs, timeout);
  GE_CHK_BOOL_RET_STATUS((ret == SUCCESS || ret == ACL_ERROR_GE_REDEPLOYING || ret == ACL_ERROR_GE_SUBHEALTHY),
                         ret, "[Feed][FlowMsg]failed, InnerSession:%lu, graph_id=%u, model_id=%u.",
                         session_id_, graph_id, model_id);

  GELOGI("[InnerSession:%lu] feed data flow graph success, graph_id=%u, model_id=%u.", session_id_, graph_id, model_id);
  return ret;
}

Status InnerSession::FeedRawData(uint32_t graph_id, const std::vector<RawData> &raw_data_list, const uint32_t index,
                                 const DataFlowInfo &info, int32_t timeout) {
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED, "[Feed][RawData]failed because GraphManager not Init, InnerSession:%lu, graph_id:%u.",
           session_id_, graph_id);
    REPORT_INNER_ERROR("E19999",
                       "FeedRawData failed because GraphManager not Init, InnerSession:%lu, graph_id:%u.",
                       session_id_, graph_id);
    return GE_SESS_INIT_FAILED;
  }
  FlowModelPtr flow_model = graph_manager_.GetFlowModel(graph_id);
  if (flow_model == nullptr) {
    GELOGE(FAILED, "[Get][FlowModel] failed. Please make sure graph has been build before feed raw data, "
                   "InnerSession:%lu graph_id=%u.", session_id_, graph_id);
    REPORT_INNER_ERROR("E19999", "[Get][FlowModel] failed. Please make sure graph has been build before feed raw data, "
                       "InnerSession:%lu graph_id=%u.", session_id_, graph_id);
    return FAILED;
  }
  GE_CHECK_NOTNULL(flow_model, ", InnerSession:%lu graph_id=%u.", session_id_, graph_id);
  auto model_id = flow_model->GetModelId();
  auto heterogeneous_executor = ModelManager::GetInstance().GetHeterogeneousModelExecutor(model_id);
  GE_CHECK_NOTNULL(heterogeneous_executor, ",  model_id:%u.", model_id);
  const auto ret = heterogeneous_executor->FeedRawData(raw_data_list, index, info, timeout);
  if (ret != SUCCESS && ret != ACL_ERROR_GE_REDEPLOYING && ret != ACL_ERROR_GE_SUBHEALTHY) {
    GELOGE(FAILED, "[Feed][Data]failed, InnerSession:%lu, graph_id=%u, model_id=%u.", session_id_, graph_id, model_id);
    return ret;
  }

  GELOGI("[InnerSession:%lu] feed raw data flow graph success, graph_id=%u, model_id=%u.", session_id_, graph_id, model_id);
  return ret;
}

Status InnerSession::FetchDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                        std::vector<Tensor> &outputs, DataFlowInfo &info, int32_t timeout) {
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED, "[Fetch][Data]failed because GraphManager not Init, InnerSession:%lu, graph_id:%u.",
           session_id_, graph_id);
    REPORT_INNER_ERROR("E19999",
                       "FetchDataFlowGraph failed because GraphManager not Init, InnerSession:%lu, graph_id:%u.",
                       session_id_, graph_id);
    return GE_SESS_INIT_FAILED;
  }

  uint32_t model_id = 0U;
  Status ret = graph_manager_.GetGraphModelId(graph_id, model_id);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Get][model] failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
    REPORT_CALL_ERROR("E19999", "Get model failed, InnerSession:%lu graph_id=%u.", session_id_, graph_id);
    return FAILED;
  }

  std::vector<GeTensor> ge_outputs;
  auto heterogeneous_executor = ModelManager::GetInstance().GetHeterogeneousModelExecutor(model_id);
  GE_CHECK_NOTNULL(heterogeneous_executor, ",  model_id:%u.", model_id);

  ret = heterogeneous_executor->FetchData(indexes, ge_outputs, info, timeout);
  if (ret != SUCCESS && ret != ACL_ERROR_GE_REDEPLOYING && ret != ACL_ERROR_GE_SUBHEALTHY) {
    GELOGE(FAILED, "[Fetch][Data]failed, InnerSession:%lu, graph_id=%u, model_id=%u.", session_id_, graph_id, model_id);
    return ret;
  }
  outputs.clear();
  for (auto &item : ge_outputs) {
    outputs.push_back(TensorAdapter::AsTensor(item));
  }

  GELOGI("[InnerSession:%lu] Fetch data flow graph success, graph_id=%u, model_id=%u.", session_id_, graph_id,
         model_id);
  return ret;
}

Status InnerSession::FetchDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                        std::vector<FlowMsgPtr> &outputs, int32_t timeout) {
  GE_CHK_BOOL_RET_STATUS(init_flag_, GE_SESS_INIT_FAILED,
                         "[Fetch][FlowMsg]failed because GraphManager not Init, InnerSession:%lu, graph_id:%u.",
                         session_id_, graph_id);

  uint32_t model_id = 0U;
  Status ret = graph_manager_.GetGraphModelId(graph_id, model_id);
  GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, FAILED,
                         "[Get][model] failed, InnerSession:%lu graph_id=%u, ret=%u.", session_id_, graph_id, ret);

  auto heterogeneous_executor = ModelManager::GetInstance().GetHeterogeneousModelExecutor(model_id);
  GE_CHECK_NOTNULL(heterogeneous_executor, ",  model_id:%u.", model_id);

  ret = heterogeneous_executor->FetchFlowMsg(indexes, outputs, timeout);
  GE_CHK_BOOL_RET_STATUS((ret == SUCCESS || ret == ACL_ERROR_GE_REDEPLOYING || ret == ACL_ERROR_GE_SUBHEALTHY),
                         ret, "[Fetch][FlowMsg]failed, InnerSession:%lu, graph_id=%u, model_id=%u.",
                         session_id_, graph_id, model_id);

  GELOGI("[InnerSession:%lu] Fetch data flow graph success, graph_id=%u, model_id=%u.", session_id_, graph_id,
         model_id);
  return ret;
}


Status InnerSession::CompileGraph(uint32_t graph_id) {
  GE_CHK_BOOL_RET_STATUS(init_flag_, GE_SESS_INIT_FAILED,
                         "[Check][Session]Failed because GraphManager not init, InnerSession:%lu, graph_id:%u.",
                         session_id_, graph_id);

  UpdateThreadContext(graph_id);
  const auto ret = graph_manager_.CompileGraph(graph_id, session_id_);
  GE_CHK_STATUS_RET(ret, "[Compile][Graph]Failed, InnerSession:%lu, graph_id:%u.", session_id_, graph_id);
  GELOGI("[InnerSession:%lu]Compile graph success, graph_id:%u.", session_id_, graph_id);
  return SUCCESS;
}

Status InnerSession::GetCompiledGraphSummary(uint32_t graph_id, CompiledGraphSummaryPtr &summary) {
  GE_CHK_BOOL_RET_STATUS(init_flag_, GE_SESS_INIT_FAILED,
                         "[Check][Session]Failed because GraphManager not init, InnerSession:%lu, graph_id:%u.",
                         session_id_, graph_id);
  UpdateThreadContext(graph_id);
  return graph_manager_.GetCompiledGraphSummary(graph_id, summary);
}

Status InnerSession::SetGraphConstMemoryBase(uint32_t graph_id, const void *const memory, size_t size) {
  GE_CHK_BOOL_RET_STATUS(init_flag_, GE_SESS_INIT_FAILED,
                         "[Check][Session]Failed because GraphManager not init, InnerSession:%lu, graph_id:%u.",
                         session_id_, graph_id);

  UpdateThreadContext(graph_id);
  const auto ret = graph_manager_.SetConstMemoryBase(graph_id, memory, size);
  GE_CHK_STATUS_RET(ret, "[Set][Memory]Failed, InnerSession:%lu, graph_id:%u, memory:%p, size:%zu.",
                    session_id_, graph_id, memory, size);
  GELOGI("[InnerSession:%lu]Set graph const memory base success, graph_id:%u, memory:%p, size:%zu.",
         session_id_, graph_id, memory, size);
  return SUCCESS;
}

Status InnerSession::UpdateGraphFeatureMemoryBase(uint32_t graph_id, const void *const memory, size_t size) {
  GE_CHK_BOOL_RET_STATUS(init_flag_, GE_SESS_INIT_FAILED,
                         "[Check][Session]Failed because GraphManager not init, InnerSession:%lu, graph_id:%u.",
                         session_id_, graph_id);

  UpdateThreadContext(graph_id);
  const auto ret = graph_manager_.UpdateFeatureMemoryBase(graph_id, memory, size);
  GE_CHK_STATUS_RET(ret, "[Update][Memory]Failed, InnerSession:%lu, graph_id:%u, memory:%p, size:%zu.",
                    session_id_, graph_id, memory, size);
  GELOGI("[InnerSession:%lu]Update graph feature memory base success, graph_id:%u, memory:%p, size:%zu.",
         session_id_, graph_id, memory, size);
  return SUCCESS;
}

Status InnerSession::SetGraphFixedFeatureMemoryBase(uint32_t graph_id, MemoryType type, const void *const memory,
                                                    size_t size) {
  GE_CHK_BOOL_RET_STATUS(init_flag_, GE_SESS_INIT_FAILED,
                         "[Check][Session]Failed because GraphManager not init, InnerSession:%lu, graph_id:%u.",
                         session_id_, graph_id);
  UpdateThreadContext(graph_id);
  const auto ret = graph_manager_.SetFixedFeatureMemoryBase(graph_id, type, memory, size);
  GE_CHK_STATUS_RET(ret, "[Set][Memory]Failed, InnerSession:%lu, graph_id:%u, type:%d, memory:%p, size:%zu.",
                    session_id_, graph_id, type, memory, size);
  return SUCCESS;
}

Status InnerSession::UpdateGraphRefreshableFeatureMemoryBase(uint32_t graph_id, const void *const memory, size_t size) {
  GE_CHK_BOOL_RET_STATUS(init_flag_, GE_SESS_INIT_FAILED,
                         "[Check][Session]Failed because GraphManager not init, InnerSession:%lu, graph_id:%u.",
                         session_id_, graph_id);

  UpdateThreadContext(graph_id);
  const auto ret = graph_manager_.UpdateRefreshableFeatureMemoryBase(graph_id, memory, size);
  GE_CHK_STATUS_RET(ret, "[Update][Memory]Failed, InnerSession:%lu, graph_id:%u, memory:%p, size:%zu.",
                    session_id_, graph_id, memory, size);
  GELOGI("[InnerSession:%lu]Update graph refreshable feature memory base success, graph_id:%u, memory:%p, size:%zu.",
         session_id_, graph_id, memory, size);
  return SUCCESS;
}

Status InnerSession::RegisterExternalAllocator(const void *const stream, AllocatorPtr allocator) const {
  GE_ASSERT_NOTNULL(stream, "stream is nullptr, session_id:%u.", session_id_);
  GE_ASSERT_NOTNULL(allocator, "allocator is nullptr, session_id:%u.", session_id_);

  GELOGI("[InnerSession:%lu]Register external allocator success, stream:%p, allocator:%p.",
         session_id_, stream, allocator.get());
  ExternalAllocatorManager::SetExternalAllocator(stream, allocator);
  return SUCCESS;
}

Status InnerSession::UnregisterExternalAllocator(const void * const stream) const {
  GE_ASSERT_NOTNULL(stream, "stream is nullptr, session_id:%u.", session_id_);

  GELOGI("[InnerSession:%lu]Unregister external allocator success, stream:%p.", session_id_, stream);
  ExternalAllocatorManager::DeleteExternalAllocator(stream);
  return SUCCESS;
}

Status InnerSession::ShardGraphsToFile(const char_t *file_path) {
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED, "[Shard][Graphs] failed because GraphManager not init, InnerSession:%lu.", session_id_);
    REPORT_INNER_ERROR("E19999", "ShardGraphs failed because GraphManager not init, InnerSession:%lu.", session_id_);
    return GE_SESS_INIT_FAILED;
  }
  UpdateGlobalSessionContext();
  const auto ret = graph_manager_.ShardGraphsToFile(session_id_, file_path);
  GE_ASSERT_SUCCESS(ret, "[Shard][Graphs] failed, error code:%u, session_id:%lu.", ret, session_id_);
  return SUCCESS;
}

Status InnerSession::ShardGraphs() {
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED, "[Shard][Graphs] failed because GraphManager not init, InnerSession:%lu.", session_id_);
    REPORT_INNER_ERROR("E19999", "ShardGraphs failed because GraphManager not init, InnerSession:%lu.", session_id_);
    return GE_SESS_INIT_FAILED;
  }
  UpdateGlobalSessionContext();
  const auto ret = graph_manager_.ShardGraphs(session_id_);
  GE_ASSERT_SUCCESS(ret, "[Shard][Graphs] failed, error code:%u, session_id:%lu.", ret, session_id_);
  return SUCCESS;
}

Status InnerSession::SaveGraphsToPb(const char_t *file_path) {
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED, "[Add][Graph] failed because GraphManager not init, InnerSession:%lu.", session_id_);
    REPORT_INNER_ERROR("E19999", "AddGraph failed because GraphManager not init, InnerSession:%lu.", session_id_);
    return GE_SESS_INIT_FAILED;
  }
  GE_ASSERT_NOTNULL(file_path, "[Check][InputArgs] failed, file_path is null");
  UpdateGlobalSessionContext();
  const auto ret = graph_manager_.SaveGraphsToPb(file_path);
  GE_ASSERT_SUCCESS(ret, "[Save][Graphs] failed, error code:%u, session_id:%lu.", ret, session_id_);
  return SUCCESS;
}

Status InnerSession::PaRemapped(const uint64_t va, const uint64_t new_pa, const uint64_t len) const {
  if (!init_flag_) {
    GELOGE(GE_SESS_INIT_FAILED, "[PaRemapped][Graph] failed because GraphManager not init, InnerSession:%lu.",
           session_id_);
    REPORT_INNER_ERROR("E19999", "AddGraph failed because GraphManager not init, InnerSession:%lu.", session_id_);
    return GE_SESS_INIT_FAILED;
  }
  const auto &ordered_graph_ids = graph_manager_.GetOrderedGraphIds();
  GE_ASSERT_TRUE(!(ordered_graph_ids.empty()), "[PaRemapped][Graph]there is no graph, InnerSession:%ld", session_id_);
  Status ret;
  std::vector<std::pair<uint64_t, uint64_t>> cross_ranges;
  for (const auto graph_id : ordered_graph_ids) {
    ret = graph_manager_.PaRemapped(graph_id, va, new_pa, len, cross_ranges);
    if (ret == FAILED) {
      GELOGW("[PaRemapped] va[%lu] pa[%lu] can not remap, graph id:%u.", va, new_pa, graph_id);
      return FAILED;
    }
  }
  return CheckPaRemappedResult(va, len, cross_ranges);
}

Status InnerSession::CheckPaRemappedResult(const uint64_t va, const uint64_t len,
                                           std::vector<std::pair<uint64_t, uint64_t>> &cross_ranges) const {
  if (cross_ranges.empty()) {
    return PARAM_INVALID;
  }
  std::vector<std::pair<uint64_t, uint64_t>> merged_ranges;
  // 排序的参数使用了lambda表达式
  std::sort(
      cross_ranges.begin(), cross_ranges.end(),
      [](const std::pair<uint64_t, uint64_t> &a, const std::pair<uint64_t, uint64_t> &b) { return a.first < b.first; });

  // 第一个区间就可以放进结果集里，后面如果重叠，在merged_ranges上直接合并
  merged_ranges.push_back(cross_ranges[0]);
  for (size_t i = 1UL; i < cross_ranges.size(); i++) {
    // 发现重叠区间或者区间相邻 地址为整数，相邻区间也合并
    if (merged_ranges.back().second >= cross_ranges[i].first ||
        merged_ranges.back().second + 1UL == cross_ranges[i].first) {
      // 合并区间，只更新右边界就好，因为merged_ranges.back()的左边界一定是最小值，因为我们按照左边界排序的
      merged_ranges.back().second = std::max(merged_ranges.back().second, cross_ranges[i].second);
    } else {
      merged_ranges.push_back(cross_ranges[i]);  // 区间不重叠
    }
  }

  if ((merged_ranges.size() == 1UL) && (merged_ranges[0].first == va) &&
      (merged_ranges[0].second == (va + len - 1UL))) {
    return SUCCESS;
  }
  return PARAM_INVALID;
}
}  // namespace ge
