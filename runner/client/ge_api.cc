/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "external/ge/ge_api.h"
#include <atomic>
#include <iostream>
#include <malloc.h>
#include "common/compile_profiling/ge_call_wrapper.h"
#include "common/plugin/datatype_util.h"
#include "common/plugin/plugin_manager.h"
#include "common/plugin/tbe_plugin_manager.h"
#include "common/profiling/profiling_init.h"
#include "common/profiling/profiling_properties.h"
#include "common/util/error_manager/error_manager.h"
#include "external/ge/ge_api_types.h"
#include "external/runtime/rt_error_codes.h"
#include "register/custom_pass_helper.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/debug/log.h"
#include "framework/common/ge_types.h"
#include "framework/executor/ge_executor.h"
#include "framework/memory/memory_api.h"
#include "framework/common/helper/model_helper.h"
#include "graph/detail/model_serialize_imp.h"
#include "graph/ge_context.h"
#include "graph/manager/util/rt_context_util.h"
#include "graph/manager/graph_external_weight_manager.h"
#include "graph/model_serialize.h"
#include "graph/opsproto_manager.h"
#include "register/opp_so_manager.h"
#include "register/op_lib_register_impl.h"
#include "graph/utils/tensor_adapter.h"
#include "graph/utils/type_utils.h"
#include "init/gelib.h"
#include "ir_build/option_utils.h"
#include "proto/ge_api.pb.h"
#include "register/op_registry.h"
#include "runtime/v2/core/debug/kernel_tracing.h"
#include "session/session_manager.h"
#include "session/session_utils.h"
#include "toolchain/plog.h"
#include "common/checker.h"
#include "framework/runtime/subscriber/global_profiler.h"
#include "dflow/base/model/flow_model_om_loader.h"
#include "lib_qos_manager.h"
#include "common/option_supportion_checker.h"
#include "exec_runtime/execution_runtime.h"


namespace {
constexpr int32_t kMaxStrLen = 128;
constexpr uint32_t kExternalErrorCodeMaxValue = 9999999U; // user define error code max value
constexpr size_t kGesizefloat = sizeof(float);
constexpr size_t kGesizehalffloat = sizeof(float) / 2U;
constexpr size_t kGesizefloat8 = sizeof(int8_t);
constexpr size_t kGesizeint8 = sizeof(int8_t);
constexpr size_t kGesizeint16 = sizeof(int16_t);
constexpr size_t kGesizeint32 = sizeof(int32_t);
constexpr size_t kGesizeint64 = sizeof(int64_t);
constexpr size_t kGesizeuint8 = sizeof(uint8_t);
constexpr size_t kGesizebool = sizeof(bool);
constexpr size_t kGesizedouble = sizeof(double);
constexpr size_t kGesizeuint64 = sizeof(uint64_t);
constexpr size_t kGesizeuint16 = sizeof(uint16_t);
constexpr size_t kGesizeuint32 = sizeof(uint32_t);
constexpr char const *kAutoFuseEnableOption = "--enable_autofuse";
constexpr char const *kSliceScheduleOption = "--experimental_enable_jit_executor_v2";

std::map<ge::DataType, size_t> CONST_OPDATA_TYPE_SIZE_MAP = {
    {ge::DT_FLOAT, kGesizefloat},   {ge::DT_FLOAT16, kGesizehalffloat}, {ge::DT_INT8, kGesizeint8},
    {ge::DT_INT16, kGesizeint16},   {ge::DT_INT32, kGesizeint32},       {ge::DT_INT64, kGesizeint64},
    {ge::DT_UINT8, kGesizeuint8},   {ge::DT_UINT16, kGesizeuint16},     {ge::DT_UINT32, kGesizeuint32},
    {ge::DT_UINT64, kGesizeuint64}, {ge::DT_DOUBLE, kGesizedouble},     {ge::DT_BOOL, kGesizebool},
    {ge::DT_HIFLOAT8, kGesizefloat8}, {ge::DT_FLOAT8_E5M2, kGesizefloat8}, {ge::DT_FLOAT8_E4M3FN, kGesizefloat8},
    {ge::DT_FLOAT8_E8M0, kGesizefloat8}, {ge::DT_FLOAT6_E3M2, kGesizefloat8}, {ge::DT_FLOAT6_E2M3, kGesizefloat8},
    {ge::DT_FLOAT4_E2M1, kGesizefloat8}, {ge::DT_FLOAT4_E1M2, kGesizefloat8},
};

ge::Status InitProfiling(const std::map<std::string, std::string> &options) {
  GELOGD("InitProfiling.");
  const ge::Status ret = ge::ProfilingInit::Instance().Init(options);
  if (ret != ge::SUCCESS) {
    GELOGE(ge::FAILED, "[Init][Profiling] Profiling init failed.");
    return ge::FAILED;
  }
  return ge::SUCCESS;
}

void SetOptionNameMap(const std::map<std::string, std::string> &options) {
  const auto iter = options.find(ge::OPTION_NAME_MAP);
  if (iter != options.end()) {
    (void)ge::GetContext().SetOptionNameMap(iter->second);
  }
}

void ShutDownProfiling() {
  GELOGD("Profiling shut down.");
  ge::ProfilingInit::Instance().ShutDownProfiling();
}

// dfx for RunGraphAsync, log error on error return
void RunGraphAsyncCallback(ge::Status ret, uint64_t session_id, uint32_t graph_id, std::vector<ge::Tensor> &outputs,
                           ge::RunAsyncCallback callback) {
  if ((ret != ge::SUCCESS) && (ret != ge::END_OF_SEQUENCE)) {
    GELOGE(ret, "Run graph async failed, error code:%u, session_id:%lu, graph_id:%u", ret, session_id, graph_id);
    REPORT_INNER_ERROR("E19999", "Run graph async failed, error code:%u, session_id:%lu, graph_id:%u", ret, session_id,
                       graph_id);
  }
  if (callback != nullptr) {
    callback(ret, outputs);
  }
  GELOGI("run graph async finished, session_id: %lu, graph_id: %u, result=%u", session_id, graph_id, ret);
}

bool EnableSliceSchedule() {
  static const bool kSliceSheduleEnable = ((ge::GetAutofuseFlagValue(kAutoFuseEnableOption) == "true") &&
      (ge::GetAutofuseFlagValue(kSliceScheduleOption) == "true"));
  return kSliceSheduleEnable;
}
}  // namespace

static std::atomic_bool g_ge_initialized{false};
static std::mutex g_ge_release_mutex;  // GEFinalize and ~Session use
static std::shared_ptr<ge::SessionManager> g_session_manager;

ge::SessionManager *GetSessionManager() {
  return g_session_manager.get();
}

namespace ge {
namespace {
  void ConstructSession(const std::map<std::string, std::string> &options, SessionId &session_id) {
    ErrorManager::GetInstance().SetStage(error_message::kInitialize, error_message::kOther);
    GELOGT(TRACE_INIT, "Session Constructor start");
    ErrorManager::GetInstance().GenWorkStreamIdDefault();
    // check init status
    session_id = 0U;
    if (!g_ge_initialized) {
      GELOGE(GE_CLI_GE_NOT_INITIALIZED, "Construct session failed because lack GEInitialize call before.");
      REPORT_INNER_ERROR("E19999", "Construct session failed because lack GEInitialize call before.");
      return;
    }
    // call Initialize
    if (GEAPICheckSupportedSessionOptions(options) != SUCCESS) {
      GELOGW("[Check][Param] Check supported options failed.");
    }
    uint64_t tmp_session_id = 0UL;
    const Status ret = g_session_manager->CreateSession(options, tmp_session_id);
    // failed guarder, should call GE_DISMISS_GUARD if success
    GE_DISMISSABLE_GUARD(create_failed,
                         ([tmp_session_id]() {g_session_manager->DestroySession(tmp_session_id);}));
    if (ret != SUCCESS) {
      GELOGE(ret, "Construct session failed, error code:%u.", ret);
      REPORT_CALL_ERROR("E19999", "Construct session failed, error code:%u.", ret);
      return;
    }

    session_id = tmp_session_id;
    GE_DISMISS_GUARD(create_failed);
    GELOGT(TRACE_STOP, "Session construct finished, session id is %lu", session_id);
  }
} // namespace
size_t SessionUtils::NumSessions() {
  std::lock_guard<std::mutex> lock(g_ge_release_mutex);
  return g_session_manager != nullptr ? g_session_manager->NumSessions() : 0U;
}

static Status CheckOptionsValid(const std::map<std::string, std::string> &options) {
  const auto &iter = options.find("ge.autoTuneMode");
  if ((iter != options.end()) && (!iter->second.empty())) {
    REPORT_INNER_ERROR("E19999",
                       "Options unsupport, [ge.autoTuneMode] has been discarded. Please use AOE tool for tuning.");
    GELOGE(FAILED,
           "[Check][Param]Options unsupport, [ge.autoTuneMode] has been discarded. Please use AOE tool for tuning.");
    return FAILED;
  }

  // check job_id is valid
  const auto &job_id_iter = options.find(OPTION_EXEC_JOB_ID);
  if (job_id_iter != options.end()) {
    if (job_id_iter->second.length() > static_cast<size_t>(kMaxStrLen)) {
      GELOGE(PARAM_INVALID,
             "[Check][JobId]Failed, the job_id [%s] std::string length: %zu > max std::string length: %d",
             job_id_iter->second.c_str(), job_id_iter->second.length(), kMaxStrLen);
      REPORT_INPUT_ERROR("E10051", std::vector<std::string>({"id", "length"}),
                         std::vector<std::string>({job_id_iter->second,
                         std::to_string(kMaxStrLen)}));
      return FAILED;
    }
  }

  GE_ASSERT_SUCCESS(CheckPrecisionModeParamValid(options));
  GE_ASSERT_SUCCESS(CheckModifyMixlistParamValid(options));
  GE_ASSERT_SUCCESS(CheckOptionValidValues(options, OPTION_FEATURE_BASE_REFRESHABLE, kFeatureMapRefreshOptions));
  GE_ASSERT_SUCCESS(CheckOptionValidValues(options, OPTION_CONST_LIFECYCLE, kConstLifecycleOptions));
  GE_ASSERT_SUCCESS(CheckOptionValidValues(options, ENABLE_SINGLE_STREAM, kBoolOptions));
  GE_ASSERT_SUCCESS(CheckOptionValidThreshold(options, OPTION_HOST_SCHEDULING_MAX_THRESHOLD));
  GE_ASSERT_SUCCESS(CheckOptionValidValues(options, TILING_SCHEDULE_OPTIMIZE, kStateOptions));
  GE_ASSERT_GRAPH_SUCCESS(CheckOptimizationOptionValid(options));
  return SUCCESS;
}

Status InitializeExecutionRuntime(const std::map<std::string, std::string> &options) {
  if (ExecutionRuntime::GetInstance() == nullptr) {
    if (ExecutionRuntime::IsHeterogeneous()) {
      GE_CHK_STATUS_RET_NOLOG(ExecutionRuntime::InitHeterogeneousRuntime(options));
    }
    GELOGI("Execution runtime initialize success.");
  }
  return SUCCESS;
}

// Initialize GE, prepare for execution, call GELib::Initialize
static Status GEInitializeImpl(const std::map<std::string, std::string> &options) {
  GE_TIMESTAMP_START(GEInitializeAll);
  ErrorManager::GetInstance().GenWorkStreamIdDefault();
  GELOGT(TRACE_INIT, "GEInitialize start");
  for (const auto &item : options) {
    GELOGI("GE option: %s, value: %s.", item.first.c_str(), item.second.c_str());
  }

  // 0.check init status
  if (g_ge_initialized) {
    GELOGW("GEInitialize is called more than once");
    return SUCCESS;
  }
  GE_TIMESTAMP_START(GEAPICheckSupportedGlobalOptions);
  if (GEAPICheckSupportedGlobalOptions(options) != SUCCESS) {
    GELOGW("[Check][Param] Check supported options failed.");
  }
  GE_TIMESTAMP_EVENT_END(GEAPICheckSupportedGlobalOptions, "GEInitialize::GEAPICheckSupportedGlobalOptions");

  // 2. init error ErrorManager
  const std::string &path_base = ge::GELib::GetPath();
  Status ret = static_cast<uint32_t>(ErrorManager::GetInstance().Init(path_base));
  if (ret != SUCCESS) {
    GELOGE(GE_CLI_INIT_FAILED, "[Init][PathBase]Init failed when pass param path_base:%s", path_base.c_str());
    REPORT_CALL_ERROR("E19999", "Init failed when pass param path_base:%s", path_base.c_str());
    return ret;
  }

  SetOptionNameMap(options);

  // 3. check options is valid
  ErrorManager::GetInstance().SetStage(error_message::kInitialize, error_message::kOther);
  GE_TIMESTAMP_START(CheckOptionsValid);
  GE_ASSERT_SUCCESS(CheckOptionsValid(options));
  GE_TIMESTAMP_EVENT_END(CheckOptionsValid, "GEInitialize::CheckOptionsValid");

  // 4. init OpsProto lib plugin
  GE_ASSERT_GRAPH_SUCCESS(OpLibRegistry::GetInstance().PreProcessForCustomOp());
  ErrorManager::GetInstance().SetStage(error_message::kInitialize, error_message::kOpsProtoInit);
  std::string opsproto_path;
  ret = PluginManager::GetOpsProtoPath(opsproto_path);
  if (ret != SUCCESS) {
    GELOGW("Failed to get ops proto path!");
  }
  OpsProtoManager *manager = OpsProtoManager::Instance();
  std::map<std::string, std::string> option_tmp;
  (void)option_tmp.emplace(std::pair<std::string, std::string>(string("ge.opsProtoLibPath"), opsproto_path));
  GE_TIMESTAMP_START(GEInitialize);
  const bool is_proto_init = manager->Initialize(option_tmp);
  GE_TIMESTAMP_EVENT_END(GEInitialize, "GEInitialize::ManagerInitialize");
  if (!is_proto_init) {
    GELOGE(GE_CLI_INIT_FAILED, "[Init][OpsProtoPath]Loading OpsProto lib plugin failed, OpsProtoPath:%s invalid.",
           opsproto_path.c_str());
    REPORT_CALL_ERROR("E19999", "Loading OpsProto lib plugin failed, OpsProtoPath:%s invalid", opsproto_path.c_str());
    return FAILED;
  }
  OppSoManager::GetInstance().LoadOppPackage();
  GE_ASSERT_SUCCESS(CustomPassHelper::Instance().Load());

  ge::GetContext().Init();

  // 5. init profiling
  GE_TIMESTAMP_START(InitProfiling);
  ret = InitProfiling(options);
  if (ret != SUCCESS) {
    GELOGE(GE_CLI_INIT_FAILED, "[Init][Profiling]Failed, error code = %u", ret);
    return FAILED;
  }
  GE_TIMESTAMP_EVENT_END(InitProfiling, "GEInitialize::InitProfiling");

  const QosErrorCode qos_ret = RT_INIT_QOS_CONFIG();
  GE_ASSERT_TRUE(((qos_ret == QosErrorCode::QOS_SUCCESS) || (qos_ret == QosErrorCode::QOS_NULL_FUNC)),
                 "rtInitQosConfig failed, ret=%d", qos_ret);

  // 6. init tbe PluginManager
  ErrorManager::GetInstance().SetStage(error_message::kInitialize, error_message::kOpsProtoInit);
  GE_TIMESTAMP_START(InitPreparation);
  TBEPluginManager::Instance().InitPreparation(options);
  GE_TIMESTAMP_EVENT_END(InitPreparation, "GEInitialize::InitPreparation");

  // 7. gelib Initialize
  ErrorManager::GetInstance().SetStage(error_message::kInitialize, error_message::kOther);
  GE_TIMESTAMP_START(GELibInitialize);
  ret = ge::GELib::Initialize(options);
  GE_TIMESTAMP_EVENT_END(GELibInitialize, "GEInitialize::GELibInitialize");
  if (ret != SUCCESS) {
    GELOGE(GE_CLI_INIT_FAILED, "[Init][GELib]Failed, error code = %u", ret);
    return FAILED;
  }

  // 8. init session manager
  ErrorManager::GetInstance().SetStage(error_message::kInitialize, error_message::kOther);
  GELOGI("sessionManager initial.");
  GE_TIMESTAMP_START(SessionManagerInitialize);
  g_session_manager = MakeShared<ge::SessionManager>();
  if (g_session_manager == nullptr) {
    GELOGE(GE_CLI_INIT_FAILED, "[Init][Create]SessionManager failed");
    return FAILED;
  }
  ret = g_session_manager->Initialize(options);
  GE_TIMESTAMP_EVENT_END(SessionManagerInitialize, "InnerInitialize::SessionManagerInitialize");
  if (ret != SUCCESS) {
    GELOGE(ret, "[Init][SessionManager] GE session manager initial failed.");
    REPORT_CALL_ERROR("E19999", "SessionManager initialize failed.");
    return ret;
  }

  // 9. init GeExecutor
  ErrorManager::GetInstance().SetStage(error_message::kInitialize, error_message::kOther);
  GELOGI("GeExecutor initial.");
  GE_TIMESTAMP_START(GeExecutorInitialize);
  ret = GeExecutor::Initialize(options);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Init][GeExecutor] GeExecutor initialize failed.");
    REPORT_CALL_ERROR("E19999", "GeExecutor initialize failed.");
    return ret;
  }
  GE_TIMESTAMP_EVENT_END(GeExecutorInitialize, "GeExecutor::Initialize");
  GE_TIMESTAMP_START(InitializeExecutionRuntime);
  GE_CHK_STATUS_RET(InitializeExecutionRuntime(options), "Failed to init execution runtime");
  GE_TIMESTAMP_EVENT_END(InitializeExecutionRuntime, "InitializeExecutionRuntime");
  // 7. init ge init status, first time calling initialize
  if (!g_ge_initialized) {
    g_ge_initialized = true;
  }

  GELOGT(TRACE_STOP, "GEInitialize finished");
  GE_TIMESTAMP_EVENT_END(GEInitializeAll, "GEInitialize::All");
  return ret;
}

// Initialize GE, prepare for execution, call GELib::Initialize
Status GEInitialize(const std::map<std::string, std::string> &options) {
  ErrorManager::GetInstance().SetStage(error_message::kInitialize, error_message::kOther);
  if (static_cast<uint32_t>(DlogReportInitialize()) != SUCCESS) {
    GELOGW("Dlog report device log initialize failed.");
  }

  const auto ret = GEInitializeImpl(options);
  if (ret != SUCCESS) {
    GELOGE(ret, "[GEInit] GEInitialize failed, error code:%u.", ret);
    REPORT_INNER_ERROR("E19999", "GEInitialize failed.");
  }
  return ret;
}

Status GEInitialize(const std::map<AscendString, AscendString> &options) {
  ErrorManager::GetInstance().SetStage(error_message::kInitialize, error_message::kOther);
  std::map<std::string, std::string> str_options;
  for (const auto &option_item : options) {
    if (option_item.first.GetLength() == 0) {
      GELOGE(FAILED, "[Check][Param] GEInitialize failed, option key is empty.");
      REPORT_INNER_ERROR("E19999", "Check parameter's options invalid, option key is empty.");
      return FAILED;
    }
    const std::string &key =
        std::string(option_item.first.GetString(), option_item.first.GetLength());
    const std::string &val =
        std::string(option_item.second.GetString(), option_item.second.GetLength());
    str_options[key] = val;
  }

  if (static_cast<uint32_t>(DlogReportInitialize()) != SUCCESS) {
    GELOGW("Dlog report device log initialize failed.");
  }

  const auto ret = GEInitializeImpl(str_options);
  if (ret != SUCCESS) {
    GELOGE(ret, "[GEInit] GEInitialize failed, error code:%u.", ret);
    REPORT_INNER_ERROR("E19999", "GEInitialize failed.");
  }
  return ret;
}

// GE finalize, releasing all resources
Status GEFinalize() {
  GRAPH_PROFILING_REG(gert::GeProfInfoType::kGEFinalize);
  // check init status
  if (!g_ge_initialized) {
    GELOGW("[FINAL]GEFinalize is called before GEInitialize");
    return SUCCESS;
  }
  std::lock_guard<std::mutex> lock(g_ge_release_mutex);
  ErrorManager::GetInstance().SetStage(error_message::kFinalize, error_message::kFinalize);
  ErrorManager::GetInstance().GenWorkStreamIdDefault();
  GELOGT(TRACE_INIT, "GEFinalize start");

  GELOGI("SessionManager finalization.");
  if (g_session_manager != nullptr) {
    (void)g_session_manager->Finalize();  // always success.
  }
  ShutDownProfiling();

  (void)CustomPassHelper::Instance().Unload();
  // call Finalize
  (void)GeExecutor::FinalizeEx();
  ExecutionRuntime::FinalizeExecutionRuntime();
  Status ret = SUCCESS;
  Status middle_ret;
  std::shared_ptr<GELib> ge_lib = GELib::GetInstance();
  if (ge_lib != nullptr) {
    middle_ret = ge_lib->Finalize();
    GELOGI("GEFinalize finalize gelib ret=%u", middle_ret);
    if (middle_ret != SUCCESS) {
      ret = middle_ret;
    }
  }

  middle_ret = TBEPluginManager::Instance().Finalize();
  if (middle_ret != SUCCESS) {
    ret = middle_ret;
  }

  if (g_ge_initialized && (ret == SUCCESS)) {
    // Unified destruct rt_context
    RtContextUtil::GetInstance().DestroyAllRtContexts();
    g_ge_initialized = false;
  }

  // to avoid memory fragment, use malloc_trim to back free stack to system
  (void)malloc_trim(0);

  if (static_cast<uint32_t>(DlogReportFinalize()) != SUCCESS) {
    GELOGW("Dlog report device log finalize failed.");
  }

  GELOGT(TRACE_STOP, "GEFinalize finished");
  return ret;
}

std::string GEGetErrorMsg() {
  return ErrorManager::GetInstance().GetErrorMessage();
}

ge::AscendString GEGetErrorMsgV2() {
  const auto &error_msg = ErrorManager::GetInstance().GetErrorMessage();
  return ge::AscendString(error_msg.c_str(), error_msg.length());
}

std::string GEGetWarningMsg() {
  return ErrorManager::GetInstance().GetWarningMessage();
}

ge::AscendString GEGetWarningMsgV2() {
  const auto &warning_msg = ErrorManager::GetInstance().GetWarningMessage();
  return ge::AscendString(warning_msg.c_str(), warning_msg.length());
}

Status GetModelDistributeDesc(const void *data, const uint64_t length, ModelDistibuteDesc &model_dist_desc) {
  if ((data == nullptr) || (length == 0UL)) {
    GELOGE(FAILED, "Get nullptr data or zero length is invalid.");
    return FAILED;
  }
  ModelData model_data;
  model_data.model_data = const_cast<void *> (data);
  model_data.model_len = length;
  const ModelHelper model_helper;
  const ModelFileHeader *model_header = nullptr;
  auto ret = model_helper.GetModelFileHead(model_data, model_header);
  if (ret != SUCCESS) {
    GELOGE(FAILED, "[Get][ModelHeader] Get model header failed.");
    return FAILED;
  }
  GE_CHECK_NOTNULL(model_header);
  if (model_header->modeltype != ge::MODEL_TYPE_FLOW_MODEL) {
    GELOGE(FAILED, "[Check][ModelHeader] failed. Input model is not a flow model for distribute");
    return FAILED;
  }
  auto flow_model = MakeShared<FlowModel>();
  GE_CHECK_NOTNULL(flow_model);
  ret = FlowModelOmLoader::LoadToFlowModelDesc(model_data, flow_model);
  if (ret != SUCCESS) {
    GELOGE(FAILED, "[Load][ToFlowModel] failed.");
    return FAILED;
  }
  const auto &device_to_rank_ids = flow_model->GetDeviceToRankIds();
  model_dist_desc.logic_device_number = static_cast<uint32_t>(device_to_rank_ids.size());
  return SUCCESS;
}

  namespace {

}

// Initialize session，which calls innerSession
Session::Session(const std::map<std::string, std::string> &options) {
  ConstructSession(options, sessionId_);
}

Session::Session(const std::map<AscendString, AscendString> &options) {
  std::map<std::string, std::string> str_options;
  for (auto &option_item : options) {
    if (option_item.first.GetLength() == 0) {
      GELOGE(FAILED, "Construct session failed, option key is empty.");
      REPORT_INNER_ERROR("E19999", "Construct session failed, option key is empty.");
      return;
    }
    const std::string &key = option_item.first.GetString();
    const std::string &val = option_item.second.GetString();
    str_options[key] = val;
  }
  ConstructSession(str_options, sessionId_);
}

// session destructor
Session::~Session() {
  ErrorManager::GetInstance().SetStage(error_message::kFinalize, error_message::kFinalize);
  GELOGT(TRACE_INIT, "Start to destroy session.");
  // 0.check init status
  if (!g_ge_initialized) {
    GELOGW("GE is not yet initialized or is finalized.");
    return;
  }
  ExternalWeightManagerPool::Instance().RemoveManager(sessionId_);
  Status ret = FAILED;
  std::lock_guard<std::mutex> lock(g_ge_release_mutex);
  try {
    const uint64_t session_id = sessionId_;
    // call DestroySession
    GELOGT(TRACE_RUNNING, "Session id is %lu", session_id);
    ret = g_session_manager->DestroySession(session_id);
  } catch (google::protobuf::FatalException &e) {
    (void)e;
    GELOGE(GE_CLI_SESS_DESTROY_FAILED, "[Destructor][Session]Failed: an exception occurred");
    REPORT_CALL_ERROR("E19999", "Failed to destroy session: an exception occurred");
  }

  // check return status, return, update session id if success
  if (ret != SUCCESS) {
    GELOGE(ret, "[Destructor][Session]Failed, error code:%u.", ret);
    REPORT_CALL_ERROR("E19999", "Destroy session failed, error code:%u.", ret);
  }

  GELOGT(TRACE_STOP, "Session has been successfully destroyed");
}

// Add Graph
Status Session::AddGraph(uint32_t graph_id, const Graph &graph) {
  std::map<AscendString, AscendString> options;
  return AddGraph(graph_id, graph, options);
}

// Add Graph
Status Session::AddGraph(uint32_t graph_id, const Graph &graph, const std::map<std::string, std::string> &options) {
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  if (GEAPICheckSupportedGraphOptions(options) != SUCCESS) {
    GELOGW("[Check][Param] Check supported options failed.");
  }
  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "Add graph failed, session_id:%lu.", sessionId_);
  const UserGraphsManagerPtr user_graphs_manager = g_session_manager->GetUserGraphsManager(sessionId_);
  GE_CHK_BOOL_RET_STATUS(user_graphs_manager != nullptr, FAILED, "Add graph failed, session_id:%lu.", sessionId_);

  GRAPH_PROFILING_REG(gert::GeProfInfoType::kAddGraph);
  ErrorManager::GetInstance().SetStage(error_message::kModelCompile, error_message::kOther);
  AscendString graph_name;
  GE_ASSERT_SUCCESS(graph.GetName(graph_name), "Add graph failed, get graph name failed.");
  GELOGT(TRACE_INIT, "Start to add graph in Session. graph_id: %u, graph_name: %s, session_id: %lu.", graph_id,
         graph_name.GetString(), sessionId_);
  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  GELOGD("Adding graph to session, graph_id: %u", graph_id);

  Status ret = FAILED;
  const bool is_enable_slice_schedule = EnableSliceSchedule();
  if (is_enable_slice_schedule) {
    ret = user_graphs_manager->AddGraph(graph_id, graph, options);
  } else {
    ret = inner_session->AddGraph(graph_id, graph, options);
  }
  GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, FAILED, "Add graph failed, error code:%u, session_id:%lu, graph_id:%u.", ret,
                         sessionId_, graph_id);

  GELOGD("AddGraph finished in Session, graph_id: %u, is_enable_slice_schedule:%u", graph_id, is_enable_slice_schedule);
  return ret;
}

// Add Graph
Status Session::AddGraph(uint32_t graph_id, const Graph &graph, const std::map<AscendString, AscendString> &options) {
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "Add graph failed, session_id:%lu.", sessionId_);
  const UserGraphsManagerPtr user_graphs_manager = g_session_manager->GetUserGraphsManager(sessionId_);
  GE_CHK_BOOL_RET_STATUS(user_graphs_manager != nullptr, FAILED, "Add graph failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().SetStage(error_message::kModelCompile, error_message::kOther);
  AscendString graph_name;
  GE_ASSERT_SUCCESS(graph.GetName(graph_name), "Add graph failed, get graph name failed.");
  GELOGT(TRACE_INIT, "Start to add graph in Session. graph_id: %u, graph_name: %s, session_id: %lu.", graph_id,
         graph_name.GetString(), sessionId_);
  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  std::map<std::string, std::string> str_options;
  for (auto &option_item : options) {
    if (option_item.first.GetLength() == 0) {
      GELOGE(FAILED, "Add graph failed, option key is empty.");
      REPORT_INNER_ERROR("E19999", "Add graph failed, option key is empty.");
      return FAILED;
    }

    const std::string &key = option_item.first.GetString();
    const std::string &val = option_item.second.GetString();
    str_options[key] = val;
  }

  if (GEAPICheckSupportedGraphOptions(str_options) != SUCCESS) {
    GELOGW("[Check][Param] Check supported options failed.");
  }
  GELOGD("Adding graph to session");
  Status ret = FAILED;
  auto isEnableSliceSchedule = EnableSliceSchedule();
  if (isEnableSliceSchedule) {
    ret = user_graphs_manager->AddGraph(graph_id, graph, str_options);
  } else {
    ret = inner_session->AddGraph(graph_id, graph, str_options);
  }

  GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, FAILED, "Add graph failed, error code:%u, session_id:%lu, graph_id:%u.", ret,
                         sessionId_, graph_id);

  GELOGD("AddGraph finished in Session, graph_id: %u, isEnableSliceSchedule:%u", graph_id, isEnableSliceSchedule);
  return SUCCESS;
}

Status Session::AddGraphWithCopy(uint32_t graph_id, const Graph &graph) {
  const std::map<AscendString, AscendString> options;
  return AddGraphWithCopy(graph_id, graph, options);
}

// Add Graph With Copy
Status Session::AddGraphWithCopy(uint32_t graph_id, const Graph &graph,
                                 const std::map<AscendString, AscendString> &options) {
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "Add graph failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().SetStage(error_message::kModelCompile, error_message::kOther);
  AscendString graph_name;
  GE_ASSERT_SUCCESS(graph.GetName(graph_name), "Add graph failed, get graph name failed.");
  GELOGT(TRACE_INIT, "Start to add graph in Session. graph_id: %u, graph_name: %s, session_id: %lu.", graph_id,
         graph_name.GetString(), sessionId_);
  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  std::map<std::string, std::string> str_options;
  for (auto it = options.begin(); it != options.end(); ++it) {
    (void)str_options.emplace(it->first.GetString(), it->second.GetString());
  }

  if (GEAPICheckSupportedGraphOptions(str_options) != SUCCESS) {
    GELOGW("[Check][Param] Check supported options failed.");
  }

  GELOGD("Adding graph to session");
  const Status ret = inner_session->AddGraphWithCopy(graph_id, graph, str_options);
  GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, FAILED, "Add graph failed, error code:%u, session_id:%lu, graph_id:%u.", ret,
                         sessionId_, graph_id);

  GELOGD("AddGraph finished in Session.");
  return ret;
}

// Remove Graph
Status Session::RemoveGraph(uint32_t graph_id) {
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "Remove graph failed, session_id:%lu.", sessionId_);
  const UserGraphsManagerPtr user_graphs_manager = g_session_manager->GetUserGraphsManager(sessionId_);
  GE_CHK_BOOL_RET_STATUS(user_graphs_manager != nullptr, FAILED, "Remove graph failed, session_id:%lu.", sessionId_);

  GRAPH_PROFILING_REG(gert::GeProfInfoType::kRemoveGraph);
  ErrorManager::GetInstance().SetStage(error_message::kModelCompile, error_message::kOther);
  GELOGT(TRACE_INIT, "Session RemoveGraph start, graph_id: %u", graph_id);
  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  // call RemoveGraph
  Status ret = FAILED;
  auto isEnableSliceSchedule = EnableSliceSchedule();
  if (isEnableSliceSchedule) {
    ret = user_graphs_manager->RemoveGraph(graph_id);
  } else {
    ret = inner_session->RemoveGraph(graph_id);
  }
  GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, FAILED, "Remove graph failed, error code:%u, session_id:%lu, graph_id:%u.",
                         ret, sessionId_, graph_id);

  GELOGT(TRACE_STOP, "Session RemoveGraph finished, graph_id: %u, isEnableSliceSchedule:%u", graph_id, isEnableSliceSchedule);
  return ret;
}

// Print Output Result
static void PrintOutputResult(std::vector<Tensor> &outputs) {
  if (outputs.empty() || (outputs[0].GetData() == nullptr)) {
    GELOGW("outputs is empty or data is nullptr.");
    return;
  }

  const DataType data_type = outputs[0].GetTensorDesc().GetDataType();
  if (CONST_OPDATA_TYPE_SIZE_MAP.find(data_type) == CONST_OPDATA_TYPE_SIZE_MAP.end()) {
    GELOGI("DataType %s has not defined size", TypeUtils::DataTypeToSerialString(data_type).c_str());
    return;
  }
  // take first 10 at most
  for (size_t i = 0UL; (i < 10UL) && (i < (outputs[0].GetSize() / CONST_OPDATA_TYPE_SIZE_MAP[data_type])); ++i) {
    switch (data_type) {
      case DT_BOOL:
      case DT_INT8:
      case DT_UINT8:
      case DT_HIFLOAT8: case DT_FLOAT8_E5M2: case DT_FLOAT8_E4M3FN:
      case DT_FLOAT8_E8M0: case DT_FLOAT6_E3M2: case DT_FLOAT6_E2M3:
      case DT_FLOAT4_E2M1: case DT_FLOAT4_E1M2:
        GELOGI("output data[%zu]=%d", i, *(reinterpret_cast<int8_t *>(outputs[0].GetData()) + i));
        break;
      case DT_INT16:
      case DT_UINT16:
        GELOGI("output data[%zu]=%d", i, *(reinterpret_cast<int16_t *>(outputs[0].GetData()) + i));
        break;
      case DT_INT32:
      case DT_UINT32:
        GELOGI("output data[%zu]=%d", i, *(reinterpret_cast<int32_t *>(outputs[0].GetData()) + i));
        break;
      case DT_INT64:
      case DT_UINT64:
        GELOGI("output data[%zu]=%ld", i, *(reinterpret_cast<int64_t *>(outputs[0].GetData()) + i));
        break;
      case DT_FLOAT:
        GELOGI("output data[%zu]=%f", i, *(reinterpret_cast<float *>(outputs[0].GetData()) + i));
        break;
      case DT_DOUBLE:
        GELOGI("output data[%zu]=%lf", i, *(reinterpret_cast<double *>(outputs[0].GetData()) + i));
        break;
      default:
        GELOGI("Output datatype %s is not supported.", TypeUtils::DataTypeToSerialString(data_type).c_str());
        return;
    }
  }
}

// Run Graph
Status Session::RunGraph(uint32_t graph_id, const std::vector<Tensor> &inputs, std::vector<Tensor> &outputs) {
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "Run graph failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().SetStage(error_message::kModelCompile, error_message::kOther);
  GELOGI("Session RunGraph start, session_id: %lu, graph_id: %u, input size %zu, output size %zu",
         sessionId_, graph_id, inputs.size(), outputs.size());

  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  // call RunGraph
  Status ret = inner_session->RunGraph(graph_id, inputs, outputs);
  // check return status
  const bool need_convert_error_code = (ret == RT_ERROR_TO_GE_STATUS(ACL_ERROR_RT_QUEUE_EMPTY));
  ret = need_convert_error_code ? ACL_ERROR_GE_MODEL_EXECUTE_TIMEOUT : ret;
  const auto status = ret > kExternalErrorCodeMaxValue ? FAILED : ret;
  GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, status,
                         "Run graph failed, error code:%u, session_id:%lu, graph_id:%u.", ret, sessionId_, graph_id);

  // print output
  if (outputs.size() > 0) {
    PrintOutputResult(outputs);
  }

  // return
  GELOGI("Session RunGraph finished");
  return ret;
}

Status Session::RunGraph(uint32_t graph_id, const ContinuousTensorList &inputs, std::vector<Tensor> &outputs) {
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Run][Graph]construct session failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "Run graph failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().SetStage(error_message::kModelCompile, error_message::kOther);
  GELOGI("Session RunGraph start, session_id: %lu, graph_id: %u, output size %zu",
         sessionId_, graph_id, outputs.size());

  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  // call RunGraph
  const Status ret = inner_session->RunGraph(graph_id, inputs, outputs);
  GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, FAILED, "Run graph failed, error code:%u, session_id:%lu, graph_id:%u.", ret,
                         sessionId_, graph_id);

  // print output
  if (outputs.size() > 0) {
    PrintOutputResult(outputs);
  }

  // return
  GELOGI("Session RunGraph finished");
  return ret;
}

// Run Graph with stream Asynchronously
Status Session::RunGraphWithStreamAsync(uint32_t graph_id, void *stream, const std::vector<Tensor> &inputs,
                                        std::vector<Tensor> &outputs) {
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "Run graph with stream async failed, session_id:%lu.",
                         sessionId_);

  ErrorManager::GetInstance().SetStage(error_message::kModelCompile, error_message::kOther);
  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  const Status ret = inner_session->RunGraphWithStreamAsync(graph_id, stream, inputs, outputs);
  GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, FAILED,
                         "Run graph with stream async failed, error code:%u, session_id:%lu, graph_id:%u, stream:%p.",
                         ret, sessionId_, graph_id, stream);

  GELOGI("Session run graph with stream async finished.");
  return SUCCESS;
}

Status Session::ExecuteGraphWithStreamAsync(uint32_t graph_id, void *stream, const std::vector<gert::Tensor> &inputs,
                                        std::vector<gert::Tensor> &outputs) {
  RT2_PROFILING_SCOPE(gert::profiling::kUnknownName, gert::profiling::kStaticGraphExecute);
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "Execute graph with stream async failed, session_id:%lu.",
                         sessionId_);
  ErrorManager::GetInstance().SetStage(error_message::kModelCompile, error_message::kOther);
  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  Status ret = FAILED;
  auto is_enable_slice_schedule = EnableSliceSchedule();
  if (is_enable_slice_schedule) {
    const UserGraphsManagerPtr user_graphs_manager = g_session_manager->GetUserGraphsManager(sessionId_);
    GE_CHK_BOOL_RET_STATUS(user_graphs_manager != nullptr, FAILED, "Execute graph with stream async failed, session_id:%lu.",
                         sessionId_);
    ret = user_graphs_manager->ExecuteGraphWithStreamAsync(graph_id, stream, inputs, outputs);
  } else {
    ret = inner_session->ExecuteGraphWithStreamAsync(graph_id, stream, inputs, outputs);
  }
  GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, FAILED,
                         "Execute graph with stream async failed, error code:%u, session_id:%lu, graph_id:%u, stream:%p, isEnableSliceSchedule:%d.",
                         ret, sessionId_, graph_id, stream, is_enable_slice_schedule);
  return SUCCESS;
}

Status Session::RunGraphDistribute(uint32_t graph_id, const std::map<int32_t, std::vector<Tensor>> &device_to_inputs,
                                   std::map<int32_t, std::vector<Tensor>> &device_to_outputs) {
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "[Get][Session] failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().SetStage(error_message::kModelCompile, error_message::kOther);
  GELOGI("Session RunGraphDistribute start, session_id: %lu, graph_id: %u, input size %zu, output size %zu",
         sessionId_, graph_id, device_to_inputs.size(), device_to_outputs.size());

  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  // call RunGraph
  const Status ret = inner_session->RunGraphDistribute(graph_id, device_to_inputs, device_to_outputs);
  // check return status
  if (ret != SUCCESS) {
    GELOGE(ret, "[Run][GraphDistribute]Failed, error code:%u, session_id:%lu, graph_id:%u.", ret, sessionId_, graph_id);
    REPORT_CALL_ERROR("E19999", "Remove graph failed, error code:%u, session_id:%lu, graph_id:%u", ret, sessionId_,
                      graph_id);
    return FAILED;
  }

  // return
  GELOGI("Session RunGraphDistribute finished");
  return ret;
}

// Register Call Back
Status Session::RegisterCallBackFunc(const std::string &key, const pCallBackFunc &callback) {
  ErrorManager::GetInstance().GenWorkStreamIdDefault();
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "[Get][Session] failed, session_id:%lu.", sessionId_);

  return inner_session->RegisterCallBackFunc(key, callback);
}

Status Session::RegisterCallBackFunc(const char *key, const session::pCallBackFunc &callback) {
  ErrorManager::GetInstance().GenWorkStreamIdDefault();
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  std::string str_key;
  if (key != nullptr) {
    str_key = key;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "[Get][Session] failed, session_id:%lu.", sessionId_);

  return inner_session->RegisterCallBackFunc(str_key, callback);
}

// Build Graph
Status Session::BuildGraph(uint32_t graph_id, const std::vector<InputTensorInfo> &inputs) {
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "Build graph failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().SetStage(error_message::kModelCompile, error_message::kOther);
  GELOGT(TRACE_INIT, "start to build graph, session_id: %lu, graph_id: %u, input size %zu",
         sessionId_, graph_id, inputs.size());
  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  const Status ret = inner_session->BuildGraph(graph_id, inputs);
  GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, FAILED, "Build graph failed, error code:%u, session_id:%lu, graph_id:%u.", ret,
                         sessionId_, graph_id);
  return SUCCESS;
}

Status Session::LoadGraph(const uint32_t graph_id, const std::map<std::string, std::string> &options,
                          const std::string &om_file_path) const {
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  if (GEAPICheckSupportedGraphOptions(options) != SUCCESS) {
    GELOGW("[Check][Param] Check supported options failed.");
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "Load graph failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().SetStage(error_message::kModelCompile, error_message::kOther);
  GELOGT(TRACE_INIT, "Start to load graph in Session. graph_id: %u, session_id: %lu.", graph_id, sessionId_);
  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  GELOGD("Loading graph to session, graph_id: %u", graph_id);
  const Status ret = inner_session->LoadGraph(graph_id, options, om_file_path);
  GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, FAILED, "Load graph failed, error code:%u, session_id:%lu, graph_id:%u.", ret,
                         sessionId_, graph_id);

  GELOGD("LoadGraph from file finished in Session.");
  return ret;
}

Status Session::LoadGraph(const uint32_t graph_id, const std::map<AscendString, AscendString> &options,
                          void *stream) const {
  GELOGD("Loading graph to session, graph_id: %u, session_id: %u, stream:%p .",
         graph_id, sessionId_, stream);
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "Load graph failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().SetStage(error_message::kModelCompile, error_message::kOther);
  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));
  Status ret = FAILED;
  auto is_enable_slice_schedule = EnableSliceSchedule();
  if (is_enable_slice_schedule) {
    const UserGraphsManagerPtr user_graphs_manager = g_session_manager->GetUserGraphsManager(sessionId_);
    GE_CHK_BOOL_RET_STATUS(user_graphs_manager != nullptr, FAILED, "Load graph failed, session_id:%lu.", sessionId_);
    ret = user_graphs_manager->LoadGraph(graph_id, options, stream);
  } else {
    ret = inner_session->LoadGraph(graph_id, options, stream);
  }
  GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, FAILED, "Load graph failed, error code:%u, session_id:%lu, graph_id:%u, isEnableSliceSchedule:%d.",
                         ret, sessionId_, graph_id, is_enable_slice_schedule);

  return ret;
}

// Build Graph
Status Session::BuildGraph(uint32_t graph_id, const std::vector<ge::Tensor> &inputs) {
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "Build graph failed, session_id:%lu.", sessionId_);
  const UserGraphsManagerPtr user_graphs_manager = g_session_manager->GetUserGraphsManager(sessionId_);
  GE_CHK_BOOL_RET_STATUS(user_graphs_manager != nullptr, FAILED, "Build graph failed, session_id:%lu.", sessionId_);

  GRAPH_PROFILING_REG(gert::GeProfInfoType::kBuildGraph);
  ErrorManager::GetInstance().SetStage(error_message::kModelCompile, error_message::kOther);
  GELOGT(TRACE_INIT, "start to build graph, session_id: %lu, graph_id: %u, input size %zu",
         sessionId_, graph_id, inputs.size());
  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  Status ret = FAILED;
  auto isEnableSliceSchedule = EnableSliceSchedule();
  if (isEnableSliceSchedule) {
    ret = user_graphs_manager->BuildGraph(graph_id, inputs);
  } else {
    ret = inner_session->BuildGraph(graph_id, inputs);
  }
  GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, FAILED, "Build graph failed, error code:%u, session_id:%lu, graph_id:%u.", ret,
                         sessionId_, graph_id);
  GELOGD("BuildGraph finished in Session, graph_id: %u, isEnableSliceSchedule:%u", graph_id, isEnableSliceSchedule);
  return SUCCESS;
}

// Run Graph Asynchronously
Status Session::RunGraphAsync(uint32_t graph_id, const std::vector<ge::Tensor> &inputs,
                              RunAsyncCallback callback) {
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "Run graph async failed, session_id:%lu.", sessionId_);
  const UserGraphsManagerPtr user_graphs_manager = g_session_manager->GetUserGraphsManager(sessionId_);
  GE_CHK_BOOL_RET_STATUS(user_graphs_manager != nullptr, FAILED, "Run graph async failed, session_id:%lu.", sessionId_);

  GRAPH_PROFILING_REG(gert::GeProfInfoType::kRunGraphAsync);
  ErrorManager::GetInstance().SetStage(error_message::kModelExecute, error_message::kModelExecute);
  GELOGI("start to run graph async, session_id: %lu, graph_id: %u, input size %zu",
         sessionId_, graph_id, inputs.size());
  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  GELOGI("The callback function will not be checked. Please ensure that the implementation of the function is trusted,"
      " graph_id: %u", graph_id);

  const uint64_t session_id = sessionId_;
  auto callback_wrapper = [session_id, graph_id, callback](Status ret, std::vector<ge::Tensor> &outputs) -> void {
    RunGraphAsyncCallback(ret, session_id, graph_id, outputs, callback);
  };

  Status ret = FAILED;
  auto isEnableSliceSchedule = EnableSliceSchedule();
  if (isEnableSliceSchedule) {
    ret = user_graphs_manager->RunGraphAsync(graph_id, inputs, callback_wrapper);
  } else {
    ret = inner_session->RunGraphAsync(graph_id, inputs, callback_wrapper);
  }
  GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, FAILED, "Run graph async failed, error code:%u, session_id:%lu, graph_id:%u.",
                         ret, sessionId_, graph_id);
  GELOGD("RunGraphAsync finished in Session, graph_id: %u, isEnableSliceSchedule:%u", graph_id, isEnableSliceSchedule);
  return SUCCESS;
}

Status Session::RunGraphAsync(uint32_t graph_id, const ContinuousTensorList &inputs,
                              RunAsyncCallback callback) {
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "Run graph async failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().SetStage(error_message::kModelExecute, error_message::kModelExecute);
  GELOGI("start to run graph async, graph_id: %u", graph_id);
  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  GELOGI("The callback function will not be checked. Please ensure that the implementation of the function is trusted,"
      " graph_id: %u", graph_id);

  const uint64_t session_id = sessionId_;
  auto callback_wrapper = [session_id, graph_id, callback](Status ret, std::vector<ge::Tensor> &outputs) -> void {
    RunGraphAsyncCallback(ret, session_id, graph_id, outputs, callback);
  };

  const Status ret = inner_session->RunGraphAsync(graph_id, inputs, callback_wrapper);
  GE_CHK_BOOL_RET_STATUS(ret == SUCCESS, FAILED, "Run graph async failed, error code:%u, session_id:%lu, graph_id:%u.",
                         ret, sessionId_, graph_id);
  return SUCCESS;
}

// Get Variables
Status Session::GetVariables(const std::vector<std::string> &var_names, std::vector<Tensor> &var_values) {
  ErrorManager::GetInstance().SetStage(error_message::kModelExecute, error_message::kModelExecute);
  ErrorManager::GetInstance().GenWorkStreamIdDefault();
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  GELOGI("Get Variables");
  const Status ret = g_session_manager->GetVariables(sessionId_, var_names, var_values);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Get][Variables]Failed, error code:%u, session_id:%lu.", ret, sessionId_);
    return FAILED;
  }
  return SUCCESS;
}

// Get Variables
Status Session::GetVariables(const std::vector<AscendString> &var_names, std::vector<Tensor> &var_values) {
  ErrorManager::GetInstance().SetStage(error_message::kModelExecute, error_message::kModelExecute);
  ErrorManager::GetInstance().GenWorkStreamIdDefault();
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  GELOGI("Get Variables");
  std::vector<std::string> str_var_names;
  for (auto &var_name : var_names) {
    if (var_name.GetString() == nullptr) {
      GELOGE(FAILED, "[Get][Variable]Failed, variables' names are nullptr.");
      REPORT_INNER_ERROR("E19999", "GetVariables failed, variables' names are nullptr.");
      return FAILED;
    }
    str_var_names.emplace_back(var_name.GetString());
  }
  const Status ret = g_session_manager->GetVariables(sessionId_, str_var_names, var_values);
  if (ret != SUCCESS) {
    GELOGE(ret, "[Get][Variables]Failed, error code:%u, session_id:%lu.", ret, sessionId_);
    REPORT_CALL_ERROR("E19999", "Get variables failed, error code:%u, session_id:%lu.", ret, sessionId_);
    return FAILED;
  }
  return SUCCESS;
}

bool Session::IsGraphNeedRebuild(uint32_t graph_id) {
  GRAPH_PROFILING_REG(gert::GeProfInfoType::kIsGraphNeedRebuild);
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return false;
  }
  if (EnableSliceSchedule()) {
    const UserGraphsManagerPtr user_graphs_manager = g_session_manager->GetUserGraphsManager(sessionId_);
    GE_CHK_BOOL_RET_STATUS(user_graphs_manager != nullptr, FAILED, "Add graph failed, session_id:%lu.", sessionId_);
    return user_graphs_manager->IsGraphNeedRebuild(graph_id);
  } else {
    const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
    if (inner_session == nullptr) {
      GELOGE(FAILED, "[Get][Session] failed, session_id:%lu.", sessionId_);
      return true;
    }
    return inner_session->IsGraphNeedRebuild(graph_id);
  }
}

uint64_t Session::GetSessionId() const {
  return sessionId_;
}

Status Session::FeedDataFlowGraph(uint32_t graph_id, const std::vector<Tensor> &inputs, const DataFlowInfo &info,
                                  int32_t timeout) {
  return FeedDataFlowGraph(graph_id, {}, inputs, info, timeout);
}

Status Session::FeedDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                  const std::vector<Tensor> &inputs, const DataFlowInfo &info, int32_t timeout) {
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Feed][Data]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Feed data failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "[Get][Session] failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  GELOGI("Feed data flow graph, graph_id: %u, timeout: %d ms", graph_id, timeout);
  const Status ret = inner_session->FeedDataFlowGraph(graph_id, indexes, inputs, info, timeout);
  if (ret != SUCCESS && ret != ACL_ERROR_GE_REDEPLOYING && ret != ACL_ERROR_GE_SUBHEALTHY) {
    GELOGE(ret, "[Feed][Data]Failed, error code:%u, session_id:%lu, graph_id:%u.", ret, sessionId_, graph_id);
    REPORT_CALL_ERROR("E19999", "Feed data flow graph failed , error code:%u, session_id:%lu, graph_id:%u", ret,
                      sessionId_, graph_id);
    return (ret > kExternalErrorCodeMaxValue) ? FAILED : ret;
  }
  return ret;
}

Status Session::FeedDataFlowGraph(uint32_t graph_id, const std::vector<FlowMsgPtr> &inputs, int32_t timeout) {
  return FeedDataFlowGraph(graph_id, {}, inputs, timeout);
}

Status Session::FeedDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                  const std::vector<FlowMsgPtr> &inputs, int32_t timeout) {
  GE_CHK_BOOL_RET_STATUS(g_ge_initialized, FAILED,
                         "[Feed][FlowMsg]Failed because lack GEInitialize call before.");

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "[Get][Session] failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  GELOGI("Feed flow msg, graph_id: %u, timeout: %d ms", graph_id, timeout);
  const Status ret = inner_session->FeedDataFlowGraph(graph_id, indexes, inputs, timeout);
  const auto status = ret > kExternalErrorCodeMaxValue ? FAILED : ret;
  GE_CHK_BOOL_RET_STATUS((ret == SUCCESS || ret == ACL_ERROR_GE_REDEPLOYING || ret == ACL_ERROR_GE_SUBHEALTHY),
                         status, "[Feed][FlowMsg]Failed, error code:%u, session_id:%lu, graph_id:%u.",
                         ret, sessionId_, graph_id);
  return ret;
}

Status Session::FeedRawData(uint32_t graph_id, const std::vector<RawData> &raw_data_list, const uint32_t index,
                            const DataFlowInfo &info, int32_t timeout) {
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Feed][RawData]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Feed raw data failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "[Get][Session] failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  GELOGI("Feed raw data to data flow graph, graph_id: %u, timeout: %d ms", graph_id, timeout);
  const Status ret = inner_session->FeedRawData(graph_id, raw_data_list, index, info, timeout);
  if (ret != SUCCESS && ret != ACL_ERROR_GE_REDEPLOYING && ret != ACL_ERROR_GE_SUBHEALTHY) {
    GELOGE(ret, "[Feed][Data]Failed, error code:%u, session_id:%lu, graph_id:%u.", ret, sessionId_, graph_id);
    REPORT_CALL_ERROR("E19999", "Feed data flow graph failed , error code:%u, session_id:%lu, graph_id:%u", ret,
                      sessionId_, graph_id);
    return (ret > kExternalErrorCodeMaxValue) ? FAILED : ret;
  }
  return ret;
}

Status Session::FetchDataFlowGraph(uint32_t graph_id, std::vector<Tensor> &outputs, DataFlowInfo &info,
                                   int32_t timeout) {
  return FetchDataFlowGraph(graph_id, {}, outputs, info, timeout);
}

Status Session::FetchDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                   std::vector<Tensor> &outputs, DataFlowInfo &info, int32_t timeout) {
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Fetch][Data]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Fetch data failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "[Get][Session] failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  GELOGI("Fetch data flow graph, graph_id: %u, timeout: %d ms", graph_id, timeout);
  Status ret = inner_session->FetchDataFlowGraph(graph_id, indexes, outputs, info, timeout);
  const bool need_convert_error_code = ((ret == RT_ERROR_TO_GE_STATUS(ACL_ERROR_RT_QUEUE_EMPTY)) && timeout != 0);
  ret = need_convert_error_code ? ACL_ERROR_GE_MODEL_EXECUTE_TIMEOUT : ret;
  if (ret != SUCCESS && ret != ACL_ERROR_GE_REDEPLOYING && ret != ACL_ERROR_GE_SUBHEALTHY) {
    GELOGE(ret, "[Fetch][Data]Failed, error code:%u, session_id:%lu, graph_id:%u.", ret, sessionId_, graph_id);
    REPORT_CALL_ERROR("E19999", "Fetch data flow graph failed , error code:%u, session_id:%lu, graph_id:%u", ret,
                      sessionId_, graph_id);
    return (ret > kExternalErrorCodeMaxValue) ? FAILED : ret;
  }
  return ret;
}

Status Session::FetchDataFlowGraph(uint32_t graph_id, std::vector<FlowMsgPtr> &outputs, int32_t timeout) {
  return FetchDataFlowGraph(graph_id, {}, outputs, timeout);
}

Status Session::FetchDataFlowGraph(uint32_t graph_id, const std::vector<uint32_t> &indexes,
                                   std::vector<FlowMsgPtr> &outputs, int32_t timeout) {
  GE_CHK_BOOL_RET_STATUS(g_ge_initialized, FAILED,
                         "[Fetch][FlowMsg]Failed because lack GEInitialize call before.");

  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "[Get][Session] failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  GELOGI("Fetch flow msg, graph_id: %u, timeout: %d ms", graph_id, timeout);
  Status ret = inner_session->FetchDataFlowGraph(graph_id, indexes, outputs, timeout);
  const bool need_convert_error_code = ((ret == RT_ERROR_TO_GE_STATUS(ACL_ERROR_RT_QUEUE_EMPTY)) && timeout != 0);
  ret = need_convert_error_code ? ACL_ERROR_GE_MODEL_EXECUTE_TIMEOUT : ret;
  const auto status = ret > kExternalErrorCodeMaxValue ? FAILED : ret;
  GE_CHK_BOOL_RET_STATUS((ret == SUCCESS || ret == ACL_ERROR_GE_REDEPLOYING || ret == ACL_ERROR_GE_SUBHEALTHY),
                         status, "[Fetch][FlowMsg]Failed, error code:%u, session_id:%lu, graph_id:%u.",
                         ret, sessionId_, graph_id);
  return ret;
}

Status Session::CompileGraph(uint32_t graph_id) {
  GE_ASSERT(g_ge_initialized, "[Construct][Session]Failed because lack GEInitialize call before.");
  const auto inner_session = g_session_manager->GetSession(sessionId_);
  GE_ASSERT_NOTNULL(inner_session, "[Get][Session]Failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().SetStage(error_message::kModelCompile, error_message::kOther);
  GELOGT(TRACE_INIT, "Start to compile graph, graph_id: %u", graph_id);
  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  Status ret = FAILED;
  auto is_enable_slice_schedule = EnableSliceSchedule();
  if (is_enable_slice_schedule) {
    const UserGraphsManagerPtr user_graphs_manager = g_session_manager->GetUserGraphsManager(sessionId_);
    GE_ASSERT_NOTNULL(user_graphs_manager, "[Get][User Graph]Failed, session_id:%lu.", sessionId_);
    ret = user_graphs_manager->CompileGraph(graph_id);
  } else {
    ret = inner_session->CompileGraph(graph_id);
  }
  GE_ASSERT_SUCCESS(ret, "[Compile][Graph]Compile graph failed, error code:%u, session_id:%lu, graph_id:%u, isEnableSliceSchedule:%u.",
                    ret, sessionId_, graph_id, is_enable_slice_schedule);
  GELOGT(TRACE_STOP, "Compile graph success, graph_id: %u.", graph_id);
  return SUCCESS;
}

CompiledGraphSummaryPtr Session::GetCompiledGraphSummary(uint32_t graph_id) {
  GE_ASSERT(g_ge_initialized, "[Construct][Session]Failed because lack GEInitialize call before.");
  const auto inner_session = g_session_manager->GetSession(sessionId_);
  GE_ASSERT_NOTNULL(inner_session, "[Get][Session]Failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  CompiledGraphSummaryPtr summary = nullptr;
  Status ret = FAILED;
  auto is_enable_slice_schedule = EnableSliceSchedule();
  if (is_enable_slice_schedule) {
    const UserGraphsManagerPtr user_graphs_manager = g_session_manager->GetUserGraphsManager(sessionId_);
    GE_ASSERT_NOTNULL(user_graphs_manager, "[Get][User Graph]Failed, session_id:%lu.", sessionId_);
    ret = user_graphs_manager->GetCompiledGraphSummary(graph_id, summary);
  } else {
    ret = inner_session->GetCompiledGraphSummary(graph_id, summary);
  }
  GE_ASSERT_SUCCESS(ret, "[Get][Summary]Failed, error code:%u, session_id:%lu, graph_id:%u, isEnableSliceSchedule:%u.",
                    ret, sessionId_, graph_id, is_enable_slice_schedule);
  return summary;
}

Status Session::SetGraphConstMemoryBase(uint32_t graph_id, const void *const memory, size_t size) {
  GE_ASSERT(g_ge_initialized, "[Construct][Session]Failed because lack GEInitialize call before.");
  if (EnableSliceSchedule()) {
    GELOGE(UNSUPPORTED, "[Construct][Session]SetGraphConstMemoryBase unsupport slice scheduler currently, session_id:%lu, graph_id:%u, memory:%p, size:%zu",
           sessionId_, graph_id, memory, size);
    REPORT_INNER_ERROR("E19999", "SetGraphConstMemoryBase unsupport slice scheduler currently, session_id:%lu, graph_id:%u, memory:%p, size:%zu",
                       sessionId_, graph_id, memory, size);
    return UNSUPPORTED;
  }

  const auto inner_session = g_session_manager->GetSession(sessionId_);
  GE_ASSERT_NOTNULL(inner_session, "[Get][Session]Failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  const auto ret = inner_session->SetGraphConstMemoryBase(graph_id, memory, size);
  GE_ASSERT_SUCCESS(ret, "[Set][Memory]Failed, error code:%u, session_id:%lu, graph_id:%u, memory:%p, size:%zu",
                    ret, sessionId_, graph_id, memory, size);
  return SUCCESS;
}

Status Session::UpdateGraphFeatureMemoryBase(uint32_t graph_id, const void *const memory, size_t size) {
  GE_ASSERT(g_ge_initialized, "[Construct][Session]Failed because lack GEInitialize call before.");
  if (EnableSliceSchedule()) {
    GELOGE(UNSUPPORTED, "[Construct][Session]UpdateGraphFeatureMemoryBase unsupport slice scheduler currently, session_id:%lu, graph_id:%u, memory:%p, size:%zu",
           sessionId_, graph_id, memory, size);
    REPORT_INNER_ERROR("E19999", "UpdateGraphFeatureMemoryBase unsupport slice scheduler currently, session_id:%lu, graph_id:%u, memory:%p, size:%zu",
                       sessionId_, graph_id, memory, size);
    return UNSUPPORTED;
  }
  const auto inner_session = g_session_manager->GetSession(sessionId_);
  GE_ASSERT_NOTNULL(inner_session, "[Get][Session]Failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  const auto ret = inner_session->UpdateGraphFeatureMemoryBase(graph_id, memory, size);
  GE_ASSERT_SUCCESS(ret, "[Update][Memory]Failed, error code:%u, session_id:%lu, graph_id:%u, memory:%p, size:%zu",
                    ret, sessionId_, graph_id, memory, size);
  return SUCCESS;
}

Status Session::SetGraphFixedFeatureMemoryBase(uint32_t graph_id, const void *const memory, size_t size) {
  return SetGraphFixedFeatureMemoryBaseWithType(graph_id, MemoryType::MEMORY_TYPE_DEFAULT, memory, size);
}

Status Session::SetGraphFixedFeatureMemoryBaseWithType(uint32_t graph_id, MemoryType type, const void *const memory,
                                                       size_t size) {
  GE_ASSERT(g_ge_initialized, "[Construct][Session]Failed because lack GEInitialize call before.");
  if (EnableSliceSchedule()) {
    GELOGE(UNSUPPORTED, "[Construct][Session]SetGraphFixedFeatureMemoryBaseWithType unsupport slice scheduler currently, session_id:%lu, graph_id:%u, type:%d, memory:%p, size:%zu",
           sessionId_, graph_id, type, memory, size);
    REPORT_INNER_ERROR("E19999", "SetGraphFixedFeatureMemoryBaseWithType unsupport slice scheduler currently, session_id:%lu, graph_id:%u, memory:%p, size:%zu",
                       sessionId_, graph_id, memory, size);
    return UNSUPPORTED;
  }
  const auto inner_session = g_session_manager->GetSession(sessionId_);
  GE_ASSERT_NOTNULL(inner_session, "[Get][Session]Failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  const auto ret = inner_session->SetGraphFixedFeatureMemoryBase(graph_id, type, memory, size);
  GE_ASSERT_SUCCESS(ret, "[Set][Memory]Failed, error code:%u, session_id:%lu, graph_id:%u, type:%d,"
                    " memory:%p, size:%zu", ret, sessionId_, graph_id, type, memory, size);
  return SUCCESS;
}

Status Session::UpdateGraphRefreshableFeatureMemoryBase(uint32_t graph_id, const void *const memory, size_t size) {
  GE_ASSERT(g_ge_initialized, "[Construct][Session]Failed because lack GEInitialize call before.");
  if (EnableSliceSchedule()) {
    GELOGE(UNSUPPORTED, "[Construct][Session]UpdateGraphRefreshableFeatureMemoryBase unsupport slice scheduler currently, session_id:%lu, graph_id:%u, memory:%p, size:%zu",
           sessionId_, graph_id, memory, size);
    REPORT_INNER_ERROR("E19999", "UpdateGraphRefreshableFeatureMemoryBase unsupport slice scheduler currently, session_id:%lu, graph_id:%u, memory:%p, size:%zu",
                       sessionId_, graph_id, memory, size);
    return UNSUPPORTED;
  }
  const auto inner_session = g_session_manager->GetSession(sessionId_);
  GE_ASSERT_NOTNULL(inner_session, "[Get][Session]Failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(sessionId_, static_cast<uint64_t>(graph_id));

  const auto ret = inner_session->UpdateGraphRefreshableFeatureMemoryBase(graph_id, memory, size);
  GE_ASSERT_SUCCESS(ret, "[Update][Memory]Failed, error code:%u, session_id:%lu, graph_id:%u, memory:%p, size:%zu",
                    ret, sessionId_, graph_id, memory, size);
  return SUCCESS;
}

Status Session::RegisterExternalAllocator(const void *const stream, AllocatorPtr allocator) const {
  GE_ASSERT(g_ge_initialized, "[Construct][Session]Failed because lack GEInitialize call before.");
  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "[Get][Session] failed, session_id:%lu.", sessionId_);

  GE_CHK_STATUS_RET(inner_session->RegisterExternalAllocator(stream, allocator), "register external allocator failed");
  return SUCCESS;
}

Status Session::UnregisterExternalAllocator(const void *const stream) const {
  GE_ASSERT(g_ge_initialized, "[Construct][Session]Failed because lack GEInitialize call before.");
  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "[Get][Session] failed, session_id:%lu.", sessionId_);

  GE_CHK_STATUS_RET(inner_session->UnregisterExternalAllocator(stream), "unregister external allocator failed");
  return SUCCESS;
}

Status Session::ShardGraphsToFile(const char_t *file_path) const {
  GE_ASSERT(g_ge_initialized, "[Construct][Session]Failed because lack GEInitialize call before.");
  const auto inner_session = g_session_manager->GetSession(sessionId_);
  GE_ASSERT_NOTNULL(inner_session, "[Get][Session]Failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().SetStage(error_message::kModelCompile, error_message::kOther);
  GELOGT(TRACE_INIT, "Start to shard graphs to file, session id: %lu", sessionId_);
  const auto ret = inner_session->ShardGraphsToFile(file_path);
  GE_ASSERT_SUCCESS(ret, "[Shard][Graphs] to file failed, error code:%u, session_id:%lu.", ret, sessionId_);
  GELOGT(TRACE_STOP, "Shard graphs success.");
  return SUCCESS;
}

Status Session::ShardGraphs() const {
  GE_ASSERT(g_ge_initialized, "[Construct][Session]Failed because lack GEInitialize call before.");
  const auto inner_session = g_session_manager->GetSession(sessionId_);
  GE_ASSERT_NOTNULL(inner_session, "[Get][Session]Failed, session_id:%lu.", sessionId_);

  ErrorManager::GetInstance().SetStage(error_message::kModelCompile, error_message::kOther);
  GELOGT(TRACE_INIT, "Start to shard graphs, session id: %lu", sessionId_);
  const auto ret = inner_session->ShardGraphs();
  GE_ASSERT_SUCCESS(ret, "[Shard][Graphs] failed, error code:%u, session_id:%lu.", ret, sessionId_);
  GELOGT(TRACE_STOP, "Shard graphs success.");
  return SUCCESS;
}

Status Session::SaveGraphsToPb(const char_t *file_path) const {
  GE_ASSERT(g_ge_initialized, "[Construct][Session]Failed because lack GEInitialize call before.");
  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "[Get][Session] failed, session_id:%lu.", sessionId_);
  GE_CHK_STATUS_RET(inner_session->SaveGraphsToPb(file_path),
                    "Save graphs to pb failed, session id:%lu, file_path:%s", sessionId_, file_path);
  return SUCCESS;
}

Status Session::PaRemapped(const uint64_t va, const uint64_t new_pa, const uint64_t len) const {
  GE_ASSERT(g_ge_initialized, "[Construct][Session]Failed because lack GEInitialize call before.");
  const SessionPtr inner_session = g_session_manager->GetSession(sessionId_);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, INTERNAL_ERROR, "[Get][Session] failed, session_id:%lu.",
                         sessionId_);
  return inner_session->PaRemapped(va, new_pa, len);
}

Status GetSessionMemInfo(const uint64_t session_id, uint64_t &var_size,
                         std::map<uint32_t, std::vector<uint64_t>> &graphs_mem_info) {
  if (!g_ge_initialized) {
    GELOGE(GE_CLI_GE_NOT_INITIALIZED, "[Construct][Session]Failed because lack GEInitialize call before.");
    REPORT_INNER_ERROR("E19999", "Creating session failed because lack GEInitialize call before.");
    return FAILED;
  }

  const SessionPtr inner_session = g_session_manager->GetSession(session_id);
  GE_CHK_BOOL_RET_STATUS(inner_session != nullptr, FAILED, "[Get][Session] failed, session_id:%lu.", session_id);

  auto &graph_manager = inner_session->getGraphManagerObj();
  GE_CHK_STATUS_RET(graph_manager.GetGraphsMemInfo(graphs_mem_info), "Get graphs memory info failed");
  const auto &var_manager = ge::VarManager::Instance(session_id);
  GE_CHECK_NOTNULL(var_manager);
  var_size = static_cast<uint64_t>(var_manager->GetVarMemSize(RT_MEMORY_HBM));
  GELOGD("Session memory info:var_size:%lu", var_size);
  return SUCCESS;
}
}  // namespace ge

extern "C" {
ge::Status GeSessionLoadGraph(ge::Session &session, uint32_t graph_id,
                              const std::map<ge::AscendString, ge::AscendString> &options,
                              void *stream) {
  return session.LoadGraph(graph_id, options, stream);
}

ge::Status GeSessionExecuteGraphWithStreamAsync(ge::Session &session, uint32_t graph_id, void *stream,
                                                const std::vector<gert::Tensor> &inputs,
                                                std::vector<gert::Tensor> &outputs) {
  return session.ExecuteGraphWithStreamAsync(graph_id, stream, inputs, outputs);
}

ge::Status GetRegisteredIrDef(const char *op_type, std::vector<std::pair<ge::AscendString, ge::AscendString>> &inputs,
                              std::vector<std::pair<ge::AscendString, ge::AscendString>> &outputs,
                              std::vector<std::pair<ge::AscendString, ge::AscendString>> &attrs) {
  GE_ASSERT_NOTNULL(op_type);
  const auto op = ge::OperatorFactory::CreateOperator("_", op_type);
  GE_WARN_ASSERT(!op.IsEmpty(), "No operator found for type: %s", op_type);
  const auto desc = ge::OpDescUtils::GetOpDescFromOperator(op);

  static const auto kInputTypeString = []() {
    std::map<ge::IrInputType, ge::AscendString> typeStr;
    typeStr[ge::IrInputType::kIrInputRequired] = "required";
    typeStr[ge::IrInputType::kIrInputOptional] = "optional";
    typeStr[ge::IrInputType::kIrInputDynamic] = "dynamic";
    return typeStr;
  }();

  static const auto kOutputTypeString = []() {
    std::map<ge::IrOutputType, ge::AscendString> typeStr;
    typeStr[ge::IrOutputType::kIrOutputRequired] = "required";
    typeStr[ge::IrOutputType::kIrOutputDynamic] = "dynamic";
    return typeStr;
  }();

  GE_ASSERT_NOTNULL(desc, "Failed to get OpDesc from operator: %s", op_type);
  for (const auto &name2type : desc->GetIrInputs()) {
    auto iter = kInputTypeString.find(name2type.second);
    GE_ASSERT(iter != kInputTypeString.end(), "Unknown input type: %d for operator: %s", name2type.second, op_type);
    inputs.emplace_back(ConvertToAscendString(name2type.first), iter->second);
  }
  for (const auto &name2type : desc->GetIrOutputs()) {
    auto iter = kOutputTypeString.find(name2type.second);
    GE_ASSERT(iter != kOutputTypeString.end(), "Unknown output type: %d for operator: %s", name2type.second, op_type);
    outputs.emplace_back(ConvertToAscendString(name2type.first), iter->second);
  }

  std::map<ge::AscendString, ge::AscendString> attrs_and_types;
  GE_ASSERT_GRAPH_SUCCESS(op.GetAllIrAttrNamesAndTypes(attrs_and_types),
                          "Failed to get attr names and types for operator: %s", op_type);
  for (const auto &attr : desc->GetIrAttrNames()) {
    attrs.emplace_back(ConvertToAscendString(attr), attrs_and_types[ConvertToAscendString(attr)]);
  }
  return ge::SUCCESS;
}
}
