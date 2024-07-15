/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/execfwk/builtin_proxy_client.h"
#include "runtime/dev.h"
#include "common/data_flow/queue/heterogeneous_exchange_service.h"
#include "common/mem_grp/memory_group_manager.h"
#include "deploy/flowrm/tsd_client.h"
#include "pne/pne_model.h"
#include "common/utils/process_utils.h"
#include "mmpa/mmpa_api.h"

namespace ge {
namespace {
PneExecutorClientCreatorRegistrar<BuiltinProxyClient> __attribute__((unused)) npu_proxy_reg(PNE_ID_NPU, true);
}  // namespace

BuiltinProxyClient::BuiltinProxyClient(int32_t device_id) : BuiltinExecutorClient(device_id) {}

Status BuiltinProxyClient::ForAndInit(int32_t device_id, std::unique_ptr<ExecutorMessageClient> &message_client) {
  // 1. create message queue
  message_client = CreateExecutorMessageClient(device_id);
  GE_CHECK_NOTNULL(message_client);
  const std::string name_suffix = "executor_" + std::to_string(device_id);
  uint32_t req_msg_queue_id = UINT32_MAX;
  uint32_t rsp_msg_queue_id = UINT32_MAX;
  GE_CHK_STATUS_RET(message_client->CreateMessageQueue(name_suffix, req_msg_queue_id, rsp_msg_queue_id, true),
                    "Failed to create message queue");

  // 2. for child executor process
  const auto &group_name = MemoryGroupManager::GetInstance().GetRemoteMemGroupName(device_id);
  GE_CHK_STATUS_RET_NOLOG(DoForkChildProcess(device_id, req_msg_queue_id, rsp_msg_queue_id, group_name));
  GE_CHK_STATUS_RET(MemoryGroupManager::GetInstance().RemoteMemGrpAddProc(device_id, group_name, pid_, false, true),
                    "Failed to add group, pid = %d", pid_);
  GELOGD("[Fork][Process] succeeded, pid = %d.", pid_);

  // 3. initialize message client
  const auto get_stat_func = [this]() -> Status { return (GetSubProcStat() == ProcStatus::EXITED) ? FAILED : SUCCESS; };
  GE_CHK_STATUS_RET(message_client->Initialize(pid_, get_stat_func), "Failed to initialize executor process");
  return SUCCESS;
}

void BuiltinProxyClient::Shutdown() {
  TsdClient::GetInstance().ShutdownSubprocess(GetDeviceId(), pid_, PNE_ID_NPU);
}

Status BuiltinProxyClient::DoForkChildProcess(int32_t device_id,
                                              uint32_t req_msg_queue_id,
                                              uint32_t rsp_msg_queue_id,
                                              const std::string &group_name) {
  SubprocessManager::SubprocessConfig config{};
  config.process_type = PNE_ID_NPU;
  std::string process_name = "npu_executor";

  // get options
  auto process_cfg = GetDevMaintenanceCfg();
  if (process_cfg != nullptr) {
    GE_CHK_STATUS_RET(process_cfg->DecodeConfig(config.envs, config.kv_args), "Decode config failed.");
  }
  config.envs.emplace("AICPU_ADD_BUFFERGROUP", "1");
  config.args = {process_name,
                 group_name,
                 std::to_string(req_msg_queue_id),
                 std::to_string(rsp_msg_queue_id),
                 std::to_string(device_id)};
  (void) GenerateKvArgs(config.kv_args);
  GE_CHK_STATUS_RET_NOLOG(TsdClient::GetInstance().ForkSubprocess(device_id, config, pid_));
  GELOGI("Fork subprocess successfully, engine_type = %s, pid = %d", process_name.c_str(), pid_);
  return SUCCESS;
}

ProcStatus BuiltinProxyClient::GetSubProcStat() {
  ProcStatus stat = ProcStatus::NORMAL;
  std::lock_guard<std::mutex> lk(mu_);
  auto ret = TsdClient::GetInstance().GetProcStatus(GetDeviceId(), pid_, stat, PNE_ID_NPU);
  if (ret == SUCCESS) {
    return stat;
  }
  GELOGE(FAILED, "Failed to get subprocess status, device_id = %d, pid = %d.", GetDeviceId(), pid_);
  return ProcStatus::EXITED;
}

Status BuiltinProxyClient::GetPidOwningIoQueues(bool is_dynamic, int32_t &pid) {
  if (is_dynamic) {
    pid = pid_;
    GELOGD("Get cpu schedule pid = %d success", pid_);
    return SUCCESS;
  }

  rtBindHostpidInfo_t info{};
  info.cpType = RT_DEV_PROCESS_CP1;
  uint32_t host_pid = 0U;
  GE_CHK_RT_RET(rtDeviceGetBareTgid(&host_pid));
  info.hostPid = host_pid;
  info.chipId = static_cast<uint32_t>(GetDeviceId());
  GE_CHK_RT_RET(rtQueryDevPid(&info, &pid));
  GELOGD("Get cpu schedule pid = %d success.", pid);
  return SUCCESS;
}

Status BuiltinProxyClient::PreLoadProcess(const deployer::ExecutorRequest_BatchLoadModelMessage &load_model_desc) {
  std::vector<std::string> transfer_om_path_list;
  const auto &context = GetContext();
  const auto &base_path = context.base_dir;
  for (const auto &model : load_model_desc.models()) {
    const auto &path =  model.model_path();
    GE_CHK_STATUS_RET(ProcessUtils::IsValidPath(path), "The path[%s] is not valid.", path.c_str());
    transfer_om_path_list.emplace_back(path);
  }
  GE_CHK_BOOL_RET_STATUS(transfer_om_path_list.size() > 0, FAILED, "Client has no om to transfer.");
  auto model_path = transfer_om_path_list[0].substr(0, transfer_om_path_list[0].rfind('/') + 1);
  auto tar_path = base_path + model_path;
  GE_CHK_STATUS_RET(ProcessUtils::IsValidPath(tar_path), "The path[%s] is not valid.", tar_path.c_str());

  auto tar_name = std::to_string(TsdClient::GetLoadFileCount()) + "_Ascend-flow_model.tar.gz";

  std::string path_list_str;
  for (const auto &path : transfer_om_path_list) {
    path_list_str += " ";
    path_list_str += path;
  }

  std::string tar_cmd = "tar czf " + tar_path + tar_name + " -C " + base_path + path_list_str;
  GE_CHK_STATUS_RET(ProcessUtils::SystemByExecuteUser(tar_cmd), "Failed to tar om files, cmd = %s.", tar_cmd.c_str());
  GE_MAKE_GUARD(rm_process, ([&tar_path, &tar_name]() {
                  std::string rm_cmd = "rm -rf " + tar_path + tar_name;
                  (void) ProcessUtils::SystemByExecuteUser(rm_cmd.c_str());
                }));
  std::lock_guard<std::mutex> lk(mu_);
  GE_CHK_STATUS_RET(TsdClient::GetInstance().LoadFile(context.device_id, tar_path, tar_name),
                    "Failed to transfer om files, device_id = %d, tar path = %s, tar name = %s",
                    context.device_id, tar_path.c_str(), tar_name.c_str());
  return SUCCESS;
}

Status BuiltinProxyClient::AfterLoadProcess(const deployer::ExecutorRequest_BatchLoadModelMessage &load_model_desc) {
  const auto &context = GetContext();
  for (const auto &model : load_model_desc.models()) {
    const auto &path =  model.model_path();
    GE_CHK_STATUS_RET(ProcessUtils::IsValidPath(path), "The path[%s] is not valid.", path.c_str());
    std::lock_guard<std::mutex> lk(mu_);
    GE_CHK_STATUS_RET(TsdClient::GetInstance().UnloadFile(context.device_id, path),
                      "Failed to rm om files, device_id = %d, path = %s.",
                      context.device_id, path.c_str());
  }
  return SUCCESS;
}
}  // namespace ge
