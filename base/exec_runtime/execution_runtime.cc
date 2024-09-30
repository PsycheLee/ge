/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "exec_runtime/execution_runtime.h"
#include "mmpa/mmpa_api.h"
#include "runtime/rt.h"
#include "graph/ge_context.h"
#include "graph/ge_local_context.h"

namespace ge {
namespace {
constexpr const char_t *kHeterogeneousRuntimeLibName = "libmodel_deployer.so";
constexpr const char_t *kResourceConfigPath = "RESOURCE_CONFIG_PATH";
constexpr const char_t *kEsClusterConfigPath = "ESCLUSTER_CONFIG_PATH";
constexpr const char_t *kHelperResFilePath = "HELPER_RES_FILE_PATH";
const std::string kHelperSocVersion = "Ascend310P3";
}
std::mutex ExecutionRuntime::mu_;
thread_local bool ExecutionRuntime::in_heterogeneous_executor_ = false;
bool ExecutionRuntime::global_in_heterogeneous_executor_ = false;
void *ExecutionRuntime::handle_;
std::shared_ptr<ExecutionRuntime> ExecutionRuntime::instance_;

void ExecutionRuntime::SetExecutionRuntime(const std::shared_ptr<ExecutionRuntime> &instance) {
  const std::lock_guard<std::mutex> lk(mu_);
  instance_ = instance;
}

ExecutionRuntime *ExecutionRuntime::GetInstance() {
  const std::lock_guard<std::mutex> lk(mu_);
  return instance_.get();
}

Status ExecutionRuntime::InitHeterogeneousRuntime(const std::map<std::string, std::string> &options) {
  if (handle_ != nullptr) {
    GELOGI("Heterogeneous runtime has been inited.");
    return SUCCESS;
  }
  GE_DISMISSABLE_GUARD(rollback, ([]() { FinalizeExecutionRuntime(); }));
  GE_CHK_STATUS_RET(LoadHeterogeneousLib(), "Failed to load heterogeneous lib.");
  GE_CHK_STATUS_RET(SetupHeterogeneousRuntime(options), "Failed to setup heterogeneous runtime.");
  GE_DISMISS_GUARD(rollback);
  GEEVENT("Heterogeneous runtime init success.");
  return SUCCESS;
}

Status ExecutionRuntime::LoadHeterogeneousLib() {
  const auto open_flag =
      static_cast<int32_t>(static_cast<uint32_t>(MMPA_RTLD_NOW) | static_cast<uint32_t>(MMPA_RTLD_GLOBAL));
  handle_ = mmDlopen(kHeterogeneousRuntimeLibName, open_flag);
  if (handle_ == nullptr) {
    const auto *error_msg = mmDlerror();
    GE_IF_BOOL_EXEC(error_msg == nullptr, error_msg = "unknown error");
    GELOGE(FAILED, "[Dlopen][So] failed, so name = %s, error_msg = %s", kHeterogeneousRuntimeLibName, error_msg);
    return FAILED;
  }
  GELOGD("Open %s succeeded", kHeterogeneousRuntimeLibName);
  return SUCCESS;
}

Status ExecutionRuntime::SetupHeterogeneousRuntime(const std::map<std::string, std::string> &options) {
  using InitFunc = Status(*)(const std::map<std::string, std::string> &);
  const auto init_func = reinterpret_cast<InitFunc>(mmDlsym(handle_, "InitializeHeterogeneousRuntime"));
  if (init_func == nullptr) {
    GELOGE(FAILED, "[Dlsym] failed to find function: InitializeHeterogeneousRuntime");
    return FAILED;
  }
  GE_CHK_STATUS_RET(init_func(options), "Failed to invoke InitializeHeterogeneousRuntime");
  return SUCCESS;
}

void ExecutionRuntime::FinalizeExecutionRuntime() {
  GEEVENT("Execution runtime finalize begin.");
  const auto instance = GetInstance();
  if (instance != nullptr) {
    (void) instance->Finalize();
    instance_ = nullptr;
  }

  if (handle_ != nullptr) {
    GELOGD("close so: %s", kHeterogeneousRuntimeLibName);
    (void) mmDlclose(handle_);
    handle_ = nullptr;
  }
  GEEVENT("Execution runtime finalized.");
}

void ExecutionRuntime::UpdateGraphOptions(const std::string &key, const std::string &value) {
  auto graph_options = GetThreadLocalContext().GetAllGraphOptions();
  graph_options[key] = value;
  GetThreadLocalContext().SetGraphOption(graph_options);
}

bool ExecutionRuntime::IsHeterogeneousHost() {
  // 离线场景在拉远环境编译1980的om，rts接口会返回true，导致切分出cpu engine子图
  // 当前1980不支持执行cpu engine的子图，加形态判断区分是否是拉远场景，否则编译处的om在1980执行报错
  // 1980支持cpu engine子图后，这里是否切分cpu子图和形态解耦，这部分代码可用其他option如具体切分策略替换
  std::string distribute_flag;
  (void)GetThreadLocalContext().GetOption(DISTRIBUTED_CLUSTER_BUILD, distribute_flag);
  std::string soc_version;
  (void)GetThreadLocalContext().GetOption(SOC_VERSION, soc_version);
  if ((distribute_flag == "1") && (soc_version != kHelperSocVersion)) {
    return false;
  }
  int32_t heterogeneous_flag = 0;
  return ((rtGetIsHeterogenous(&heterogeneous_flag) == RT_ERROR_NONE) &&
          (heterogeneous_flag == ge::ExecutionRuntime::kRuntimeTypeHeterogeneous));
}

bool ExecutionRuntime::IsHeterogeneous() {
  std::string resource_path;
  (void)ge::GetContext().GetOption(RESOURCE_CONFIG_PATH, resource_path);
  if (!resource_path.empty()) {
    GELOGI("Get is heterogenous from option[%s], path = %s", RESOURCE_CONFIG_PATH, resource_path.c_str());
    return true;
  }

  int32_t heterogeneous_flag = 0;
  if (rtGetIsHeterogenous(&heterogeneous_flag) == RT_ERROR_NONE &&
    heterogeneous_flag == ge::ExecutionRuntime::kRuntimeTypeHeterogeneous) {
    GELOGI("Get is heterogenous flag success, heterogeneous_flag = %d", heterogeneous_flag);
    return true;
  }

  constexpr size_t kMaxPathLen = 1024UL;
  char_t file_path[kMaxPathLen]{};
  int32_t ret = mmGetEnv(kResourceConfigPath, file_path, kMaxPathLen);
  if (ret == EN_OK) {
    GELOGI("Get resource config path success, path = %s", file_path);
    UpdateGraphOptions(RESOURCE_CONFIG_PATH, file_path);
    return true;
  }

  ret = mmGetEnv(kEsClusterConfigPath, file_path, kMaxPathLen);
  if (ret == EN_OK) {
    GELOGI("Get embedding service cluster config path success, path = %s", file_path);
    return true;
  }

  std::string distribute_flag;
  (void)GetThreadLocalContext().GetOption(DISTRIBUTED_CLUSTER_BUILD, distribute_flag);
  if (distribute_flag == "1") {
    GELOGI("Offline build for distribute mode.");
    return true;
  }
  return false;
}

bool ExecutionRuntime::IsMbufAllocatorEnabled() {
  const int32_t base = 10;
  const char *enable_mbuf_allocator = std::getenv("ENABLE_MBUF_ALLOCATOR");
  if ((enable_mbuf_allocator != nullptr) &&
      (static_cast<int32_t>(std::strtol(enable_mbuf_allocator, nullptr, base)) == 1)) {
    GELOGD("ENABLE_MBUF_ALLOCATOR=[%s].", enable_mbuf_allocator);
    return true;
  }
  return false;
}

void ExecutionRuntime::EnableInHeterogeneousExecutor() {
  in_heterogeneous_executor_ = true;
}

void ExecutionRuntime::EnableGlobalInHeterogeneousExecutor() {
  global_in_heterogeneous_executor_ = true;
}

bool ExecutionRuntime::IsInHeterogeneousExecutor() {
  return global_in_heterogeneous_executor_ || in_heterogeneous_executor_;
}

const std::string &ExecutionRuntime::GetCompileHostResourceType() const {
  static std::string empty_string;
  return empty_string;
}

const std::map<std::string, std::string> &ExecutionRuntime::GetCompileDeviceInfo() const {
  static std::map<std::string, std::string> empty_map;
  return empty_map;
}

bool ExecutionRuntime::IsSoc() {
  return std::getenv(kHelperResFilePath) != nullptr;
}
}  // namespace ge