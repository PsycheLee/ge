/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <unistd.h>
#include <climits>
#include <dlfcn.h>
#include <string>
#include <vector>
#include "graph/utils/op_desc_utils.h"
#include "register/host_cpu_context.h"
#include "register/register.h"
#include "mmpa/mmap_api.h"
#include "util/log.h"
#include "path_utils.h"

namespace {
constexpr char kInitCpuConstFoldingFunc[] = "InitCpuConstantFoldingNew";
constexpr char kCpuConstantFoldingComputeFunc[] = "CpuConstantFoldingComputeNew";
constexpr char kLibName[] = "libaicpu_const_folding.so";

using InitCpuConstFoldingFunc = int32_t (*)(ge::HostCpuOp *(*)());
using CpuConstantFoldingComputeFunc = int32_t (*)(
    ge::Operator &op,
    const std::map<std::string, const ge::Tensor> &inputs,
    const std::map<std::string, const ge::Tensor> &outputs);

CpuConstantFoldingComputeFunc g_folding_compute_func = nullptr;

std::string FindLibraryPath(const std::string &base_path) {
  const std::vector<std::string> kCandidatePaths = {
    base_path + "compiler/lib64/" + kLibName,
    base_path + "x86_64-linux/lib64/" + kLibName,
    base_path + "aarch64-linux/lib64/" + kLibName
  };

  for (const auto &candidate_path : kCandidatePaths) {
    std::string real_path = aicpu::GetRealPath(candidate_path);
    if (!real_path.empty()) {
      AICPUE_LOGI("Found library path: %s", real_path.c_str());
      return real_path;
    }
  }
  return "";
}

ge::Status LoadLibraryFunctions(void *handle) {
  if (handle == nullptr) {
    AICPUE_LOGE("Invalid library handle");
    return ge::FAILED;
  }

  auto init_func = reinterpret_cast<InitCpuConstFoldingFunc>(
      dlsym(handle, kInitCpuConstFoldingFunc));
  if (init_func == nullptr) {
    AICPUE_LOGW("Failed to get function %s, reason: %s",
                kInitCpuConstFoldingFunc, dlerror());
    return ge::FAILED;
  }

  g_folding_compute_func = reinterpret_cast<CpuConstantFoldingComputeFunc>(
      dlsym(handle, kCpuConstantFoldingComputeFunc));
  if (g_folding_compute_func == nullptr) {
    AICPUE_LOGW("Failed to get function %s, reason: %s",
                kCpuConstantFoldingComputeFunc, dlerror());
    return ge::FAILED;
  }

  int32_t ret = init_func([]() -> ge::HostCpuOp * {
    return new (std::nothrow) ge::HostCpuKernelWrapperOp();
  });

  if (ret != 0) {
    AICPUE_LOGW("Failed to initialize function %s, ret: %d",
                kInitCpuConstFoldingFunc, ret);
    return ge::FAILED;
  }

  return ge::SUCCESS;
}
}

ge::Status Initialize(const ge::HostCpuContext &ctx) {
  (void)ctx;
  AICPUE_LOGI("Start to get cpu constant folding library path");

  const char *path_env = nullptr;
  MM_SYS_GET_ENV(MM_ENV_ASCEND_HOME_PATH, path_env);
  if (path_env == nullptr) {
    AICPUE_LOGE("ASCEND_HOME_PATH environment variable not found");
    return ge::FAILED;
  }

  std::string base_path = aicpu::EnsureTrailingSlash(path_env);
  AICPUE_LOGI("ASCEND_HOME_PATH is %s", base_path.c_str());

  std::string lib_path = FindLibraryPath(base_path);
  if (lib_path.empty()) {
    AICPUE_LOGE("%s not found in any candidate path", kLibName);
    return ge::FAILED;
  }

  void *handle = dlopen(lib_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (handle == nullptr) {
    AICPUE_LOGW("Failed to open library %s, reason: %s", lib_path.c_str(), dlerror());
    return ge::FAILED;
  }
  AICPUE_LOGI("Successfully open library: %s", lib_path.c_str());

  ge::Status status = LoadLibraryFunctions(handle);
  if (status != ge::SUCCESS) {
    return status;
  }

  AICPUE_LOGI("Host CPU kernel wrapper initialized successfully");
  return ge::SUCCESS;
}

namespace ge {
HostCpuKernelWrapperOp::HostCpuKernelWrapperOp() = default;

ge::Status HostCpuKernelWrapperOp::Compute(
    ge::Operator &op,
    const std::map<std::string, const ge::Tensor> &inputs,
    const std::map<std::string, const ge::Tensor> &outputs) {
  AICPUE_LOGI("Enter host CPU kernel wrapper compute");

  if (g_folding_compute_func == nullptr) {
    AICPUE_LOGW("Function %s pointer is null", kCpuConstantFoldingComputeFunc);
    return ge::FAILED;
  }

  int32_t ret = g_folding_compute_func(op, inputs, outputs);
  if (ret != 0) {
    AICPUE_LOGW("Function %s failed, ret: %d", kCpuConstantFoldingComputeFunc, ret);
    return ge::FAILED;
  }

  AICPUE_LOGI("Host CPU kernel wrapper compute succeeded");
  return ge::SUCCESS;
}

  REGISTER_HOST_CPU_OP_BUILDER("HostCpuKernelWrapperOp", ge::HostCpuKernelWrapperOp);
}
