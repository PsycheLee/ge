/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef BASE_RUNTIME_EXECUTION_RUNTIME_H_
#define BASE_RUNTIME_EXECUTION_RUNTIME_H_

#include <memory>
#include <map>
#include <string>
#include "external/ge/ge_api_error_codes.h"
#include "common/model/model_deploy_resource.h"
#include "exec_runtime/deploy/model_deployer.h"
#include "exec_runtime/deploy/exchange_service.h"

namespace ge {
class ExecutionRuntime {
 public:
  ExecutionRuntime() = default;
  GE_DELETE_ASSIGN_AND_COPY(ExecutionRuntime);
  virtual ~ExecutionRuntime() = default;

  static ExecutionRuntime *GetInstance();

  static Status InitHeterogeneousRuntime(const std::map<std::string, std::string> &options);

  static void FinalizeExecutionRuntime();

  static bool IsHeterogeneous();

  static bool IsHeterogeneousHost();

  static void SetExecutionRuntime(const std::shared_ptr<ExecutionRuntime> &instance);

  static bool IsMbufAllocatorEnabled();

  static void EnableInHeterogeneousExecutor();

  static void EnableGlobalInHeterogeneousExecutor();

  static bool IsInHeterogeneousExecutor();

  static bool IsSoc();

  /// Initialize ExecutionRuntime
  /// @param execution_runtime    instance of execution runtime
  /// @param options              options for initialization
  /// @return                     SUCCESS if initialization is successful, otherwise returns appropriate error code
  virtual Status Initialize(const std::map<std::string, std::string> &options) = 0;

  /// Finalize ExecutionRuntime
  virtual Status Finalize() = 0;

  /// Get ModelDeployer
  /// @return                       pointer to the instance of ModelDeployer
  virtual ModelDeployer &GetModelDeployer() = 0;

  /// Get ExchangeService
  /// @return                       pointer to the instance of ExchangeService
  virtual ExchangeService &GetExchangeService() = 0;

  virtual const std::string &GetCompileHostResourceType() const;

  virtual const std::map<std::string, std::string> &GetCompileDeviceInfo() const;
  static const int32_t kRuntimeTypeHeterogeneous = 1;
 private:
  static Status LoadHeterogeneousLib();
  static Status SetupHeterogeneousRuntime(const std::map<std::string, std::string> &options);
  static void UpdateGraphOptions(const std::string &key, const std::string &value);
  static std::mutex mu_;
  thread_local static bool in_heterogeneous_executor_;
  static bool global_in_heterogeneous_executor_;
  static void *handle_;
  static std::shared_ptr<ExecutionRuntime> instance_;
};
}  // namespace ge

#endif  // BASE_RUNTIME_EXECUTION_RUNTIME_H_
