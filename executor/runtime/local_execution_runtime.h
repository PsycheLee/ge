/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef EXECUTOR_RUNTIME_LOCAL_EXECUTION_RUNTIME_H_
#define EXECUTOR_RUNTIME_LOCAL_EXECUTION_RUNTIME_H_

#include "exec_runtime/execution_runtime.h"
#include "runtime/deploy/local_model_deployer.h"
#include "runtime/deploy/local_exchange_service.h"

namespace ge {
class LocalExecutionRuntime : public ExecutionRuntime {
 public:
  Status Initialize(const std::map<std::string, std::string> &options) override;

  Status Finalize() override;

  ModelDeployer &GetModelDeployer() override;

  ExchangeService &GetExchangeService() override;

 private:
  LocalModelDeployer model_deployer_;
  LocalExchangeService exchange_service_;
};
}  // namespace ge
#endif  // EXECUTOR_RUNTIME_LOCAL_EXECUTION_RUNTIME_H_
