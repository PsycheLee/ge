/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "runtime/local_execution_runtime.h"
#include "runtime/deploy/local_model_deployer.h"
#include "runtime/deploy/local_exchange_service.h"

namespace ge {
Status LocalExecutionRuntime::Initialize(const std::map<std::string, std::string> &options) {
  (void)options;
  return SUCCESS;
}

Status LocalExecutionRuntime::Finalize() {
  return model_deployer_.Finalize();
}

ModelDeployer &LocalExecutionRuntime::GetModelDeployer() {
  return model_deployer_;
}

ExchangeService &LocalExecutionRuntime::GetExchangeService() {
  return exchange_service_;
}
}  // namespace ge
