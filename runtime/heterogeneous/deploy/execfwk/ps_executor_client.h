/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_HETEROGENEOUS_DEPLOY_EXECFWK_PS_EXECUTOR_CLIENT_H_
#define AIR_RUNTIME_HETEROGENEOUS_DEPLOY_EXECFWK_PS_EXECUTOR_CLIENT_H_

#include <map>
#include <string>
#include "builtin_executor_client.h"

namespace ge {
class PsExecutorClient : public HostCpuExecutorClient {
 public:
  explicit PsExecutorClient(int32_t device_id);
  ~PsExecutorClient() override = default;
 protected:
  Status GenerateKvArgs(std::map<std::string, std::string> &kv_args) override;
};
} // namespace ge
#endif // AIR_RUNTIME_HETEROGENEOUS_DEPLOY_EXECFWK_PS_EXECUTOR_CLIENT_H_
