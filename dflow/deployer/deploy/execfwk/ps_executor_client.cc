/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "deploy/execfwk/ps_executor_client.h"
#include "common/config/configurations.h"
#include "common/config/cluster_spec.h"
#include "graph/ge_context.h"
#include "graph/ge_local_context.h"
#include "common/debug/log.h"
#include "dflow/inc/data_flow/model/pne_model.h"
#include "common/utils/deploy_location.h"

namespace ge {
namespace {
PneExecutorClientCreatorRegistrar<PsExecutorClient> __attribute__((unused)) ps_client_reg(PNE_ID_PS);
constexpr const char_t * const kArgsKeyBaseDir = "--base_dir";
constexpr const char_t * const kArgsKeyMsgQueueDeviceId = "--msg_queue_device_id";
}

PsExecutorClient::PsExecutorClient(int32_t device_id) :
      HostCpuExecutorClient(device_id) {}

Status PsExecutorClient::GenerateKvArgs(std::map<std::string, std::string> &kv_args) {
  const auto &context = GetContext();
  kv_args[kArgsKeyBaseDir] = context.base_dir;
  int32_t msg_queue_device_id = DeployLocation::IsNpu() ? GetDeviceId() : 0;
  kv_args[kArgsKeyMsgQueueDeviceId] = std::to_string(msg_queue_device_id);
  return SUCCESS;
}
} // namespace ge
