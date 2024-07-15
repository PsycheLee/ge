/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "hybrid/executor/host_cpu_callback_manager.h"
#include "framework/common/debug/ge_log.h"

namespace ge {
namespace hybrid {
Status HostCpuCallbackManager::Init() {
  return SUCCESS;
}
Status HostCpuCallbackManager::Destroy() {
  return SUCCESS;
}
Status HostCpuCallbackManager::RegisterCallbackFunc(const rtStream_t stream, const std::function<void()> &callback) {
  (void) stream;
  GELOGD("callback start");
  callback();
  GELOGD("callback ended");
  return SUCCESS;
}
}  // namespace hybrid
}  // namespace ge
