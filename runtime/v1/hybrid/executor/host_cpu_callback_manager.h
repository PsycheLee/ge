/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_EXECUTOR_HYBRID_EXECUTOR_HOST_CPU_CALLBACK_MANAGER_H_
#define AIR_EXECUTOR_HYBRID_EXECUTOR_HOST_CPU_CALLBACK_MANAGER_H_

#include "hybrid/executor/callback_manager.h"

namespace ge {
namespace hybrid {
class HostCpuCallbackManager : public CallbackManager {
 public:
  Status Init() override;
  Status Destroy() override;
  Status RegisterCallbackFunc(const rtStream_t stream, const std::function<void()> &callback) override;
};
}  // namespace hybrid
}  // namespace ge
#endif  // AIR_EXECUTOR_HYBRID_EXECUTOR_HOST_CPU_CALLBACK_MANAGER_H_
