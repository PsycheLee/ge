/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */


#include "exe_graph/runtime/kernel_context.h"
#include "register/kernel_registry_impl.h"
#include "tensor_sequence.h"
#include "resource_mgr.h"
#include "framework/common/debug/ge_log.h"

namespace gert {
ge::graphStatus CreateSession(KernelContext* context) {
  GELOGD("CreateSession begin");
  auto session_id = context->GetInputPointer<uint64_t>(0UL);
  if (session_id == nullptr) {
    GELOGE(ge::PARAM_INVALID, "Get input session_id failed.");
    REPORT_INNER_ERR_MSG("E39999", "Get input session_id failed.");
    return ge::PARAM_INVALID;
  }
  auto output = context->GetOutputPointer<uint64_t>(0UL);
  if (output == nullptr) {
    GELOGE(ge::PARAM_INVALID, "Get output failed.");
    REPORT_INNER_ERR_MSG("E39999", "Get output failed.");
    return ge::PARAM_INVALID;
  }

  *output = *session_id;
  GELOGD("CreateSession session_id:%llu", *session_id);
  return SessionMgr::GetInstance()->CreateSession(*session_id);
}
REGISTER_KERNEL(CreateSession).RunFunc(CreateSession);

uint32_t DestroySession(KernelContext* context) {
  GELOGD("DestroySession begin");
  auto session_id = context->GetInputPointer<uint64_t>(0UL);
  if (session_id == nullptr) {
    GELOGE(ge::PARAM_INVALID, "Get input session_id failed.");
    REPORT_INNER_ERR_MSG("E39999", "Get input session_id failed.");
    return ge::PARAM_INVALID;
  }
  GELOGD("DestroySession session_id:%llu", *session_id);
  return SessionMgr::GetInstance()->DestroySession(*session_id);
}
REGISTER_KERNEL(DestroySession).RunFunc(DestroySession);

uint32_t ClearContainer(KernelContext* context) {
  GELOGD("ClearContainer begin");
  auto session_id = context->GetInputPointer<uint64_t>(0UL);
  if (session_id == nullptr) {
    GELOGE(ge::PARAM_INVALID, "Get input session_id failed.");
    REPORT_INNER_ERR_MSG("E39999", "Get input session_id failed.");
    return ge::PARAM_INVALID;
  }
  auto container_id = context->GetInputPointer<uint64_t>(1UL);
  if (container_id == nullptr) {
    GELOGE(ge::PARAM_INVALID, "Get input container_id failed.");
    REPORT_INNER_ERR_MSG("E39999", "Get input container_id failed.");
    return ge::PARAM_INVALID;
  }

  GELOGD("ClearContainer session_id:%llu container_id:%llu", *session_id, *container_id);
  ResourceMgrPtr rm;
  SessionMgr::GetInstance()->GetRm(*session_id, *container_id, rm);
  return rm->ClearStepResource();
}
REGISTER_KERNEL(ClearContainer).RunFunc(ClearContainer);
}  // namespace aicpu