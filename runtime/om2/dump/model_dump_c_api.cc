/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "framework/runtime/dump/model_dump_manager.h"
#include "framework/common/debug/ge_log.h"

namespace {
constexpr int32_t PARAM_INVALID = 0x07FFFFFF;
constexpr int32_t SUCCESS = 0;
}  // namespace

int32_t ge_model_dump_manager_set_model_info(void* handle,
                                               const ge::dump::ModelDumpInfo* model_info) {
  if ((handle == nullptr) || (model_info == nullptr)) {
    GELOGW("ModelDumpManager handle or model_info is null, skip");
    return PARAM_INVALID;
  }

  auto* manager = static_cast<ge::dump::ModelDumpManager*>(handle);
  return static_cast<int32_t>(manager->SetModelDumpInfo(*model_info));
}

int32_t ge_model_dump_manager_add_task_info(void* handle,
                                              const ge::dump::TaskDumpInfo* task_info) {
  if ((handle == nullptr) || (task_info == nullptr)) {
    GELOGW("ModelDumpManager handle or task_info is null, skip");
    return PARAM_INVALID;
  }

  auto* manager = static_cast<ge::dump::ModelDumpManager*>(handle);
  return static_cast<int32_t>(manager->AddTaskDumpInfo(*task_info));
}

int32_t ge_model_dump_manager_dispatch_dump_info(void* handle) {
  if (handle == nullptr) {
    GELOGW("ModelDumpManager handle is null, skip");
    return PARAM_INVALID;
  }

  auto* manager = static_cast<ge::dump::ModelDumpManager*>(handle);
  return static_cast<int32_t>(manager->DispatchDumpInfo());
}

int32_t ge_model_dump_manager_get_op_desc_info(void* handle,
                                                 uint32_t task_id,
                                                 uint32_t stream_id,
                                                 ge::OpDescInfo* op_info) {
  if ((handle == nullptr) || (op_info == nullptr)) {
    GELOGW("ModelDumpManager handle or op_info is null, skip");
    return PARAM_INVALID;
  }

  auto* manager = static_cast<ge::dump::ModelDumpManager*>(handle);
  return static_cast<int32_t>(manager->GetOpDescInfo(task_id, stream_id, *op_info));
}

void ge_model_dump_manager_clear(void* handle) {
  if (handle == nullptr) {
    GELOGW("ModelDumpManager handle is null, skip");
    return;
  }

  auto* manager = static_cast<ge::dump::ModelDumpManager*>(handle);
  manager->Clear();
}
