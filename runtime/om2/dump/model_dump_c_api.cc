/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "framework/runtime/dump/model_dump_c_api.h"
#include "framework/runtime/dump/model_dump_manager.h"
#include "framework/common/debug/ge_log.h"

namespace {
constexpr int32_t PARAM_INVALID = 0x07FFFFFF;
constexpr int32_t SUCCESS = 0;
}  // namespace

// 将 C 结构体转换为内部 ge::dump 结构体
static void ConvertToInternalModelInfo(const struct ModelDumpInfo* c_info,
                                        ge::dump::ModelDumpInfo& internal_info) {
  internal_info.model_id = c_info->model_id;
  internal_info.model_name = c_info->model_name;
  internal_info.root_graph_name = c_info->root_graph_name;
  internal_info.device_id = c_info->device_id;
  internal_info.rt_model_handle = static_cast<rtModel_t>(c_info->rt_model_handle);
  internal_info.step_id_addr = c_info->step_id_addr;
  internal_info.loop_cond_addr = c_info->loop_cond_addr;
  internal_info.iterations_per_loop_addr = c_info->iterations_per_loop_addr;
}

static void ConvertToInternalTaskInfo(const struct TaskDumpInfo* c_info,
                                      ge::dump::TaskDumpInfo& internal_info) {
  internal_info.op_name = c_info->op_name;
  internal_info.op_type = c_info->op_type;
  internal_info.task_id = c_info->task_id;
  internal_info.stream_id = c_info->stream_id;
  internal_info.context_id = c_info->context_id;
  internal_info.thread_id = c_info->thread_id;
  internal_info.op_desc_id = c_info->op_desc_id;
  internal_info.args_base = c_info->args_base;
  internal_info.args_size = c_info->args_size;
  internal_info.input_num = c_info->input_num;
  internal_info.inputs = static_cast<const ge::dump::DumpTensorInfo*>(
      static_cast<const void*>(c_info->inputs));
  internal_info.output_num = c_info->output_num;
  internal_info.outputs = static_cast<const ge::dump::DumpTensorInfo*>(
      static_cast<const void*>(c_info->outputs));
  internal_info.workspace_num = c_info->workspace_num;
  internal_info.workspace_addrs = c_info->workspace_addrs;
  internal_info.workspace_sizes = c_info->workspace_sizes;
  internal_info.task_type = c_info->task_type;
  internal_info.stream = static_cast<rtStream_t>(c_info->stream);
  internal_info.is_raw_address = (c_info->is_raw_address != 0U);
}

static void ConvertToExternalOpInfo(const ge::OpDescInfo& internal_info,
                                    struct OpDescInfo* c_info) {
  if (c_info != nullptr) {
    c_info->op_name = internal_info.op_name.c_str();
    c_info->op_type = internal_info.op_type.c_str();
    c_info->op_desc_id = 0U;  // 内部 ge::OpDescInfo 无此字段，预留置0
  }
}

int32_t GeModelDumpManagerSetModelInfo(uint32_t model_id,
                                        void* instance_handle,
                                        const struct ModelDumpInfo* model_info,
                                        const void* extended_attrs,
                                        size_t extended_attrs_size) {
  // 预留参数
  (void)model_id;
  (void)extended_attrs;
  (void)extended_attrs_size;

  if ((instance_handle == nullptr) || (model_info == nullptr)) {
    GELOGW("ModelDumpManager handle or model_info is null, skip");
    return PARAM_INVALID;
  }

  ge::dump::ModelDumpInfo internal_info;
  ConvertToInternalModelInfo(model_info, internal_info);

  auto* manager = static_cast<ge::dump::ModelDumpManager*>(instance_handle);
  return static_cast<int32_t>(manager->SetModelDumpInfo(internal_info));
}

int32_t GeModelDumpManagerAddTaskInfo(uint32_t model_id,
                                      void* instance_handle,
                                      const struct TaskDumpInfo* task_info,
                                      const void* extended_attrs,
                                      size_t extended_attrs_size) {
  // 预留参数
  (void)model_id;
  (void)extended_attrs;
  (void)extended_attrs_size;

  if ((instance_handle == nullptr) || (task_info == nullptr)) {
    GELOGW("ModelDumpManager handle or task_info is null, skip");
    return PARAM_INVALID;
  }

  ge::dump::TaskDumpInfo internal_info;
  ConvertToInternalTaskInfo(task_info, internal_info);

  auto* manager = static_cast<ge::dump::ModelDumpManager*>(instance_handle);
  return static_cast<int32_t>(manager->AddTaskDumpInfo(internal_info));
}

int32_t GeModelDumpManagerDispatchDumpInfo(uint32_t model_id,
                                            void* instance_handle,
                                            const void* extended_attrs,
                                            size_t extended_attrs_size) {
  // 预留参数
  (void)model_id;
  (void)extended_attrs;
  (void)extended_attrs_size;

  if (instance_handle == nullptr) {
    GELOGW("ModelDumpManager handle is null, skip");
    return PARAM_INVALID;
  }

  auto* manager = static_cast<ge::dump::ModelDumpManager*>(instance_handle);
  return static_cast<int32_t>(manager->DispatchDumpInfo());
}

int32_t GeModelDumpManagerGetOpDescInfo(uint32_t model_id,
                                         void* instance_handle,
                                         uint32_t task_id,
                                         uint32_t stream_id,
                                         struct OpDescInfo* op_info,
                                         const void* extended_attrs,
                                         size_t extended_attrs_size) {
  // 预留参数
  (void)model_id;
  (void)extended_attrs;
  (void)extended_attrs_size;

  if ((instance_handle == nullptr) || (op_info == nullptr)) {
    GELOGW("ModelDumpManager handle or op_info is null, skip");
    return PARAM_INVALID;
  }

  ge::OpDescInfo internal_info;
  auto* manager = static_cast<ge::dump::ModelDumpManager*>(instance_handle);
  int32_t ret = static_cast<int32_t>(manager->GetOpDescInfo(task_id, stream_id, internal_info));
  if (ret == SUCCESS) {
    ConvertToExternalOpInfo(internal_info, op_info);
  }
  return ret;
}

void GeModelDumpManagerClear(uint32_t model_id,
                              void* instance_handle,
                              const void* extended_attrs,
                              size_t extended_attrs_size) {
  // 预留参数
  (void)model_id;
  (void)extended_attrs;
  (void)extended_attrs_size;

  if (instance_handle == nullptr) {
    GELOGW("ModelDumpManager handle is null, skip");
    return;
  }

  auto* manager = static_cast<ge::dump::ModelDumpManager*>(instance_handle);
  manager->Clear();
}
