/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "framework/runtime/dump/exception_dump_impl.h"
#include "framework/common/debug/ge_log.h"

namespace ge {
namespace dump {

ExceptionDumpImpl::ExceptionDumpImpl() = default;

ExceptionDumpImpl::~ExceptionDumpImpl() = default;

Status ExceptionDumpImpl::SaveOpInfo(const Om2TaskInfo& task_info) {
  const char* op_name = (task_info.op_name != nullptr) ? task_info.op_name : "";
  const char* op_type = (task_info.op_type != nullptr) ? task_info.op_type : "";
  GELOGD("SaveOpInfo: op_name=%s, task_id=%u, stream_id=%u",
         op_name, task_info.task_id, task_info.stream_id);

  // 构建 OpDescInfo
  OpDescInfo op_info = {};
  op_info.op_name = op_name;
  op_info.op_type = op_type;
  op_info.id.task_id = task_info.task_id;
  op_info.id.stream_id = task_info.stream_id;
  op_info.id.context_id = task_info.context_id;
  op_info.id.thread_id = task_info.thread_id;
  op_info.args = task_info.args_base;
  op_info.args_size = task_info.args_size;

  // 保存输入输出张量信息
  if ((task_info.input_num > 0U) && (task_info.inputs == nullptr)) {
    GELOGE(PARAM_INVALID, "[Check][Param] OM2 task input entries is null, input_num=%u.", task_info.input_num);
    return PARAM_INVALID;
  }
  for (uint32_t i = 0; i < task_info.input_num; ++i) {
    const auto &entry = task_info.inputs[i];
    if (entry.tensor == nullptr) {
      GELOGE(PARAM_INVALID, "[Check][Param] OM2 task input tensor is null, index=%u.", i);
      return PARAM_INVALID;
    }
    const auto &tensor = *entry.tensor;
    if ((tensor.shape_dims_num > 0U) && (tensor.shape_dims == nullptr)) {
      GELOGE(PARAM_INVALID, "[Check][Param] OM2 task input tensor shape dims is null, index=%u, dims_num=%u.",
             i, tensor.shape_dims_num);
      return PARAM_INVALID;
    }
    op_info.input_addrs.emplace_back(reinterpret_cast<void*>(tensor.device_address));
    op_info.input_size.emplace_back(tensor.size);
    op_info.input_data_type.emplace_back(static_cast<ge::DataType>(tensor.data_type));
    op_info.input_format.emplace_back(static_cast<ge::Format>(tensor.format));
    std::vector<int64_t> shape;
    for (uint32_t j = 0; j < tensor.shape_dims_num; ++j) {
      shape.emplace_back(tensor.shape_dims[j]);
    }
    op_info.input_shape.emplace_back(shape);
  }

  if ((task_info.output_num > 0U) && (task_info.outputs == nullptr)) {
    GELOGE(PARAM_INVALID, "[Check][Param] OM2 task output entries is null, output_num=%u.", task_info.output_num);
    return PARAM_INVALID;
  }
  for (uint32_t i = 0; i < task_info.output_num; ++i) {
    const auto &entry = task_info.outputs[i];
    if (entry.tensor == nullptr) {
      GELOGE(PARAM_INVALID, "[Check][Param] OM2 task output tensor is null, index=%u.", i);
      return PARAM_INVALID;
    }
    const auto &tensor = *entry.tensor;
    if ((tensor.shape_dims_num > 0U) && (tensor.shape_dims == nullptr)) {
      GELOGE(PARAM_INVALID, "[Check][Param] OM2 task output tensor shape dims is null, index=%u, dims_num=%u.",
             i, tensor.shape_dims_num);
      return PARAM_INVALID;
    }
    op_info.output_addrs.emplace_back(reinterpret_cast<void*>(tensor.device_address));
    op_info.output_size.emplace_back(tensor.size);
    op_info.output_data_type.emplace_back(static_cast<ge::DataType>(tensor.data_type));
    op_info.output_format.emplace_back(static_cast<ge::Format>(tensor.format));
    std::vector<int64_t> shape;
    for (uint32_t j = 0; j < tensor.shape_dims_num; ++j) {
      shape.push_back(tensor.shape_dims[j]);
    }
    op_info.output_shape.push_back(shape);
  }

  // 保存 workspace 信息
  if ((task_info.workspace_num > 0U) &&
      ((task_info.workspace_addrs == nullptr) || (task_info.workspace_sizes == nullptr))) {
    GELOGE(PARAM_INVALID, "[Check][Param] OM2 task workspace info is null, workspace_num=%u.",
           task_info.workspace_num);
    return PARAM_INVALID;
  }
  for (uint32_t i = 0; i < task_info.workspace_num; ++i) {
    op_info.space_addrs.push_back(reinterpret_cast<void*>(task_info.workspace_addrs[i]));
    op_info.workspace_bytes.push_back(task_info.workspace_sizes[i]);
  }

  // 保存到 K-V 表，key 为 (task_id, stream_id)
  uint64_t key = (static_cast<uint64_t>(task_info.task_id) << 32) | task_info.stream_id;
  op_info_map_[key] = op_info;

  return SUCCESS;
}

Status ExceptionDumpImpl::GetOpDescInfo(uint32_t task_id, uint32_t stream_id,
                                         OpDescInfo& op_info) const {
  GELOGD("GetOpDescInfo: task_id=%u, stream_id=%u", task_id, stream_id);

  uint64_t key = (static_cast<uint64_t>(task_id) << 32) | stream_id;
  const auto iter = op_info_map_.find(key);
  if (iter == op_info_map_.end()) {
    GELOGE(FAILED, "OpDescInfo not found, task_id=%u, stream_id=%u", task_id, stream_id);
    return FAILED;
  }

  op_info = iter->second;
  return SUCCESS;
}

void ExceptionDumpImpl::Clear() {
  op_info_map_.clear();
}

}  // namespace dump
}  // namespace ge
