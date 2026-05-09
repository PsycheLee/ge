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

Status ExceptionDumpImpl::SaveOpInfo(const TaskDumpInfo& task_info) {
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
  for (uint32_t i = 0; i < task_info.input_num; ++i) {
    op_info.input_addrs.emplace_back(reinterpret_cast<void*>(task_info.inputs[i].device_address));
    op_info.input_size.emplace_back(task_info.inputs[i].size);
    op_info.input_data_type.emplace_back(static_cast<ge::DataType>(task_info.inputs[i].data_type));
    op_info.input_format.emplace_back(static_cast<ge::Format>(task_info.inputs[i].format));
    std::vector<int64_t> shape;
    for (uint32_t j = 0; j < task_info.inputs[i].shape_dims_num; ++j) {
      shape.emplace_back(task_info.inputs[i].shape_dims[j]);
    }
    op_info.input_shape.emplace_back(shape);
  }

  for (uint32_t i = 0; i < task_info.output_num; ++i) {
    op_info.output_addrs.emplace_back(reinterpret_cast<void*>(task_info.outputs[i].device_address));
    op_info.output_size.emplace_back(task_info.outputs[i].size);
    op_info.output_data_type.emplace_back(static_cast<ge::DataType>(task_info.outputs[i].data_type));
    op_info.output_format.emplace_back(static_cast<ge::Format>(task_info.outputs[i].format));
    std::vector<int64_t> shape;
    for (uint32_t j = 0; j < task_info.outputs[i].shape_dims_num; ++j) {
      shape.push_back(task_info.outputs[i].shape_dims[j]);
    }
    op_info.output_shape.push_back(shape);
  }

  // 保存 workspace 信息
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
