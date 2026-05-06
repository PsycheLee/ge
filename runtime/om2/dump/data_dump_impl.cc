/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify
 * it under the terms and conditions of the CANN Open Software License
 * Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file
 * except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY
 * KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
 * NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of
 * the License.
 */

#include "framework/runtime/dump/data_dump_impl.h"
#include "framework/runtime/dump/dump_config.h"
#include "framework/common/debug/ge_log.h"
#include "../../runtime/v1/common/aclrt_malloc_helper.h"

namespace ge {
namespace dump {
namespace {
constexpr uint32_t kAicpuLoadFlag = 1U;
}  // namespace

DataDumpImpl::DataDumpImpl() = default;

DataDumpImpl::~DataDumpImpl() {
  Clear();
}

Status DataDumpImpl::SaveTask(const TaskDumpInfo& task_info, ModelTaskType task_type,
                              rtStream_t stream, bool is_op_debug) {
  GELOGD("SaveTask: op_name=%s, task_id=%u, stream_id=%u, is_op_debug=%d",
         task_info.op_name, task_info.task_id, task_info.stream_id, is_op_debug);

  // 保存 Task dump 信息到内部列表
  InnerDumpInfo dump_info = {};
  dump_info.task_id = task_info.task_id;
  dump_info.stream_id = task_info.stream_id;
  dump_info.context_id = task_info.context_id;
  dump_info.thread_id = task_info.thread_id;
  dump_info.task_type = task_type;
  dump_info.stream = stream;
  dump_info.is_op_debug = is_op_debug;
  dump_info.args_base = task_info.args_base;
  dump_info.args_size = task_info.args_size;
  dump_info.op_name = task_info.op_name;
  dump_info.op_type = task_info.op_type;
  dump_info.is_raw_address = task_info.is_raw_address;
  dump_info.cust_to_relevant_offset = task_info.cust_to_relevant_offset;

  // 保存输入输出张量信息
  for (uint32_t i = 0; i < task_info.input_num; ++i) {
    dump_info.inputs.push_back(task_info.inputs[i]);
  }
  for (uint32_t i = 0; i < task_info.output_num; ++i) {
    dump_info.outputs.push_back(task_info.outputs[i]);
  }

  // 保存 workspace 信息
  for (uint32_t i = 0; i < task_info.workspace_num; ++i) {
    dump_info.workspace_addrs.push_back(task_info.workspace_addrs[i]);
    dump_info.workspace_sizes.push_back(task_info.workspace_sizes[i]);
  }

  task_list_.push_back(dump_info);
  return SUCCESS;
}

Status DataDumpImpl::BuildAndLoadOpMappingInfo(const ModelDumpInfo& model_info) {
  GELOGD("BuildAndLoadOpMappingInfo: model_id=%u, task_count=%zu",
         model_info.model_id, task_list_.size());

  if (task_list_.empty()) {
    GELOGI("No task to dump, skip build and load op mapping info");
    return SUCCESS;
  }

  // 1. 构建 OpMappingInfo proto
  toolkit::aicpu::dump::OpMappingInfo op_mapping_info;
  op_mapping_info.set_dump_path(DumpConfig::Instance().GetDumpPath() +
                                std::to_string(model_info.device_id) + "/");
  op_mapping_info.set_model_name(model_info.model_name);
  op_mapping_info.set_model_id(model_info.model_id);
  op_mapping_info.set_dump_step(DumpConfig::Instance().GetDumpStep());
  op_mapping_info.set_flag(kAicpuLoadFlag);

  // 2. 设置 loop 地址（Data Dump 控制用）
  SetOpMappingLoopAddr(model_info.step_id_addr, model_info.loop_cond_addr,
                        model_info.iterations_per_loop_addr, op_mapping_info);

  // 3. 遍历所有 Task，构建 Task proto
  for (const auto& dump_info : task_list_) {
    toolkit::aicpu::dump::Task* task = op_mapping_info.add_task();
    GE_CHECK_NOTNULL(task);
    task->set_task_id(dump_info.task_id);
    task->set_stream_id(dump_info.stream_id);
    task->set_context_id(dump_info.context_id);
    task->set_thread_id(dump_info.thread_id);
    task->set_op_name(dump_info.op_name);
    task->set_op_type(dump_info.op_type);
    task->set_args_base(dump_info.args_base);
    task->set_is_op_debug(dump_info.is_op_debug);
    task->set_is_raw_address(dump_info.is_raw_address);

    // 构建 input 张量信息
    for (size_t i = 0; i < dump_info.inputs.size(); ++i) {
      toolkit::aicpu::dump::Tensor* input_tensor = task->add_input_tensor();
      const auto& tensor = dump_info.inputs[i];
      input_tensor->set_data_type(tensor.data_type);
      input_tensor->set_format(tensor.format);
      input_tensor->set_addr(tensor.device_address);
      input_tensor->set_size(tensor.size);
      for (uint32_t j = 0; j < tensor.shape_dims_num; ++j) {
        input_tensor->add_shape(tensor.shape_dims[j]);
      }
    }

    // 构建 output 张量信息
    for (size_t i = 0; i < dump_info.outputs.size(); ++i) {
      toolkit::aicpu::dump::Tensor* output_tensor = task->add_output_tensor();
      const auto& tensor = dump_info.outputs[i];
      output_tensor->set_data_type(tensor.data_type);
      output_tensor->set_format(tensor.format);
      output_tensor->set_addr(tensor.device_address);
      output_tensor->set_size(tensor.size);
      for (uint32_t j = 0; j < tensor.shape_dims_num; ++j) {
        output_tensor->add_shape(tensor.shape_dims[j]);
      }
    }

    // 构建 workspace 信息
    for (size_t i = 0; i < dump_info.workspace_addrs.size(); ++i) {
      toolkit::aicpu::dump::Workspace* workspace = task->add_workspace();
      workspace->set_addr(dump_info.workspace_addrs[i]);
      workspace->set_size(dump_info.workspace_sizes[i]);
    }
  }

  // 4. 序列化 proto 并下发到 AICPU
  Status ret = ExecuteLoadDumpInfo(op_mapping_info);
  if (ret != SUCCESS) {
    GELOGE(ret, "Execute load dump info failed");
    return ret;
  }

  // 5. 保存 proto 供 Unload 用
  op_mapping_info_ = std::move(op_mapping_info);
  GELOGI("BuildAndLoadOpMappingInfo success, task_count=%zu", task_list_.size());
  return SUCCESS;
}

void DataDumpImpl::SetOpMappingLoopAddr(uint64_t step_id_addr, uint64_t loop_cond_addr,
                                        uint64_t iterations_per_loop_addr,
                                        toolkit::aicpu::dump::OpMappingInfo& op_mapping_info) {
  if (step_id_addr != 0U) {
    op_mapping_info.mutable_loop_info()->set_global_step_addr(step_id_addr);
  }
  if (loop_cond_addr != 0U) {
    op_mapping_info.mutable_loop_info()->set_loop_cond_addr(loop_cond_addr);
  }
  if (iterations_per_loop_addr != 0U) {
    op_mapping_info.mutable_loop_info()->set_iterations_per_loop_addr(iterations_per_loop_addr);
  }
}

Status DataDumpImpl::ExecuteLoadDumpInfo(const toolkit::aicpu::dump::OpMappingInfo& op_mapping_info) {
  // 1. 序列化 proto 到 string
  std::string proto_str;
  const size_t proto_size = op_mapping_info.ByteSizeLong();
  const bool ret = op_mapping_info.SerializeToString(&proto_str);
  if ((!ret) || (proto_size == 0U)) {
    GELOGE(PARAM_INVALID, "Serialize proto to std::string fail, proto size %zu", proto_size);
    return PARAM_INVALID;
  }

  // 2. 分配设备内存
  if (dev_mem_load_ != nullptr) {
    GELOGW("dev_mem_load_ has been used, free first");
    GE_FREE_RT_LOG(dev_mem_load_);
  }

  aclError rt_ret = ge::AclrtMalloc(&dev_mem_load_, proto_size, RT_MEMORY_HBM, GE_MODULE_NAME_U16);
  if (rt_ret != ACL_SUCCESS) {
    GELOGE(RT_FAILED, "Call aclrtMalloc failed, size:%zu, ret:%d", proto_size, rt_ret);
    return RT_FAILED;
  }

  // 3. H2D 拷贝
  rt_ret = aclrtMemcpy(dev_mem_load_, proto_size, proto_str.c_str(), proto_size,
                        ACL_MEMCPY_HOST_TO_DEVICE);
  if (rt_ret != ACL_SUCCESS) {
    GELOGE(RT_FAILED, "Call aclrtMemcpy failed, ret:%d", rt_ret);
    GE_FREE_RT_LOG(dev_mem_load_);
    dev_mem_load_ = nullptr;
    return RT_FAILED;
  }

  // 4. 调用 RT 接口下发到 AICPU
  rt_ret = rtDatadumpInfoLoad(dev_mem_load_, static_cast<uint32_t>(proto_size));
  if (rt_ret != RT_ERROR_NONE) {
    GELOGE(RT_FAILED, "rtDatadumpInfoLoad failed, ret:%d", rt_ret);
    GE_FREE_RT_LOG(dev_mem_load_);
    dev_mem_load_ = nullptr;
    return RT_FAILED;
  }

  GELOGI("ExecuteLoadDumpInfo success, proto size is %zu", proto_size);
  return SUCCESS;
}

void DataDumpImpl::Clear() {
  task_list_.clear();
  if (dev_mem_load_ != nullptr) {
    GE_FREE_RT_LOG(dev_mem_load_);
    dev_mem_load_ = nullptr;
  }
}

}  // namespace dump
}  // namespace ge
