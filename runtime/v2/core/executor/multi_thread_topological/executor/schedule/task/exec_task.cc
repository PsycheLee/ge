/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "exec_task.h"
#include "core/execution_data.h"
#include "exe_graph/runtime/extended_kernel_context.h"
#include "common/checker.h"
#include "core/executor_error_code.h"

namespace gert {
ExecTask::ExecTask(size_t task_id, ExecTaskType type, Node *kernel) : task_id_(task_id), type_(type) {
  task_node_list_.reserve(10U);
  task_node_list_.emplace_back(kernel);
}

void ExecTask::Dump() const {
  size_t schedule_count = 0U;
  auto first_node = task_node_list_.front();
  auto extend = reinterpret_cast<const ExtendedKernelContext *>(&first_node->context);
  GELOGI("task_id: %ld  op node name: %s, type: %s\n", task_id_, extend->GetNodeName(), ExecTaskType_ToString(type_));
  for (auto &node : task_node_list_) {
    schedule_count++;
    auto kernel_context = reinterpret_cast<const ExtendedKernelContext *>(&node->context);
    GELOGI("kernel name: %s [%ld] ", kernel_context->GetKernelType(), node->node_id);
  }
}

ge::graphStatus ExecTask::GetKernelRet() const {
  return kernel_ret_;
}

ge::Status ExecTask::Execute() {
  for (auto &node : task_node_list_) {
    kernel_ret_ = node->func(&node->context);
    if ((kernel_ret_ != kStatusSuccess) && (kernel_ret_ != ge::END_OF_SEQUENCE)) {
      GELOGE(ge::FAILED, "kernel exec failed, kernel name: %s, kernel type: %s",
             reinterpret_cast<const ExtendedKernelContext *>(&node->context)->GetKernelName(),
             reinterpret_cast<const ExtendedKernelContext *>(&node->context)->GetKernelType());
      return ge::FAILED;
    }
  }
  return ge::SUCCESS;
}

ge::Status ExecTask::Execute(int sub_graph_type, ExecutorSubscriber *es) {
  for (auto &node : task_node_list_) {
    es->callback(sub_graph_type, es->arg, kExecuteStart, node, kStatusSuccess);
    kernel_ret_ = node->func(&node->context);
    es->callback(sub_graph_type, es->arg, kExecuteEnd, node, kernel_ret_);
    if ((kernel_ret_ != kStatusSuccess) && (kernel_ret_ != ge::END_OF_SEQUENCE)) {
      GELOGE(ge::FAILED, "kernel exec failed, kernel name: %s, kernel type: %s",
             reinterpret_cast<const ExtendedKernelContext *>(&node->context)->GetKernelName(),
             reinterpret_cast<const ExtendedKernelContext *>(&node->context)->GetKernelType());
      return ge::FAILED;
    }
  }
  return ge::SUCCESS;
}

void ExecTask::AddKernel(Node *kernel) {
  task_node_list_.emplace_back(kernel);
}

ExecTask::~ExecTask() {}

const char *ExecTaskType_ToString(ExecTaskType type) {
  switch (type) {
    case ExecTaskType::NORMAL:
      return "normal";
    case ExecTaskType::MEMORY:
      return "memory";
    default:
      break;
  }
  return "unknown";
}
}  // namespace gert
