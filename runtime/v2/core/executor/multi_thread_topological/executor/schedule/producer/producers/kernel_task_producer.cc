/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include "kernel_task_producer.h"
#include "common/checker.h"
#include "core/execution_data.h"

namespace gert {
namespace {
void RecoverNodeInDegrees(ExecutionData *execution_data) {
  size_t node_num = execution_data->base_ed.node_num;
  for (size_t index = 0U; index < node_num; ++index) {
    execution_data->node_indegrees[index] = execution_data->node_indegrees_backup[index];
  }
}
}

KernelTaskProducer::KernelTaskProducer(size_t task_capacity) : task_allocator_(task_capacity) {}

ge::Status KernelTaskProducer::Prepare(const void *execution_data) {
  GE_ASSERT_TRUE(execution_data != nullptr);
  execution_data_ = execution_data;
  tags_.Reset(reinterpret_cast<const ExecutionData *>(execution_data_)->base_ed.node_num);
  return ge::SUCCESS;
}

bool KernelTaskProducer::AddKernel(ExecTask &task, Node *node) {
  auto kernel_tag = tags_.GetByNode(node);
  if (kernel_tag == ExecTaskType::NORMAL) {
    task.AddKernel(node);
    return true;
  }
  task.SetType(kernel_tag);
  task.AddKernel(node);
  return true;
}

ge::Status KernelTaskProducer::StartUp() {
  auto execution_data = reinterpret_cast<const ExecutionData *>(execution_data_);
  for (size_t i = 0U; i < execution_data->start_num; ++i) {
    auto exe_task = task_allocator_.New();
    if (exe_task != nullptr) {
      AddKernel(*exe_task, execution_data->start_nodes[i]);
      tasks_.push_back(*exe_task);
    }
  }
  return ge::SUCCESS;
}

void KernelTaskProducer::KernelDone(const Node *node) {
  auto execution_data = reinterpret_cast<const ExecutionData *>(execution_data_);
  Watcher *watchers = execution_data->node_watchers[node->node_id];
  for (size_t i = 0U; i < watchers->watch_num; ++i) {
    NodeIdentity node_id = watchers->node_ids[i];
    if (--execution_data->node_indegrees[node_id] == 0) {
      auto exe_task = task_allocator_.New();
      if (exe_task != nullptr) {
        AddKernel(*exe_task, execution_data->base_ed.nodes[node_id]);
        tasks_.push_back(*exe_task);
        execution_data->node_indegrees[node_id] = execution_data->node_indegrees_backup[node_id];
      }
    }
  }
}

ge::Status KernelTaskProducer::DoRecycleTask(ExecTask &task) {
  auto kernel_ret = task.GetKernelRet();
  if (kernel_ret != ge::GRAPH_SUCCESS) {
    task_allocator_.Free(task);
    auto execution_data = const_cast<ExecutionData *>(
      reinterpret_cast<const ExecutionData *>(execution_data_));
    RecoverNodeInDegrees(execution_data);
    return kernel_ret;
  }
  for (auto &iter : task.GetTaskNodeList()) {
    KernelDone(iter);
  }
  task_allocator_.Free(task);
  return ge::SUCCESS;
}

ge::Status KernelTaskProducer::FreeAllTask(TaskPackage &package) {
  while (auto task = package.pop_front()) {
    if (task) {
      task_allocator_.Free(*task);
    }
  }
  return ge::SUCCESS;
}

void KernelTaskProducer::Dump() const {
  GEEVENT("|-- Producer [type : kernel]");
}
}  // namespace gert
