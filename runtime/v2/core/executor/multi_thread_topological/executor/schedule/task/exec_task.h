/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_EXEC_TASK_H
#define AIR_CXX_RUNTIME_V2_EXEC_TASK_H

#include <vector>
#include <limits>
#include "exec_task_type.h"
#include "ge/ge_api_types.h"
#include "runtime/subscriber/executor_subscriber_c.h"
#include "kernel/memory/util/link_node.h"
#include "core/execution_data.h"
#include "ge/ge_api_types.h"

namespace gert {
class ExecTask : public LinkNode<ExecTask> {
 public:
  ExecTask() = default;

  explicit ExecTask(ExecTaskType type) : type_(type) {
    task_node_list_.reserve(10U);
  }

  ExecTask(size_t task_id, ExecTaskType type, Node *kernel);
  uint32_t GetTaskId() const {
    return task_id_;
  }
  void AddKernel(Node *kernel);
  const std::vector<Node *> &GetTaskNodeList() const {
    return task_node_list_;
  }
  ExecTaskType GetType() const {
    return type_;
  }
  void SetType(ExecTaskType type) {
    this->type_ = type;
  }
  void Dump() const;

  bool GetIsExecuted() const;

  ge::Status Execute();
  ge::Status Execute(int sub_graph_type, ExecutorSubscriber *es);
  ~ExecTask();

 private:
  size_t task_id_{0U};
  ExecTaskType type_{ExecTaskType::NORMAL};
  bool is_success_execute_{false};
  std::vector<Node *> task_node_list_;
};
}  // namespace gert

#endif // AIR_CXX_RUNTIME_V2_EXEC_TASK_H
