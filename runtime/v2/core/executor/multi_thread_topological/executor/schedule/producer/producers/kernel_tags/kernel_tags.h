/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#ifndef AIR_CXX_RUNTIME_V2_KERNEL_TAGS_H
#define AIR_CXX_RUNTIME_V2_KERNEL_TAGS_H

#include <vector>
#include "core/executor/multi_thread_topological/executor/schedule/task/exec_task_type.h"
#include "core/execution_data.h"

namespace gert {
struct KernelTags {
  void Reset(size_t node_num);
  ExecTaskType GetByNode(Node *kernel) {
    if (nodeTags_[kernel->node_id] != ExecTaskType::MAX) {
      return nodeTags_[kernel->node_id];
    }
    return UpdateTag(kernel);
  }

 private:
  ExecTaskType UpdateTag(const Node *kernel);

 private:
  std::vector<ExecTaskType> nodeTags_;
};
}  // namespace gert

#endif // AIR_CXX_RUNTIME_V2_KERNEL_TAGS_H
