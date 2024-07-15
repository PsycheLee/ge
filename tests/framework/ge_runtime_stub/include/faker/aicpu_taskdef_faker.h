/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef INC_AICPU_TASKSDF_FAKER_H
#define INC_AICPU_TASKSDF_FAKER_H

#include "task_def_faker.h"
namespace gert {

void SetTfKernelDef(domi::KernelExDef *kernel_ex_def);
void SetCCKernelDef(domi::KernelDef *kernel_def, bool is_memcpy_task = false);

struct AiCpuTfTaskDefFaker : public TaskDefFaker {
 public:
  AiCpuTfTaskDefFaker &SetNeedMemcpy(bool need_memcpy);

 private:
  vector<domi::TaskDef> CreateTaskDef(uint64_t op_index = 0) override;
  std::unique_ptr<TaskDefFaker> Clone() const override;

  bool need_memcpy_;
};

struct AiCpuCCTaskDefFaker : public TaskDefFaker {
 public:
  AiCpuCCTaskDefFaker &SetNeedMemcpy(bool need_memcpy);

 private:
  vector<domi::TaskDef> CreateTaskDef(uint64_t op_index = 0) override;
  std::unique_ptr<TaskDefFaker> Clone() const override;

  bool need_memcpy_;
};
}  // namespace gert

#endif
