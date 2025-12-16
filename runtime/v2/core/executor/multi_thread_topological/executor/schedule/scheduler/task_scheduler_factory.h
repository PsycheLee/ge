/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_TASK_SCHEDULE_FACTORY_H
#define AIR_CXX_RUNTIME_V2_TASK_SCHEDULE_FACTORY_H

#include "core/executor/multi_thread_topological/executor/schedule/config/task_scheduler_config.h"
#include "task_scheduler.h"

namespace gert {
class TaskSchedulerFactory {
 public:
  static TaskSchedulerFactory &GetInstance() {
    static TaskSchedulerFactory instance;
    return instance;
  }

  TaskSchedulerFactory(const TaskSchedulerFactory &) = delete;
  TaskSchedulerFactory &operator=(const TaskSchedulerFactory &) = delete;

  TaskScheduler *Create(const TaskSchedulerConfig &cfg);

 private:
  TaskSchedulerFactory() noexcept = default;
};
}  // namespace gert

#endif // AIR_CXX_RUNTIME_V2_TASK_SCHEDULE_FACTORY_H