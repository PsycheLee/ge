/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef ASCGEN_DEV_SRC_OPTIMIZE_TASK_GENERATOR_SCHEDULE_TASK_GENERATOR_H_
#define ASCGEN_DEV_SRC_OPTIMIZE_TASK_GENERATOR_SCHEDULE_TASK_GENERATOR_H_

#include "ascir.h"
#include "ascgen_log.h"
#include "schedule_result.h"

namespace optimize {
struct ScheduleTask {
  ::ascir::ImplGraph optimize_graph;
  std::vector<::ascir::ImplGraph> grouped_graphs;
};

class ScheduleTaskGenerator {
 public:
  static int32_t GenerateTasks(::ascir::ImplGraph &optimize_graph, std::vector<ScheduleTask> &tasks);
 private:
  static int32_t GenerateScheduleCases(::ascir::ImplGraph &owner_graph, std::vector<ascir::ImplGraph> &graphs);
};
}  // namespace optimize

#endif // ASCGEN_DEV_SRC_OPTIMIZE_TASK_GENERATOR_SCHEDULE_TASK_GENERATOR_H_
