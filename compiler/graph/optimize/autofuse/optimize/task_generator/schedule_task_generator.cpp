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

#include "task_generator/schedule_task_generator.h"
#include "task_generator/schedule_case_generator.h"
#include "task_generator/schedule_group_partitioner.h"

namespace optimize {
int32_t ScheduleTaskGenerator::GenerateTasks(::ascir::ImplGraph &optimize_graph, std::vector<ScheduleTask> &tasks) {
  std::vector<ascir::ImplGraph> optimize_graphs;
  ASCCOMMON_CHK_STATUS_RET(GenerateScheduleCases(optimize_graph, optimize_graphs),
                           "GenerateScheduleCases failed");
  for (const auto &graph : optimize_graphs) {
    ScheduleTask task{graph, {}};
    ASCCOMMON_CHK_STATUS_RET(ScheduleGroupGraphPartitioner::PartitionByConnectivity(graph, task.grouped_graphs),
                             "Failed to partition graph");
    tasks.emplace_back(std::move(task));
  }
  return ASCCOMMON_SUC;
}

int32_t ScheduleTaskGenerator::GenerateScheduleCases(ascir::ImplGraph &owner_graph,
                                                     std::vector<ascir::ImplGraph> &graphs) {
  // 当前只有这一种场景
  ASCCOMMON_CHK_STATUS_RET(ConcatFusionCaseGenerator().Generate(owner_graph, graphs),
                           "Failed to generate fusion cases for concat");
  if (graphs.empty()) {
    graphs.emplace_back(owner_graph);
  }
  return ASCCOMMON_SUC;
}
}  // namespace