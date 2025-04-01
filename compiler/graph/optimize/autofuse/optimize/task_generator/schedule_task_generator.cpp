/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "task_generator/schedule_task_generator.h"
#include "task_generator/schedule_case_generator.h"
#include "task_generator/schedule_group_partitioner.h"

namespace optimize {
Status ScheduleTaskGenerator::GenerateTasks(::ascir::ImplGraph &optimize_graph, std::vector<ScheduleTask> &tasks) {
  std::vector<ascir::ImplGraph> optimize_graphs;
  GE_CHK_STATUS_RET(GenerateScheduleCases(optimize_graph, optimize_graphs), "GenerateScheduleCases failed");
  for (const auto &graph : optimize_graphs) {
    ScheduleTask task{graph, {}};
    GE_CHK_STATUS_RET(ScheduleGroupGraphPartitioner::PartitionByConnectivity(graph, task.grouped_graphs),
                      "Failed to partition graph");
    tasks.emplace_back(std::move(task));
  }
  return ge::SUCCESS;
}

Status ScheduleTaskGenerator::GenerateScheduleCases(ascir::ImplGraph &owner_graph,
                                                    std::vector<ascir::ImplGraph> &graphs) {
  // 当前只有这一种场景
  GE_CHK_STATUS_RET(ConcatFusionCaseGenerator().Generate(owner_graph, graphs),
                    "Failed to generate fusion cases for concat");
  if (graphs.empty()) {
    graphs.emplace_back(owner_graph);
  }
  return ge::SUCCESS;
}
}  // namespace optimize