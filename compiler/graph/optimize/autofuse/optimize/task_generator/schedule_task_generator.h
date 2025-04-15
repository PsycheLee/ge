/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef ASCGEN_DEV_SRC_OPTIMIZE_TASK_GENERATOR_SCHEDULE_TASK_GENERATOR_H_
#define ASCGEN_DEV_SRC_OPTIMIZE_TASK_GENERATOR_SCHEDULE_TASK_GENERATOR_H_

#include "ascir.h"
#include "ascgen_log.h"
#include "schedule_result.h"

namespace optimize {
struct ScheduleTask {
  ::ascir::ImplGraph optimize_graph;
  std::vector<::ascir::ImplGraph> grouped_graphs;
  std::string score_func;
};

class ScheduleTaskGenerator {
 public:
  static Status GenerateTasks(::ascir::ImplGraph &optimize_graph, std::vector<ScheduleTask> &tasks);

 private:
  static Status GenerateScheduleCases(::ascir::ImplGraph &owner_graph,
                                      std::vector<ascir::ImplGraph> &graphs,
                                      std::vector<std::string> &score_funcs);
};
}  // namespace optimize

#endif  // ASCGEN_DEV_SRC_OPTIMIZE_TASK_GENERATOR_SCHEDULE_TASK_GENERATOR_H_
