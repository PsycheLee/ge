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

#ifndef ASCGEN_DEV_OPTIMIZE_TASK_GENERATOR_CUBE_SCHEDULE_CASE_GENERATOR_H_
#define ASCGEN_DEV_OPTIMIZE_TASK_GENERATOR_CUBE_SCHEDULE_CASE_GENERATOR_H_

#include "ascir_ops.h"
#include "ascir/meta/ascir.h"
#include "common/ascgen_log.h"
#include "optimize/task_generator/schedule_case_generator.h"

namespace optimize {
class CubeFusionCaseGenerator : public FusionCaseGenerator {
 public:
  Status GeneratorTask(ascir::HintGraph &optimize_graph, std::vector<ScheduleTask> &tasks,
                       const OptimizerOptions &options) override;
  Status Generate(ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &graphs,
                  std::vector<std::string> &score_functions) override;

 private:
  Status GenerateGeneralCase(ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &graphs);
  static Status GeneratorUbTask(const std::vector<::ascir::ImplGraph> &grouped_graphs, ScheduleTask &ub_task,
                                std::vector<ScheduleTask> &tasks);
  static Status GenNddmaNode(const ge::AscNodePtr &node_load, const ge::AscNodePtr &node_brc, ge::AscGraph &new_case);
  static Status SwapCastBrcAndGenNddma(const ge::AscNodePtr &node_cast, const ge::AscNodePtr &node_load, ge::AscGraph &new_case);
  std::vector<ge::AscNodePtr> node_order_{};
  bool partition_ = false;
};
}  // namespace optimize

#endif  // ASCGEN_DEV_OPTIMIZE_TASK_GENERATOR_CUBE_SCHEDULE_CASE_GENERATOR_H_
