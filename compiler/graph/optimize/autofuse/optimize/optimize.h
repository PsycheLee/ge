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

#ifndef OPTIMIZE_OPTIMIZE_H_
#define OPTIMIZE_OPTIMIZE_H_

#include "ascir.h"
#include "schedule_result.h"
#include "ascgen_log.h"
#include "task_generator/schedule_task_generator.h"

namespace optimize {
struct OptimizerOptions {};

class Optimizer {
 public:
  explicit Optimizer(const OptimizerOptions &options);

  Status Optimize(const ge::ComputeGraphPtr &fused_graph, ge::AscGraph &hint_graph,
                  std::vector<::ascir::ScheduleResult> &schedule_results);

  Status Optimize(ascir::HintGraph &graph, std::vector<::ascir::ScheduleResult> &schedule_results);

  /**
   * 自动调度
   * @param [in] graph 原始图
   * @param [in] optimizer_graph 优化后的图
   * @param [out] impl_graphs 输出不同tiling策略切分的图
   */
  Status AutoScheduler(const ascir::HintGraph &graph, ascir::ImplGraph &optimizer_graph,
                       std::vector<ascir::ImplGraph> &impl_graphs);

  Status SelectLoopAxis(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &impl_graphs);

  /**
   * Buf/Que 分配
   * @param [in] graph 原始图
   * @param [in,out] impl_graphs schduler后的图，同时也将内存分配设置到这些图上
   */
  Status BufQueAlloc(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &impl_graphs);
  Status BufQueAlloc(const ascir::HintGraph &graph, ascir::ImplGraph &impl_graph);

 private:
  Status GraphPass(ascir::ImplGraph &impl_graph) const;
  Status AutoScheduler(ascir::HintGraph &hint_graph, ScheduleTask &schedule_task,
                       ::ascir::ScheduleResult &schedule_result);
};
}  // namespace optimize

#endif  // OPTIMIZE_OPTIMIZE_H_
