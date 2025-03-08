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

#ifndef __AUTOFUSE_OPTIMIZE_H__
#define __AUTOFUSE_OPTIMIZE_H__

#include "ascir.h"
#include "schedule_result.h"
#include "task_generator/schedule_task_generator.h"

namespace optimize {
struct OptimizerOptions {};

class Optimizer {
 public:
  explicit Optimizer(const OptimizerOptions &options);

  int32_t Optimize(const ge::ComputeGraphPtr &fused_graph, ge::AscGraph &hint_graph,
                   std::vector<::ascir::ScheduleResult> &schedule_results);

  int32_t Optimize(ascir::HintGraph &graph, std::vector<::ascir::ScheduleResult> &schedule_results);

  /**
   * 根据HintGraph，推导output的dtype和stride
   * @param [in,out] graph 原始图，推导dtype和stride
   */
  int32_t InferOutput(ascir::HintGraph &graph);

  /**
   * 根据HintGraph，设置ImplGraph中的Api信息
   * @param [in] graph 原始图
   * @param [in,out] optimize_graph 优化后的图，同时也将api信息设置在这个图上
   */
  int32_t GetApiInfo(const ascir::HintGraph &graph, ascir::ImplGraph &optimize_graph);

  /**
   * 自动调度
   * @param [in] graph 原始图
   * @param [in] optimizer_graph 优化后的图
   * @param [out] impl_graphs 输出不同tiling策略切分的图
   */
  int32_t AutoScheduler(const ascir::HintGraph &graph, ascir::ImplGraph &optimizer_graph,
                    std::vector<ascir::ImplGraph> &impl_graphs);

  int32_t SelectLoopAxis(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &impl_graphs);

  /**
   * Buf/Que 分配
   * @param [in] graph 原始图
   * @param [in,out] impl_graphs schduler后的图，同时也将内存分配设置到这些图上
   */
  int32_t BufQueAlloc(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &impl_graphs);
  int32_t BufQueAlloc(const ascir::HintGraph &graph, ascir::ImplGraph &impl_graph);

 private:
  int32_t GraphPass(ascir::ImplGraph &impl_graph) const;
  int32_t AutoScheduler(ascir::HintGraph &hint_graph,
                        ScheduleTask &schedule_task,
                        ::ascir::ScheduleResult &schedule_result);
};
}  // namespace optimize

#endif
