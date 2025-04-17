/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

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
                       std::vector<ascir::ImplGraph> &impl_graphs) const;

  Status SelectLoopAxis(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &impl_graphs) const;

  /**
   * Buf/Que 分配
   * @param [in] graph 原始图
   * @param [in,out] impl_graphs schduler后的图，同时也将内存分配设置到这些图上
   */
  Status BufQueAlloc(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &impl_graphs) const;
  Status BufQueAlloc(const ascir::HintGraph &graph, ascir::ImplGraph &impl_graph) const;

 private:
  Status GraphPass(ascir::ImplGraph &impl_graph) const;
  Status MergeContinuousAxis(ascir::ImplGraph &impl_graph) const;
  // 一些算子再内存是连续的，但是合轴时需要当成非连续去处理
  static Status GetNonContinuousAxisPairBySpecialRule(ascir::ImplGraph &impl_graph,
                                                      std::set<std::pair<int64_t, int64_t>> &non_continuous_pair);
  Status AutoScheduler(ascir::HintGraph &hint_graph, ScheduleTask &schedule_task,
                       ::ascir::ScheduleResult &schedule_result) const;
  Status ChangeZeroStrideAxesContinuous(ge::AscGraph &impl_graph) const;
};
}  // namespace optimize

#endif  // OPTIMIZE_OPTIMIZE_H_
