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
enum class GraphType {
  kAscGraph = 0,
  kFusedAscBackend,
  kFusedAscGraph,
  kInvalidGraph,
};
struct OptimizerOptions {
  GraphType graph_type = GraphType::kAscGraph;
};

class Optimizer {
 public:
  explicit Optimizer(const OptimizerOptions &options);

  /***
   *对fused_graph做前处理、auto schedule、内存分配
   */
  Status Optimize(const ge::ComputeGraphPtr &fused_graph, ascir::FusedScheduledResult &fused_scheduled_result);
  /***
   *对hint_graph做前处理、auto schedule、内存分配
   */
  Status Optimize(ge::AscGraph &hint_graph, ascir::FusedScheduledResult &fused_scheduled_result);

  /***
   *废弃接口，待各组件代码合入后删除
   */
  Status Optimize(const ge::ComputeGraphPtr &fused_graph,
                  std::vector<::ascir::ScheduleResult> &fused_scheduled_results);
  /***
   *废弃接口，待各组件代码合入后删除
   */
  Status Optimize(ge::AscGraph &hint_graph, std::vector<::ascir::ScheduleResult> &schedule_results);

  /***
   *废弃接口，待各组件代码合入后删除
   */
  ATTRIBUTED_DEPRECATED(Status Optimize(const ge::ComputeGraphPtr &fused_graph, ge::AscGraph &hint_graph,
                                        std::vector<::ascir::ScheduleResult> &fused_schedule_results))
  Status Optimize(const ge::ComputeGraphPtr &fused_graph, ge::AscGraph &hint_graph,
                  std::vector<::ascir::ScheduleResult> &schedule_results);

  void SetOptimizerOptions(const OptimizerOptions &options) {
    options_ = options;
  };

 private:
  /**
   * 对单张图做优化以及schedule
   * @param hint_graph ascgraph
   * @param scheduled_results 单张ascgraph的schedule返回值
   * @return
   */
  Status OptimizeForHintGraph(ge::AscGraph &hint_graph, std::vector<ascir::ScheduledResult> &scheduled_results) const;
  /**
   * 对单张图做优化以及schedule
   * @param fused_graph 带ascgraph或者ascbackend节点的计算图
   * @param fused_scheduled_result fusedgraph的schedule返回值
   * @return
   */
  Status OptimizeFusedAscBackend(const ge::ComputeGraphPtr &fused_graph,
                                 ascir::FusedScheduledResult &fused_scheduled_result);

  Status SelectLoopAxis(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &impl_graphs) const;

  /**
   * Buf/Que 分配
   * @param [in] graph 原始图
   * @param [in,out] impl_graphs schedule后的图，同时也将内存分配设置到这些图上
   */
  Status BufQueAlloc(const ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &impl_graphs) const;
  Status BufQueAlloc(const ascir::HintGraph &graph, ascir::ImplGraph &impl_graph) const;

  Status GraphPass(ascir::ImplGraph &impl_graph) const;
  Status MergeContinuousAxis(ascir::ImplGraph &impl_graph) const;
  // 一些算子再内存是连续的，但是合轴时需要当成非连续去处理
  static Status GetNonContinuousAxisPairBySpecialRule(ascir::ImplGraph &impl_graph,
                                                      std::set<std::pair<int64_t, int64_t>> &non_continuous_pair);
  Status AutoScheduler(ascir::HintGraph &hint_graph, ScheduleTask &schedule_task,
                       ::ascir::ScheduledResult &schedule_result) const;
  OptimizerOptions options_;
};
}  // namespace optimize

#endif  // OPTIMIZE_OPTIMIZE_H_
