/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_GRAPH_BUILD_DAG_DAG_STREAM_MERGER_H_
#define GE_GRAPH_BUILD_DAG_DAG_STREAM_MERGER_H_

#include <cstdint>
#include <vector>
#include <memory>
#include <queue>
#include <unordered_map>

#include "graph/build/dag/dag_graph.h"

namespace minidag {

/**
 * @brief 基于 PR #2126 cv_stream_merger.h 的流合并算法
 *
 * 将 HopcroftKarp 输出的逻辑流（路径）合并到有限的物理流，
 * 实现负载均衡和并行优化。
 *
 * 原文件：compiler/graph/build/stream/cv_stream_merger.h (+56行)
 *         compiler/graph/build/stream/cv_stream_merger.cc (+964行)
 */

// 原 PR: enum class CvStreamMergeStrategy
enum class DagMergeStrategy {
  kStrategy3 = 3,  // 窗口负载均衡（贪心 + 窗口内负载方差最小化）
  kStrategy4 = 4   // 主流优先 + 并行冲突最小化
};

// 原 PR: struct CvStreamMergeOptions
struct DagMergeOptions {
  // 核心参数（保持原 PR 默认值）
  DagMergeStrategy strategy = DagMergeStrategy::kStrategy3;
  int32_t physical_stream_limit = 8;   // 物理流上限
  int32_t window_width = 6;            // 负载均衡窗口宽度

  // 候选筛选参数
  int32_t candidate_limit = 6;         // 每次考虑的候选流数
  int32_t low_conflict_limit = 3;      // 低冲突流候选数 (Strategy4)
  int32_t light_stream_limit = 3;      // 轻负载流候选数 (Strategy3)

  // 修复参数
  int32_t repair_moves = 0;            // 局部修复次数

  // 评分权重（保持原 PR 默认值）
  double event_local_weight = 3.0;     // 跨流事件权重
  double window_balance_weight = 4.0;  // 窗口均衡权重
  double total_load_weight = 1.0;      // 总负载权重
  double parallel_conflict_weight = 4.0; // 并行冲突权重
  double new_flow_penalty_weight = 2.0;  // 新流惩罚权重
  double main_stream_bonus_weight = 4.0; // 主流奖励权重

  int32_t main_stream = 0;             // 主流ID (Strategy4)
};

// 原 PR: struct CvLiteScore (Strategy3评分)
struct DagLiteScore {
  double total = 0.0;
  int32_t event_local = 0;        // 跨流事件数
  double window_balance = 0.0;    // 窗口均衡度
  int32_t total_load = 0;         // 总负载
  int32_t candidate_stream = 0;   // 候选流ID
};

// 原 PR: struct CvConcurrentScore (Strategy4评分)
struct DagConcurrentScore {
  double total = 0.0;
  int32_t event_local = 0;        // 跨流事件数
  int32_t parallel_conflict = 0;  // 并行冲突数
  int32_t new_flow_penalty = 0;   // 新流惩罚
  int32_t main_stream_bonus = 0;  // 主流奖励
};

// 原 PR: struct CvUnitProfile (逻辑流单元描述)
struct DagUnitProfile {
  int32_t unit_id = -1;           // 单元ID
  std::vector<int32_t> node_indices; // 包含的节点索引
  int32_t size = 0;               // 节点数量
  int32_t earliest_level = 0;     // 最早出现层级
  int32_t latest_level = 0;       // 最晚出现层级
  int32_t peak_level_load = 0;    // 单层级最大节点数
  std::vector<int32_t> level_hist; // 各层级节点数分布
  int32_t interaction = 0;        // 与其他单元的交互次数
};

/**
 * @class DagStreamMerger
 * @brief 流合并器 - 将逻辑流合并到物理流
 *
 * 原 PR 类名：CvStreamMerger
 * 核心算法：Strategy3（窗口负载均衡）和 Strategy4（主流优先）
 */
class DagStreamMerger {
 public:
  explicit DagStreamMerger(const DagMergeOptions& options = DagMergeOptions());

  /**
   * @brief 合并逻辑流到物理流
   * @param graph DAG 图
   * @param logical_routes 逻辑流路径
   * @param logical_to_physical 输出映射（逻辑流索引 -> 物理流ID）
   * @return 是否成功
   *
   * 原 PR: Status Merge(ComputeGraphPtr, vector<vector<NodePtr>>, vector<int32_t>&)
   */
  bool Merge(const DAGGraph& graph,
             const std::vector<std::vector<std::shared_ptr<DAGNode>> >& logical_routes,
             std::vector<int32_t>& logical_to_physical);

 private:
  DagMergeOptions options_;

  // ===== 原 PR 内部数据结构 =====
  // 注意：不再存储 topo_nodes_ (shared_ptr vector)，改用 name_to_index_map 避免内存问题
  std::unordered_map<std::string, int32_t> name_to_index_map_;
  std::vector<std::vector<int32_t>> preds_;     // 前驱索引
  std::vector<std::vector<int32_t>> succs_;     // 后继索引
  std::vector<int32_t> levels_;                 // 层级
  int32_t max_level_ = 0;

  int32_t unit_count_ = 0;
  std::vector<DagUnitProfile> units_;
  std::vector<std::vector<std::pair<int32_t, int32_t>>> unit_pred_edges_;
  std::vector<std::vector<std::pair<int32_t, int32_t>>> unit_succ_edges_;
  std::vector<std::vector<int32_t>> units_by_earliest_level_;

  // ===== 原 PR 内部方法 =====
  bool BuildGraphStructure(const DAGGraph& graph);
  bool BuildUnits(const std::vector<std::vector<std::shared_ptr<DAGNode>> >& logical_routes);
  void BuildUnitDependencyGraph();
  void BuildUnitsByEarliestLevel();

  // Strategy3
  bool SolveStrategy3(std::vector<int32_t>& logical_to_physical);
  DagLiteScore EvaluateLiteScore(int32_t unit_id, int32_t candidate_stream,
                                  const std::vector<int32_t>& assignment,
                                  const std::vector<int32_t>& stream_sizes,
                                  int32_t active_stream_count) const;

  // Strategy4
  bool SolveStrategy4(std::vector<int32_t>& logical_to_physical);
  DagConcurrentScore EvaluateConcurrentScore(int32_t unit_id, int32_t candidate_stream,
                                               const std::vector<int32_t>& assignment) const;

  // 辅助方法
  std::vector<int32_t> CompactAssignment(const std::vector<int32_t>& assignment) const;
};

}  // namespace minidag

#endif  // GE_GRAPH_BUILD_DAG_DAG_STREAM_MERGER_H_