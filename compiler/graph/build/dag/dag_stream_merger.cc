/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/build/dag/dag_stream_merger.h"
#include "graph/build/dag/dag_log.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <queue>
#include <unordered_map>

namespace minidag {

// ===== 基于 PR #2126 cv_stream_merger.cc 的核心算法实现 =====
// 原 PR 文件有 964 行，此处保留核心算法逻辑

DagStreamMerger::DagStreamMerger(const DagMergeOptions& options)
    : options_(options) {}

// 原 PR: Status Solve(...)
bool DagStreamMerger::Merge(const DAGGraph& graph,
                             const std::vector<std::vector<std::shared_ptr<DAGNode>> >& logical_routes,
                             std::vector<int32_t>& logical_to_physical) {
  MINIDAG_LOG_INFO("DagStreamMerger::Merge start: routes=%zu, stream_limit=%d",
                   logical_routes.size(), options_.physical_stream_limit);

  if (logical_routes.empty()) {
    logical_to_physical.clear();
    return true;
  }

  // 1. 构建图结构 - 原 PR: BuildNodeOrder() + BuildEdges() + BuildLevels()
  if (!BuildGraphStructure(graph)) {
    MINIDAG_LOG_WARN("BuildGraphStructure failed");
    return false;
  }

  // 2. 构建逻辑流单元 - 原 PR: BuildUnits()
  if (!BuildUnits(logical_routes)) {
    MINIDAG_LOG_WARN("BuildUnits failed");
    return false;
  }

  if (unit_count_ == 0) {
    logical_to_physical.clear();
    // 清理 topo_nodes_ 以避免持有节点引用
    topo_nodes_.clear();
    return true;
  }

  // 3. 构建单元间依赖图 - 原 PR: BuildUnitDependencyGraph()
  BuildUnitDependencyGraph();

  // 4. 按最早层级组织单元 - 原 PR: BuildUnitsByEarliestLevel()
  BuildUnitsByEarliestLevel();

  // 5. 选择策略执行
  if (options_.strategy == DagMergeStrategy::kStrategy3) {
    SolveStrategy3(logical_to_physical);
  } else {
    SolveStrategy4(logical_to_physical);
  }

  // 清理 topo_nodes_ 以避免持有节点引用导致的析构顺序问题
  topo_nodes_.clear();

  MINIDAG_LOG_INFO("DagStreamMerger::Merge done: streams=%zu", logical_to_physical.size());
  return true;
}

// 原 PR: BuildNodeOrder + BuildEdges + BuildLevels 合并
bool DagStreamMerger::BuildGraphStructure(const DAGGraph& graph) {
  auto all_nodes = graph.GetAllNodes();
  topo_nodes_ = all_nodes;

  // 构建节点索引映射（使用名称作为 key，避免 shared_ptr 作为 map key 的潜在问题）
  std::unordered_map<std::string, int32_t> name_to_index;
  for (size_t i = 0; i < all_nodes.size(); ++i) {
    name_to_index[all_nodes[i]->GetName()] = static_cast<int32_t>(i);
  }

  // 构建前驱/后继关系
  preds_.resize(all_nodes.size());
  succs_.resize(all_nodes.size());

  // 预先缓存所有输入/输出节点，避免多次调用 GetInputNodes/GetOutputNodes
  std::vector<std::vector<int32_t>> input_indices(all_nodes.size());
  std::vector<std::vector<int32_t>> output_indices(all_nodes.size());

  for (size_t i = 0; i < all_nodes.size(); ++i) {
    auto input_nodes = all_nodes[i]->GetInputNodes();
    for (const auto& in_node : input_nodes) {
      input_indices[i].push_back(name_to_index[in_node->GetName()]);
    }
    auto output_nodes = all_nodes[i]->GetOutputNodes();
    for (const auto& out_node : output_nodes) {
      output_indices[i].push_back(name_to_index[out_node->GetName()]);
    }
  }

  // 使用缓存的索引构建 preds/succs
  for (size_t i = 0; i < all_nodes.size(); ++i) {
    preds_[i] = input_indices[i];
    succs_[i] = output_indices[i];
  }

  // 计算层级 - 原 PR: BuildLevels() 使用拓扑排序
  levels_.resize(all_nodes.size(), 0);
  std::vector<int32_t> indegree(all_nodes.size(), 0);
  for (size_t i = 0; i < all_nodes.size(); ++i) {
    indegree[i] = static_cast<int32_t>(preds_[i].size());
  }

  std::queue<int32_t> ready_nodes;
  for (size_t i = 0; i < indegree.size(); ++i) {
    if (indegree[i] == 0) {
      ready_nodes.push(static_cast<int32_t>(i));
    }
  }

  std::vector<int32_t> topo_order;
  while (!ready_nodes.empty()) {
    int32_t node_idx = ready_nodes.front();
    ready_nodes.pop();
    topo_order.push_back(node_idx);

    for (int32_t succ_idx : succs_[node_idx]) {
      indegree[succ_idx]--;
      if (indegree[succ_idx] == 0) {
        ready_nodes.push(succ_idx);
      }
    }
  }

  // 计算层级 = max(所有前驱层级) + 1
  max_level_ = 0;
  for (int32_t node_idx : topo_order) {
    int32_t level = 0;
    for (int32_t pred_idx : preds_[node_idx]) {
      level = std::max(level, levels_[pred_idx] + 1);
    }
    levels_[node_idx] = level;
    max_level_ = std::max(max_level_, level);
  }

  MINIDAG_LOG_INFO("BuildGraphStructure: nodes=%zu, max_level=%d", all_nodes.size(), max_level_);
  return true;
}

// 原 PR: BuildUnits()
bool DagStreamMerger::BuildUnits(const std::vector<std::vector<std::shared_ptr<DAGNode>> >& logical_routes) {
  unit_count_ = static_cast<int32_t>(logical_routes.size());
  units_.resize(unit_count_);

  // 构建节点索引映射（使用名称作为 key）
  std::unordered_map<std::string, int32_t> name_to_index;
  for (size_t i = 0; i < topo_nodes_.size(); ++i) {
    name_to_index[topo_nodes_[i]->GetName()] = static_cast<int32_t>(i);
  }

  for (int32_t i = 0; i < unit_count_; ++i) {
    units_[i].unit_id = i;
    units_[i].size = static_cast<int32_t>(logical_routes[i].size());

    // 计算节点索引和层级范围
    int32_t min_level = INT32_MAX;
    int32_t max_level = 0;
    for (const auto& node : logical_routes[i]) {
      int32_t node_idx = name_to_index[node->GetName()];
      units_[i].node_indices.push_back(node_idx);
      int32_t level = levels_[node_idx];
      min_level = std::min(min_level, level);
      max_level = std::max(max_level, level);
      units_[i].level_hist.push_back(level);
    }
    units_[i].earliest_level = min_level;
    units_[i].latest_level = max_level;
  }

  MINIDAG_LOG_INFO("BuildUnits: unit_count=%d", unit_count_);
  return true;
}

// 原 PR: BuildUnitDependencyGraph()
void DagStreamMerger::BuildUnitDependencyGraph() {
  unit_pred_edges_.resize(unit_count_);
  unit_succ_edges_.resize(unit_count_);

  // 构建节点到单元的映射
  std::map<int32_t, int32_t> node_to_unit;
  for (int32_t u = 0; u < unit_count_; ++u) {
    for (int32_t node_idx : units_[u].node_indices) {
      node_to_unit[node_idx] = u;
    }
  }

  // 统计单元间依赖边
  for (int32_t u = 0; u < unit_count_; ++u) {
    for (int32_t node_idx : units_[u].node_indices) {
      // 前驱边
      for (int32_t pred_idx : preds_[node_idx]) {
        if (node_to_unit.count(pred_idx)) {
          int32_t pred_unit = node_to_unit[pred_idx];
          if (pred_unit != u) {
            unit_pred_edges_[u].push_back({pred_unit, 1});
          }
        }
      }
      // 后继边
      for (int32_t succ_idx : succs_[node_idx]) {
        if (node_to_unit.count(succ_idx)) {
          int32_t succ_unit = node_to_unit[succ_idx];
          if (succ_unit != u) {
            unit_succ_edges_[u].push_back({succ_unit, 1});
          }
        }
      }
    }
  }
}

// 原 PR: BuildUnitsByEarliestLevel()
void DagStreamMerger::BuildUnitsByEarliestLevel() {
  units_by_earliest_level_.resize(max_level_ + 1);
  for (int32_t u = 0; u < unit_count_; ++u) {
    units_by_earliest_level_[units_[u].earliest_level].push_back(u);
  }
}

// ===== Strategy3: 窗口负载均衡 =====
bool DagStreamMerger::SolveStrategy3(std::vector<int32_t>& logical_to_physical) {
  MINIDAG_LOG_INFO("SolveStrategy3 start");

  std::vector<int32_t> assignment(unit_count_, -1);
  std::vector<int32_t> stream_sizes(options_.physical_stream_limit, 0);
  int32_t active_stream_count = 0;

  // 按层级顺序处理
  for (int32_t level = 0; level <= max_level_; ++level) {
    for (int32_t unit_id : units_by_earliest_level_[level]) {
      // 获取候选流列表（轻负载优先）
      std::vector<int32_t> candidates;
      for (int32_t s = 0; s < options_.physical_stream_limit; ++s) {
        candidates.push_back(s);
      }
      // 按负载排序，轻负载优先
      std::sort(candidates.begin(), candidates.end(),
                [&stream_sizes](int32_t a, int32_t b) {
                  return stream_sizes[a] < stream_sizes[b];
                });

      // 只考虑前 candidate_limit 个候选
      int32_t limit = std::min(options_.candidate_limit, static_cast<int32_t>(candidates.size()));

      // 选择最优流
      int32_t best_stream = candidates[0];
      double best_score = std::numeric_limits<double>::max();

      for (int32_t i = 0; i < limit; ++i) {
        int32_t stream = candidates[i];
        DagLiteScore score = EvaluateLiteScore(unit_id, stream, assignment,
                                                stream_sizes, active_stream_count);
        if (score.total < best_score) {
          best_score = score.total;
          best_stream = stream;
        }
      }

      // 应用分配
      assignment[unit_id] = best_stream;
      stream_sizes[best_stream] += units_[unit_id].size;
      if (best_stream >= active_stream_count) {
        active_stream_count = best_stream + 1;
      }
    }
  }

  // 压缩分配结果
  logical_to_physical = CompactAssignment(assignment);
  MINIDAG_LOG_INFO("SolveStrategy3 done: streams=%zu", logical_to_physical.size());
  return true;
}

// 原 PR: EvaluateLiteScore() - Strategy3评分函数
DagLiteScore DagStreamMerger::EvaluateLiteScore(int32_t unit_id, int32_t candidate_stream,
                                                 const std::vector<int32_t>& assignment,
                                                 const std::vector<int32_t>& stream_sizes,
                                                 int32_t active_stream_count) const {
  DagLiteScore score;
  const auto& unit = units_[unit_id];
  const bool opens_new_stream = (candidate_stream >= active_stream_count);

  // 1. 计算跨流事件数
  // 前驱在不同流 → 需要等待事件
  for (const auto& pred_edge : unit_pred_edges_[unit_id]) {
    int32_t neighbor_unit = pred_edge.first;
    if (assignment[neighbor_unit] >= 0 && assignment[neighbor_unit] != candidate_stream) {
      score.event_local += pred_edge.second;
    }
  }
  // 后继在不同流 → 需要通知事件
  for (const auto& succ_edge : unit_succ_edges_[unit_id]) {
    int32_t neighbor_unit = succ_edge.first;
    if (assignment[neighbor_unit] >= 0 && assignment[neighbor_unit] != candidate_stream) {
      score.event_local += succ_edge.second;
    }
  }

  // 2. 计算窗口均衡度（简化：使用负载方差）
  std::vector<int32_t> loads;
  for (int32_t s = 0; s < active_stream_count; ++s) {
    loads.push_back(stream_sizes[s]);
  }
  if (opens_new_stream) {
    loads.push_back(0);
  }
  loads[candidate_stream] += unit.size;

  double mean = 0.0;
  for (int32_t load : loads) {
    mean += load;
  }
  mean /= static_cast<double>(loads.size());

  double variance = 0.0;
  for (int32_t load : loads) {
    variance += std::pow(load - mean, 2);
  }
  variance /= static_cast<double>(loads.size());

  score.window_balance = variance;
  score.total_load = stream_sizes[candidate_stream] + unit.size;

  // 3. 计算总分 - 原 PR 公式
  score.total = options_.event_local_weight * score.event_local
              + options_.window_balance_weight * score.window_balance
              + options_.total_load_weight * score.total_load
              + options_.new_flow_penalty_weight * (opens_new_stream ? 1.0 : 0.0);

  score.candidate_stream = candidate_stream;
  return score;
}

// ===== Strategy4: 主流优先 + 并行冲突最小化 =====
bool DagStreamMerger::SolveStrategy4(std::vector<int32_t>& logical_to_physical) {
  MINIDAG_LOG_INFO("SolveStrategy4 start: main_stream=%d", options_.main_stream);

  std::vector<int32_t> assignment(unit_count_, -1);
  std::vector<bool> stream_used(options_.physical_stream_limit, false);

  // 按层级顺序处理
  for (int32_t level = 0; level <= max_level_; ++level) {
    for (int32_t unit_id : units_by_earliest_level_[level]) {
      // 选择最优流（优先主流）
      int32_t best_stream = options_.main_stream;
      double best_score = std::numeric_limits<double>::max();

      for (int32_t s = 0; s < options_.physical_stream_limit; ++s) {
        DagConcurrentScore score = EvaluateConcurrentScore(unit_id, s, assignment);
        if (score.total < best_score) {
          best_score = score.total;
          best_stream = s;
        }
      }

      assignment[unit_id] = best_stream;
      stream_used[best_stream] = true;
    }
  }

  logical_to_physical = CompactAssignment(assignment);
  MINIDAG_LOG_INFO("SolveStrategy4 done");
  return true;
}

// 原 PR: EvaluateConcurrentScore() - Strategy4评分函数
DagConcurrentScore DagStreamMerger::EvaluateConcurrentScore(int32_t unit_id, int32_t candidate_stream,
                                                             const std::vector<int32_t>& assignment) const {
  DagConcurrentScore score;

  // 1. 计算跨流事件数
  for (const auto& pred_edge : unit_pred_edges_[unit_id]) {
    if (assignment[pred_edge.first] >= 0 && assignment[pred_edge.first] != candidate_stream) {
      score.event_local += pred_edge.second;
    }
  }
  for (const auto& succ_edge : unit_succ_edges_[unit_id]) {
    if (assignment[succ_edge.first] >= 0 && assignment[succ_edge.first] != candidate_stream) {
      score.event_local += succ_edge.second;
    }
  }

  // 2. 计算并行冲突（简化：检查同层级节点是否在同流）
  score.parallel_conflict = 0;
  for (int32_t other_u = 0; other_u < unit_count_; ++other_u) {
    if (assignment[other_u] == candidate_stream && other_u != unit_id) {
      // 检查层级重叠
      for (int32_t level : units_[unit_id].level_hist) {
        for (int32_t other_level : units_[other_u].level_hist) {
          if (level == other_level) {
            score.parallel_conflict++;
          }
        }
      }
    }
  }

  // 3. 主流奖励
  if (candidate_stream == options_.main_stream) {
    score.main_stream_bonus = 1;
  }

  // 4. 新流惩罚
  bool stream_used = false;
  for (int32_t a : assignment) {
    if (a == candidate_stream) {
      stream_used = true;
      break;
    }
  }
  if (!stream_used) {
    score.new_flow_penalty = 1;
  }

  // 5. 计算总分 - 原 PR 公式
  score.total = options_.event_local_weight * score.event_local
              + options_.parallel_conflict_weight * score.parallel_conflict
              + options_.new_flow_penalty_weight * score.new_flow_penalty
              - options_.main_stream_bonus_weight * score.main_stream_bonus;

  return score;
}

// 辅助方法：压缩分配结果（连续化）
std::vector<int32_t> DagStreamMerger::CompactAssignment(const std::vector<int32_t>& assignment) const {
  std::map<int32_t, int32_t> old_to_new;
  int32_t next_new = 0;
  for (int32_t a : assignment) {
    if (a >= 0 && old_to_new.count(a) == 0) {
      old_to_new[a] = next_new++;
    }
  }

  std::vector<int32_t> result;
  for (int32_t a : assignment) {
    if (a >= 0) {
      result.push_back(old_to_new[a]);
    } else {
      result.push_back(-1);
    }
  }
  return result;
}

}  // namespace minidag