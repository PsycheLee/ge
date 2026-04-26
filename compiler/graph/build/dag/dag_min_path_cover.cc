/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/build/dag/dag_min_path_cover.h"
#include "graph/build/dag/dag_hopcroft_karp.h"
#include "graph/build/dag/dag_log.h"
#include <unordered_map>
#include <algorithm>

namespace minidag {

// ===== 基于 PR #2126 DevideOpToDifferentStreamPass::Run 的核心流程 =====

void BalancedMinPathCover(DAGGraph& graph, StreamAllocConfig& config) {
  MINIDAG_LOG_INFO("BalancedMinPathCover start: graph=%s", graph.GetName().c_str());

  // ===== 原 PR 步骤 1: 获取节点列表 =====
  auto all_nodes = graph.GetAllNodes();
  if (all_nodes.empty()) {
    config.required_streams = 0;
    MINIDAG_LOG_INFO("BalancedMinPathCover done: empty graph");
    return;
  }

  // ===== 原 PR 步骤 1: 节点编号映射 =====
  // 使用 weak_ptr 避免增加引用计数，防止析构顺序问题
  std::unordered_map<std::string, int32_t> name_to_id;
  std::unordered_map<int32_t, std::weak_ptr<DAGNode>> id_to_node_weak;
  int32_t id = 1;
  for (const auto& node : all_nodes) {
    name_to_id[node->GetName()] = id;
    id_to_node_weak[id] = node;  // 存储 weak_ptr，不增加 ref count
    ++id;
  }

  // ===== 原 PR 步骤 2: 构建二分图并添加边 =====
  // 原 PR: int32_t node_num = (int32_t)graph->GetDirectNodesSize();
  int32_t node_num = static_cast<int32_t>(all_nodes.size());
  // 原 PR: Hopcroft_Karp hk(node_num);
  HopcroftKarp hk(node_num);

  // 原 PR: for (auto src_node : graph->GetDirectNode())
  for (const auto& node : all_nodes) {
    int32_t u = name_to_id[node->GetName()];
    // 原 PR: for (auto dst_node : src_node->GetOutNodes())
    for (const auto& out_node : node->GetOutputNodes()) {
      int32_t v = name_to_id[out_node->GetName()];
      // 原 PR: hk.add_edge(u, v + node_num, 1);
      hk.AddEdge(u, v);
    }
  }

  // ===== 原 PR 步骤 3: 求解最小流数 =====
  // 原 PR: int32_t flow_num = hk.min_stream();
  int32_t flow_num = hk.MinPathCover();
  // 原 PR: auto streams = hk.get_route();
  const auto& routes = hk.GetRoutes();
  MINIDAG_LOG_INFO("HopcroftKarp: flow_num=%d, routes=%zu", flow_num, routes.size());

  // ===== 原 PR 步骤 4: 转换为NodePtr路径 =====
  // 原 PR: std::vector<std::vector<NodePtr>> routes;
  std::vector<std::vector<std::shared_ptr<DAGNode>> > node_routes;
  for (const auto& route : routes) {
    node_routes.push_back({});
    for (int32_t node_id : route) {
      auto node = id_to_node_weak[node_id].lock();
      if (node) {
        node_routes.back().push_back(node);
      }
    }
  }

  // ===== 原 PR 步骤 5: 合并到物理流 =====
  // 原 PR: CvStreamMergeOptions merge_options;
  DagMergeOptions options;
  // 原 PR: merge_options.strategy = CvStreamMergeStrategy::kStrategy3;
  options.strategy = DagMergeStrategy::kStrategy3;

  // 原 PR: 从环境变量获取物理流上限（适配为使用 config.max_stream_id）
  if (config.max_stream_id >= 0) {
    options.physical_stream_limit = config.max_stream_id + 1;
  } else {
    options.physical_stream_limit = 8;  // 原 PR 默认值
  }

  // 原 PR: CvStreamMerger stream_merger(merge_options);
  DagStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  // 原 PR: stream_merger.Merge(graph, routes, logical_to_physical_stream)
  merger.Merge(graph, node_routes, logical_to_physical);

  // ===== 原 PR 步骤 6: 设置节点的物理流ID =====
  // 原 PR: const int64_t base_stream_id = context.next_stream;
  // 适配: minidag 不需要 base_stream_id，直接使用 physical_stream_idx
  int32_t max_physical = 0;
  for (size_t logical_stream_idx = 0; logical_stream_idx < node_routes.size(); ++logical_stream_idx) {
    const int32_t physical_stream_idx = logical_to_physical[logical_stream_idx];
    // 原 PR: const int64_t new_stream_id = base_stream_id + physical_stream_idx;
    int64_t new_stream_id = physical_stream_idx;
    for (const auto& node : node_routes[logical_stream_idx]) {
      // 原 PR: node->GetOpDesc()->SetStreamId(new_stream_id);
      node->SetStreamId(new_stream_id);
    }
    max_physical = std::max(max_physical, physical_stream_idx);
  }

  // 清理容器以释放节点引用，避免析构顺序问题
  node_routes.clear();
  id_to_node_weak.clear();
  all_nodes.clear();  // 显式清理，确保引用在函数返回前释放

  // ===== 原 PR 步骤 7: 更新上下文 =====
  // 原 PR: context.next_stream = base_stream_id + used_physical_stream_num;
  // 适配: 更新 config.required_streams
  config.required_streams = max_physical + 1;
  MINIDAG_LOG_INFO("BalancedMinPathCover done: required_streams=%ld", config.required_streams);
}

void MainStreamPriorityMinPathCover(DAGGraph& graph, StreamAllocConfig& config) {
  MINIDAG_LOG_INFO("MainStreamPriorityMinPathCover start: graph=%s", graph.GetName().c_str());

  auto all_nodes = graph.GetAllNodes();
  if (all_nodes.empty()) {
    config.required_streams = 0;
    return;
  }

  // 使用 weak_ptr 避免增加引用计数
  std::unordered_map<std::string, int32_t> name_to_id;
  std::unordered_map<int32_t, std::weak_ptr<DAGNode>> id_to_node_weak;
  int32_t id = 1;
  for (const auto& node : all_nodes) {
    name_to_id[node->GetName()] = id;
    id_to_node_weak[id] = node;
    ++id;
  }

  // HopcroftKarp 求解最小路径覆盖
  int32_t node_num = static_cast<int32_t>(all_nodes.size());
  HopcroftKarp hk(node_num);
  for (const auto& node : all_nodes) {
    int32_t u = name_to_id[node->GetName()];
    for (const auto& out_node : node->GetOutputNodes()) {
      hk.AddEdge(u, name_to_id[out_node->GetName()]);
    }
  }
  hk.MinPathCover();
  const auto& routes = hk.GetRoutes();

  // 转换为节点路径
  std::vector<std::vector<std::shared_ptr<DAGNode>> > node_routes;
  for (const auto& route : routes) {
    node_routes.push_back({});
    for (int32_t node_id : route) {
      auto node = id_to_node_weak[node_id].lock();
      if (node) {
        node_routes.back().push_back(node);
      }
    }
  }

  // Strategy4 合并（原 PR 环境：从环境变量获取流数，有主流）
  DagMergeOptions options;
  options.strategy = DagMergeStrategy::kStrategy4;
  options.physical_stream_limit = (config.max_stream_id < 0) ? 8 : (config.max_stream_id + 1);
  options.main_stream = 0;

  DagStreamMerger merger(options);
  std::vector<int32_t> logical_to_physical;
  merger.Merge(graph, node_routes, logical_to_physical);

  int32_t max_physical = 0;
  for (size_t i = 0; i < node_routes.size(); ++i) {
    int32_t physical_id = logical_to_physical[i];
    for (const auto& node : node_routes[i]) {
      node->SetStreamId(physical_id);
    }
    max_physical = std::max(max_physical, physical_id);
  }

  // 清理容器以释放节点引用，避免析构顺序问题
  node_routes.clear();
  id_to_node_weak.clear();

  config.required_streams = max_physical + 1;
  MINIDAG_LOG_INFO("MainStreamPriorityMinPathCover done: required_streams=%ld", config.required_streams);
}

void ConfigurableMinPathCover(DAGGraph& graph, MinPathCoverConfig& config) {
  MINIDAG_LOG_INFO("ConfigurableMinPathCover start: graph=%s", graph.GetName().c_str());

  auto all_nodes = graph.GetAllNodes();
  if (all_nodes.empty()) {
    config.required_streams = 0;
    return;
  }

  // 使用 weak_ptr 避免增加引用计数
  std::unordered_map<std::string, int32_t> name_to_id;
  std::unordered_map<int32_t, std::weak_ptr<DAGNode>> id_to_node_weak;
  int32_t id = 1;
  for (const auto& node : all_nodes) {
    name_to_id[node->GetName()] = id;
    id_to_node_weak[id] = node;
    ++id;
  }

  // HopcroftKarp 求解最小路径覆盖
  int32_t node_num = static_cast<int32_t>(all_nodes.size());
  HopcroftKarp hk(node_num);
  for (const auto& node : all_nodes) {
    int32_t u = name_to_id[node->GetName()];
    for (const auto& out_node : node->GetOutputNodes()) {
      hk.AddEdge(u, name_to_id[out_node->GetName()]);
    }
  }
  hk.MinPathCover();
  const auto& routes = hk.GetRoutes();

  // 转换为节点路径
  std::vector<std::vector<std::shared_ptr<DAGNode>> > node_routes;
  for (const auto& route : routes) {
    node_routes.push_back({});
    for (int32_t node_id : route) {
      auto node = id_to_node_weak[node_id].lock();
      if (node) {
        node_routes.back().push_back(node);
      }
    }
  }

  // 设置物理流上限
  if (config.merge_options.physical_stream_limit <= 0) {
    config.merge_options.physical_stream_limit = (config.max_stream_id < 0) ? 8 : (config.max_stream_id + 1);
  }

  // 使用配置的合并策略
  DagStreamMerger merger(config.merge_options);
  std::vector<int32_t> logical_to_physical;
  merger.Merge(graph, node_routes, logical_to_physical);

  int32_t max_physical = 0;
  for (size_t i = 0; i < node_routes.size(); ++i) {
    int32_t physical_id = logical_to_physical[i];
    for (const auto& node : node_routes[i]) {
      node->SetStreamId(physical_id);
    }
    max_physical = std::max(max_physical, physical_id);
  }

  // 清理容器以释放节点引用，避免析构顺序问题
  node_routes.clear();
  id_to_node_weak.clear();

  config.required_streams = max_physical + 1;
  MINIDAG_LOG_INFO("ConfigurableMinPathCover done: required_streams=%ld", config.required_streams);
}

}  // namespace minidag