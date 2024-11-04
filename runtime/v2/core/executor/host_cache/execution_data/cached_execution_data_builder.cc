/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "cached_execution_data_builder.h"
#include <array>
#include <unordered_set>
#include <deque>
#include "graph/utils/graph_utils.h"
#include "cached_execution_data.h"
#include "execution_data_with_cache.h"
#include "cached_exe_graph_resource_guard.h"
#include "kernel/common_kernel_impl/build_tensor.h"
#include "core/executor/host_cache/cache_module/graph_execution_cache_module.h"

namespace gert {
namespace {
const bool kIsFeedNodeWatcher = true;

size_t GetHostCacheCapacity() {
  size_t default_cache_capacity = 0U;
  ge::char_t enable_host_cache_env[MMPA_MAX_PATH] = {};
  int32_t host_cache_capacity = 0;
  const INT32 ret = mmGetEnv("HOST_CACHE_CAPACITY", &enable_host_cache_env[0], static_cast<uint32_t>(MMPA_MAX_PATH));
  if (ret != EN_OK) {
    GELOGD("HOST_CACHE_CAPACITY env is not exist. Turn off HOST CACHE.");
    return default_cache_capacity;
  }
  GELOGD("HOST_CACHE_CAPACITY env is %s", enable_host_cache_env);
  if (ge::ConvertToInt32(std::string(enable_host_cache_env), host_cache_capacity) != ge::SUCCESS) {
    return default_cache_capacity;
  }
  if (host_cache_capacity <= 0) {
    return default_cache_capacity;
  }
  return static_cast<size_t>(host_cache_capacity);
}

void PushQueueIfFrozen(ge::FastNode *const node, const CachedExecutionData *execution_data, GraphNode &graph_nodes,
                       std::deque<ge::FastNode *> &node_queue) {
  auto peer_in_execute_node = graph_nodes.graph_nodes_to_executor_node[node];
  if (peer_in_execute_node == nullptr) {
    // like netoutput
    return;
  }
  if (execution_data->is_feed_node_watchers[peer_in_execute_node->node_id] > 0) {
    GELOGD("NODE %s id is %d is watcher of feed, can not init frozen indegree", node->GetNamePtr(),
           peer_in_execute_node->node_id);
    return;
  }
  auto frozen_indegree = execution_data->node_frozen_indegrees[peer_in_execute_node->node_id];
  --execution_data->node_frozen_indegrees[peer_in_execute_node->node_id];
  GELOGD("Node %s frozen degree %ld. after init, frozen indegree %ld.", node->GetNamePtr(), frozen_indegree,
         execution_data->node_frozen_indegrees[peer_in_execute_node->node_id]);
  if (execution_data->node_frozen_indegrees[peer_in_execute_node->node_id] <= 0) {
    node_queue.emplace_back(node);
  }
}
}  // namespace
CachedExecutionDataBuilder::CachedExecutionDataBuilder(GraphExecutorBuilder &executor_builder)
    : ExecutionDataBuilder(executor_builder),
      topo_ed_builder_(executor_builder) {}

ResourceGuardPtr CachedExecutionDataBuilder::Build() {
  GraphNode graph_nodes;
  return Build(graph_nodes);
}

ResourceGuardPtr CachedExecutionDataBuilder::Build(GraphNode &graph_nodes) {
  auto resource_guard = ge::MakeUnique<CachedResourceGuard>();
  GE_ASSERT_NOTNULL(resource_guard);
  auto execution_data_holder = ge::MakeUnique<uint8_t[]>(sizeof(CachedExecutionData));
  // build cached exeuction data
  GE_ASSERT_NOTNULL(execution_data_holder);
  auto execution_data = reinterpret_cast<CachedExecutionData *>(execution_data_holder.get());
  execution_data->cache_id = UINT32_MAX;

  GE_ASSERT_GRAPH_SUCCESS(topo_ed_builder_.Build(&(execution_data->topo_ed), resource_guard.get(), graph_nodes));
  GE_ASSERT_SUCCESS(CreateKernelOutputs(topo_ed_builder_.GetOrderedGraphToExeNodes()));

  const auto cached_resource_guard = reinterpret_cast<CachedResourceGuard *>(resource_guard.get());
  // build feed node ids
  std::vector<int64_t> is_feed_node_watchers(execution_data->topo_ed.base_ed.node_num,
                                             static_cast<int64_t>(!kIsFeedNodeWatcher));
  const auto collect_nodes = [&is_feed_node_watchers, &graph_nodes](const ge::FastEdge *const edge,
                                                                    const ge::FastNode *const feed_node) -> void {
    if (edge == nullptr) {
      return;
    }
    const auto exe_out_node = graph_nodes.graph_nodes_to_executor_node[edge->dst];
    if (exe_out_node == nullptr) {
      return;
    }
    is_feed_node_watchers[exe_out_node->node_id] = static_cast<int64_t>(kIsFeedNodeWatcher);
    GELOGD("NODE %d is watcher of feed node: %s", exe_out_node->node_id, feed_node->GetNamePtr());
  };

  for (const auto &feed_node : graph_nodes.feed_nodes) {
    for (const auto &out_data_edges : feed_node->GetAllOutDataEdgesRef()) {
      for (const auto out_data_edge : out_data_edges) {
        collect_nodes(out_data_edge, feed_node);
      }
    }
    for (const auto out_ctl_edges : feed_node->GetAllOutControlEdgesRef()) {
      collect_nodes(out_ctl_edges, feed_node);
    }
  }
  execution_data->is_feed_node_watchers = reinterpret_cast<int64_t *>(
      cached_resource_guard->ResetIsFeedNodeWatchersArray(CreateCArray(is_feed_node_watchers)));

  // build frozen indegree
  execution_data->node_frozen_indegrees = reinterpret_cast<int64_t *>(
      cached_resource_guard->ResetNodesFrozenIndgreeArray(CreateCArray(graph_nodes.node_indegrees)));
  GE_ASSERT_GRAPH_SUCCESS(InitFrozenIndegree(execution_data, graph_nodes));

  execution_data->node_frozen_indegrees_backup =
      reinterpret_cast<int64_t *>(cached_resource_guard->ResetNodesFrozenIndgreeBackupArray(
          CopyCArray(execution_data->node_frozen_indegrees, execution_data->topo_ed.base_ed.node_num)));
  
  resource_guard->ResetExecutionData(std::move(execution_data_holder));
  return resource_guard;
}

ge::graphStatus CachedExecutionDataBuilder::InitFrozenIndegree(const CachedExecutionData *execution_data,
                                                               GraphNode &graph_nodes) {
  // 初始化首轮被冻结节点的入度，split tensor对端节点的冻结入度-1
  auto node_filter = [](const ge::FastNode *node) { return node->GetType() == kernel::kSplitTensor; };
  auto split_tensors = GetExecutorBuilder().GetExeGraph()->GetAllNodes(node_filter);

  std::deque<ge::FastNode *> node_queue;
  for (const auto &split_tensor : split_tensors) {
    node_queue.emplace_back(split_tensor);
  }
  while (!node_queue.empty()) {
    auto node = node_queue.front();
    node_queue.pop_front();

    if (node->GetType() == kernel::kSplitTensor) {
      for (auto edge : node->GetOutEdgesRefByIndex(0)) {
        if (edge != nullptr) {
          PushQueueIfFrozen(edge->dst, execution_data, graph_nodes, node_queue);
        }
      }
    } else {
      for (auto &edges : node->GetAllOutDataEdgesRef()) {
        for (auto edge : edges) {
          if (edge != nullptr) {
            PushQueueIfFrozen(edge->dst, execution_data, graph_nodes, node_queue);
          }
        }
      }
    }

    for (auto edge : node->GetAllOutControlEdgesRef()) {
      if (edge != nullptr) {
        PushQueueIfFrozen(edge->dst, execution_data, graph_nodes, node_queue);
      }
    }
  }

  // 如果冻结入度不是0，又不是初始入度，恢复。避免某节点输入同时有冻结和活跃节点时，冻结入度不准确
  for (size_t i = 0U; i < execution_data->topo_ed.base_ed.node_num; ++i) {
    if ((execution_data->node_frozen_indegrees[i] > 0) &&
        (execution_data->node_frozen_indegrees[i] != execution_data->topo_ed.node_indegrees[i])) {
      GELOGD("Node id %zu should not as init frozen node, recover it.", i);
      execution_data->node_frozen_indegrees[i] = execution_data->topo_ed.node_indegrees[i];
    }
  }
  return ge::GRAPH_SUCCESS;
}

ExecutionDataWithCacheBuilder::ExecutionDataWithCacheBuilder(GraphExecutorBuilder &executor_builder)
    : ExecutionDataBuilder(executor_builder) {}

ResourceGuardPtr ExecutionDataWithCacheBuilder::Build() {
  size_t cache_module_capacity = GetHostCacheCapacity();
  GE_ASSERT_TRUE(cache_module_capacity > 0);
  // 缓存内部需要1个缓存buff，在用户配置基础上自动+1
  // 保证从用户侧视角看最终缓存深度和配置一致
  cache_module_capacity += 1U;
  // 1.build guard
  auto resource_guard = ge::MakeUnique<ResourceGuardWithCache>();
  GE_ASSERT_NOTNULL(resource_guard);
  const auto resource_guard_with_cache = reinterpret_cast<ResourceGuardWithCache *>(resource_guard.get());
  std::vector<CachedExecutionData *> all_execution_data(cache_module_capacity);
  auto symbols_to_value_backup = *(GetExecutorBuilder().GetSymbolsToValue());
  for (size_t i = 0U; i < cache_module_capacity; ++i) {
    GraphNode graph_nodes;
    auto fresh_symbols_to_value = symbols_to_value_backup;
    GetExecutorBuilder().SetSymbolsToValue(&fresh_symbols_to_value);
    CachedExecutionDataBuilder ced_builder(GetExecutorBuilder());
    auto sub_resource_guard = ced_builder.Build(graph_nodes);
    GE_ASSERT_NOTNULL(sub_resource_guard);
    all_execution_data[i] = reinterpret_cast<CachedExecutionData *>(sub_resource_guard->GetExecutionData());
    resource_guard_with_cache->PushCachedResourceGuard(sub_resource_guard);
  }
  // init rcm
  auto rcm = resource_guard_with_cache->GetCacheModule();
  rcm->Initialize(all_execution_data.data(), cache_module_capacity);

  // 2.build exeuction data
  auto execution_data_holder = ge::MakeUnique<uint8_t[]>(sizeof(CachedExecutionDataWithCM));
  GE_ASSERT_NOTNULL(execution_data_holder);
  auto execution_data = reinterpret_cast<CachedExecutionDataWithCM *>(execution_data_holder.get());

  const auto first_free_ced = rcm->GetFreeCachedExecutionData();
  GE_ASSERT_NOTNULL(first_free_ced);
  execution_data->cache_ed = *first_free_ced;
  execution_data->current_cache_ed = first_free_ced;
  execution_data->cache_capacity = cache_module_capacity;
  execution_data->rcm = rcm;

  resource_guard->ResetExecutionData(std::move(execution_data_holder));
  return resource_guard;
}
}  // namespace gert
