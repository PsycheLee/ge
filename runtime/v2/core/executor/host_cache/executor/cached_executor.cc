/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "cached_executor.h"
#include "exe_graph/runtime/tensor.h"
#include "exe_graph/runtime/kernel_context.h"
#include "core/priority_queue_impl.h"
#include "core/executor/host_cache/execution_data/execution_data_with_cache.h"
#include "core/executor/priority_topological/executor/priority_topological_executor.h"
#include "core/executor/topological/execution_data/topological_execution_data.h"

namespace {
static size_t Clear(TopologicalExecutionData *execution_data) {
  size_t pop_count = 0U;
  while (PopQueue(reinterpret_cast<PriorityQueue *>(execution_data->ready_queue))) {
    ++pop_count;
  }
  return pop_count;
}

void SpecifyIO(CachedExecutionData *src, CachedExecutionData *dst) {
  auto src_ed = reinterpret_cast<SequentialExecutionData *>(src);
  auto dst_ed = reinterpret_cast<SequentialExecutionData *>(dst);
  for (size_t i = 0U; i < src_ed->input_num; ++i) {
    auto current_input = reinterpret_cast<gert::Chain *>(src_ed->input_values[i])->GetValue<void *>();
    reinterpret_cast<gert::Chain *>(dst_ed->input_values[i])->Set(current_input, nullptr);
  }
  for (size_t i = 0U; i < src_ed->output_num; ++i) {
    auto current_output = reinterpret_cast<gert::Chain *>(src_ed->output_values[i])->GetValue<void *>();
    reinterpret_cast<gert::Chain *>(dst_ed->output_values[i])->Set(current_output, nullptr);
  }
}

// data的watcher节点，输入都被frozen了，且原始入度不为0. 没人触发他了，需要入队。
void PushFeedWatcherInQueue(const CachedExecutionData *const cached_execution_data,
                            TopologicalExecutionData *const execution_data, PriorityQueue *const ready_queue) {
  for (size_t i = 0U; i < execution_data->base_ed.node_num; ++i) {
    const auto node_id = execution_data->base_ed.nodes[i]->node_id;
    if ((cached_execution_data->is_feed_node_watchers[node_id] > 0) &&
        (cached_execution_data->node_frozen_indegrees[node_id] == 0) &&
        (execution_data->node_indegrees_backup[node_id] != 0)) {
      PushQueue(ready_queue, (PriorityQueueElementHead *)(execution_data->base_ed.nodes[i]));
    }
  }
}
}  // namespace

KernelStatus ExecuteWithCache(void *ed) {
  // prepare execution data
  auto execution_data_with_cm = reinterpret_cast<CachedExecutionDataWithCM *>(ed);
  auto rcm = execution_data_with_cm->rcm;
  // find cache
  auto cached_execution_data = rcm->FindCache(execution_data_with_cm->current_cache_ed);
  if (cached_execution_data != nullptr) {
    // cache hit
    SpecifyIO(execution_data_with_cm->current_cache_ed, cached_execution_data);
    execution_data_with_cm->cache_ed = *cached_execution_data;
    execution_data_with_cm->current_cache_ed = cached_execution_data;
  } else {
    cached_execution_data = execution_data_with_cm->current_cache_ed;
  }
  const auto execution_data = reinterpret_cast<TopologicalExecutionData *>(cached_execution_data);

  // todo warning if the ready queue is not empty
  auto ready_queue = reinterpret_cast<PriorityQueue *>(execution_data->ready_queue);
  Clear(execution_data);
  for (size_t i = 0U; i < execution_data->start_num; ++i) {
    PushQueue(ready_queue, (PriorityQueueElementHead *)(execution_data->start_nodes[i]));
  }
  PushFeedWatcherInQueue(cached_execution_data, execution_data, ready_queue);

  Node *node = nullptr;
  size_t schedule_count = 0U;
  while ((node = reinterpret_cast<Node *>(PopQueue(ready_queue))) != nullptr) {
    KernelStatus ret = node->func(&node->context);
    if (ret != 0U) {
      (void)cached_execution_data->DoAging();
      return ret;
    }
    Watcher *watchers = execution_data->node_watchers[node->node_id];

    // 节点被冻结的条件：
    // 1.不是data的watcher。若节点输入既有data，又有冻结节点，因data不计算入度，可能误判被冻结。这里要排除
    // 2.冻结入度 <= 0。表示其输入节点都被冻结，自己也应该被冻结
    // 3. 原始入度 != 0。若节点原始入度为0，则对应冻结入度初始也是0。避免误判断，这里要排除
    if ((cached_execution_data->is_feed_node_watchers[node->node_id] == 0) &&
        (cached_execution_data->node_frozen_indegrees[node->node_id] <= 0) &&
        (execution_data->node_indegrees_backup[node->node_id] != 0)) {
      // 节点被冻结
      for (size_t i = 0U; i < watchers->watch_num; ++i) {
        NodeIdentity node_id = watchers->node_ids[i];
        --cached_execution_data->node_frozen_indegrees[node_id];
      }
    }
    for (size_t i = 0U; i < watchers->watch_num; ++i) {
      NodeIdentity node_id = watchers->node_ids[i];
      if (--execution_data->node_indegrees[node_id] == 0) {
        PushQueue(ready_queue, (PriorityQueueElementHead *)(execution_data->base_ed.nodes[node_id]));
        execution_data->node_indegrees[node_id] = cached_execution_data->node_frozen_indegrees[node_id];
      }
    }
    ++schedule_count;
  }

  // add cache
  (void)rcm->AddCache(cached_execution_data);
  // set a free ed to exe_graph_executor
  auto new_ced = rcm->GetFreeCachedExecutionData();
  GE_ASSERT_NOTNULL(new_ced);
  execution_data_with_cm->current_cache_ed = new_ced;
  execution_data_with_cm->cache_ed = *new_ced;
  return kStatusSuccess;
}

KernelStatus ExecuteWithCacheWithCallback(int sub_graph_type, void *ed, ExecutorSubscriber *es) {
    // prepare execution data
  auto execution_data_with_cm = reinterpret_cast<CachedExecutionDataWithCM *>(ed);
  if ((es == nullptr) || (es->callback == nullptr)) {
    return kStatusFailed;
  }
  auto rcm = execution_data_with_cm->rcm;
  // find cache
  auto cached_execution_data = rcm->FindCache(execution_data_with_cm->current_cache_ed);
  if (cached_execution_data != nullptr) {
    // cache hit
    SpecifyIO(execution_data_with_cm->current_cache_ed, cached_execution_data);
    execution_data_with_cm->cache_ed = *cached_execution_data;
    execution_data_with_cm->current_cache_ed = cached_execution_data;
  } else {
    cached_execution_data = execution_data_with_cm->current_cache_ed;
  }
  const auto execution_data = reinterpret_cast<TopologicalExecutionData *>(cached_execution_data);

  // todo warning if the ready queue is not empty
  auto ready_queue = reinterpret_cast<PriorityQueue *>(execution_data->ready_queue);
  Clear(execution_data);
  for (size_t i = 0U; i < execution_data->start_num; ++i) {
    PushQueue(ready_queue, (PriorityQueueElementHead *)(execution_data->start_nodes[i]));
  }
  PushFeedWatcherInQueue(cached_execution_data, execution_data, ready_queue);

  Node *node;
  es->callback(sub_graph_type, es->arg, kModelStart, nullptr, kStatusSuccess);
  size_t schedule_count = 0U;
  while ((node = reinterpret_cast<Node *>(PopQueue(ready_queue))) != nullptr) {
    es->callback(sub_graph_type, es->arg, kExecuteStart, node, kStatusSuccess);
    KernelStatus ret = node->func(&node->context);
    es->callback(sub_graph_type, es->arg, kExecuteEnd, node, ret);
    if (ret != 0) {
      (void)cached_execution_data->DoAging();
      return ret;
    }
    Watcher *watchers = execution_data->node_watchers[node->node_id];
    // 节点被冻结的条件：
    // 1.不是data的watcher。若节点输入既有data，又有冻结节点，因data不计算入度，可能误判被冻结。这里要排除
    // 2.冻结入度 <= 0。表示其输入节点都被冻结，自己也应该被冻结
    // 3. 原始入度 != 0。若节点原始入度为0，则对应冻结入度初始也是0。避免误判断，这里要排除
    if ((cached_execution_data->is_feed_node_watchers[node->node_id] == 0) &&
        (cached_execution_data->node_frozen_indegrees[node->node_id] <= 0) &&
        (execution_data->node_indegrees_backup[node->node_id] != 0)) {
      // 节点被冻结
      for (size_t i = 0U; i < watchers->watch_num; ++i) {
        NodeIdentity node_id = watchers->node_ids[i];
        --cached_execution_data->node_frozen_indegrees[node_id];
      }
    }

    for (size_t i = 0U; i < watchers->watch_num; ++i) {
      NodeIdentity node_id = watchers->node_ids[i];
      if (--execution_data->node_indegrees[node_id] == 0) {
        PushQueue(ready_queue, (PriorityQueueElementHead *)(execution_data->base_ed.nodes[node_id]));
        execution_data->node_indegrees[node_id] = cached_execution_data->node_frozen_indegrees[node_id];
      }
    }
    ++schedule_count;
  }

  // add cache
  rcm->AddCache(cached_execution_data);
  // set a free ed to exe_graph_executor
  auto new_ced = rcm->GetFreeCachedExecutionData();
  execution_data_with_cm->current_cache_ed = new_ced;
  execution_data_with_cm->cache_ed = *new_ced;
  es->callback(sub_graph_type, es->arg, kModelEnd, nullptr, kStatusSuccess);
  return kStatusSuccess;
}
