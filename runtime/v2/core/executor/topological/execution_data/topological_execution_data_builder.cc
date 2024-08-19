/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "topological_execution_data_builder.h"
#include "core/executor/sequential/execution_data/sequential_execution_data.h"
#include "common/ge_inner_attrs.h"
#include "core/priority_queue.h"

namespace gert {
namespace {
// For node whose kernel require unusual runtime extra info
// e.g. SwitchNotify kernel request 'Watcher' at runtime
ge::graphStatus AssembleNodeRequestedExtraInfos(const std::pair<ge::FastNode *, Node *> &node_to_exe_node,
                                                GraphNode &graph_nodes) {
  auto &org_node = node_to_exe_node.first;
  auto &exe_node = node_to_exe_node.second;
  bool request_watcher = false;
  const auto op_desc = org_node->GetOpDescBarePtr();
  GE_ASSERT_NOTNULL(op_desc);
  if (ge::AttrUtils::GetBool(op_desc, ge::kRequestWatcher, request_watcher) && request_watcher) {
    GELOGD("Assemble attr '%s' to node %s type %s", ge::kWatcherAddress, org_node->GetNamePtr(),
           org_node->GetTypePtr());
    int64_t address_buffer = 0;
    auto &watcher = graph_nodes.node_watchers[exe_node->node_id];
    auto ret = memcpy_s(&address_buffer, sizeof(address_buffer), &watcher, sizeof(Watcher *));
    GE_ASSERT_EOK(ret, "Failed copy watcher address to dst buffer, ret:%d", ret);

    GE_ASSERT_TRUE(ge::AttrUtils::SetInt(op_desc, ge::kWatcherAddress, address_buffer),
                   "Failed set watcher for request-watcher node %s", org_node->GetName().c_str());
  }
  return ge::GRAPH_SUCCESS;
}
void SetPriorityForNodes(std::vector<std::pair<ge::FastNode *, Node *>> &ordered_graph_to_exe_nodes) {
  for (auto &graph_and_exe_node : ordered_graph_to_exe_nodes) {
    int64_t priority = std::numeric_limits<int64_t>::max();
    if (!ge::AttrUtils::GetInt(graph_and_exe_node.first->GetOpDescBarePtr(), "priority", priority)) {
      GELOGW("Can not get the priority of node %s, the node will be run at the lowest priority",
             graph_and_exe_node.first->GetName().c_str());
    }
    reinterpret_cast<PriorityQueueElementHead *>(graph_and_exe_node.second)->priority = priority;
  }
}
}  // namespace
TopologicalExecutionDataBuilder::TopologicalExecutionDataBuilder(GraphExecutorBuilder &executor_builder)
    : ExecutionDataBuilder(executor_builder), base_ed_builder_(executor_builder) {}

ResourceGuardPtr TopologicalExecutionDataBuilder::Build() {
  GraphNode graph_nodes;
  return Build(graph_nodes);
}

ResourceGuardPtr TopologicalExecutionDataBuilder::Build(GraphNode &graph_nodes) {
  auto resource_guard = ge::MakeUnique<TopologicalResourceGuard>();
  GE_ASSERT_NOTNULL(resource_guard);
  auto execution_data_holder = ge::MakeUnique<uint8_t[]>(sizeof(TopologicalExecutionData));
  GE_ASSERT_NOTNULL(execution_data_holder);

  auto execution_data = reinterpret_cast<TopologicalExecutionData *>(execution_data_holder.get());
  GE_ASSERT_GRAPH_SUCCESS(Build(execution_data, resource_guard.get(), graph_nodes));
  resource_guard->ResetExecutionData(std::move(execution_data_holder));
  GE_ASSERT_SUCCESS(CreateKernelOutputs(GetOrderedGraphToExeNodes()));
  return resource_guard;
}

ge::graphStatus TopologicalExecutionDataBuilder::Build(TopologicalExecutionData *execution_data,
                                                       ResourceGuard *resource_guard, GraphNode &graph_nodes) {
  GE_ASSERT_SUCCESS(base_ed_builder_.ReOrderByPriority(false).Build(&(execution_data->base_ed), resource_guard,
                                                                    graph_nodes));

  auto &graph_to_exe_nodes = base_ed_builder_.GetOrderedGraphToExeNodes();
  auto exe_nodes_size = graph_to_exe_nodes.size();
  graph_nodes.node_indegrees.resize(exe_nodes_size);
  graph_nodes.node_watchers.resize(exe_nodes_size);
  const auto topo_resource_guard = reinterpret_cast<TopologicalResourceGuard *>(resource_guard);
  for (auto &graph_node_to_exe_node : graph_to_exe_nodes) {
    graph_nodes.ReadInIndegree(graph_node_to_exe_node);
    graph_nodes.ReadInStartNode(graph_node_to_exe_node);
    Watcher *watcher = nullptr;
    GE_ASSERT_SUCCESS(graph_nodes.ReadInWatcher(graph_node_to_exe_node, watcher));
    topo_resource_guard->PushWatcher(watcher);
    GE_ASSERT_SUCCESS(AssembleNodeRequestedExtraInfos(graph_node_to_exe_node, graph_nodes));
  }

  GE_ASSERT_SUCCESS(CreateExecutionData(graph_nodes, execution_data, resource_guard));

  if (priority_execution_) {
    SetPriorityForNodes(base_ed_builder_.GetOrderedGraphToExeNodes());
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus TopologicalExecutionDataBuilder::CreateExecutionData(GraphNode &graph_node,
                                                                     TopologicalExecutionData *execution_data,
                                                                     ResourceGuard *resource_guard) const {
  const auto topo_resource_guard = reinterpret_cast<TopologicalResourceGuard *>(resource_guard);
  execution_data->start_num = graph_node.start_nodes.size();
  execution_data->start_nodes =
      reinterpret_cast<Node **>(topo_resource_guard->ResetStartNodesArray(CreateCArray(graph_node.start_nodes)));

  execution_data->node_indegrees =
      reinterpret_cast<int64_t *>(topo_resource_guard->ResetNodesIndgreeArray(CreateCArray(graph_node.node_indegrees)));
  execution_data->node_indegrees_backup = reinterpret_cast<int64_t *>(
      topo_resource_guard->ResetNodesWaitIndgreeArray(CreateCArray(graph_node.node_indegrees)));
  execution_data->node_watchers =
      reinterpret_cast<Watcher **>(topo_resource_guard->ResetWatchersArray(CreateCArray(graph_node.node_watchers)));

  if (priority_execution_) {
    execution_data->ready_queue =
        topo_resource_guard->ResetReadyQueue(CreatePriorityQueue(graph_node.nodes.size() + 1U));
  } else {
    execution_data->ready_queue = topo_resource_guard->ResetReadyQueue(CreateRingQueue(graph_node.nodes.size()));
  }

  return ge::GRAPH_SUCCESS;
}
TopologicalExecutionDataBuilder &TopologicalExecutionDataBuilder::PriorityExecution(bool flag) {
  priority_execution_ = flag;
  return *this;
}
}  // namespace gert
