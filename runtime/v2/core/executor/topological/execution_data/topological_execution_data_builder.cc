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
ge::graphStatus AssembleNodeRequestedExtraInfos(GraphNode &graph_nodes) {
  for (const auto &graph_node_to_exe_node : graph_nodes.graph_nodes_to_executor_node) {
    auto &org_node = graph_node_to_exe_node.first;
    auto &exe_node = graph_node_to_exe_node.second;
    bool request_watcher = false;
    const auto op_desc = org_node->GetOpDescBarePtr();
    GE_ASSERT_NOTNULL(op_desc);
    if (ge::AttrUtils::GetBool(op_desc, ge::kRequestWatcher, request_watcher) && request_watcher) {
      GELOGD("Assemble attr '%s' to node %s type %s", ge::kWatcherAddress, org_node->GetNamePtr(),
             org_node->GetTypePtr());
      int64_t address_buffer = 0;
      auto &watcher = graph_nodes.node_watchers[exe_node->node_id];
      if (memcpy_s(&address_buffer, sizeof(address_buffer), &watcher, sizeof(Watcher *)) != EOK) {
        GELOGE(ge::FAILED, "Failed copy watcher address to dst buffer");
        return ge::GRAPH_FAILED;
      }
      if (!ge::AttrUtils::SetInt(op_desc, ge::kWatcherAddress, address_buffer)) {
        GELOGE(ge::FAILED, "Failed set watcher for request-watcher node %s", org_node->GetName().c_str());
        return ge::GRAPH_FAILED;
      }
    }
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

  for (auto &graph_node_and_exe_node : base_ed_builder_.GetOrderedGraphToExeNodes()) {
    graph_nodes.ReadInIndegree(graph_node_and_exe_node.first);
    graph_nodes.ReadInStartNode(graph_node_and_exe_node.first, graph_node_and_exe_node.second);
  }

  GE_ASSERT_SUCCESS(CreateWatchers(graph_nodes, resource_guard));
  GE_ASSERT_SUCCESS(AssembleNodeRequestedExtraInfos(graph_nodes));
  GE_ASSERT_SUCCESS(CreateExecutionData(graph_nodes, execution_data, resource_guard));

  if (priority_execution_) {
    SetPriorityForNodes(base_ed_builder_.GetOrderedGraphToExeNodes());
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus TopologicalExecutionDataBuilder::CreateWatchers(GraphNode &graph_nodes, ResourceGuard *resource_guard) {
  const auto &all_nodes = GetExecutorBuilder().GetExeGraph()->GetAllNodes();
  graph_nodes.node_watchers.resize(all_nodes.size());
  const auto collect_nodes = [&graph_nodes](const ge::FastEdge *const edge,
                                            std::vector<NodeIdentity> &watch_nodes) -> ge::graphStatus {
    if (edge == nullptr) {
      return ge::GRAPH_SUCCESS;
    }
    const auto out_node = edge->dst;
    if (IsOutputType(out_node->GetTypePtr()) || IsInnerOutput(out_node->GetTypePtr())) {
      return ge::GRAPH_SUCCESS;
    }
    const auto iter = graph_nodes.graph_nodes_to_executor_node.find(out_node);
    GE_ASSERT_TRUE(iter != graph_nodes.graph_nodes_to_executor_node.end(),
                   "Can not find the executor node from graph node %s(%s) when create watcher",
                   out_node->GetName().c_str(), out_node->GetType().c_str());
    watch_nodes.push_back(iter->second->node_id);
    return ge::GRAPH_SUCCESS;
  };
  for (const auto node : all_nodes) {
    const auto &op_type = node->GetType();
    if (IsFeedType(op_type) || IsInnerDataType(op_type) || IsTypeOutputData(op_type.c_str())) {
      continue;
    }
    std::vector<NodeIdentity> watch_nodes;
    for (const auto &out_data_edges : node->GetAllOutDataEdgesRef()) {
      for (const auto out_data_edge : out_data_edges) {
        GE_ASSERT_GRAPH_SUCCESS(collect_nodes(out_data_edge, watch_nodes));
      }
    }
    for (const auto out_ctl_edge : node->GetAllOutControlEdgesRef()) {
      GE_ASSERT_GRAPH_SUCCESS(collect_nodes(out_ctl_edge, watch_nodes));
    }

    const auto iter = graph_nodes.graph_nodes_to_executor_node.find(node);
    if (iter != graph_nodes.graph_nodes_to_executor_node.end()) {
      auto watcher = CreateWatch(watch_nodes.size(), watch_nodes.data());
      GE_ASSERT_NOTNULL(watcher);
      const auto topo_resource_guard = reinterpret_cast<TopologicalResourceGuard *>(resource_guard);
      topo_resource_guard->PushWatcher(watcher);
      graph_nodes.node_watchers[iter->second->node_id] = watcher;
    }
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
