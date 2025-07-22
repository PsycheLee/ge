/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/partition_state.h"
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/compute_graph.h"
#include "dflow/inc/data_flow/model/pne_model.h"
#include "graph/debug/ge_attr_define.h"
#include "framework/common/types.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"

namespace ge {
namespace tp {
std::atomic<int64_t> PartitionState::global_hcom_group_index_;

Status NodeConnections::RecordNodeConnection(const NodeIo &src_node, const NodeIo &dst_node) {
  GE_ASSERT_SUCCESS(DoAddConnection(src_node, dst_node, orig_connections_), "Failed to add original connection");
  GELOGI("[%s] -> [%s] original node connection added",
         ToString(src_node).c_str(),
         ToString(dst_node).c_str());
  return SUCCESS;
}

Status NodeConnections::RecordReshardedNodeConnection(const DeviceIndex &device_index,
                                                      const NodeIo &src_node,
                                                      const NodeIo &dst_node) {
  auto &resharded_connections = resharded_connections_by_device_[device_index];
  GE_ASSERT_SUCCESS(DoAddConnection(src_node, dst_node, resharded_connections),
                    "Failed to add reshard connection, device_index = %s",
                    device_index.DebugString().c_str());
  GELOGD("[%s] -> [%s] reshard node connection added, device_index = %s",
         ToString(src_node).c_str(),
         ToString(dst_node).c_str(),
         device_index.DebugString().c_str());
  return SUCCESS;
}

Status NodeConnections::DoAddConnection(const NodeIo &src_node,
                                        const NodeIo &dst_node,
                                        std::map<NodeIo, NodeIo> &connections) {
  if (connections.emplace(dst_node, src_node).second) {
    GELOGD("Connection added: [%s] -> [%s]", ToString(src_node).c_str(), ToString(dst_node).c_str());
    return SUCCESS;
  }

  if (connections[dst_node] == src_node) {
    GELOGD("Connection already exists: [%s] -> [%s]", ToString(src_node).c_str(), ToString(dst_node).c_str());
    return SUCCESS;
  }

  GELOGE(INTERNAL_ERROR,
         "Failed to add connection [%s] -> [%s], already has input [%s]",
         ToString(src_node).c_str(),
         ToString(dst_node).c_str(),
         ToString(connections[dst_node]).c_str());
  return INTERNAL_ERROR;
}

Status NodeConnections::GetSourceInput(const DeviceIndex &device_index,
                                       const NodeIo &dst_node_input,
                                       NodeIo &src_node_output) const {
  auto &resharded_connections = resharded_connections_by_device_[device_index];
  std::map<NodeIo, NodeIo>::const_iterator it = resharded_connections.find(dst_node_input);
  if (it == resharded_connections.cend()) {
    GELOGD("[%s] input was not resharded, device = %s",
           ToString(dst_node_input).c_str(),
           device_index.DebugString().c_str());
    // not sharded
    it = orig_connections_.find(dst_node_input);
    GE_ASSERT_TRUE(it != orig_connections_.cend(),
                   "[%s] src input node found, device = %s",
                   ToString(dst_node_input).c_str(),
                   device_index.DebugString().c_str());
  }
  src_node_output = it->second;
  return SUCCESS;
}

std::string NodeConnections::ToString(const NodeIo &node_io) {
  return node_io.first + ":" + std::to_string(node_io.second);
}

Status PartitionState::GetSourceNodeAndOutputIndex(const DeviceIndex &device_index,
                                                   const std::string &name,
                                                   uint32_t input_index,
                                                   NodePtr &src_node,
                                                   uint32_t &output_index) {
  const NodeIo dst_node_io{name, input_index};
  NodeIo src_node_io{};
  GE_ASSERT_SUCCESS(node_connections_.GetSourceInput(device_index, dst_node_io, src_node_io),
                    "[%s] Failed to get source input", NodeConnections::ToString(dst_node_io).c_str());
  src_node = all_nodes_by_device_[device_index][src_node_io.first];
  GE_ASSERT_NOTNULL(src_node,
                    "Failed to find node, name = %s, device = %s",
                    src_node_io.first.c_str(),
                    device_index.DebugString().c_str());
  GELOGI("Got source node = %s, src node io = %s, dst node io = %s, device_id = %s",
         src_node->GetName().c_str(),
         NodeConnections::ToString(src_node_io).c_str(),
         NodeConnections::ToString(dst_node_io).c_str(),
         device_index.DebugString().c_str());
  output_index = src_node_io.second;
  return SUCCESS;
}

ComputeGraphPtr PartitionState::GetOrCreateGraph(const DeviceIndex &device_index, const std::string &name) {
  auto &graph = all_graphs_by_device_[device_index][name];
  if (graph == nullptr) {
    graph = MakeShared<ComputeGraph>(name + "_" + TensorParallelUtils::ShortKey(device_index));
    GE_ASSERT_NOTNULL(graph, "Failed to create ComputeGraph");
    GE_ASSERT_TRUE(AttrUtils::SetStr(graph, ATTR_NAME_DEVICE_INDEX, TensorParallelAttrs::ToJson(device_index)));
    GELOGD("root graph created, name = %s, device_index = %s",
           graph->GetName().c_str(),
           device_index.DebugString().c_str());
    root_graphs_[name][device_index] = graph;
    original_graph_names_[graph->GetName()] = name;
  } else {
    GELOGD("root graph already created, name = %s, device_index = %s.",
           graph->GetName().c_str(),
           device_index.DebugString().c_str());
  }
  return graph;
}

const std::map<std::string, std::map<DeviceIndex, ComputeGraphPtr>> &PartitionState::GetRootGraphs() const {
  return root_graphs_;
}

void PartitionState::InitDeviceMesh(const std::vector<DeviceIndex> &device_list) {
  std::set<DeviceIndex> devices(device_list.cbegin(), device_list.cend());
  std::map<std::string, std::vector<int32_t>> device_indexes_per_engine;
  for (const auto &device_index : devices) {
    auto &device_indexes = device_indexes_per_engine[device_index.engine_type];
    const auto device_id = static_cast<int32_t>(device_indexes_per_engine[device_index.engine_type].size());
    device_indexes.emplace_back(device_id);
    device_index_to_device_id_[device_index] = device_id;
    GELOGD("Mapping device index to device id, %s -> %d", device_index.DebugString().c_str(), device_id);
  }
}

void PartitionState::InitHcomGroupIndex() {
  hcom_group_allocator_.SetGroupIndex(global_hcom_group_index_);
}

void PartitionState::RefreshHcomGroupIndex() {
  global_hcom_group_index_ = hcom_group_allocator_.GetGroupIndex();
}

int32_t PartitionState::GetDeviceId(const DeviceIndex &device_index) const {
  const decltype(device_index_to_device_id_)::const_iterator it = device_index_to_device_id_.find(device_index);
  if (it == device_index_to_device_id_.cend()) {
    GELOGE(PARAM_INVALID, "device index not found: %s", device_index.DebugString().c_str());
    return -1;
  }
  return it->second;
}

size_t PartitionState::NumDevices(const std::string &engine_type) const {
  size_t homogenous_dev_num = 0UL;
  for (auto &device_index_and_device_id : device_index_to_device_id_) {
    const auto dev_index = device_index_and_device_id.first;
    if (engine_type == dev_index.engine_type) {
      homogenous_dev_num++;
    }
  }
  return homogenous_dev_num;
}

void PartitionState::AddSelectedDeviceIndex(const DeviceIndex &device_index) {
  selected_device_indices_.emplace(device_index);
}

bool PartitionState::IsNeeded(const DeviceIndex &device_index) const {
  return selected_device_indices_.empty() || (selected_device_indices_.count(device_index) > 0U);
}

bool PartitionState::IsSingleMode() const {
  return selected_device_indices_.size() == 1U;
}

std::vector<OutDataAnchorPtr> &PartitionState::MutableUniqueNodeSrcAnchors(std::string &unique_id) {
  return all_unique_nodes_src_anchors_[unique_id];
}

Status PartitionState::AddCtrlEdgeFromOrphanNodesToNetOutput(const ComputeGraphPtr &graph,
                                                             const DeviceIndex &device_index) const {
  NodePtr netoutput = nullptr;
  for (const auto &node : graph->GetDirectNode()) {
    if (node->GetType() == NETOUTPUT) {
      netoutput = node;
    }
  }
  if (netoutput == nullptr) {
    GELOGI("There is no netoutput in graph:%s", graph->GetName().c_str());
    return SUCCESS;
  }
  const auto &iter = orphan_nodes_names_by_device_.find(device_index);
  if (iter == orphan_nodes_names_by_device_.cend()) {
    GELOGD("There is no orphan node on device[%s]", device_index.DebugString().c_str());
    return SUCCESS;
  }
  const auto &orphan_nodes_names = iter->second;
  const auto &names_and_nodes = all_nodes_by_device_.find(device_index);
  GE_CHK_BOOL_RET_STATUS(names_and_nodes != all_nodes_by_device_.cend(), FAILED,
                         "Can not find device_index[%s] of all device.", device_index.DebugString().c_str());
  for (const auto &node_name : orphan_nodes_names) {
    if (graph->FindNode(node_name) == nullptr) {
      GELOGD("Can not find node = %s in graph = %s.", node_name.c_str(), graph->GetName().c_str());
      continue;
    }
    const auto &node = names_and_nodes->second.find(node_name);
    GE_CHK_BOOL_RET_STATUS(node != names_and_nodes->second.cend(), FAILED,
                           "Can not find node:%s on device:%s", node_name.c_str(), device_index.DebugString().c_str());
    GE_CHK_STATUS_RET_NOLOG(TensorParallelUtils::AddControlEdge(node->second, netoutput));
    GELOGD("Device: %s, control edge added, orphan node[%s]->[%s]",
           device_index.DebugString().c_str(),
           node->second->GetName().c_str(),
           netoutput->GetName().c_str());
  }
  return SUCCESS;
}

void PartitionState::AddEndpoint(const DeviceIndex &device_index,
                                 const std::string &graph_name,
                                 const Endpoint &endpoint) {
  all_endpoint_by_device_[device_index][graph_name].emplace_back(endpoint);
}

void PartitionState::AddSendNode(const string &subgraph_name, const NodePtr &send_node) {
  GELOGD("add send_recv, subgraph_name:%s, send_node:%s", subgraph_name.c_str(), send_node->GetName().c_str());
  subgraph_name_to_send_nodes[subgraph_name].emplace_back(send_node);
}

void PartitionState::AddRecvNode(const string &subgraph_name, const NodePtr &recv_node) {
  GELOGD("add send_recv, subgraph_name:%s, recv_node:%s", subgraph_name.c_str(), recv_node->GetName().c_str());
  subgraph_name_to_recv_nodes[subgraph_name].emplace_back(recv_node);
}

Status PartitionState::RenameEndpoints(std::vector<Endpoint> &endpoints) {
  // refresh endpoints name, format : source partitioned call name + ":" + partitioned call out data index
  // note: must call after partitioned call has been wrapped
  ComputeGraphPtr src_graph = nullptr;
  std::map<int32_t, std::vector<Endpoint *>> tags_to_endpoints;
  // record tags to endpoints
  for (auto &endpoint : endpoints) {
    tags_to_endpoints[P2pNode(endpoint).GetTag()].emplace_back(&endpoint);
  }
  // rename all endpoint name
  for (auto &tag_and_endpoints : tags_to_endpoints) {
    auto &map_endpoints = tag_and_endpoints.second;
    if (map_endpoints.empty()) {
      continue;
    }
    std::string new_endpoint_name;
    // src anchors of all endpoints are same
    for (const auto &map_endpoint : map_endpoints) {
      const auto &endpoint_tag = map_endpoint->GetName() + std::to_string(P2pNode(*map_endpoint).GetTag());
      const NodePtr &src_node = GetEndpointSrcNode(endpoint_tag);
      GE_ASSERT_NOTNULL(src_node);
      GE_ASSERT_SUCCESS(P2pNode(*map_endpoint).GetNameByWrappedPartitionedCall(src_node, new_endpoint_name));
      GELOGD("[Rename][Endpoint] from %s to %s", map_endpoint->GetName().c_str(), new_endpoint_name.c_str());
      map_endpoint->SetName(new_endpoint_name);
    }
  }
  return SUCCESS;
}

ThreadPool *PartitionState::GetThreadPool() {
    return thread_pool_.get();
}

std::string PartitionState::GetOrCreateWorldGroup() {
  if (world_group_name_.empty()) {
    std::vector<DeviceIndex> device_indexes;
    // 拼device_indexes
    for (const auto &device_index_iter : device_index_to_device_id_) {
      device_indexes.push_back(device_index_iter.first);
    }
    world_group_name_ = "hccl_world_group";
    hcom_group_allocator_.AddGroup(world_group_name_, device_indexes);
  }
  return world_group_name_;
}

void PartitionState::SetEndpointSrcNode(const string &endpoint_tag, const NodePtr &src_node) {
  endpoint_to_src_node_[endpoint_tag] = src_node;
  GELOGD("SetEndpointSrcNode, endpoint_tag:[%s], src_node:%s", endpoint_tag.c_str(),
         src_node == nullptr ? "nil" : src_node->GetNamePtr());
}

const NodePtr &PartitionState::GetEndpointSrcNode(std::string endpoint_tag) {
  const auto &iter = endpoint_to_src_node_.find(endpoint_tag);
  if (iter != endpoint_to_src_node_.end()) {
    return iter->second;
  }
  static const NodePtr nil;
  GELOGE(FAILED, "GetEndpointSrcNode failed, endpoint_tag:[%s].", endpoint_tag.c_str());
  return nil;
}

Status PartitionState::RenameAllEndpointsByGraphName() {
  for (const auto &device_index_and_subgraphs : all_graphs_by_device_) {
    const auto &device_index = device_index_and_subgraphs.first;
    const auto &graph_name_and_subgraphs = device_index_and_subgraphs.second;
    for (const auto &graph_name_and_subgraph : graph_name_and_subgraphs) {
      const auto &org_graph_name = graph_name_and_subgraph.first;
      auto &endpoints = all_endpoint_by_device_[device_index][org_graph_name];
      if (endpoints.empty()) {
        continue;
      }
      GE_ASSERT_SUCCESS(RenameEndpoints(endpoints), "[Rename][EndpointsNameBySrcAnchor] failed, endpoints size[%zu]",
                        endpoints.size());
    }
  }
  return SUCCESS;
}

std::map<std::string, std::map<std::string, std::vector<Endpoint>>> PartitionState::GetAllEndpointsByGraphName() const {
  std::map<std::string, std::map<std::string, std::vector<Endpoint>>> all_endpoints_by_graph;
  for (const auto &device_index_and_subgraphs : all_graphs_by_device_) {
    const auto &device_index = device_index_and_subgraphs.first;
    const auto &graph_name_and_subgraphs = device_index_and_subgraphs.second;
    for (const auto &graph_name_and_subgraph : graph_name_and_subgraphs) {
      const auto &org_graph_name = graph_name_and_subgraph.first;
      const auto &subgraph = graph_name_and_subgraph.second;
      const auto &iter = all_endpoint_by_device_.find(device_index);
      // not all graph has endpoints
      if (iter == all_endpoint_by_device_.cend()) {
        continue;
      }
      const auto &graph_name_and_endpoints = iter->second;
      const auto &graph_name_and_endpoint = graph_name_and_endpoints.find(org_graph_name);
      if (graph_name_and_endpoint == graph_name_and_endpoints.cend()) {
        continue;
      }
      // add endpoints to result
      for (auto endpoint : graph_name_and_endpoint->second) {
        all_endpoints_by_graph[subgraph->GetName()][endpoint.GetName()].emplace_back(endpoint);
        GELOGD("Add endpoint[%s, %s, type:%d] of subgraph[%s], device_index[%s].",
               endpoint.GetName().c_str(),
               P2pNode(endpoint).IsOutput() ? "out" : "in",
               static_cast<int32_t>(endpoint.GetEndpointType()),
               subgraph->GetName().c_str(),
               device_index.DebugString().c_str());
      }
    }
  }
  return all_endpoints_by_graph;
}

const map<DeviceIndex, std::set<std::string>> &PartitionState::GetOrphanNodesNameByDevice() const {
  return orphan_nodes_names_by_device_;
}

Status PartitionState::InitThreadPool(const bool is_heterogeneous_host) {
  int32_t thread_num = 8;
  constexpr int32_t master_slave_thread_num = 32;
  if (is_heterogeneous_host) {
    thread_num = master_slave_thread_num;
  }
  thread_pool_ = MakeUnique<ThreadPool>("ge_tp_wker", thread_num, false);
  GE_ASSERT_NOTNULL(thread_pool_);
  return SUCCESS;
}
}  // namespace tp
}  // namespace ge
