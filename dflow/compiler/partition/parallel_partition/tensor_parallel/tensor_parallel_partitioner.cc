/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_partitioner.h"
#include <set>
#include <regex>
#include "common/checker.h"
#include "common/util/mem_utils.h"
#include "debug/ge_attr_define.h"
#include "exec_runtime/execution_runtime.h"
#include "framework/common/debug/log.h"
#include "framework/common/types.h"
#include "framework/common/string_util.h"
#include "graph/ge_context.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/operator_factory.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/node_deployer.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"
#include "common/compile_profiling/ge_trace_wrapper.h"

namespace ge {
namespace tp {
namespace {
constexpr const char_t *kHcomOrderedIndexId = "_hcom_ordered_index_id";
ComputeGraphPtr GetOrCreateShardGraph(const ComputeGraphPtr &root_graph,
                                      ComputeGraphPtr &sharded_root_graph) {
  if (sharded_root_graph == nullptr) {
    sharded_root_graph = MakeShared<ComputeGraph>(root_graph->GetName());
    GE_ASSERT_NOTNULL(sharded_root_graph);
    sharded_root_graph->SetSessionID(root_graph->GetSessionID());
    sharded_root_graph->SetGraphID(root_graph->GetGraphID());
  }
  return sharded_root_graph;
}
} // namespace

TensorParallelPartitioner::TensorParallelPartitioner(ComputeGraphPtr root_graph)
  : root_graph_(std::move(root_graph)) {
}

Status TensorParallelPartitioner::Initialize() {
  auto *device_mapping =
      root_graph_->GetExtAttr<std::map<DeviceIndex, std::vector<int32_t>>>(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID);
  GE_CHECK_NOTNULL(device_mapping, ", Attr %s not set", ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID.c_str());
  partition_state_.device_index_to_logic_device_id_ = *device_mapping;
  partition_state_.InitDeviceMesh(TensorParallelUtils::GetDeviceIndices(*device_mapping));
  partition_state_.InitHcomGroupIndex();
  GE_CHK_STATUS_RET(InitForDeployMode(*device_mapping), "Failed to init for deploy mode");
  return SUCCESS;
}

std::vector<DeviceIndex> TensorParallelPartitioner::GetDeviceIndices(
    const std::map<DeviceIndex, std::vector<int32_t>> &device_index_to_logic_device_id) {
  std::vector<DeviceIndex> ret;
  ret.reserve(device_index_to_logic_device_id.size());
  for (const auto &device_index_and_logic_device_id : device_index_to_logic_device_id) {
    GELOGI("device_index: %s, id_vec: %s.", device_index_and_logic_device_id.first.DebugString().c_str(),
           ToString(device_index_and_logic_device_id.second).c_str());
    ret.emplace_back(device_index_and_logic_device_id.first);
  }
  return ret;
}

Status TensorParallelPartitioner::InitForDeployMode(
    const std::map<DeviceIndex, std::vector<int32_t>> &device_index_to_logic_device_id) {
  std::string deploy_mode;
  std::string device_list_opt;
  (void) GetContext().GetOption(OPTION_EXEC_MODEL_DEPLOY_MODE, deploy_mode);
  (void) GetContext().GetOption(OPTION_EXEC_MODEL_DEPLOY_DEVICELIST, device_list_opt);
  (void) StringUtils::Trim(device_list_opt);
  const bool enable_master_slave = (deploy_mode != kModelDeployModeSpmd) || device_list_opt.empty();
  GE_ASSERT_SUCCESS(partition_state_.InitThreadPool(ExecutionRuntime::IsHeterogeneousHost()),
                    "[Init][ThreadPool] failed, deploy_mode = %s, device_list_opt = %s.", deploy_mode.c_str(),
                    device_list_opt.c_str());
  if (enable_master_slave) {
    return SUCCESS;
  }
  GELOGI("Get option value success, %s = %s", OPTION_EXEC_MODEL_DEPLOY_DEVICELIST, device_list_opt.c_str());
  std::regex remove_brackets(R"(\[?([0-9:,]+)\]?)");
  std::smatch match_result;
  GE_CHK_BOOL_RET_STATUS(std::regex_match(device_list_opt, match_result, remove_brackets),
                         PARAM_INVALID, "Invalid logical_device_id: %s", device_list_opt.c_str());

  std::map<std::vector<int32_t>, std::vector<DeviceIndex>> device_id_to_device_indexes;
  for (const auto &device_index_and_device_id : device_index_to_logic_device_id) {
    device_id_to_device_indexes[device_index_and_device_id.second].emplace_back(device_index_and_device_id.first);
  }

  const auto &id_str_list = StringUtils::Split(match_result.str(1U), ',');
  std::vector<int32_t> logic_device_id_list;
  for (const auto &device_id_str : id_str_list) {
    const int32_t kBaseDecimal = 10;
    const auto device_id = static_cast<int32_t>(strtol(device_id_str.c_str(), nullptr, kBaseDecimal));
    std::vector<int32_t> device_mesh_index;
    auto *exec_runtime = ExecutionRuntime::GetInstance();
    GE_CHECK_NOTNULL(exec_runtime);
    GE_ASSERT_SUCCESS(exec_runtime->GetModelDeployer().GetDeviceMeshIndex(device_id, device_mesh_index),
                      "failed to get device mesh index[%d]", device_id);
    const auto &device_indexes = device_id_to_device_indexes[device_mesh_index];
    for (auto &device_index : device_indexes) {
      GE_CHK_BOOL_RET_STATUS(!device_index.indices.empty(),
                             PARAM_INVALID,
                             "Device id [%s] is invalid",
                             ToString(device_mesh_index).c_str());
      partition_state_.AddSelectedDeviceIndex(device_index);
      GELOGI("Add spmd select device = %s", device_index.DebugString().c_str());
    }
  }
  return SUCCESS;
}

Status TensorParallelPartitioner::BuildShardedGraph(ComputeGraphPtr &sharded_root_graph) {
  GE_TRACE_START(BuildShardedGraph);
  if (root_graph_->GetDirectNodesSize() == 0U) {
    GELOGW("Graph is empty, name = %s", root_graph_->GetName().c_str());
    sharded_root_graph = root_graph_;
    return SUCCESS;
  }
  GE_CHK_STATUS_RET(Initialize(), "Failed to initialize partition state, graph name = %s",
                    root_graph_->GetName().c_str());
  GE_CHK_STATUS_RET(DoBuildShardedGraph(*root_graph_), "Failed to build sharded graph, name = %s",
                    root_graph_->GetName().c_str());
  // check future result of multi-thread weight slice
  for (auto &fut : partition_state_.fut_rets) {
    GE_CHK_STATUS_RET_NOLOG(fut.get());
  }
  ShardedGraphBuilder graph_builder(root_graph_, &partition_state_);
  GE_CHK_STATUS_RET(graph_builder.BuildGraph(sharded_root_graph_), "Failed to build sharded graph");
  GE_CHK_STATUS_RET(HandleHcomGroups(), "Failed to handle hcom groups");
  GE_CHK_STATUS_RET(partition_state_.RenameAllEndpointsByGraphName(), "Failed to rename endpoints");
  auto all_endpoints_by_graph = partition_state_.GetAllEndpointsByGraphName();
  GE_ASSERT_TRUE(sharded_root_graph_->SetExtAttr(ATTR_NAME_MODEL_EVENTS, all_endpoints_by_graph),
                 "Failed to set model endpoints attr");
  GE_CHK_STATUS_RET(ClearAttrs(), "Failed to clear graph deployment attrs");
  sharded_root_graph = sharded_root_graph_;
  GE_ASSERT_SUCCESS(tp::TensorParallelUtils::SerializeExtAttrsToShardGraph(sharded_root_graph_),
                    "[Serialize][ExtAttrsToShardGraph] failed, graph = %s", sharded_root_graph_->GetName().c_str());
  GE_COMPILE_TRACE_TIMESTAMP_END(BuildShardedGraph, "BuildShardedGraph");
  GE_DUMP(sharded_root_graph_, "AfterTpPartitionGraph");
  return SUCCESS;
}

Status TensorParallelPartitioner::DoBuildShardedGraph(const ComputeGraph &src_graph, int32_t depth) {
  GE_CHK_BOOL_RET_STATUS(depth > 0, FAILED, "recursive depth limit reached");
  for (const auto &node : src_graph.GetDirectNode()) {
    GE_CHECK_NOTNULL(node);
    GE_CHECK_NOTNULL(node->GetOpDesc());
    GELOGD("[%s] process started", node->GetName().c_str());
    NodeDeployer node_deployer(&partition_state_, node);
    GE_CHK_STATUS_RET(node_deployer.DeployNode(), "[%s] Failed to deploy node", node->GetName().c_str());

    if (node->GetOpDesc()->GetSubgraphInstanceNames().empty()) {
      continue;
    }
    // handle subgraphs
    const auto &subgraph_names = node->GetOpDesc()->GetSubgraphInstanceNames();
    const size_t num_subgraphs = subgraph_names.size();
    for (size_t subgraph_idx = 0U; subgraph_idx < num_subgraphs; ++subgraph_idx) {
      const auto &subgraph_name = subgraph_names[subgraph_idx];
      const auto src_subgraph = root_graph_->GetSubgraph(subgraph_name);
      GE_CHECK_NOTNULL(src_subgraph);
      for (const auto &device_index_and_node : node_deployer.GetDeviceToNode()) {
        const auto &device_index = device_index_and_node.first;
        const auto &tp_node = device_index_and_node.second;
        auto tp_root_graph = GraphUtils::FindRootGraph(tp_node->GetOwnerComputeGraph());
        GE_CHECK_NOTNULL(tp_root_graph);
        const auto &new_subgraph_name = src_subgraph->GetName() + "_" + TensorParallelUtils::ShortKey(device_index);
        const auto &dst_subgraph = MakeShared<ComputeGraph>(new_subgraph_name);
        GE_CHECK_NOTNULL(dst_subgraph);
        dst_subgraph->SetParentNode(tp_node);
        dst_subgraph->SetParentGraph(tp_node->GetOwnerComputeGraph());
        GE_ASSERT_GRAPH_SUCCESS(tp_node->GetOpDesc()->SetSubgraphInstanceName(subgraph_idx, new_subgraph_name),
                                "[Set][SubgraphName] graph:%s, subgraph_idx:%zu", new_subgraph_name.c_str(),
                                subgraph_idx);
        GE_ASSERT_NOTNULL(GetOrCreateShardGraph(root_graph_, sharded_root_graph_));
        (void)sharded_root_graph_->AddSubGraph(dst_subgraph);
        partition_state_.all_graphs_by_device_[device_index][src_subgraph->GetName()] = dst_subgraph;
        GE_ASSERT_TRUE(AttrUtils::SetStr(dst_subgraph, ATTR_NAME_DEVICE_INDEX,
                                         TensorParallelAttrs::ToJson(device_index)));
      }
      GE_CHK_STATUS_RET(DoBuildShardedGraph(*src_subgraph, depth - 1),
                        "Failed to process subgraph: %s, parent node = %s",
                        subgraph_name.c_str(),
                        node->GetName().c_str());
    }
  }
  return SUCCESS;
}

Status TensorParallelPartitioner::HandleHcomGroups() {
  std::map<std::string, std::vector<std::string>> group_name_to_device_ids;
  const auto &hcom_groups = partition_state_.hcom_group_allocator_.GetGroups();
  std::set<DeviceIndex> hcom_devices;
  if (hcom_groups.empty()) {
    GELOGD("hcom_groups is empty.");
  }
  for (const auto &group_name_and_members : hcom_groups) {
    const auto &group_name = group_name_and_members.first;
    std::vector<std::string> device_ids;
    for (const auto &device_index : group_name_and_members.second) {
      std::string device_id;
      GE_CHK_STATUS_RET_NOLOG(ToDeviceIdAndEngine(device_index, device_id));

      device_ids.emplace_back(std::move(device_id));
    }
    group_name_to_device_ids[group_name] = std::move(device_ids);
  }
  GE_CHK_BOOL_RET_STATUS(sharded_root_graph_->SetExtAttr(ATTR_NAME_HCOM_GROUPS, group_name_to_device_ids),
                         FAILED, "Failed to set hcom group attr");
  auto device_mapping =
      root_graph_->GetExtAttr<std::map<DeviceIndex, std::vector<int32_t>>>(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID);
  GE_CHECK_NOTNULL(device_mapping);
  sharded_root_graph_->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, *device_mapping);
  partition_state_.RefreshHcomGroupIndex();
  return SUCCESS;
}

Status TensorParallelPartitioner::ClearAttrs() const {
  for (const auto &node : sharded_root_graph_->GetAllNodes()) {
    GE_CHECK_NOTNULL(node);
    const auto &op_desc = node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    (void) op_desc->DelAttr(ATTR_NAME_TP_RESHARD_ATTR);
  }
  return SUCCESS;
}

Status TensorParallelPartitioner::ToDeviceId(const ComputeGraphPtr &root_graph,
                                             const DeviceIndex &device_index,
                                             std::string &device_id) {
  auto device_mapping =
      root_graph->GetExtAttr<std::map<DeviceIndex, std::vector<int32_t>>>(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID);
  GE_CHECK_NOTNULL(device_mapping, ", Attr %s not set", ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID.c_str());
  auto id_vec = (*device_mapping)[device_index];
  if (id_vec.empty() && device_index.engine_type == PNE_ID_CPU) {
    return SUCCESS;
  }
  GE_CHK_BOOL_RET_STATUS(!id_vec.empty(), PARAM_INVALID,
                         "Device index %s not mapped with logic device device id", device_index.DebugString().c_str());
  const size_t device_id_pos = 2;
  if (device_index.engine_type == PNE_ID_CPU && id_vec.size() > device_id_pos) {
    id_vec[device_id_pos] = -1;
  }
  device_id = std::to_string(id_vec[0U]);
  for (size_t i = 1U; i < id_vec.size(); ++i) {
    device_id += (":" + std::to_string(id_vec[i]));
  }
  GELOGD("device index %s mapped to %s", device_index.DebugString().c_str(), device_id.c_str());
  return SUCCESS;
}

Status TensorParallelPartitioner::ToDeviceIdAndEngine(const DeviceIndex &device_index,
                                                      std::string &device_id_and_engine) const {
  GE_ASSERT_TRUE(!partition_state_.device_index_to_logic_device_id_.empty(),
                 "Attr %s not set",
                 ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID.c_str());
  const auto &id_vec = partition_state_.device_index_to_logic_device_id_[device_index];
  if (id_vec.empty()) {
    return SUCCESS;
  }
  for (const auto &id : id_vec) {
    device_id_and_engine.append(std::to_string(id)).append(":");
  }
  device_id_and_engine.append(device_index.engine_type);
  GELOGD("device index %s mapped to %s", device_index.DebugString().c_str(), device_id_and_engine.c_str());
  return SUCCESS;
}

void TensorParallelPartitioner::AddSelectedDeviceIndices(const std::vector<DeviceIndex> &device_indices) {
  for (const auto &device_index : device_indices) {
    partition_state_.AddSelectedDeviceIndex(device_index);
  }
}

void TensorParallelPartitioner::SetPartitionInParallel(bool partition_in_parallel) {
  partition_state_.partition_in_parallel_ = partition_in_parallel;
}

void TensorParallelPartitioner::SetCacheWeightMap(const std::map<std::string, GeTensor> &weight_map) {
  partition_state_.weight_map_ = weight_map;
}

ShardedGraphBuilder::ShardedGraphBuilder(ComputeGraphPtr root_graph, PartitionState *partition_state)
    : root_graph_(std::move(root_graph)), partition_state_(partition_state) {
}

std::unique_ptr<DeviceIndex> ShardedGraphBuilder::GetSelectedDevice() {
  // todo spmd
  return nullptr;
}

Status ShardedGraphBuilder::RemoveRedundantSubgraphs(const NodePtr &root_netoutput) {
  for (const auto &node : sharded_root_graph_->GetDirectNode()) {
    if (node -> GetType() != PARTITIONEDCALL) {
      continue;
    }
    const auto &subgraph = NodeUtils::GetSubgraph(*node, 0U);
    bool is_redundant = false;
    GE_CHK_STATUS_RET_NOLOG(RemoveRedundantSubgraph(subgraph, node, root_netoutput, is_redundant));
    if (is_redundant) {
      GE_CHK_STATUS_RET_NOLOG(sharded_root_graph_->RemoveNode(node));
      GE_CHK_STATUS_RET_NOLOG(sharded_root_graph_->RemoveSubGraph(subgraph));
      GELOGI("Success to remove redundant subgraph:%s", subgraph->GetName().c_str());
    }
  }
  return SUCCESS;
}

Status ShardedGraphBuilder::RemoveRedundantSubgraph(const ComputeGraphPtr &subgraph, const NodePtr &partitioned_call,
                                                    const NodePtr &root_netoutput, bool &is_redundant) {
  NodePtr netoutput;
  GE_ASSERT_NOTNULL(subgraph);
  for (const auto &node : subgraph->GetDirectNode()) {
    const auto &node_type = node->GetType();
    if (node_type != DATA && node_type != NETOUTPUT) {
      is_redundant = false;
      return SUCCESS;
    }
    if (node_type == NETOUTPUT) {
      netoutput = node;
    }
  }
  is_redundant = true;
  for (const auto &netoutput_in_data_anchor : netoutput->GetAllInDataAnchors()) {
    const auto &peer_data_out_anchor = netoutput_in_data_anchor->GetPeerOutAnchor();
    if (peer_data_out_anchor == nullptr) {
      continue;
    }
    const auto &peer_data_node = peer_data_out_anchor->GetOwnerNode();
    GE_CHECK_NOTNULL(peer_data_node);
    const auto &peer_data_node_op_desc = peer_data_node->GetOpDesc();
    GE_CHECK_NOTNULL(peer_data_node_op_desc);
    int32_t in_index;
    (void) AttrUtils::GetInt(peer_data_node_op_desc, ATTR_NAME_PARENT_NODE_INDEX, in_index);
    const auto &netoutput_op_desc = netoutput->GetOpDesc();
    GE_CHECK_NOTNULL(netoutput_op_desc);
    const auto &netoutput_tensor_desc = netoutput_op_desc->GetInputDescPtr(netoutput_in_data_anchor->GetIdx());
    GE_CHECK_NOTNULL(netoutput_tensor_desc);
    int32_t out_index;
    (void) AttrUtils::GetInt(netoutput_tensor_desc, ATTR_NAME_PARENT_NODE_INDEX, out_index);
    const auto &pc_in_data_anchor = partitioned_call->GetInDataAnchor(in_index);
    const auto &peer_out_anchor = pc_in_data_anchor->GetPeerOutAnchor();
    const auto &pc_out_data_anchor = partitioned_call->GetOutDataAnchor(out_index);
    const auto &peer_in_anchor = pc_out_data_anchor->GetFirstPeerAnchor();
    GE_CHK_STATUS_RET_NOLOG(GraphUtils::RemoveEdge(pc_out_data_anchor, peer_in_anchor));
    GE_CHK_STATUS_RET_NOLOG(GraphUtils::AddEdge(peer_out_anchor, peer_in_anchor));
    const auto &peer_in_node = peer_in_anchor->GetOwnerNode();
    if (peer_in_node == root_netoutput) {
      GE_CHK_STATUS_RET_NOLOG(GraphUtils::MoveInCtrlEdges(partitioned_call, root_netoutput));
    }
  }
  for (const auto &in_data_anchor : partitioned_call->GetAllInDataAnchors()) {
    const auto &peer_data_out_anchor = in_data_anchor->GetPeerOutAnchor();
    if (peer_data_out_anchor == nullptr) {
      continue;
    }
    GE_CHK_STATUS_RET_NOLOG(GraphUtils::RemoveEdge(in_data_anchor, peer_data_out_anchor));
  }
  return SUCCESS;
}

void ShardedGraphBuilder::SetHostGraphVarPlacement(const ComputeGraphPtr &graph, const std::string &engine_type) {
  if (engine_type != PNE_ID_CPU) {
    return;
  }
  for (auto &node : graph->GetAllNodes()) {
    if ((node->GetType() == ge::VARIABLE) ||
        (node->GetType() == ge::VARIABLEV2) ||
        (node->GetType() == ge::CONSTANTOP)) {
      (void)AttrUtils::SetStr(node->GetOpDesc(), ATTR_VARIABLE_PLACEMENT, "host");
      GELOGD("Set node[%s] attr[%s] to host", node->GetName().c_str(), ATTR_VARIABLE_PLACEMENT.c_str());
    }
  }
}

Status ShardedGraphBuilder::BuildGraph(ComputeGraphPtr &sharded_root_graph) {
  sharded_root_graph_ = GetOrCreateShardGraph(root_graph_, sharded_root_graph);
  GE_ASSERT_NOTNULL(sharded_root_graph_);
  std::string session_graph_id;
  (void) AttrUtils::GetStr(root_graph_, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
  auto *device_mapping =
      root_graph_->GetExtAttr<std::map<DeviceIndex, std::vector<int32_t>>>(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID);
  GE_CHECK_NOTNULL(device_mapping, ", Attr %s not set", ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID.c_str());
  GELOGD("[%s] session graph id = %s", root_graph_->GetName().c_str(), session_graph_id.c_str());
  const auto &filter_by_device = GetSelectedDevice();
  for (const auto &name_and_graphs : partition_state_->GetRootGraphs()) {
    for (const auto &device_and_graph : name_and_graphs.second) {
      const auto &device_index = device_and_graph.first;
      if ((filter_by_device != nullptr) && (*filter_by_device != device_index)) {
        GELOGD("SPMD mode enabled, skip device: %s", device_index.DebugString().c_str());
        continue;
      }
      const auto &graph = device_and_graph.second;
      std::string device_id;
      GE_ASSERT_TRUE(graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, *device_mapping));
      GE_CHK_STATUS_RET_NOLOG(TensorParallelPartitioner::ToDeviceId(root_graph_, device_index, device_id));
      GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(graph, ATTR_NAME_LOGIC_DEV_ID, device_id),
                             FAILED, "[%s] Failed to set attr %s",
                             graph->GetName().c_str(), ATTR_NAME_LOGIC_DEV_ID.c_str());
      sharded_root_graph_->AddSubGraph(graph);
      (void)AttrUtils::SetStr(graph, ATTR_NAME_PROCESS_NODE_ENGINE_ID, device_index.engine_type);
      SetHostGraphVarPlacement(graph, device_index.engine_type);
      GELOGD("Add subgraph: %s", graph->GetName().c_str());
      graph->SetGraphID(root_graph_->GetGraphID());
      NodePtr parent_node;
      GE_CHK_STATUS_RET_NOLOG(WrapWithPartitionedCall(graph, device_index, parent_node));
      GE_CHK_STATUS_RET_NOLOG(partition_state_->AddCtrlEdgeFromOrphanNodesToNetOutput(graph, device_index));
    }
  }
  for (const auto &subgraph : sharded_root_graph_->GetAllSubgraphs()) {
    (void) AttrUtils::SetStr(subgraph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
  }
  auto netoutput_node = GetOrCreateNetOutput();
  GE_CHECK_NOTNULL(netoutput_node);
  for (const auto &pc_node : nodes_to_add_control_edge_) {
    GE_CHK_GRAPH_STATUS_RET(pc_node->GetOutControlAnchor()->LinkTo(netoutput_node->GetInControlAnchor()));
  }
  GE_CHK_STATUS_RET(RemoveRedundantSubgraphs(netoutput_node),
                    "Failed to remove redundant subgraph, root graph:%s", sharded_root_graph_->GetName().c_str());
  sharded_root_graph_->TopologicalSorting();
  (void) AttrUtils::SetBool(sharded_root_graph_, ATTR_NAME_PARALLEL_SHARDED, true);
  sharded_root_graph = sharded_root_graph_;
  return SUCCESS;
}

Status ShardedGraphBuilder::HandlePldsWithData(std::vector<NodePtr> &place_holders, const int32_t data_index,
                                               const ComputeGraphPtr &subgraph) {
  // handle with plds nodes, to create the data for subgraph
  int32_t index = data_index;
  for (const auto &place_holder_node : place_holders) {
    GELOGD("place_holders: %s", place_holder_node->GetName().c_str());
    OpDescPtr data_op_desc = nullptr;
    GE_CHK_STATUS_RET(CreateOpDesc((DATA_TYPE + std::to_string(index)), DATA, data_op_desc));
    const auto pld_out_tensor = place_holder_node->GetOpDesc()->MutableOutputDesc(0);
    GE_ASSERT_NOTNULL(pld_out_tensor);
    GE_ASSERT_GRAPH_SUCCESS(data_op_desc->UpdateInputDesc(0U, *pld_out_tensor),
                            "[Update][OutputDesc] failed, data_op[%s]", data_op_desc->GetName().c_str());
    (void)AttrUtils::SetInt(data_op_desc, ATTR_NAME_INDEX, index++);
    auto data_node = subgraph->AddNode(data_op_desc);
    // replace place_holder with data_node
    GE_CHK_GRAPH_STATUS_RET(GraphUtils::ReplaceNodeAnchors(data_node, place_holder_node, {}, {0}));
    subgraph->RemoveNode(place_holder_node);
  }
  return SUCCESS;
}

Status ShardedGraphBuilder::ReplacePlaceHolderWithData(const ComputeGraphPtr &subgraph,
                                                       const std::vector<NodePtr> &placeholders,
                                                       const OpDescPtr &partitioned_call_op,
                                                       const int32_t parent_data_index) {
  auto data_index = parent_data_index;
  for (const auto &place_holder : placeholders) {
    const auto &place_holder_op = place_holder->GetOpDesc();
    GE_CHECK_NOTNULL(place_holder_op);
    const auto &place_holder_output_tensor = place_holder_op->GetOutputDesc(0U);
    auto data_op = MakeShared<OpDesc>(DATA_TYPE + std::to_string(data_index), DATA);
    GE_CHECK_NOTNULL(data_op);
    for (auto &attr : place_holder_op->GetAllAttrs()) {
      data_op->SetAttr(attr.first, attr.second);
    }
    if (place_holder->GetInControlNodesSize() == 0U) {
      partitioned_call_op->AddInputDesc(place_holder_output_tensor);
      (void) AttrUtils::SetInt(data_op, ATTR_NAME_INDEX, data_index);
      (void) AttrUtils::SetInt(data_op, ATTR_NAME_PARENT_NODE_INDEX, data_index);
      ++data_index;
    }
    data_op->AddInputDesc(place_holder_output_tensor);
    data_op->AddOutputDesc(place_holder_output_tensor);
    auto data_node = subgraph->AddNode(data_op);
    GE_CHECK_NOTNULL(data_node);
    GE_CHK_STATUS_RET_NOLOG(GraphUtils::ReplaceNodeAnchors(data_node, place_holder, {0}, {0}));
    GE_CHK_STATUS_RET_NOLOG(subgraph->RemoveNode(place_holder));
  }
  GELOGD("Success to replace PlaceHolder with Data, graph name:%s", subgraph->GetName().c_str());
  return SUCCESS;
}

Status ShardedGraphBuilder::ReplaceEndsWithNetOutput(const ComputeGraphPtr &subgraph,
                                                     const OpDescPtr &partitioned_call_op,
                                                     std::vector<NodePtr> &ends) {
  auto netoutput = subgraph->FindFirstNodeMatchType(NETOUTPUT);
  if (netoutput != nullptr || ends.empty()) {
    return SUCCESS;
  }
  auto netoutput_op = MakeShared<OpDesc>("Subgraph_" + NODE_NAME_NET_OUTPUT, NETOUTPUT);
  GE_CHECK_NOTNULL(netoutput_op);
  for (const auto &end_node : ends) {
    const auto &end_op = end_node->GetOpDesc();
    GE_CHECK_NOTNULL(end_op);
    const auto &end_input_tensor = end_op->GetInputDesc(0U);
    netoutput_op->AddInputDesc(end_input_tensor);
    netoutput_op->AddOutputDesc(end_input_tensor);
    partitioned_call_op->AddOutputDesc(end_input_tensor);
  }
  netoutput = subgraph->AddNode(netoutput_op);
  GE_CHECK_NOTNULL(netoutput);
  int32_t netoutput_index = 0;
  for (auto &end_node : ends) {
    GE_ASSERT_NOTNULL(end_node);
    const auto &end_node_in1 = end_node->GetInDataAnchor(0U);
    GE_ASSERT_NOTNULL(end_node_in1);
    const auto &peer_output_anchor = end_node_in1->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(peer_output_anchor);
    const auto &src_node = peer_output_anchor->GetOwnerNode();
    GE_CHECK_NOTNULL(src_node);
    const auto &netoutput_in_anchor = netoutput->GetInDataAnchor(netoutput_index);
    GE_CHK_STATUS_RET_NOLOG(GraphUtils::AddEdge(peer_output_anchor, netoutput_in_anchor));
    const auto &input_tensor_desc = netoutput_op->MutableInputDesc(netoutput_index);
    const auto &output_tensor_desc = netoutput_op->MutableOutputDesc(netoutput_index);
    (void) AttrUtils::SetInt(input_tensor_desc, ATTR_NAME_PARENT_NODE_INDEX, netoutput_index);
    (void) AttrUtils::SetInt(output_tensor_desc, ATTR_NAME_PARENT_NODE_INDEX, netoutput_index);
    GE_ASSERT_NOTNULL(end_node->GetOutDataAnchor(0U));
    const auto &end_output_peer_in_anchor = end_node->GetOutDataAnchor(0U)->GetFirstPeerAnchor();
    if (end_output_peer_in_anchor != nullptr) {
      const auto &netoutput_out_anchor = netoutput->GetOutDataAnchor(netoutput_index);
      GE_CHK_STATUS_RET_NOLOG(GraphUtils::RemoveEdge(end_node->GetOutDataAnchor(0U), end_output_peer_in_anchor));
      GE_CHK_STATUS_RET_NOLOG(GraphUtils::AddEdge(netoutput_out_anchor, end_output_peer_in_anchor));
    }
    GE_CHK_STATUS_RET_NOLOG(GraphUtils::MoveOutCtrlEdges(end_node, netoutput));
    GE_CHK_STATUS_RET_NOLOG(subgraph->RemoveNode(end_node));
    ++netoutput_index;
  }
  GELOGD("Success to replace Ends with NetOutput, graph name:%s", subgraph->GetName().c_str());
  return SUCCESS;
}

Status ShardedGraphBuilder::LinkToRootGroupNetOutput(const NodePtr &partitioned_call, bool link_data_anchor) {
  const auto &partitioned_call_op = partitioned_call->GetOpDesc();
  GE_CHECK_NOTNULL(partitioned_call_op);
  auto num_outputs = static_cast<int32_t>(partitioned_call_op->GetOutputsSize());
  if ((!link_data_anchor) || num_outputs == 0) {
    nodes_to_add_control_edge_.emplace_back(partitioned_call);
  } else {
    for (int32_t i = 0; i < num_outputs; ++i) {
      auto src_anchor = partitioned_call->GetOutDataAnchor(i);
      GE_CHK_GRAPH_STATUS_RET(GraphUtils::AddEdge(src_anchor, netoutput_node_->GetInDataAnchor(i)),
                              "Failed to link anchor to NetOutput");
    }
  }
  return SUCCESS;
}

Status ShardedGraphBuilder::CreateOpDesc(const std::string &op_name, const std::string &op_type, OpDescPtr &op_desc) {
  auto node_op = ge::OperatorFactory::CreateOperator(op_name.c_str(), op_type.c_str());
  GE_CHK_BOOL_RET_STATUS(!node_op.IsEmpty(), FAILED, "get op from OperatorFactory fail. opType: %s", op_type.c_str());
  GELOGD("get op from OperatorFactory success. opType: %s", op_type.c_str());
  op_desc = ge::OpDescUtils::GetOpDescFromOperator(node_op);
  GE_CHECK_NOTNULL(op_desc, "Filed to GetOpDescFromOperator");
  GELOGD("CreateOpDesc to GetOpDescFromOperator");
  return SUCCESS;
}

Status ShardedGraphBuilder::LinkSendRecvWithControlEdge(const ComputeGraphPtr &subgraph) const {
  // link the controll edge
  std::vector<ComputeGraphPtr> subgraphs;
  GE_ASSERT_SUCCESS(GraphUtils::GetSubgraphsRecursively(subgraph, subgraphs),
                    "GetSubgraphsRecursively failed, subgraph = %s.", subgraph->GetName().c_str());
  subgraphs.emplace_back(subgraph);
  for (const auto &graph : subgraphs) {
    GELOGD("Begin to link send/recv control for graph:%s ", graph->GetName().c_str());
    auto graph_netoutput = graph->FindFirstNodeMatchType(NETOUTPUT);
    const auto send_nodes_iter = partition_state_->subgraph_name_to_send_nodes.find(graph->GetName());
    NodePtr last_send_node = nullptr;
    NodePtr first_recv_node = nullptr;
    if ((send_nodes_iter != partition_state_->subgraph_name_to_send_nodes.cend()) &&
        (!send_nodes_iter->second.empty())) {
      const auto send_nodes = send_nodes_iter->second;
      for (size_t i = 0; i < (send_nodes.size() - 1); i++) {
        GE_CHECK_NOTNULL(send_nodes[i]);
        send_nodes[i]->GetOutControlAnchor()->LinkTo(send_nodes[i + 1UL]->GetInControlAnchor());
      }
      if (graph_netoutput != nullptr) {
        last_send_node = send_nodes[send_nodes.size() - 1UL];
        last_send_node->GetOutControlAnchor()->LinkTo(graph_netoutput->GetInControlAnchor());
        GELOGD("link send node:[%s] to netoutput:[%s].", last_send_node->GetName().c_str(),
               graph_netoutput->GetName().c_str());
      }
    }

    const auto recv_nodes_iter = partition_state_->subgraph_name_to_recv_nodes.find(graph->GetName());
    if ((recv_nodes_iter != partition_state_->subgraph_name_to_recv_nodes.cend()) &&
        (!recv_nodes_iter->second.empty())) {
      const auto &recv_nodes = recv_nodes_iter->second;
      for (size_t i = 0UL; i < (recv_nodes.size() - 1UL); i++) {
        GE_CHECK_NOTNULL(recv_nodes[i]);
        recv_nodes[i]->GetOutControlAnchor()->LinkTo(recv_nodes[i + 1UL]->GetInControlAnchor());
      }
      if (!recv_nodes.empty()) {
        first_recv_node = recv_nodes[0];
      }
    }
    if ((first_recv_node != nullptr) && (last_send_node != nullptr)) {
      GE_CHK_GRAPH_STATUS_RET(last_send_node->GetOutControlAnchor()->LinkTo(first_recv_node->GetInControlAnchor()),
                              "Failed to link control anchor from %s->%s", last_send_node->GetNamePtr(),
                              first_recv_node->GetNamePtr());
    }
  }
  return SUCCESS;
}

Status ShardedGraphBuilder::LinkToRootGroupData(const NodePtr &partitioned_call,
                                                const std::map<int32_t, NodePtr> &root_data_nodes) {
  for (const auto &index_and_root_data : root_data_nodes) {
    const auto index = index_and_root_data.first;
    const auto &data_node = index_and_root_data.second;
    GE_CHK_GRAPH_STATUS_RET(GraphUtils::AddEdge(data_node->GetOutDataAnchor(0),
                                                partitioned_call->GetInDataAnchor(index)),
                            "Failed to link Data anchor to PartitionedCall");
  }
  return SUCCESS;
}

Status ShardedGraphBuilder::HandleNetOutPutInputTensorDesc(std::vector<NodePtr> &ends, const ComputeGraphPtr &subgraph,
                                                           OpDescPtr &netoutput_op, NodePtr &netoutput,
                                                           int32_t &netoutput_index) {
  for (const auto &end_node : ends) {
    const auto &end_input_tensor = end_node->GetOpDesc()->GetInputDesc(0U);
    netoutput_op->AddInputDesc(end_input_tensor);
  }
  // 将netoutput入图
  netoutput = subgraph->AddNode(netoutput_op);
  // 将end节点的输入节点的output_data_anchor链接到netoutput对应的anchor上
  for (const auto &end_node : ends) {
    const auto &end_input_data_anchor = end_node->GetInDataAnchor(0U);
    GE_CHECK_NOTNULL(end_input_data_anchor);
    const auto &peer_output_anhcor = end_input_data_anchor->GetFirstPeerAnchor();
    GE_CHECK_NOTNULL(peer_output_anhcor);
    const auto &pre_node_of_end_node = peer_output_anhcor->GetOwnerNode();
    GE_CHECK_NOTNULL(pre_node_of_end_node);
    const int32_t peer_output_idx = peer_output_anhcor->GetIdx();
    // 更新对端节点到netoutput的链接信息
    GE_ASSERT_NOTNULL(netoutput);
    pre_node_of_end_node->GetOutDataAnchor(peer_output_idx)->LinkTo(netoutput->GetInDataAnchor(netoutput_index++));
    subgraph->RemoveNode(end_node);
  }
  return SUCCESS;
}

Status ShardedGraphBuilder::LinkToPartitionedCallInput(NodePtr &node, NodePtr &partitioned_call) {
  GE_CHK_STATUS_RET_NOLOG(GraphUtils::MoveOutCtrlEdges(node, partitioned_call));
  for (const auto &out_anchor : node->GetAllOutDataAnchors()) {
    GE_CHECK_NOTNULL(out_anchor);
    const auto &op_desc = node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    const auto &output_tensor_desc = op_desc->GetOutputDescPtr(out_anchor->GetIdx());
    GE_CHECK_NOTNULL(output_tensor_desc);
    uint32_t parent_index = 0;
    (void) AttrUtils::GetInt(output_tensor_desc, ATTR_NAME_PARENT_NODE_INDEX, parent_index);
    const auto &pc_op_desc = partitioned_call->GetOpDesc();
    GE_CHECK_NOTNULL(pc_op_desc);
    GE_CHK_BOOL_RET_STATUS_NOLOG(parent_index < pc_op_desc->GetOutputsSize(), FAILED);
    const auto &pc_out_anchor = partitioned_call->GetOutDataAnchor(parent_index);
    for (const auto &peer_in_anchor : out_anchor->GetPeerInDataAnchors()) {
      if (peer_in_anchor != nullptr) {
        GE_CHK_STATUS_RET_NOLOG(GraphUtils::RemoveEdge(out_anchor, peer_in_anchor));
        GE_CHK_STATUS_RET_NOLOG(GraphUtils::AddEdge(pc_out_anchor, peer_in_anchor));
      }
    }
  }
  return SUCCESS;
}

Status ShardedGraphBuilder::HandleEndsWithNetOutPut(const ComputeGraphPtr &subgraph, std::vector<NodePtr> &ends) {
  // handle with ends nodes, if netoutput is nullptr, then to create the netoutput of partitionedcall
  int32_t netoutput_index = 0;
  if (!ends.empty()) {
    auto netoutput = subgraph->FindFirstNodeMatchType(NETOUTPUT);
    if (netoutput != nullptr) {
      // 新创建一个 net output，并添加input_tensors
      GELOGD("subgraph: %s, netoutput != nullptr.", subgraph->GetName().c_str());
      auto netoutput_cp_op = OpDescUtils::CopyOpDesc(netoutput->GetOpDesc());
      NodePtr new_netoutput;
      // net output index：原有inputDataAnchor的个数
      netoutput_index = netoutput->GetAllInDataAnchorsSize();
      GE_CHK_STATUS_RET(
          HandleNetOutPutInputTensorDesc(ends, subgraph, netoutput_cp_op, new_netoutput, netoutput_index));
      // replace the net output with new net output
      std::vector<int32_t> inputs_map;
      std::vector<int32_t> outputs_map;
      for (size_t i = 0; i < netoutput->GetAllInDataAnchorsSize(); i++) {
        inputs_map.emplace_back(i);
      }
      for (size_t i = 0; i < netoutput->GetAllOutDataAnchorsSize(); i++) {
        outputs_map.emplace_back(i);
      }
      GE_ASSERT_NOTNULL(new_netoutput);
      GELOGD("new net output input_size: %u, net output input_size: %u", new_netoutput->GetAllInDataAnchorsSize(),
             netoutput->GetAllInDataAnchorsSize());
      GE_CHK_GRAPH_STATUS_RET(GraphUtils::ReplaceNodeAnchors(new_netoutput, netoutput, inputs_map, outputs_map));
      subgraph->RemoveNode(netoutput);
    } else {
      GELOGD("subgraph: %s, net output == nullptr", subgraph->GetName().c_str());
      auto net_output_op = MakeShared<OpDesc>("Subgraph_" + NODE_NAME_NET_OUTPUT, NETOUTPUT);
      GE_CHK_STATUS_RET(HandleNetOutPutInputTensorDesc(ends, subgraph, net_output_op, netoutput, netoutput_index));
    }
  }
  return SUCCESS;
}

Status ShardedGraphBuilder::LinkToPartitionedCallOutput(const ComputeGraphPtr &subgraph,
                                                        const NodePtr &node,
                                                        const NodePtr &partitioned_call) {
  GE_CHK_STATUS_RET_NOLOG(GraphUtils::MoveInCtrlEdges(node, partitioned_call));
  const auto &node_out_anchor = node->GetOutDataAnchor(0);
  GE_CHECK_NOTNULL(node_out_anchor);
  if (node_out_anchor->GetPeerInDataNodesSize() == 0U) {
    GE_CHK_STATUS_RET_NOLOG(subgraph->RemoveNode(node));
    return SUCCESS;
  }
  const auto &node_in_anchor = node->GetInDataAnchor(0);
  GE_CHECK_NOTNULL(node_in_anchor);
  const auto &peer_out_anchor = node_in_anchor->GetPeerOutAnchor();
  if (peer_out_anchor != nullptr) {
    uint32_t parent_index = 0;
    const auto &op_desc = node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    (void) AttrUtils::GetInt(op_desc, ATTR_NAME_PARENT_NODE_INDEX, parent_index);
    const auto &pc_op_desc = partitioned_call->GetOpDesc();
    GE_CHECK_NOTNULL(pc_op_desc);
    GE_CHK_BOOL_RET_STATUS(parent_index < pc_op_desc->GetAllInputsSize(), FAILED,
                           "Input index[%u] is out of range, node:%s",
                           parent_index, partitioned_call->GetName().c_str());
    const auto &pc_in_anchor = partitioned_call->GetInDataAnchor(parent_index);
    GE_CHK_STATUS_RET_NOLOG(GraphUtils::RemoveEdge(peer_out_anchor, node_in_anchor));
    GE_CHK_STATUS_RET_NOLOG(GraphUtils::AddEdge(peer_out_anchor, pc_in_anchor));
  }
  return SUCCESS;
}

Status ShardedGraphBuilder::HandlePartitionedCallInputs(const NodePtr &partitioned_call,
                                                        const ComputeGraphPtr &subgraph,
                                                        const std::map<int32_t, NodePtr> &root_data_nodes,
                                                        bool link_to_root_data) {
  if (link_to_root_data) {
    GE_CHK_STATUS_RET_NOLOG(LinkToRootGroupData(partitioned_call, root_data_nodes));
    return SUCCESS;
  }
  for (const auto &node : subgraph->GetDirectNode()) {
    if (node->GetType() != DATA) {
      continue;
    }
    GE_CHK_STATUS_RET_NOLOG(LinkToPartitionedCallOutput(subgraph, node, partitioned_call));
  }
  return SUCCESS;
}

Status ShardedGraphBuilder::HandlePartitionedCallOutputs(const ComputeGraphPtr &subgraph,
                                                         bool link_to_root_netoutput,
                                                         bool link_data_anchor,
                                                         NodePtr &partitioned_call) {
  if (link_to_root_netoutput) {
    GE_CHK_STATUS_RET_NOLOG(LinkToRootGroupNetOutput(partitioned_call, link_data_anchor));
    return SUCCESS;
  }
  auto netoutput = subgraph->FindFirstNodeMatchType(NETOUTPUT);
  if (netoutput != nullptr) {
    GE_CHK_STATUS_RET_NOLOG(LinkToPartitionedCallInput(netoutput, partitioned_call));
  }
  return SUCCESS;
}

void ShardedGraphBuilder::GetAndSortEndpoints(const ComputeGraphPtr &subgraph,
                                              std::vector<NodePtr> &place_holders,
                                              std::vector<NodePtr> &ends) {
  for (const auto &node : subgraph->GetDirectNode()) {
    const auto op_type = node->GetType();
    const auto &op_desc = node->GetOpDesc();
    if (op_type == PLACEHOLDER) {
      place_holders.emplace_back(node);
    } else if (op_type == END) {
      ends.emplace_back(node);
    }
  }

  // sorting
  auto ordered_index_id_compare = [](const NodePtr &node_0, const NodePtr &node_1) {
    int node_0_index_id = 0, node_1_index_id = 0;
    (void)AttrUtils::GetInt(node_0->GetOpDesc(), kHcomOrderedIndexId, node_0_index_id);
    (void)AttrUtils::GetInt(node_1->GetOpDesc(), kHcomOrderedIndexId, node_1_index_id);
    return node_0_index_id < node_1_index_id;
  };
  GELOGD("size of place_holders = %zu.", place_holders.size());
  GELOGD("size of ends = %zu.", ends.size());
  std::sort(place_holders.begin(), place_holders.end(), ordered_index_id_compare);
  std::sort(ends.begin(), ends.end(), ordered_index_id_compare);
}

Status ShardedGraphBuilder::LinkPartitionedCallEdges(const ComputeGraphPtr &subgraph, const OpDescPtr &pc_op,
                                                     const std::map<int32_t, NodePtr> &root_data_nodes,
                                                     const bool link_data_anchor, NodePtr &out_node) {
  out_node = sharded_root_graph_->AddNode(pc_op);
  GE_ASSERT_NOTNULL(out_node);
  std::string engine_type = PNE_ID_NPU;
  (void)AttrUtils::GetStr(subgraph, ATTR_NAME_PROCESS_NODE_ENGINE_ID, engine_type);
  GE_ASSERT_TRUE(AttrUtils::SetStr(out_node->GetOpDesc(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, engine_type));
  GE_ASSERT_SUCCESS(LinkToRootGroupData(out_node, root_data_nodes));
  return LinkToRootGroupNetOutput(out_node, link_data_anchor);
}

void ShardedGraphBuilder::RegisterSubgraphToWrappedNode(const ComputeGraphPtr &subgraph,
                                                        const NodePtr &out_node) const {
  const auto &pc_op = out_node->GetOpDesc();
  pc_op->RegisterSubgraphIrName("f", SubgraphType::kStatic);
  pc_op->AddSubgraphName(subgraph->GetName());
  pc_op->SetSubgraphInstanceName(0, subgraph->GetName());
  subgraph->SetParentGraph(sharded_root_graph_);
  subgraph->SetParentNode(out_node);
}

void ShardedGraphBuilder::MakeSureHasNetOutputNode(const DeviceIndex &device_index,
                                                   const ComputeGraphPtr &subgraph) const {
  auto netoutput = subgraph->FindFirstNodeMatchType(NETOUTPUT);
  if ((netoutput == nullptr) && (partition_state_->GetOrphanNodesNameByDevice().count(device_index) != 0)) {
    auto net_output_op = MakeShared<OpDesc>("Subgraph_" + NODE_NAME_NET_OUTPUT, NETOUTPUT);
    netoutput = subgraph->AddNode(net_output_op);
  }
}

Status ShardedGraphBuilder::WrapWithPartitionedCall(const ComputeGraphPtr &subgraph,
                                                    const DeviceIndex &device_index,
                                                    NodePtr &out_node) {
  auto pc_op = MakeShared<OpDesc>(subgraph->GetName(), PARTITIONEDCALL);
  GE_CHECK_NOTNULL(pc_op);
  int32_t data_index = 0;
  std::map<int32_t, NodePtr> root_data_nodes;
  bool link_data_anchor = true;
  bool link_to_root_data = false;
  bool link_to_root_netoutput = false;
  for (const auto &node : subgraph->GetDirectNode()) {
    const auto &op_type = node->GetType();
    const auto &op_desc = node->GetOpDesc();
    if (op_type == DATA) {
      link_to_root_data = true;
      GE_CHK_STATUS_RET(HandleSubgraphData(op_desc, pc_op, data_index, root_data_nodes[data_index]),
                        "Failed to handle data node %s in graph %s", op_desc->GetName().c_str(),
                        subgraph->GetName().c_str());
      ++data_index;
    } else if (op_type == NETOUTPUT) {
      link_to_root_netoutput = true;
      GE_CHK_STATUS_RET_NOLOG(HandleSubgraphNetOutput(op_desc, pc_op));
      if (netoutput_node_ == nullptr) {
        GE_CHK_STATUS_RET_NOLOG(AddRootGroupNetOutput(pc_op));
      } else {
        link_data_anchor = false;  // only link one of the subgraphs
      }
    } else {
      // do nothing
    }
  }
  // GetAndSortEndpoints, contain the place_holders and ends
  std::vector<NodePtr> place_holders;
  std::vector<NodePtr> ends;
  GetAndSortEndpoints(subgraph, place_holders, ends);
  if (TensorParallelUtils::IsConnectedViaQueue()) {
    GE_CHK_STATUS_RET_NOLOG(ReplacePlaceHolderWithData(subgraph, place_holders, pc_op, data_index));
    GE_CHK_STATUS_RET_NOLOG(ReplaceEndsWithNetOutput(subgraph, pc_op, ends));
    out_node = sharded_root_graph_->AddNode(pc_op);
    GE_CHECK_NOTNULL(out_node);
    GE_CHK_STATUS_RET_NOLOG(HandlePartitionedCallInputs(out_node, subgraph, root_data_nodes, link_to_root_data));
    GE_CHK_STATUS_RET_NOLOG(
        HandlePartitionedCallOutputs(subgraph, link_to_root_netoutput, link_data_anchor, out_node));
    RegisterSubgraphToWrappedNode(subgraph, out_node);
  } else {
    GE_CHK_STATUS_RET_NOLOG(HandlePldsWithData(place_holders, data_index, subgraph));
    GE_CHK_STATUS_RET(HandleEndsWithNetOutPut(subgraph, ends));
    MakeSureHasNetOutputNode(device_index, subgraph);
    GE_ASSERT_SUCCESS(LinkPartitionedCallEdges(subgraph, pc_op, root_data_nodes, link_data_anchor, out_node));
    RegisterSubgraphToWrappedNode(subgraph, out_node);
    // link the control edge for hccl op
    GE_ASSERT_SUCCESS(LinkSendRecvWithControlEdge(subgraph));
  }
  (void)AttrUtils::SetStr(out_node->GetOpDesc(), ATTR_NAME_DEVICE_INDEX, TensorParallelAttrs::ToJson(device_index));
  return SUCCESS;
}

Status ShardedGraphBuilder::HandleSubgraphData(const OpDescPtr &data_op,
                                               const OpDescPtr &partitioned_call_op,
                                               uint32_t parent_data_index,
                                               NodePtr &root_data_node) {
  uint32_t data_index = UINT32_MAX;
  if (AttrUtils::HasAttr(data_op, ATTR_NAME_INDEX)) {
    GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(data_op, ATTR_NAME_INDEX, data_index), FAILED,
                           "Failed to get attr index, node = %s", data_op->GetName().c_str());
  } else {
    GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(data_op, ATTR_NAME_PARENT_NODE_INDEX, data_index), FAILED,
                           "Failed to get parent attr index, node = %s", data_op->GetName().c_str());
  }
  root_data_node = index_to_data_nodes_[data_index];
  if (root_data_node == nullptr) {
    auto root_data_op = OpDescUtils::CopyOpDesc(data_op);
    GE_CHECK_NOTNULL(root_data_op);
    root_data_node = sharded_root_graph_->AddNode(root_data_op);
    GE_CHECK_NOTNULL(root_data_node);
    index_to_data_nodes_[data_index] = root_data_node;
    GELOGD("Root data node created, index = %u, name = %s", data_index, root_data_node->GetName().c_str());
  } else {
    GELOGD("Root data node already created, index = %u, name = %s", data_index, root_data_node->GetName().c_str());
    GE_CHK_BOOL_RET_STATUS(data_op->GetOutputDesc(0) == root_data_node->GetOpDesc()->GetOutputDesc(0),
                           FAILED, "tensor desc mismatch prev data node, index = %u, current node = %s",
                           data_index, data_op->GetName().c_str());
  }
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(data_op, ATTR_NAME_PARENT_NODE_INDEX, parent_data_index),
                         FAILED, "Failed to set attr parent index, node = %s", data_op->GetName().c_str());
  auto tensor_desc = data_op->GetOutputDescPtr(0U);
  GE_CHECK_NOTNULL(tensor_desc);
  partitioned_call_op->AddInputDesc(*tensor_desc);
  return SUCCESS;
}

Status ShardedGraphBuilder::HandleSubgraphNetOutput(const OpDescPtr &op_desc, const OpDescPtr &partitioned_call_op) {
  uint32_t output_index = 0U;
  for (const auto &tensor_desc : op_desc->GetAllInputsDescPtr()) {
    GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(tensor_desc, ATTR_NAME_PARENT_NODE_INDEX, output_index), FAILED,
                           "Failed to set attr parent index, node = %s", op_desc->GetName().c_str());
    partitioned_call_op->AddOutputDesc(*tensor_desc);
    ++output_index;
  }
  return SUCCESS;
}

Status ShardedGraphBuilder::AddRootGroupNetOutput(const OpDescPtr &partitioned_call_op) {
  if (partitioned_call_op->GetAllOutputsDescSize() == 0U) {
    return SUCCESS;
  }
  GELOGI("Add NetOutput by [%s]", partitioned_call_op->GetName().c_str());
  auto netoutput_op = MakeShared<OpDesc>(NODE_NAME_NET_OUTPUT, NETOUTPUT);
  GE_CHECK_NOTNULL(netoutput_op);
  for (const auto &tensor_desc : partitioned_call_op->GetAllOutputsDescPtr()) {
    GE_CHECK_NOTNULL(tensor_desc);
    netoutput_op->AddInputDesc(*tensor_desc);
    netoutput_op->AddOutputDesc(*tensor_desc);
  }
  netoutput_node_ = sharded_root_graph_->AddNode(netoutput_op);
  GE_CHECK_NOTNULL(netoutput_node_);
  return SUCCESS;
}

NodePtr ShardedGraphBuilder::GetOrCreateNetOutput() {
  if (netoutput_node_ == nullptr) {
    auto netoutput_op = MakeShared<OpDesc>(NODE_NAME_NET_OUTPUT, NETOUTPUT);
    GE_ASSERT_NOTNULL(netoutput_op);
    netoutput_node_ = sharded_root_graph_->AddNode(netoutput_op);
  }
  return netoutput_node_;
}
}  // namespace tp
}  // namespace ge
