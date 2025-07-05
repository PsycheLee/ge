/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/shard_graph_generator.h"
#include <regex>
#include "graph/manager/graph_external_weight_manager.h"
#include "inc/graph/ge_context.h"
#include "graph/utils/graph_utils_ex.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "common/compile_profiling/ge_trace_wrapper.h"

namespace ge {
namespace {
constexpr int32_t kDefaultThreadNum = 4;
ge::Status GenerateShardGraphId(std::set<uint32_t> &unique_ids, uint32_t &subgraph_id) {
  static std::atomic<uint32_t> sharded_graph_id(0U);
  while (!unique_ids.insert(sharded_graph_id).second) {
    sharded_graph_id++;
    GE_ASSERT_TRUE(sharded_graph_id < UINT32_MAX, "[Generate][GraphId] should less than %u", UINT32_MAX);
  }
  subgraph_id = sharded_graph_id;
  return ge::SUCCESS;
}

ge::Status CreateAndGetRealPath(const char_t *file_path, std::string &real_path) {
  GE_ASSERT_NOTNULL(file_path, "[Save][GraphsToPb] failed");
  constexpr const char *kFilePathCheckPattern = R"([A-Za-z0-9./_+\-]+)";
  const std::regex file_path_check_regex(kFilePathCheckPattern);
  GE_ASSERT_TRUE(std::regex_match(file_path, file_path_check_regex), "path[%s] valid check failed, no match regex[%s].",
                 file_path, kFilePathCheckPattern);
  const bool path_exist = (mmAccess(file_path) == EN_OK);
  if (!path_exist) {
    GE_ASSERT_TRUE(ge::CreateDirectory(file_path) == 0, "Failed to create directory:%s.", file_path);
  }
  real_path = ge::RealPath(file_path);
  GE_CHK_BOOL_RET_STATUS(!real_path.empty(), ge::FAILED, "Failed to get real path of %s", file_path);
  if (real_path.back() != '/') {
    real_path.append("/");
  }
  return ge::SUCCESS;
}

ge::Status InitExternalWeightPath(const char_t *file_path) {
  GE_ASSERT_NOTNULL(file_path);
  std::string weight_path = file_path;
  if (weight_path.back() != '/') {
    weight_path.append("/");
  }
  weight_path.append("air_weight/");
  const auto &external_weight_manager = ExternalWeightManagerPool::Instance().GetManager(GetContext().SessionId());
  GE_CHECK_NOTNULL(external_weight_manager);
  external_weight_manager->SetWeightPath(weight_path);
  return ge::SUCCESS;
}
}

Status ShardGraphGenerator::DoShardGraphs(const uint64_t session_id, std::vector<GraphId> &graph_ids,
                                          std::set<uint32_t> &unique_ids) {
  GE_TRACE_START(DoShardGraphs);
  GE_ASSERT_NOTNULL(graph_manager_, "graph_manager can not be null.");
  const auto &ordered_graph_ids = graph_manager_->GetOrderedGraphIds();
  unique_ids.insert(ordered_graph_ids.cbegin(), ordered_graph_ids.cend());
  for (const auto graph_id : ordered_graph_ids) {
    ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(session_id, static_cast<uint64_t>(graph_id));
    GE_ASSERT_SUCCESS(graph_manager_->ShardGraph(graph_id, session_id),
                      "[Shard][Graph] failed, graph_id = %u, session_id = %lu", graph_id, session_id);
    GraphNodePtr graph_node = nullptr;
    GE_ASSERT_SUCCESS(graph_manager_->GetGraphNode(graph_id, graph_node), "[Get][Graph] failed, graph_id:%u.",
                      graph_id);
    auto compute_graph = graph_node->GetComputeGraph();
    GE_ASSERT_NOTNULL(compute_graph);
    bool is_partitioned = false;
    (void) AttrUtils::GetBool(compute_graph, ATTR_NAME_PARALLEL_SHARDED, is_partitioned);
    if (!is_partitioned) {
      GELOGW("Graph = %s, graph id = %u do not have partitioned", compute_graph->GetName().c_str(), graph_id);
      continue;
    }
    GELOGI("Graph = %s, graph id = %u has partitioned", compute_graph->GetName().c_str(), graph_id);
    graph_ids.emplace_back(graph_id);
  }
  GE_COMPILE_TRACE_TIMESTAMP_END(DoShardGraphs, "ShardGraphGenerator::DoShardGraphs");
  return SUCCESS;
}

Status ShardGraphGenerator::ReplaceGraphsWithShardGraphs(const uint64_t session_id,
                                                         const std::vector<GraphId> &graph_ids,
                                                         std::set<uint32_t> &unique_ids) {
  GE_TRACE_START(ReplaceGraphsWithShardGraphs);
  for (const auto graph_id : graph_ids) {
    ErrorManager::GetInstance().GenWorkStreamIdBySessionGraph(session_id, static_cast<uint64_t>(graph_id));
    GraphNodePtr graph_node = nullptr;
    GE_ASSERT_SUCCESS(graph_manager_->GetGraphNode(graph_id, graph_node), "[Get][Graph] failed, graph_id:%u.",
                      graph_id);
    GE_ASSERT_SUCCESS(ReplaceGraphWithShardGraphs(graph_node, unique_ids),
                      "[Replace][Graph] with shard graphs, original graph = %s, graph_id = %u",
                      graph_node->GetComputeGraph()->GetName().c_str(), graph_id);
  }
  // check suspend graphs
  const auto hete_var = HeterogeneousVarManager::GetInstance(session_id);
  if (hete_var == nullptr) {
    GELOGW("[Get][HeterogeneousVarManager] on session id = %u failed, maybe graph parallel option is not config.",
           session_id);
    return SUCCESS;
  }
  for (const auto &init_graph_node : hete_var->GetInitGraphNodes()) {
    bool is_partitioned = false;
    if (AttrUtils::GetBool(init_graph_node->GetComputeGraph(), ATTR_NAME_PARALLEL_SHARDED, is_partitioned) &&
        is_partitioned) {
      GE_ASSERT_SUCCESS(ReplaceGraphWithShardGraphs(init_graph_node, unique_ids),
                        "[Replace][Graph] with shard graphs, init graph = %s, graph_id = %u",
                        init_graph_node->GetComputeGraph()->GetName().c_str(), init_graph_node->GetGraphId());
    }
  }
  GE_COMPILE_TRACE_TIMESTAMP_END(ReplaceGraphsWithShardGraphs, "ShardGraphGenerator::ReplaceGraphsWithShardGraphs");
  return SUCCESS;
}

Status ShardGraphGenerator::ShardGraphsToFile(const uint64_t session_id, const char_t *file_path) {
  GE_TRACE_START(ShardGraphsToFile);
  std::vector<GraphId> graph_ids;
  std::set<uint32_t> unique_ids;
  GE_ASSERT_SUCCESS(InitExternalWeightPath(file_path));
  GE_ASSERT_SUCCESS(ShardGraphs(session_id));
  if (ParallelOptionParser::Instance().IsTargetShardedGraph()) {
    std::string real_path;
    GE_ASSERT_SUCCESS(CreateAndGetRealPath(file_path, real_path));
    GE_ASSERT_SUCCESS(SaveGraphsToFile(real_path), "[Save][Graph] to file failed, path:%s", real_path.c_str());
    GE_ASSERT_SUCCESS(DumpShardGraphs());
  }
  GE_COMPILE_TRACE_TIMESTAMP_END(ShardGraphsToFile, "ShardGraphGenerator::ShardGraphsToFile");
  return SUCCESS;
}

Status ShardGraphGenerator::ShardGraphs(const uint64_t session_id) {
  GE_TRACE_START(ShardGraphs);
  std::vector<GraphId> graph_ids;
  std::set<uint32_t> unique_ids;
  GE_ASSERT_SUCCESS(DoShardGraphs(session_id, graph_ids, unique_ids));
  GE_ASSERT_SUCCESS(ReplaceGraphsWithShardGraphs(session_id, graph_ids, unique_ids));
  GE_COMPILE_TRACE_TIMESTAMP_END(ShardGraphs, "ShardGraphGenerator::ShardGraphs");
  return SUCCESS;
}

Status ShardGraphGenerator::ReplaceGraphWithShardGraphs(const GraphNodePtr &graph_node,
                                                        std::set<uint32_t> &unique_ids) const {
  GraphId original_graph_id = graph_node->GetGraphId();
  const auto &original_graph = graph_node->GetComputeGraph();
  const uint32_t graph_id = graph_node->GetGraphId();
  const auto &graph_options = graph_node->GetOptions();
  std::vector<ComputeGraphPtr> subgraphs;
  constexpr char_t kMasterSlaveMode[] = "MasterSlave";
  std::string deploy_mode = kMasterSlaveMode;
  (void)GetContext().GetOption(OPTION_EXEC_MODEL_DEPLOY_MODE, deploy_mode);
  if (deploy_mode != kModelDeployModeSpmd) {
    GELOGI("Do not need shard graph:%s into multi root graph on Master/Slave", original_graph->GetName().c_str());
    subgraphs = {original_graph};
  } else {
    GE_ASSERT_SUCCESS(tp::TensorParallelUtils::GraphToSubgraphsByDeviceMesh(original_graph, subgraphs),
                      "[Graph][ToSubgraphs] by device mesh failed, graph = %s", original_graph->GetName().c_str());
  }
  for (const auto &subgraph : subgraphs) {
    GE_ASSERT_TRUE(AttrUtils::SetBool(subgraph, ATTR_NAME_GRAPH_HAS_BEEN_ADDED, false));
    GE_ASSERT_TRUE(AttrUtils::SetBool(subgraph, ATTR_NAME_IS_SHARD_GRAPH_FOR_LOAD, true));
    GE_ASSERT_TRUE(AttrUtils::SetStr(subgraph, ATTR_NAME_GRAPH_MODEL_DEPLOY_MODE, deploy_mode));
    GELOGI("Set deploy mode:%s to graph:%s", deploy_mode.c_str(), subgraph->GetName().c_str());
    uint32_t subgraph_id = 0;
    GE_ASSERT_SUCCESS(GenerateShardGraphId(unique_ids, subgraph_id));
    subgraph->SetName(subgraph->GetName() + "_" + std::to_string(original_graph_id));
    GE_ASSERT_GRAPH_SUCCESS(subgraph->TopologicalSorting(), "[TopologicalSorting][Subgraph] %s failed.",
                            subgraph->GetName().c_str());
    auto graph = GraphUtilsEx::CreateGraphFromComputeGraph(subgraph);
    GE_ASSERT_SUCCESS(graph_manager_->AddGraph(subgraph_id, graph, graph_options, OmgContext()),
                      "[Add][Graph] for subgraph = %s, subgraph id = %u failed", subgraph->GetName().c_str(),
                      subgraph_id);
  }
  GE_ASSERT_SUCCESS(graph_manager_->RemoveGraph(graph_id), "[Remove][Graph] graph = %s failed.",
                    original_graph->GetName().c_str());
  return SUCCESS;
}

Status ShardGraphGenerator::CollectConstantNodes(
    std::map<ComputeGraphPtr, std::vector<NodePtr>> &graphs_to_constant_nodes) const {
  const auto &ordered_graph_ids = graph_manager_->GetOrderedGraphIds();
  for (const auto &ordered_graph_id : ordered_graph_ids) {
    GraphNodePtr graph_node;
    GE_ASSERT_SUCCESS(graph_manager_->GetGraphNode(ordered_graph_id, graph_node));
    GE_ASSERT_NOTNULL(graph_node->GetGraph());
    auto graph = GraphUtilsEx::GetComputeGraph(*(graph_node->GetGraph()));
    GE_ASSERT_NOTNULL(graph);
    for (const auto &node : graph->GetAllNodes()) {
      if (NodeUtils::IsConst(*node) && (node->GetOpDesc()->HasAttr(ATTR_NAME_WEIGHTS))) {
        graphs_to_constant_nodes[graph].emplace_back(node);
      }
    }
  }
  return SUCCESS;
}

Status ShardGraphGenerator::SaveGraphsToPb(const char_t *file_path) const {
  GE_TRACE_START(SaveGraphsToPb);
  std::string real_path;
  GE_ASSERT_SUCCESS(CreateAndGetRealPath(file_path, real_path));
  // 1.collect all constant node and graph
  std::map<ComputeGraphPtr, std::vector<NodePtr>> graphs_to_constant_nodes;
  GE_ASSERT_SUCCESS(CollectConstantNodes(graphs_to_constant_nodes));
  // 2.record weight hash map(one hash value map to one weight name array)
  // op name map to exist op name(which will be dumped)
  std::map<NodePtr, NodePtr> node_to_exist_node;
  // hash value map to constant node list, if hash value and value check same, should record node_to_exist_node
  std::set<std::string> reuse_weight_paths;
  GE_TRACE_START(ReuseWeightByGraphsConstantNodes);
  GE_ASSERT_SUCCESS(
      tp::TensorParallelUtils::ReuseWeightByGraphsConstantNodes(graphs_to_constant_nodes, reuse_weight_paths));
  if (!reuse_weight_paths.empty()) {
    for (const auto &reuse_weight_path : reuse_weight_paths) {
      std::string weight_path = real_path + reuse_weight_path;
      GE_ASSERT_TRUE(ge::CreateDirectory(weight_path) == 0, "Failed to weight directory:%s.", weight_path.c_str());
    }
  }
  GE_COMPILE_TRACE_TIMESTAMP_END(ReuseWeightByGraphsConstantNodes, "ShardGraphGenerator::ReuseWeightByGraphsConstantNodes");
  // 3.Model::SaveToFile serialize graphs and weight
  GE_ASSERT_SUCCESS(SaveGraphsToFile(real_path), "[Save][Graph] to file failed, path:%s", real_path.c_str());
  GE_ASSERT_SUCCESS(DumpShardGraphs());
  GE_COMPILE_TRACE_TIMESTAMP_END(SaveGraphsToPb, "ShardGraphGenerator::SaveGraphsToPb");
  return SUCCESS;
}

Status ShardGraphGenerator::SaveGraphsToFile(const std::string &real_path) const {
  GE_TRACE_START(SaveGraphsToFile);
  std::vector<std::future<Status>> fut_rets;
  auto ordered_graph_ids = graph_manager_->GetOrderedGraphIds();
  ThreadPool thread_pool("ge_tp_saveg", kDefaultThreadNum, false);
  for (const auto &ordered_graph_id : ordered_graph_ids) {
    auto f = thread_pool.commit([this, ordered_graph_id, &real_path]() -> graphStatus {
      GraphNodePtr graph_node;
      GE_ASSERT_SUCCESS(graph_manager_->GetGraphNode(ordered_graph_id, graph_node));
      auto graph = graph_node->GetGraph();
      GE_ASSERT_NOTNULL(graph, "[Get][Graph] failed, graph id:%u", ordered_graph_id);
      AscendString name;
      GE_ASSERT_GRAPH_SUCCESS(graph->GetName(name));
      auto compute_graph = GraphUtilsEx::GetComputeGraph(*graph);
      GE_ASSERT_TRUE(AttrUtils::SetBool(compute_graph, ATTR_NAME_GRAPH_HAS_BEEN_ADDED, false));
      Model model;
      model.SetName(compute_graph->GetName());
      model.SetGraph(compute_graph);
      // dump graph.pb, air_weight/{model_name}{op_type}_{constant_op_id}_file
      GE_ASSERT_GRAPH_SUCCESS(model.SaveToFile(real_path + name.GetString() + ".pb", true));
      return SUCCESS;
    });
    fut_rets.emplace_back(std::move(f));
  }
  for (size_t i = 0; i < fut_rets.size(); ++i) {
    GE_ASSERT_SUCCESS(fut_rets[i].get(), "Get result failed, i:%zu", i);
  }
  GE_COMPILE_TRACE_TIMESTAMP_END(SaveGraphsToFile, "ShardGraphGenerator::SaveGraphsToFile");
  return SUCCESS;
}

Status ShardGraphGenerator::DumpShardGraphs() const {
  auto ordered_graph_ids = graph_manager_->GetOrderedGraphIds();
  for (const auto &ordered_graph_id : ordered_graph_ids) {
    GraphNodePtr graph_node;
    GE_ASSERT_SUCCESS(graph_manager_->GetGraphNode(ordered_graph_id, graph_node));
    auto compute_graph = GraphUtilsEx::GetComputeGraph(*(graph_node->GetGraph()));
    GE_DUMP(compute_graph, "SaveGraphToPb");
  }
  return SUCCESS;
}
}  // namespace ge
