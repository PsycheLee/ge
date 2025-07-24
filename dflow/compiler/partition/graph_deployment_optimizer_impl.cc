/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/partition/graph_deployment_optimizer_impl.h"
#include "common/compile_profiling/ge_trace_wrapper.h"
#include "debug/ge_attr_define.h"
#include "exec_runtime/execution_runtime.h"
#include "external/ge/ge_api_error_codes.h"
#include "graph/ge_local_context.h"
#include "graph/ge_context.h"
#include "graph/passes/standard_optimize/prune_pass.h"
#include "graph/passes/feature/recompute_pass.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "plugin/graph_optimize/semi_auto_graph_optimize_strategy.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"
#include "graph/preprocess/hccl_offline_option_builder.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_partitioner.h"
#include "dflow/compiler/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "dflow/inc/data_flow/partition/graph_deployment_optimizer.h"
#include "graph/utils/op_type_utils.h"

namespace ge {
namespace {
bool IsVariable(const NodePtr &node) {
  return (node != nullptr) && ((node->GetType() == VARIABLE) || (node->GetType() == VARIABLEV2));
}

bool NeedKeepSameDeployment(const NodePtr &node) {
  static const std::set<std::string> kOpTypes = {
      VARIABLE, VARIABLEV2, CONSTANT, CONSTANTOP, FILECONSTANT, REFDATA
  };
  return (node != nullptr) && (kOpTypes.count(node->GetType()) > 0);
}

constexpr const char *kSuspendGraphOriginalName = "_suspend_graph_original_name";
constexpr const char *kShardSuspendGraph = "_shard_suspend_graph";
}  // namespace
GraphDeploymentOptimizerImpl::GraphDeploymentOptimizerImpl(ComputeGraphPtr &compute_graph)
    : compute_graph_(compute_graph) {
}

Status GraphDeploymentOptimizerImpl::OptimizeDeployment(bool &is_partitioned) {
  GE_CHECK_NOTNULL(compute_graph_);
  if (het_var_manager_ == nullptr) {
    GELOGD("HeterogeneousVarManager is not enabled, session_id = %lu", compute_graph_->GetSessionID());
    GE_CHK_STATUS_RET_NOLOG(partition_func_(compute_graph_, is_partitioned));
    return SUCCESS;
  }

  std::set<std::string> var_to_deploy;
  GE_CHK_STATUS_RET(SetResolvedVarDeployment(var_to_deploy),
                    "Failed to set tensor deployment");
  auto ret = partition_func_(compute_graph_, is_partitioned);
  if (ret == SUSPEND) {
    if (tp::TensorParallelUtils::IsParallelPartitioned(compute_graph_)) {
      GE_ASSERT_TRUE(AttrUtils::SetBool(compute_graph_, kShardSuspendGraph, true));
    }
    GELOGI("[%s] Invoke GenDeployPlan succeeded, ret = SUSPEND", compute_graph_->GetName().c_str());
    return SUSPEND;
  }

  if (ret == NOT_CHANGED) {
    GELOGI("[%s] Invoke GenDeployPlan succeeded, ret = NOT_CHANGED", compute_graph_->GetName().c_str());
    return SUCCESS;
  }
  GE_CHK_STATUS_RET(ret, "[%s] failed to gen deploy plan", compute_graph_->GetName().c_str());
  if (!var_to_deploy.empty()) {
    std::map<std::string, HeterogeneousVarManager::DeploymentInfo> var_deployments;
    GE_CHK_STATUS_RET(CollectVarDeployments(std::move(var_to_deploy), var_deployments),
                      "Failed to collect var deployments");
    if (ParallelOptionParser::Instance().IsTargetGraphStrategy()) {
      het_var_manager_->UpdateVarDeployments(var_deployments);
      GELOGI("[%s] Update var deployments succeeded, var size = %zu", compute_graph_->GetName().c_str(),
             var_deployments.size());
      return SUCCESS;
    }
    // build partial init graph
    const auto &init_graph_nodes = het_var_manager_->GetInitGraphNodes();
    if (init_graph_nodes.empty()) {
      GELOGW("init graph not cached");
    } else {
      for (const auto &init_graph_node : init_graph_nodes) {
        GE_CHECK_NOTNULL(init_graph_node);
        GE_CHK_STATUS_RET_NOLOG(UpdateInitGraphState(compute_graph_->GetGraphID(), var_deployments, init_graph_node));
      }
    }
    het_var_manager_->UpdateVarDeployments(var_deployments);
  }
  return SUCCESS;
}

Status GraphDeploymentOptimizerImpl::RecordShardedInitGraph(
    const ComputeGraphPtr &init_graph, const std::string &original_graph_name,
    const std::map<std::string, std::string> &original_graph_options, const ComputeGraphPtr &partial_init_graph) const {
  if (!tp::TensorParallelUtils::IsVarsNodeDeployCompleted(init_graph)) {
    GELOGI("Init graph = %s has not been all deployed, can not save to HeterogeneousVarManager",
           init_graph->GetName().c_str());
    return SUCCESS;
  }
  partial_init_graph->SetName(original_graph_name);
  (void)AttrUtils::SetBool(partial_init_graph, kShardSuspendGraph, true);
  GraphNodePtr graph_node_for_save;
  GE_ASSERT_SUCCESS(ConstructInitGraphNode(partial_init_graph, original_graph_options, graph_node_for_save),
                    "[Construct][InitGraphNode] failed, init graph = %s", init_graph->GetName().c_str());
  het_var_manager_->RemoveInitGraphNode(partial_init_graph->GetGraphID());
  het_var_manager_->SetInitGraphNode(graph_node_for_save);
  GELOGI("Record sharded init graph = %s succeeded on GenStrategiesAndGraph mode",
         partial_init_graph->GetName().c_str());
  return SUCCESS;
}

Status GraphDeploymentOptimizerImpl::UpdateInitGraphState(
    const uint32_t calc_graph_id,
    const std::map<std::string, HeterogeneousVarManager::DeploymentInfo> &var_deployments,
    const GraphNodePtr &graph_node) {
  const auto &init_graph = graph_node->GetComputeGraph();
  InitGraphCropHelper cropper(init_graph, var_deployments);
  auto ret = cropper.CropGraph();
  GE_CHK_BOOL_RET_SPECIAL_STATUS(ret == NOT_CHANGED, SUCCESS,
                                 "init graph [%u] not updated by graph [%u]", graph_node->GetGraphId(), calc_graph_id);
  GE_CHK_STATUS_RET(ret, "Failed to build partial var init graph, graph_id = %u",
                    graph_node->GetGraphId());
  auto partial_init_graph = cropper.GetGraph();
  const std::string original_graph_name = partial_init_graph->GetName();
  partial_init_graph->SetName(partial_init_graph->GetName() + "_init_by_" + std::to_string(calc_graph_id));
  GE_CHK_STATUS_RET(infer_graph_deployment_func_(partial_init_graph),
                    "Failed to infer graph deployment, graph id = %u",
                    partial_init_graph->GetGraphID());
  GE_CHK_STATUS_RET_NOLOG(DoPartition(partial_init_graph));
  const auto partial_flow_model = MakeShared<FlowModel>(partial_init_graph);
  GE_CHECK_NOTNULL(partial_flow_model);
  partial_flow_model->SetModelName(partial_init_graph->GetName());
  (void)AttrUtils::SetStr(partial_init_graph, kSuspendGraphOriginalName, original_graph_name);
  if (ParallelOptionParser::Instance().IsTargetShardedGraph()) {
    return RecordShardedInitGraph(init_graph, original_graph_name, graph_node->GetOptions(), partial_init_graph);
  }
  GE_CHK_STATUS_RET(BuildVarInitGraph(partial_init_graph, graph_node, partial_flow_model),
                    "Failed to BuildWithPartitions");
  GE_CHK_STATUS_RET(het_var_manager_->RegisterInitModel(partial_flow_model,
                                                        cropper.GetDataIndices(),
                                                        cropper.IsCompleted()),
                    "Failed to update var deployments");
  if ((load_model_func_ != nullptr) && (exec_model_func_ != nullptr)) {
    GE_CHK_STATUS_RET(het_var_manager_->LoadPendingModels(load_model_func_),
                      "Failed to load pending models");
    GE_CHK_STATUS_RET(het_var_manager_->ExecutePendingInitOps(exec_model_func_),
                      "Failed to execute pending init operations");
    GELOGD("load and execute graph successfully, graph_id = %u", graph_node->GetGraphId());
  }
  return SUCCESS;
}

Status GraphDeploymentOptimizerImpl::BuildVarInitGraph(const ComputeGraphPtr &partial_init_graph,
                                                       const GraphNodePtr &graph_node,
                                                       const FlowModelPtr &partial_flow_model) {
  static const std::string kReversedDfs = "2";
  auto ori_graph_options = GetThreadLocalContext().GetAllGraphOptions();
  std::map<std::string, std::string> init_graph_options;
  UpdateInitGraphOptions(ori_graph_options, init_graph_options);
  graph_node->SetOptions(init_graph_options);
  const auto ret = build_graph_func_(partial_init_graph, graph_node, partial_flow_model);
  GetThreadLocalContext().SetGraphOption(ori_graph_options);
  return ret;
}

Status GraphDeploymentOptimizerImpl::SetResolvedVarDeployment(std::set<std::string> &var_to_deploy) {
  for (const auto &node : compute_graph_->GetAllNodes()) {
    if (NeedKeepSameDeployment(node)) {
      const auto &var_name = node->GetName();
      const auto *var_deployment = het_var_manager_->GetVarDeployment(var_name);
      if (var_deployment == nullptr) {
        var_to_deploy.emplace(var_name);
        GELOGD("[%s] need save tensor deployment", var_name.c_str());
        continue;
      }
      const auto &tensor_desc = node->GetOpDesc()->MutableOutputDesc(0U);
      GE_CHECK_NOTNULL(tensor_desc);
      if (AttrUtils::HasAttr(tensor_desc, ATTR_NAME_TENSOR_DEPLOYMENT)) {
        GELOGD("[%s] already has tensor deployment attr", var_name.c_str());
      } else {
        if (!var_deployment->tensor_deployment.empty()) {
          (void) AttrUtils::SetStr(tensor_desc, ATTR_NAME_TENSOR_DEPLOYMENT, var_deployment->tensor_deployment);
          GELOGD("[%s][Output] Set tensor deployment attr: %s", var_name.c_str(),
                 var_deployment->tensor_deployment.c_str());
        }
        (void) AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, var_deployment->node_deployment);
        GELOGD("[%s] Set node deployment attr: %s", var_name.c_str(), var_deployment->node_deployment.c_str());
      }

      if (node->GetType() != REFDATA) {
        continue;
      }
      const auto &input_tensor_desc = node->GetOpDesc()->MutableInputDesc(0U);
      GE_ASSERT_NOTNULL(input_tensor_desc, "Node[%s] input desc is null", var_name.c_str());
      if (AttrUtils::HasAttr(input_tensor_desc, ATTR_NAME_TENSOR_DEPLOYMENT)) {
        GELOGD("[%s] already has tensor deployment attr", var_name.c_str());
      } else {
        if (!var_deployment->tensor_deployment.empty()) {
          (void)AttrUtils::SetStr(input_tensor_desc, ATTR_NAME_TENSOR_DEPLOYMENT, var_deployment->tensor_deployment);
          GELOGD("[%s][Input] Set tensor deployment attr: %s", var_name.c_str(),
                 var_deployment->tensor_deployment.c_str());
        }
      }
    }
  }
  return SUCCESS;
}

Status GraphDeploymentOptimizerImpl::CollectVarDeployments(
    std::set<std::string> &&var_names,
    std::map<std::string, HeterogeneousVarManager::DeploymentInfo> &var_deployments) const {
  for (const auto &node : compute_graph_->GetAllNodes()) {
    if (NeedKeepSameDeployment(node)) {
      auto var_name = node->GetName();
      (void) AttrUtils::GetStr(node->GetOpDesc(), ATTR_NAME_ORIGINAL_CONST_NAME, var_name);
      if (var_names.count(var_name) == 0U) {
        continue;
      }

      auto &var_deployment = var_deployments[var_name];
      const auto &tensor_desc = node->GetOpDesc()->MutableOutputDesc(0U);
      GE_CHECK_NOTNULL(tensor_desc);
      (void) AttrUtils::GetStr(tensor_desc, ATTR_NAME_TENSOR_DEPLOYMENT, var_deployment.tensor_deployment);
      (void) AttrUtils::GetStr(node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT, var_deployment.node_deployment);
      GE_CHK_BOOL_RET_STATUS(!var_deployment.node_deployment.empty(),
                             FAILED, "op [%s] does NOT have node deployment",
                             var_name.c_str());
      GELOGD("[%s] tensor deployment updated", var_name.c_str());
      var_names.erase(var_name);
      if (var_names.empty()) {
        break;  // do NOT visit all nodes
      }
    }
  }
  return SUCCESS;
}

Status GraphDeploymentOptimizerImpl::InferGraphDeployment(ComputeGraphPtr &compute_graph) {
  GELOGI("[%s] Infer graph deployment start", compute_graph->GetName().c_str());
  auto &graph_parallel_option = ParallelOptionParser::Instance().MutableGraphParallelOption();
  const auto &instance = SemiAutoGraphOptimizeStrategy::Create(graph_parallel_option.opt_level);
  GE_CHECK_NOTNULL(instance, "[Check][Instance] is null, graph = %s.", compute_graph->GetName().c_str());
  GE_DUMP(compute_graph, "BeforeInferGraphDeployment");
  const auto ret = instance->InferInitGraph(graph_parallel_option, compute_graph);
  GE_CHK_BOOL_RET_STATUS((ret == SUCCESS) || (ret == NOT_CHANGED), ret,
                         "[%s] Infer graph deployment failed",
                         compute_graph->GetName().c_str());
  GE_DUMP(compute_graph, "AfterInferGraphDeployment");
  GELOGI("[%s] Infer graph deployment successfully", compute_graph->GetName().c_str());
  return SUCCESS;
}

Status GraphDeploymentOptimizerImpl::PartitionByGraphDeployment(const ComputeGraphPtr &compute_graph,
                                                                ComputeGraphPtr &optimized_graph) {
  GE_TRACE_START(PartitionByGraphDeployment);
  GELOGI("To invoke tp partition, graph = %s", compute_graph->GetName().c_str());
  GE_ASSERT_SUCCESS(compute_graph->TopologicalSorting());
  GE_ASSERT_SUCCESS(tp::TensorParallelUtils::NormalizeDeviceMapping(compute_graph));
  // invoke tensor parallel algorithm
  std::string deploy_mode;
  (void)GetContext().GetOption(OPTION_EXEC_MODEL_DEPLOY_MODE, deploy_mode);
  bool partition_in_parallel = (ParallelOptionParser::Instance().IsTargetShardedGraph() ||
                                ((deploy_mode != kModelDeployModeSpmd) && !ExecutionRuntime::IsHeterogeneousHost()));
  if (partition_in_parallel) {
    GE_CHK_STATUS_RET(PartitionGraphInParallel(compute_graph, optimized_graph),
                      "Partition graph in parallel failed, name = %s", compute_graph->GetName().c_str());
  } else {
    tp::TensorParallelPartitioner partitioner(compute_graph);
    ComputeGraphPtr sharded_graph;
    GE_CHK_STATUS_RET(partitioner.BuildShardedGraph(sharded_graph), "Partition graph failed, name = %s",
                      compute_graph->GetName().c_str());
    optimized_graph = std::move(sharded_graph);
  }
  GE_COMPILE_TRACE_TIMESTAMP_END(PartitionByGraphDeployment, "GraphDeploymentOptimizerImpl::PartitionByGraphDeployment");
  GELOGI("[Partition][ByGraphDeployment] success, graph:%s", compute_graph->GetName().c_str());
  return SUCCESS;
}

Status GraphDeploymentOptimizerImpl::PartitionGraphInParallel(const ComputeGraphPtr &compute_graph,
                                                              ComputeGraphPtr &optimized_graph) {
  if (compute_graph->GetDirectNodesSize() == 0U) {
    GELOGW("Graph is empty, name = %s", compute_graph->GetName().c_str());
    optimized_graph = compute_graph;
    return SUCCESS;
  }
  auto *device_mapping = compute_graph->GetExtAttr<std::map<tp::DeviceIndex, std::vector<int32_t>>>(
      ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID);
  GE_CHECK_NOTNULL(device_mapping, ", Attr %s not set", ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID.c_str());
  const auto &device_indices_vec = tp::TensorParallelUtils::PrepareDeviceIndices(*device_mapping);
  vector<ComputeGraphPtr> sharded_graphs(device_indices_vec.size());
  std::map<std::string, GeTensor> weight_map;
  GE_ASSERT_SUCCESS(tp::TensorParallelUtils::CacheConstWeight(compute_graph, weight_map));
  ThreadPool thread_pool("ge_tp_shard", static_cast<uint32_t>(device_indices_vec.size()), false);
  std::vector<std::future<Status>> fut_rets;
  const auto &thread_local_context = GetThreadLocalContext();
  const auto &error_manager_context = ErrorManager::GetInstance().GetErrorManagerContext();
  for (size_t i = 0U; i < device_indices_vec.size(); ++i) {
    ComputeGraphPtr &sharded_graph = sharded_graphs[i];
    const auto &device_indices = device_indices_vec[i];
    auto fut = thread_pool.commit([&compute_graph, &sharded_graph, &device_indices, &weight_map, thread_local_context,
                                   error_manager_context]() -> Status {
      GetThreadLocalContext() = thread_local_context;
      ErrorManager::GetInstance().SetErrorContext(error_manager_context);
      tp::TensorParallelPartitioner partitioner(compute_graph);
      partitioner.AddSelectedDeviceIndices(device_indices);
      partitioner.SetPartitionInParallel(true);
      partitioner.SetCacheWeightMap(weight_map);
      GE_CHK_STATUS_RET(partitioner.BuildShardedGraph(sharded_graph), "Partition graph failed, name = %s",
                        compute_graph->GetName().c_str());
      return SUCCESS;
    });
    fut_rets.emplace_back(std::move(fut));
  }
  for (auto &fut : fut_rets) {
    GE_CHK_STATUS_RET(fut.get(), "Failed to build shard graph, name = %s", compute_graph->GetName().c_str());
  }
  GE_CHK_STATUS_RET(tp::TensorParallelUtils::SubgraphsToGraphByDeviceMesh(sharded_graphs, optimized_graph),
                    "[Subgraphs][ToGraph] by device mesh failed");
  return SUCCESS;
}

Status GraphDeploymentOptimizerImpl::DoPartition(ComputeGraphPtr &compute_graph) {
  return PartitionByGraphDeployment(compute_graph, compute_graph);
}

bool GraphDeploymentOptimizerImpl::CanFuseVars(const vector<ComputeGraphPtr> &root_graphs) {
  if (root_graphs.size() <= 1U) {
    return true;
  }
  std::map<std::string, ComputeGraphPtr> var_to_graphs;
  for (const auto &root_graph : root_graphs) {
    GELOGI("Check if variable acc is usable for root graph[%s]", root_graph->GetName().c_str());
    for (const auto &node : root_graph->GetAllNodes()) {
      if (IsVariable(node)) {
        GELOGI("Check if variable acc is usable for variable node[%s]", node->GetNamePtr());
        auto &var_deployed_graph = var_to_graphs[node->GetName()];
        if (var_deployed_graph == nullptr) {
          var_deployed_graph = root_graph;
          GELOGI("Variable [%s] occurs in graph: [%s]", node->GetName().c_str(), root_graph->GetName().c_str());
          continue;
        }
        if (var_deployed_graph != root_graph) {
          GELOGI("Variable [%s] occurs in multiple partitioned graphs: [%s, %s, ...]",
                 node->GetName().c_str(),
                 var_deployed_graph->GetName().c_str(),
                 root_graph->GetName().c_str());
          return false;
        }
      }
    }
  }
  return true;
}

void GraphDeploymentOptimizerImpl::DisableVariableFusion() {
  // todo optimize
  std::map<std::string, std::string> graph_options = GetThreadLocalContext().GetAllGraphOptions();
  graph_options["ge.exec.variable_acc"] = "0";
  GetThreadLocalContext().SetGraphOption(graph_options);
  GELOGI("Disable VariableOpPass");
}

void GraphDeploymentOptimizerImpl::RecoverInitGraphOption(const ComputeGraphPtr &graph) {
  bool is_init = false;
  (void)AttrUtils::GetBool(graph, kShardSuspendGraph, is_init);
  if (!is_init) {
    GELOGI("Graph = %s is not init graph, skip recover init graph option", graph->GetName().c_str());
    return;
  }
  auto ori_graph_options = GetThreadLocalContext().GetAllGraphOptions();
  std::map<std::string, std::string> init_graph_options;
  UpdateInitGraphOptions(ori_graph_options, init_graph_options);
}

void GraphDeploymentOptimizerImpl::UpdateInitGraphOptions(const std::map<std::string, std::string> &org_graph_options,
                                                          std::map<std::string, std::string> &graph_options) {
  static const std::string kReversedDfs = "2";
  graph_options = org_graph_options;
  graph_options[OPTION_TOPOSORTING_MODE] = kReversedDfs;
  graph_options[MEMORY_OPTIMIZATION_POLICY] = kMemoryPriority;
  graph_options[ENABLE_SINGLE_STREAM] = "true";
  GetThreadLocalContext().SetGraphOption(graph_options);
}

Status GraphDeploymentOptimizerImpl::ConstructInitGraphNode(const ComputeGraphPtr &init_graph,
                                                            const std::map<std::string, std::string> &graph_options,
                                                            GraphNodePtr &graph_node) {
  auto init_ge_graph = GraphUtilsEx::CreateGraphPtrFromComputeGraph(init_graph);
  GE_ASSERT_NOTNULL(init_graph, "[Create][Graph] failed");
  graph_node = MakeShared<ge::GraphNode>(init_graph->GetGraphID());
  GE_ASSERT_NOTNULL(graph_node, "[Create][GraphNode] failed, partial_init_graph = %s",
                    init_graph->GetName().c_str());
  const auto flow_model = MakeShared<FlowModel>(init_graph);
  GE_CHECK_NOTNULL(flow_model);
  flow_model->SetModelName(init_graph->GetName());
  graph_node->SetGraph(init_ge_graph);
  graph_node->SetComputeGraph(init_graph);
  graph_node->SetOptions(graph_options);
  graph_node->SetFlowModel(flow_model);
  return SUCCESS;
}

Status GraphDeploymentOptimizer::OptimizeForAutoDeploy(const ComputeGraphPtr &compute_graph,
                                                       ComputeGraphPtr &optimized_graph) {
  return GraphDeploymentOptimizerImpl::PartitionByGraphDeployment(compute_graph, optimized_graph);
}

Status GraphDeploymentOptimizer::OptimizeByRecomputation(const ComputeGraphPtr &graph) {
  RecomputeRewriting recompute_rewriting;
  return recompute_rewriting.RewriteGraph(graph);
}

InitGraphCropHelper::InitGraphCropHelper(
    ComputeGraphPtr init_graph,
    const std::map<std::string, HeterogeneousVarManager::DeploymentInfo> &var_deployments)
    : init_graph_(std::move(init_graph)), var_deployments_(var_deployments) {}

Status InitGraphCropHelper::CropGraph() {
  AssignVarDeploymentAttrs();
  if (var_names_to_crop_.empty()) {
    GELOGI("[%s] No variable deployment was updated", init_graph_->GetName().c_str());
    return NOT_CHANGED;
  }
  if (IsCompleted()) {
    GELOGI("[%s] All variable was resolved, No need for cropping", init_graph_->GetName().c_str());
    cropped_graph_ = init_graph_;
    GE_CHK_STATUS_RET_NOLOG(ResolveDataIndexMapping());
    return SUCCESS;
  }

  // Have remaining unsolved variables
  GE_CHK_STATUS_RET(CacheConstantTensors(), "Failed to cache constant tensors");
  cropped_graph_ = MakeShared<ComputeGraph>(init_graph_->GetName());
  GE_CHECK_NOTNULL(cropped_graph_);
  GE_CHK_GRAPH_STATUS_RET(GraphUtils::CopyComputeGraph(init_graph_, cropped_graph_),
                          "Failed to copy init graph");
  GE_CHK_STATUS_RET(DoCropGraph(cropped_graph_, var_names_to_crop_),
                    "Failed to crop resolved variable init graph");
  GE_CHK_STATUS_RET(ResolveDataIndexMapping(), "Failed to resolve data index mapping");
  GE_CHK_STATUS_RET(DoCropGraph(init_graph_, var_names_to_keep_),
                    "Failed to crop unresolved init graph");
  GE_CHK_STATUS_RET(RestoreConstantTensors(), "Failed to restore constant tensors");
  return SUCCESS;
}

void InitGraphCropHelper::AssignVarDeploymentAttrs() {
  for (const auto &node : init_graph_->GetAllNodes()) {
    if (!IsVariable(node)) {
      continue;
    }
    const auto &var_name = node->GetName();
    const std::map<std::string, HeterogeneousVarManager::DeploymentInfo>::const_iterator
        &it = var_deployments_.find(var_name);
    if (it == var_deployments_.cend()) {
      GELOGD("variable [%s] does not exist in current graph, remove it", var_name.c_str());
      var_names_to_keep_.emplace(var_name);
    } else {
      const auto &var_deployment = it->second;
      if (!var_deployment.tensor_deployment.empty()) {
        (void) AttrUtils::SetStr(node->GetOpDesc()->MutableOutputDesc(0U), ATTR_NAME_TENSOR_DEPLOYMENT,
                                 var_deployment.tensor_deployment);
      }
      (void) AttrUtils::SetStr(node->GetOpDesc(), ATTR_NAME_NODE_DEPLOYMENT,
                               var_deployment.node_deployment);
      var_names_to_crop_.emplace(var_name);
      GELOGD("variable [%s] deployment updated", var_name.c_str());
    }
  }
}

Status InitGraphCropHelper::CacheConstantTensors() {
  for (const auto &node : init_graph_->GetAllNodes()) {
    if (NodeUtils::IsConst(*node) && (node->GetOpDesc()->HasAttr(ATTR_NAME_WEIGHTS))) {
      ConstGeTensorPtr value_tensor;
      GE_CHK_BOOL_RET_STATUS(AttrUtils::GetTensor(node->GetOpDesc(), ATTR_NAME_WEIGHTS, value_tensor),
                             FAILED, "Failed to get value from const node: %s", node->GetName().c_str());
      const auto owned_tensor = value_tensor->Clone();
      (void) cached_tensors_.emplace(node->GetName(), owned_tensor);
      (void) node->GetOpDesc()->DelAttr(ATTR_NAME_WEIGHTS);
    }
  }
  return SUCCESS;
}

Status InitGraphCropHelper::RestoreConstantTensors() {
  std::map<std::string, std::vector<NodePtr>> constant_nodes;
  for (const auto &node : init_graph_->GetAllNodes()) {
    if (NodeUtils::IsConst(*node)) {
      constant_nodes[node->GetName()].emplace_back(node);
    }
  }
  for (const auto &node : cropped_graph_->GetAllNodes()) {
    if (NodeUtils::IsConst(*node)) {
      constant_nodes[node->GetName()].emplace_back(node);
    }
  }
  for (auto &name_and_tensor : cached_tensors_) {
    auto &tensor = name_and_tensor.second;
    for (const auto &node : constant_nodes[name_and_tensor.first]) {
      GE_CHK_BOOL_RET_STATUS(AttrUtils::SetTensor(node->GetOpDesc(), ATTR_NAME_WEIGHTS, tensor),
                             FAILED, "Failed to restore tensor value, node = %s", name_and_tensor.first.c_str());
    }
    tensor.ClearData();
  }
  return SUCCESS;
}

Status InitGraphCropHelper::DoCropGraph(const ComputeGraphPtr &compute_graph,
                                        const std::set<std::string> &var_names_to_keep) {
  std::vector<NodePtr> data_nodes;
  for (const auto &node : compute_graph->GetAllNodes()) {
    if (OpTypeUtils::IsDataNode(node->GetType())) {
      data_nodes.emplace_back(node);
      continue;
    }
    if (!IsVariable(node)) {
      continue;
    }
    const auto &var_name = node->GetName();
    if (var_names_to_keep.count(var_name) == 0U) {
      GELOGD("variable [%s] does not exist in current graph, remove it", var_name.c_str());
      for (const auto &peer_node : node->GetOutDataNodes()) {
        NodeUtils::UnlinkAll(*peer_node);
      }
      NodeUtils::UnlinkAll(*node);
    }
  }

  GE_CHK_STATUS_RET(PrunePass().Run(compute_graph), "Failed to run prune pass");
  for (const auto &node : data_nodes) {
    if (node->GetOutDataNodesSize() == 0U) {  // removed
      GE_CHK_GRAPH_STATUS_RET(compute_graph->RemoveNode(node), "Failed to remove node: %s", node->GetName().c_str());
      GELOGD("Data node [%s] was removed", node->GetName().c_str());
    }
  }
  GE_CHK_GRAPH_STATUS_RET(compute_graph->TopologicalSorting());
  return SUCCESS;
}

const std::vector<size_t> &InitGraphCropHelper::GetDataIndices() const {
  return data_indices_;
}

Status InitGraphCropHelper::ResolveDataIndexMapping() {
  std::map<int32_t, NodePtr> data_index_to_node;
  for (const auto &node : cropped_graph_->GetDirectNode()) {
    if (OpTypeUtils::IsDataNode(node->GetType())) {
      int32_t data_index = -1;
      GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_INDEX, data_index),
                             PARAM_INVALID, "Failed to get index, data_node = %s", node->GetName().c_str());
      data_index_to_node[data_index] = node;
    }
  }

  int32_t index = 0;
  for (const auto &data_index_and_node : data_index_to_node) {
    const auto orig_data_index = data_index_and_node.first;
    data_indices_.emplace_back(orig_data_index);
    const auto &data_node = data_index_and_node.second;
    GE_CHK_BOOL_RET_STATUS(AttrUtils::SetInt(data_node->GetOpDesc(), ATTR_NAME_INDEX, index),
                           FAILED,
                           "Failed to set data index attr, node = %s",
                           data_node->GetName().c_str());
    GELOGI("[%s] Update data index from [%d] to [%d]", data_node->GetName().c_str(), orig_data_index, index);
    ++index;
  }
  return SUCCESS;
}
}  // namespace ge
