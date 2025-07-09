/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dflow/compiler/model/graph_parallel_manager.h"
#include "common/checker.h"
#include "debug/ge_attr_define.h"
#include "graph/ge_context.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"
#include "dflow/compiler/partition/parallel_partition/parallel_partitioner.h"
#include "exec_runtime/execution_runtime.h"

namespace ge {
namespace {
constexpr const char_t *kAttrNameModelEvents = "_model_events";
constexpr const char_t *kModelDeployModeMasterSlave = "MasterSlave";
}  // namespace
std::unique_ptr<GraphParallelManager> GraphParallelManager::Create(const GraphParallelOption &graph_parallel_option,
                                                                   const uint64_t session_id,
                                                                   Executor *executor) {
  std::unique_ptr<GraphParallelManager> instance;
  if (graph_parallel_option.auto_deploy) {
    instance = MakeUnique<AutoDeployGraphParallelManager>(graph_parallel_option, session_id, executor);
  } else {
    instance = MakeUnique<SemiAutoDeployGraphParallelManager>(graph_parallel_option, session_id, executor);
  }
  GE_ASSERT_NOTNULL(instance);
  GE_ASSERT_SUCCESS(instance->Initialize(), "Failed to init graph parallel manager");
  return instance;
}

GraphParallelManager::GraphParallelManager(const GraphParallelOption &graph_parallel_option,
                                           const uint64_t session_id,
                                           Executor *executor)
    : graph_parallel_option_(graph_parallel_option), session_id_(session_id), model_executor_(executor) {
}

Status GraphParallelManager::Initialize() {
  GE_CHK_STATUS_RET_NOLOG(HeterogeneousVarManager::Initialize(session_id_));
  het_var_manager_ = HeterogeneousVarManager::GetInstance(session_id_);
  GE_CHECK_NOTNULL(het_var_manager_, ", heterogeneous var manager is not initialized, session_id = %lu", session_id_);
  GELOGI("GraphParallelManager initialized, session_id = %lu", session_id_);
  GE_CHK_STATUS_RET_NOLOG(DoInitialize());
  return SUCCESS;
}

void GraphParallelManager::Finalize() const {
  HeterogeneousVarManager::Finalize(session_id_);
  GELOGI("GraphParallelManager finalized, session_id = %lu", session_id_);
}

Status GraphParallelManager::OptimizeForGraphParallel(ComputeGraphPtr &root_graph, bool &is_partitioned) {
  std::string deploy_mode = kModelDeployModeMasterSlave;
  (void)GetContext().GetOption(OPTION_EXEC_MODEL_DEPLOY_MODE, deploy_mode);
  GELOGI("Model deploy mode is %s", deploy_mode.c_str());
  if (is_partitioned) {
    GE_CHK_STATUS_RET_NOLOG(OptimizePartitioned(root_graph, is_partitioned));
  } else {
    GE_CHK_STATUS_RET(PreDeployDataAndNetOutput(root_graph), "Failed to pre deploy Data and NetOutput, graph name:%s",
                      root_graph->GetName().c_str());
    GE_CHK_STATUS_RET_NOLOG(OptimizeOne(root_graph, is_partitioned));
  }
  return SUCCESS;
}

Status GraphParallelManager::OptimizePartitioned(ComputeGraphPtr &root_graph, bool &is_partitioned) {
  GELOGD("graph parallel optimization with partitioned graph start, graph_id = %u, is_partitioned = %d",
         root_graph->GetGraphID(), static_cast<int32_t>(is_partitioned));
  for (const auto &node : root_graph->GetDirectNode()) {
    if (NodeUtils::GetNodeType(node) != PARTITIONEDCALL) {
      continue;
    }
    auto subgraph = NodeUtils::GetSubgraph(*node, 0U);
    GE_CHECK_NOTNULL(subgraph);
    subgraph->SetParentNode(nullptr);
    subgraph->SetParentGraph(nullptr);  // convert subgraph to a valid root graph for graph parallel
    bool is_parallel_partitioned = false;
    GE_CHK_STATUS_RET(OptimizeOne(subgraph, is_parallel_partitioned),
                      "Failed to do parallel partition, graph = %s",
                      subgraph->GetName().c_str());
    subgraph->SetParentNode(node);
    subgraph->SetParentGraph(root_graph);
    is_partitioned = is_partitioned || is_parallel_partitioned;
    if (is_parallel_partitioned) {  // replace subgraph
      for (const auto &partitioned_subgraph : subgraph->GetAllSubgraphs()) {
        root_graph->AddSubGraph(partitioned_subgraph);
      }
      // unfold subgraphs
      GE_CHK_GRAPH_STATUS_RET(GraphUtils::UnfoldSubgraph(subgraph, nullptr),
                              "Failed to unfold subgraph %s",
                              subgraph->GetName().c_str());
      GE_CHK_STATUS_RET(MergeExtAttr(subgraph, root_graph), "Failed to merge ext attr");
    }
  }
  GE_CHK_GRAPH_STATUS_RET(root_graph->TopologicalSorting());
  GELOGD("run graph parallel optimization with partitioned graph successfully, graph_id = %u, is_partitioned = %d",
         root_graph->GetGraphID(), static_cast<int32_t>(is_partitioned));
  return SUCCESS;
}


Status GraphParallelManager::OptimizeOne(ComputeGraphPtr &compute_graph, bool &is_partitioned) {
  if (!NeedOptimize(compute_graph)) {
    GELOGD("No need optimize graph: %u", compute_graph->GetGraphID());
    return SUCCESS;
  }
  GELOGD("graph parallel optimization start, graph_id = %u", compute_graph->GetGraphID());
  if (het_var_manager_ == nullptr) {
    GELOGD("HeterogeneousVarManager is not enabled, session_id = %lu", session_id_);
    return partition_func_(compute_graph, is_partitioned);
  }

  auto builder = GraphDeploymentOptimizerBuilder(compute_graph)
      .HeterogeneousVarManager(het_var_manager_.get())
      .PartitionFunc(partition_func_)
      .InferGraphDeploymentFunc(infer_graph_deployment_func_)
      .BuildGraphFunc(build_graph_func_);

  std::string run_flag;
  (void) GetContext().GetOption(RUN_FLAG, run_flag);
  const std::string &kRunFlagOn = "1";
  if (run_flag == kRunFlagOn) {
    GE_CHECK_NOTNULL(model_executor_);
    const auto &load_model_func = [this](const FlowModelPtr &flow_model, const GraphNodePtr &graph_node) {
      return model_executor_->LoadGraph(flow_model, graph_node);
    };
    const auto &exec_model_func = [this](const GraphNodePtr &graph_node, const std::vector<GeTensor> &inputs) {
      std::vector<GeTensor> unused;
      return model_executor_->RunGraph(graph_node, graph_node->GetGraphId(), inputs, unused);
    };
    builder.LoadModelFunc(load_model_func).ExecModelFunc(exec_model_func);
  }
  auto graph_deployment_optimizer = builder.Build();
  GE_CHK_STATUS_RET_NOLOG(graph_deployment_optimizer.OptimizeDeployment(is_partitioned));
  GELOGD("Run graph parallel optimization successfully, graph_id = %u", compute_graph->GetGraphID());
  return SUCCESS;
}

void GraphParallelManager::SetPartitionFunc(const GraphDeploymentOptimizerImpl::PartitionFunc &partition_func) {
  partition_func_ = partition_func;
}

void GraphParallelManager::SetInferGraphDeploymentFunc(
    const GraphDeploymentOptimizerImpl::InferGraphDeploymentFunc &infer_graph_deployment_func) {
  infer_graph_deployment_func_ = infer_graph_deployment_func;
}

void GraphParallelManager::SetBuildGraphFunc(const GraphDeploymentOptimizerImpl::BuildGraphFunc &build_graph_func) {
  build_graph_func_ = build_graph_func;
}

const GraphParallelOption &GraphParallelManager::GetGraphParallelOption() const {
  return graph_parallel_option_;
}

const std::map<std::string, std::string> &GraphParallelManager::GetBuildOptions() const {
  return build_options_;
}

void GraphParallelManager::SetBuildOptions(const std::map<std::string, std::string> &build_options) {
  build_options_ = build_options;
}

void GraphParallelManager::SetInitGraphNode(const GraphNodePtr &graph_node) {
  het_var_manager_->SetInitGraphNode(graph_node);
}

bool GraphParallelManager::NeedOptimize(const ComputeGraphPtr &compute_graph) {
  return !IsVarIsInitGraph(*compute_graph);
}

Status GraphParallelManager::SetTensorDeployment(const GeTensorDescPtr &tensor_desc,
                                                 const tp::DeviceIndex &device_index) {
  tp::TensorSliceDeployment shard_deployment;
  shard_deployment.device_indices_each_slice = {{device_index}};
  const auto &dims = tensor_desc->GetShape().GetDims();
  for (const auto &dim : dims) {
    tp::DimSlice dim_slice{0, dim};
    std::vector<tp::DimSlice> axis_slice = {dim_slice};
    shard_deployment.axis_slices.emplace_back(axis_slice);
  }
  tp::TensorDeployment tensor_deployment;
  tensor_deployment.shard_deployment = shard_deployment;
  std::string tensor_deployment_json_str = tp::TensorParallelAttrs::ToJson(tensor_deployment);
  GE_CHK_BOOL_RET_STATUS(AttrUtils::SetStr(tensor_desc, ATTR_NAME_TENSOR_DEPLOYMENT, tensor_deployment_json_str),
                         FAILED, "Failed to set [%s] attr for tensor.", ATTR_NAME_TENSOR_DEPLOYMENT.c_str());
  return SUCCESS;
}

Status GraphParallelManager::PreDeployDataAndNetOutput(const ComputeGraphPtr &compute_graph) {
  std::string mode;
  (void)GetContext().GetOption(OPTION_EXEC_MODEL_DEPLOY_MODE, mode);
  if (mode == ge::kModelDeployModeSpmd) {
    GELOGI("Get deploy mode option value, %s = %s, skip pre deploy Data and NetOutput",
           OPTION_EXEC_MODEL_DEPLOY_MODE, mode.c_str());
    return SUCCESS;
  }
  if (!ExecutionRuntime::IsHeterogeneousHost()) {
    return SUCCESS;
  }
  tp::DeviceIndex data_device_index{PNE_ID_CPU, {0, 0, 0}};
  tp::DeviceIndex netoutput_device_index{PNE_ID_CPU, {0, 0, 1}};
  tp::NodeDeployment data_node_deployment;
  data_node_deployment.devices = {data_device_index};
  tp::NodeDeployment netoutput_node_deployment;
  netoutput_node_deployment.devices = {netoutput_device_index};
  std::string data_node_deployment_json_str = tp::TensorParallelAttrs::ToJson(data_node_deployment);
  std::string netoutput_node_deployment_json_str = tp::TensorParallelAttrs::ToJson(netoutput_node_deployment);
  for (const auto &node : compute_graph->GetDirectNode()) {
    const auto &op_desc = node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    const auto &node_type = node->GetType();
    if (node_type == DATA) {
      (void) AttrUtils::SetStr(op_desc, ATTR_NAME_NODE_DEPLOYMENT, data_node_deployment_json_str);
      const auto &input_tensor_desc = op_desc->MutableInputDesc(0U);
      if (input_tensor_desc != nullptr) {
        GE_CHK_STATUS_RET_NOLOG(SetTensorDeployment(input_tensor_desc, data_device_index));
      }
      const auto &output_tensor_desc = op_desc->MutableOutputDesc(0U);
      GE_CHECK_NOTNULL(output_tensor_desc);
      GE_CHK_STATUS_RET_NOLOG(SetTensorDeployment(output_tensor_desc, data_device_index));
      continue;
    }
    if (node_type == NETOUTPUT) {
      (void) AttrUtils::SetStr(op_desc, ATTR_NAME_NODE_DEPLOYMENT, netoutput_node_deployment_json_str);
      for (const auto &tensor_desc : op_desc->GetAllInputsDescPtr()) {
        GE_CHECK_NOTNULL(tensor_desc);
        GE_CHK_STATUS_RET_NOLOG(SetTensorDeployment(tensor_desc, netoutput_device_index));
      }
    }
  }
  GELOGD("Success to pre deploy data and netoutput of graph:%s", compute_graph->GetName().c_str());
  return SUCCESS;
}

Status GraphParallelManager::MergeExtAttr(const ConstComputeGraphPtr &from_graph, const ComputeGraphPtr &to_graph) {
  using HcomGroups = std::map<std::string, std::vector<std::string>>;
  using DeviceMapping = std::map<tp::DeviceIndex, std::vector<int32_t>>;
  using ModelEvents = std::map<std::string, std::map<std::string, std::vector<Endpoint>>>;

  auto new_model_events = from_graph->TryGetExtAttr(kAttrNameModelEvents, ModelEvents());
  auto model_events = to_graph->TryGetExtAttr(kAttrNameModelEvents, ModelEvents());
  model_events.insert(new_model_events.cbegin(), new_model_events.cend());
  GE_CHK_BOOL_RET_STATUS(to_graph->SetExtAttr(kAttrNameModelEvents, model_events),
                         FAILED,
                         "Failed to set attr %s",
                         kAttrNameModelEvents);

  auto hcom_groups = to_graph->TryGetExtAttr(ATTR_NAME_HCOM_GROUPS, HcomGroups());
  const auto &new_groups = from_graph->TryGetExtAttr(ATTR_NAME_HCOM_GROUPS, HcomGroups());
  hcom_groups.insert(new_groups.cbegin(), new_groups.cend());
  GE_CHK_BOOL_RET_STATUS(to_graph->SetExtAttr(ATTR_NAME_HCOM_GROUPS, hcom_groups),
                         FAILED,
                         "Failed to set attr %s",
                         ATTR_NAME_HCOM_GROUPS.c_str());

  auto device_mapping = to_graph->TryGetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceMapping());
  const auto
      &new_device_mapping = from_graph->TryGetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, DeviceMapping());
  for (const auto &kv : new_device_mapping) {
    const auto &device_index = kv.first;
    const auto &logic_indices = kv.second;
    if (device_mapping.count(device_index) == 0U) {
      GELOGD("Merging %s = %s", device_index.DebugString().c_str(), ToString(logic_indices).c_str());
      device_mapping.emplace(device_index, logic_indices);
      continue;
    }
    GE_CHK_BOOL_RET_STATUS(device_mapping[device_index] == logic_indices,
                           FAILED,
                           "Device index [%s] already set to [%s], can not reset to [%s]",
                           device_index.DebugString().c_str(),
                           ToString(device_mapping[device_index]).c_str(),
                           ToString(logic_indices).c_str());
  }
  GE_CHK_BOOL_RET_STATUS(to_graph->SetExtAttr(ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID, device_mapping),
                         FAILED,
                         "Failed to set attr %s",
                         ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID.c_str());
  return SUCCESS;
}

bool GraphParallelManager::IsVarIsInitGraph(const ComputeGraph &compute_graph) {
  std::vector<NodePtr> variable_nodes;
  size_t num_var_nodes = 0U;
  size_t num_all_nodes = 0U;
  size_t num_var_is_initialized_nodes = 0U;
  for (const auto &node : compute_graph.GetAllNodes()) {
    const auto &op_type = NodeUtils::GetNodeType(node);
    if (op_type == NETOUTPUT) {
      continue;
    }
    ++num_all_nodes;
    if ((op_type != VARIABLE) && (op_type != VARIABLEV2)) {
      continue;
    }
    ++num_var_nodes;
    const auto &out_data_nodes = node->GetOutDataNodes();
    // only link to VarIsInitializedOp
    if ((out_data_nodes.size() == 1U) && (NodeUtils::GetNodeType(out_data_nodes.at(0U)) == VARISINITIALIZEDOP)) {
      ++num_var_is_initialized_nodes;
    }
  }
  if (num_all_nodes == 0U) {
    return false;
  }
  const auto ratio = static_cast<float64_t>(num_var_nodes + num_var_is_initialized_nodes) /
      static_cast<float64_t>(num_all_nodes);
  const bool is_var_is_init_graph = (ratio >= 0.8) && (num_var_nodes == num_var_is_initialized_nodes);
  GELOGI("node count = %zu, var count = %zu, VarIsInitializedOp count = %zu, is_var_is_init_graph = %d",
         num_all_nodes,
         num_var_nodes,
         num_var_is_initialized_nodes,
         static_cast<int32_t>(is_var_is_init_graph));
  return is_var_is_init_graph;
}

AutoDeployGraphParallelManager::AutoDeployGraphParallelManager(const GraphParallelOption &graph_parallel_option,
                                                               const uint64_t session_id,
                                                               Executor *executor)
    : GraphParallelManager(graph_parallel_option, session_id, executor) {}

Status AutoDeployGraphParallelManager::DoInitialize() {
  flow_model_deploy_planner_ = MakeShared<FlowModelDeployPlanner>();
  GE_CHECK_NOTNULL(flow_model_deploy_planner_);

  const auto &partition_func = [this](ComputeGraphPtr &compute_graph, bool &is_partitioned) {
    return DoPartition(compute_graph, is_partitioned);
  };

  const auto &infer_graph_deployment_func = [this](ComputeGraphPtr &compute_graph) {
    return flow_model_deploy_planner_->SliceSuspendGraph(compute_graph);
  };

  SetPartitionFunc(partition_func);
  SetInferGraphDeploymentFunc(infer_graph_deployment_func);
  return SUCCESS;
}

Status AutoDeployGraphParallelManager::DoPartition(ComputeGraphPtr &compute_graph, bool &is_partitioned) {
  GE_CHECK_NOTNULL(flow_model_deploy_planner_);
  auto ret = flow_model_deploy_planner_->GenDeployPlan(GetBuildOptions(), compute_graph);
  GE_CHK_BOOL_RET_SPECIAL_STATUS(ret == SUSPEND, SUSPEND, "AutoDeployPass returned SUSPEND");
  GE_CHK_STATUS_RET(ret, "Failed to do auto deploy, graph = %s", compute_graph->GetName().c_str());
  (void) AttrUtils::GetBool(compute_graph, ATTR_NAME_PARALLEL_SHARDED, is_partitioned);
  GELOGI("[%s] Invoke GenDeployPlan succeeded, is_partitioned = %d",
         compute_graph->GetName().c_str(),
         is_partitioned);
  return SUCCESS;
}

SemiAutoDeployGraphParallelManager::SemiAutoDeployGraphParallelManager(const GraphParallelOption &graph_parallel_option,
                                                                       const uint64_t session_id,
                                                                       Executor *executor)
    : GraphParallelManager(graph_parallel_option, session_id, executor) {}

Status SemiAutoDeployGraphParallelManager::DoInitialize() {
  const auto &partition_func = [this](ComputeGraphPtr &compute_graph, bool &is_partitioned) {
    return DoPartition(compute_graph, is_partitioned);
  };
  SetPartitionFunc(partition_func);
  SetInferGraphDeploymentFunc(GraphDeploymentOptimizerImpl::InferGraphDeployment);
  return SUCCESS;
}

Status SemiAutoDeployGraphParallelManager::DoPartition(ComputeGraphPtr &compute_graph, bool &is_partitioned) const {
  return ParallelPartitioner::GraphParallelPartition(GetBuildOptions(), compute_graph, is_partitioned);
}

bool SemiAutoDeployGraphParallelManager::NeedOptimize(const ComputeGraphPtr &compute_graph) {
  std::string process_node_engine_id;
  (void) ge::AttrUtils::GetStr(compute_graph, ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, process_node_engine_id);
  if (process_node_engine_id != PNE_ID_NPU) {  // only support NPU engine
    GELOGD("[%s] Skip graph parallel partition for engine = %s",
           compute_graph->GetName().c_str(),
           process_node_engine_id.c_str());
    return false;
  }
  return GraphParallelManager::NeedOptimize(compute_graph);
}
}  // namespace ge
