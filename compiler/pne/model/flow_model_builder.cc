/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "pne/model/flow_model_builder.h"
#include "common/debug/log.h"
#include "common/model/model_relation.h"
#include "common/file_constant_utils.h"
#include "common/compile_profiling/ge_trace_wrapper.h"
#include "common/context/local_context.h"
#include "exec_runtime/execution_runtime.h"
#include "graph/ge_global_options.h"
#include "external/ge/ge_api_types.h"
#include "framework/common/ge_inner_error_codes.h"
#include "framework/pne/graph_deployment_optimizer.h"
#include "graph/ge_context.h"
#include "graph/ge_local_context.h"
#include "graph/manager/graph_manager.h"
#include "graph/manager/util/graph_optimize_utility.h"
#include "graph/passes/format_optimize/cast_remove_pass.h"
#include "graph/passes/standard_optimize/constant_folding/dimension_compute_pass.h"
#include "graph/passes/memory_conflict/identity_pass.h"
#include "graph/passes/standard_optimize/constant_folding/replace_with_empty_const_pass.h"
#include "graph/passes/standard_optimize/same_transdata_breadth_fusion_pass.h"
#include "graph/passes/format_optimize/transop_breadth_fusion_pass.h"
#include "graph/passes/format_optimize/transop_symmetry_elimination_pass.h"
#include "graph/passes/format_optimize/transop_without_reshape_fusion_pass.h"
#include "graph/passes/standard_optimize/useless_control_out_remove_pass.h"
#include "inc/pass_manager.h"
#include "pne/partition/heterogeneous_partition/heterogeneous_partitioner.h"
#include "pne/manager/process_node_engine_manager.h"
#include "pne/model/pne_model_builder.h"
#include "pne/npu/npu_process_node_engine.h"
#include "pne/npu/npu_process_node_engine_impl.h"
#include "pne/passes/embedding_service_pass.h"
#include "graph/common_error_codes.h"
#include "pne/partition/flow_graph_partition/flow_graph_partitioner.h"
#include "pne/partition/parallel_partition/tensor_parallel/tensor_parallel_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/op_type_utils.h"
#include "pne/partition/graph_deployment_optimizer_impl.h"
#include "pne/data_flow_graph/data_flow_graph_auto_deployer.h"
#include "pne/data_flow_graph/data_flow_graph_model_relation_builder.h"
#include "pne/model/flow_model_cache.h"
#include "ir_build/option_utils.h"
#include "graph/flow_graph/data_flow_attr_define.h"
#include "exec_runtime/deploy/deploy_planner.h"
#include "common/thread_pool.h"
#include "graph/preprocess/hccl_offline_option_builder.h"
namespace {
constexpr int64_t kHighestPriority = 0;
constexpr int64_t kLowestPriority = 2;
constexpr size_t kMaxThreadNum = 8U;
constexpr const char_t *ATTR_NAME_DATA_FLOW_DEVICE_MEM_CFG = "_dflow_logic_device_memory_config";
constexpr const char_t *kAttrNameInvokedByBuiltIn = "_dflow_invoked_by_built_in";
const char *const kShapeDataName = "ascend_mbatch_shape_data";
const char *const kSubstrOfGetNextNosinkName = "IteratorGetNext";
constexpr const char *kShardSuspendGraph = "_shard_suspend_graph";
constexpr const char_t *kAttrNameInvokedModelFusionInputs = "_invoked_model_fusion_inputs";
constexpr const char *ATTR_NAME_DATA_FLOW_SUB_DATA_FLOW_DEPLOY_INFOS = "_sub_data_flow_deploy_infos";
constexpr const char *kDeployInfoFilePrefix = "deploy_info_file;";
constexpr const char_t *ATTR_NAME_DATA_FLOW_DATA_FLOW_SCOPE = "_dflow_data_flow_scope";
std::string GetInputStr(const std::map<int32_t, std::string> &inputs_info) {
  std::stringstream ss;
  for (const auto &info : inputs_info) {
    ss << "[index:" << info.first << " " << "name:" << info.second << "] ";
  }
  return ss.str();
}
}  // namespace

namespace ge {
void FlowModelBuilder::Initialize(const ComputeGraphPtr &root_graph, GraphPrepare *graph_prepare,
                                  GraphRebuildStateCtrl *ctrl) {
  is_flow_graph_ = false;
  is_fuzz_stage_ = IsFuzzStage(root_graph);
  graph_prepare_ = graph_prepare;
  enable_heterogeneous_ = ExecutionRuntime::IsHeterogeneous();
  var_accelerate_ctrl_ = ctrl;
}

Status FlowModelBuilder::CacheSuspendInitNode(const GraphNodePtr &graph_node, FlowModelCache &flow_model_cache) {
  const auto &root_graph = graph_node->GetComputeGraph();
  if (tp::TensorParallelUtils::IsParallelPartitioned(root_graph)) {
    GE_ASSERT_TRUE(AttrUtils::SetBool(root_graph, kShardSuspendGraph, true));
  } else {
    GE_CHECK_NOTNULL(graph_parallel_manager_);
    graph_parallel_manager_->SetInitGraphNode(graph_node);
    flow_model_cache.TryRecordSuspendGraph(root_graph->GetName());
  }
  return SUCCESS;
}

Status FlowModelBuilder::CheckCacheGraphIoNodesWithGraphAdded(const ComputeGraphPtr &cached_graph,
                                                            const ComputeGraphPtr &added_graph) const{
  GE_CHECK_NOTNULL(cached_graph);
  GE_CHECK_NOTNULL(added_graph);
  bool is_data_flow_graph = false;
  (void)AttrUtils::GetBool(added_graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, is_data_flow_graph);
  if (!is_data_flow_graph) {
    bool cache_is_data_flow_graph = false;
    (void)AttrUtils::GetBool(cached_graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, cache_is_data_flow_graph);
    if (!cache_is_data_flow_graph) {
      GELOGI("Skip to compare input output number result of added graph is not dataflow graph");
      return SUCCESS;
    } else {
      GELOGE(FAILED, "Added graph must be dataflow graph while cached graph is dataflow graph.");
      return FAILED;
    }
  }
  GE_CHK_BOOL_RET_STATUS(cached_graph->GetOutputNodes().size() == added_graph->GetOutputNodes().size(), FAILED,
      "Cache output num[%zu] is not equal to add output num[%zu].", cached_graph->GetOutputNodes().size(),
      added_graph->GetOutputNodes().size());
  std::map<int32_t, std::string> cached_input_info;
  std::map<int32_t, std::string> added_input_info;
  for (const auto &node : cached_graph->GetDirectNode()) {
    if (OpTypeUtils::IsDataNode(node->GetType())) {
      int32_t index = -1;
      (void)AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_INDEX, index);
      cached_input_info[index] = node->GetName();
    }
  }
  for (const auto &node : added_graph->GetDirectNode()) {
    if (OpTypeUtils::IsDataNode(node->GetType())) {
      int32_t index = -1;
      (void)AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_INDEX, index);
      added_input_info[index] = node->GetName();
    }
  }
  GE_CHK_BOOL_RET_STATUS(cached_input_info.size() == added_input_info.size(), FAILED, "Cache input info %s and added"
      " input info %s are mismatch.", GetInputStr(cached_input_info).c_str(), GetInputStr(added_input_info).c_str());
  for (const auto &cached_input : cached_input_info) {
    const auto iter = added_input_info.find(cached_input.first);
    if ((iter == added_input_info.cend()) || (iter->second != cached_input.second)) {
      GELOGE(FAILED, "Cache input info %s and added input info %s are mismatch.",
          GetInputStr(cached_input_info).c_str(), GetInputStr(added_input_info).c_str());
      return FAILED;
    }
  }
  return SUCCESS;
}

Status FlowModelBuilder::BuildModel(const GraphNodePtr &graph_node,
                                    const std::vector<GeTensor> &input_tensors,
                                    FlowModelPtr &flow_model) {
  ComputeGraphPtr root_graph = nullptr;
  GE_CHECK_NOTNULL(graph_node->GetGraph());
  root_graph = GraphUtilsEx::GetComputeGraph(*graph_node->GetGraph());
  GE_CHECK_NOTNULL(root_graph);
  GE_DUMP(root_graph, "FlowGraphPreRunBegin");
  GELOGI("Build model start, graph id = %d, graph_name = %s", graph_node->GetGraphId(), root_graph->GetName().c_str());
  graph_node->SetComputeGraph(root_graph);

  FlowModelCache flow_model_cache;
  GE_CHK_STATUS_RET(flow_model_cache.Init(root_graph, var_accelerate_ctrl_), "Failed to init flow model cache");
  GE_CHK_STATUS_RET(flow_model_cache.TryLoadFlowModelFromCache(root_graph, flow_model),
                    "Failed to load flow model from cache.");
  if (flow_model != nullptr) {
    GEEVENT("Load flow model from cache success.");
    graph_node->SetFlowModel(flow_model);
    const auto compute_graph_cached = flow_model->GetRootGraph();
    GE_CHK_STATUS_RET(CheckCacheGraphIoNodesWithGraphAdded(compute_graph_cached, graph_node->GetComputeGraph()),
                     "Input nodes or outputs nodes in cached graph is not same as graph added.");
    GE_CHECK_NOTNULL(compute_graph_cached);
    auto graph_cached = GraphUtilsEx::CreateGraphPtrFromComputeGraph(compute_graph_cached);
    GE_CHECK_NOTNULL(graph_cached);
    graph_node->SetComputeGraph(compute_graph_cached);
    graph_node->SetGraph(graph_cached);
    GE_CHK_STATUS_RET(ResortAndUpdateMultiBatchContext(graph_node), "Resort and update multi batch failed.");
    return SUCCESS;
  }

  flow_model = MakeShared<FlowModel>(root_graph);
  GE_CHECK_NOTNULL(flow_model);
  flow_model->SetModelName(root_graph->GetName());
  CacheParam cache_param = {flow_model_cache.EnableCache(), flow_model_cache.ManualCheck(),
                            flow_model_cache.DebugMode()};
  Status ret = BuildModel(root_graph, input_tensors, graph_node->GetOptions(), flow_model, cache_param);
  flow_model->SetRootGraph(root_graph);  // root graph may change if parallel partition took place
  graph_node->SetComputeGraph(root_graph);
  graph_node->SetGraph(GraphUtilsEx::CreateGraphPtrFromComputeGraph(root_graph));
  if (ret == SUSPEND) {
    GE_ASSERT_SUCCESS(CacheSuspendInitNode(graph_node, flow_model_cache));
    ret = SUCCESS;
  } else {
    GE_CHK_STATUS_RET_NOLOG(ret);
    GE_CHK_STATUS_RET(flow_model_cache.TryCacheFlowModel(flow_model), "Failed to cache flow model.");
  }
  graph_node->SetFlowModel(flow_model);
  GELOGI("Build model successfully, graph id = %d, graph_name = %s",
         graph_node->GetGraphId(),
         root_graph->GetName().c_str());
  if (is_flow_graph_) {
    GE_DUMP(root_graph, "AfterBuildFlowModel");
  }
  return SUCCESS;
}

Status FlowModelBuilder::ResortAndUpdateMultiBatchContext(const GraphNodePtr &graph_node) {
  auto &batch_shapes = GetLocalOmgContext().batch_shapes;
  GE_ASSERT_SUCCESS(multibatch::InitDynamicParams(batch_shapes));
  if (batch_shapes.empty()) {
    GELOGD("There is no multi-batch options, no need resort and update dynamic batch options.");
    return SUCCESS;
  }
  // resort dynamic shape
  GE_CHK_STATUS_RET(multibatch::CheckNegativeCountOfOptions(batch_shapes),
                    "[Check][Param] Input_shape and dynamic_dims should set correct params.");
  GE_CHK_STATUS_RET(multibatch::CheckDynamicParams(batch_shapes), "[Check][Params] Invalid multi-batch param");
  const auto compute_graph = graph_node->GetComputeGraph();
  GE_CHECK_NOTNULL(compute_graph);
  GE_ASSERT_SUCCESS(ResortDynamicBatchInput(compute_graph, batch_shapes), "Resort dynamic batch config failed.");
  return GraphManager::SetRunContext(graph_node);
}

Status FlowModelBuilder::ResortDynamicBatchInput(const ComputeGraphPtr &compute_graph,
    const std::vector<std::vector<int64_t>> &batch_shapes) {
  auto data_name_and_shape = GetLocalOmgContext().user_input_dims;
  std::map<std::string, std::vector<vector<int64_t>>> data_to_dynamic_info;
  GE_CHK_STATUS_RET(multibatch::ParserDataToDynamicInfo(batch_shapes, data_name_and_shape, data_to_dynamic_info),
                    "[Parser][DataToDynamicInfo] failed.");
  if (GetLocalOmgContext().dynamic_node_type.empty()) {
    GELOGI("No need to sort dynamic dims when offline infer.");
    GetLocalOmgContext().batch_shapes = batch_shapes;
    return SUCCESS;
  }
  std::vector<NodePtr> data_nodes;
  for (const NodePtr &input_node : compute_graph->GetDirectNode()) {
    GE_CHECK_NOTNULL(input_node);
    OpDescPtr op_desc = input_node->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    if (OpTypeUtils::IsDataNode(op_desc->GetType()) && (op_desc->GetName() != kShapeDataName) &&
        (op_desc->GetName().find(kSubstrOfGetNextNosinkName) == std::string::npos)) {
      data_nodes.emplace_back(input_node);
      GELOGD("Name of data node is %s.", op_desc->GetName().c_str());
    }
  }
  if (data_nodes.empty()) {
    GetLocalOmgContext().batch_shapes = batch_shapes;
    return SUCCESS;
  }
  multibatch::SortDataNodesByName(data_nodes);
  GetLocalOmgContext().data_nodes = data_nodes;
  GE_CHK_STATUS_RET(multibatch::UpdateDataShapeByUserInput(), "Update data shape by user input failed.");

  multibatch::SortDataNodesByIndex(data_nodes);
  GE_CHK_STATUS_RET(UpdateMultiBatchContext(data_nodes, batch_shapes, data_to_dynamic_info),
                    "Update ");
  return SUCCESS;
}

Status FlowModelBuilder::UpdateMultiBatchContext(const std::vector<NodePtr> &data_nodes,
    const std::vector<std::vector<int64_t>> &batch_shapes,
    const std::map<std::string, std::vector<vector<int64_t>>> &data_to_dynamic_info) {
  auto data_name_and_shape = GetLocalOmgContext().user_input_dims;
  std::vector<std::pair<std::string, std::vector<int64_t>>> user_data_name_and_shape;
  for (size_t i = 0UL; i < data_nodes.size(); i++) {
    int32_t index = -1;
    for (size_t j = 0UL; j < data_name_and_shape.size(); ++j) {
      if (data_name_and_shape[j].first == data_nodes[i]->GetName()) {
        index = static_cast<int32_t>(j);
        break;
      }
    }
    GE_ASSERT_TRUE(index >= 0LL);
    const auto data_shape = data_name_and_shape[static_cast<size_t>(index)].second;
    user_data_name_and_shape.emplace_back(std::make_pair(data_nodes[i]->GetName(), data_shape));
  }
  GetLocalOmgContext().user_input_dims = user_data_name_and_shape;

  // sort dynamic dims with index
  std::vector<std::vector<int64_t>> new_batch_shape;
  new_batch_shape.resize(batch_shapes.size());
  for (const auto &name_and_shape : user_data_name_and_shape) {
    std::string data_name = name_and_shape.first;
    const auto iter = data_to_dynamic_info.find(data_name);
    if (iter != data_to_dynamic_info.end()) {
      const std::vector<std::vector<int64_t>> &dynamic_dim = iter->second;
      for (size_t i = 0UL; i < batch_shapes.size(); i++) {
        GE_ASSERT_TRUE(i < dynamic_dim.size());
        for (size_t j = 0UL; j < dynamic_dim[i].size(); j++) {
          new_batch_shape[i].emplace_back(dynamic_dim[i][j]);
        }
      }
    }
  }
  GetLocalOmgContext().batch_shapes = new_batch_shape;
  GELOGI("Update batch shapes and user input dims success.");
  return SUCCESS;
}

Status FlowModelBuilder::BuildModel(ComputeGraphPtr &root_graph, const std::vector<GeTensor> &input_tensors,
                                    const std::map<std::string, std::string> &options, const FlowModelPtr &flow_model,
                                    const CacheParam &cache_param) {
  GE_CHK_STATUS_RET_NOLOG(ParallelOptionParser::Instance().ParseFromOption());
  UpdateOptionsIfLoadWithQ();
  GE_CHK_STATUS_RET_NOLOG(SetDefaultHcclOptions());
  Status ret = SUCCESS;
  if (enable_heterogeneous_ || ParallelOptionParser::Instance().IsGraphParallelEnabled()) {
    bool is_data_flow_graph = false;
    (void)AttrUtils::GetBool(root_graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, is_data_flow_graph);
    if (is_data_flow_graph) {
      std::string deploy_info_path = "";
      if (GetContext().GetOption(OPTION_DATAFLOW_DEPLOY_INFO_PATH, deploy_info_path) != GRAPH_SUCCESS) {
        GELOGD("data flow deploy info path option[%s] does not exist.", OPTION_DATAFLOW_DEPLOY_INFO_PATH);
      } else {
        deploy_info_path = kDeployInfoFilePrefix + deploy_info_path;
      }
      DataFlowGraphParam df_param = {"", deploy_info_path, 0};
      GE_CHK_STATUS_RET_NOLOG(BuildDataFlowGraph(root_graph, options, flow_model, cache_param, df_param));
    } else {
      ret = BuildHeterogeneousModel(root_graph, input_tensors, options, flow_model);
    }
    GE_CHK_STATUS_RET_NOLOG(ModelRelationFlattener::Flatten(flow_model));
  } else {
    ret = BuildGeModel(root_graph, options, input_tensors, flow_model);
  }
  return ret;
}

Status FlowModelBuilder::GetEschedPriority(const ComputeGraphPtr &graph, const std::string &attr_name,
                                           std::map<std::string, int32_t> &esched_priority) const {
  if (AttrUtils::HasAttr(graph, attr_name)) {
    int64_t priority = 0;
    GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(graph, attr_name, priority), FAILED,
                           "Failed to get attr[%s] from graph[%s].", attr_name.c_str(), graph->GetName().c_str());
    GELOGD("[ModelEschedPriority]: graph name[%s], attr name[%s], value[%ld]", graph->GetName().c_str(),
           attr_name.c_str(), priority);
    esched_priority[attr_name] = static_cast<int32_t>(priority);
  }
  return SUCCESS;
}

Status FlowModelBuilder::GetModelEschedPriority(const PneModelPtr &pne_model,
                                                std::map<std::string, int32_t> &esched_priority) const {
  const auto &graph = pne_model->GetRootGraph();
  GE_CHK_STATUS_RET(GetEschedPriority(graph, ATTR_NAME_ESCHED_PROCESS_PRIORITY, esched_priority),
                    "Failed to get [%s] for graph name[%s].", ATTR_NAME_ESCHED_PROCESS_PRIORITY.c_str(),
                    graph->GetName().c_str());
  GE_CHK_STATUS_RET(GetEschedPriority(graph, ATTR_NAME_ESCHED_EVENT_PRIORITY, esched_priority),
                    "Failed to get [%s] for graph name[%s].", ATTR_NAME_ESCHED_EVENT_PRIORITY.c_str(),
                    graph->GetName().c_str());
  return SUCCESS;
}

Status FlowModelBuilder::BuildModelEschedPriority(const FlowModelPtr &flow_model) const {
  const auto &submodels = flow_model->GetSubmodels();
  std::map<std::string, std::map<std::string, int32_t>> models_esched_priority;
  for (const auto &submodel : submodels) {
    std::map<std::string, int32_t> esched_priority;
    GE_CHK_STATUS_RET(GetModelEschedPriority(submodel.second, esched_priority),
                      "Failed to get model esched priority for model[%s].", submodel.first.c_str());
    if (esched_priority.empty()) {
      continue;
    }
    if (submodel.second->GetSubmodels().empty()) {
      models_esched_priority[submodel.second->GetModelName()] = esched_priority;
      continue;
    }
    for (const auto &sub_submodel : submodel.second->GetSubmodels()) {
      models_esched_priority[sub_submodel.second->GetModelName()] = esched_priority;
    }
  }
  flow_model->SetModelsEschedPriority(models_esched_priority);
  return SUCCESS;
}

Status FlowModelBuilder::BuildEmbeddingGraph(const FlowModelPtr &flow_model, ComputeGraphPtr &compute_graph) const {
  // Check embedding service
  const char_t *file_path = nullptr;
  MM_SYS_GET_ENV(MM_ENV_ESCLUSTER_CONFIG_PATH, file_path);
  if (file_path == nullptr) {
    GELOGD("Embedding env:ESCLUSTER_CONFIG_PATH is not set.");
    return SUCCESS;
  }

  PassManager original_graph_passes;
  GE_CHK_STATUS_RET(original_graph_passes.AddPass("EmbeddingServicePass", new (std::nothrow) EmbeddingServicePass),
                    "Failed to add EmbeddingServicePass");
  const auto ret = original_graph_passes.Run(compute_graph);
  if (ret == NOT_CHANGED) {
    return SUCCESS;
  }
  if (ret != SUCCESS) {
    return ret;
  }
  // get comm group names
  std::vector<std::string> comm_group_names;
  (void)ge::AttrUtils::GetListStr(compute_graph, ATTR_NAME_COMM_GROUP_NAMES, comm_group_names);
  // save comm group names to flow model
  std::map<std::string, std::vector<uint32_t>> group_name_to_ranks;
  std::vector<uint32_t> empty_ranks;
  for (auto &group_name : comm_group_names) {
    (void)group_name_to_ranks.emplace(group_name, empty_ranks);
    GELOGD("Add group:%s to flow model on compute graph:%s.", group_name.c_str(), compute_graph->GetName().c_str());
  }
  flow_model->SetGroupNameToRankIds(group_name_to_ranks);
  return SUCCESS;
}

Status FlowModelBuilder::MergeInvokedModel(const FlowModelPtr &flow_model, const std::string &invoke_key,
                                           const FlowModelPtr &invoked_flow_model, bool invoked_by_built_in) {
  auto model_relation = flow_model->GetModelRelation();
  GE_CHECK_NOTNULL(model_relation);
  auto invoked_model_relation = invoked_flow_model->GetModelRelation();
  GE_CHECK_NOTNULL(invoked_model_relation);
  model_relation->submodel_endpoint_infos.insert(invoked_model_relation->submodel_endpoint_infos.begin(),
                                                 invoked_model_relation->submodel_endpoint_infos.end());
  model_relation->endpoints.insert(model_relation->endpoints.cend(), invoked_model_relation->endpoints.begin(),
                                   invoked_model_relation->endpoints.end());
  model_relation->invoked_model_queue_infos.insert(invoked_model_relation->invoked_model_queue_infos.begin(),
                                                 invoked_model_relation->invoked_model_queue_infos.end());
  ModelRelation::InvokedModelQueueInfo queue_info{
      invoked_model_relation->root_model_endpoint_info.input_endpoint_names,
      invoked_model_relation->root_model_endpoint_info.output_endpoint_names};
  model_relation->invoked_model_queue_infos.emplace(invoke_key, std::move(queue_info));
  auto &invoked_submodels = invoked_flow_model->GetSubmodels();
  for (auto &invoked_submodel_iter : invoked_submodels) {
    auto &invoked_submodel = invoked_submodel_iter.second;
    GE_CHECK_NOTNULL(invoked_submodel);
    (void)AttrUtils::SetBool(invoked_submodel->GetRootGraph(), kAttrNameInvokedByBuiltIn, invoked_by_built_in);
    GE_CHK_STATUS_RET(flow_model->AddSubModel(invoked_submodel, invoked_submodel->GetModelType()),
                      "Failed to add invoked sub model[%s] to root model", invoked_submodel->GetModelName().c_str());
  }
  return SUCCESS;
}

Status FlowModelBuilder::GetInputDataTensorDescs(const ComputeGraph &graph,
                                                 std::vector<GeTensorDesc> &input_tensor_descs) {
  std::map<int32_t, NodePtr> ordered_data_node_map;
  for (const auto &node : graph.GetDirectNode()) {
    GE_CHECK_NOTNULL(node);
    if (OpTypeUtils::IsDataNode(node->GetType())) {
      int32_t index = -1;
      GE_CHK_BOOL_RET_STATUS(AttrUtils::GetInt(node->GetOpDesc(), ge::ATTR_NAME_INDEX, index), FAILED,
                             "Failed to get attr[%s] for node[%s]", ge::ATTR_NAME_INDEX.c_str(),
                             node->GetName().c_str());
      GE_CHK_BOOL_RET_STATUS(ordered_data_node_map.emplace(index, node).second, FAILED,
                             "Duplicated data index %d on graph %s", index, graph.GetName().c_str());
    }
  }

  input_tensor_descs.reserve(ordered_data_node_map.size());
  for (const auto &it : ordered_data_node_map) {
    const auto op_desc = it.second->GetOpDesc();
    GE_CHECK_NOTNULL(op_desc);
    const GeTensorDesc &data_in_desc = op_desc->GetInputDesc(0);
    input_tensor_descs.emplace_back(data_in_desc.GetShape(), data_in_desc.GetFormat(), data_in_desc.GetDataType());
  }
  return SUCCESS;
}

Status FlowModelBuilder::UpdateTensorDescByOption(std::vector<GeTensorDesc> &input_tensor_descs,
                                                  const std::map<std::string, std::string> &options) {
  auto mode_iter = options.find(OPTION_EXEC_DYNAMIC_EXECUTE_MODE);
  bool enable_dynamic_execute_mode = (mode_iter != options.end()) && (mode_iter->second == "dynamic_execute");
  if (!enable_dynamic_execute_mode) {
    GELOGD("no need update by shape range, as can not find %s option in graph options or option value is empty.",
           OPTION_EXEC_DYNAMIC_EXECUTE_MODE);
    return SUCCESS;
  }
  auto iter = options.find(OPTION_EXEC_DATA_INPUTS_SHAPE_RANGE);
  bool enable_input_shape_range = (iter != options.end()) && (!iter->second.empty());
  if (!enable_input_shape_range) {
    GELOGD("no need update by shape range, as can not find %s option in graph options or option value is empty.",
           OPTION_EXEC_DATA_INPUTS_SHAPE_RANGE);
    return SUCCESS;
  }
  std::vector<std::vector<std::pair<int64_t, int64_t>>> range_vec;
  if (ParseInputShapeRange(iter->second, range_vec) != SUCCESS) {
    GELOGE(PARAM_INVALID, "[Parse][ShapeRange] Parse dynamic input shape range failed.");
    return PARAM_INVALID;
  }
  if (range_vec.size() != input_tensor_descs.size()) {
    GELOGE(PARAM_INVALID, "[Check][Param] Dynamic input shape range size is %zu, inputs size is %zu. Not match.",
           range_vec.size(), input_tensor_descs.size());
    return PARAM_INVALID;
  }

  for (size_t input_index = 0UL; input_index < range_vec.size(); ++input_index) {
    const auto &input_ranges = range_vec[input_index];
    const auto &tensor_shape = input_tensor_descs[input_index].GetShape();
    std::vector<int64_t> shape;
    // if input is unknown dim num, use input range to generate input.
    if (tensor_shape.IsUnknownDimNum()) {
      for (const auto &range : input_ranges) {
        shape.emplace_back(range.first);
      }
    } else {
      if (tensor_shape.GetDimNum() != input_ranges.size()) {
        GELOGE(PARAM_INVALID, "[Check][Param] input[%zu] dim num=%zu != input range num = %zu.", input_index,
               tensor_shape.GetDimNum(), input_ranges.size());
        return PARAM_INVALID;
      }
      for (size_t dim_idx = 0UL; dim_idx < input_ranges.size(); ++dim_idx) {
        int64_t dim = tensor_shape.GetDim(dim_idx);
        // if unknown dim, use range instead.
        dim = (dim == UNKNOWN_DIM) ? input_ranges[dim_idx].first : dim;
        shape.emplace_back(dim);
      }
    }
    input_tensor_descs[input_index].SetShape(GeShape(shape));
  }
  return SUCCESS;
}

Status FlowModelBuilder::MakeInputTensors(const ComputeGraphPtr &graph,
                                          const std::map<std::string, std::string> &options,
                                          std::vector<GeTensor> &input_tensors) {
  std::vector<GeTensorDesc> input_tensor_descs;
  GE_CHK_STATUS_RET(GetInputDataTensorDescs(*graph, input_tensor_descs), "Failed to get input tensor descs, graph[%s]",
                    graph->GetName().c_str());
  if (input_tensor_descs.empty()) {
    GELOGD("graph no input data, no need make input tensor, graph[%s].", graph->GetName().c_str());
    return SUCCESS;
  }
  GE_CHK_STATUS_RET(UpdateTensorDescByOption(input_tensor_descs, options),
                    "Failed to get update tensor desc, graph[%s]", graph->GetName().c_str());

  for (const auto &input_tensor_desc : input_tensor_descs) {
    input_tensors.emplace_back(input_tensor_desc);
  }
  return SUCCESS;
}

Status FlowModelBuilder::BuildFlowSubgraph(ComputeGraphPtr &graph, const std::vector<GeTensor> &input_tensors,
                                           const std::map<std::string, std::string> &options,
                                           FlowModelPtr &flow_model) {
  GELOGD("Begin to build flow subgraph[%s].", graph->GetName().c_str());
  // use subgraph options
  GetThreadLocalContext().SetGraphOption(options);
  // Normalize graph
  GE_CHK_STATUS_RET(GraphPrepare().NormalizeGraph(graph, options, input_tensors), "[Normalize] failed, graph_name = %s",
                    graph->GetName().c_str());

  // Infer shape
  GE_CHK_STATUS_RET(InferShapeUtils::InferShapeBeforePartition(graph),
                    "Failed to InferShapeBeforePartition, graph[%s].", graph->GetName().c_str());

  // Partition by PNE
  bool partitioned = false;
  GE_CHK_STATUS_RET(PartitionByPne(graph, partitioned), "Failed to PartitionByPne, graph[%s].",
                    graph->GetName().c_str());
  if (!partitioned) {
    GELOGD("Graph[%s] was NOT partitioned according to engines.", graph->GetName().c_str());
    GE_CHK_STATUS_RET(DoBuildGraph(graph, options, input_tensors, true, flow_model),
                      "Failed to build graph, graph[%s].", graph->GetName().c_str());
    if (flow_model->GetModelRelation() != nullptr) {
      GELOGD("Graph[%s] was build success with relation.", graph->GetName().c_str());
      return SUCCESS;
    }
    auto model_relation = MakeUnique<ModelRelation>();
    GE_CHECK_NOTNULL(model_relation);
    GE_CHK_STATUS_RET(ModelRelationBuilder().BuildForSingleModel(*graph, *model_relation),
                      "Failed to build ModelRelation from root graph: %s.", graph->GetName().c_str());
    flow_model->SetModelRelation(std::shared_ptr<ModelRelation>(model_relation.release()));
    GELOGD("Graph[%s] was build success.", graph->GetName().c_str());
    return SUCCESS;
  }

  GELOGD("Graph[%s] was partitioned according to engines.", graph->GetName().c_str());
  // Build pne models
  GE_CHK_STATUS_RET(BuildWithPartitions(graph, options, flow_model), "Failed to BuildWithPartitions");
  GELOGD("subgraph[%s] was build success.", graph->GetName().c_str());
  return SUCCESS;
}

Status FlowModelBuilder::BuildFlowSubgraph(ComputeGraphPtr graph, const std::map<std::string, std::string> &options,
                                           FlowModelPtr &flow_model) {
  GELOGD("prepare to build flow subgraph[%s].", graph->GetName().c_str());
  // generate input_tensors from node.
  std::vector<GeTensor> input_tensors;
  GE_CHK_STATUS_RET(MakeInputTensors(graph, options, input_tensors), "Failed to make input tensors, graph[%s].",
                    graph->GetName().c_str());
  return BuildFlowSubgraph(graph, input_tensors, options, flow_model);
}

Status FlowModelBuilder::CheckAndSetUdfInvokeKeys(std::shared_ptr<PneModel> pne_model,
                                                  std::shared_ptr<ModelRelation> model_relation) {
  if (pne_model->GetModelType() != PNE_ID_UDF) {
    return SUCCESS;
  }
  const auto &graph = pne_model->GetRootGraph();
  GE_CHECK_NOTNULL(graph);
  if (!AttrUtils::HasAttr(graph, dflow::ATTR_NAME_FLOW_FUNC_INVOKE_KEYS)) {
    // no attribute means no need invoke other model.
    return SUCCESS;
  }
  std::vector<std::string> invoke_keys;
  if (!AttrUtils::GetListStr(graph, dflow::ATTR_NAME_FLOW_FUNC_INVOKE_KEYS, invoke_keys) || invoke_keys.empty()) {
    GELOGW("Graph[%s] has [%s] attr but get failed or empty, model[%s].", graph->GetName().c_str(),
           dflow::ATTR_NAME_FLOW_FUNC_INVOKE_KEYS, pne_model->GetModelName().c_str());
    return SUCCESS;
  }
  auto invoke_model_queue_iter = model_relation->submodel_endpoint_infos.find(pne_model->GetModelName());
  if (invoke_model_queue_iter == model_relation->submodel_endpoint_infos.end()) {
    GELOGE(FAILED, "no invoke model queue info found in model relation, model[%s].", pne_model->GetModelName().c_str());
    return FAILED;
  }
  invoke_model_queue_iter->second.invoke_model_keys = invoke_keys;
  GELOGD("udf invoke key num=%zu, model[%s].", invoke_keys.size(), pne_model->GetModelName().c_str());
  return SUCCESS;
}

Status FlowModelBuilder::SetUdfInvokeKeysRecurively(std::shared_ptr<PneModel> pne_model,
                                                    std::shared_ptr<ModelRelation> model_relation, int32_t depth) {
  GE_CHECK_NOTNULL(pne_model);
  GE_CHECK_NOTNULL(model_relation);
  const auto &submodels = pne_model->GetSubmodels();

  // leaf model
  if (submodels.empty()) {
    return CheckAndSetUdfInvokeKeys(pne_model, model_relation);
  }
  constexpr int32_t kMaxDepth = 16;
  if (depth >= kMaxDepth) {
    GELOGE(UNSUPPORTED, "Depth limit(%d) reached", kMaxDepth);
    return UNSUPPORTED;
  }
  for (const auto &submodel : submodels) {
    GE_CHK_STATUS_RET_NOLOG(SetUdfInvokeKeysRecurively(submodel.second, pne_model->GetModelRelation(), depth + 1));
  }
  return SUCCESS;
}

Status FlowModelBuilder::MergeDataFlowLoadedModel(const DataFlowGraph &data_flow_graph,
                                                  const FlowModelPtr &flow_model) {
  size_t loaded_model_num = data_flow_graph.GetAllLoadedModels().size();
  size_t invoked_model_num = 0;
  for (const auto &loaded_model_pair : data_flow_graph.GetAllLoadedModels()) {
    const auto &graph_name = loaded_model_pair.first;
    const auto &sub_flow_model = loaded_model_pair.second;
    GE_CHK_STATUS_RET(flow_model->MergeHcomClusterInfo(*sub_flow_model), "Failed to merge hcom cluster info");
    // if model is invoked, the invoked key will be not empty.
    const auto &invoked_key = data_flow_graph.GetInvokedGraphKey(graph_name);
    if (invoked_key.empty()) {
      GE_CHK_STATUS_RET(flow_model->AddSubModel(sub_flow_model), "Failed to add loaded sub flow model to root model:%s",
                        graph_name.c_str());
    } else {
      auto invoked_by_built_in = data_flow_graph.InvokedByBuiltIn(invoked_key);
      GELOGI("sub flow model[%s] is invoked, invoke key=%s, invoked by built-in = %d",
             graph_name.c_str(), invoked_key.c_str(), static_cast<int32_t>(invoked_by_built_in));
      GE_CHK_STATUS_RET(MergeInvokedModel(flow_model, invoked_key, sub_flow_model, invoked_by_built_in),
                        "Failed to MergeInvokedModel, loaded graph_name[%s], invoked_key[%s].", graph_name.c_str(),
                        invoked_key.c_str());
      ++invoked_model_num;
    }
  }
  if (loaded_model_num > 0) {
    GEEVENT("Merge data flow loaded model end, loaded_model_num=%zu(invoked_model_num=%zu).", loaded_model_num,
            invoked_model_num);
  }
  return SUCCESS;
}

Status FlowModelBuilder::PostProcessSubFlowModel(const DataFlowGraph &data_flow_graph, const FlowModelPtr &flow_model,
                                                 const ComputeGraphPtr &subgraph, const FlowModelPtr &sub_flow_model) {
  const std::string graph_name = subgraph->GetName();
  GE_CHECK_NOTNULL(sub_flow_model);
  GE_CHK_STATUS_RET(flow_model->MergeHcomClusterInfo(*sub_flow_model), "Failed to merge hcom cluster info");
  std::string pne_id = PNE_ID_NPU;
  (void)AttrUtils::GetStr(subgraph, ATTR_NAME_PROCESS_NODE_ENGINE_ID, pne_id);
  if (pne_id == PNE_ID_UDF) {
    const auto &invoke_keys = data_flow_graph.GetInvokeKeys(graph_name);
    if (!invoke_keys.empty()) {
      GE_CHK_STATUS_RET(SetUdfInvokeKeysRecurively(sub_flow_model, sub_flow_model->GetModelRelation(), 0),
                        "Failed to set udf invoke key, graph[%s].", graph_name.c_str());
      std::string invoked_model_attrs;
      data_flow_graph.GetInvokedModelFusionAttrs(invoke_keys, invoked_model_attrs);
      if (!invoked_model_attrs.empty()) {
        const auto graph = sub_flow_model->GetRootGraph();
        GE_CHECK_NOTNULL(graph);
        (void)AttrUtils::SetStr(graph, kAttrNameInvokedModelFusionInputs, invoked_model_attrs);
        GELOGI("Set fusion attr size[%zu] for graph [%s] success.", invoked_model_attrs.size(), graph_name.c_str());
      }
    }
    GE_CHK_STATUS_RET(flow_model->AddSubModel(sub_flow_model, pne_id), "Faield to add sub flow model[%s].",
                      graph_name.c_str());
  } else {
    // if model is invoked, the invoked key will be not empty.
    const auto &invoked_key = data_flow_graph.GetInvokedGraphKey(graph_name);
    if (invoked_key.empty()) {
      sub_flow_model->SetModelName(graph_name);
      GE_CHK_STATUS_RET(flow_model->AddSubModel(sub_flow_model), "Failed to add sub flow model to root model:%s",
                        graph_name.c_str());
    } else {
      auto invoked_by_built_in = data_flow_graph.InvokedByBuiltIn(invoked_key);
      GE_CHK_STATUS_RET(MergeInvokedModel(flow_model, invoked_key, sub_flow_model, invoked_by_built_in),
                        "Failed to MergeInvokedModel, graph_name[%s], invoked_key[%s].", graph_name.c_str(),
                        invoked_key.c_str());
    }
  }
  return SUCCESS;
}

Status FlowModelBuilder::PostOfDataFlowSubGraphsBuild(const DataFlowGraph &data_flow_graph,
                                                      std::vector<std::future<Status>> &vector_future,
                                                      const std::vector<FlowModelPtr> &sub_flow_models,
                                                      const FlowModelPtr &flow_model) {
  Status result = SUCCESS;
  size_t i = 0U;
  for (const auto &graph_pair : data_flow_graph.GetAllSubgraphs()) {
    const auto &graph = graph_pair.second;
    auto ret = vector_future[i].get();
    if (ret != SUCCESS) {
      GELOGE(ret, "Failed to build dataflow graph[%s].", graph->GetName().c_str());
      result = ret;
    } else {
      const auto &sub_flow_model = sub_flow_models[i];
      ret = PostProcessSubFlowModel(data_flow_graph, flow_model, graph, sub_flow_model);
      if (ret != SUCCESS) {
        result = ret;
      }
    }
    ++i;
  }
  return result;
}

Status FlowModelBuilder::FindInvokesAndGetSubDataFlowDeployInfos(const DataFlowGraph &data_flow_graph,
           std::map<std::string, DataFlowGraphParam> &deploy_infos) const {
  for (const auto &graph_pair : data_flow_graph.GetAllSubgraphs()) {
    const auto &graph = graph_pair.second;
    if (!data_flow_graph.IsInvokedGraph(graph->GetName())) {
      continue;
    }

    bool is_data_flow_graph = false;
    (void)AttrUtils::GetBool(graph, dflow::ATTR_NAME_IS_DATA_FLOW_GRAPH, is_data_flow_graph);
    if (!is_data_flow_graph) {
      (void)AttrUtils::SetBool(graph, ATTR_NAME_DATA_FLOW_UDF_INVOKED_NN, true);
      continue;
    }

    std::string subgraph_infos;
    (void)AttrUtils::GetStr(graph, ATTR_NAME_DATA_FLOW_SUB_DATA_FLOW_DEPLOY_INFOS, subgraph_infos);

    const auto &parent_pp_name = data_flow_graph.IsRootDataFlow() ? graph->GetName() + "/"
                                 : data_flow_graph.GetDataFlowScope() + graph->GetName() + "/";
    // key: graph name, value: df scope to deploy info
    deploy_infos[graph->GetName()] = {parent_pp_name, subgraph_infos, data_flow_graph.GetDataFlowDepth() + 1};
  }
  return SUCCESS;
}

Status FlowModelBuilder::CheckInvokedDataFlowDepth(uint32_t depth) {
  constexpr uint32_t kMaxDepth = 4U;
  if (depth > kMaxDepth) {
    GELOGE(FAILED, "Dataflow graph depth is over 4.");
    return FAILED;
  }
  return SUCCESS;
}

Status FlowModelBuilder::BuildDataFlowSubGraphs(const DataFlowGraph &data_flow_graph,
                                                const std::map<std::string, std::string> &options,
                                                const FlowModelPtr &flow_model, const CacheParam &cache_param) {
  std::vector<std::future<Status>> vector_future;
  std::vector<FlowModelPtr> sub_flow_models(data_flow_graph.GetAllSubgraphs().size(), nullptr);
  const std::string cache_dir = FlowModelCache::GetCacheDirFromContext();
  const std::string graph_key = FlowModelCache::GetGraphKeyFromContext();
  size_t i = 0U;
  std::map<std::string, DataFlowGraphParam> invoked_deploy_infos;
  FindInvokesAndGetSubDataFlowDeployInfos(data_flow_graph, invoked_deploy_infos);
  // use default 16 multi thread
  uint32_t thread_num = data_flow_graph.IsRootDataFlow() ? 16U : 1U;
  ThreadPool thread_pool("ge_hetc_bld", thread_num);
  for (const auto &graph_pair : data_flow_graph.GetAllSubgraphs()) {
    auto &sub_flow_model = sub_flow_models[i++];
    auto func = [this, &data_flow_graph, &graph_pair, &options, &cache_dir, &graph_key, &invoked_deploy_infos,
                 &sub_flow_model, &cache_param]() -> Status {
      auto graph = graph_pair.second;
      const std::string graph_name = graph->GetName();
      std::string pne_id = PNE_ID_NPU;
      (void)AttrUtils::GetStr(graph, ATTR_NAME_PROCESS_NODE_ENGINE_ID, pne_id);
      (void)AttrUtils::SetStr(graph, ATTR_NAME_DATA_FLOW_DATA_FLOW_SCOPE, data_flow_graph.GetDataFlowScope());
      GE_TRACE_START(BuildDataFlowSubGraph);
      FlowModelCache sub_flow_model_cache;
      GE_CHK_STATUS_RET(sub_flow_model_cache.InitSubmodelCache(graph, cache_dir, graph_key),
                        "Failed to init subgraphs flow model cache, graph[%s].", graph_name.c_str());
      GE_CHK_STATUS_RET(sub_flow_model_cache.TryLoadFlowModelFromCache(graph, sub_flow_model),
                        "Failed to load flow model from cache, graph[%s].", graph_name.c_str());
      if (sub_flow_model != nullptr) {
        GEEVENT("Load flow model from cache successfully, graph[%s], pne[%s].", graph_name.c_str(), pne_id.c_str());
        GE_CHK_STATUS_RET(UpdateDeployInfo(graph, sub_flow_model), "Failed to update deploy info for graph[%s].",
                          graph_name.c_str());
      } else {
        sub_flow_model = MakeShared<FlowModel>(graph);
        GE_CHECK_NOTNULL(sub_flow_model);
        if (pne_id == PNE_ID_UDF) {
          GE_CHK_STATUS_RET(this->DoBuildGraph(graph, options, {}, true, sub_flow_model),
                            "Failed to build graph, graph[%s].", graph_name.c_str());
          sub_flow_model->SetModelName(graph_name);
          if (sub_flow_model->GetModelRelation() == nullptr) {
            auto sub_model_relation = MakeUnique<ModelRelation>();
            GE_CHECK_NOTNULL(sub_model_relation);
            GE_CHK_STATUS_RET(ModelRelationBuilder().BuildForSingleModel(*graph, *sub_model_relation),
                              "Failed to build model relation for graph[%s].", graph_name.c_str());
            sub_flow_model->SetModelRelation(std::shared_ptr<ModelRelation>(sub_model_relation.release()));
          }
        } else {
          const auto iter_ret = invoked_deploy_infos.find(graph_name);
          if (iter_ret != invoked_deploy_infos.end()) {
            // is invoked flow graph
            GE_CHK_STATUS_RET(CheckInvokedDataFlowDepth(iter_ret->second.df_depth),
                              "Failed to build data flow graph %s", graph_name.c_str());
            GE_CHK_STATUS_RET(BuildDataFlowGraph(graph, options, sub_flow_model, cache_param, iter_ret->second),
                              "Failed to build data flow graph %s", graph_name.c_str());
          } else {
            const auto &subgraph_options = data_flow_graph.GetGraphBuildOptions(graph_name);
            GE_CHK_STATUS_RET_NOLOG(this->BuildFlowSubgraph(graph, subgraph_options, sub_flow_model));
          }
        }

        GE_CHK_STATUS_RET(ModelRelationFlattener::Flatten(sub_flow_model), "Failed to flatten flow model[%s].",
                          graph_name.c_str());
        GE_CHK_STATUS_RET(sub_flow_model_cache.TryCacheFlowModel(sub_flow_model), "Failed to cache flow model[%s].",
                          graph_name.c_str());
      }
      std::string trace_log = "building data flow subgraph[" + graph_name + "], pne=" + pne_id;
      GE_COMPILE_TRACE_TIMESTAMP_END(BuildDataFlowSubGraph, trace_log.c_str());
      return SUCCESS;
    };
    std::future<Status> f = thread_pool.commit(func);
    GE_CHK_BOOL_RET_STATUS(f.valid(), FAILED, "Failed to build graph[%s].", graph_pair.second->GetName().c_str());
    vector_future.emplace_back(std::move(f));
  }
  GEEVENT("Submit dataflow graph[%s] all subgraph build task end, task num=%zu, subgraph num=%zu",
          data_flow_graph.GetName().c_str(), vector_future.size(), data_flow_graph.GetAllSubgraphs().size());
  GE_CHK_STATUS_RET(PostOfDataFlowSubGraphsBuild(data_flow_graph, vector_future, sub_flow_models, flow_model),
                    "Failed to build dataflow graph[%s].", data_flow_graph.GetName().c_str());
  return BuildModelEschedPriority(flow_model);
}

Status FlowModelBuilder::BuildDataFlowGraph(ComputeGraphPtr &root_graph,
                                            const std::map<std::string, std::string> &options,
                                            const FlowModelPtr &flow_model, const CacheParam &cache_param,
                                            const DataFlowGraphParam &df_param) {
  GE_TRACE_START(BuildDataFlowGraph);
  DataFlowGraph data_flow_graph(root_graph, df_param.df_scope, cache_param.enable_cache,
                                cache_param.manual_check, df_param.df_depth);
  GE_CHK_STATUS_RET_NOLOG(data_flow_graph.Initialize());
  GE_CHK_STATUS_RET(DataFlowGraphAutoDeployer::AutoDeployDataFlowGraph(data_flow_graph, df_param.deploy_info),
                    "Auto deploy data flow graph[%s] failed.", data_flow_graph.GetName().c_str());
  GE_CHK_STATUS_RET(DataFlowGraphAutoDeployer::UpdateFlowFuncDeployInfo(data_flow_graph),
                    "Update data flow graph[%s]'s deploy info failed.", data_flow_graph.GetName().c_str());
  // data flow graph must be flow graph
  is_flow_graph_ = true;
  // Normalize graph
  GE_CHK_STATUS_RET(graph_prepare_->NormalizeGraph(root_graph, options, {}),
                    "[Normalize] failed, graph_name = %s", root_graph->GetName().c_str());
  GE_CHK_STATUS_RET(FlowGraphPartitioner::SupplementFlowAttr(root_graph),
                    "Failed to supplement flow attr for graph[%s].", root_graph->GetName().c_str());
  std::unique_ptr<ModelRelation> model_relation;
  GE_CHK_STATUS_RET(DataFlowGraphModelRelationBuilder().BuildFromDataFlowGraph(data_flow_graph, model_relation),
                    "Failed to build ModelRelation from root graph: %s", root_graph->GetName().c_str());
  flow_model->SetModelRelation(std::shared_ptr<ModelRelation>(model_relation.release()));
  GE_CHK_STATUS_RET(MergeDataFlowLoadedModel(data_flow_graph, flow_model),
                    "Failed to merge data flow loaded models, graph: %s", root_graph->GetName().c_str());
  GE_CHK_BOOL_RET_STATUS(!data_flow_graph.GetAllSubgraphs().empty(), FAILED,
                         "The subgraphs is empty, please check your graph.");
  GE_CHK_STATUS_RET(BuildDataFlowSubGraphs(data_flow_graph, options, flow_model, cache_param),
                    "Failed to build data flow graph[%s].", root_graph->GetName().c_str());
  const auto &logic_dev_id_to_mem_cfg = root_graph->TryGetExtAttr(ATTR_NAME_DATA_FLOW_DEVICE_MEM_CFG,
      std::map<std::string, std::pair<uint32_t, uint32_t>>());
  flow_model->SetLogicDeviceToMemCfg(logic_dev_id_to_mem_cfg);
  // graph options may be changed by subgraph option, need reset root graph options
  GetThreadLocalContext().SetGraphOption(options);
  GE_CHK_STATUS_RET(RemoveDataFlowSubgraphs(flow_model, cache_param),
                    "Remove all subgraphs from dataflow root graph failed.");
  std::string trace_log = "building data flow graph[" + root_graph->GetName() + "]";
  GE_COMPILE_TRACE_TIMESTAMP_END(BuildDataFlowGraph, trace_log.c_str());
  return SUCCESS;
}

Status FlowModelBuilder::RemoveDataFlowSubgraphs(const FlowModelPtr &flow_model, const CacheParam &cache_param) {
  // subgraph cache whitout whole graph remove subgraphs
  if (cache_param.enable_cache && cache_param.debug_mode) {
    const auto compute_graph = flow_model->GetRootGraph();
    GE_CHECK_NOTNULL(compute_graph);
    auto subgraphs = compute_graph->GetAllSubgraphs();
    for (const auto &graph : subgraphs) {
      compute_graph->RemoveSubgraph(graph->GetName());
    }
    GEEVENT("Remove all subgraphs from root graph while subgraph cache is enable.");
  }
  return SUCCESS;
}

Status FlowModelBuilder::BuildPneModels(const ComputeGraphPtr &root_graph,
                                        const std::map<std::string, std::string> &options,
                                        const FlowModelPtr &flow_model) {
  GE_ASSERT_SUCCESS(tp::TensorParallelUtils::SinkSubgraphsOwnerShipToPartitionGraph(root_graph),
                    "[Sink][Subgraph] for graph:%s failed.", root_graph->GetName().c_str());
  GE_CHK_STATUS_RET(BuildWithPartitions(root_graph, options, flow_model), "Failed to BuildWithPartitions");
  GE_ASSERT_SUCCESS(PostProcessMultiGraphs(flow_model), "Set model type failed.");
  return BuildModelEschedPriority(flow_model);
}

Status FlowModelBuilder::BuildHeterogeneousModel(ComputeGraphPtr &root_graph,
                                                 const std::vector<GeTensor> &input_tensors,
                                                 const std::map<std::string, std::string> &options,
                                                 const FlowModelPtr &flow_model) {
  // 1. Normalize graph, convert fileconstant to const
  GE_CHK_STATUS_RET(graph_prepare_->NormalizeGraph(root_graph, options, input_tensors),
                    "[Normalize] failed, graph_name = %s", root_graph->GetName().c_str());
  if (!OfflineModelConfigParser::Instance().IsActive()) {
    // 2 Graph passes, generate embedding subgraph
    GE_CHK_STATUS_RET(BuildEmbeddingGraph(flow_model, root_graph), "Failed to run passes for graph[%s].",
                      root_graph->GetName().c_str());
    if (ParallelOptionParser::Instance().IsLoadShardedGraphMode()) {
      GELOGI("On load shard graph mode, graph:%s for load, do not need to shard graph.", root_graph->GetName().c_str());
      GE_ASSERT_SUCCESS(tp::TensorParallelUtils::RecoverShardedGraphs(root_graph),
                        "[Load][ShardedGraphs] graph:%s failed", root_graph->GetName().c_str());
      return BuildPneModels(root_graph, options, flow_model);
    }
    // 3. Infer shape
    GE_CHK_STATUS_RET_NOLOG(InferShapeUtils::InferShapeBeforePartition(root_graph));
    // 4. Gen deploy plan
    GE_CHK_STATUS_RET_NOLOG(OptimizeBeforePartition(root_graph));
    bool is_partitioned = false;
    auto ret = PartitionByAutoDeploy(GetThreadLocalContext().GetAllOptions(), root_graph, is_partitioned);
    GE_CHK_BOOL_RET_SPECIAL_STATUS(ret == SUSPEND, SUSPEND, "[%s] AutoDeployPass returned SUSPEND",
                                   root_graph->GetName().c_str());
    GE_CHK_STATUS_RET(ret, "[%s] Failed to partition by AutoDeployPass", root_graph->GetName().c_str());
    bool is_partitioned_by_semi_auto = false;
    if (!is_partitioned) {
      // 5. or Partition by PNE
      GE_CHK_STATUS_RET_NOLOG(PartitionByPne(root_graph, is_partitioned_by_semi_auto));
      ret = PartitionBySemiAutoDeploy(GetThreadLocalContext().GetAllOptions(), root_graph, is_partitioned_by_semi_auto);
      GE_CHK_BOOL_RET_SPECIAL_STATUS(ret == SUSPEND, SUSPEND, "[%s] SemiAutoDeployPass returned SUSPEND",
                                     root_graph->GetName().c_str());
      GE_CHK_STATUS_RET(ret, "[%s] Failed to partition by SemiAutoDeployPass", root_graph->GetName().c_str());
      GELOGD("Graph[%s] was partitioned according to engines.", root_graph->GetName().c_str());
    } else {
      GELOGD("Graph[%s] was partitioned by AutoDeployPass. subgraph count = %zu", root_graph->GetName().c_str(),
             root_graph->GetAllSubgraphs().size());
    }
    if (ParallelOptionParser::Instance().IsTargetShardedGraph() ||
        ParallelOptionParser::Instance().IsTargetGraphStrategy()) {
      GELOGI("[%s] Do deploy pass returned SUCCESS, do not need compile.", root_graph->GetName().c_str());
      return SUCCESS;
    }
    if (!(is_partitioned || is_partitioned_by_semi_auto)) {
      GELOGD("Graph[%s] was NOT partitioned according to engines.", root_graph->GetName().c_str());
      ret = DoBuildGraph(root_graph, options, input_tensors, false, flow_model);
      GE_CHK_STATUS_RET(ret, "Failed to build graph[%s].", root_graph->GetName().c_str());
      return BuildModelEschedPriority(flow_model);
    }
  }

  // 6. Build pne models
  return BuildPneModels(root_graph, options, flow_model);
}

Status FlowModelBuilder::BuildGeModel(ComputeGraphPtr &compute_graph,
                                      const std::map<std::string, std::string> &options,
                                      const vector<GeTensor> &input_tensors,
                                      const FlowModelPtr &flow_model) {
  AssignDefaultEngine(compute_graph);
  return DoBuildGraph(compute_graph, options, input_tensors, false, flow_model);
}

void FlowModelBuilder::AssignDefaultEngine(const ComputeGraphPtr &compute_graph) {
  const auto &process_node_engine_id = GetContext().GetHostExecFlag() ? PNE_ID_CPU : PNE_ID_NPU;
  (void) ge::AttrUtils::SetStr(compute_graph, ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, process_node_engine_id);
}

Status FlowModelBuilder::PartitionByPne(const ComputeGraphPtr &compute_graph,
                                        bool &partitioned) {
  GE_CHK_STATUS_RET(HeterogeneousPartitioner(compute_graph).Partition(),
                    "[Call][Partition] for Graph:%s by pipeline Failed",
                    compute_graph->GetName().c_str());
  (void) AttrUtils::GetBool(compute_graph, ATTR_NAME_PARALLEL_SHARDED, partitioned);
  if (!partitioned) {
    AssignDefaultEngine(compute_graph);
  }
  return SUCCESS;
}

Status FlowModelBuilder::InitProcessNodeEngines(const std::map<std::string, std::string> &options,
                                                GraphManager *impl,
                                                Executor *executor) {
  auto &engines = ProcessNodeEngineManager::GetInstance().GetEngines();
  if (engines.find(PNE_ID_NPU) == engines.cend()) {
    GELOGW("[Initialize][NPUProcessNodeEngine] is not registered.");
    auto creator = []() -> ::ge::ProcessNodeEngine * {
      return new(std::nothrow) NPUProcessNodeEngine();
    };
    ProcessNodeEngineRegisterar pne_register __attribute__((unused))(PNE_ID_NPU, creator);
  }

  for (auto &process_node_engine_pair : engines) {
    GE_CHECK_NOTNULL(process_node_engine_pair.second);
    auto engine_id = process_node_engine_pair.first;
    // every graph manger has one ProcessNodeEngine instance
    auto pne = ProcessNodeEngineManager::GetInstance().CloneEngine(engine_id);
    if (pne != nullptr) {
      process_node_engines_[engine_id] = pne;
      GE_CHK_STATUS_RET(pne->Initialize(options),
                        "[Initialize][ProcessNodeEngine] %s failed.",
                        pne->GetEngineName().c_str());
      // special ProcessNodeEngine process
      if ((pne->GetEngineName() == PNE_ID_NPU) || (pne->GetEngineName() == PNE_ID_CPU)
          || (pne->GetEngineName() == PNE_ID_PS)) {
        auto engine_impl = MakeShared<NpuProcessNodeEngineImpl>(impl);
        GE_CHECK_NOTNULL(engine_impl);
        pne->SetImpl(engine_impl);
      }
    }
  }
  GE_CHK_STATUS_RET_NOLOG(InitForGraphParallel(executor));
  return SUCCESS;
}

Status FlowModelBuilder::InitForGraphParallel(Executor *executor) {
  const auto session_id = GetContext().SessionId();
  auto &parallel_option = ParallelOptionParser::Instance();
  GE_CHK_STATUS_RET_NOLOG(parallel_option.ParseFromOption());
  if (parallel_option.IsGraphParallelEnabled()) {
    graph_parallel_manager_ =
        GraphParallelManager::Create(parallel_option.GetGraphParallelOption(), session_id, executor);
    GE_CHECK_NOTNULL(graph_parallel_manager_);
    const auto &build_func = [this](const ComputeGraphPtr &compute_graph,
                                    const GraphNodePtr &graph_node,
                                    const FlowModelPtr &flow_model) {
      GE_CHK_STATUS_RET(BuildWithPartitions(compute_graph, graph_node->GetOptions(), flow_model),
                        "Build with partitions failed.");
      FlowModelCache flow_model_cache;
      GE_CHK_STATUS_RET(flow_model_cache.Init(compute_graph, nullptr), "Flowmodel cache init failed.");
      return flow_model_cache.TryCacheFlowModel(flow_model);
    };
    graph_parallel_manager_->SetBuildGraphFunc(build_func);
    GELOGI("Graph parallel manager initialized, session_id = %lu, is auto deploy = %d",
           session_id,
           parallel_option.IsAutoDeploy());
  } else {
    GELOGI("Graph parallel is not enabled, session_id = %lu", session_id);
  }
  return SUCCESS;
}

void FlowModelBuilder::Finalize() {
  for (auto &pne_pair : process_node_engines_) {
    if (pne_pair.second != nullptr) {
      Status ret = pne_pair.second->Finalize();
      if (ret != SUCCESS) {
        GELOGE(ret, "[Finalize] %s process node engine failed!", pne_pair.first.c_str());
      }
    }
  }
  process_node_engines_.clear();
  if (graph_parallel_manager_ != nullptr) {
    graph_parallel_manager_->Finalize();
  }
}

Status FlowModelBuilder::TryLoadCompiledGraphFromCache(const ComputeGraphPtr &root_graph, ComputeGraphPtr &compiled_graph_cached) {
  FlowModelCache flow_model_cache;
  FlowModelPtr flow_model;
  GraphRebuildStateCtrl ctrl;
  GE_CHK_STATUS_RET(flow_model_cache.Init(root_graph, &ctrl));
  GE_CHK_STATUS_RET(flow_model_cache.TryLoadFlowModelFromCache(root_graph, flow_model),
                    "Failed to load flow model from cache.");
  GE_ASSERT_NOTNULL(flow_model);
  compiled_graph_cached = flow_model->GetRootGraph();
  return SUCCESS;
}

Status FlowModelBuilder::BuildWithPartitions(const ComputeGraphPtr &root_graph,
                                             const std::map<std::string, std::string> &options,
                                             const FlowModelPtr &flow_model) {
  std::vector<ComputeGraphPtr> subgraphs = root_graph->GetAllSubgraphs();
  // make sure subgraphs can be used as root graph
  for (const auto &subgraph : subgraphs) {
    subgraph->SetParentGraph(nullptr);
  }
  std::map<std::string, std::vector<uint32_t>> dev_id_and_engine_to_rank_ids;
  std::map<tp::DeviceIndex, std::vector<int32_t>> device_mapping;
  GE_CHK_STATUS_RET_NOLOG(AllocateRankId(root_graph, dev_id_and_engine_to_rank_ids, device_mapping, *flow_model));
  is_flow_graph_ = true;
  auto &parallel_option = ParallelOptionParser::Instance();
  if (parallel_option.IsAutoDeploy() || parallel_option.GetTensorParallelGraphOption().is_enabled) {
    DisableOptimizationsForTensorParallel();
  }
  if (!GraphDeploymentOptimizerImpl::CanFuseVars(subgraphs)) {
    GraphDeploymentOptimizerImpl::DisableVariableFusion();
  }
  GE_CHK_STATUS_RET_NOLOG(BuildSubgraphsWithMultiThreads(root_graph, options, subgraphs, parallel_option, flow_model));
  std::unique_ptr<ModelRelation> model_relation;
  GE_CHK_STATUS_RET(ModelRelationBuilder().BuildFromRootGraph(*root_graph, model_relation),
                    "Failed to build ModelRelation from root graph: %s.",
                    root_graph->GetName().c_str());
  GE_CHK_STATUS_RET(ModelRelationBuilder::SetLogicPeerRankForEndpoints(dev_id_and_engine_to_rank_ids, model_relation),
                    "Failed to SetLogicPeerRankForEndpoints.");
  ModelRelationReader::LogDebugString(*model_relation);
  flow_model->SetModelRelation(std::shared_ptr<ModelRelation>(model_relation.release()));
  GE_CHK_STATUS_RET_NOLOG(AssignRankId(flow_model->GetSubmodels(), dev_id_and_engine_to_rank_ids,
                                       device_mapping, *flow_model));
  return SUCCESS;
}

Status FlowModelBuilder::BuildSubgraphsWithMultiThreads(const ComputeGraphPtr &root_graph,
                                                        const std::map<std::string, std::string> &options,
                                                        const std::vector<ComputeGraphPtr> &subgraphs,
                                                        const ParallelOptionParser &parallel_option,
                                                        const FlowModelPtr &flow_model) {
  size_t thread_num = 1U;
  if (parallel_option.IsGraphParallelEnabled()) {
    // 当前只有TP切分场景才使能子图并行编译，避免子图间相互依赖
    thread_num = std::min(subgraphs.size(), kMaxThreadNum);
  }
  ThreadPool build_thread_pool("ge_hetc_bld", thread_num);
  std::vector<std::future<Status>> build_futures;
  std::vector<NodePtr> orig_parent_nodes;
  for (auto &pne_compute_graph : subgraphs) {
    GE_CHECK_NOTNULL(pne_compute_graph);
    pne_compute_graph->SetGraphID(root_graph->GetGraphID());
    pne_compute_graph->SetSessionID(root_graph->GetSessionID());
    NodePtr original_parent_node = pne_compute_graph->GetParentNode();
    GE_CHECK_NOTNULL(original_parent_node);
    auto fut = build_thread_pool.commit([this, pne_compute_graph, original_parent_node, &options, &flow_model,
                                         &parallel_option]() -> Status {
      GELOGI("Begin to build pne compute graph:%s", pne_compute_graph->GetName().c_str());
      ParallelOptionParser::Instance() = parallel_option;
      GE_CHK_GRAPH_STATUS_RET(PneModelBuilder::PreProcessSubgraphAttrs(pne_compute_graph),
                              "PreProcessSubgraphAttrs failed. graph = %s", pne_compute_graph->GetName().c_str());
      std::vector<GeTensor> input_tensors;
      GE_CHK_STATUS_RET_NOLOG(PneModelBuilder::CreateNodeInputTensor(original_parent_node, input_tensors));
      GE_CHK_STATUS_RET_NOLOG(DoBuildGraph(pne_compute_graph, options, input_tensors, true, flow_model));
      GELOGI("Success to build pne compute graph:%s", pne_compute_graph->GetName().c_str());
      return SUCCESS;
    });
    build_futures.emplace_back(std::move(fut));
    orig_parent_nodes.emplace_back(std::move(original_parent_node));
  }
  for (size_t i = 0U; i < subgraphs.size(); ++i) {
    auto &fut = build_futures[i];
    GE_CHK_STATUS_RET(fut.get(), "Failed to build subgraph:%s", subgraphs[i]->GetName().c_str());
  }
  for (size_t i = 0U; i < subgraphs.size(); ++i) {
    auto &orig_parent_node = orig_parent_nodes[i];
    // infer shape between subgraphs
    GE_CHK_STATUS_RET_NOLOG(InferShapeUtils::PropagateSubgraphOutputDescs(subgraphs[i], orig_parent_node));
  }
  return SUCCESS;
}

Status FlowModelBuilder::DoBuildGraph(const ComputeGraphPtr &compute_graph,
                                      const std::map<std::string, std::string> &options,
                                      const std::vector<GeTensor> &input_tensors,
                                      const bool is_engine_partitioned,
                                      const FlowModelPtr &flow_model) {
  ProcessNodeEnginePtr process_node_engine;
  GE_CHK_STATUS_RET_NOLOG(GetEngine(compute_graph, process_node_engine));
  const auto &pne_id = process_node_engine->GetEngineName();
  bool user_set_host_flag = GetContext().GetHostExecFlag();
  // set host placement flag if user not set
  if (!user_set_host_flag) {
    UpdateThreadLocalOptions(pne_id);
  }
  PneModelBuilder model_builder(*process_node_engine, compute_graph, options);
  model_builder.SetIsEnginePartitioned(is_engine_partitioned);
  model_builder.SetIsFuzzStage(is_fuzz_stage_);
  GE_CHK_STATUS_RET_NOLOG(model_builder.ParallelPartition());
  is_flow_graph_ = is_flow_graph_ || model_builder.IsParallelPartitioned();
  std::map<std::string, std::vector<uint32_t>> device_index_to_rank_ids;
  std::map<tp::DeviceIndex, std::vector<int32_t>> device_mapping;
  GE_CHK_STATUS_RET_NOLOG(
      AllocateRankId(model_builder.GetGraph(), device_index_to_rank_ids, device_mapping, *flow_model));
  PneModelPtr pne_model = nullptr;
  GE_CHK_STATUS_RET_NOLOG(model_builder.BuildModel(input_tensors, pne_model));
  if (pne_model != nullptr) {
    GE_CHK_STATUS_RET_NOLOG(
        AssignRankId(pne_model->GetSubmodels(), device_index_to_rank_ids, device_mapping, *flow_model));
    (void) AttrUtils::SetStr(pne_model->GetRootGraph(), ATTR_NAME_PROCESS_NODE_ENGINE_ID, pne_id);
    GE_CHK_STATUS_RET(flow_model->AddSubModel(pne_model, pne_id),
                      "[Add][Submodel] failed, graph = %s",
                      compute_graph->GetName().c_str());
  }
  // clear host placement flag if user not set
  if (!user_set_host_flag) {
    ClearThreadLocalOptions(pne_id);
  }
  return SUCCESS;
}

Status FlowModelBuilder::GetEngine(const ComputeGraphPtr &compute_graph, ProcessNodeEnginePtr &engine) {
  std::string pne_id = PNE_ID_NPU;
  (void) AttrUtils::GetStr(compute_graph, ATTR_NAME_PROCESS_NODE_ENGINE_ID, pne_id);
  engine = process_node_engines_[pne_id];
  GE_CHK_BOOL_RET_STATUS(engine != nullptr,
                         GE_CLI_GE_NOT_INITIALIZED,
                         "[Run][GetEngine] failed for graph: [%s], engine: [%s].",
                         compute_graph->GetName().c_str(), pne_id.c_str());
  return SUCCESS;
}

void FlowModelBuilder::UpdateThreadLocalOptions(const std::string &pne_id) {
  std::map<std::string, std::string> graph_options = GetThreadLocalContext().GetAllGraphOptions();
  if ((pne_id == PNE_ID_CPU) || (pne_id == PNE_ID_PS)) {
    graph_options[GE_OPTION_EXEC_PLACEMENT] = "HOST";
  } else {
    graph_options.erase(GE_OPTION_EXEC_PLACEMENT);
  }
  GetThreadLocalContext().SetGraphOption(graph_options);
}

void FlowModelBuilder::ClearThreadLocalOptions(const std::string &pne_id) {
  std::map<std::string, std::string> graph_options = GetThreadLocalContext().GetAllGraphOptions();
  if ((pne_id == PNE_ID_CPU) || (pne_id == PNE_ID_PS)) {
    graph_options.erase(GE_OPTION_EXEC_PLACEMENT);
  }
  GetThreadLocalContext().SetGraphOption(graph_options);
}

bool FlowModelBuilder::IsFuzzStage(const ComputeGraphPtr &root_graph) {
  auto graph_stage = static_cast<int64_t>(GraphStage::GRAPH_STAGE_RESERVED);
  (void) AttrUtils::GetInt(root_graph, kGraphDumpStage, graph_stage);
  if (graph_stage == static_cast<int64_t>(GraphStage::GRAPH_STAGE_FUZZ)) {
    return true;
  }
  return false;
}

bool FlowModelBuilder::IsFlowGraph() const {
  return is_flow_graph_;
}

Status FlowModelBuilder::PartitionByAutoDeploy(const std::map<std::string, std::string> &options,
                                               ComputeGraphPtr &root_graph,
                                               bool &is_partitioned) {
  if (!ParallelOptionParser::Instance().IsAutoDeploy()) {
    return SUCCESS;
  }
  graph_parallel_manager_->SetBuildOptions(options);
  return graph_parallel_manager_->OptimizeForGraphParallel(root_graph, is_partitioned);
}

Status FlowModelBuilder::PartitionBySemiAutoDeploy(const std::map<std::string, std::string> &options,
                                                   ComputeGraphPtr &root_graph,
                                                   bool &is_partitioned) {
  if (!ParallelOptionParser::Instance().IsSemiAutoDeploy()) {
    return SUCCESS;
  }
  graph_parallel_manager_->SetBuildOptions(options);
  return graph_parallel_manager_->OptimizeForGraphParallel(root_graph, is_partitioned);
}

Status FlowModelBuilder::AllocateRankId(const ComputeGraphPtr &compute_graph,
                                        std::map<std::string, std::vector<uint32_t>> &dev_id_and_engine_to_rank_ids,
                                        std::map<tp::DeviceIndex, std::vector<int32_t>> &device_mapping,
                                        FlowModel &flow_model) {
  const auto &group_name_to_device_ids =
      compute_graph->TryGetExtAttr<std::map<std::string, std::vector<std::string>>>(ATTR_NAME_HCOM_GROUPS, {});
  if (group_name_to_device_ids.empty()) {
    return SUCCESS;
  }
  GE_CHK_BOOL_RET_STATUS(flow_model.GetDeviceToRankIds().empty(), FAILED,
                         "[%s] Tensor Parallel with multiple subgraph is not enabled, try using auto graph parallel",
                         compute_graph->GetName().c_str());
  const auto &device_index_and_logic_dev_id = GetOrderedLogicDeviceIds(compute_graph, device_mapping);
  GE_CHK_BOOL_RET_STATUS(!device_index_and_logic_dev_id.empty(), PARAM_INVALID, "Attr %s not set",
                         ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID.c_str());
  GELOGI("[%s] Allocate rank id start.", compute_graph->GetName().c_str());
  std::map<std::string, std::vector<uint32_t>> device_id_to_rank_ids;
  for (const auto &iter : device_index_and_logic_dev_id) {
    const auto &device_index = iter.first;
    const auto &dev_id_and_engine = iter.second;
    const uint32_t rank_id = static_cast<uint32_t>(dev_id_and_engine_to_rank_ids.size());
    device_id_to_rank_ids[ToDeviceId(dev_id_and_engine, device_index.engine_type)].emplace_back(rank_id);
    dev_id_and_engine_to_rank_ids[ToDeviceIdAndEngine(dev_id_and_engine, device_index.engine_type)]
        .emplace_back(rank_id);
    GELOGD("dev_id_and_engine = %s, indices = %s, device_id = %s, rank id = %u",
           ToDeviceIdAndEngine(dev_id_and_engine, device_index.engine_type).c_str(),
           ToString(device_index.indices).c_str(), ToDeviceId(dev_id_and_engine, device_index.engine_type).c_str(),
           rank_id);
  }
  for (const auto &iter : dev_id_and_engine_to_rank_ids) {
    const auto &dev_id_and_engine = iter.first;
    for (const uint32_t rank_id : iter.second) {
      GELOGI("dev_id_and_engine = %s, rank_id = %u.", dev_id_and_engine.c_str(), rank_id);
    }
  }

  std::map<std::string, std::vector<uint32_t>> group_to_rank_ids;
  for (const auto &iter : group_name_to_device_ids) {
    const auto &group_name = iter.first;
    const auto &device_ids = iter.second;
    auto &rank_ids = group_to_rank_ids[group_name];
    for (const auto &device_id_str : device_ids) {
      GE_CHK_BOOL_RET_STATUS(!dev_id_and_engine_to_rank_ids[device_id_str].empty(),
                             PARAM_INVALID,
                             "invalid device id: %s",
                             device_id_str.c_str());
      rank_ids.emplace_back(dev_id_and_engine_to_rank_ids[device_id_str].front());
      GELOGI("group_name: %s, add rank_id: %u.",
             group_name.c_str(),
             dev_id_and_engine_to_rank_ids[device_id_str].front());
    }
  }
  auto graph_options = GetThreadLocalContext().GetAllGraphOptions();
  const auto &hcom_rank_mapping = GenerateRankMapping(device_id_to_rank_ids);
  const auto &hcom_group_list = GenerateHcomGroupList(group_to_rank_ids);
  graph_options[OPTION_EXEC_HCOM_RANK_MAPPING] = hcom_rank_mapping;
  graph_options[OPTION_EXEC_HCOM_GROUPLIST] = hcom_group_list;
  GE_CHK_STATUS_RET_NOLOG(HcclOfflineOptionBuilder::Instance().CheckAndUpdateNodeInfos(device_id_to_rank_ids));
  graph_options[OPTION_EXEC_RANK_TABLE] = HcclOfflineOptionBuilder::Instance().GetLogicRankTable();
  GetThreadLocalContext().SetGraphOption(graph_options);
  GELOGI("Set %s = %s, %s = %s, %s = %s",
         OPTION_EXEC_HCOM_RANK_MAPPING, hcom_rank_mapping.c_str(),
         OPTION_EXEC_HCOM_GROUPLIST, hcom_group_list.c_str(),
         OPTION_EXEC_RANK_TABLE, HcclOfflineOptionBuilder::Instance().GetLogicRankTable().c_str());
  flow_model.SetDeviceToRankIds(device_id_to_rank_ids);
  flow_model.SetGroupNameToRankIds(group_to_rank_ids);
  GELOGI("[%s] Allocate rank id ended", compute_graph->GetName().c_str());
  return SUCCESS;
}

std::set<std::pair<tp::DeviceIndex, std::vector<int32_t>>, CompareIdVec> FlowModelBuilder::GetOrderedLogicDeviceIds(
    const ComputeGraphPtr &compute_graph, std::map<tp::DeviceIndex, std::vector<int32_t>> &device_mapping) {
  std::set<std::pair<tp::DeviceIndex, std::vector<int32_t>>, CompareIdVec> ret;
  auto attr_ptr = compute_graph->GetExtAttr<std::map<tp::DeviceIndex, std::vector<int32_t>>>(
      ATTR_NAME_DEVICE_INDEX_TO_LOGIC_DEVICE_ID);
  if (attr_ptr == nullptr) {
      return ret;
  }
  device_mapping = *attr_ptr;
  if (device_mapping.empty()) {
    return ret;
  }
  for (const auto &logic_device_id_and_device_index : device_mapping) {
    if (!logic_device_id_and_device_index.second.empty()) {
      std::pair<tp::DeviceIndex, std::vector<int32_t>> ordered_logical_device_ids{
          logic_device_id_and_device_index.first,
          logic_device_id_and_device_index.second};
      ret.emplace(ordered_logical_device_ids);
    }
  }
  return ret;
}

Status FlowModelBuilder::PostProcessMultiGraphs(const FlowModelPtr &flow_model) const {
  if (!OfflineModelConfigParser::Instance().IsActive()) {
    return SUCCESS;
  }
  std::map<std::string, uint32_t> model_name_to_rank_ids;
  for (auto &name_to_submodel : flow_model->GetSubmodels()) {
    auto &submodel = name_to_submodel.second;
    GE_CHECK_NOTNULL(submodel);
    const auto compute_graph = submodel->GetRootGraph();
    GE_CHECK_NOTNULL(compute_graph);
    uint32_t rank_id;
    GE_ASSERT_SUCCESS(OfflineModelConfigParser::Instance().GetRankIdBySubmodelName(compute_graph->GetName(), rank_id),
                      "Get rank id by submodel name %s failed,", compute_graph->GetName().c_str());
    model_name_to_rank_ids[name_to_submodel.first] = rank_id;
    if (OfflineModelConfigParser::Instance().IsCpuModel(name_to_submodel.first)) {
      submodel->SetModelType(PNE_ID_CPU);
      GELOGD("Set model %s is CPU model.", name_to_submodel.first.c_str());
    }
  }
  if (!OfflineModelConfigParser::Instance().IsWithHcomInfo()) {
    GELOGW("Can not find hcom group names and rank ids info in model ralation config.");
    return SUCCESS;
  }
  std::map<std::string, std::vector<uint32_t>> device_id_to_rank_ids;
  GE_ASSERT_SUCCESS(OfflineModelConfigParser::Instance().GetLogicDeviceIdToRankIds(device_id_to_rank_ids),
                    "Get logic device ids to rank ids failed.");
  std::map<std::string, std::vector<uint32_t>> group_name_to_rank_ids;
  GE_ASSERT_SUCCESS(OfflineModelConfigParser::Instance().GetGroupNameToRankIds(group_name_to_rank_ids),
                    "Get group name to rank ids failed.");
  flow_model->SetModelNameToRankId(model_name_to_rank_ids);
  flow_model->SetDeviceToRankIds(device_id_to_rank_ids);
  flow_model->SetGroupNameToRankIds(group_name_to_rank_ids);
  return SUCCESS;
}

Status FlowModelBuilder::SetDefaultHcclOptions() const {
  if (!HcclOfflineOptionBuilder::Instance().GetIsOffline()) {
    GELOGI("Online mode need not to set these option before generate hccl task");
    return SUCCESS;
  }
  auto graph_options = GetThreadLocalContext().GetAllGraphOptions();
  graph_options[OPTION_EXEC_RANK_TABLE] = HcclOfflineOptionBuilder::Instance().GetLogicRankTable();
  std::string hcom_group_name_to_ranks;
  std::string hcom_groups_info;
  // 离线前端切分场景group name根据配置文件生成
  if (OfflineModelConfigParser::Instance().IsWithHcomInfo()) {
    GE_ASSERT_SUCCESS(OfflineModelConfigParser::Instance().GetCfgGroupNameTable(hcom_groups_info),
                      "Get hcom group info failed in multi graph offline mode.");
    GEEVENT("Get hcom_groups_info:%s", hcom_groups_info.c_str());
  }
  if (hcom_groups_info.empty()) {
    hcom_groups_info = HcclOfflineOptionBuilder::Instance().GetDefaultGroupNameTable();
  }
  GEEVENT("Get hcom_groups_info:%s", hcom_groups_info.c_str());
  graph_options[OPTION_EXEC_HCOM_GROUPLIST] = hcom_groups_info;
  graph_options[OPTION_HCCL_COMPILER_OFFLINE] = HcclOfflineOptionBuilder::Instance().GetIsOffline() ? "1" : "0";
  if (graph_options[SOC_VERSION].empty()) {
    graph_options[SOC_VERSION] = HcclOfflineOptionBuilder::Instance().GetSocVersion();
  }
  GetThreadLocalContext().SetGraphOption(graph_options);
  const std::string &numa_config_json_string = HcclOfflineOptionBuilder::Instance().GetNumaConfigStr();
  if (!numa_config_json_string.empty()) {
    auto &global_options_mutex = GetGlobalOptionsMutex();
    const std::lock_guard<std::mutex> lock(global_options_mutex);
    auto &global_options = GetMutableGlobalOptions();
    global_options[OPTION_NUMA_CONFIG] = numa_config_json_string;
    GetThreadLocalContext().SetGlobalOption(global_options);
    GELOGI("Set %s = %s", OPTION_NUMA_CONFIG, numa_config_json_string.c_str());
  }
  return SUCCESS;
}

std::string FlowModelBuilder::GenerateRankMapping(
    const std::map<std::string, std::vector<uint32_t>> &device_id_to_rank_ids) {
  std::stringstream builder;
  for (const auto &device_id_and_rank_ids : device_id_to_rank_ids) {
    const auto &device_id = device_id_and_rank_ids.first;
    const auto &rank_ids = device_id_and_rank_ids.second;
    for (const auto rank_id : rank_ids) {
      builder << '{';
      builder << R"("rank_id": ")" << rank_id << "\",";
      builder << R"("device_index": [)" << StringUtils::ReplaceAll(device_id, ":", ",") << "]";
      builder << "},";
    }
  }
  auto entries = builder.str();
  entries = entries.substr(0U, entries.length() - 1);
  const auto &hcom_rank_mapping = "[" + entries + "]";
  return hcom_rank_mapping;
}

std::string FlowModelBuilder::GenerateHcomGroupList(
    const std::map<std::string, std::vector<uint32_t>> &group_to_rank_ids) {
  std::vector<HcomCommGroup> comm_groups;
  for (const auto &group_and_rank_ids : group_to_rank_ids) {
    comm_groups.emplace_back(HcomCommGroup{group_and_rank_ids.first, group_and_rank_ids.second});
  }
  try {
    nlohmann::json j = comm_groups;
    return j.dump();
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "Generate comm groups failed, exception = %s", e.what());
    return "[]";
  }
}

Status FlowModelBuilder::AssignRankId(const std::map<std::string, std::shared_ptr<PneModel>> &submodels,
                                      const std::map<std::string, std::vector<uint32_t>> &dev_id_and_engine_to_rank_ids,
                                      const std::map<tp::DeviceIndex, std::vector<int32_t>> &device_mapping,
                                      FlowModel &flow_model) {
  if (dev_id_and_engine_to_rank_ids.empty() || device_mapping.empty()) {
    return SUCCESS;
  }
  std::map<std::string, uint32_t> model_name_to_rank_id;
  for (const auto &name_and_submodel : submodels) {
    const auto &model_name = name_and_submodel.first;
    const auto &pne_model = name_and_submodel.second;
    if ((pne_model->GetModelType() == PNE_ID_NPU) || (pne_model->GetModelType() == PNE_ID_CPU)) {
      // 获取pne_model对应的root_graph对应的device_index
      std::string device_index_json_str;
      tp::DeviceIndex device_index;
      GE_ASSERT_NOTNULL(pne_model->GetRootGraph(), "pne_model: %s, pne_model->GetRootGraph() is nullptr.",
                        pne_model->GetModelName().c_str());
      // skip 半自动
      if (!AttrUtils::GetStr(pne_model->GetRootGraph(), ge::ATTR_NAME_DEVICE_INDEX, device_index_json_str)) {
        continue;
      }
      GE_ASSERT_SUCCESS(tp::TensorParallelAttrs::FromJson(device_index_json_str, device_index));
      // example: 0:0:0:HOST_CPU  or 0:0:0:NPU
      const auto &dev_id_iter = device_mapping.find(device_index);
      GE_ASSERT_TRUE(dev_id_iter != device_mapping.end(),
                     "dev_id_iter == device_mapping.end(), device_index:%s",
                     device_index.DebugString().c_str());
      const auto &dev_id_and_engine = ToDeviceIdAndEngine(dev_id_iter->second, device_index.engine_type);
      GELOGI("dev_id_and_engine:%s", dev_id_and_engine.c_str());
      const auto &iter = dev_id_and_engine_to_rank_ids.find(dev_id_and_engine);
      // skip master/slave
      if (iter == dev_id_and_engine_to_rank_ids.cend()) {
        GELOGI("The ids in device_mapping of %s is empty.", device_index.DebugString().c_str());
        continue;
      }
      GE_CHK_BOOL_RET_STATUS(!iter->second.empty(), FAILED, "invalid dev_id_and_engine: %s.",
                             dev_id_and_engine.c_str());
      auto rank_id = iter->second.front();
      GELOGI("submodel name: %s, dev_id_and_engine: %s, rank_id: %u.",
             model_name.c_str(),
             dev_id_and_engine.c_str(),
             rank_id);
      model_name_to_rank_id[model_name] = rank_id;
    }
  }
  flow_model.SetModelNameToRankId(model_name_to_rank_id);
  GELOGI("[%s] Allocate rank id ended", flow_model.GetRootGraph()->GetName().c_str());
  return SUCCESS;
}

Status FlowModelBuilder::OptimizeBeforePartition(ComputeGraphPtr &compute_graph) {
  NamesToPass node_passes;
  IdentityPass identity_pass(false);
  node_passes.emplace_back("OptimizeBeforePartition::IdentityPass", &identity_pass);
  GE_CHK_STATUS_RET(GEPass(compute_graph).Run(node_passes));
  node_passes.clear();

  PassManager pass_manager;
  GE_CHK_STATUS_RET(pass_manager.AddPass("OptimizeBeforePartition::SameTransdataBreadthFusionPass",
                                         new(std::nothrow) SameTransdataBreadthFusionPass));
  GE_CHK_STATUS_RET(pass_manager.AddPass("OptimizeBeforePartition::TransOpWithoutReshapeFusionPass",
                                         new(std::nothrow) TransOpWithoutReshapeFusionPass));
  GE_CHK_STATUS_RET(pass_manager.AddPass("OptimizeBeforePartition::TransOpBreadthFusionPass",
                                         new(std::nothrow) TransOpBreadthFusionPass));
  GE_CHK_STATUS_RET(pass_manager.Run(compute_graph),
                    "Failed to run graph optimize passes before partition, graph = %s",
                    compute_graph->GetName().c_str());

  CastRemovePass cast_remove_pass;
  TransOpSymmetryEliminationPass trans_op_symmetry_elimination_pass;
  ReplaceWithEmptyConstPass replace_with_empty_const_pass;
  DimensionComputePass dimension_compute_pass;
  UselessControlOutRemovePass useless_control_out_remove_pass;
  node_passes.emplace_back("OptimizeBeforePartition::CastRemovePass", &cast_remove_pass);
  node_passes.emplace_back("OptimizeBeforePartition::TransOpSymmetryEliminationPass",
                           &trans_op_symmetry_elimination_pass);
  node_passes.emplace_back("OptimizeBeforePartition::ReplaceWithEmptyConstPass", &replace_with_empty_const_pass);
  node_passes.emplace_back("OptimizeBeforePartition::DimensionComputePass", &dimension_compute_pass);
  node_passes.emplace_back("OptimizeBeforePartition::UselessControlOutRemovePass", &useless_control_out_remove_pass);
  GE_CHK_STATUS_RET(GEPass(compute_graph).Run(node_passes),
                    "Failed to run node optimize passes before partition, graph = %s",
                    compute_graph->GetName().c_str());
  return SUCCESS;
}

std::string FlowModelBuilder::ToDeviceId(const std::vector<int32_t> &id_vec,
                                         const std::string &engine_type) {
  if (id_vec.empty()) {
    return "";
  }
  auto id_vec_tmp = id_vec;
  const size_t device_id_pos = 2;
  if (engine_type == PNE_ID_CPU && id_vec_tmp.size() > device_id_pos) {
    id_vec_tmp[device_id_pos] = -1;
  }
  std::string device_id = std::to_string(id_vec_tmp[0U]);
  for (size_t i = 1U; i < id_vec_tmp.size(); ++i) {
    device_id.append(":").append(std::to_string(id_vec_tmp[i]));
  }
  return device_id;
}

std::string FlowModelBuilder::ToDeviceIdAndEngine(const std::vector<int32_t> &id_vec,
                                                  const std::string &engine_type) {
  if (id_vec.empty()) {
    return "";
  }
  std::string device_id_and_engine;
  for (const auto &id : id_vec) {
    device_id_and_engine.append(std::to_string(id)).append(":");
  }
  device_id_and_engine.append(engine_type);
  return device_id_and_engine;
}

void FlowModelBuilder::DisableOptimizationsForTensorParallel() {
  static const std::vector<std::string> kPassNames {
    "RemoveSameConstPass"
  };
  std::string disable_optimization;
  if (GetContext().GetOption(OPTION_DISABLE_OPTIMIZATIONS, disable_optimization) == GRAPH_SUCCESS) {
    return;
  }

  disable_optimization = StringUtils::Join(kPassNames.cbegin(), kPassNames.cend(), ",");
  GELOGI("Optimizations disabled due to performing tensor parallel, set option [%s] = [%s]",
         OPTION_DISABLE_OPTIMIZATIONS, disable_optimization.c_str());
  auto graph_options = GetThreadLocalContext().GetAllGraphOptions();
  graph_options[OPTION_DISABLE_OPTIMIZATIONS] = disable_optimization;
  GetThreadLocalContext().SetGraphOption(graph_options);
}

Status FlowModelBuilder::UpdateDeployInfo(const ComputeGraphPtr &graph, const FlowModelPtr &flow_model) {
  std::string logic_device_id;
  std::string redundant_logic_device_id;
  (void)AttrUtils::GetStr(graph, ATTR_NAME_LOGIC_DEV_ID, logic_device_id);
  (void)AttrUtils::GetStr(graph, ATTR_NAME_REDUNDANT_LOGIC_DEV_ID, redundant_logic_device_id);
  for (const auto &sub_model : flow_model->GetSubmodels()) {
    GE_CHECK_NOTNULL(sub_model.second);
    std::string old_logic_device_id = sub_model.second->GetLogicDeviceId();
    if (old_logic_device_id != logic_device_id) {
        sub_model.second->SetLogicDeviceId(logic_device_id);
        GELOGD("Update logic device id from[%s] to [%s] for model[%s].", old_logic_device_id.c_str(),
               logic_device_id.c_str(), sub_model.first.c_str());
    }
    std::string old_redundant_logic_device_id = sub_model.second->GetRedundantLogicDeviceId();
    if (old_redundant_logic_device_id != redundant_logic_device_id) {
        sub_model.second->SetRedundantLogicDeviceId(redundant_logic_device_id);
        GELOGD("Update redundant logic device id from[%s] to [%s] for model[%s].",
               old_redundant_logic_device_id.c_str(),
               redundant_logic_device_id.c_str(), sub_model.first.c_str());
    }
  }
  return SUCCESS;
}

// if load model with queue, need set "ge.exec.graphIOMemAllocMode" null to support zero memory copy
void FlowModelBuilder::UpdateOptionsIfLoadWithQ() const {
  if (ExecutionRuntime::IsHeterogeneousHost()) {
    std::map<std::string, std::string> graph_options = GetThreadLocalContext().GetAllGraphOptions();
    graph_options.erase(OPTION_GRAPH_IO_MEM_ALLOC_MODE);
    GetThreadLocalContext().SetGraphOption(graph_options);
    GELOGD("Remove ge.exec.graphIOMemAllocMode option to support zero memory copy");
  }
  return;
}

void InferShapeUtils::UpdateTensorDesc(const GeTensorDesc &src, GeTensorDesc &dst) {
  dst.SetOriginShape(src.GetOriginShape());
  dst.SetShape(src.GetShape());
  dst.SetDataType(src.GetDataType());
  dst.SetOriginDataType(src.GetOriginDataType());
  dst.SetFormat(src.GetFormat());
  dst.SetOriginFormat(src.GetOriginFormat());
  std::vector<std::pair<int64_t, int64_t>> src_shape_range;
  src.GetShapeRange(src_shape_range);
  dst.SetShapeRange(src_shape_range);
  dst.SetOriginShapeRange(src_shape_range);
  ge::TensorUtils::SetRealDimCnt(dst, static_cast<uint32_t>(src.GetShape().GetDims().size()));
  GELOGD("UpdatePeerInputDesc from src Node: shape: [%s], datatype: %s, original datatype is %s."
         "To dst Node: shape: [%s], datatype: %s, original datatype is %s.",
         src.GetShape().ToString().c_str(),
         TypeUtils::DataTypeToSerialString(src.GetDataType()).c_str(),
         TypeUtils::DataTypeToSerialString(src.GetOriginDataType()).c_str(),
         dst.GetShape().ToString().c_str(),
         TypeUtils::DataTypeToSerialString(dst.GetDataType()).c_str(),
         TypeUtils::DataTypeToSerialString(dst.GetOriginDataType()).c_str());
}

Status InferShapeUtils::UpdateTensorDescFromGraphToParentNode(const ComputeGraphPtr &subgraph,
                                                              const NodePtr &parent_node) {
  GE_CHECK_NOTNULL(subgraph);
  GE_CHECK_NOTNULL(parent_node);
  const auto netoutput = subgraph->FindFirstNodeMatchType(NETOUTPUT);
  if (netoutput != nullptr) {
    const auto &netoutput_op = netoutput->GetOpDesc();
    for (size_t idx = 0UL; idx < netoutput_op->GetInputsSize(); ++idx) {
      // Partitioner should ensure order
      // skip the offload fake outputDesc
      if (idx >= parent_node->GetAllOutDataAnchorsSize()) {
        continue;
      }

      const auto &in_tensor = netoutput_op->GetInputDesc(static_cast<uint32_t>(idx));
      auto parent_out_tensor = parent_node->GetOpDesc()->MutableOutputDesc(idx);
      GE_CHECK_NOTNULL(parent_out_tensor, ", [%s] failed to get output tensor desc, index = %zu, subgraph = %s",
                       parent_node->GetName().c_str(), idx, subgraph->GetName().c_str());
      InferShapeUtils::UpdateTensorDesc(in_tensor, *parent_out_tensor);
    }
  }
  return SUCCESS;
}

Status InferShapeUtils::UpdateGraphDataOutTensorByIndex(const ComputeGraphPtr &subgraph,
                                                        const GeTensorDesc &out_tensor,
                                                        const int32_t index) {
  GE_CHECK_NOTNULL(subgraph);
  for (const auto &node : subgraph->GetDirectNode()) {
    if (node->GetType() == DATA) {
      int32_t data_index = 0;
      bool has_attr = ge::AttrUtils::GetInt(node->GetOpDesc(), ATTR_NAME_INDEX, data_index);
      GELOGD("Update subgraph[%s] parent node index=%d, peer_idx=%d, has_attr=%d", subgraph->GetName().c_str(),
             index, data_index, has_attr);
      if (has_attr && (index == data_index)) {
        auto data_out_tensor = node->GetOpDesc()->MutableOutputDesc(0U);
        auto data_in_tensor = node->GetOpDesc()->MutableInputDesc(0U);
        GE_CHECK_NOTNULL(data_out_tensor);
        GE_CHECK_NOTNULL(data_in_tensor);
        InferShapeUtils::UpdateTensorDesc(out_tensor, *data_out_tensor);
        InferShapeUtils::UpdateTensorDesc(out_tensor, *data_in_tensor);
        break;
      }
    }
  }
  return SUCCESS;
}

Status InferShapeUtils::PropagateSubgraphOutputDescs(const ComputeGraphPtr &subgraph, const NodePtr &parent_node) {
  // update tensorDesc from graph to node
  GE_CHK_STATUS_RET(InferShapeUtils::UpdateTensorDescFromGraphToParentNode(subgraph, parent_node),
                    "Failed to update tensor desc to parent node, graph = %s", subgraph->GetName().c_str());
  // update tensorDesc to peer output node
  GE_CHK_STATUS_RET(PropagateOutputDescs(parent_node),
                    "Failed to propagate output tensor desc, graph = %s, parent node = %s",
                    subgraph->GetName().c_str(),
                    parent_node->GetName().c_str());
  return SUCCESS;
}

Status InferShapeUtils::PropagateOutputDescs(const NodePtr &node) {
  GE_CHECK_NOTNULL(node);
  auto op_desc = node->GetOpDesc();
  GE_CHECK_NOTNULL(op_desc);
  for (const auto &peer_node_and_anchor : node->GetOutDataNodesAndAnchors()) {
    const auto &peer_node = peer_node_and_anchor.first;
    auto peer_op_desc = peer_node->GetOpDesc();
    GE_CHECK_NOTNULL(peer_op_desc);

    const auto &peer_in_anchor = peer_node_and_anchor.second;
    auto peer_idx = peer_in_anchor->GetIdx();
    auto out_anchor = peer_in_anchor->GetPeerOutAnchor();
    GE_CHECK_NOTNULL(out_anchor);
    const auto &output_tensor = op_desc->GetOutputDesc(out_anchor->GetIdx());
    GELOGD("src tensor = [%s:%d], dst tensor = [%s:%d]",
           node->GetName().c_str(), out_anchor->GetIdx(),
           peer_node->GetName().c_str(), peer_idx);
    const auto &peer_input_desc = peer_op_desc->MutableInputDesc(peer_idx);
    GE_CHECK_NOTNULL(peer_input_desc);
    UpdateTensorDesc(output_tensor, *peer_input_desc);

    if (peer_op_desc->GetType() == PARTITIONEDCALL) {
      // 3) update tensorDesc from peer output node to peer graph
      const auto &peer_subgraph = NodeUtils::GetSubgraph(*peer_node, 0);
      GE_CHECK_NOTNULL(peer_subgraph);
      GE_CHK_STATUS_RET(InferShapeUtils::UpdateGraphDataOutTensorByIndex(peer_subgraph, output_tensor, peer_idx));
    }
  }
  return SUCCESS;
}

Status InferShapeUtils::InferShapeBeforePartition(ComputeGraphPtr &root_graph) {
  // InferShape流程涉及常量折叠,Identity的常量折叠会将const折叠成另一个name，导致后续无法继承切分策略
  // 故在常量折叠之前，将能够优化的Identity先优化掉
  NamesToPass node_passes;
  IdentityPass identity_pass(false);
  node_passes.emplace_back("OptimizeBeforeInferShape::IdentityPass", &identity_pass);
  GE_CHK_STATUS_RET(GEPass(root_graph).Run(node_passes));

  GE_CHK_STATUS_RET(GraphUtilsEx::InferOriginFormat(root_graph), "Failed to invoke InferOriginFormat");
  GraphRebuildStateCtrl graph_rebuild_state_ctrl;
  ResourceContextMgr resource_context_mgr;
  GE_CHK_STATUS_RET(GraphPrepare::InferShapeForPreprocess(root_graph, &graph_rebuild_state_ctrl, &resource_context_mgr),
                    "[InferShape] failed, graph_name = %s", root_graph->GetName().c_str());
  GELOGD("[InferShape] succeeded, graph_name = %s", root_graph->GetName().c_str());
  return SUCCESS;
}
}  // namespace ge
