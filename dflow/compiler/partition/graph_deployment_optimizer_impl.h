/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_PARTITION_GRAPH_DEPLOYMENT_OPTIMIZER_IMPL_H_
#define AIR_COMPILER_PNE_PARTITION_GRAPH_DEPLOYMENT_OPTIMIZER_IMPL_H_

#include <map>
#include "external/ge/ge_api_types.h"
#include "graph/compute_graph.h"
#include "dflow/base/manager/heterogeneous_var_manager.h"

namespace ge {
class GraphDeploymentOptimizerImpl {
 public:
  using PartitionFunc = std::function<Status(ComputeGraphPtr &compute_graph, bool &is_partitioned)>;
  using InferGraphDeploymentFunc = std::function<Status(ComputeGraphPtr &compute_graph)>;
  using BuildGraphFunc = std::function<Status(const ComputeGraphPtr &root_graph, const GraphNodePtr &graph_node,
                                              const FlowModelPtr &flow_model)>;

  explicit GraphDeploymentOptimizerImpl(ComputeGraphPtr &compute_graph);
  virtual ~GraphDeploymentOptimizerImpl() = default;
  Status OptimizeDeployment(bool &is_partitioned);

  static Status PartitionByGraphDeployment(const ComputeGraphPtr &compute_graph, ComputeGraphPtr &optimized_graph);

  static Status InferGraphDeployment(ComputeGraphPtr &compute_graph);

  static bool CanFuseVars(const std::vector<ComputeGraphPtr> &root_graphs);

  static void DisableVariableFusion();

  static void RecoverInitGraphOption(const ComputeGraphPtr &graph);

 private:
  friend class GraphDeploymentOptimizerBuilder;
  Status SetResolvedVarDeployment(std::set<std::string> &var_to_deploy);

  Status RecordShardedInitGraph(const ComputeGraphPtr &init_graph,
                                const std::string &original_graph_name,
                                const std::map<std::string, std::string> &original_graph_options,
                                const ComputeGraphPtr &partial_init_graph) const;
  Status UpdateInitGraphState(
      const uint32_t calc_graph_id,
      const std::map<std::string, HeterogeneousVarManager::DeploymentInfo> &var_deployments,
      const GraphNodePtr &graph_node);

  Status CollectVarDeployments(std::set<std::string> &&var_names,
                               std::map<std::string, HeterogeneousVarManager::DeploymentInfo> &var_deployments) const;

  virtual Status DoPartition(ComputeGraphPtr &compute_graph);
  Status BuildVarInitGraph(const ComputeGraphPtr &partial_init_graph,
                           const GraphNodePtr &graph_node,
                           const FlowModelPtr &partial_flow_model);
  static void UpdateInitGraphOptions(const std::map<std::string, std::string> &org_graph_options,
                                     std::map<std::string, std::string> &graph_options);
  static Status ConstructInitGraphNode(const ComputeGraphPtr &init_graph,
                                       const std::map<std::string, std::string> &graph_options,
                                       GraphNodePtr &graph_node);
  static Status PartitionGraphInParallel(const ComputeGraphPtr &compute_graph, ComputeGraphPtr &optimized_graph);

  ComputeGraphPtr &compute_graph_;
  GraphDeploymentOptimizerImpl::PartitionFunc partition_func_;
  InferGraphDeploymentFunc infer_graph_deployment_func_;
  BuildGraphFunc build_graph_func_;
  HeterogeneousVarManager::LoadModelFunc load_model_func_;
  HeterogeneousVarManager::ExecModelFunc exec_model_func_;
  HeterogeneousVarManager *het_var_manager_ = nullptr;
};

class GraphDeploymentOptimizerBuilder {
 public:
  explicit GraphDeploymentOptimizerBuilder(ComputeGraphPtr &compute_graph)
      : instance_(compute_graph) {
  }

  GraphDeploymentOptimizerImpl Build() const {
    return instance_;
  }

  GraphDeploymentOptimizerBuilder &HeterogeneousVarManager(HeterogeneousVarManager *het_var_manager) {
    instance_.het_var_manager_ = het_var_manager;
    return *this;
  }

  GraphDeploymentOptimizerBuilder &PartitionFunc(GraphDeploymentOptimizerImpl::PartitionFunc partition_func) {
    instance_.partition_func_ = std::move(partition_func);
    return *this;
  }

  GraphDeploymentOptimizerBuilder &InferGraphDeploymentFunc(
      GraphDeploymentOptimizerImpl::InferGraphDeploymentFunc infer_graph_deployment_func) {
    instance_.infer_graph_deployment_func_ = std::move(infer_graph_deployment_func);
    return *this;
  }

  GraphDeploymentOptimizerBuilder &BuildGraphFunc(GraphDeploymentOptimizerImpl::BuildGraphFunc build_graph_func) {
    instance_.build_graph_func_ = std::move(build_graph_func);
    return *this;
  }

  GraphDeploymentOptimizerBuilder &LoadModelFunc(HeterogeneousVarManager::LoadModelFunc load_model_func) {
    instance_.load_model_func_ = std::move(load_model_func);
    return *this;
  }

  GraphDeploymentOptimizerBuilder &ExecModelFunc(HeterogeneousVarManager::ExecModelFunc exec_model_func) {
    instance_.exec_model_func_ = std::move(exec_model_func);
    return *this;
  }

  GraphDeploymentOptimizerImpl instance_;
};

class InitGraphCropHelper {
 public:
  InitGraphCropHelper(ComputeGraphPtr init_graph,
                      const std::map<std::string, HeterogeneousVarManager::DeploymentInfo> &var_deployments);
  Status CropGraph();
  bool IsCompleted() const {
    return var_names_to_keep_.empty();
  }

  const ComputeGraphPtr &GetGraph() const {
    return cropped_graph_;
  }

  const std::vector<size_t> &GetDataIndices() const;

 private:
  void AssignVarDeploymentAttrs();
  Status CacheConstantTensors();  // 防止copy graph时产生2份tensor的内存
  Status RestoreConstantTensors();
  static Status DoCropGraph(const ComputeGraphPtr &compute_graph,
                            const std::set<std::string> &var_names_to_keep);
  Status ResolveDataIndexMapping();

  ComputeGraphPtr init_graph_;
  const std::map<std::string, HeterogeneousVarManager::DeploymentInfo> &var_deployments_;
  ComputeGraphPtr cropped_graph_;
  std::vector<size_t> data_indices_;
  std::vector<NodePtr> var_nodes_to_crop_;
  std::set<std::string> var_names_to_crop_;
  std::set<std::string> var_names_to_keep_;
  std::map<std::string, GeTensor> cached_tensors_;
};
}  // namespace ge

#endif // AIR_COMPILER_PNE_PARTITION_GRAPH_DEPLOYMENT_OPTIMIZER_IMPL_H_
