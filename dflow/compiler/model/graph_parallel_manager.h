/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_MODEL_GRAPH_PARALLEL_MANAGER_H_
#define AIR_COMPILER_PNE_MODEL_GRAPH_PARALLEL_MANAGER_H_

#include "common/model/executor.h"
#include "dflow/base/manager/heterogeneous_var_manager.h"
#include "dflow/compiler/partition/graph_deployment_optimizer_impl.h"
#include "dflow/compiler/model/flow_model_deploy_planner.h"
#include "graph/parallelism/graph_parallel_option.h"

namespace ge {
class GraphParallelManager {
 public:
  static std::unique_ptr<GraphParallelManager> Create(const GraphParallelOption &graph_parallel_option,
                                                      const uint64_t session_id,
                                                      Executor *executor);
  GraphParallelManager(const GraphParallelOption &graph_parallel_option, const uint64_t session_id, Executor *executor);
  virtual ~GraphParallelManager() = default;

  void SetBuildOptions(const map<std::string, std::string> &build_options);
  Status Initialize();
  void Finalize() const;
  Status OptimizeForGraphParallel(ComputeGraphPtr &root_graph, bool &is_partitioned);
  void SetBuildGraphFunc(const GraphDeploymentOptimizerImpl::BuildGraphFunc &build_graph_func);
  const GraphParallelOption &GetGraphParallelOption() const;
  void SetInitGraphNode(const GraphNodePtr &graph_node);

 protected:
  virtual Status DoInitialize() = 0;
  void SetPartitionFunc(const GraphDeploymentOptimizerImpl::PartitionFunc &partition_func);
  void SetInferGraphDeploymentFunc(
      const GraphDeploymentOptimizerImpl::InferGraphDeploymentFunc &infer_graph_deployment_func);
  const std::map<std::string, std::string> &GetBuildOptions() const;
  virtual bool NeedOptimize(const ComputeGraphPtr &compute_graph);
  static bool IsVarIsInitGraph(const ComputeGraph &compute_graph);

 private:
  Status OptimizePartitioned(ComputeGraphPtr &root_graph, bool &is_partitioned);
  Status OptimizeOne(ComputeGraphPtr &compute_graph, bool &is_partitioned);
  static Status SetTensorDeployment(const GeTensorDescPtr &tensor_desc, const tp::DeviceIndex &device_index);
  static Status PreDeployDataAndNetOutput(const ComputeGraphPtr &compute_graph);
  static Status MergeExtAttr(const ConstComputeGraphPtr &from_graph, const ComputeGraphPtr &to_graph);
  GraphParallelOption graph_parallel_option_;
  uint64_t session_id_;
  Executor *model_executor_ = nullptr;
  std::map<std::string, std::string> build_options_;
  std::shared_ptr<HeterogeneousVarManager> het_var_manager_;
  GraphDeploymentOptimizerImpl::PartitionFunc partition_func_;
  GraphDeploymentOptimizerImpl::InferGraphDeploymentFunc infer_graph_deployment_func_;
  GraphDeploymentOptimizerImpl::BuildGraphFunc build_graph_func_;
};

class AutoDeployGraphParallelManager : public GraphParallelManager {
 public:
  AutoDeployGraphParallelManager(const GraphParallelOption &graph_parallel_option,
                                 const uint64_t session_id,
                                 Executor *executor);
  ~AutoDeployGraphParallelManager() override = default;
 protected:
  Status DoInitialize() override;

 private:
  Status DoPartition(ComputeGraphPtr &compute_graph, bool &is_partitioned);
  FlowModelDeployPlannerPtr flow_model_deploy_planner_;
};

class SemiAutoDeployGraphParallelManager : public GraphParallelManager {
 public:
  SemiAutoDeployGraphParallelManager(const GraphParallelOption &graph_parallel_option,
                                     const uint64_t session_id,
                                     Executor *executor);
 protected:
  bool NeedOptimize(const ComputeGraphPtr &compute_graph) override;
  Status DoInitialize() override;
 private:
  Status DoPartition(ComputeGraphPtr &compute_graph, bool &is_partitioned) const;
};
}  // namespace ge

#endif  // AIR_COMPILER_PNE_MODEL_GRAPH_PARALLEL_MANAGER_H_
