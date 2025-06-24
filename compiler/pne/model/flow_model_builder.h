/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_GRAPH_MANAGER_FLOW_MODEL_BUILDER_H_
#define AIR_COMPILER_GRAPH_MANAGER_FLOW_MODEL_BUILDER_H_

#include <future>
#include "graph/compute_graph.h"
#include "graph/manager/graph_manager_utils.h"
#include "graph/preprocess/graph_prepare.h"
#include "pne/process_node_engine.h"
#include "pne/manager/heterogeneous_var_manager.h"
#include "pne/model/flow_model_deploy_planner.h"
#include "pne/model/pne_model_builder.h"
#include "pne/partition/graph_deployment_optimizer_impl.h"
#include "pne/partition/parallel_partition/parallel_option_parser.h"
#include "common/model/executor.h"
#include "pne/model/graph_parallel_manager.h"
#include "pne/data_flow_graph/data_flow_graph.h"
#include "graph/manager/util/graph_rebuild_state_ctrl.h"
#include "common/helper/offline_model_config_parser.h"

namespace ge {
class GraphManager;
class FlowModelCache;
struct CompareIdVec {
  bool operator()(const std::pair<tp::DeviceIndex, std::vector<int32_t>> &pair1,
                  const std::pair<tp::DeviceIndex, std::vector<int32_t>> &pair2) const {
    // 首先比较 engine_type
    if (pair1.first.engine_type != pair2.first.engine_type) {
      return pair1.first.engine_type < pair2.first.engine_type;
    }
    // 当 engine_type 相同时，使用 std::lexicographical_compare 比较 id_vec
    return std::lexicographical_compare(pair1.second.begin(), pair1.second.end(),
                                        pair2.second.begin(), pair2.second.end());
  }
};
class FlowModelBuilder {
 public:
  Status InitProcessNodeEngines(const std::map<std::string, std::string> &options,
                                GraphManager *impl,
                                Executor *executor);
  void Initialize(const ComputeGraphPtr &root_graph, GraphPrepare *graph_prepare, GraphRebuildStateCtrl *ctrl);
  void Finalize();
  Status BuildModel(const GraphNodePtr &graph_node,
                    const std::vector<GeTensor> &input_tensors,
                    FlowModelPtr &flow_model);
  bool IsFlowGraph() const;

  /**
   * @brief Get compiled graph from cache.
   * @param root graph with session_id and graph_id
   * @param compiled graph from cache
   * @return Status get result.
   */
  static Status TryLoadCompiledGraphFromCache(const ComputeGraphPtr &root_graph, ComputeGraphPtr &compiled_graph_cached);
 private:
  struct CacheParam {
    bool enable_cache;
    bool manual_check;
    bool debug_mode;
  };
  struct DataFlowGraphParam {
    std::string df_scope;
    std::string deploy_info;
    uint32_t df_depth;
  };
  static Status AllocateRankId(const ComputeGraphPtr &compute_graph,
                               std::map<std::string, std::vector<uint32_t>> &dev_id_and_engine_to_rank_ids,
                               std::map<tp::DeviceIndex, std::vector<int32_t>> &device_mapping,
                               FlowModel &flow_model);
  static std::set<std::pair<tp::DeviceIndex, std::vector<int32_t>>, CompareIdVec> GetOrderedLogicDeviceIds(
      const ComputeGraphPtr &compute_graph, std::map<tp::DeviceIndex, std::vector<int32_t>> &device_mapping);
  static std::string GenerateRankMapping(const std::map<std::string, std::vector<uint32_t>> &device_id_to_rank_ids);
  static std::string GenerateHcomGroupList(const std::map<std::string, std::vector<uint32_t>> &group_to_rank_ids);
  static Status AssignRankId(const std::map<std::string, std::shared_ptr<PneModel>> &submodels,
                             const std::map<std::string, std::vector<uint32_t>> &dev_id_and_engine_to_rank_ids,
                             const std::map<tp::DeviceIndex, std::vector<int32_t>> &device_mapping,
                             FlowModel &flow_model);
  Status InitForGraphParallel(Executor *executor);
  static bool IsFuzzStage(const ComputeGraphPtr &root_graph);
  static void AssignDefaultEngine(const ComputeGraphPtr &compute_graph);
  static void UpdateThreadLocalOptions(const std::string &pne_id);
  static void ClearThreadLocalOptions(const std::string &pne_id);
  static Status PartitionByPne(const ComputeGraphPtr &compute_graph, bool &partitioned);
  Status PartitionByAutoDeploy(const std::map<std::string, std::string> &options,
                               ComputeGraphPtr &root_graph,
                               bool &is_partitioned);
  Status PartitionBySemiAutoDeploy(const std::map<std::string, std::string> &options,
                                   ComputeGraphPtr &root_graph,
                                   bool &is_partitioned);
  static Status MergeDataFlowLoadedModel(const DataFlowGraph &data_flow_graph, const FlowModelPtr &flow_model);
  static Status MergeInvokedModel(const FlowModelPtr &flow_model, const std::string &invoke_key,
                                  const FlowModelPtr &invoked_flow_model, bool invoked_by_built_in);
  static Status CheckAndSetUdfInvokeKeys(std::shared_ptr<PneModel> pne_model,
                                         std::shared_ptr<ModelRelation> model_relation);
  static Status SetUdfInvokeKeysRecurively(std::shared_ptr<PneModel> pne_model,
                                           std::shared_ptr<ModelRelation> model_relation, int32_t depth);
  /**
   * @brief Get the Input Data Tensor Descs.
   * @param graph graph
   * @param input_tensor_descs input tensor desc in order
   * @return Status get result.
   */
  static Status GetInputDataTensorDescs(const ComputeGraph &graph, std::vector<GeTensorDesc> &input_tensor_descs);

  static Status MakeInputTensors(const ComputeGraphPtr &graph, const std::map<std::string, std::string> &options,
                                 std::vector<GeTensor> &input_tensors);
  static Status UpdateTensorDescByOption(std::vector<GeTensorDesc> &input_tensor_descs,
                                         const std::map<std::string, std::string> &options);
  Status BuildModel(ComputeGraphPtr &root_graph, const std::vector<GeTensor> &input_tensors,
                    const std::map<std::string, std::string> &options, const FlowModelPtr &flow_model,
                    const CacheParam &cache_param);
  Status BuildHeterogeneousModel(ComputeGraphPtr &root_graph,
                                 const std::vector<GeTensor> &input_tensors,
                                 const std::map<std::string, std::string> &options,
                                 const FlowModelPtr &flow_model);
  Status BuildGeModel(ComputeGraphPtr &compute_graph,
                      const std::map<std::string, std::string> &options,
                      const std::vector<GeTensor> &input_tensors,
                      const FlowModelPtr &flow_model);
  Status BuildWithPartitions(const ComputeGraphPtr &root_graph,
                             const std::map<std::string, std::string> &options,
                             const FlowModelPtr &flow_model);
  Status BuildSubgraphsWithMultiThreads(const ComputeGraphPtr &root_graph,
                                        const std::map<std::string, std::string> &options,
                                        const std::vector<ComputeGraphPtr> &subgraphs,
                                        const ParallelOptionParser &parallel_option, const FlowModelPtr &flow_model);
  Status DoBuildGraph(const ComputeGraphPtr &compute_graph,
                      const std::map<std::string, std::string> &options,
                      const std::vector<GeTensor> &input_tensors,
                      const bool is_engine_partitioned,
                      const FlowModelPtr &flow_model);
  Status GetEngine(const ComputeGraphPtr &compute_graph, ProcessNodeEnginePtr &engine);

  Status GetEschedPriority(const ComputeGraphPtr &graph, const std::string &attr_name,
                           std::map<std::string, int32_t> &esched_priority) const;
  Status GetModelEschedPriority(const PneModelPtr &pne_model, std::map<std::string, int32_t> &esched_priority) const;
  Status BuildModelEschedPriority(const FlowModelPtr &flow_model) const;

  Status BuildEmbeddingGraph(const FlowModelPtr &flow_model, ComputeGraphPtr &compute_graph) const;

  Status BuildDataFlowGraph(ComputeGraphPtr &root_graph, const std::map<std::string, std::string> &options,
                            const FlowModelPtr &flow_model, const CacheParam &cache_param,
                            const DataFlowGraphParam &scope_to_deploy);
  static Status RemoveDataFlowSubgraphs(const FlowModelPtr &flow_model, const CacheParam &cache_param);
  Status BuildFlowSubgraph(ComputeGraphPtr &graph, const std::vector<GeTensor> &input_tensors,
                           const std::map<std::string, std::string> &options, FlowModelPtr &flow_model);
  Status BuildFlowSubgraph(ComputeGraphPtr graph, const std::map<std::string, std::string> &options,
                           FlowModelPtr &flow_model);
  Status SetDefaultHcclOptions() const;
  void UpdateOptionsIfLoadWithQ() const;
  Status PostProcessMultiGraphs(const FlowModelPtr &flow_model) const;
  static Status OptimizeBeforePartition(ComputeGraphPtr &compute_graph);
  static std::string ToDeviceId(const std::vector<int32_t> &id_vec, const std::string &engine_type);
  static std::string ToDeviceIdAndEngine(const std::vector<int32_t> &id_vec, const std::string &engine_type);
  static void DisableOptimizationsForTensorParallel();
  Status BuildDataFlowSubGraphs(const DataFlowGraph &data_flow_graph, const std::map<std::string, std::string> &options,
                                const FlowModelPtr &flow_model, const CacheParam &cache_param);
  static Status PostOfDataFlowSubGraphsBuild(const DataFlowGraph &data_flow_graph,
                                             std::vector<std::future<Status>> &vector_future,
                                             const std::vector<FlowModelPtr> &sub_flow_models,
                                             const FlowModelPtr &flow_model);
  static Status PostProcessSubFlowModel(const DataFlowGraph &data_flow_graph, const FlowModelPtr &flow_model,
                                        const ComputeGraphPtr &subgraph, const FlowModelPtr &sub_flow_model);
  static Status UpdateDeployInfo(const ComputeGraphPtr &graph, const FlowModelPtr &flow_model);
  static Status ResortAndUpdateMultiBatchContext(const GraphNodePtr &graph_node);
  static Status ResortDynamicBatchInput(const ComputeGraphPtr &compute_graph,
                                        const std::vector<std::vector<int64_t>> &batch_shapes);
  static Status UpdateMultiBatchContext(const std::vector<NodePtr> &data_nodes,
      const std::vector<std::vector<int64_t>> &batch_shapes,
      const std::map<std::string, std::vector<vector<int64_t>>> &data_to_dynamic_info);
  Status BuildPneModels(const ComputeGraphPtr &root_graph, const std::map<std::string, std::string> &options,
                        const FlowModelPtr &flow_model);
  Status CacheSuspendInitNode(const GraphNodePtr &graph_node, FlowModelCache &flow_model_cache);
  Status CheckCacheGraphIoNodesWithGraphAdded(const ComputeGraphPtr &cached_graph,
                                              const ComputeGraphPtr &added_graph) const;
  Status FindInvokesAndGetSubDataFlowDeployInfos(const DataFlowGraph &data_flow_graph,
                                          std::map<std::string, DataFlowGraphParam> &deploy_infos) const;
  static Status CheckInvokedDataFlowDepth(uint32_t depth);
  bool is_flow_graph_ = false;
  bool is_fuzz_stage_ = false;
  bool enable_heterogeneous_ = false;
  GraphPrepare *graph_prepare_ = nullptr;
  std::map<std::string, ProcessNodeEnginePtr> process_node_engines_;
  std::unique_ptr<GraphParallelManager> graph_parallel_manager_;
  GraphRebuildStateCtrl *var_accelerate_ctrl_ = nullptr;
};

class InferShapeUtils {
 public:
  InferShapeUtils() = delete;
  ~InferShapeUtils() = delete;
  static Status InferShapeBeforePartition(ComputeGraphPtr &root_graph);
  static void UpdateTensorDesc(const GeTensorDesc &src, GeTensorDesc &dst);
  static Status UpdateTensorDescFromGraphToParentNode(const ComputeGraphPtr &subgraph, const NodePtr &parent_node);
  static Status UpdateGraphDataOutTensorByIndex(const ComputeGraphPtr &subgraph,
                                                const GeTensorDesc &out_tensor,
                                                const int32_t index);
  // 1) update tensorDesc from graph to node
  // 2) update tensorDesc to peer output node
  // 3) update tensorDesc from peer output node to peer graph
  static Status PropagateSubgraphOutputDescs(const ComputeGraphPtr &subgraph, const NodePtr &parent_node);

  static Status PropagateOutputDescs(const NodePtr &node);
};
}  // namespace ge

#endif  // AIR_COMPILER_GRAPH_MANAGER_FLOW_MODEL_BUILDER_H_
