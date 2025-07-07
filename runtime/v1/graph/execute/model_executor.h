/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_GRAPH_EXECUTE_MODEL_EXECUTOR_H
#define GE_GRAPH_EXECUTE_MODEL_EXECUTOR_H

#include <thread>

#include "common/model/executor.h"
#include "graph/execute/graph_executor.h"
#include "dflow/base/manager/heterogeneous_var_manager.h"

namespace ge {
class ModelExecutor : public Executor {
 public:
  ModelExecutor() = default;
  /// @ingroup ge
  /// @brief graph executor init
  /// @param [in] options user config params
  /// @return Status result of function
  Status Initialize(const std::map<std::string, std::string> &options, const uint64_t session_id);

  /// @ingroup ge
  /// @brief graph executor finalize
  /// @return Status result of function
  Status Finalize();

  /// @ingroup ge
  /// @brief Load mode for graph.
  /// @param [in] FlowModel: root model of graph compiled.
  /// @param [in] GraphNode: node of graph.
  /// @return Status result of function
  Status LoadGraph(const FlowModelPtr &flow_model, const GraphNodePtr &graph_node,
                   const rtStream_t stream = nullptr) override;

  /// @ingroup ge
  /// @brief Unload mode for graph.
  /// @param [in] FlowModel: root model of graph compiled.
  /// @param [in] graph_id: graph identifier.
  /// @return Status result of function
  Status UnloadGraph(const FlowModelPtr &flow_model, const uint32_t graph_id) override;

  /// @ingroup ge
  /// @brief Push model execution params to queue.
  /// @param [in] RunArgs of for model execution.
  /// @return Status result of function
  Status PushRunArgs(const std::shared_ptr<RunArgs> &args) override;

  /// @ingroup ge
  /// @brief Run graph for synchronize model.
  /// @param [in] graph_node: node of graph.
  /// @param [in] graph_id: graph identifier.
  /// @param [in] inputs: input data for the graph running.
  /// @param [out] outputs: output data of the graph running
  /// @return Status result of function
  Status RunGraph(const GraphNodePtr &graph_node, const GraphId graph_id,
                  const std::vector<GeTensor> &inputs, std::vector<GeTensor> &outputs) override;

  /// @ingroup ge
  /// @brief Run graph for NN synchronize model.
  /// @param [in] graph_node: node of graph.
  /// @param [in] graph_id: graph identifier.
  /// @param [in] stream: Stream for model running.
  /// @param [in] inputs: input data for the graph running.
  /// @param [out] outputs: output data of the graph running
  /// @return Status result of function
  Status RunGraphWithStream(const GraphNodePtr &graph_node, const GraphId graph_id, rtStream_t const stream,
                            const std::vector<GeTensor> &inputs, std::vector<GeTensor> &outputs) override;
  
   Status ExecuteGraphWithStream(const GraphNodePtr &graph_node, const GraphId graph_id,
                                         rtStream_t const stream, const std::vector<gert::Tensor> &inputs,
                                         std::vector<gert::Tensor> &outputs) override;

  /**
   * @ingroup ge
   * @brief Update feature memory base after load graph
   * @param [in] graph_node: node of graph.
   * @param [in] mem_base: graph feature memory base(without input and output).
   * @param [in] size: memory size
   * @return Status result of function
   */
  Status UpdateFeatureMemoryBase(const GraphNodePtr &graph_node, const uintptr_t mem_base, const size_t size) override;

  /// @ingroup ge
  /// @brief Start executor run thread.
  void StartRunThread();

  /// @ingroup ge
  /// @brief Run graph for distributed model.
  /// @param [in] graph_node: node of graph.
  /// @param [in] graph_id: graph identifier.
  /// @param [in] inputs: input data for the graph running.
  /// @param [out] outputs: output data of the graph running
  /// @return Status result of function
  Status RunGraphDistribute(const GraphNodePtr &graph_node, const GraphId graph_id,
                            const std::map<int32_t, std::vector<Tensor>> &device_to_inputs,
                            std::map<int32_t, std::vector<Tensor>> &device_to_outputs) override;

  /// @ingroup ge
  /// @brief Run graph for distributed model.
  /// @param [in] graph_node: node of graph.
  /// @param [in] va virtual memory
  /// @param [in] new_pa new physical memory
  /// @param [in] len the lens of va to remap
  /// @return Status result of function
  Status PaRemapped(const GraphNodePtr &graph_node, const uint64_t va, const uint64_t new_pa,
                    const uint64_t len, std::vector<std::pair<uint64_t, uint64_t>> &cross_ranges) override;

 private:
  static Status GetDeviceMemorySize(size_t &free_mem, size_t &total_mem_size);

  void AddGraphNode(const GraphId graph_id, const GraphNodePtr &graph_node);
  void RemoveGraphNode(const GraphId graph_id);

  static Status FlowModelLoad(const FlowModelPtr &flow_model, const GraphNodePtr &graph_node);

  Status ModelLoad(const FlowModelPtr &flow_model, const GraphNodePtr &graph_node, const rtStream_t stream = nullptr);
  Status MallocFixedFeatureMemoryIfNeed(const GraphNodePtr &graph_node, const GeRootModelPtr &ge_root_model,
                                        const rtStream_t stream) const;
  static Status MallocByDiffAllocator(const uint64_t session_id,
                                      const rtStream_t stream,
                                      const FeatureMemoryPtr &fixed_feature_mem,
                                      const rtMemType_t rt_mem_type,
                                      const GeRootModelPtr &ge_root_model);
  static Status FreeFixedFeatureMemoryIfNeed(const GeRootModelPtr &ge_root_model);
  Status GetStreamNum(const FlowModelPtr &flow_model, uint32_t &stream_num, uint64_t &hccl_follow_stream) const;
  Status GetEventNum(const FlowModelPtr &flow_model, uint32_t &event_num) const;
  static Status UnloadModel(const FlowModelPtr &flow_model, const uint32_t graph_id);
  static Status UnloadPneModel(const uint32_t model_id, const uint64_t session_id, const uint32_t graph_id);
  bool ReleaseMemory(const FlowModelPtr &current_flow_model, const GraphNodePtr &loaded_graph_node) const;
  bool ReleaseModel(const FlowModelPtr &current_flow_model, const GraphNodePtr &loaded_graph_node) const;
  void ReleaseFlowModelMemory(const GraphNodePtr &loaded_graph_node) const;
  Status CheckAndReleaseMemory(const FlowModelPtr &flow_model, const GraphNodePtr &graph_node);
  Status CheckAndReleaseStream(const FlowModelPtr &flow_model, const GraphNodePtr &graph_node);
  Status CheckAndReleaseEvent(const FlowModelPtr &flow_model, const GraphNodePtr &graph_node);
  static Status GetMemoryInfo(size_t &free);

  Status CheckFreeMemory(const FlowModelPtr &flow_model, const GraphNodePtr &graph_node,
                                bool &is_enough, bool &release_all) const;
  Status GetMemorySizeAfterReuse(const std::vector<GeModelPtr> &ge_models, const GraphNodePtr &graph_node,
                                        int64_t &sum_size, bool &reuse) const;
  Status HandleHetVarInit(const std::shared_ptr<RunArgs> &args, bool &is_suspended);
  Status TryCompleteSuspendedGraph(HeterogeneousVarManager &het_var_manager);
  Status TryLoadSuspendedGraph(HeterogeneousVarManager &het_var_manager);
  static Status TryRunSuspendedGraph(HeterogeneousVarManager &het_var_manager);

  void RunThread();
  void StopQueue();
  void ReturnError(const RunAsyncCallback &callback, const Status ret, const std::string &log_info) const;
  bool DoReleaseModel(const FlowModelPtr &current_flow_model, const GraphNodePtr &loaded_graph_node) const;

  bool init_flag_{false};
  uint64_t session_id_{0U};
  GraphExecutor graph_executor_;

  std::mutex mutex_;
  std::map<GraphId, GraphNodePtr> graph_nodes_;

  std::thread run_thread_;
  std::atomic_bool thread_run_flag_{false};
  BlockingQueue<std::shared_ptr<RunArgs>> run_args_q_;
};
}
#endif // GE_GRAPH_EXECUTE_MODEL_EXECUTOR_H
