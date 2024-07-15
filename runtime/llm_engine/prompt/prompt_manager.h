/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_PROMPT_PROMPT_MANAGER_H
#define AIR_RUNTIME_LLM_ENGINE_PROMPT_PROMPT_MANAGER_H
#include <iostream>
#include <vector>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>
#include "graph/def_types.h"
#include "ge/ge_ir_build.h"
#include "ge/ge_api.h"
#include "nlohmann/json.hpp"
#include "common/blocking_queue.h"
#include "common/llm_utils.h"
#include "common/llm_blocking_queue.h"
#include "common/llm_inner_types.h"
#include "common/flow_graph_manager.h"
#include "common/link_manager.h"
#include "flow_graph/data_flow.h"
#include "prompt/prompt_model_executor.h"
#include "prompt/prompt_batch_manager.h"

namespace llm {
// 图上新增一个输出或者输入，涉及flowgraph的输入输出新增以及udf func的输入输出修改
struct PromptFlowGraphIoNum {
  uint32_t clean_kv_input_num{kDefaultInputNum};
  uint32_t unlink_input_num{kDefaultInputNum};
  uint32_t prefix_result_output_num{kDefaultOutputNum};
};
struct PromptFlowFuncsInfo {
  uint32_t node_finished_clean_outputs_num{kDefaultOutputNum};
  uint32_t unlink_func_outputs_num{kDefaultOutputNum};
  uint32_t check_nn_func_outputs_num{kDefaultOutputNum};

  std::vector<std::vector<uint32_t>> nn_execute_output_indices;
  std::vector<uint32_t> clean_func_outputs_indices;
  std::vector<uint32_t> unlink_func_outputs_indices;
  std::vector<std::vector<uint32_t>> check_nn_func_outputs_indices;

  std::vector<size_t> pipeline_stage_ids;
  std::vector<bool> need_outputs;
  uint32_t flow_node_input_num = 0U;
  uint32_t flow_node_output_num = 0U;
};
class PromptFlowGraphIoInfo {
 public:
  void PrepareIoIndices(const std::vector<NnModelIoInfo> &nn_model_io_infos,
                        const PromptFlowGraphIoNum &flow_graph_io_num,
                        size_t device_num,
                        const std::vector<std::vector<bool>> &device_need_outputs);
  size_t NnFlowFuncInputNum(const size_t model_id, const size_t stage_id) const;
  size_t NnFlowFuncOutputNum(const size_t model_id) const;
  size_t NonNnFlowFuncInputNum() const;

 private:
  friend class PromptManager;
  // 输入只有一份，不会随着切片增多做复制。每个切片nn input先排，然后排req，再排clean
  std::vector<std::vector<uint32_t>> nn_inputs_indices_;
  std::vector<std::vector<std::vector<uint32_t>>> nn_model_inputs_indices_per_stages_;
  // 各Stage Execute NN FlowFunc的, 根据场景, 可能包含postprocess, batch index, control input
  std::vector<std::vector<std::vector<uint32_t>>> nn_inputs_indices_per_stages_;
  std::vector<std::vector<uint32_t>> req_input_indices_;
  std::vector<uint32_t> prompt_clean_kv_indices_;
  std::vector<uint32_t> prompt_unlink_input_indices_;

  // nn输出只有device 0, 放在输出index最后
  std::vector<std::vector<uint32_t>> nn_outputs_indices_;
  // clean kv的输出index需要区分device 0上多一个nn输出的情况
  std::vector<uint32_t> finished_clean_kv_indices_;
  std::vector<std::vector<uint32_t>> prefix_result_output_indices_;
  std::vector<uint32_t> unlink_output_indices_;
  std::vector<std::vector<uint32_t>> check_nn_output_indices_;
};

class PromptManager {
  // flow nodes mapping. key: logic device id; value: flow node names list
  using FlowNodesMapping = std::unordered_map<std::string, std::vector<std::string>>;

 public:
  explicit PromptManager(uint64_t cluster_id)
      : cluster_id_(cluster_id), flow_graph_manager_(FlowGraphManager(cluster_id)) {}
  ~PromptManager();
  ge::Status Initialize(const std::vector<std::map<ge::AscendString, std::vector<ge::ModelBufferData>>> &model_defines,
                        const std::vector<std::map<ge::AscendString, ge::AscendString>> &model_options,
                        const std::map<ge::AscendString, ge::AscendString> &options);
  ge::Status Finalize();
  ge::Status LLMReqComplete(const LLMReq &req);
  ge::Status PreloadPromptPrefix(const LLMReq &req, const std::vector<ge::Tensor> &inputs, uint64_t model_id);
  ge::Status ReleasePromptPrefix(const LLMReq &req, uint64_t model_id);
  ge::Status UnlinkClusters(const std::vector<ClusterInfo> &clusters, std::vector<ge::Status> &rets,
                            const int32_t timeout);
  ge::Status RunPrompt(const LLMReq &req, const std::vector<ge::Tensor> &inputs, std::vector<ge::Tensor> &outputs,
                       uint64_t model_id);
  ge::Status RunPrompt(const std::vector<LLMReq> &reqs,
                       const std::vector<ge::Tensor> &inputs,
                       std::vector<ge::Tensor> &outputs,
                       uint64_t model_id);
  ge::Status RunPromptAsync(const LLMReq &req, const std::vector<ge::Tensor> &inputs, ge::RunAsyncCallback callback,
                            uint64_t model_id);
  ge::Status RunPromptAsync(const std::vector<LLMReq> &reqs,
                            const std::vector<ge::Tensor> &inputs,
                            ge::RunAsyncCallback callback,
                            uint64_t model_id);

 private:
  void InitThread();
  void StopQueue();
  void LlmPromptInputThread(size_t model_id);
  void LlmPromptOutputThread(size_t model_id);
  void LlmPromptInputThreadForMultiStages(size_t model_id);
  void PrepareIoIndices();
  void PrepareFlowDataInfo(std::vector<FlowDataInfo> &flow_data_infos);
  ge::Status PrepareExecuteNodeInfo(const std::vector<FlowDataInfo> &flow_data_infos,
                                    std::vector<FlowNodeInfo> &flow_node_infos);
  ge::Status BuildUdfFlowFuncs(const std::string &compile_config_file,
                               PromptFlowFuncsInfo &flow_func_info);
  ge::Status PrepareIoIndicesForStages(const std::vector<std::map<ge::AscendString, ge::AscendString>> &model_options);
  ge::Status InitializeTaskQueue(const std::map<ge::AscendString, ge::AscendString> &options);
  void InitModelExecutor();
  ge::Status CheckInputs(const std::vector<ge::Tensor> &inputs, const int64_t num_requests, uint64_t model_id);
  ge::Status CheckPrefix(const LLMReq &llm_req);
  inline void UpdateInputShape(const int64_t batch_size,
                               const size_t batch_dim_index,
                               const int64_t num_requests,
                               std::vector<int64_t> &input_shape) const;

 private:
  void CreateNnFuncOfCompileConfig(ProcessPointCompileConfig &process_point_compile_config,
                                   PromptFlowFuncsInfo &flow_func_info,
                                   std::vector<std::vector<uint32_t>> &all_nn_func_inputs_indices) const;
  std::vector<std::vector<std::vector<int64_t>>> input_shapes_;
  std::vector<std::vector<ge::DataType>> input_dtypes_;
  std::vector<std::vector<int64_t>> inputs_batch_dim_indexs_;

  std::vector<std::thread> prompt_threads_;
  std::vector<std::thread> prompt_fetch_output_threads_;
  std::mutex prompt_execute_mtx_;
  std::mutex prompt_clean_mtx_;
  ServerType server_type_{ServerType::Prompt};
  std::atomic_bool prompt_thread_run_flag_{false};
  std::atomic_bool is_finalized_{false};

  uint64_t cluster_id_;
  size_t model_num_;

  // prefix ids
  std::set<uint64_t> preload_prefix_ids_;
  DecoderWaitTimeInfo wait_time_info_;

  // new
  PromptFlowGraphIoInfo flow_graph_io_info_;
  FlowGraphManager flow_graph_manager_;
  LinkManager link_manager_;
  std::vector<std::unique_ptr<ge::BlockingQueue<int32_t>>> semaphore_;
  std::vector<std::unique_ptr<ge::BlockingQueue<std::unique_ptr<InferenceTask>>>> fetch_output_queues_;

  // auto batch
  bool auto_batching_ = true;
  std::vector<int32_t> batch_sizes_;
  std::vector<PromptModelExecutor> prompt_models_;
  std::vector<std::unique_ptr<PromptTaskQueueBase>> task_queues_;
};
}  // namespace llm

#endif  // AIR_RUNTIME_LLM_ENGINE_PROMPT_PROMPT_MANAGER_H
