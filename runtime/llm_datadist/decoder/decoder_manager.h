/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_DECODER_DECODER_MANAGER_H_
#define AIR_RUNTIME_LLM_ENGINE_DECODER_DECODER_MANAGER_H_

#include <condition_variable>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "ge/ge_api.h"
#include "ge/ge_ir_build.h"
#include "common/llm_blocking_queue.h"
#include "common/llm_inner_types.h"
#include "common/llm_utils.h"
#include "common/block_space_manager.h"
#include "common/flow_graph_manager.h"
#include "dflow/inc/data_flow/data_flow_operators.h"
#include "decoder/decoder_scheduler.h"
#include "common/link_manager.h"

namespace llm {
struct DecoderFlowGraphIoNum {
  std::vector<uint32_t> nn_input_nums;
  uint32_t sync_kv_func_req_input_num{kDefaultInputNum};
  uint32_t batch_index_input_num{kDefaultInputNum};
  uint32_t update_link_input_num{kDefaultInputNum};
  std::vector<uint32_t> nn_output_nums;
};
struct DecoderFlowFuncsInfo {
  uint32_t sync_kv_output_num{kDefaultOutputNum};
  uint32_t merge_kv_output_num{kDefaultOutputNum};
  uint32_t link_func_output_num{kDefaultOutputNum};

  std::vector<uint32_t> sync_func_outputs_indices;
  std::vector<uint32_t> merge_kv_func_output_indices;
  std::vector<uint32_t> link_func_outputs_indices;
  std::vector<std::vector<uint32_t>> nn_execute_output_indices;

  std::vector<size_t> pipeline_stage_ids;
  std::vector<bool> need_outputs;
  uint32_t flow_node_input_num = 0U;
  uint32_t flow_node_output_num = 0U;
};
class DecoderFlowGraphIoInfo {
 public:
  void PrepareIoIndices(const std::vector<NnModelIoInfo> &nn_model_io_infos,
                        const DecoderFlowGraphIoNum &decoder_flow_graph_io_num,
                        size_t device_num,
                        const std::vector<std::vector<bool>> &device_need_outputs);
  size_t NonNnInputNum() const;
  size_t NnFlowFuncInputNum(size_t model_id, size_t stage_id) const;
  int64_t NnInputNum(size_t model_id, size_t stage_id) const;

 private:
  friend class DecoderManager;
  // 输入只有一份，不会随着切片增多做复制。每个切片nn input先排，然后排req，再排batch index
  std::vector<std::vector<uint32_t>> nn_inputs_indices_;  // FlowData的
  // 各Stage Execute NN FlowFunc的, 根据场景, 可能包含postprocess, batch index, control input
  std::vector<std::vector<std::vector<uint32_t>>> nn_inputs_indices_per_stages_;
  // 各Stage NN model的输入
  std::vector<std::vector<std::vector<uint32_t>>> nn_model_inputs_indices_per_stages_;
  // 各Stage Invoke NN时从FlowFunc输入获取的Data个数
  std::vector<std::vector<int64_t>> nn_input_num_per_stage_;
  std::vector<int64_t> nn_model_input_num_by_stage_;
  std::vector<uint32_t> sync_kv_func_req_input_indices_;
  std::vector<uint32_t> decoder_batch_index_input_indices_;
  std::vector<uint32_t> update_link_input_indices_;

  // nn输出只有device 0, 放在输出index最后
  std::vector<std::vector<uint32_t>> nn_outputs_indices_;
  // 先拍各个切片上的recv sync kv的输出index，再排链接状态
  std::vector<uint32_t> decoder_finish_sync_kv_indices_;
  std::vector<uint32_t> decoder_finish_merge_kv_indices_;
  std::vector<uint32_t> update_link_finish_status_indices_;
};

class DecoderManager {
 public:
  explicit DecoderManager(uint64_t cluster_id)
      : cluster_id_(cluster_id), flow_graph_manager_(FlowGraphManager(cluster_id)) {
  };
  ~DecoderManager();

  ge::Status Initialize(const std::vector<std::map<ge::AscendString, std::vector<ge::ModelBufferData>>> &model_defines,
                        const std::vector<std::map<ge::AscendString, ge::AscendString>> &model_options,
                        const std::map<ge::AscendString, ge::AscendString> &options);
  ge::Status Finalize();
  ge::Status RunDecoderAsync(const LLMReq &req, const std::vector<ge::Tensor> &inputs, ge::RunAsyncCallback callback);
  ge::Status RunDecoder(const LLMReq &req, const std::vector<ge::Tensor> &inputs, std::vector<ge::Tensor> &output);
  ge::Status LLMReqComplete(const LLMReq &req);

  ge::Status PullKvToCache(const std::vector<LLMReq> &reqs, uint64_t model_id, std::vector<ge::Status> &statuses);

  ge::Status MergeKvFromCacheToBatch(const std::vector<uint64_t> &req_ids,
                                     const std::vector<int32_t> &batch_ids,
                                     const std::vector<int32_t> &batch_indices,
                                     uint64_t model_id,
                                     std::vector<ge::Status> &statuses);

  ge::Status RunDecoder(const std::vector<uint64_t> &req_ids,
                        const std::vector<ge::Tensor> &inputs,
                        std::vector<ge::Tensor> &outputs, uint64_t model_id);

  ge::Status RunDecoder(const std::vector<LLMReq> &requests,
                        const std::vector<ge::Tensor> &inputs,
                        std::vector<ge::Tensor> &outputs, uint64_t model_id);

  ge::Status LinkClusters(const std::vector<ClusterInfo> &clusters, std::vector<ge::Status> &rets,
                          const int32_t timeout);

  ge::Status UnlinkClusters(const std::vector<ClusterInfo> &clusters, std::vector<ge::Status> &rets,
                            const int32_t timeout);

  size_t GetNumFreeBlock(uint64_t model_id = 0UL);

 private:
  void SetPostInitParams(const DecoderFlowFuncsInfo &decoder_flow_funcs_info, ge::dflow::FunctionPp &pp,
                         int64_t device_id);
  void SetMultipleModelInitParams(const DecoderFlowFuncsInfo &decoder_flow_funcs_info, ge::dflow::FunctionPp &pp,
                                  int64_t device_id);
  void CreateNnFuncOfCompileConfig(ProcessPointCompileConfig &process_point_compile_config,
                                   DecoderFlowFuncsInfo &decoder_flow_funcs_info,
                                   std::vector<std::vector<uint32_t>> &all_nn_func_inputs_indices) const;
  ge::Status ParsePipelineExecution(const std::vector<std::map<ge::AscendString, ge::AscendString>> &model_options);
  void PrepareIoIndices();
  void PrepareIoIndicesForStages();
  void PrepareFlowDataInfo(std::vector<FlowDataInfo> &flow_data_infos);
  ge::Status PrepareExecuteNodeInfo(const std::vector<FlowDataInfo> &flow_data_infos,
                                    std::vector<FlowNodeInfo> &flow_node_infos);

  ge::Status CheckInputs(const std::vector<ge::Tensor> &inputs, uint64_t model_id);

  ge::Status BuildUdfFlowFuncs(const std::string &compile_config_file,
                               DecoderFlowFuncsInfo &decoder_flow_funcs_info);

  void SetFunctionPpInitParam(int64_t device_id,
                              const DecoderFlowFuncsInfo &decoder_flow_funcs_info,
                              ge::dflow::FunctionPp &pp);
  bool NeedControlInput(uint64_t model_id) const;

  ge::Status GeneratePagedAttentionInput(const std::vector<LLMReq> &requests, uint64_t model_id);

  ge::Status CreateSingleBatchPagedAttentionInput();

  bool IsDynamicBatch(int64_t model_id) const {
    return batch_sizes_[model_id] == -1UL;
  }

  size_t model_num_;
  std::vector<std::vector<std::vector<int64_t>>> input_shapes_;
  std::vector<std::vector<ge::DataType>> input_dtypes_;
  uint64_t cluster_id_;
  std::vector<int32_t> batch_nums_;
  std::vector<uint64_t> batch_sizes_;

  std::vector<ge::Tensor> batch_input_tensors_;
  std::vector<std::vector<int64_t>> inputs_batch_dim_indexs_;
  DecoderWaitTimeInfo wait_time_info_;

  bool auto_batching_ = true;
  // 由LLM Engine组batch时使用
  DecoderScheduler decoder_scheduler_;

  // 由用户组batch时使用
  DecoderModelExecutor decoder_model_executor_;
  KvCacheManager kv_cache_manager_;

  // decoder graph build
  // for post-process model
  std::mutex mu_exec_model_;

  LinkManager link_manager_;
  DecoderFlowGraphIoInfo flow_graph_io_info_;
  FlowGraphManager flow_graph_manager_;

  // for ssm
  std::vector<ge::DataType> input_req_info_dtypes_;
  std::vector<std::vector<int64_t>> input_req_info_shapes_;
  // for pipeline execution
  std::vector<std::vector<std::vector<int64_t>>> input_batch_id_shapes_;
  std::vector<std::vector<ge::DataType>> input_batch_id_dtypes_;

  std::vector<std::vector<std::vector<int64_t>>> input_control_shapes_;
  std::vector<std::vector<ge::DataType>> input_control_dtypes_;
  std::vector<std::vector<ge::Tensor>> input_control_tensors_;

  std::vector<std::shared_ptr<PagedAttentionOptions>> all_paged_attention_options_;
  std::vector<std::shared_ptr<BlockSpaceManager>> all_block_space_managers_;
  std::vector<ge::Tensor> single_batch_paged_attention_inputs_{}; // 自动组batch时，单个请求涉及的PA tensors
  DecoderPagedAttentionInputsData single_batch_paged_attention_inputs_data_; // 自动组batch时，单个请求涉及的PA tensor数据
  std::vector<std::vector<ge::Tensor>> all_paged_attention_inputs_{}; // 手动组batch时，模型执行所需要的PA tensors
  std::vector<DecoderPagedAttentionInputsData> all_paged_attention_inputs_datas_; // 手动组batch时，模型执行所需要的PA tensor数据
  mutable std::mutex mu_;
  std::map<uint64_t, int32_t> req_id_to_batch_index_;
};
}  // namespace llm

#endif  // AIR_RUNTIME_LLM_ENGINE_DECODER_DECODER_MANAGER_H_
