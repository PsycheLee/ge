/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_COMMON_FLOW_GRAPH_MANAGER_H_
#define AIR_RUNTIME_LLM_ENGINE_COMMON_FLOW_GRAPH_MANAGER_H_

#include <map>
#include "ge/ge_ir_build.h"
#include "ge/ge_api_types.h"
#include "flow_graph/flow_graph.h"
#include "framework/pne/flow_model.h"
#include "common/block_space_manager.h"
#include "common/llm_ge_api.h"
#include "nlohmann/json.hpp"

namespace llm {
constexpr size_t kDefaultModelNum = 1UL;
constexpr uint32_t kDefaultInputNum = 1U;
constexpr uint32_t kDefaultOutputNum = 1U;
constexpr uint64_t kDefaultBatchSize = 1UL;
constexpr uint64_t kDefaultPagedAttentionBlockSize = 16UL;

using FunctionPpSetter = std::function<ge::dflow::FunctionPp(ge::dflow::FunctionPp)>;

struct PagedAttentionOptions {
  bool enable{false};
  uint64_t block_size{kDefaultPagedAttentionBlockSize};
  uint64_t blocks_num{0UL};
  uint64_t max_seq_len{0UL};
  uint64_t max_seqs_num{0UL};
  uint64_t max_prompt_len{0UL};

  std::string ToString() const {
    std::stringstream ss;
    ss << "enable:" << enable << ", block_size:" << block_size << ", blocks_num:" << blocks_num << ", max_seq_len"
       << max_seq_len << ", max_seqs_num" << max_seqs_num << ", max_prompt_len" << max_prompt_len;
    return ss.str();
  }
};

class DeployInfo {
 public:
  ge::Status ParserDeployInfo(const std::map<ge::AscendString, ge::AscendString> &options, const uint64_t cluster_id);
  ge::Status CreateHcomClusterDesc(const std::map<ge::AscendString, ge::AscendString> &options,
                                   const uint64_t cluster_id);
  const std::map<std::string, ge::HcomClusterDesc> &GetHcomClusterDesc() const;
  const std::map<std::string, std::vector<uint32_t>> &GetDeviceToRankIds() const;
  const std::vector<uint32_t> &GetRankIds() const;

  std::map<std::string, std::vector<std::string>> &GetLogicalDeviceIdToFlowNodes() {
    return logical_device_id_to_flow_nodes_;
  }

  size_t GetDeployedDeviceNum() const {
    return logical_device_ids_.size();
  }
  const std::vector<size_t> &GetDeviceIndices() const {
    return device_indices_;
  }

  const std::vector<std::string> &GetLogicalDeviceIds() const {
    return logical_device_ids_;
  }

  const std::vector<std::pair<int64_t, int64_t>> &GetListenIpsInfo() const {
    return listen_ips_info_;
  }

  void SetCacheEngineMode(bool cache_engine_mode);

 private:
  ge::Status ParseDeviceToRankId(const std::map<ge::AscendString, ge::AscendString> &options);
  ge::Status ParseDeviceIndices(const std::map<ge::AscendString, ge::AscendString> &options);
  std::vector<std::string> logical_device_ids_;
  std::vector<std::pair<int64_t, int64_t>> listen_ips_info_;
  std::vector<uint32_t> rank_ids_;
  std::vector<size_t> device_indices_;
  std::map<std::string, std::vector<uint32_t>> device_to_rank_ids_;
  std::map<std::string, std::vector<std::string>> logical_device_id_to_flow_nodes_;
  std::map<std::string, ge::HcomClusterDesc> hcom_clusters_desc_;
  bool cache_engine_mode_ = false;
};
class NnModelIoInfo {
 public:
  ge::Status ParserIoInfo(const std::map<ge::AscendString, ge::AscendString> &options);
  uint32_t GetInferenceInputNum() const {
    return inference_input_num_;
  }
  uint32_t GetInferenceOutputNum() const {
    return inference_output_num_;
  }
  const std::vector<ge::DataType> &GetInputsDataDtypes() const {
    return inputs_data_dtypes_;
  }
  const std::vector<std::vector<int64_t>> &GetInputsDataShape() const {
    return inputs_data_shape_;
  }
  const std::vector<ge::DataType> &GetInputsRefDataDtypes() const {
    return inputs_refdata_dtypes_;
  }
  const std::vector<std::vector<int64_t>> &GetInputsRefDataShape() const {
    return inputs_refdata_shape_;
  }
  uint64_t GetBatchSize() const {
    return batch_size_;
  }
  const std::vector<int64_t> &GetInputBatchDimIndex() const {
    return inputs_batch_dim_index_;
  }
  uint32_t GetPostProcessExternalInputNum() const {
    return postprocess_external_input_num_;
  }
  const std::vector<int64_t> &GetPostProcessModelOutputIndices() const {
    return postprocess_model_output_indices_;
  }
  int64_t GetKvCacheShapeSize() const;

  size_t GetPipelineStageNum() const {
    return pipeline_stage_num_;
  }

  uint32_t GetMaxPromptLength() const {
    return max_prompt_len_;
  }

  int64_t GetInputRefDataNum(const size_t stage_id) const {
    return num_ref_data_by_stage_id_[stage_id];
  }

  void SetHasPostProcessModel(bool has_postprocess_model) {
    has_postprocess_model_ = has_postprocess_model;
  }

  bool GetHasPostProcessModel() const {
    return has_postprocess_model_;
  }

  bool EnableInputFusion() const {
    return enable_input_fusion_;
  }
 private:
  ge::Status ParserPostProcessModelIoInfo(const std::map<ge::AscendString, ge::AscendString> &options);
  ge::Status ParsePostProcessModelInputs(const std::map<ge::AscendString, ge::AscendString> &options);
  ge::Status ParsePostProcessModelOutputs(const std::map<ge::AscendString, ge::AscendString> &options);
  ge::Status ParserInferenceModelIoInfo(const std::map<ge::AscendString, ge::AscendString> &options);
  ge::Status ParsePipelineStageConfig(const map<ge::AscendString, ge::AscendString> &options);

  std::vector<std::vector<int64_t>> inputs_data_shape_;
  std::vector<ge::DataType> inputs_data_dtypes_;

  std::vector<std::vector<int64_t>> inputs_refdata_shape_;
  std::vector<ge::DataType> inputs_refdata_dtypes_;

  std::vector<std::vector<int64_t>> postprocess_inputs_shape_;
  std::vector<ge::DataType> postprocess_inputs_dtypes_;

  uint32_t inference_output_num_{0U};
  uint32_t inference_input_num_{0U};
  uint32_t max_prompt_len_{0U};
  uint32_t postprocess_external_input_num_{0U};
  std::vector<int64_t> postprocess_model_output_indices_;
  std::vector<int64_t> inputs_batch_dim_index_;
  int64_t batch_size_{kDefaultBatchSize};

  size_t pipeline_stage_num_ = 1U;
  std::vector<int64_t> num_ref_data_by_stage_id_;
  bool has_postprocess_model_{false};
  bool enable_input_fusion_{false};
};

struct UdfFuncInfo {
  std::string func_name;
  std::vector<uint32_t> input_indices;
  std::vector<uint32_t> output_indices;
};

struct FlowDataInfo {
  std::string name;
  uint32_t index;
  ge::TensorDesc tensor_desc;
};

struct BufCfg {
  uint32_t total_size;
  uint32_t blk_size;
  uint32_t max_buf_size;
  std::string page_type;

  bool operator < (const BufCfg &other) const {
    if (total_size != other.total_size) {
      return total_size < other.total_size;
    } else if (blk_size != other.blk_size) {
      return blk_size < other.blk_size;
    } else if (max_buf_size != other.max_buf_size) {
      return max_buf_size < other.max_buf_size;
    } else {
      return page_type < other.page_type;
    }
  }
};

struct FlowNodeInfo {
  std::string name;
  uint32_t input_num;
  uint32_t output_num;
  std::string compile_config;
  FunctionPpSetter pp_setter;
  int32_t deployed_logical_device;
  std::vector<std::string> src_names;
  std::vector<uint32_t> src_indices;
  std::vector<uint32_t> dst_indices;
  bool as_output;
};

class ProcessPointCompileConfig {
 public:
  ProcessPointCompileConfig(const uint32_t input_num, const uint32_t output_num)
      : input_num_(input_num), output_num_(output_num) {}

  ge::Status CreateFuncPpCompileConfig(const std::string &compile_config_file);
  void AddUdfFuncInfo(const std::string &func_name, const std::vector<uint32_t> &input_indices,
                      const std::vector<uint32_t> &output_indices);
  static ge::Status CreateModelPpCompileConfig(const std::string &compile_config_file, const uint32_t nn_input_num,
                                               const uint32_t kv_num);
  void ConstructBufCfg(const std::set<uint32_t> &kv_tensor_size);
  ge::Status CheckAndConstructBufCfg(const std::map<ge::AscendString, ge::AscendString> &options);
 private:
  ge::Status CheckBufCfgValue(const BufCfg &buf_cfg) const;
  ge::Status CheckBufPoolCfgJson(nlohmann::json buf_cfg_json) const;

  uint32_t input_num_;
  uint32_t output_num_;
  std::vector<UdfFuncInfo> udf_func_info_;
  std::vector<BufCfg> buf_pool_cfg_;
};

struct FlowFuncDef {
  std::string func_name;
  std::string input_name_prefix;
  std::vector<uint32_t> input_indices;
  std::vector<uint32_t> output_indices;
};

struct FlowNodeDef {
  bool is_prompt = false;
  std::string role;
  std::string name;
  size_t logical_device_index;
  std::vector<FlowFuncDef> flow_func_defs;
  FunctionPpSetter pp_setter;
  size_t NumInputs() const {
    size_t num_inputs = 0;
    for (const auto &flow_func_def : flow_func_defs) {
      num_inputs += flow_func_def.input_indices.size();
    }
    return num_inputs;
  }

  size_t NumOutputs() const {
    size_t num_outputs = 0;
    for (const auto &flow_func_def : flow_func_defs) {
      num_outputs += flow_func_def.output_indices.size();
    }
    return num_outputs;
  }
};

class FlowGraphManager {
 public:
  explicit FlowGraphManager(const uint64_t cluster_id) : cluster_id_(cluster_id) {}
  ge::Status PrepareFlowGraphInfo(
      const std::vector<std::map<ge::AscendString, std::vector<ge::ModelBufferData>>> &model_defines,
      const std::vector<std::map<ge::AscendString, ge::AscendString>> &model_options,
      const std::map<ge::AscendString, ge::AscendString> &options);

  ge::Status ConstructFlowGraph(const std::vector<FlowDataInfo> &flow_data_infos,
                                const std::vector<FlowNodeInfo> &flow_node_infos);
  ge::Status BuildFlowGraph(const std::map<ge::AscendString, ge::AscendString> &options, GeApi *ge_api = nullptr);

  ge::Status ConstructFlowGraph(const FlowNodeDef &flow_node_def,
                                const std::map<ge::AscendString, ge::AscendString> &options);

  const std::vector<NnModelIoInfo> &GetNnModelIoInfos() const {
    return nn_model_io_infos_;
  }

  size_t GetDeployedDeviceNum() const {
    return deploy_info_.GetDeployedDeviceNum();
  }

  size_t GetPipelineStageNum(const size_t model_index) const {
    return nn_model_io_infos_[model_index].GetPipelineStageNum();
  }

  const std::vector<std::string> &GetInferenceModelOmPath(const size_t model_index) const {
    return inference_model_paths_[model_index];
  }

  const std::vector<std::string> &GetPostProcessModelOmPath(const size_t model_index) const {
    return pp_model_paths_[model_index];
  }

  bool HasPostProcessModel(const size_t model_index) const {
    return nn_model_io_infos_[model_index].GetHasPostProcessModel();
  }

  const std::vector<std::pair<int64_t, int64_t>> &GetListenIpsInfo() const {
    return deploy_info_.GetListenIpsInfo();
  }

  bool NeedOutput(const size_t model_index, const size_t stage_id, const size_t device_index_in_stage) const {
    return stage_id == ((nn_model_io_infos_[model_index].GetPipelineStageNum() - 1U)) && (device_index_in_stage == 0U);
  }

  void CreateFlowDataInfo(const std::string &prefix, const std::vector<uint32_t> &indices,
                          std::vector<std::vector<int64_t>> inputs_data_shape,
                          std::vector<ge::DataType> inputs_data_dtypes,
                          std::vector<FlowDataInfo> &flow_data_infos) const;

  void SetCacheEngineMode(bool cache_engine_mode);
  void SetParseModelIo(bool parse_model_io);
  ge::Status GetKvTensorSizes(std::set<uint32_t> &kv_tensor_size) const;
 private:
  ge::Status ConvertInputModelsToOm(
      const std::map<ge::AscendString, std::vector<ge::ModelBufferData>> &model_type_to_buffer_datas,
      const std::map<ge::AscendString, ge::AscendString> &options, size_t model_index);

  ge::Status ParserOmToFlowModel(const std::vector<std::string> &om_paths, std::vector<std::string> &flow_model_paths,
                                 size_t model_index);
  /// @ingroup llm_engine
  /// @brief 加载的om是切分后的flow_model模型数据，将sub_model从pne_modle转成flow_model并落盘到om 供modelpp使用
  /// @param [in] om_path: 切分后的flow_model模型数据
  /// @param [output] flow_model_paths: 落盘的模型数据
  /// @return: Status
  ge::Status ParserOmToFlowModel(const std::string &om_path, std::vector<std::string> &flow_model_paths,
                                 size_t model_index);
  ge::Status ParserModelBufferDataToFlowModel(const std::vector<ge::ModelBufferData> &model_buffer_datas,
                                              const std::vector<std::string> &om_paths,
                                              std::vector<std::string> &flow_model_paths,
                                              size_t model_index);
  ge::dflow::FlowData CreateFlowData(std::string data_name, const int64_t index,
                                     const ge::TensorDesc &tensor_desc) const;
  ge::dflow::FlowNode CreateFlowNode(const std::string &node_name, uint32_t input_num, uint32_t output_num,
                                     const std::string &compile_config, const FunctionPpSetter &pp_setter) const;
  ge::Status PreparePostProcessFlowModel(const std::vector<ge::ModelBufferData> &model_buffer_datas,
                                         const std::map<ge::AscendString, ge::AscendString> &options,
                                         std::vector<std::string> &flow_model_paths, size_t model_index) const;
  ge::Status GenerateUniquePathStr(const FlowNodeDef &flow_node_def,
                                   const std::map<ge::AscendString, ge::AscendString> &options);

  uint64_t cluster_id_;
  bool cache_engine_mode_ = false;
  bool parse_model_io_ = true;
  DeployInfo deploy_info_;
  std::string unique_path_str_;
  std::vector<NnModelIoInfo> nn_model_io_infos_;
  std::vector<std::vector<std::string>> inference_model_paths_;
  std::vector<std::vector<std::string>> pp_model_paths_;
  std::shared_ptr<ge::dflow::FlowGraph> flow_graph_{nullptr};
};
}  // namespace llm
#endif  // AIR_RUNTIME_LLM_ENGINE_COMMON_FLOW_GRAPH_MANAGER_H_
