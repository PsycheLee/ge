/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_LLM_ENGINE_LLM_MANAGER_UTILS_H
#define AIR_RUNTIME_LLM_ENGINE_LLM_MANAGER_UTILS_H
#include <unordered_map>
#include <utility>
#include <dirent.h>
#include "llm_datadist/llm_error_codes.h"
#include "ge/ge_api.h"
#include "ge/ge_ir_build.h"
#include "nlohmann/json.hpp"
#include "runtime/context.h"
#include "dflow/inc/data_flow/model/flow_model.h"
#include "flow_graph/data_flow.h"
#include "common/flow_graph_manager.h"
#include "common/llm_inner_types.h"

namespace llm {
constexpr const char OPTION_DATA_FLOW_DEPLOY_INFO_PATH[] = "ge.experiment.data_flow_deploy_info_path";
constexpr int32_t kDefaultInputWaitTime = 1;
constexpr int32_t kDefaultSyncKvWaitTime = 1000;
constexpr int32_t kDefaultNnExecuteWaitTime = 1000;
constexpr int32_t kDefaultProcessReqWaitTime = 3000;

struct DecoderWaitTimeInfo {
  int32_t input_wait_time{kDefaultInputWaitTime};
  int32_t sync_kv_wait_time{kDefaultSyncKvWaitTime};
  int32_t nn_execute_wait_time{kDefaultNnExecuteWaitTime};
  int32_t process_req_wait_time{kDefaultProcessReqWaitTime};
};

enum class ServerType : uint32_t { Prompt = 0U, Decoder };

class LLMUtils {
 public:
  /// @ingroup llm_utils
  /// @brief Concatenate shape array for debug
  /// @param [in] array
  /// @return Concatenate numbers
  static std::string DimsToStr(const std::vector<int64_t> &array);

  /// @ingroup llm_utils
  /// @brief 比较输入Tensor的dims 和 Shape是否相等，shape中可以包含-1，表示动态分档
  /// @param [in] tensor_dims
  /// @param [in] input_shape
  /// @return 对比shape是否相等
  static bool IsTensorDimsValid(const std::vector<int64_t> &tensor_dims, const std::vector<int64_t> &input_shape);

  static ge::Status ParserInputsShapeAndDtype(const std::map<ge::AscendString, ge::AscendString> &options,
                                              const ge::AscendString &shape_key, const ge::AscendString &dtype_key,
                                              std::vector<std::vector<int64_t>> &input_shapes,
                                              std::vector<ge::DataType> &input_dtypes);

  static void BuildInput(ge::Tensor &input_tensor, const std::vector<int64_t> &shape, const size_t input_size);
  static ge::Status ParserWaitTimeInfo(const std::map<ge::AscendString, ge::AscendString> &options,
                                       DecoderWaitTimeInfo &wait_time_info);

  static ge::Status InitBatchDimIndex(const std::map<ge::AscendString, ge::AscendString> &options,
                                      const std::vector<std::vector<int64_t>> &input_shapes,
                                      std::vector<int64_t> &inputs_batch_dim_index);
  static ge::Status InitBatchInputsPadding(const std::map<ge::AscendString, ge::AscendString> &options,
                                           const std::vector<std::vector<int64_t>> &input_shapes,
                                           std::vector<int64_t> &batch_inputs_padding);
  static ge::Status InitBatchSize(const std::vector<std::vector<int64_t>> &input_shapes,
                                  const std::vector<int64_t> &inputs_batch_dim_index, int64_t &batch_size);
  static ge::Status UpdateBatchInputs(const std::vector<ge::Tensor> &inputs, const uint64_t batch_index,
                                      const std::vector<std::vector<int64_t>> &input_shapes,
                                      const std::vector<int64_t> &inputs_batch_dim_index,
                                      const std::vector<ge::DataType> &input_dtypes,
                                      std::vector<ge::Tensor> &batch_input_tensors);
  static std::vector<ge::Tensor> SeparateRequestOutput(const std::vector<ge::Tensor> &outputs,
                                                       const uint64_t batch_index);
  static ge::Status InitInputNodeDeployment(const std::map<ge::AscendString, ge::AscendString> &options,
                                            std::vector<int32_t> &input_node_deployment);
  static bool ContainsEmptyStrings(const std::vector<std::string> &vec);
  static std::vector<int64_t> ConvertDimSliceToShapeDims(const std::vector<std::pair<int64_t, int64_t>> &dim_slices);
  static ge::Status InitMultiInputShapeAndDtype(const std::map<ge::AscendString, ge::AscendString> &options,
                                                const ge::AscendString &shape_key, const ge::AscendString &dtype_key,
                                                std::vector<std::vector<std::vector<int64_t>>> &input_shapes,
                                                std::vector<std::vector<ge::DataType>> &input_dtypes);
  static ge::Status CheckOutputsRetCode(const std::vector<ge::Tensor> &outputs);
  static void GenerateIndices(std::vector<std::vector<uint32_t> *> targets);
  static ge::Status ParsePipelineInputIndices(
      const std::vector<std::map<ge::AscendString, ge::AscendString>> &model_options,
      const std::vector<NnModelIoInfo> &nn_model_io_infos,
      std::vector<std::vector<std::vector<uint32_t>>> &pipeline_input_indices);
  template<typename T>
  static ge::Status ToNumber(const std::string &num_str, T &value) {
    std::stringstream ss(num_str);
    ss >> value;
    GE_CHK_BOOL_RET_STATUS(!ss.fail(), ge::LLM_PARAM_INVALID, "Failed to convert [%s] to number", num_str.c_str());
    GE_CHK_BOOL_RET_STATUS(ss.eof(), ge::LLM_PARAM_INVALID, "Failed to convert [%s] to number", num_str.c_str());
    return ge::SUCCESS;
  }
  static ge::Status InitPagedAttentionOptions(const std::map<ge::AscendString, ge::AscendString> &options,
                                              PagedAttentionOptions &paged_attention_options);

  static ge::Status UpdateInputTensor(const size_t batch_dim, const int64_t actual_batch_size,
                                      uint8_t *tensor_data, ge::Tensor &tensor);
  static ge::Status ParseBatchMode(const std::map<ge::AscendString, ge::AscendString> &options, bool &is_auto_batching);

  static std::string FormatAbsolutePath(const std::string &path);

  static ge::Status GetFolderPath(const std::string &file_path, std::string &folder_path);

  static ge::Status ParseEnableBufCfg(const std::map<ge::AscendString, ge::AscendString> &options, bool &enable);

  static std::string DebugString(const CacheKey &cache_key);

  static std::string AddModelPpClosure(const FlowGraphManager &flow_graph_manager, const size_t model_id,
                                       const int32_t device_id, const int64_t cluster_id, ge::dflow::FunctionPp &pp);

  static ge::Status ParserDeviceId(const std::map<ge::AscendString, ge::AscendString> &options, int32_t &device_id);

  static ge::Status ParseDeviceId(const std::map<ge::AscendString, ge::AscendString> &options,
                                  std::vector<int32_t> &device_ids, const char *option);

  static ge::Status GenerateClusterInfo(uint64_t cluster_id,
                                        bool need_listen_ip,
                                        size_t device_num,
                                        std::map<ge::AscendString, ge::AscendString> &options);

  static std::string GenerateNumaConfig(std::vector<int32_t> &device_ids);

  static ge::Status ParseListenIpInfo(const std::map<ge::AscendString, ge::AscendString> &options,
                                      uint32_t &ip_int,
                                      uint32_t &port);

  static ge::Status IpToInt(const std::string &ip, uint32_t &ip_int);

  static ge::Status IntToIp(uint32_t ip_int, std::string &ip_str);

  static ge::Status FindContiguousBlockIndexPair(const std::vector<std::pair<int64_t, int64_t>> &block_mapping,
                                                 std::vector<std::vector<std::pair<int64_t, int64_t>>> &result);

  static ge::Status FindContiguousBlockIndexPair(const std::vector<uint64_t> &src_blocks,
                                                 const std::vector<uint64_t> &dst_blocks,
                                                 std::vector<std::vector<std::pair<int64_t, int64_t>>> &result);
  static ge::Status ParseFlag(const std::string &option_name,
                              const std::map<ge::AscendString, ge::AscendString> &options,
                              bool &enabled);

  template <typename T>
  inline static void AssignRequired(T &variable, const string &key, const nlohmann::json &json) {
    try {
      json.at(key).get_to(variable);
    } catch (const nlohmann::json::exception &e) {
      GELOGE(ge::LLM_PARAM_INVALID, "Failed to read %s, err msg:%s.", key.c_str(), e.what());
      throw e;
    }
  }
 private:
  static ge::Status ParseListenIpInfo(const std::string &option,
                                      uint32_t &ip_int,
                                      uint32_t &port);
};

template <typename T>
std::string ToString(const std::vector<std::vector<T>> &v) {
  bool first = true;
  std::stringstream ss;
  ss << "[";
  for (const auto &x : v) {
    if (first) {
      first = false;
      ss << ge::ToString(x);
    } else {
      ss << ", " << ge::ToString(x);
    }
  }
  ss << "]";
  return ss.str();
}
template <typename T>
std::string ToString(const std::vector<T> &v) {
  return ge::ToString(v);
}

class TemporaryRtContext {
 public:
  explicit TemporaryRtContext(rtContext_t context);
  ~TemporaryRtContext();

 private:
  rtContext_t prev_context_ = nullptr;
};
}  // namespace llm
#endif  // AIR_RUNTIME_LLM_ENGINE_LLM_MANAGER_UTILS_H
