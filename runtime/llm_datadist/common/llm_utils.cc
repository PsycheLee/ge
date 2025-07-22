/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "llm_utils.h"
#include <iostream>
#include <regex>
#include "mmpa/mmpa_api.h"
#include "llm_datadist/llm_engine_types.h"
#include "common/llm_inner_types.h"
#include "common/checker.h"
#include "common/ge_common/string_util.h"
#include "common/helper/model_helper.h"
#include "framework/common/debug/ge_log.h"
#include "framework/common/util.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/tensor_adapter.h"
#include "graph/utils/tensor_utils.h"
#include "dflow/inc/data_flow/flow_graph/model_pp.h"
#include "llm_datadist/llm_datadist.h"

namespace llm {
namespace {
constexpr char kPrefixPath[] = "./";
constexpr char kLogicDeviceId[] = "logic_device_id";
constexpr char kLogicDevList[] = "logic_device_list";
constexpr char kBatchDeployInfo[] = "batch_deploy_info";
constexpr char kFlowNodeList[] = "flow_node_list";
constexpr char kCmakeListPath[] = "CMakeLists.txt";
constexpr const char kDisableFlag[] = "0";
constexpr const char kEnableFlag[] = "1";
constexpr ge::float32_t kDefaultFloatValue = 0.0f;
constexpr uint32_t kRequestFirstDim = 1U;
constexpr size_t kMemAlignment = 64U;
constexpr int64_t kNoNeedBatchIndex = -1L;

ge::Status IsPositiveInteger(const std::string &input_string) {
  // 输入 字符串需要是大于0的整数
  // 检查字符串是否为空
  GE_ASSERT_TRUE(!input_string.empty(), "Input string is empty.");
  // 检查字符串是否包含非数字字符
  for (const char &c : input_string) {
    GE_ASSERT_TRUE(std::isdigit(c) != 0, "Input string contains non-numeric characters.");
  }
  return ge::SUCCESS;
}

ge::Status InputShapeSplitAnaly(const std::vector<std::string> &input_shape_str,
                                std::vector<std::vector<int64_t>> &input_shapes) {
  GE_ASSERT_TRUE(!llm::LLMUtils::ContainsEmptyStrings(input_shape_str),
                 "InputShape contain empty element, please check.");
  for (uint32_t i = 0U; i < input_shape_str.size(); i++) {
    std::vector<std::string> input_shape_str_nums = ge::StringUtils::Split(input_shape_str[i], ',');
    GE_ASSERT_TRUE(!llm::LLMUtils::ContainsEmptyStrings(input_shape_str_nums),
                   "InputShape contain empty element, please check.");
    std::vector<int64_t> input_shape_i;
    for (const auto &input_j_str : input_shape_str_nums) {
      int64_t input_j = -1;
      GE_ASSERT_SUCCESS(ge::ConvertToInt64(input_j_str, input_j), "%s is not a int64 value.", input_j_str.c_str());
      input_shape_i.emplace_back(input_j);
    }
    input_shapes.emplace_back(input_shape_i);
  }
  return ge::SUCCESS;
}

ge::Status InputDtypeSplitAnaly(const std::vector<std::string> &input_dtype_str,
                                std::vector<ge::DataType> &input_dtypes) {
  GE_ASSERT_TRUE(!llm::LLMUtils::ContainsEmptyStrings(input_dtype_str),
                 "InputDtype contain empty element, please check.");
  for (uint32_t i = 0U; i < input_dtype_str.size(); i++) {
    int64_t input_i = -1;
    GE_ASSERT_SUCCESS(ge::ConvertToInt64(input_dtype_str[i], input_i), "%s is not a int64 value.",
                      input_dtype_str[i].c_str());
    input_dtypes.emplace_back(static_cast<ge::DataType>(input_i));
  }
  return ge::SUCCESS;
}

ge::Status CheckBlocksContinuous(const std::vector<std::pair<int64_t, int64_t>> &current_group) {
  const bool is_contiguous =
      ((current_group.back().first - current_group.front().first) == static_cast<int64_t>(current_group.size() - 1U)) &&
      ((current_group.back().second - current_group.front().second) == static_cast<int64_t>(current_group.size() - 1U));
  GE_CHK_BOOL_RET_STATUS(is_contiguous, ge::FAILED,
                         "aggregate contiguous block failed, src index[%ld-%ld], dst index[%ld-%ld], group size:%zu",
                         current_group.front().first, current_group.back().first, current_group.front().second,
                         current_group.back().second, current_group.size());
  return ge::SUCCESS;
}
}  // namespace

std::string LLMUtils::DimsToStr(const std::vector<int64_t> &array) {
  std::string res = "(";
  for (uint32_t i = 0; i < array.size(); i++) {
    res.append(std::to_string(array[i]));
    if (i != array.size() - 1) {
      res.append(",");
    } else {
      res.append(")");
    }
  }
  return res;
}

bool LLMUtils::IsTensorDimsValid(const std::vector<int64_t> &tensor_dims, const std::vector<int64_t> &input_shape) {
  // 比较向量大小
  if (tensor_dims.size() != input_shape.size()) {
    return false;
  }
  // 逐元素比较
  for (size_t i = 0; i < tensor_dims.size(); ++i) {
    if (input_shape[i] == -1) {
      continue;
    }
    if (tensor_dims[i] != input_shape[i]) {
      return false;
    }
  }
  // 所有元素相等
  return true;
}

void LLMUtils::BuildInput(ge::Tensor &input_tensor, const std::vector<int64_t> &shape, const size_t input_size) {
  std::vector<domi::float32_t> input_tensor_data(input_size, kDefaultFloatValue);
  ge::TensorDesc desc(ge::Shape(shape), ge::FORMAT_ND, ge::DT_FLOAT);
  input_tensor.SetTensorDesc(desc);
  input_tensor.SetData(reinterpret_cast<uint8_t *>(input_tensor_data.data()), input_size * 4U);
}

ge::Status LLMUtils::ParserInputsShapeAndDtype(const std::map<ge::AscendString, ge::AscendString> &options,
                                               const ge::AscendString &shape_key, const ge::AscendString &dtype_key,
                                               std::vector<std::vector<int64_t>> &input_shapes,
                                               std::vector<ge::DataType> &input_dtypes) {
  auto iter = options.find(shape_key);
  GE_ASSERT_TRUE(iter != options.end(), "options of llm engine Initialize must contain: %s.", shape_key.GetString());
  GE_CHECK_NOTNULL(iter->second);
  GELOGI("get shape info: key:[%s], value:[%s]", shape_key.GetString(), iter->second.GetString());
  std::vector<std::string> input_shape_str = ge::StringUtils::Split(iter->second.GetString(), ';');
  GE_ASSERT_SUCCESS(InputShapeSplitAnaly(input_shape_str, input_shapes));
  GE_ASSERT_TRUE(input_shape_str.size() == input_shapes.size(),
                 "input_shape_str size != input_shapes_ size, %zu != %zu.", input_shape_str.size(),
                 input_shapes.size());

  iter = options.find(dtype_key);
  GE_ASSERT_TRUE(iter != options.end(), "options of llm engine Initialize must contain: %s.", dtype_key.GetString());
  GE_CHECK_NOTNULL(iter->second);
  GELOGI("get dtype info: key:[%s], value:[%s]", dtype_key.GetString(), iter->second.GetString());
  std::vector<std::string> input_dtype_str = ge::StringUtils::Split(iter->second.GetString(), ';');
  GE_ASSERT_SUCCESS(InputDtypeSplitAnaly(input_dtype_str, input_dtypes));
  GE_ASSERT_TRUE(input_shapes.size() == input_dtypes.size(), "%s size != %s size, %zu != %zu.", shape_key.GetString(),
                 dtype_key.GetString(), input_shapes.size(), input_dtypes.size());
  GELOGI("shape:[%s] size:[%zu], dtype:[%s] size:[%zu].", shape_key.GetString(), input_shapes.size(),
         dtype_key.GetString(), input_dtypes.size());
  return ge::SUCCESS;
}

ge::Status LLMUtils::ParserWaitTimeInfo(const std::map<ge::AscendString, ge::AscendString> &options,
                                        DecoderWaitTimeInfo &wait_time_info) {
  const auto &input_wait_time_iter = options.find(LLM_OPTION_INPUT_WAIT_TIME);
  if (input_wait_time_iter != options.cend()) {
    GELOGI("get input wait time:%s ms.", input_wait_time_iter->second.GetString());
    GE_CHK_BOOL_RET_STATUS(IsPositiveInteger(input_wait_time_iter->second.GetString()) == ge::SUCCESS,
                           ge::LLM_PARAM_INVALID,
                           "input wait time:%s is invalid, wait time value should be a positive integer.",
                           input_wait_time_iter->second.GetString());
    wait_time_info.input_wait_time = std::atoi(input_wait_time_iter->second.GetString());
  }
  const auto &sync_kv_wait_time_iter = options.find(LLM_OPTION_SYNC_KV_CACHE_WAIT_TIME);
  if (sync_kv_wait_time_iter != options.cend()) {
    GELOGI("get sync kv wait time:%s ms.", sync_kv_wait_time_iter->second.GetString());
    GE_CHK_BOOL_RET_STATUS(IsPositiveInteger(sync_kv_wait_time_iter->second.GetString()) == ge::SUCCESS,
                           ge::LLM_PARAM_INVALID,
                           "sync kv wait time:%s is invalid, wait time value should be a positive integer.",
                           sync_kv_wait_time_iter->second.GetString());
    wait_time_info.sync_kv_wait_time = std::atoi(sync_kv_wait_time_iter->second.GetString());
  }
  const auto &nn_execute_wait_time_iter = options.find(LLM_OPTION_NN_EXECUTE_WAIT_TIME);
  if (nn_execute_wait_time_iter != options.cend()) {
    GELOGI("get nn execute wait time:%s ms.", nn_execute_wait_time_iter->second.GetString());
    GE_CHK_BOOL_RET_STATUS(IsPositiveInteger(nn_execute_wait_time_iter->second.GetString()) == ge::SUCCESS,
                           ge::LLM_PARAM_INVALID,
                           "nn execute wait time:%s is invalid, wait time value should be a positive integer.",
                           nn_execute_wait_time_iter->second.GetString());
    wait_time_info.nn_execute_wait_time = std::atoi(nn_execute_wait_time_iter->second.GetString());
  }
  const auto &proc_req_wait_time_iter = options.find(LLM_OPTION_PROCESS_REQUEST_WAIT_TIME);
  if (proc_req_wait_time_iter != options.cend()) {
    GELOGI("get process request wait time:%s ms.", proc_req_wait_time_iter->second.GetString());
    GE_CHK_BOOL_RET_STATUS(IsPositiveInteger(proc_req_wait_time_iter->second.GetString()) == ge::SUCCESS,
                           ge::LLM_PARAM_INVALID,
                           "process request wait time:%s is invalid, wait time value should be a positive integer.",
                           proc_req_wait_time_iter->second.GetString());
    wait_time_info.process_req_wait_time = std::atoi(proc_req_wait_time_iter->second.GetString());
  }
  return ge::SUCCESS;
}

ge::Status LLMUtils::InitBatchDimIndex(const std::map<ge::AscendString, ge::AscendString> &options,
                                       const std::vector<std::vector<int64_t>> &input_shapes,
                                       std::vector<int64_t> &inputs_batch_dim_index) {
  const auto &dim_index_iter = options.find(LLM_OPTION_INPUTS_BATCH_DIM_INDEX);
  if (dim_index_iter != options.cend()) {
    inputs_batch_dim_index.clear();
    std::vector<std::string> dim_indexes = ge::StringUtils::Split(dim_index_iter->second.GetString(), ';');
    GE_ASSERT_TRUE(!dim_indexes.empty(), "%s option is invalid.", LLM_OPTION_INPUTS_BATCH_DIM_INDEX);
    for (const auto &dim_index : dim_indexes) {
      int64_t dim_index_num;
      GE_ASSERT_SUCCESS(ge::ConvertToInt64(dim_index, dim_index_num), "Inputs batch dim index:%s is invalid",
                        dim_index.c_str());
      inputs_batch_dim_index.emplace_back(dim_index_num);
    }
    GE_ASSERT_TRUE(inputs_batch_dim_index.size() == input_shapes.size(),
                   "The option:%s, value:%s is invalid.The number of parsed option is incorrect, please check.size:%zu"
                   " is not equal to inputs shape size:%zu.",
                   LLM_OPTION_INPUTS_BATCH_DIM_INDEX, dim_index_iter->second.GetString(), inputs_batch_dim_index.size(),
                   input_shapes.size());
  }
  GELOGI("[InitOption]llm.InputsBatchSizeDimIndex size:%zu, value:%s.", inputs_batch_dim_index.size(),
         ge::StringUtils::Join(inputs_batch_dim_index.begin(), inputs_batch_dim_index.end(), ",").c_str());
  return ge::SUCCESS;
}

ge::Status LLMUtils::InitBatchInputsPadding(const std::map<ge::AscendString, ge::AscendString> &options,
                                            const std::vector<std::vector<int64_t>> &input_shapes,
                                            std::vector<int64_t> &batch_inputs_padding) {
  const auto &iter = options.find(LLM_OPTION_INPUTS_BATCH_PADDING);
  GE_ASSERT_TRUE(iter != options.end(), "options of llm engine Initialize must contain: %s.",
                 LLM_OPTION_INPUTS_BATCH_PADDING);
  batch_inputs_padding.clear();
  std::vector<std::string> inputs_padding = ge::StringUtils::Split(iter->second.GetString(), ';');
  GE_ASSERT_TRUE(!inputs_padding.empty(), "%s option is invalid.", LLM_OPTION_INPUTS_BATCH_PADDING);
  for (const auto &input_padding : inputs_padding) {
    int64_t input_padding_num;
    GE_ASSERT_SUCCESS(ge::ConvertToInt64(input_padding, input_padding_num), "Inputs batch input padding:%s is invalid",
                      input_padding.c_str());
    batch_inputs_padding.emplace_back(input_padding_num);
  }
  GE_ASSERT_TRUE(batch_inputs_padding.size() == input_shapes.size(),
                 "The option:%s, value:%s is invalid.The number of parsed option is incorrect, please check.size:%zu"
                 " is not equal to inputs shape size:%zu.",
                 LLM_OPTION_INPUTS_BATCH_PADDING, iter->second.GetString(), batch_inputs_padding.size(),
                 input_shapes.size());
  GELOGI("[InitOption]llm.InputsBatchPadding size:%zu, value:%s.", batch_inputs_padding.size(),
         ge::StringUtils::Join(batch_inputs_padding.begin(), batch_inputs_padding.end(), ",").c_str());
  return ge::SUCCESS;
}

ge::Status LLMUtils::InitBatchSize(const std::vector<std::vector<int64_t>> &input_shapes,
                                   const std::vector<int64_t> &inputs_batch_dim_index, int64_t &batch_size) {
  bool is_batch_size_needed = false;
  for (size_t i = 0U; i < inputs_batch_dim_index.size(); i++) {
    const auto batch_dim_index = inputs_batch_dim_index[i];
    if (batch_dim_index != kNoNeedBatchIndex) {
      is_batch_size_needed = true;
      GE_ASSERT_TRUE(static_cast<size_t>(batch_dim_index) < input_shapes[i].size());
      batch_size = input_shapes[i][static_cast<size_t>(batch_dim_index)];
      break;
    }
  }
  if (!is_batch_size_needed) {
    batch_size = 1L;
  }
  GELOGI("[InitOption]batch_size:%ld", batch_size);
  return ge::SUCCESS;
}

ge::Status LLMUtils::UpdateBatchInputs(const std::vector<ge::Tensor> &inputs, const uint64_t batch_index,
                                       const std::vector<std::vector<int64_t>> &input_shapes,
                                       const std::vector<int64_t> &inputs_batch_dim_index,
                                       const std::vector<ge::DataType> &input_dtypes,
                                       std::vector<ge::Tensor> &batch_input_tensors) {
  GE_ASSERT_TRUE(((inputs.size() == batch_input_tensors.size()) && (inputs.size() == input_shapes.size()) &&
                  (input_dtypes.size() == inputs_batch_dim_index.size()) && (inputs.size() == input_dtypes.size())),
                 "input size error, "
                 "inputs:%zu,input_shapes%zu,inputs_batch_dim_index:%zu,input_dtypes:%zu,batch_input_tensors:%zu",
                 inputs.size(), input_shapes.size(), inputs_batch_dim_index.size(), input_dtypes.size(),
                 batch_input_tensors.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto &input_tensor = inputs[i];
    auto &batch_input_tensor = batch_input_tensors[i];
    const auto &input_shape = input_shapes[i];
    const int64_t batch_dim_index = inputs_batch_dim_index[i];
    GE_ASSERT_TRUE(batch_dim_index < static_cast<int64_t>(input_shape.size()),
                   "batch dim index:%ld is out of range, dim size:%zu", batch_dim_index, input_shape.size());
    if (batch_dim_index == kNoNeedBatchIndex) {
      GELOGI("Input:%zu is not need batching", i);
      batch_input_tensor = input_tensor;
      continue;
    }

    if ((batch_index + 1) * input_tensor.GetSize() > batch_input_tensor.GetSize()) {
      GELOGE(ge::FAILED, "batch index:%lu is out of range, input:%zu tensor size:%zu, model size:%zu", batch_index, i,
             input_tensor.GetSize(), batch_input_tensor.GetSize());
      return ge::FAILED;
    }
    uint64_t element_size = ge::GetSizeByDataType(input_dtypes[i]);
    uint64_t copy_times =
        std::accumulate(input_shape.begin(), input_shape.begin() + batch_dim_index, 1, std::multiplies<uint64_t>());
    uint64_t offset =
        std::accumulate(input_shape.begin() + batch_dim_index, input_shape.end(), 1, std::multiplies<uint64_t>());
    uint64_t copy_continuous_dim_size =
        std::accumulate(input_shape.begin() + batch_dim_index + 1, input_shape.end(), 1, std::multiplies<uint64_t>());
    for (size_t j = 0U; j < copy_times; ++j) {
      auto dst = batch_input_tensor.GetData() + batch_index * copy_continuous_dim_size * element_size +
                 j * offset * element_size;
      GE_ASSERT_EOK(memcpy_s(dst, copy_continuous_dim_size * element_size,
                             input_tensor.GetData() + j * copy_continuous_dim_size * element_size,
                             copy_continuous_dim_size * element_size),
                    "copy input_tensor data failed.");
    }
  }
  return ge::SUCCESS;
}

std::vector<ge::Tensor> LLMUtils::SeparateRequestOutput(const std::vector<ge::Tensor> &outputs,
                                                        const uint64_t batch_index) {
  std::vector<ge::Tensor> request_output;
  request_output.resize(outputs.size());
  for (size_t i = 0U; i < outputs.size(); ++i) {
    std::vector<int64_t> dims{kRequestFirstDim};
    const auto &output_dims = outputs[i].GetTensorDesc().GetShape().GetDims();
    for (size_t j = 1U; j < output_dims.size(); ++j) {
      dims.emplace_back(output_dims[j]);
    }
    ge::Shape ge_shape(dims);
    ge::TensorDesc tensor_desc(ge_shape);
    tensor_desc.SetDataType(outputs[i].GetTensorDesc().GetDataType());
    tensor_desc.SetOriginShape(ge_shape);
    request_output[i].SetTensorDesc(tensor_desc);
    uint8_t *output_data = const_cast<uint8_t *>(outputs[i].GetData());
    int64_t request_output_size = 0;
    const ge::GeTensorDesc ge_tensor_desc(ge::TensorAdapter::TensorDesc2GeTensorDesc(tensor_desc));
    ge::TensorUtils::GetTensorSizeInBytes(ge_tensor_desc, request_output_size);
    const auto output_buffer = ge::MakeShared<ge::AlignedPtr>(request_output_size, kMemAlignment);
    if (memcpy_s(output_buffer->MutableGet(), static_cast<size_t>(request_output_size),
                 output_data + (batch_index * request_output_size), static_cast<size_t>(request_output_size)) != EOK) {
      GELOGE(ge::FAILED, "copy output_data failed.");
      return request_output;
    }
    ge::GeTensor ge_tensor(ge_tensor_desc);
    ge_tensor.SetData(output_buffer, static_cast<size_t>(request_output_size));
    request_output[i] = std::move(ge::TensorAdapter::AsTensor(ge_tensor));
  }
  GELOGI("SeparateRequestOutput success, size:%zu", request_output.size());
  return request_output;
}

bool LLMUtils::ContainsEmptyStrings(const std::vector<std::string> &vec) {
  return std::any_of(vec.begin(), vec.end(), [](const std::string &str) { return str.empty(); });
}

std::vector<int64_t> LLMUtils::ConvertDimSliceToShapeDims(const std::vector<std::pair<int64_t, int64_t>> &dim_slices) {
  std::vector<int64_t> dims;
  std::transform(dim_slices.begin(), dim_slices.end(), std::back_inserter(dims),
                 [](const std::pair<int64_t, int64_t> &dim_slice) {
                   bool has_unknown_dim = (dim_slice.first == -1) || (dim_slice.second == -1);
                   int64_t range = has_unknown_dim ? static_cast<int64_t>(-1) : (dim_slice.second - dim_slice.first);
                   return range;
                 });
  return dims;
}

ge::Status LLMUtils::InitMultiInputShapeAndDtype(const std::map<ge::AscendString, ge::AscendString> &options,
                                                 const ge::AscendString &shape_key,
                                                 const ge::AscendString &dtype_key,
                                                 std::vector<std::vector<std::vector<int64_t>>> &input_shapes,
                                                 std::vector<std::vector<ge::DataType>> &input_dtypes) {
  auto iter = options.find(shape_key);
  GE_ASSERT_TRUE(iter != options.end(), "options of llm engine Initialize must contain: %s.", shape_key.GetString());
  GE_CHECK_NOTNULL(iter->second);
  GELOGI("get shape info: %s %s", shape_key.GetString(), iter->second.GetString());
  std::vector<std::string> option_value = ge::StringUtils::Split(iter->second.GetString(), '|');
  for (const auto &input_shape_value : option_value) {
    std::vector<std::string> input_shape_str = ge::StringUtils::Split(input_shape_value, ';');
    std::vector<std::vector<int64_t>> input_shape_tmp;
    GE_ASSERT_SUCCESS(InputShapeSplitAnaly(input_shape_str, input_shape_tmp));
    GE_ASSERT_TRUE(input_shape_str.size() == input_shape_tmp.size(),
                   "input_shape_str size != input_shapes_ size, %zu != %zu.", input_shape_str.size(),
                   input_shapes.size());
    input_shapes.emplace_back(input_shape_tmp);
  }

  iter = options.find(dtype_key);
  GE_ASSERT_TRUE(iter != options.end(), "options of llm engine Initialize must contain: %s.", dtype_key.GetString());
  GE_CHECK_NOTNULL(iter->second);
  GELOGI("get dtype info: %s %s", dtype_key.GetString(), iter->second.GetString());
  option_value = ge::StringUtils::Split(iter->second.GetString(), '|');
  for (const auto &input_dtype_value : option_value) {
    std::vector<std::string> input_dtype_str = ge::StringUtils::Split(input_dtype_value, ';');
    std::vector<ge::DataType> input_dtype_tmp;
    GE_ASSERT_SUCCESS(InputDtypeSplitAnaly(input_dtype_str, input_dtype_tmp));
    input_dtypes.emplace_back(input_dtype_tmp);
  }

  GE_ASSERT_TRUE(input_shapes.size() == input_dtypes.size(), "%s size != %s size, %zu != %zu.", shape_key.GetString(),
                 dtype_key.GetString(), input_shapes.size(), input_dtypes.size());
  for (size_t i = 0UL; i < input_shapes.size(); ++i) {
    GE_ASSERT_TRUE(input_shapes[i].size() == input_dtypes[i].size(), "%s size != %s size, %zu != %zu.",
                   shape_key.GetString(), dtype_key.GetString(), input_shapes[i].size(), input_dtypes[i].size());
  }
  GELOGI("shape:%s size:%zu, dtype:%s size:%zu.", shape_key.GetString(), input_shapes.size(), dtype_key.GetString(),
         input_dtypes.size());
  return ge::SUCCESS;
}

ge::Status LLMUtils::InitInputNodeDeployment(const std::map<ge::AscendString, ge::AscendString> &options,
                                             std::vector<int32_t> &input_node_deployment) {
  const auto &iter = options.find(LLM_OPTION_INPUT_NODE_DEPLOYMENT);
  if (iter != options.cend()) {
    GELOGI("[InitOption]%s has value:%s.", LLM_OPTION_INPUT_NODE_DEPLOYMENT, iter->second.GetString());
    std::vector<std::string> node_deployments = ge::StringUtils::Split(iter->second.GetString(), ';');
    for (const auto &node_deployment : node_deployments) {
      int64_t device_id;
      GE_ASSERT_SUCCESS(ge::ConvertToInt64(node_deployment, device_id), "Inputs batch dim index:%s is invalid",
                        node_deployment.c_str());
      input_node_deployment.emplace_back(device_id);
    }
  }
  return ge::SUCCESS;
}

ge::Status LLMUtils::CheckOutputsRetCode(const std::vector<ge::Tensor> &outputs) {
  for (size_t i = 0U; i < outputs.size(); ++i) {
    const auto &output = outputs[i];
    const auto data = output.GetData();
    GE_CHK_BOOL_RET_STATUS(output.GetSize() > 0U, ge::FAILED, "Output[%zu] is invalid, data is empty", i);
    const auto ret = ConvertRetCode(static_cast<int32_t>(*data));
    GE_CHK_BOOL_RET_STATUS(ret == ge::SUCCESS, ret, "Output [%zu] ret is failed", i);
  }
  return ge::SUCCESS;
}

void LLMUtils::GenerateIndices(std::vector<std::vector<uint32_t> *> targets) {
  uint32_t next_index_begin = 0;
  for (auto target_vec : targets) {
    auto &vec = *target_vec;
    if (!vec.empty()) {
      std::iota(vec.begin(), vec.end(), next_index_begin);
      next_index_begin = vec.back() + 1U;
    }
  }
}
ge::Status LLMUtils::ParsePipelineInputIndices(
    const std::vector<std::map<ge::AscendString, ge::AscendString>> &model_options,
    const std::vector<NnModelIoInfo> &nn_model_io_infos,
    std::vector<std::vector<std::vector<uint32_t>>> &all_pipeline_input_indices) {
  for (size_t i = 0; i < nn_model_io_infos.size(); ++i) {
    const auto &nn_model_io_info = nn_model_io_infos[i];
    auto &pipeline_input_indices = all_pipeline_input_indices[i];
    const auto num_stages = nn_model_io_info.GetPipelineStageNum();
    const auto it = model_options[i].find(LLM_OPTION_PIPELINE_INPUT_INDICES);
    if ((it == model_options[i].cend()) || (it->second.GetLength() == 0U)) {
      pipeline_input_indices.resize(num_stages);
      pipeline_input_indices[0].resize(nn_model_io_info.GetInferenceInputNum());
      std::iota(pipeline_input_indices[0].begin(), pipeline_input_indices[0].end(), 0U);
      GELOGI("%s not set or is empty", LLM_OPTION_PIPELINE_INPUT_INDICES);
      continue;
    }

    const std::string option_val = it->second.GetString();
    const auto items = ge::StringUtils::Split(option_val, ';');
    GE_CHK_BOOL_RET_STATUS(items.size() == num_stages, ge::LLM_PARAM_INVALID,
                           "%s is invalid, items size (%zu) mismatches pipeline stage num (%zu), value = [%s]",
                           LLM_OPTION_PIPELINE_INPUT_INDICES, items.size(), num_stages, option_val.c_str());
    for (const auto &item : items) {
      std::vector<uint32_t> indices;
      if (!item.empty()) {
        const auto index_strings = ge::StringUtils::Split(item, ',');
        for (const auto &index_str : index_strings) {
          uint32_t index = 0;
          GE_CHK_STATUS_RET(ToNumber(index_str, index), "%s is invalid, failed to convert [%s] to number, value = [%s]",
                            LLM_OPTION_PIPELINE_INPUT_INDICES, index_str.c_str(), option_val.c_str());
          GE_CHK_BOOL_RET_STATUS(index < nn_model_io_info.GetInferenceInputNum(), ge::LLM_PARAM_INVALID,
                                 "%s is invalid, index (%u) out of range [0, %u), option value = [%s]",
                                 LLM_OPTION_PIPELINE_INPUT_INDICES, index, nn_model_io_info.GetInferenceInputNum(),
                                 option_val.c_str());
          indices.emplace_back(index);
        }
      }
      GELOGI("Add pipeline stage input indices: %s", ge::ToString(indices).c_str());
      pipeline_input_indices.emplace_back(std::move(indices));
    }
  }
  return ge::SUCCESS;
}
ge::Status LLMUtils::InitPagedAttentionOptions(const std::map<ge::AscendString, ge::AscendString> &options,
                                               PagedAttentionOptions &paged_attention_options) {
  const auto &iter = options.find(LLM_OPTION_ENABLE_PAGED_ATTENTION);
  if (iter != options.cend()) {
    GE_ASSERT_TRUE(((iter->second == kDisableFlag) || (iter->second == kEnableFlag)),
                   "options [%s][%s] is invalid, only support 0 or 1 while .", LLM_OPTION_ENABLE_PAGED_ATTENTION,
                   iter->second.GetString());
    int64_t value = 0;
    GE_ASSERT_SUCCESS(ge::ConvertToInt64(iter->second.GetString(), value), "convert [%s] to int failed.",
                      iter->second.GetString());
    paged_attention_options.enable = (value == 1);
  }
  GELOGI("[InitOptions] enable paged attention is %d.", paged_attention_options.enable);

  if (!paged_attention_options.enable) {
    return ge::SUCCESS;
  }

  const auto parser_func = [options](const ge::AscendString key, uint64_t &value) -> ge::Status {
    const auto it = options.find(key);
    if (it != options.cend()) {
      int64_t tmp = 0;
      GE_ASSERT_SUCCESS(ge::ConvertToInt64(it->second.GetString(), tmp), "convert [%s][%s] to int failed.",
                        key.GetString(), it->second.GetString());
      GE_ASSERT_TRUE(tmp >= 0, "option %s can not be negative", key.GetString());
      value = static_cast<uint64_t>(tmp);
    }
    return ge::SUCCESS;
  };
  GE_ASSERT_SUCCESS(parser_func(LLM_OPTION_PAGED_ATTENTION_BLOCK_SIZE, paged_attention_options.block_size));
  GE_ASSERT_SUCCESS(parser_func(LLM_OPTION_PAGED_ATTENTION_BLOCKS_NUM, paged_attention_options.blocks_num));
  GE_ASSERT_SUCCESS(parser_func(LLM_OPTION_PAGED_ATTENTION_MAX_SEQ_LEN, paged_attention_options.max_seq_len));
  GE_ASSERT_SUCCESS(parser_func(LLM_OPTION_PAGED_ATTENTION_MAX_SEQS_NUM, paged_attention_options.max_seqs_num));
  if (parser_func(LLM_OPTION_PAGED_ATTENTION_MAX_PROMPT_LEN, paged_attention_options.max_prompt_len) != ge::SUCCESS) {
    paged_attention_options.max_prompt_len = paged_attention_options.max_seq_len;
  }
  GELOGI("[InitOptions]paged attention options is:%s", paged_attention_options.ToString().c_str());
  return ge::SUCCESS;
}

ge::Status LLMUtils::UpdateInputTensor(const size_t batch_dim, const int64_t actual_batch_size,
                                       uint8_t *tensor_data, ge::Tensor &tensor) {
  auto tensor_desc = tensor.GetTensorDesc();
  auto shape_vec = tensor_desc.GetShape().GetDims();
  GE_ASSERT_TRUE(shape_vec.size() > batch_dim, "shape vec size[%zu] should be greater than batch_dim[%zu]",
                 shape_vec.size(), batch_dim);
  shape_vec[batch_dim] = actual_batch_size;
  tensor_desc.SetShape(ge::Shape(shape_vec));
  GE_ASSERT_SUCCESS(tensor.SetTensorDesc(tensor_desc));
  const auto &data_size =
      static_cast<size_t>(tensor_desc.GetShape().GetShapeSize() * ge::GetSizeByDataType(tensor_desc.GetDataType()));
  return tensor.SetData(tensor_data, data_size);
}

ge::Status LLMUtils::ParseBatchMode(const std::map<ge::AscendString, ge::AscendString> &options,
                                    bool &is_auto_batching) {
  std::string batch_mode = LLM_BATCH_MODE_AUTO;
  const auto it = options.find(LLM_OPTION_BATCH_MODE);
  if (it != options.cend()) {
    batch_mode = std::string(it->second.GetString());
    GELOGI("Option: %s = %s", LLM_OPTION_BATCH_MODE, batch_mode.c_str());
  }

  if (batch_mode == LLM_BATCH_MODE_MANUAL) {
    is_auto_batching = false;
    GELOGI("enable manual batching");
    return ge::SUCCESS;
  }

  if (batch_mode == LLM_BATCH_MODE_AUTO) {
    GELOGI("enable auto batching");
    is_auto_batching = true;
    return ge::SUCCESS;
  }

  GELOGE(ge::LLM_PARAM_INVALID, "Invalid batch mode: %s", batch_mode.c_str());
  return ge::LLM_PARAM_INVALID;
}


std::string LLMUtils::FormatAbsolutePath(const std::string &path) {
  if (path.empty() || (path.back() == '/')) {
    return path;
  }
  return path + '/';
}

ge::Status LLMUtils::GetFolderPath(const std::string &file_path, std::string &folder_path) {
  // Check if the file exists.
  if (access(file_path.c_str(), F_OK) == 0) {
    size_t found = file_path.find_last_of("/\\");
    if (found != std::string::npos) {
      folder_path = file_path.substr(0, found);
      return ge::SUCCESS;
    } else {
      return ge::FAILED;
    }
  } else {
    GELOGE(ge::FAILED, "File does not exist: %s", file_path.c_str());
    return ge::FAILED;
  }
}

ge::Status LLMUtils::ParseFlag(const std::string &option_name,
                               const std::map<ge::AscendString, ge::AscendString> &options,
                               bool &enabled) {
  enabled = false;
  const auto iter = options.find(option_name.c_str());
  if (iter != options.cend()) {
    const std::string &value = iter->second.GetString();
    GE_ASSERT_TRUE((value == kEnableFlag) || (value == kDisableFlag),
                   "Option %s value (\"%s\") is invalid, should be \"0\" or \"1\"",
                   option_name.c_str(), value.c_str());
    GELOGI("Option %s = %s", option_name.c_str(), iter->second.GetString());
    enabled = (iter->second == kEnableFlag);
    return ge::SUCCESS;
  }
  GELOGI("Option %s not set", option_name.c_str());
  return ge::SUCCESS;
}

ge::Status LLMUtils::ParseEnableBufCfg(const std::map<ge::AscendString, ge::AscendString> &options, bool &enable) {
  enable = false;
  const auto iter = options.find(LLM_OPTION_ENABLE_BUF_CFG);
  if (iter != options.cend()) {
    const std::string &value = iter->second.GetString();
    GE_ASSERT_TRUE((value == kEnableFlag) || (value == kDisableFlag),
                   "Option %s value (\"%s\") is invalid, should be \"0\" or \"1\"",
                   LLM_OPTION_ENABLE_BUF_CFG, value.c_str());
    GELOGI("Option %s = %s", LLM_OPTION_ENABLE_BUF_CFG, iter->second.GetString());
    enable = (iter->second == kEnableFlag);
    return ge::SUCCESS;
  }
  GELOGI("Option %s not set", LLM_OPTION_ENABLE_BUF_CFG);
  return ge::SUCCESS;
}

ge::Status LLMUtils::ParserDeviceId(const std::map<ge::AscendString, ge::AscendString> &options, int32_t &device_id) {
  const auto it = options.find(ge::OPTION_EXEC_DEVICE_ID);
  if (it != options.cend()) {
    GE_CHK_STATUS_RET(LLMUtils::ToNumber(it->second.GetString(), device_id), "%s is invalid, value = %s",
                      ge::OPTION_EXEC_DEVICE_ID, it->second.GetString());
  }
  GELOGI("Option %s is:%d", ge::OPTION_EXEC_DEVICE_ID, device_id);
  return ge::SUCCESS;
}

std::string LLMUtils::DebugString(const CacheKey &cache_key) {
  std::stringstream ss;
  ss << "prompt_cluster_id=" << cache_key.prompt_cluster_id;
  if (cache_key.prompt_cache_id == -1) {
    ss << ", model_id=" << cache_key.model_id;
  } else {
    ss << ", prompt_cache_id=" << cache_key.prompt_cache_id
       << ", prompt_batch_index=" << cache_key.prompt_batch_index;
  }
  return ss.str();
}
std::string LLMUtils::AddModelPpClosure(const FlowGraphManager &flow_graph_manager, const size_t model_id,
                                        const int32_t device_id, const int64_t cluster_id, ge::dflow::FunctionPp &pp) {
  std::string modelpp_depend_key =
      "invoke_prompt_modelpp_device" + std::to_string(device_id) + "_model" + std::to_string(model_id);
  const auto &flow_model_om_path = flow_graph_manager.GetInferenceModelOmPath(model_id)[device_id];
  auto invoke_prompt_modelpp = ge::dflow::ModelPp(modelpp_depend_key.c_str(), flow_model_om_path.c_str());
  const auto &nn_model_io_info = flow_graph_manager.GetNnModelIoInfos()[model_id];
  if (nn_model_io_info.EnableInputFusion()) {
    const std::string &compile_config_file = "./invoke_model_inputs_fusion_" + std::to_string(cluster_id) + "_" +
                                             std::to_string(model_id) + "_" + std::to_string(device_id) + ".json";
    ProcessPointCompileConfig::CreateModelPpCompileConfig(compile_config_file,
                                                          nn_model_io_info.GetInputsDataDtypes().size(),
                                                          nn_model_io_info.GetInputsRefDataDtypes().size());
    invoke_prompt_modelpp.SetCompileConfig(compile_config_file.c_str());
    pp.SetInitParam(("inputs_data_shape_" + std::to_string(model_id)).c_str(), nn_model_io_info.GetInputsDataShape());
    pp.SetInitParam(("inputs_data_type_" + std::to_string(model_id)).c_str(), nn_model_io_info.GetInputsDataDtypes());
  }
  pp.AddInvokedClosure(modelpp_depend_key.c_str(), invoke_prompt_modelpp);
  return modelpp_depend_key;
}

ge::Status LLMUtils::FindContiguousBlockIndexPair(const std::vector<std::pair<int64_t, int64_t>> &block_mapping,
                                                  std::vector<std::vector<std::pair<int64_t, int64_t>>> &result) {
  const auto start = std::chrono::steady_clock::now();
  if (block_mapping.empty()) {
    return ge::SUCCESS;
  }
  std::vector<std::pair<int64_t, int64_t>> current_group;
  auto iter = block_mapping.begin();
  current_group.push_back(*iter);
  int64_t prev_key = iter->first;
  int64_t prev_value = iter->second;
  ++iter;

  while (iter != block_mapping.end()) {
    if ((iter->first == prev_key + 1) && (iter->second == prev_value + 1)) {
      current_group.push_back(*iter);
    } else {
      GE_CHK_STATUS_RET(CheckBlocksContinuous(current_group), "check blocks continuous failed");
      result.push_back(current_group);
      current_group.clear();
      current_group.push_back(*iter);
    }
    prev_key = iter->first;
    prev_value = iter->second;
    ++iter;
  }
  if (!current_group.empty()) {
    GE_CHK_STATUS_RET(CheckBlocksContinuous(current_group), "check blocks continuous failed");
    result.push_back(current_group);
  }
  const auto end = std::chrono::steady_clock::now();
  GELOGI("[LlmPerf] find contiguous block index pair cost time:%zu us",
         std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
  return ge::SUCCESS;
}

ge::Status LLMUtils::FindContiguousBlockIndexPair(const std::vector<uint64_t> &src_blocks,
                                                  const std::vector<uint64_t> &dst_blocks,
                                                  std::vector<std::vector<std::pair<int64_t, int64_t>>> &result) {
  GE_CHK_BOOL_RET_STATUS(src_blocks.size() == dst_blocks.size(), ge::LLM_PARAM_INVALID,
                         "src_block num:%zu not match dst_block num:%zu", src_blocks.size(), dst_blocks.size());
  std::vector<std::pair<int64_t, int64_t>> block_mapping;
  for (size_t i = 0UL; i < src_blocks.size(); ++i) {
    block_mapping.emplace_back(std::make_pair(src_blocks[i], dst_blocks[i]));
  }
  GE_CHK_STATUS_RET(LLMUtils::FindContiguousBlockIndexPair(block_mapping, result));
  return ge::SUCCESS;
}

ge::Status LLMUtils::IpToInt(const std::string &ip, uint32_t &ip_int) {
  const std::string
      kIpPatternStr = R"(^(?:(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)$)";
  constexpr uint32_t kNumBits = 8U;
  std::regex ip_pattern(kIpPatternStr);
  GE_CHK_BOOL_RET_STATUS(std::regex_match(ip, ip_pattern), ge::LLM_PARAM_INVALID,
                         "%s is not a valid ip address", ip.c_str());
  const auto items = ge::StringUtils::Split(ip, '.');
  ip_int = 0;
  uint32_t shift = 0;
  for (const auto &item : items) {
    ip_int = ip_int | static_cast<uint8_t>(std::stoi(item)) << shift;
    shift += kNumBits;
  }
  return ge::SUCCESS;
}

ge::Status LLMUtils::IntToIp(uint32_t ip_int, std::string &ip_str) {
  constexpr uint32_t kNumBits = 8U;
  constexpr uint32_t kNumBytes = 4U;
  constexpr uint32_t kByteMask = 0xFFU;
  ip_str.clear();
  for (uint32_t i = 0; i < kNumBytes; ++i) {
    uint8_t byte = (ip_int >> (i * kNumBits)) & kByteMask;
    ip_str += std::to_string(byte);
    if (i < kNumBytes - 1) {
      ip_str += ".";
    }
  }
  return ge::SUCCESS;
}

ge::Status LLMUtils::ParseDeviceId(const std::map<ge::AscendString, ge::AscendString> &options,
                                   std::vector<int32_t> &device_ids, const char *option) {
  const auto it = options.find(option);
  if (it == options.end()) {
    GELOGW("%s is not set, default value is 0.", option);
    return ge::SUCCESS;
  }
  GE_CHK_BOOL_RET_STATUS(it->second.GetLength() > 0UL, ge::LLM_PARAM_INVALID, "option %s can not be empty.", option);
  const auto items = ge::StringUtils::Split(it->second.GetString(), ';');
  GE_CHK_BOOL_RET_STATUS(!items.empty(), ge::LLM_PARAM_INVALID, "option %s can not be empty.", option);
  for (const auto &item : items) {
    int32_t device_id = -1;
    GE_CHK_STATUS_RET(llm::LLMUtils::ToNumber(item, device_id),
                      "%s:%s is invalid, it should be composed of numbers, separated by semicolons.", option,
                      it->second.GetString());
    GE_CHK_BOOL_RET_STATUS(device_id >= 0, ge::LLM_PARAM_INVALID, "Invalid device_id: %s", it->second.GetString());
    GELOGI("Parse device success, device_id = %d", device_id);
    device_ids.emplace_back(device_id);
  }
  return ge::SUCCESS;
}

ge::Status LLMUtils::GenerateClusterInfo(uint64_t cluster_id,
                                         bool need_listen_ip,
                                         size_t device_num,
                                         std::map<ge::AscendString, ge::AscendString> &options) {
  std::stringstream ss;
  ss << "{\"cluster_id\": " << cluster_id << ", \"logic_device_id\": [";
  for (size_t i = 0; i < device_num; ++i) {
    ss << "\"0:0:" << i <<":0\"";
    if (i != (device_num - 1U)) {
      ss << ", ";
    }
  }
  ss << "]";
  if (need_listen_ip) {
    auto it = options.find(llm_datadist::OPTION_LISTEN_IP_INFO);
    GE_CHK_BOOL_RET_STATUS(it != options.cend(), ge::LLM_PARAM_INVALID, "option llm.ListenIpInfo not set");
    GELOGI("Option %s = %s", llm_datadist::OPTION_LISTEN_IP_INFO, it->second.GetString());
    const auto ip_infos = ge::StringUtils::Split(it->second.GetString(), ';');
    GE_CHK_BOOL_RET_STATUS(ip_infos.size() == device_num, ge::LLM_PARAM_INVALID,
                           "ip info num:%zu in llm.ListenIpInfo is not equal to device num:%zu", ip_infos.size(),
                           device_num);
    ss << ", \"listen_ip_info\": [";
    for (size_t i = 0; i < ip_infos.size(); ++i) {
      const auto &ip_info = ip_infos[i];
      uint32_t ip = 0;
      uint32_t port = 0;
      GE_CHK_STATUS_RET(ParseListenIpInfo(ip_info, ip, port), "Failed to parse listen ip info");
      ss << "{\"ip\": " << ip << ", \"port\": " << port << "}";
      if (i != (device_num - 1)) {
        ss << ", ";
      }
    }
    ss << "]";
  }
  ss << "}";
  const auto &cluster_config = ss.str();
  options[LLM_OPTION_CLUSTER_INFO] = cluster_config.c_str();
  GELOGI("cluster config generated: %s", cluster_config.c_str());
  return ge::SUCCESS;
}

ge::Status LLMUtils::ParseListenIpInfo(const map<ge::AscendString, ge::AscendString> &options,
                                       uint32_t &ip_int,
                                       uint32_t &port) {
  auto it = options.find(llm_datadist::OPTION_LISTEN_IP_INFO);
  GE_CHK_BOOL_RET_STATUS(it != options.cend(), ge::LLM_PARAM_INVALID, "option llm.ListenIpInfo not set");
  GELOGI("Option %s = %s", llm_datadist::OPTION_LISTEN_IP_INFO, it->second.GetString());
  std::string option_str(it->second.GetString());
  GE_CHK_STATUS_RET(ParseListenIpInfo(option_str, ip_int, port));
  return ge::SUCCESS;
}

ge::Status LLMUtils::ParseListenIpInfo(const std::string &option, uint32_t &ip_int, uint32_t &port) {
  constexpr size_t kValidItemNum = 2U;
  const auto ip_and_port = ge::StringUtils::Split(option, ':');
  GE_CHK_BOOL_RET_STATUS(ip_and_port.size() == kValidItemNum, ge::LLM_PARAM_INVALID,
                         "llm.ListenIpInfo is invalid: %s, expect ${ip}:${port}", option.c_str());
  GE_CHK_STATUS_RET(IpToInt(ip_and_port.front(), ip_int), "IP is invalid: %s, option_val = %s", ip_and_port[0].c_str(),
                    option.c_str());
  int64_t port_val = -1;
  GE_CHK_STATUS_RET(ToNumber(ip_and_port.back(), port_val), "port is invalid: %s, option_val = %s",
                    ip_and_port[1].c_str(), option.c_str());
  GE_CHK_BOOL_RET_STATUS((port_val >= 0) && (port_val <= UINT32_MAX), ge::LLM_PARAM_INVALID,
                         "port is invalid: %s, option_val = %s", ip_and_port[1].c_str(), option.c_str());
  port = static_cast<uint32_t>(port_val);
  return ge::SUCCESS;
}

std::string LLMUtils::GenerateNumaConfig(std::vector<int32_t> &device_ids) {
  std::stringstream ss;
  for (size_t i = 0; i < device_ids.size(); ++i) {
    const auto &device_id = device_ids[i];
    ss << "{\"item_id\":" << device_id << ", \"device_id\":" << device_id << R"(, "ipaddr": "192.168.0.1"})";
    if (i != (device_ids.size() - 1)) {
      ss << ", ";
    }
  }
  const auto numa_config_template = R"(
{
  "cluster": [
    {
      "cluster_nodes": [
        {
          "node_id": 0,
          "node_type": "FakeNodeType",
          "ipaddr": "127.0.0.1",
          "port": -1,
          "is_local": true,
          "data_panel": {
            "avail_ports": "65000~65535"
          },
          "item_list": [
            ITEM_LISTS
          ]
        }
      ]
    }
  ],
  "node_def": [
    {
      "node_type": "FakeNodeType",
      "resource_type": "Aarch",
      "support_links": "[HCCS,PCIE,ROCE]",
      "item_type": "FakeItemType"
    }
  ],
  "item_def": [
    {
      "item_type": "FakeItemType",
      "resource_type": "Ascend",
      "memory": "[DDR:64GB]",
      "aic_type": "[FakeAicType]"
    }
  ]
}
)";

  return ge::StringUtils::ReplaceAll(numa_config_template, "ITEM_LISTS", ss.str());
}

TemporaryRtContext::TemporaryRtContext(rtContext_t context) {
  if (context != nullptr) {
    (void) rtCtxGetCurrent(&prev_context_);
    GE_CHK_RT(rtCtxSetCurrent(context));
  }
}

TemporaryRtContext::~TemporaryRtContext() {
  if (prev_context_ != nullptr) {
    GE_CHK_STATUS(rtCtxSetCurrent(prev_context_));
  }
}
}  // namespace llm
