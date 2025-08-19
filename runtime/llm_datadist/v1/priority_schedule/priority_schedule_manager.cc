/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "priority_schedule_manager.h"
#include <sstream>
#include "base/common/fp16_t.h"
#include "base/common/thread_pool.h"
#include "common/ge_common/util.h"
#include "common/checker.h"
#include "common/llm_ge_api.h"
#include "common/llm_notification.h"
#include "external/utils/extern_math_util.h"
#include "ge/ge_api.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/type_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/tensor_adapter.h"
#include "acl/acl.h"
#include "base/common/compile_profiling/ge_call_wrapper.h"

namespace llm {
namespace {
constexpr size_t kGraphSize = 2UL;
constexpr uint32_t kPromptGraphId = 0U;
constexpr uint32_t kDecoderGraphId = 1U;
constexpr size_t kInterleavedStepSize = 2UL;
constexpr size_t kDefaultPromptSize = 1UL;
constexpr size_t kDefaultDecodrSize = 16UL;
constexpr size_t kThreadNumBase = 4UL;
constexpr int32_t kWaitTime = 5;
constexpr uint32_t kRequestFirstDim = 1U;
constexpr size_t kMemAlignment = 64U;
constexpr int32_t kInputWaitTimeCnt = 1000;

template <typename T>
static ge::Status GenTensorData(size_t data_size, const T &data_value, ge::Tensor &tensor) {
  std::vector<T> data_vec(data_size / sizeof(T), data_value);
  return tensor.SetData(reinterpret_cast<uint8_t *>(data_vec.data()), data_size);
}

void PrintOptions(const std::map<ge::AscendString, ge::AscendString> &options) {
  if (!IsLogEnable(GE_MODULE_NAME, DLOG_DEBUG)) {
    return;
  }
  for (const auto &iter : options) {
    GELOGD("[PriorityScheduleManager] option key:%s, value:%s", iter.first.GetString(), iter.second.GetString());
  }
}

void SeparateOutputTensorDesc(const std::vector<ge::Tensor> &outputs,
                              std::vector<std::pair<ge::GeTensorDesc, size_t>> &output_tensor_desc_to_size) {
  output_tensor_desc_to_size.resize(outputs.size());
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
    int64_t request_output_size = 0;
    const ge::GeTensorDesc ge_tensor_desc(ge::TensorAdapter::TensorDesc2GeTensorDesc(tensor_desc));
    ge::TensorUtils::GetTensorSizeInBytes(ge_tensor_desc, request_output_size);

    output_tensor_desc_to_size[i] = {ge_tensor_desc, request_output_size};
  }
}

std::vector<ge::Tensor> SeparateOutput(
    const std::vector<ge::Tensor> &outputs,
    const std::vector<std::pair<ge::GeTensorDesc, size_t>> &output_tensor_desc_to_size, const uint64_t batch_index) {
  GE_ASSERT_TRUE(outputs.size() == output_tensor_desc_to_size.size(),
                 "the size should be equal, while output size:%zu, output tensor desc size:%zu", outputs.size(),
                 output_tensor_desc_to_size.size());
  std::vector<ge::Tensor> request_output;
  request_output.resize(outputs.size());
  for (size_t i = 0U; i < outputs.size(); ++i) {
    uint8_t *output_data = const_cast<uint8_t *>(outputs[i].GetData());
    ge::GeTensor ge_tensor(output_tensor_desc_to_size[i].first);
    const auto &out = outputs[i];
    int64_t request_output_size = output_tensor_desc_to_size[i].second;
    ge_tensor.SetData(output_data + (batch_index * request_output_size), static_cast<size_t>(request_output_size),
                      [out](uint8_t *) { return; });
    request_output[i] = std::move(ge::TensorAdapter::AsTensor(ge_tensor));
  }
  GELOGI("SeparateRequestOutput success, size:%zu", request_output.size());
  return request_output;
}

ge::Status UpdateDecoderInputTensor(const size_t batch_dim, const int64_t actual_batch_size, uint8_t *tensor_data,
                                    ge::Tensor &tensor) {
  auto tensor_desc = tensor.GetTensorDesc();
  if (actual_batch_size != -1) {
    auto shape_vec = tensor_desc.GetShape().GetDims();
    GE_ASSERT_TRUE(shape_vec.size() > batch_dim, "shape vec size[%zu] should be greater than batch_dim[%zu]",
                   shape_vec.size(), batch_dim);
    shape_vec[batch_dim] = actual_batch_size;
    tensor_desc.SetShape(ge::Shape(shape_vec));
    GE_ASSERT_SUCCESS(tensor.SetTensorDesc(tensor_desc));
  }
  const auto &data_size =
      static_cast<size_t>(tensor_desc.GetShape().GetShapeSize() * ge::GetSizeByDataType(tensor_desc.GetDataType()));
  return tensor.SetData(tensor_data, data_size, [](uint8_t *) {return; });
}

ge::Status UpdateDecoderUserInput(const std::vector<ge::Tensor> &user_inputs, std::vector<ge::Tensor> &dst) {
  GE_ASSERT_TRUE(dst.size() >= user_inputs.size(), "decoder inputs size:%zu, batch inputs size:%zu", dst.size(),
                 user_inputs.size());
  for (size_t i = 0UL; i < user_inputs.size(); ++i) {
    dst[i] = user_inputs[i];
  }
  return ge::SUCCESS;
}

static void PrintTensorDescInfo(const std::vector<ge::Tensor> tensors, const std::string &suffix) {
  if (!IsLogEnable(GE_MODULE_NAME, DLOG_INFO)) {
    return;
  }
  std::stringstream ss;
  for (size_t i = 0UL; i < tensors.size(); ++i) {
    ss << "{tensor_desc[" << i << "]=";
    ss << "size:" << tensors[i].GetSize() << ", shape:[";
    ss << ge::ToString(tensors[i].GetTensorDesc().GetShape().GetDims());
    ss << "], dtype:" << tensors[i].GetTensorDesc().GetDataType()
       << ", place:" << tensors[i].GetTensorDesc().GetPlacement() << "} ; ";
  }
  GELOGI("[%s] tensor_desc info is: %s", suffix.c_str(), ss.str().c_str());
  return;
}
}  // namespace

PriorityScheduleManager::PriorityScheduleManager() {
  prompt_m_ = kDefaultPromptSize;
  decoder_n_ = kDefaultDecodrSize;
}

ge::Status PriorityScheduleManager::Initialize(const std::map<ge::AscendString, ge::AscendString> &options) {
  PrintOptions(options);
  GE_ASSERT_SUCCESS(InitOptions(options));
  GE_ASSERT_SUCCESS(InitGraphs(options));

  InitThread();
  GELOGI("[PriorityScheduleManager][Initialize] success to initialize.");
  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::CheckOptions() const {
  const auto &prompt_input_shapes = input_shapes_[static_cast<size_t>(RoleType::PROMPT)];
  const auto &prompt_input_dtypes = input_dtypes_[static_cast<size_t>(RoleType::PROMPT)];
  const auto &decoder_input_shapes = input_shapes_[static_cast<size_t>(RoleType::DECODER)];
  const auto &decoder_input_dtypes = input_dtypes_[static_cast<size_t>(RoleType::DECODER)];
  GE_ASSERT_TRUE(((decoder_input_shapes.size() == inputs_batch_dim_index_.size()) &&
                  (decoder_input_shapes.size() == batch_input_tensors_.size()) &&
                  (prompt_input_dtypes.size() == prompt_input_shapes.size()) &&
                  (decoder_input_dtypes.size() == decoder_input_shapes.size())),
                 "input size check invalid, inputs_batch_dim_index_:%zu, batch_input_tensors_:%zu, "
                 "prompt_input_shapes:%zu, prompt_input_dtypes:%zu, decoder_input_shapes:%zu, decoder_input_dtypes:%zu",
                 inputs_batch_dim_index_.size(), batch_input_tensors_.size(), prompt_input_shapes.size(),
                 prompt_input_dtypes.size(), decoder_input_shapes.size(), decoder_input_dtypes.size());

  if (!paged_attention_options_.enable) {
    return ge::SUCCESS;
  }
  if (IsDynamicBatch()) {
    GE_ASSERT_TRUE(paged_attention_options_.max_seqs_num != 0UL, "option[%s] should be set an non zero value",
                   LLM_OPTION_PAGED_ATTENTION_MAX_SEQS_NUM);
  }
  GE_ASSERT_TRUE(paged_attention_options_.max_prompt_len != 0UL, "option[%s] should be set an non zero value",
                 LLM_OPTION_PAGED_ATTENTION_MAX_PROMPT_LEN);
  GE_ASSERT_TRUE(paged_attention_options_.max_seq_len != 0UL, "option[%s] should be set an non zero value",
                 LLM_OPTION_PAGED_ATTENTION_MAX_SEQ_LEN);

  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::InitOptions(const std::map<ge::AscendString, ge::AscendString> &options) {
  GE_ASSERT_SUCCESS(InitShapesAndDtypes(options));
  GE_ASSERT_SUCCESS(InitBatch(options));
  GE_ASSERT_SUCCESS(InitPromptAndDecoderInterleavedStep(options));
  GE_ASSERT_SUCCESS(LLMUtils::ParserWaitTimeInfo(options, wait_time_info_));
  GE_ASSERT_SUCCESS(LLMUtils::InitPagedAttentionOptions(options, paged_attention_options_));

  if (paged_attention_options_.enable) {
    GE_ASSERT_TRUE(paged_attention_options_.block_size != 0, "option[%s] should not be set 0",
                   LLM_OPTION_PAGED_ATTENTION_BLOCK_SIZE);
    GE_ASSERT_TRUE(paged_attention_options_.blocks_num != 0, "option[%s] should not be set 0",
                   LLM_OPTION_PAGED_ATTENTION_BLOCKS_NUM);
    max_block_num_per_seq_ =
        static_cast<int64_t>(std::ceil(static_cast<float64_t>(paged_attention_options_.max_seq_len) /
                                       static_cast<float64_t>(paged_attention_options_.block_size)));
    block_space_manager_.Init(paged_attention_options_.max_prompt_len, paged_attention_options_.max_seq_len,
                              paged_attention_options_.blocks_num, paged_attention_options_.block_size);
  }
  const auto cache_batch_size =
      IsDynamicBatch() ? static_cast<int64_t>(paged_attention_options_.max_seqs_num) : batch_size_;
  cache_info_.Init(static_cast<size_t>(cache_batch_size));
  GELOGI("cache_batch_size is :%zu, batch_size is:%ld", cache_batch_size, batch_size_);

  GE_ASSERT_SUCCESS(InitBatchInputTensors());
  GE_ASSERT_SUCCESS(CheckOptions());
  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::InitGraphs(const std::map<ge::AscendString, ge::AscendString> &options) {
  const auto &om_cache_iter = options.find(LLM_OPTION_OM_CACHE_PATH);
  if (om_cache_iter != options.cend()) {
    const auto &om_list = ge::StringUtils::Split(om_cache_iter->second.GetString(), ';');
    GE_ASSERT_TRUE(om_list.size() == kGraphSize,
                   "options LLM_OPTION_OM_CACHE_PATH must contain prompt & decoder om path.");
    GELOGI("prompt graph path is %s, decode graph path is %s.", om_list[static_cast<size_t>(kPromptGraphId)].c_str(),
           om_list[static_cast<size_t>(kDecoderGraphId)].c_str());
    for (size_t i = 0UL; i < om_list.size(); ++i) {
      GE_ASSERT_SUCCESS(GeApi().GetInstance().LoadGraph(static_cast<uint32_t>(i), options, om_list[i]));
    }
    GE_ASSERT_SUCCESS(LLMUtils::InitInputNodeDeployment(options, input_node_deployment_));
    front_end_sharding_ = true;
    return ge::SUCCESS;
  }

  const auto &cache_iter = options.find(LLM_OPTION_GRAPH_PATH);
  GE_ASSERT_TRUE(cache_iter != options.cend(), "options of llm engine initialize must contain %s.",
                 LLM_OPTION_GRAPH_PATH);
  const auto &graph_list = ge::StringUtils::Split(cache_iter->second.GetString(), ';');
  GE_ASSERT_TRUE(graph_list.size() == kGraphSize, "options LLM_OPTION_GRAPH_PATH must contain prompt & decoder graph.");
  GELOGI("prompt graph path is %s, decode graph path is %s.", graph_list[static_cast<size_t>(kPromptGraphId)].c_str(),
         graph_list[static_cast<size_t>(kDecoderGraphId)].c_str());

  std::vector<std::string> graph_keys;
  const auto &graph_iter = options.find(LLM_OPTION_GRAPH_KEYS);
  if (graph_iter != options.cend()) {
    graph_keys = ge::StringUtils::Split(graph_iter->second.GetString(), ';');
    GE_ASSERT_TRUE(graph_keys.size() == kGraphSize,
                   "options LLM_OPTION_GRAPH_KEYS must contain init &prompt & decoder garph.");
    std::for_each(graph_keys.begin(), graph_keys.end(),
                  [](std::string &graph_key) -> void { ge::StringUtils::Trim(graph_key); });
    GELOGI("prompt graph_key is %s, decode graph_key is %s.", graph_keys[static_cast<size_t>(kPromptGraphId)].c_str(),
           graph_keys[static_cast<size_t>(kDecoderGraphId)].c_str());
  }

  for (size_t i = 0UL; i < graph_list.size(); ++i) {
    ge::Graph graph;
    std::map<ge::AscendString, ge::AscendString> graph_options = options;
    GE_ASSERT_SUCCESS(graph.LoadFromFile(graph_list[i].c_str()));
    if (!graph_keys.empty()) {
      graph_options[ge::OPTION_GRAPH_KEY] = graph_keys[i].c_str();
    }
    GE_ASSERT_SUCCESS(GeApi().GetInstance().AddGraph(static_cast<uint32_t>(i), graph, graph_options));
  }
  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::InitBatch(const std::map<ge::AscendString, ge::AscendString> &options) {
  const auto &decoder_input_shape = input_shapes_[static_cast<size_t>(RoleType::DECODER)];
  GE_ASSERT_SUCCESS(LLMUtils::InitBatchDimIndex(options, decoder_input_shape, inputs_batch_dim_index_));
  GE_ASSERT_SUCCESS(LLMUtils::InitBatchSize(decoder_input_shape, inputs_batch_dim_index_, batch_size_));
  GE_ASSERT_SUCCESS(LLMUtils::InitBatchInputsPadding(options, decoder_input_shape, inputs_batch_padding_));

  if (inputs_batch_dim_index_.empty()) {
    inputs_batch_dim_index_.resize(decoder_input_shape.size(), 0UL);
  }
  GE_ASSERT_TRUE(inputs_batch_padding_.size() == decoder_input_shape.size(),
                 "The option:%s is invalid. The number of parsed option is incorrect, please check.size:%zu"
                 " is not equal to inputs shape size:%zu.",
                 LLM_OPTION_INPUTS_BATCH_PADDING, inputs_batch_padding_.size(), decoder_input_shape.size());

  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::InitShapesAndDtypes(const std::map<ge::AscendString, ge::AscendString> &options) {
  // Parsing input_shapes and dtypes of the neural network.
  std::vector<std::vector<std::vector<int64_t>>> input_shapes;
  std::vector<std::vector<ge::DataType>> input_dtypes;
  GE_ASSERT_SUCCESS(LLMUtils::InitMultiInputShapeAndDtype(options, LLM_OPTION_MODEL_INPUTS_SHAPES,
                                                          LLM_OPTION_MODEL_INPUTS_DTYPES, input_shapes, input_dtypes),
                    "do not get the %s or %s option", LLM_OPTION_MODEL_INPUTS_SHAPES, LLM_OPTION_MODEL_INPUTS_DTYPES);
  GE_ASSERT_TRUE(input_shapes.size() == static_cast<size_t>(RoleType::ROLE_TYPE_END));
  GE_ASSERT_TRUE(input_dtypes.size() == static_cast<size_t>(RoleType::ROLE_TYPE_END));
  input_shapes_[static_cast<size_t>(RoleType::PROMPT)] = input_shapes[static_cast<size_t>(RoleType::PROMPT)];
  input_shapes_[static_cast<size_t>(RoleType::DECODER)] = input_shapes[static_cast<size_t>(RoleType::DECODER)];
  input_dtypes_[static_cast<size_t>(RoleType::PROMPT)] = input_dtypes[static_cast<size_t>(RoleType::PROMPT)];
  input_dtypes_[static_cast<size_t>(RoleType::DECODER)] = input_dtypes[static_cast<size_t>(RoleType::DECODER)];

  std::vector<std::vector<std::vector<int64_t>>> kv_shapes;
  std::vector<std::vector<ge::DataType>> kv_dtypes;
  GE_ASSERT_SUCCESS(LLMUtils::InitMultiInputShapeAndDtype(options, LLM_OPTION_MODEL_KV_CACHE_SHAPES,
                                                          LLM_OPTION_MODEL_KV_CACHE_DTYPES, kv_shapes, kv_dtypes),
                    "do not get the %s or %s option", LLM_OPTION_MODEL_KV_CACHE_SHAPES,
                    LLM_OPTION_MODEL_KV_CACHE_DTYPES);
  GE_ASSERT_TRUE(kv_shapes.size() == 1UL);
  GE_ASSERT_TRUE(kv_dtypes.size() == 1UL);
  kv_shapes_ = kv_shapes[0UL];
  kv_dtypes_ = kv_dtypes[0UL];
  return ge::SUCCESS;
}

// 只有position_ids输入需要设置padding，其他默认设置为0
ge::Status PriorityScheduleManager::InitBatchInputTensors() {
  GE_ASSERT_TRUE(input_shapes_[static_cast<size_t>(RoleType::DECODER)].size() == inputs_batch_dim_index_.size());
  for (size_t i = 0UL; i < input_shapes_[static_cast<size_t>(RoleType::DECODER)].size(); ++i) {
    const auto &data_type = input_dtypes_[static_cast<size_t>(RoleType::DECODER)][i];
    auto input_vec = input_shapes_[static_cast<size_t>(RoleType::DECODER)][i];
    if (IsDynamicBatch()) {
      input_vec[inputs_batch_dim_index_[i]] = cache_info_.GetBatchSize();
    }
    ge::TensorDesc tensor_desc(ge::Shape(input_vec), ge::FORMAT_ND, data_type);

    const auto &data_size =
        static_cast<size_t>(tensor_desc.GetShape().GetShapeSize() * ge::GetSizeByDataType(data_type));
    ge::Tensor tensor(tensor_desc);
    ge::Status ret = ge::SUCCESS;
    switch (data_type) {
      case ge::DT_FLOAT16:
        ret = GenTensorData<ge::fp16_t>(data_size, inputs_batch_padding_[i], tensor);
        break;
      case ge::DT_FLOAT:
        ret = GenTensorData<float>(data_size, inputs_batch_padding_[i], tensor);
        break;
      case ge::DT_DOUBLE:
        ret = GenTensorData<double>(data_size, inputs_batch_padding_[i], tensor);
        break;
      case ge::DT_INT8:
        ret = GenTensorData<int8_t>(data_size, inputs_batch_padding_[i], tensor);
        break;
      case ge::DT_INT16:
        ret = GenTensorData<int16_t>(data_size, inputs_batch_padding_[i], tensor);
        break;
      case ge::DT_INT32:
        ret = GenTensorData<int32_t>(data_size, inputs_batch_padding_[i], tensor);
        break;
      case ge::DT_INT64:
        ret = GenTensorData<int64_t>(data_size, inputs_batch_padding_[i], tensor);
        break;
      case ge::DT_UINT8:
        ret = GenTensorData<uint8_t>(data_size, inputs_batch_padding_[i], tensor);
        break;
      case ge::DT_UINT16:
        ret = GenTensorData<uint16_t>(data_size, inputs_batch_padding_[i], tensor);
        break;
      case ge::DT_UINT32:
        ret = GenTensorData<uint32_t>(data_size, inputs_batch_padding_[i], tensor);
        break;
      case ge::DT_UINT64:
        ret = GenTensorData<uint64_t>(data_size, inputs_batch_padding_[i], tensor);
        break;
      default:
        vector<uint8_t> zero_data(data_size, 0U);
        ret = tensor.SetData(zero_data.data(), data_size);
        GELOGW("Not support this Data type:%s, and will set zero",
               ge::TypeUtils::DataTypeToSerialString(data_type).c_str());
        break;
    }
    GE_ASSERT_SUCCESS(ret, "Gen tensor data failed.");
    GELOGD("[InitOption]model inputs tensor[%zu] value:%zu.", i, inputs_batch_padding_[i]);
    batch_input_tensors_.emplace_back(tensor);
    decoder_user_inputs_.emplace_back(
        ge::TensorDesc(ge::Shape(input_shapes_[static_cast<size_t>(RoleType::DECODER)][i]), ge::FORMAT_ND, data_type));
  }
  return ge::SUCCESS;
}

void PriorityScheduleManager::InitThread() {
  thread_run_flag_.store(true);
  priority_schedule_thread_ = std::thread(&PriorityScheduleManager::LlmPriorityScheduleInputThread, this);
}

void PriorityScheduleManager::ExecutePrompt(const size_t prompt_index) {
  // 首次执行prompt时，有槽位 & 有数据时，把所有prompt执行完，目的是尽可能多的占满槽位
  do {
    RunArgs run_args;
    {
      std::lock_guard<std::mutex> lock(prompt_request_mtx_);
      if (!role_type_to_thread_args_q_[static_cast<size_t>(RoleType::PROMPT)].Pop(run_args,
                                                                                   prompt_request_to_states_)) {
        GELOGD("[PriorityScheduleInputThread][RunPrompt]prompt[%zu] can not pop from queue and will continue",
               prompt_index);
        break;
      }
      prompt_request_to_states_.emplace(run_args.req, RunState::TODO);
    }

    const auto ret = DoExecutePrompt(run_args, prompt_index);
    if (ret != ge::SUCCESS) {
      GELOGE(ret, "[PriorityScheduleInputThread][RunPrompt]execute prompt failed, prompt index:%zu, req_id:%ld",
             prompt_index, run_args.req.GetReqId());
      ReturnPriorityScheduleError(run_args, ret, "execute prompt failed");
      return;
    }
  } while (!is_prompt_already_warmup_ && cache_info_.IsIdle() &&
           !role_type_to_thread_args_q_[static_cast<size_t>(RoleType::PROMPT)].Empty());
  is_prompt_already_warmup_ = true;
}

ge::Status PriorityScheduleManager::ConstructPromptInputs(const RunArgs &run_args, const int64_t &batch_index) {
  GE_ASSERT_TRUE(!prompt_non_user_inputs_.empty(), "prompt_non_user_inputs_ is not be initialized.");
  if (paged_attention_options_.enable) {
    const auto ret = block_space_manager_.Allocate(run_args.req);
    if (ret != ge::SUCCESS) {
      GELOGE(ret, "allocate block failed, ret = %u", ret);
      return ret;
    }
    prompt_non_user_inputs_[0UL].SetData(
        const_cast<uint8_t *>(reinterpret_cast<const uint8_t *>(block_space_manager_.GetSlots(run_args.req).data())),
        block_space_manager_.GetSlots(run_args.req).size() * kSlotsCoordSize * sizeof(int64_t),
        [](uint8_t *) { return; });
    GELOGD("Prompt slot size:%zu", block_space_manager_.GetSlots(run_args.req).size());
  } else {
    GE_ASSERT_TRUE(batch_index_data_.size() == 2UL);
    batch_index_data_[0UL] = batch_index;
    if (prompt_non_user_inputs_[0UL].GetSize() == 0) {
      prompt_non_user_inputs_[0UL].SetData(reinterpret_cast<uint8_t *>(batch_index_data_.data()),
                                           batch_index_data_.size() * sizeof(int64_t), [](uint8_t *) { return; });
    }
  }

  if (prompt_device_to_inputs_.empty()) {
    for (const auto &iter : device_id_to_refdata_tensors_) {
      auto &inputs = prompt_device_to_inputs_[iter.first];
      (void)inputs.insert(inputs.cend(), run_args.input_tensor.cbegin(), run_args.input_tensor.cend());
      (void)inputs.insert(inputs.cend(), prompt_non_user_inputs_.cbegin(), prompt_non_user_inputs_.cend());
      (void)inputs.insert(inputs.cend(), iter.second.cbegin(), iter.second.cend());
    }
  } else {
    for (auto &inputs : prompt_device_to_inputs_) {
      GE_ASSERT_TRUE(inputs.second.size() >= (run_args.input_tensor.size() + prompt_non_user_inputs_.size()),
                     "decoder inputs size:%zu, batch inputs size:%zu", inputs.second.size(),
                     run_args.input_tensor.size());
      size_t i = 0UL;
      for (; i < run_args.input_tensor.size(); ++i) {
        inputs.second[i] = run_args.input_tensor[i];
      }
      for (size_t j = 0; j < prompt_non_user_inputs_.size(); ++j) {
        inputs.second[i++] = prompt_non_user_inputs_[j];
      }
    }
  }
  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::DoExecutePrompt(const RunArgs &run_args, const size_t prompt_index) {
  const auto start = std::chrono::steady_clock::now();
  const auto &req_id = run_args.req.GetReqId();
  auto insert_ret = cache_info_.Insert(run_args);
  GE_ASSERT_TRUE(insert_ret.first, "Insert req id:%lu to cache failed", req_id);
  const auto &batch_index = static_cast<int64_t>(insert_ret.second);
  auto ret = ConstructPromptInputs(run_args, batch_index);
  if (ret != ge::SUCCESS) {
    GELOGE(ret, "Construct inputs for graph id:%lu with req_id:%lu failed", kPromptGraphId, req_id);
    return ret;
  }
  const auto pre_end = std::chrono::steady_clock::now();
  std::map<int32_t, std::vector<ge::Tensor>> device_to_outputs;
  PrintTensorDescInfo(prompt_device_to_inputs_[0UL], "PromptRun");
  GE_ASSERT_SUCCESS(
      GeApi().GetInstance().RunGraphDistribute(kPromptGraphId, prompt_device_to_inputs_, device_to_outputs),
      "Run graph id:%lu with req_id:%lu failed", kPromptGraphId, req_id);
  const auto run_end = std::chrono::steady_clock::now();

  const auto &output = device_to_outputs.find(-1);
  if ((output != device_to_outputs.cend()) && !output->second.empty()) {
    run_args.callback(ge::SUCCESS, output->second);
  }
  const auto end = std::chrono::steady_clock::now();
  GELOGI(
      "[LlmPerf]success to run prompt index:%zu [req_id,batch_index]:[%lu,%ld], cost time:%zu [%zu:%zu:%zu] us, "
      "BlockTable[%s]",
      prompt_index, req_id, batch_index, std::chrono::duration_cast<std::chrono::microseconds>(end - start).count(),
      std::chrono::duration_cast<std::chrono::microseconds>(pre_end - start).count(),
      std::chrono::duration_cast<std::chrono::microseconds>(run_end - pre_end).count(),
      std::chrono::duration_cast<std::chrono::microseconds>(end - run_end).count(),
      block_space_manager_.GetBlockTableInfo(run_args.req).c_str());
  return ge::SUCCESS;
}

bool PriorityScheduleManager::PopFreedReq(const LLMReq &req) {
  std::lock_guard<std::mutex> lock(free_req_mtx_);
  const auto &iter = std::find(freed_reqs_.cbegin(), freed_reqs_.cend(), req);
  if (iter == freed_reqs_.cend()) {
    return false;
  }
  (void)freed_reqs_.erase(iter);
  return true;
}

ge::Status PriorityScheduleManager::AppendSlotForReq(
    const LLMReq &req, std::map<size_t, std::pair<RunArgs, ge::Status>> &active_batch_index_callback) {
  auto ret = block_space_manager_.AppendSlot(req);
  if (ret == ge::SUCCESS) {
    return ret;
  }
  GE_ASSERT_TRUE((ret == ge::LLM_NO_FREE_BLOCK), "Append Slot for req:%lu failed, ret=%u", req.GetReqId(), ret);

  // 释放最后入队的请求占用的Block和Cache
  const auto last_enqueue_req = cache_info_.GetLastEnqueueReq();
  auto iter =
      std::find_if(active_batch_index_callback.begin(), active_batch_index_callback.end(),
                   [last_enqueue_req](const std::map<size_t, std::pair<RunArgs, ge::Status>>::value_type &pair) {
                     return pair.second.first.req.GetReqId() == last_enqueue_req.GetReqId();
                   });
  if (iter != active_batch_index_callback.end()) {
    iter->second.second = ge::LLM_NO_FREE_BLOCK;
    GELOGI("req_id:%lu will be free this turn.", last_enqueue_req.GetReqId());
  } else {
    std::lock_guard<std::mutex> lock(free_req_mtx_);
    freed_reqs_.emplace_back(last_enqueue_req);
    GELOGI("req_id:%lu will be free when callback arrive.", last_enqueue_req.GetReqId());
  }

  GELOGI("[FreeBlock]req_id:%lu will be free as no free block, block_table info:%s.", last_enqueue_req.GetReqId(),
         block_space_manager_.GetBlockTableInfo(last_enqueue_req).c_str());
  GE_ASSERT_SUCCESS(LLMReqComplete(last_enqueue_req), "Complete req:%lu failed.", last_enqueue_req.GetReqId());

  if (last_enqueue_req.GetReqId() == req.GetReqId()) {
    return ge::LLM_NO_FREE_BLOCK;
  }
  // 重新尝试申请Block
  return block_space_manager_.AppendSlot(req);
}

bool PriorityScheduleManager::DecoderInputsCheck(size_t batch_index, RunArgs &run_args) {
  const auto batch_index_to_req = cache_info_.batch_index_to_req_[batch_index];
  if (batch_index_to_req.first.cache_status == CacheInfo::CacheStatus::kIdle) {
    return false;
  }

  const auto &llm_req = batch_index_to_req.second;
  int32_t waited_time = 0;
  while ((cache_info_.batch_index_to_req_[batch_index].first.cache_status == CacheInfo::CacheStatus::kOccupied) &&
         !role_type_to_thread_args_q_[static_cast<size_t>(RoleType::DECODER)].IsReqExist(llm_req) &&
         waited_time < wait_time_info_.input_wait_time * kInputWaitTimeCnt) {
    usleep(kWaitTime);
    waited_time += kWaitTime;
    continue;
  }

  if (role_type_to_thread_args_q_[static_cast<size_t>(RoleType::DECODER)].Empty() ||
      !role_type_to_thread_args_q_[static_cast<size_t>(RoleType::DECODER)].Pop(run_args, llm_req)) {
    return false;
  }

  if (PopFreedReq(llm_req)) {
    GELOGW("req_id:%lu is already freed.", llm_req.GetReqId());
    std::vector<ge::Tensor> request_output;
    run_args.callback(ge::LLM_NO_FREE_BLOCK, request_output);
    return false;
  }

  return true;
}

ge::Status PriorityScheduleManager::AssembleDecoderInputs(
    std::map<size_t, std::pair<RunArgs, ge::Status>> &active_batch_index_callback,
    std::vector<int32_t> &batch_occupied_info) {
  batch_occupied_info.resize(cache_info_.batch_index_to_req_.size(), 0);
  for (size_t batch_index = 0UL; batch_index < cache_info_.batch_index_to_req_.size(); ++batch_index) {
    if (paged_attention_options_.enable) {
      decoder_non_user_inputs_data_.actual_seq_len[batch_index] = 0L;
    }

    RunArgs run_args;
    if (!DecoderInputsCheck(batch_index, run_args)) {
      continue;
    }

    GE_ASSERT_SUCCESS(
        LLMUtils::UpdateBatchInputs(run_args.input_tensor, batch_index,
                                    input_shapes_[static_cast<size_t>(RoleType::DECODER)], inputs_batch_dim_index_,
                                    input_dtypes_[static_cast<size_t>(RoleType::DECODER)], batch_input_tensors_),
        "[PriorityScheduleManager] update batch index:%lu tensor failed.", batch_index);
    active_batch_index_callback.emplace(batch_index, std::pair<RunArgs, ge::Status>{run_args, ge::SUCCESS});
    batch_occupied_info[batch_index] = 1;

    if (!paged_attention_options_.enable) {
      continue;
    }
    const auto ret = AppendSlotForReq(run_args.req, active_batch_index_callback);
    if (ret == ge::LLM_NO_FREE_BLOCK) {
      GELOGW("req_id:%lu append slot failed, as no free block.", run_args.req.GetReqId());
      continue;
    }
    GE_ASSERT_SUCCESS(ret, "Append Slot for req:%lu failed", run_args.req.GetReqId());
    decoder_non_user_inputs_data_.indices[batch_index] = block_space_manager_.GetLastSlot(run_args.req);
    decoder_non_user_inputs_data_.actual_seq_len[batch_index] = run_args.req.GetSequenceLen();
    decoder_non_user_inputs_data_.UpdateBlockTable(batch_index, block_space_manager_.GetBlockTable(run_args.req));
  }
  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::ConstructDecoderNonUserInputsPageAttention(
    const std::map<size_t, std::pair<RunArgs, ge::Status>> &active_batch_index_callback) {
  int64_t actual_batch_size = -1L;
  if (IsDynamicBatch()) {
    const auto &max_iter =
        std::max_element(active_batch_index_callback.cbegin(), active_batch_index_callback.cend(),
                         [](const std::map<size_t, std::pair<RunArgs, ge::Status>>::value_type &pair_0,
                            const std::map<size_t, std::pair<RunArgs, ge::Status>>::value_type &pair_1) {
                           return (pair_0.first < pair_1.first);
                         });
    actual_batch_size = static_cast<int64_t>(max_iter->first) + 1L;
    GELOGD("actual_batch_size is:%zu", actual_batch_size);
    GE_ASSERT_TRUE(decoder_user_inputs_.size() == batch_input_tensors_.size(),
                   "the size of decoder_user_inputs_[%zu] should be equal to batch_input_tensors_[%zu]",
                   decoder_user_inputs_.size(), batch_input_tensors_.size());
    for (size_t i = 0UL; i < decoder_user_inputs_.size(); ++i) {
      GE_ASSERT_SUCCESS(UpdateDecoderInputTensor(inputs_batch_dim_index_[i], actual_batch_size,
                                                 batch_input_tensors_[i].GetData(), decoder_user_inputs_[i]));
    }
  }

  // 导出模型IFA输入及顺序： indices/block_table/actual_seq_len
  GE_ASSERT_TRUE(decoder_non_user_inputs_.size() == 3UL);
  GE_ASSERT_SUCCESS(UpdateDecoderInputTensor(
      0UL, actual_batch_size, reinterpret_cast<uint8_t *>(decoder_non_user_inputs_data_.indices.data()),
      decoder_non_user_inputs_[0UL]));
  GE_ASSERT_SUCCESS(UpdateDecoderInputTensor(
      0UL, actual_batch_size, reinterpret_cast<uint8_t *>(decoder_non_user_inputs_data_.actual_seq_len.data()),
      decoder_non_user_inputs_[1UL]));
  GE_ASSERT_SUCCESS(UpdateDecoderInputTensor(
      0UL, actual_batch_size, reinterpret_cast<uint8_t *>(decoder_non_user_inputs_data_.block_table.data()),
      decoder_non_user_inputs_[2UL]));
  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::ConstructDecoderInputs(
    const std::map<size_t, std::pair<RunArgs, ge::Status>> &active_batch_index_callback) {
  // 动态batch场景下，获取最大的batch index作为当期执行的batch数
  if (paged_attention_options_.enable) {
    GE_ASSERT_SUCCESS(ConstructDecoderNonUserInputsPageAttention(active_batch_index_callback));
  }

  // 输入顺序：模型data输入 + kv
  if (decoder_device_to_inputs_.empty()) {
    for (const auto &iter : device_id_to_refdata_tensors_) {
      auto &inputs = decoder_device_to_inputs_[iter.first];
      if (IsDynamicBatch()) {
        (void)inputs.insert(inputs.cend(), decoder_user_inputs_.cbegin(), decoder_user_inputs_.cend());
      } else {
        (void)inputs.insert(inputs.cend(), batch_input_tensors_.cbegin(), batch_input_tensors_.cend());
      }
      (void)inputs.insert(inputs.cend(), decoder_non_user_inputs_.cbegin(), decoder_non_user_inputs_.cend());
      (void)inputs.insert(inputs.cend(), iter.second.cbegin(), iter.second.cend());
    }
  } else {
    for (auto &inputs : decoder_device_to_inputs_) {
      size_t user_inputs_size = 0UL;
      if (IsDynamicBatch()) {
        GE_ASSERT_SUCCESS(UpdateDecoderUserInput(decoder_user_inputs_, inputs.second));
        user_inputs_size = decoder_user_inputs_.size();
      } else {
        GE_ASSERT_SUCCESS(UpdateDecoderUserInput(batch_input_tensors_, inputs.second));
        user_inputs_size = decoder_user_inputs_.size();
      }
      GE_ASSERT_TRUE((user_inputs_size + decoder_non_user_inputs_.size()) <= inputs.second.size(),
                     "user_inputs_size:%zu + decoder_non_user_inputs_:%zu bigger than inputs.second:%zu",
                     user_inputs_size, decoder_non_user_inputs_.size(), inputs.second.size());
      for (size_t i = 0UL; i < decoder_non_user_inputs_.size(); ++i) {
        inputs.second[user_inputs_size + i] = decoder_non_user_inputs_[i];
      }
    }
  }
  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::ExecuteDecoder(
    const size_t decoder_index, std::map<size_t, std::pair<RunArgs, ge::Status>> &active_batch_index_callback) {
  const auto start = std::chrono::steady_clock::now();
  // 获取并构造输入
  std::vector<int32_t> batch_occupied_info;
  GE_ASSERT_SUCCESS(AssembleDecoderInputs(active_batch_index_callback, batch_occupied_info));
  if (active_batch_index_callback.empty()) {
    GELOGD("[PriorityScheduleInputThread][RunDecoder]Has no input for all batch and will continue");
    return ge::SUCCESS;
  }

  GE_ASSERT_SUCCESS(ConstructDecoderInputs(active_batch_index_callback));
  const auto assemble_end = std::chrono::steady_clock::now();

  // 执行增量图
  std::map<int32_t, std::vector<ge::Tensor>> device_to_outputs;
  PrintTensorDescInfo(decoder_device_to_inputs_[0UL], "DecoderRun");
  GE_ASSERT_SUCCESS(
      GeApi().GetInstance().RunGraphDistribute(kDecoderGraphId, decoder_device_to_inputs_, device_to_outputs),
      "run decoder graph failed, decoder_index:%zu", decoder_index);
  const auto run_end = std::chrono::steady_clock::now();

  // 拆分并返回输出
  GE_ASSERT_SUCCESS(OutputDecoderResult(active_batch_index_callback, device_to_outputs[-1]));
  const auto end = std::chrono::steady_clock::now();
  GELOGI("[LlmPerf]success to run decoder:%zu, cost time:%ld [%ld:%ld:%ld] us, batch_occupied_info:[%s]",
         decoder_index, std::chrono::duration_cast<std::chrono::microseconds>(end - start).count(),
         std::chrono::duration_cast<std::chrono::microseconds>(assemble_end - start).count(),
         std::chrono::duration_cast<std::chrono::microseconds>(run_end - assemble_end).count(),
         std::chrono::duration_cast<std::chrono::microseconds>(end - run_end).count(),
         ge::StringUtils::Join(batch_occupied_info.cbegin(), batch_occupied_info.cend(), ",").c_str());
  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::OutputDecoderResult(
    const std::map<size_t, std::pair<RunArgs, ge::Status>> &active_batch_index_callback,
    std::vector<ge::Tensor> &outputs) {
  std::vector<std::pair<ge::GeTensorDesc, size_t>> output_desc_to_size;
  SeparateOutputTensorDesc(outputs, output_desc_to_size);
  ge::ThreadPool executor("ge_llm_cb", kThreadNumBase, false);
  std::vector<std::future<ge::Status>> vector_future;
  for (const auto &iter : active_batch_index_callback) {
    if (iter.second.second != ge::SUCCESS) {
      std::vector<ge::Tensor> request_output;
      iter.second.first.callback(iter.second.second, request_output);
      GELOGW("req_id:%lu is already free, ret:%d.", iter.second.first.req.GetReqId(), iter.second.second);
      continue;
    }

    auto fut = executor.commit([this, iter, output_desc_to_size, outputs]() -> ge::Status {
      auto request_output = SeparateOutput(outputs, output_desc_to_size, iter.first);
      iter.second.first.callback(ge::SUCCESS, request_output);
      return ge::SUCCESS;
    });
    vector_future.emplace_back(std::move(fut));
  }
  for (size_t i = 0; i < vector_future.size(); ++i) {
    GE_ASSERT_SUCCESS(vector_future[i].get());
  }
  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::InitDeviceIdToRefDataTensors(int32_t device_id, ge::Shape shape, ge::DataType dt) {
  ge::TensorDesc tensor_desc(shape, ge::FORMAT_ND, dt);
  tensor_desc.SetPlacement(ge::kPlacementDevice);
  int64_t data_size = 0L;
  const ge::GeTensorDesc ge_tensor_desc(ge::TensorAdapter::TensorDesc2GeTensorDesc(tensor_desc));
  ge::TensorUtils::GetTensorMemorySizeInBytes(ge_tensor_desc, data_size);
  GE_ASSERT_TRUE(data_size > 0L);
  void *dev_mem = nullptr;
  GE_ASSERT_TRUE(aclrtMalloc(&dev_mem, static_cast<uint64_t>(data_size), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_ERROR_NONE);
  GE_DISMISSABLE_GUARD(dev_mem_guard, ([&dev_mem]() { LLM_FREE_ACL_LOG(dev_mem); }));
  GE_ASSERT_TRUE(aclrtMemset(dev_mem, static_cast<uint64_t>(data_size), 0U, static_cast<uint64_t>(data_size)) ==
                 ACL_ERROR_NONE);
  ge::Tensor tensor(tensor_desc);
  GE_ASSERT_SUCCESS(
      tensor.SetData(reinterpret_cast<uint8_t *>(dev_mem), static_cast<size_t>(data_size), [](uint8_t *ptr) {
        (void)ptr;
        return;
      }));
  device_id_to_refdata_tensors_[device_id].emplace_back(tensor);
  GE_DISMISS_GUARD(dev_mem_guard);
  GELOGD("Construct refdata tensor devicd:%d, shape:%s size:%zu, dev_mem:0x%lx", device_id,
         ge_tensor_desc.GetShape().ToString().c_str(), data_size, dev_mem);
  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::InitDistributedRefDataTensors(
    const std::map<std::string, std::map<int32_t, ge::Shape>> &refdata_device_to_dim_slices) {
  GE_ASSERT_TRUE(kv_shapes_.size() == kv_dtypes_.size());
  // 未被切分时还是按照kv_shapes申请
  if (refdata_device_to_dim_slices.empty()) {
    GELOGW("Refdata has not be sliced");
    for (size_t i = 0UL; i < kv_shapes_.size(); ++i) {
      InitDeviceIdToRefDataTensors(-1, ge::Shape(kv_shapes_[i]), kv_dtypes_[i]);
    }
    return ge::SUCCESS;
  }
  GE_ASSERT_TRUE(kv_shapes_.size() == refdata_device_to_dim_slices.size(), "kv_shape size:%zu, refdata size:%zu",
                 kv_shapes_.size(), refdata_device_to_dim_slices.size());
  std::map<int32_t, std::vector<ge::Shape>> device_to_refdata_shapes;
  for (const auto &iter : refdata_device_to_dim_slices) {
    for (const auto &device_to_dim_slice : iter.second) {
      device_to_refdata_shapes[device_to_dim_slice.first].emplace_back(device_to_dim_slice.second);
    }
  }

  for (const auto &iter : device_to_refdata_shapes) {
    GE_ASSERT_TRUE(iter.second.size() == kv_shapes_.size(), "kv_shape size:%zu, refdata size:%zu", kv_shapes_.size(),
                   iter.second.size());
    const auto device_id = iter.first;
    LLM_CHK_ACL_RET(aclrtSetDevice(device_id));
    GE_MAKE_GUARD(reset_device, [device_id]() { LLM_CHK_ACL(aclrtResetDevice(device_id)); });

    for (size_t i = 0UL; i < iter.second.size(); ++i) {
      InitDeviceIdToRefDataTensors(device_id, iter.second[i], kv_dtypes_[i]);
    }
  }
  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::FrontShardInitRefDataTensor() {
  if (input_node_deployment_.empty()) {
    for (size_t i = 0UL; i < kv_shapes_.size(); ++i) {
      GE_ASSERT_SUCCESS(InitDeviceIdToRefDataTensors(-1, ge::Shape(kv_shapes_[i]), kv_dtypes_[i]));
    }
    return ge::SUCCESS;
  }
  for (const auto iter : input_node_deployment_) {
    const auto device_id = iter;
    LLM_CHK_ACL_RET(aclrtSetDevice(device_id));
    GE_MAKE_GUARD(reset_device, [device_id]() {
      LLM_CHK_ACL(aclrtResetDevice(device_id));
    });

    for (size_t i = 0UL; i < kv_shapes_.size(); ++i) {
      GE_ASSERT_SUCCESS(InitDeviceIdToRefDataTensors(device_id, ge::Shape(kv_shapes_[i]), kv_dtypes_[i]));
    }
  }
  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::ConstructNonUserInputTensorDesc() {
  prompt_non_user_inputs_.clear();
  if (paged_attention_options_.enable) {
    // indices输入约束：shape为{token_num, 1, 2}，dtype为DT_INT64，format为ND
    prompt_non_user_inputs_.emplace_back(ge::TensorDesc(
        ge::Shape({static_cast<int64_t>(paged_attention_options_.max_prompt_len), 1, 2}), ge::FORMAT_ND, ge::DT_INT64));
  } else {
    // batch_index输入约束：shape为{1, 2}，dtype为DT_INT64，format为ND
    prompt_non_user_inputs_.emplace_back(ge::TensorDesc(ge::Shape({1, 2}), ge::FORMAT_ND, ge::DT_INT64));
  }

  if (!paged_attention_options_.enable) {
    return ge::SUCCESS;
  }
  decoder_non_user_inputs_.clear();
  // indices输入约束：shape为{batch_size, 1, 2}，dtype为DT_INT64，format为ND
  // actual_seq_len输入约束：shape为{batch_size}，dtype为DT_INT64，format为ND
  // block_table输入约束：shape为{batch_size, max_block_num_per_seq}，dtype为DT_INT32，format为ND
  decoder_non_user_inputs_.emplace_back(ge::TensorDesc(ge::Shape({batch_size_, 1, 2}), ge::FORMAT_ND, ge::DT_INT64));
  decoder_non_user_inputs_.emplace_back(ge::TensorDesc(ge::Shape({batch_size_}), ge::FORMAT_ND, ge::DT_INT64));
  decoder_non_user_inputs_.emplace_back(
      ge::TensorDesc(ge::Shape({batch_size_, max_block_num_per_seq_}), ge::FORMAT_ND, ge::DT_INT32));
  decoder_non_user_inputs_data_.Init(cache_info_.GetBatchSize(), max_block_num_per_seq_);
  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::BuildPromptGraphAndInitRefTensor() {
  const auto start = std::chrono::steady_clock::now();
  std::vector<ge::Tensor> prompt_inputs;
  const auto &prompt_input_shapes = input_shapes_[static_cast<size_t>(RoleType::PROMPT)];
  const auto &prompt_input_dtypes = input_dtypes_[static_cast<size_t>(RoleType::PROMPT)];
  for (size_t i = 0UL; i < prompt_input_shapes.size(); ++i) {
    prompt_inputs.emplace_back(
        ge::TensorDesc(ge::Shape(prompt_input_shapes[i]), ge::FORMAT_ND, prompt_input_dtypes[i]));
  }
  prompt_inputs.insert(prompt_inputs.cend(), prompt_non_user_inputs_.cbegin(), prompt_non_user_inputs_.cend());
  for (size_t i = 0UL; i < kv_shapes_.size(); ++i) {
    prompt_inputs.emplace_back(ge::TensorDesc(ge::Shape(kv_shapes_[i]), ge::FORMAT_ND, kv_dtypes_[i]));
  }
  PrintTensorDescInfo(prompt_inputs, "PromptBuild");
  GE_ASSERT_SUCCESS(GeApi().GetInstance().BuildGraph(kPromptGraphId, prompt_inputs), "build prompt graph failed");
  const auto end_prompt = std::chrono::steady_clock::now();
  GELOGI("[PriorityScheduleInputThread][BuildGraph]build prompt graph success, cost time:%zu us",
         std::chrono::duration_cast<std::chrono::microseconds>(end_prompt - start).count());

  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::BuildDecoderGraphAndInitRefTensor() {
  const auto start_decoder = std::chrono::steady_clock::now();
  std::vector<ge::Tensor> decoder_inputs;
  (void)decoder_inputs.insert(decoder_inputs.cend(), decoder_user_inputs_.cbegin(), decoder_user_inputs_.cend());
  (void)decoder_inputs.insert(decoder_inputs.cend(), decoder_non_user_inputs_.cbegin(),
                              decoder_non_user_inputs_.cend());
  for (size_t i = 0UL; i < kv_shapes_.size(); ++i) {
    decoder_inputs.emplace_back(ge::TensorDesc(ge::Shape(kv_shapes_[i]), ge::FORMAT_ND, kv_dtypes_[i]));
  }
  PrintTensorDescInfo(decoder_inputs, "DecoderBuild");
  GE_ASSERT_SUCCESS(GeApi().GetInstance().BuildGraph(kDecoderGraphId, decoder_inputs), "run decoder graph failed");
  const auto end_decoder = std::chrono::steady_clock::now();
  GELOGI("[PriorityScheduleInputThread][BuildGraph]build decoder graph success, cost time:%zu us",
         std::chrono::duration_cast<std::chrono::microseconds>(end_decoder - start_decoder).count());

  auto compile_graph_summary = GeApi().GetInstance().GetCompiledGraphSummary(kDecoderGraphId);
  GE_ASSERT_NOTNULL(compile_graph_summary);
  std::map<std::string, std::map<int32_t, std::vector<std::pair<int64_t, int64_t>>>> refdata_device_to_dim_slices;
  GE_ASSERT_SUCCESS(compile_graph_summary->GetInputShardMethod(refdata_device_to_dim_slices));
  std::map<std::string, std::map<int32_t, ge::Shape>> refdata_device_to_dim_slices_shape;
  for (const auto &iter : refdata_device_to_dim_slices) {
    auto &device_to_dim_slices_shape = refdata_device_to_dim_slices_shape[iter.first];
    for (const auto &dim_slices : iter.second) {
      const auto &shape_dims_vec = LLMUtils::ConvertDimSliceToShapeDims(dim_slices.second);
      device_to_dim_slices_shape.emplace(dim_slices.first, ge::Shape(shape_dims_vec));
    }
  }
  GE_ASSERT_SUCCESS(InitDistributedRefDataTensors(refdata_device_to_dim_slices_shape));
  const auto end_init_kv = std::chrono::steady_clock::now();
  GELOGI("[PriorityScheduleInputThread][InitRefData]init refdata tensor success, cost time:%zu us",
         std::chrono::duration_cast<std::chrono::microseconds>(end_init_kv - end_decoder).count());

  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::BuildGraphAndInitRefDataTensor() {
  GE_ASSERT_SUCCESS(ConstructNonUserInputTensorDesc(), "Construct non user input tensordesc failed.");

  // 前端切分场景
  if (front_end_sharding_) {
    const auto start_init_kv = std::chrono::steady_clock::now();
    const auto ret = FrontShardInitRefDataTensor();
    const auto end_init_kv = std::chrono::steady_clock::now();
    GELOGI("[PriorityScheduleInputThread][InitRefData]init refdata tensor success, cost time:%zu us",
           std::chrono::duration_cast<std::chrono::microseconds>(end_init_kv - start_init_kv).count());
    return ret;
  }

  // build prompt graph
  GE_ASSERT_SUCCESS(BuildPromptGraphAndInitRefTensor());

  // build decoder graph
  GE_ASSERT_SUCCESS(BuildDecoderGraphAndInitRefTensor());

  return ge::SUCCESS;
}

void PriorityScheduleManager::LlmPriorityScheduleInputThread() {
  SET_THREAD_NAME(pthread_self(), "ge_llm_schedp");
  // 编译模型，并获取RefData切分信息，构建RefData的输入Tensor
  auto ret = BuildGraphAndInitRefDataTensor();
  if (ret != ge::SUCCESS) {
    GELOGE(ret, "[PriorityScheduleInputThread][BuildGraph]build graph failed");
    ReturnPriorityScheduleError(RunArgs(), ret, "build graph failed");
  }

  while (thread_run_flag_) {
    if (role_type_to_thread_args_q_[static_cast<size_t>(RoleType::PROMPT)].Empty() &&
        role_type_to_thread_args_q_[static_cast<size_t>(RoleType::DECODER)].Empty()) {
      continue;
    }

    for (size_t i = 0UL; i < prompt_m_; ++i) {
      GELOGI("[PriorityScheduleInputThread][RunPrompt]begin to run prompt:%zu", i);
      if (!cache_info_.IsIdle() || role_type_to_thread_args_q_[static_cast<size_t>(RoleType::PROMPT)].Empty()) {
        continue;
      }

      ExecutePrompt(i);
      if (!thread_run_flag_.load()) {
        GELOGW("[PriorityScheduleInputThread] llm engine has been stopped.");
        return;
      }
    }

    for (size_t i = 0UL; i < decoder_n_; ++i) {
      GELOGI("[PriorityScheduleInputThread][RunDecoder]begin to run decoder:%zu", i);
      if (role_type_to_thread_args_q_[static_cast<size_t>(RoleType::DECODER)].Empty()) {
        continue;
      }

      std::map<size_t, std::pair<RunArgs, ge::Status>> active_batch_index_callback;
      ret = ExecuteDecoder(i, active_batch_index_callback);
      if (ret != ge::SUCCESS) {
        GELOGE(ret, "[PriorityScheduleInputThread][RunDecoder]execute decoder failed, decoder index:%zu", i);
        for (const auto &iter : active_batch_index_callback) {
          ReturnPriorityScheduleError(iter.second.first, ret, "execute decoder failed");
        }
      }

      if (!thread_run_flag_.load()) {
        GELOGW("[PriorityScheduleInputThread] llm engine has been stopped.");
        return;
      }
    }

    if ((cache_info_.idle_size_ >= decoder_n_) || (cache_info_.idle_size_ >= cache_info_.GetBatchSize() / 2UL)) {
      is_prompt_already_warmup_ = false;
      GELOGI("Warm up later, as idle size:%zu is larger than deocder_n:%zu or batch_size:%zu / 2.",
             cache_info_.idle_size_, decoder_n_, cache_info_.GetBatchSize());
    }
  }
}

void PriorityScheduleManager::StopQueue() {
  thread_run_flag_.store(false);
  role_type_to_thread_args_q_[static_cast<size_t>(RoleType::PROMPT)].Stop();
  role_type_to_thread_args_q_[static_cast<size_t>(RoleType::DECODER)].Stop();
}

void PriorityScheduleManager::ReturnPriorityScheduleError(const RunArgs &args, const ge::Status &ret,
                                                          const std::string &log) {
  if (ret == ge::LLM_NO_FREE_BLOCK) {
    (void)LLMReqComplete(args.req);
    GELOGW("[PriorityScheduleManager] complete req_id:%lu, log:%s, ret:%d.", args.req.GetReqId(), log.c_str(), ret);
  } else {
    StopQueue();
    GELOGE(ret, "[PriorityScheduleManager] req_id:%lu, log:%s.", args.req.GetReqId(), log.c_str());
  }

  std::vector<ge::Tensor> outputs;
  if (args.callback != nullptr) {
    GELOGW("[PriorityScheduleManager] callback req_id:%lu, log:%s, ret:%d.", args.req.GetReqId(), log.c_str(), ret);
    args.callback(ret, outputs);
  }
}

ge::Status PriorityScheduleManager::RunPriorityScheduleAsync(const RoleType role_type, const LLMReq &req,
                                                             const std::vector<ge::Tensor> &inputs,
                                                             ge::RunAsyncCallback callback) {
  if (paged_attention_options_.enable &&
      (req.GetSequenceLen() > paged_attention_options_.blocks_num * paged_attention_options_.block_size)) {
    GELOGE(ge::LLM_SEQ_LEN_OVER_LIMIT, "Seq len:%lu over limit: block_num:%lu, block_size:%lu", req.GetSequenceLen(),
           paged_attention_options_.blocks_num, paged_attention_options_.block_size);
    return ge::LLM_SEQ_LEN_OVER_LIMIT;
  }
  const auto &input_args = RunArgs{req, inputs, callback, std::chrono::steady_clock::now(), 0UL};
  bool ret = role_type_to_thread_args_q_[static_cast<size_t>(role_type)].Push(input_args);
  GE_ASSERT_TRUE(ret, "[Call][Push] failed, req_id:%lu", req.GetReqId());
  GELOGI("[PriorityScheduleManager] RunPriorityScheduleAsync end, req_id:%lu, role_type:%u.", req.GetReqId(),
         role_type);
  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::RunPrioritySchedule(const RoleType role_type, const LLMReq &req,
                                                        const std::vector<ge::Tensor> &inputs,
                                                        std::vector<ge::Tensor> &outputs) {
  Notification notification;
  ge::Status ret = ge::SUCCESS;
  auto done = [&ret, &notification](ge::Status s) {
    ret = s;
    notification.Notify();
  };
  auto callback = [done, &outputs](ge::Status s, std::vector<ge::Tensor> &ge_outputs) {
    if (s != ge::SUCCESS) {
      done(s);
      return;
    }
    outputs = ge_outputs;
    done(ge::SUCCESS);
  };
  GE_ASSERT_SUCCESS(RunPriorityScheduleAsync(role_type, req, inputs, callback));
  notification.WaitForNotification();
  GELOGI("[PriorityScheduleManager] RunPrioritySchedule end, req_id:%lu, role_type:%u.", req.GetReqId(), role_type);
  return ret;
}

ge::Status PriorityScheduleManager::LLMReqComplete(const LLMReq &req) {
  {
    std::lock_guard<std::mutex> lock(prompt_request_mtx_);
    auto iter = prompt_request_to_states_.find(req);
    if (iter == prompt_request_to_states_.cend()) {
      GELOGW("[LLMReqComplete] req_id:%lu not in user request list.", req.GetReqId());
      return ge::SUCCESS;
    }
    (void)prompt_request_to_states_.erase(iter);
  }
  block_space_manager_.Free(req);
  const auto ret = cache_info_.Erase(req);
  GE_ASSERT_TRUE(ret.first, "complete req %lu failed", req.GetReqId());
  if (paged_attention_options_.enable) {
    GE_ASSERT_SUCCESS(decoder_non_user_inputs_data_.InitBatchData(ret.second), "Init Decoder non user inputs failed.");
  }
  GELOGI("[ReqComplete]req id:%lu is competed", req.GetReqId());
  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::Finalize() {
  if (is_finalized_.load()) {
    GELOGW("PriorityScheduleManager is already finalized.");
    return ge::SUCCESS;
  }
  StopQueue();
  if (priority_schedule_thread_.joinable()) {
    priority_schedule_thread_.join();
  }

  for (const auto &iter : device_id_to_refdata_tensors_) {
    const auto device_id = iter.first;
    if (device_id != -1) {
      LLM_CHK_ACL_RET(aclrtSetDevice(static_cast<int32_t>(device_id)));
      GE_MAKE_GUARD(reset_device, [device_id]() {
        LLM_CHK_ACL(aclrtResetDevice(static_cast<int32_t>(device_id)));
      });
    }

    for (const auto &tensor : iter.second) {
      void *dev_mem = reinterpret_cast<void *>(const_cast<uint8_t *>(tensor.GetData()));
      LLM_FREE_ACL_LOG(dev_mem);
    }
  }

  is_finalized_.store(true);
  return ge::SUCCESS;
}

ge::Status PriorityScheduleManager::InitPromptAndDecoderInterleavedStep(
    const std::map<ge::AscendString, ge::AscendString> &options) {
  const auto &iter = options.find(LLM_OPTION_PROMPT_AND_DOCODER_INTERLEAVED_STEP);
  if (iter != options.cend()) {
    std::vector<std::string> interleaved_step = ge::StringUtils::Split(iter->second.GetString(), ',');
    GE_ASSERT_TRUE(interleaved_step.size() == kInterleavedStepSize, "%s option is invalid.",
                   LLM_OPTION_PROMPT_AND_DOCODER_INTERLEAVED_STEP);

    const auto trans_func = [&](const std::string &num, size_t &step_size) -> ge::Status {
      try {
        step_size = std::stol(num);
      } catch (...) {
        GELOGE(ge::FAILED, "prompt and decoder interleaved step:%s is invalid", num.c_str());
        return ge::FAILED;
      }
      return ge::SUCCESS;
    };

    GE_ASSERT_SUCCESS(trans_func(interleaved_step[0UL], prompt_m_));
    GE_ASSERT_SUCCESS(trans_func(interleaved_step[1UL], decoder_n_));
  }
  GELOGD("[InitOption]prompt step:%zu, decoder step:%zu.", prompt_m_, decoder_n_);
  return ge::SUCCESS;
}

size_t PriorityScheduleManager::GetNumFreeBlock() {
  if (paged_attention_options_.enable) {
    return block_space_manager_.GetNumFreeBlock();
  }
  return 0;
}
}  // namespace llm
