/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "llm_tensor.h"
#include "framework/common/debug/ge_log.h"
#include "graph/utils/tensor_utils.h"
#include "common/ge_common/util.h"
#include "common/checker.h"
#include "util/mem_utils.h"

namespace py = pybind11;

namespace llm {
std::map<uintptr_t, std::shared_ptr<ge::Tensor>> LLMTensor::ge_tensors;
std::mutex LLMTensor::mu_tensors;

namespace {
std::vector<ge::AscendString> SplitToStrVector(const char *data_ptr, const size_t &data_size, const size_t &ele_num) {
  std::vector<ge::AscendString> res;
  const size_t byte_num_per_ele = data_size / ele_num;
  for (size_t i = 0UL; i < ele_num; ++i) {
    (void) res.emplace_back(data_ptr + i * byte_num_per_ele);
  }
  return res;
}

bool CheckMulOverflow(int64_t a, int64_t b) {
  if ((a == 0) || (b == 0)) {
    return false;
  }
  const auto aAbs = std::abs(a);
  const auto bAbs = std::abs(b);
  if (INT64_MAX / aAbs < bAbs) {
    return true;
  }
  return false;
}
}  // namespace

ge::Status LLMTensor::Init(pybind11::array &np_array,
                           ge::DataType data_type,
                           std::vector<int64_t> &dims,
                           ge::Tensor &tensor) {
  auto flags = static_cast<uint32_t>(np_array.flags());
  GE_CHK_BOOL_RET_STATUS(flags != static_cast<uint32_t>(pybind11::detail::npy_api::NPY_ARRAY_C_CONTIGUOUS_),
                         ge::PARAM_INVALID,
                         "Numpy array is not C contiguous");
  ge::TensorDesc desc(ge::Shape(dims), ge::FORMAT_ND, data_type);
  (void) tensor.SetTensorDesc(desc);
  if (data_type == ge::DataType::DT_STRING) {
    const int64_t shape_size = desc.GetShape().GetShapeSize();
    const size_t ele_num = shape_size < 0L ? 1UL : static_cast<size_t>(shape_size);
    const auto &string_vec = SplitToStrVector(static_cast<const char *>(np_array.data()), np_array.nbytes(), ele_num);
    (void) tensor.SetData(string_vec);
  } else {
    (void) tensor.SetData(reinterpret_cast<const uint8_t *>(np_array.data()), np_array.nbytes());
  }
  return ge::SUCCESS;
}

void LLMTensor::ComputeStrides(ssize_t item_size, const std::vector<int64_t> &dims, std::vector<ssize_t> &strides) {
  if (!dims.empty()) {
    (void) strides.emplace_back(item_size);
    auto stride = static_cast<int64_t>(item_size);
    for (auto it = dims.crbegin(); it != (dims.crend() - 1); it++) {
      if (CheckMulOverflow(stride, *it)) {
        throw std::overflow_error("Compute stride overflow.");
      }
      stride *= *it;
      (void) strides.emplace_back(static_cast<ssize_t>(stride));
    }
    std::reverse(strides.begin(), strides.end());
  }
}

pybind11::buffer_info LLMTensor::ToBufferInfo(ge::Tensor &tensor) {
  const auto tensor_desc = tensor.GetTensorDesc();
  const auto data_type = tensor_desc.GetDataType();
  GELOGD("Transfer tensor data type:%d to numpy.", static_cast<int32_t>(data_type));
  auto const &format_descs = DFlowDataTypeManager::GetInstance().GetDtypeToFormatDesc();
  const auto it = format_descs.find(data_type);
  if (it == format_descs.cend()) {
    throw std::invalid_argument("Unsupported data type: " + std::to_string(static_cast<int32_t>(data_type)));
  }
  const auto item_size = static_cast<ssize_t>(ge::GetSizeByDataType(data_type));
  const auto dims = tensor_desc.GetShape().GetDims();
  std::vector<ssize_t> strides;
  LLMTensor::ComputeStrides(item_size, dims, strides);
  return {tensor.GetData(), item_size, it->second, static_cast<ssize_t>(dims.size()), dims, strides};
}

int64_t LLMTensor::CalcTensorSize(const std::vector<int64_t> &shape, int32_t data_type) {
  int64_t tensor_size = -1;
  (void) ge::TensorUtils::CalcTensorMemSize(ge::GeShape(shape),
                                            ge::FORMAT_ND,
                                            static_cast<ge::DataType>(data_type),
                                            tensor_size);
  return tensor_size;
}

std::vector<uintptr_t> LLMTensor::BuildNpuTensors(const std::vector<int64_t> &shape,
                                                  int32_t data_type,
                                                  size_t tensor_size,
                                                  const std::vector<uintptr_t> &addresses) {
  ge::TensorDesc tensor_desc(ge::Shape(shape), ge::FORMAT_ND, static_cast<ge::DataType>(data_type));
  tensor_desc.SetPlacement(ge::Placement::kPlacementDevice);
  std::vector<uintptr_t> tensor_ids;
  tensor_ids.reserve(addresses.size());
  for (const auto address : addresses) {
    ge::Tensor tensor(tensor_desc);
    const auto npu_addr = ge::PtrToPtr<void, uint8_t>(ge::ValueToPtr(address));
    tensor.SetData(npu_addr, static_cast<size_t>(tensor_size), [](uint8_t *) {});
    auto tensor_id = AddTensor(tensor);
    tensor_ids.emplace_back(tensor_id);
  }
  return tensor_ids;
}

uintptr_t LLMTensor::BuildTensor(py::array &np_array, int32_t data_type, std::vector<int64_t> &dims) {
  ge::Tensor tensor;
  (void) LLMTensor::Init(np_array, static_cast<ge::DataType>(data_type), dims, tensor);
  return AddTensor(tensor);
}

std::pair<ge::Status, pybind11::array> LLMTensor::GetBuffer(uintptr_t tensor_id) {
  const auto tensor = GetTensor(tensor_id);
  std::pair<ge::Status, py::array> result{ge::FAILED, {}};
  GE_LOGE_IF(tensor == nullptr, "Failed to find tensor, id = %lu", tensor_id);
  if (tensor != nullptr) {
    auto buffer_info = LLMTensor::ToBufferInfo(*tensor);
    result.second = py::array(buffer_info);
    result.first = ge::SUCCESS;
  }
  return result;
}

std::vector<std::string> LLMTensor::GetStringTensor(uintptr_t tensor_id) {
  const auto tensor = GetTensor(tensor_id);
  GE_ASSERT_NOTNULL(tensor, "Failed to find tensor, id = %lu", tensor_id);
  const auto tensor_desc = tensor->GetTensorDesc();
  const int64_t shape_size = tensor_desc.GetShape().GetShapeSize();
  const size_t ele_num = shape_size < 0L ? 1UL : static_cast<size_t>(shape_size);
  std::vector<std::string> tensor_strs;
  if (tensor->GetData() != nullptr) {
    for (size_t i = 0UL; i < ele_num; ++i) {
      auto head = reinterpret_cast<const ge::StringHead *>(tensor->GetData()) + i;
      (void) tensor_strs.emplace_back(reinterpret_cast<const char *>(tensor->GetData() + head->addr));
    }
  }
  return tensor_strs;
}

uintptr_t LLMTensor::CloneTensor(uintptr_t tensor_id) {
  std::shared_ptr<ge::Tensor> new_tensor;
  const auto tensor = GetTensor(tensor_id);
  GE_LOGE_IF(tensor == nullptr, "Failed to find tensor, id = %lu", tensor_id);
  if (tensor != nullptr) {
    new_tensor = ge::MakeShared<ge::Tensor>(tensor->Clone());
  }
  const auto key = reinterpret_cast<uintptr_t>(new_tensor.get());
  if (new_tensor != nullptr) {
    std::lock_guard<std::mutex> lk(mu_tensors);
    ge_tensors[key] = std::move(new_tensor);
  }
  return key;
}

std::shared_ptr<ge::Tensor> LLMTensor::GetTensor(uintptr_t tensor_id) {
  std::lock_guard<std::mutex> lk(mu_tensors);
  const auto it = ge_tensors.find(tensor_id);
  return it != ge_tensors.cend() ? it->second : nullptr;
}

void LLMTensor::DestroyTensor(uintptr_t tensor_id) {
  std::lock_guard<std::mutex> lk(mu_tensors);
  ge_tensors.erase(tensor_id);
  GELOGD("DestroyTensor %lu", tensor_id);
}

uintptr_t LLMTensor::AddTensor(const ge::Tensor &tensor) {
  auto shared_tensor = ge::MakeShared<ge::Tensor>(tensor);
  GE_LOGE_IF(shared_tensor == nullptr, "Failed to create tensor");
  const auto tensor_id = reinterpret_cast<uintptr_t>(shared_tensor.get());
  if (shared_tensor != nullptr) {
    std::lock_guard<std::mutex> lk(mu_tensors);
    ge_tensors[tensor_id] = std::move(shared_tensor);
    GELOGD("AddTensor %lu", tensor_id);
  }
  return tensor_id;
}

ge::Status LLMTensor::TensorIdsToTensors(const std::vector<uintptr_t> &tensor_ids, std::vector<ge::Tensor> &tensors) {
  tensors.reserve(tensor_ids.size());
  for (const auto tensor_id : tensor_ids) {
    auto tensor = LLMTensor::GetTensor(tensor_id);
    GE_CHECK_NOTNULL(tensor, "Failed to get tensor by id: %lu", tensor_id);
    tensors.emplace_back(*tensor);
  }
  return ge::SUCCESS;
}

std::vector<TensorIdAndDesc> LLMTensor::TensorsToTensorIdAndDescs(const std::vector<ge::Tensor> &tensors) {
  std::vector<TensorIdAndDesc> results;
  for (auto &tensor : tensors) {
    auto tensor_id = LLMTensor::AddTensor(tensor);
    auto tensor_tuple = std::make_tuple(tensor_id,
                                        static_cast<int32_t>(tensor.GetDataType()),
                                        tensor.GetTensorDesc().GetShape().GetDims());
    results.emplace_back(std::move(tensor_tuple));
  }
  return results;
}
}  // namespace ge
