/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "regex"
#include "framework/common/debug/ge_log.h"
#include "graph/utils/tensor_utils.h"
#include "llm_tensor.h"

namespace ge {
namespace {
std::vector<ge::AscendString> SplitToStrVector(const char *data_ptr, const size_t &data_size, const size_t &ele_num) {
  std::vector<ge::AscendString> res;
  const size_t byte_num_per_ele = data_size / ele_num;
  for (size_t i = 0UL; i < ele_num; ++i) {
    (void)res.emplace_back(data_ptr + i * byte_num_per_ele);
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

ge::Tensor LLMTensor::Init(pybind11::array &np_array, ge::DataType data_type, std::vector<int64_t> &dims) {
  ge::Tensor tensor;
  auto flags = static_cast<uint32_t>(np_array.flags());
  if (flags == static_cast<uint32_t>(pybind11::detail::npy_api::NPY_ARRAY_C_CONTIGUOUS_)) {
    GELOGE(ge::PARAM_INVALID, "Numpy array is not C Contiguoous");
    return tensor;
  }
  ge::TensorDesc desc(ge::Shape(dims), ge::FORMAT_ND, data_type);
  (void)tensor.SetTensorDesc(desc);
  if (data_type == ge::DataType::DT_STRING) {
    const int64_t shape_size = desc.GetShape().GetShapeSize();
    const size_t ele_num = shape_size < 0L ? 1UL : static_cast<size_t>(shape_size);
    const auto &string_vec = SplitToStrVector(static_cast<const char *>(np_array.data()), np_array.nbytes(), ele_num);
    (void)tensor.SetData(string_vec);
  } else {
    (void)tensor.SetData(reinterpret_cast<const uint8_t *>(np_array.data()), np_array.nbytes());
  }
  return tensor;
}

std::vector<std::string> LLMTensor::GetStringTensor(const ge::Tensor &tensor) {
  const auto tensor_desc = tensor.GetTensorDesc();
  const int64_t shape_size = tensor_desc.GetShape().GetShapeSize();
  const size_t ele_num = shape_size < 0L ? 1UL : static_cast<size_t>(shape_size);
  std::vector<std::string> tensor_strs;
  if (tensor.GetData() != nullptr) {
    for (size_t i = 0UL; i < ele_num; ++i) {
      auto head = reinterpret_cast<const StringHead *>(tensor.GetData()) + i;
      (void)tensor_strs.emplace_back(reinterpret_cast<const char *>(tensor.GetData() + head->addr));
    }
  }
  return tensor_strs;
}

void LLMTensor::ComputeStrides(ssize_t item_size, const std::vector<int64_t> &dims, std::vector<ssize_t> &strides) {
  if (!dims.empty()) {
    (void)strides.emplace_back(item_size);
    auto stride = static_cast<int64_t>(item_size);
    for (auto it = dims.crbegin(); it != (dims.crend() - 1); it++) {
      if (CheckMulOverflow(stride, *it)) {
        throw std::overflow_error("Compute stride overflow.");
      }
      stride *= *it;
      (void)strides.emplace_back(static_cast<ssize_t>(stride));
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

int64_t LLMTensor::CalcTensorSize(const std::vector<int64_t> &shape, DataType data_type) {
  int64_t tensor_size = -1;
  (void) TensorUtils::CalcTensorMemSize(GeShape(shape), FORMAT_ND, data_type, tensor_size);
  return tensor_size;
}

std::vector<Tensor> LLMTensor::BuildNpuTensors(const std::vector<int64_t> &shape,
                                               DataType data_type,
                                               size_t tensor_size,
                                               const std::vector<uintptr_t> &addresses) {
  TensorDesc tensor_desc(Shape(shape), FORMAT_ND, data_type);
  tensor_desc.SetPlacement(Placement::kPlacementDevice);
  std::vector<Tensor> tensors;
  tensors.reserve(addresses.size());
  for (const auto address : addresses) {
    Tensor tensor(tensor_desc);
    const auto npu_addr = PtrToPtr<void, uint8_t>(ValueToPtr(address));
    tensor.SetData(npu_addr, static_cast<size_t>(tensor_size), [](uint8_t *) {});
    tensors.emplace_back(std::move(tensor));
  }
  return tensors;
}
}  // namespace ge
