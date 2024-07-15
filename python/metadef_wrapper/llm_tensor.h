/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_LLM_TENSOR_H
#define AIR_CXX_LLM_TENSOR_H

#include "pybind11/numpy.h"
#include "pybind11/buffer_info.h"
#include "ge/ge_api.h"

namespace ge {
class DFlowDataTypeManager {
 public:
  static DFlowDataTypeManager &GetInstance() {
    static DFlowDataTypeManager instance;
    return instance;
  }

  void Init(const std::map<ge::DataType, pybind11::array> &type_map) {
    for (const auto &item : type_map) {
      auto const dtype = item.first;
      auto const array = item.second;
      const auto buff = array.request();
      ge_dtype_to_format_desc_[dtype] = buff.format;
    }
  }

  const std::map<ge::DataType, std::string> &GetDtypeToFormatDesc() const {
    return ge_dtype_to_format_desc_;
  }

 private:
  DFlowDataTypeManager() = default;
  std::map<ge::DataType, std::string> ge_dtype_to_format_desc_;
};

class LLMTensor {
 public:
  static ge::Tensor Init(pybind11::array &np_array, ge::DataType data_type, std::vector<int64_t> &dims);
  static std::vector<std::string> GetStringTensor(const ge::Tensor &tensor);
  static void ComputeStrides(ssize_t item_size, const std::vector<int64_t> &dims, std::vector<ssize_t> &strides);
  static pybind11::buffer_info ToBufferInfo(ge::Tensor &tensor);
  static int64_t CalcTensorSize(const std::vector<int64_t> &shape, DataType data_type);
  static std::vector<Tensor> BuildNpuTensors(const std::vector<int64_t> &shape,
                                             DataType data_type,
                                             size_t tensor_size,
                                             const std::vector<uintptr_t> &addresses);
};
}  // namespace ge
#endif  // AIR_CXX_LLM_TENSOR_H
