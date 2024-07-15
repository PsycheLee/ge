/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "map"
#include "vector"
#include "pybind11/numpy.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "ge/ge_api.h"
#include "framework/common/debug/ge_log.h"
#include "llm_tensor.h"

namespace ge {
namespace {
namespace py = pybind11;
}  // namespace

PYBIND11_MODULE(metadef_wrapper, m) {
  (void)py::enum_<ge::DataType>(m, "DataType")
      .value("DT_FLOAT", ge::DataType::DT_FLOAT)
      .value("DT_FLOAT16", ge::DataType::DT_FLOAT16)
      .value("DT_BF16", ge::DataType::DT_BF16)
      .value("DT_INT8", ge::DataType::DT_INT8)
      .value("DT_INT16", ge::DataType::DT_INT16)
      .value("DT_UINT16", ge::DataType::DT_UINT16)
      .value("DT_UINT8", ge::DataType::DT_UINT8)
      .value("DT_INT32", ge::DataType::DT_INT32)
      .value("DT_INT64", ge::DataType::DT_INT64)
      .value("DT_UINT32", ge::DataType::DT_UINT32)
      .value("DT_UINT64", ge::DataType::DT_UINT64)
      .value("DT_BOOL", ge::DataType::DT_BOOL)
      .value("DT_DOUBLE", ge::DataType::DT_DOUBLE)
      .value("DT_STRING", ge::DataType::DT_STRING)
      .export_values();
  (void)py::class_<ge::Tensor>(m, "Tensor_", py::buffer_protocol())
      .def(py::init([](py::array &np_array, ge::DataType data_type, std::vector<int64_t> &dims) {
        return LLMTensor::Init(np_array, data_type, dims);
      }))
      .def("get_dtype",
           [](const ge::Tensor &self) {
             const auto tensor_desc = self.GetTensorDesc();
             return tensor_desc.GetDataType();
           })
      .def("get_shape",
           [](const ge::Tensor &self) {
             const auto tensor_desc = self.GetTensorDesc();
             return tensor_desc.GetShape().GetDims();
           })
      .def("clone", [](const ge::Tensor &self) { return self.Clone(); })
      .def("get_string_tensor", [](const ge::Tensor &self) { return LLMTensor::GetStringTensor(self); })
      .def_buffer([](ge::Tensor &self) -> py::buffer_info { return LLMTensor::ToBufferInfo(self); });
  (void)m.def("init_datatype_manager", [](const std::map<ge::DataType, py::array> &type_map) {
    DFlowDataTypeManager::GetInstance().Init(type_map);
  });
  (void)m.def("calc_tensor_size", &LLMTensor::CalcTensorSize);
  (void)m.def("build_npu_tensors", &LLMTensor::BuildNpuTensors);
}
}  // namespace llm
