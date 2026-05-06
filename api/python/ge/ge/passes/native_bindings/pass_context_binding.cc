/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "binding_utils.h"
#include "bindings.h"
#include "register/register_custom_pass.h"

namespace ge {
namespace python_pass_native {

std::string GetOptionValueWrapper(CustomPassContext &context, const std::string &option_key) {
  AscendString option_value;
  const auto ret = context.GetOptionValue(StringToAscendString(option_key), option_value);
  if (ret != GRAPH_SUCCESS) {
    throw std::runtime_error("Failed to get option value for key: " + option_key);
  }
  return AscendStringToString(option_value);
}

void BindPassContext(py::module_ &m) {
  py::class_<CustomPassContext>(m, "PassContext", "Python 侧的 Pass 上下文视图")
      .def("get_pass_name", [](CustomPassContext &context) -> std::string {
        return AscendStringToString(context.GetPassName());
      }, py::return_value_policy::reference_internal, "获取 Pass 名称")
      .def("get_error_message", [](CustomPassContext &context) -> std::string {
        return AscendStringToString(context.GetErrorMessage());
      }, py::return_value_policy::reference_internal, "获取错误信息")
      .def("set_error_message", [](CustomPassContext &context, const std::string &error_message) {
        context.SetErrorMessage(StringToAscendString(error_message));
      }, "设置错误信息")
      .def("set_pass_name", [](CustomPassContext &context, const std::string &pass_name) {
        context.SetPassName(StringToAscendString(pass_name));
      }, "设置 Pass 名称")
      .def("get_option_value", &GetOptionValueWrapper, "获取编译选项");
}

}  // namespace python_pass_native
}  // namespace ge
