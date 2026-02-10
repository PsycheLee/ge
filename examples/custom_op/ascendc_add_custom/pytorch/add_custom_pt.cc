/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include <torch/npu/extension.h>
#include "graph/custom_op.h"
#include "acl/acl_rt.h"

namespace pt = torch;
namespace aten = at;

// PyTorch自定义算子接口（调用AscendC Kernel）
at::Tensor add_custom(const at::Tensor &x, const at::Tensor &y) {
  // 校验输入（NPU张量、float32、形状一致）
  TORCH_CHECK(x.is_npu() && y.is_npu(), "Input must be NPU tensor!");
  TORCH_CHECK(x.dtype() == at::kFloat && y.dtype() == at::kFloat, "Only support float32!");
  TORCH_CHECK(x.sizes() == y.sizes(), "Input shapes must be same!");

  // 创建输出张量
  at::Tensor z = at::empty_like(x);
  int64_t n_elements = x.numel();

  // 调用GE Eager模式AscendC Kernel直调接口
  ge::graphStatus status = ge::EagerExecuteOp::Run(
      "AddCustom",  // 算子名称（与AscendC注册一致）
      {x.data_ptr(), y.data_ptr()},  // 输入指针
      {z.data_ptr()},                // 输出指针
      {{"n_elements", n_elements}}   // 算子属性
  );
  TORCH_CHECK(status == ge::GRAPH_SUCCESS, "AscendC Kernel execute failed!");

  return z;
}

// PyTorch算子注册
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("add_custom", &add_custom, "AscendC AddCustom operator (PyTorch)");
}
