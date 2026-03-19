/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */
#include "default_reg_func_v2.h"

namespace ge {
namespace ascir {
std::vector<std::unique_ptr<ge::TmpBufDesc>>
CalcLgammaTmpSizeV2(const ge::AscNode &node) {
  // asc-devkit: LGAMMA_HALF_CALC_PROCEDURE=13, but half path uses Cast<float,half>
  // so tmp tensors are float-layout => x2 => 26
  // asc-devkit: FLOAT_NOREUSE_CALC_PROC=8 (non-reuse variant, safe default)
  constexpr uint32_t LGAMMA_HALF_CALC_PROC = 26;
  constexpr uint32_t LGAMMA_FLOAT_CALC_PROC = 8;
  constexpr uint32_t LGAMMA_ONE_REPEAT_BYTE_SIZE = 256;
  auto node_inputs = node.inputs;
  GE_ASSERT_TRUE(node_inputs.Size() > 0, "Node %s[%s] inputs size is 0.",
                 node.GetTypePtr(), node.GetNamePtr());
  uint32_t calc_tmp_buf =
      LGAMMA_ONE_REPEAT_BYTE_SIZE * (node_inputs[0].attr.dtype == ge::DT_FLOAT16
                                         ? LGAMMA_HALF_CALC_PROC
                                         : LGAMMA_FLOAT_CALC_PROC);
  GELOGD("Node %s[%s] temp buffer size: %u", node.GetTypePtr(),
         node.GetNamePtr(), calc_tmp_buf);
  Expression tmp_size = ge::Symbol(calc_tmp_buf);
  ge::TmpBufDesc desc = {tmp_size, -1};
  std::vector<std::unique_ptr<ge::TmpBufDesc>> tmp_buf_descs;
  tmp_buf_descs.emplace_back(std::make_unique<ge::TmpBufDesc>(desc));
  return tmp_buf_descs;
}
} // namespace ascir
} // namespace ge
