/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "defalut_reg_func.h"

namespace ge {
namespace ascir {
bool NeedExtraTmpBuf(const ge::AscNode &node)
{
  constexpr size_t dim_four = 4U;
  AscNodeOutputs node_outputs = node.outputs;
  AscNodeInputs node_inputs = node.inputs;
  if (node_outputs[0].attr.vectorized_axis.size() != dim_four ||
    node_inputs[0].attr.vectorized_axis.size() != dim_four) {
    return false;
  }
  bool prev_status = false;
  uint32_t brc_num = 0;
  for (uint32_t i = 0; i < node_outputs[0].attr.repeats.size(); ++i) {
    bool cur_status = node_outputs[0].attr.repeats[i] != node_inputs[0].attr.repeats[i];
    if (cur_status != prev_status) {
        brc_num = prev_status ? brc_num + 1 : brc_num;
        prev_status = cur_status;
    }
  }
  brc_num = prev_status ? brc_num + 1 : brc_num;
  constexpr uint32_t double_axes = 2U;
  return brc_num == double_axes;
}

std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcBroadCastTmpSize(const ge::AscNode &node)
{
  if (NeedExtraTmpBuf(node)) {
    return GetInputDataSizeTmpBuffer(node);
  } else {
    return CalcDefaultTmpSize(node);
  }
}
}
}