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
#include <cstdint>
#include <algorithm>

namespace ge {
namespace ascir {
constexpr uint32_t DEFAULT_TEMP_BUFFER_SIZE = 8192;
constexpr int32_t ONE_BLK_SIZE = 32;
constexpr int32_t ONE_REPEAT_BYTE_SIZE = 256;
constexpr int32_t MAX_REPEAT_NUM = 255;

std::vector<std::unique_ptr<ge::TmpBufDesc>> GetTmpBuffer(const Expression &tmp_size)
{
    auto valid_tmp_size = sym::Min(tmp_size, ge::Symbol(MAX_REPEAT_NUM * ONE_REPEAT_BYTE_SIZE + ONE_BLK_SIZE));
    GELOGD("Get temp buffer size: %s", valid_tmp_size.Str().get());
    ge::TmpBufDesc desc = {valid_tmp_size, -1};
    std::vector<std::unique_ptr<ge::TmpBufDesc>> tmp_buf_descs;
    tmp_buf_descs.emplace_back(std::make_unique<ge::TmpBufDesc>(desc));
    return tmp_buf_descs;
}

std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcDefaultTmpSize(const ge::AscNode &node)
{
    GELOGD("Node %s[%s] default temp buffer size: %u", node.GetTypePtr(), node.GetNamePtr(), DEFAULT_TEMP_BUFFER_SIZE);
    return GetTmpBuffer(ge::Symbol(DEFAULT_TEMP_BUFFER_SIZE));
}

Expression GetInputSize(ge::AscNodeInputs &node_inputs)
{
    uint32_t axis_id = UINT32_MAX;
    uint32_t input_id;
    for (int i = 0;i < node_inputs.Size(); i++) {
      if (node_inputs[i].attr.vectorized_axis.size() != 0) {
        input_id = i;
      }
    }
    for (auto vec_axis : node_inputs[input_id].attr.vectorized_axis) {
        auto pos = std::find(node_inputs[input_id].attr.axis.begin(), node_inputs[input_id].attr.axis.end(), vec_axis);
        GE_ASSERT_TRUE(pos != node_inputs[input_id].attr.axis.end(), "Incorrect axis ID in vectorized_axis");
        axis_id = std::min(axis_id, static_cast<uint32_t>(pos - node_inputs[input_id].attr.axis.begin()));
    }
    GELOGD("[GetInputSize] axis id is: %u", axis_id);
    GELOGD("[GetInputSize] inputs[0].repeat is: %s", node_inputs[input_id].attr.repeats[axis_id].Str().get());
    GELOGD("[GetInputSize] inputs[0].vectorized stride is: %s", node_inputs[input_id].attr.vectorized_strides[0].Str().get());
    Expression input_size = node_inputs[input_id].attr.repeats[axis_id] * node_inputs[input_id].attr.vectorized_strides[0];
    return input_size;
}

std::vector<std::unique_ptr<ge::TmpBufDesc>> GetInputDataSizeTmpBuffer(const ge::AscNode &node)
{
    auto node_inputs = node.inputs;
    GE_ASSERT_TRUE(node_inputs.Size() > 0, "Node %s[%s] inputs size is 0.", node.GetTypePtr(), node.GetNamePtr());
    auto input_size = GetInputSize(node_inputs);
    uint32_t input_id;
    for (int i = 0;i < node_inputs.Size(); i++) {
      if (node_inputs[i].attr.vectorized_axis.size() != 0) {
        input_id = i;
      }
    }
    GELOGD("Node %s[%s] inputs[0] data type size is: %d", node.GetTypePtr(), node.GetNamePtr(),
           GetSizeByDataType(node_inputs[input_id].attr.dtype));
    Expression total_size = ge::Symbol(ge::GetSizeByDataType(node_inputs[input_id].attr.dtype)) * input_size;
    return GetTmpBuffer(total_size);
}

std::vector<std::unique_ptr<ge::TmpBufDesc>> CalcBinaryApiTmpSize(const ge::AscNode &node)
{
  AscNodeInputs node_inputs = node.inputs;
  // second input is scalar
  if (node_inputs[1].attr.repeats.empty()) {
    GELOGD("Node %s[%s] input[%u] repeats is empty", node.GetTypePtr(), node.GetNamePtr(), 1);
    return CalcDefaultTmpSize(node);
  }

  // second input is ub_scalar
  bool is_ub_scalar = true;
  for (uint32_t i = 0; i < node_inputs[1].attr.repeats.size(); i++) {
    GELOGD("Node %s[%s] input[%u] repeat[%u] is : %s", node.GetTypePtr(), node.GetNamePtr(), 1, i,
           node_inputs[1].attr.repeats[i].Serialize().get());
    if (node_inputs[1].attr.repeats[i] != Symbol(1)) {
      is_ub_scalar = false;
      break;
    }
  }
  if (is_ub_scalar) {
    GELOGD("Node %s[%s] input[%u] is ub scalar", node.GetTypePtr(), node.GetNamePtr(), 1);
    return CalcDefaultTmpSize(node);
  }
  GELOGD("Node %s[%s] input[%u] is tensor", node.GetTypePtr(), node.GetNamePtr(), 1);
  // second input is tensor
  std::vector<std::unique_ptr<ge::TmpBufDesc>> tmpBufDescs;
  auto tmp_size = ge::Symbol(0);
  ge::TmpBufDesc desc = {tmp_size, -1};
  tmpBufDescs.emplace_back(std::make_unique<ge::TmpBufDesc>(desc));
  return tmpBufDescs;
}
}
}