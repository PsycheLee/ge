/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "framework/pne/data_flow_graph/data_flow_operators.h"
#include "common/types.h"

namespace ge {
namespace dflow {
FlowSend::FlowSend(const char_t *name, const char_t *tag_name)
    : FlowOperator(name, FLOWSEND) {
  std::vector<AscendString> tag_names;
  tag_names.emplace_back(tag_name);
  Operator::InputRegister("x", "TensorType::ALL()");
  Operator::AttrRegister(kAttrNameTagNames, tag_names);
}

FlowSend::FlowSend(const char_t *name, const std::vector<AscendString> &tag_names)
    : FlowOperator(name, FLOWSEND) {
  Operator::InputRegister("x", "TensorType::ALL()");
  Operator::AttrRegister(kAttrNameTagNames, tag_names);
}

FlowSend::~FlowSend() = default;

FlowRecv::FlowRecv(const char_t *name, const char_t *tag_name)
    : FlowOperator(name, FLOWRECV) {
  std::vector<AscendString> tag_names;
  tag_names.emplace_back(tag_name);
  Operator::OutputRegister("y", "TensorType::ALL()");
  Operator::AttrRegister(kAttrNameTagNames, tag_names);
}

FlowRecv::FlowRecv(const char_t *name, const std::vector<AscendString> &tag_names)
    : FlowOperator(name, FLOWRECV) {
  Operator::OutputRegister("y", "TensorType::ALL()");
  Operator::AttrRegister(kAttrNameTagNames, tag_names);
}

FlowRecv::~FlowRecv() = default;
}  // namespace dflow
}  // namespace ge
