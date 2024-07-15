/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_AIR_INC_FRAMEWORK_PNE_DATA_FLOW_GRAPH_DATA_FLOW_OPERATORS_H_
#define D_AIR_INC_FRAMEWORK_PNE_DATA_FLOW_GRAPH_DATA_FLOW_OPERATORS_H_

#include "flow_graph/flow_graph.h"

namespace ge {
namespace dflow {
constexpr const char_t *kAttrNameTagNames = "tag_names";

class FlowSend : public FlowOperator {
 public:
  FlowSend(const char_t *name, const char_t *tag_name);
  FlowSend(const char_t *name, const std::vector<AscendString> &tag_names);
  ~FlowSend() override;
};

class FlowRecv : public FlowOperator {
 public:
  FlowRecv(const char_t *name, const char_t *tag_name);
  FlowRecv(const char_t *name, const std::vector<AscendString> &tag_names);
  ~FlowRecv() override;
};
}  // namespace dflow
}  // namespace ge

#endif  // D_AIR_INC_FRAMEWORK_PNE_DATA_FLOW_GRAPH_DATA_FLOW_OPERATORS_H_
