/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_SWITCH_DATA_EDGES_BYPASS_H_
#define GE_SWITCH_DATA_EDGES_BYPASS_H_

#include "graph/passes/graph_pass.h"

namespace ge {
class SwitchDataEdgesBypass : public GraphPass {
 public:
  Status Run(ComputeGraphPtr graph) override;
 private:
  Status BypassSwitch(const NodePtr &node) const;
};
}  // namespace ge

#endif  // GE_SWITCH_DATA_EDGES_BYPASS_H_