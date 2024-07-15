/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_GRAPH_PASSES_PRINT_OP_PASS_H_
#define GE_GRAPH_PASSES_PRINT_OP_PASS_H_

#include "framework/common/debug/ge_log.h"
#include "framework/common/types.h"
#include "graph/debug/ge_attr_define.h"
#include "common/omg_util.h"
#include "external/graph/graph.h"
#include "graph/passes/base_pass.h"
#include "graph/utils/graph_utils.h"
#include "graph/passes/pass_utils.h"

namespace ge {
class PrintOpPass : public BaseNodePass {
 public:
  Status Run(ge::NodePtr &node) override;
};
}  // namespace ge

#endif  // GE_GRAPH_PASSES_PRINT_OP_PASS_H_
