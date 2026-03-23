/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_GRAPH_PASSES_CONCAT_NOTASK_PASS_H
#define GE_GRAPH_PASSES_CONCAT_NOTASK_PASS_H
#include "graph/passes/memory_optimize/notask_pass_base.h"

namespace ge {
class ConcatNotaskPass : public NotaskPassBase {
public:
  ConcatNotaskPass() : NotaskPassBase("can_reused_for_concat_optimize") {}
  Status Run(ComputeGraphPtr graph) override;
private:
  bool CheckConcatDim(const ge::OpDescPtr &op_desc) const;
};
}  // namespace ge
#endif
