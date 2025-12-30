/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AUTOFUSE_FLATTEN_SPLIT_PASS_H_
#define AUTOFUSE_FLATTEN_SPLIT_PASS_H_

#include <functional>
#include <memory>
#include <vector>

#include "graph/node.h"

namespace ge {
class FlattenSplitPass {
 public:
  static graphStatus Run(const ComputeGraphPtr &graph);
  static graphStatus CanFlatten(const NodePtr &node, const size_t split_dim, const size_t num_outputs);
};
}  // namespace ge

#endif  // AUTOFUSE_FLATTEN_SPLIT_PASS_H_
