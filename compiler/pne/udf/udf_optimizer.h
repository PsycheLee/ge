/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef UDF_UDF_OPTIMIZER_H
#define UDF_UDF_OPTIMIZER_H

#include "framework/common/ge_inner_error_codes.h"
#include "graph/compute_graph.h"

namespace ge {
class UdfOptimizer {
 public:
  static UdfOptimizer &GetInstance() {
    static UdfOptimizer instance;
    return instance;
  }

  Status OptimizeGraph(const ComputeGraphPtr &graph) const;

 private:
  UdfOptimizer() = default;
  ~UdfOptimizer() = default;
  UdfOptimizer(const UdfOptimizer &) = delete;
  UdfOptimizer &operator=(const UdfOptimizer &) = delete;
  UdfOptimizer(UdfOptimizer &&) = delete;
  UdfOptimizer &operator=(UdfOptimizer &&) = delete;
};
}  // namespace ge

#endif  // UDF_UDF_OPTIMIZER_H
