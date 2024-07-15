/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_AIR_COMPILER_GRAPH_PASSES_ENGINE_PARALLEL_SLICING_PASS_H_
#define D_AIR_COMPILER_GRAPH_PASSES_ENGINE_PARALLEL_SLICING_PASS_H_

#include "inc/graph_pass.h"
#include "graph/parallelism/graph_parallel_option.h"

namespace ge {
class EngineParallelSlicingPass : public GraphPass {
 public:
  explicit EngineParallelSlicingPass(EngineParallelOption option);
  ~EngineParallelSlicingPass() override = default;

  Status Run(ComputeGraphPtr graph) override;

 private:
  EngineParallelOption option_;
};
}  // namespace ge

#endif  // D_AIR_COMPILER_GRAPH_PASSES_ENGINE_PARALLEL_SLICING_PASS_H_
