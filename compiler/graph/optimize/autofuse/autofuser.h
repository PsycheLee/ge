/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_AUTOFUSER_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_AUTOFUSER_H_
#include "lowering/asc_ir_lowerer.h"
#include "ge_common/ge_api_types.h"
#include "graph/compute_graph.h"
#include "can_fuse/fusion_strategy_solver.h"
#include "post_process/asc_backend_post_processor.h"

namespace ge {
class GE_FUNC_VISIBILITY Autofuser {
 public:
  Status Fuse(const ComputeGraphPtr &graph);

 private:
  AscIrLowerer lowerer_;
  FusionStrategySolver fusion_strategy_solver_;
  AscBackendPostProcessor post_processor_;
};
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_AUTOFUSER_H_
