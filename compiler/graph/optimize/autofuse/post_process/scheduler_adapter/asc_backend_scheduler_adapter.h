/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ASC_BACKEND_SCHEDULER_ADAPTER_H
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ASC_BACKEND_SCHEDULER_ADAPTER_H

#include "ge_common/ge_api_types.h"
#include "graph/compute_graph.h"
#include "graph/ascend_ir/ascend_ir_core/ascend_ir.h"
#include "adaption_improve_precision.h"

namespace ge {
class AscBackendSchedulerAdapter {
 public:
  Status DoBeforePass(const ComputeGraphPtr &graph) const;
  Status DoAfterPass(const ComputeGraphPtr &graph) const;
};
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ASC_BACKEND_SCHEDULER_ADAPTER_H
