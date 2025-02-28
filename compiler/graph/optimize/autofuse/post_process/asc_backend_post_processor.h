/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_CAN_FUSE_BACKEND_ASC_BACKEND_POST_PROCESSOR_H
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_CAN_FUSE_BACKEND_ASC_BACKEND_POST_PROCESSOR_H

#include "ge_common/ge_api_types.h"
#include "graph/compute_graph.h"
#include "graph/ascend_ir/ascend_ir_core/ascend_ir.h"
#include "scheduler_adapter/asc_backend_scheduler_adapter.h"
#include "pass/asc_graph_pass.h"

namespace ge {
class AscBackendPostProcessor {
 public:
  Status Do(const ComputeGraphPtr &graph) const;

 private:
  AscBackendSchedulerAdapter adapter_;
  AscGraphPass pass_;
};
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_CAN_FUSE_BACKEND_ASC_BACKEND_POST_PROCESSOR_H
