/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_TOPOLOGICAL_SORTING_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_TOPOLOGICAL_SORTING_H_
#include "common/checker.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/ascend_ir/ascend_ir_core/ascend_ir.h"
#include "compiler/graph/optimize/autofuse/utils/autofuse_utils.h"
#include "compiler/graph/optimize/autofuse/utils/autofuse_attrs.h"
#include "compiler/graph/optimize/autofuse/post_process/post_process_util.h"

namespace ge {
namespace asc_adapt {
inline Status SortingForCodegen(AscGraph &asc_graph, [[maybe_unused]] const NodePtr &asc_node) {
  // asc graph所有node根据topo id排序
  TopologicalSorting(AscGraphUtils::GetComputeGraph(asc_graph));
  return SUCCESS;
}

inline Status TopologicalSortingForCodegen(const ComputeGraphPtr &ge_or_fused_asc_backend_graph) {
  GE_ASSERT_SUCCESS(ProcessAscBackendNodes(ge_or_fused_asc_backend_graph, SortingForCodegen, "topological_sorting"));
  return SUCCESS;
}
}  // namespace asc_adapt
}  // namespace ge
#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_TOPOLOGICAL_SORTING_H_
