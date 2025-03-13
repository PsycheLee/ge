/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_SERIALIZE_ASC_BACKEND_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_SERIALIZE_ASC_BACKEND_H_
#include "common/checker.h"
#include "graph/ascend_ir/ascend_ir_core/ascend_ir.h"
#include "compiler/graph/optimize/autofuse/utils/autofuse_utils.h"
#include "compiler/graph/optimize/autofuse/post_process/post_process_util.h"

namespace ge {
namespace asc_adapt {
inline Status SerilizeAscBackendNode(const ComputeGraphPtr &graph) {
  for (const auto &node : graph->GetDirectNode()) {
    if (!BackendUtils::IsBackendFuseNode(node)) {
      continue;
    }

    auto op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    auto node_ptr = node.get();
    GE_ASSERT_TRUE(op_desc->SetExtAttr("_extra_param_builder", std::function<std::string()>([node_ptr]() -> std::string {
                                         std::string output;
                                         if (AutofuseUtils::SerilizeAscBackend(node_ptr, output) != SUCCESS) {
                                           GELOGE(FAILED, "node:%s(%s) serilize failed.", node_ptr->GetName().c_str(),
                                                  node_ptr->GetType().c_str());
                                           return std::string("");
                                         }
                                         return output;
                                       })));
  }
  return SUCCESS;
}
}  // namespace asc_adapt
}  // namespace ge
#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_SERIALIZE_ASC_BACKEND_H_