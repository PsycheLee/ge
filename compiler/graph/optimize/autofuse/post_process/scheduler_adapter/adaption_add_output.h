/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/


#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_ADD_OUTPUT_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_ADD_OUTPUT_H_
#include "common/checker.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/graph_utils.h"
#include "compiler/graph/optimize/autofuse/utils/autofuse_utils.h"
#include "compiler/graph/optimize/autofuse/utils/autofuse_attrs.h"
#include "compiler/graph/optimize/autofuse/post_process/post_process_util.h"

namespace ge {
namespace asc_adapt {
inline Status AddOutputForCodegen(const ComputeGraphPtr &asc_graph) {
  GE_ASSERT_NOTNULL(asc_graph);
  // 找到最大  topo id
  int64_t max_topo_id = 0;
  for (const auto &node : asc_graph->GetDirectNodePtr()) {
    const auto &op_desc = node->GetOpDesc();
    GE_ASSERT_NOTNULL(op_desc);
    max_topo_id = max_topo_id > op_desc->GetId() ? max_topo_id : op_desc->GetId();
  }

  for (const auto &node : asc_graph->GetDirectNode()) {
    if (node->GetType() != "Store") {
      continue;
    }

  NodePtr peer_in_node;
  GE_ASSERT_SUCCESS(asc_adapt::TryGetPeerInNode(node, peer_in_node, 0));
  if (peer_in_node != nullptr && peer_in_node->GetType() == "Output") {
    GELOGD("There is a Output(%s) after Store(%s), don't need to add output",
        peer_in_node->GetName().c_str(), node->GetName().c_str());
    continue;
  }

  const auto output_op_desc = ge::ComGraphMakeShared<OpDesc>(
      node->GetName() + "_output_" + std::to_string(AutofuseUtils::GenUniqueNumber()), "Output");
  GE_ASSERT_NOTNULL(output_op_desc);
  const auto output_node = asc_graph->AddNode(output_op_desc);
  GE_ASSERT_NOTNULL(output_node);
  GE_ASSERT_GRAPH_SUCCESS(NodeUtils::AppendInputAnchor(output_node, 1));

  GE_ASSERT_SUCCESS(GraphUtils::AddEdge(node->GetOutDataAnchor(0), output_node->GetInDataAnchor(0)));
  // lowering加canfuse保证了每一个store都有output。，如果没有打印warning
  GELOGW("add Output(%s), for Store(%s), %p, %p", output_node->GetName().c_str(), node->GetName().c_str(),
      node->GetOutDataAnchor(0).get(), output_node->GetInDataAnchor(0).get());
  // topo id从最大值+1依次更新
  max_topo_id++;
  output_op_desc->SetId(max_topo_id);
 }
 return SUCCESS;
}

inline Status AddOutputOnAscGraphForCodegen(const ComputeGraphPtr &ge_or_fused_asc_backend_graph) {
  GE_ASSERT_SUCCESS(ProcessAscBackendNodes(ge_or_fused_asc_backend_graph,
      AddOutputForCodegen, "add_output"));
 return SUCCESS;
}
}
}
#endif //AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_POST_PROCESS_SCHEDULER_ADAPTER_ADAPTION_ADD_OUTPUT_H_
