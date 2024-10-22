/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_GRAPH_PASSES_HCCL_MEMCPY_PASS_H_
#define GE_GRAPH_PASSES_HCCL_MEMCPY_PASS_H_

#include <string>
#include <unordered_map>

#include "external/graph/graph.h"
#include "inc/graph_pass.h"

namespace ge {
class HcclMemcpyPass : public GraphPass {
 public:
  Status Run(ge::ComputeGraphPtr graph);

 private:
  OpDescPtr CreateIdentityOpDesc(const OutDataAnchorPtr &out_data_anchor,
                                 const InDataAnchorPtr &hccl_in_anchor) const;

  NodePtr CreateAssignNode(const ComputeGraphPtr &graph, const OutDataAnchorPtr &out_data_anchor,
                           const InDataAnchorPtr &hccl_in_anchor) const;

  std::string CheckDuplicateName(const std::string &node_name);

  Status ModifyEdgeConnection(const ComputeGraphPtr &graph, const OutDataAnchorPtr &src_out_anchor,
          const InDataAnchorPtr &hccl_in_anchor);

  Status InsertIdentityBeforeHccl(const OutDataAnchorPtr &src_out_anchor,
                                  const InDataAnchorPtr &hccl_in_anchor);

  Status InsertAssignAfterBroadcastIfNeed(const ComputeGraphPtr &graph,
                                          const OutDataAnchorPtr &var_out_anchor,
                                          const InDataAnchorPtr &hccl_in_anchor);

  Status MutableInputProcess(const ComputeGraphPtr &graph, const NodePtr node, int64_t origin_max_node_id);

  bool NotAllowedModifyMem(const std::string& node_type) const;
};
}  // namespace ge

#endif  // GE_GRAPH_PASSES_HCCL_MEMCPY_PASS_H_
