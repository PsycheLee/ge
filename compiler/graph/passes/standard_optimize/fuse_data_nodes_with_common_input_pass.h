/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_GRAPH_PASSES_FUSE_DATA_NODES_WITH_COMMON_INPUT_PASS_H_
#define GE_GRAPH_PASSES_FUSE_DATA_NODES_WITH_COMMON_INPUT_PASS_H_

#include <set>
#include <map>
#include <vector>
#include "graph/types.h"
#include "graph/passes/graph_pass.h"

namespace ge {
class FuseDataNodesWithCommonInputPass : public GraphPass {
 public:
  Status Run(ge::ComputeGraphPtr graph) override;

 private:
  Status InitNeedFuseNodesInfo(ComputeGraphPtr &graph,
      std::map<ComputeGraphPtr, std::map<OutDataAnchorPtr,
      std::set<uint32_t>>> &subgraphs_to_need_fuse_nodes_info) const;
  Status FuseDataNodes(const std::map<ComputeGraphPtr, std::map<OutDataAnchorPtr, std::set<uint32_t>>>
                           &subgraphs_to_need_fuse_nodes_info) const;
};
} // namespace ge
#endif // GE_GRAPH_PASSES_FUSE_DATA_NODES_WITH_COMMON_INPUT_PASS_H_
