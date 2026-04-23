/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AUTOFUSE_OPTIMIZE_PRE_PROCESS_PRE_PROCESS_UTILS_H
#define AUTOFUSE_OPTIMIZE_PRE_PROCESS_PRE_PROCESS_UTILS_H

#include <vector>

#include "graph/ascendc_ir/utils/asc_graph_utils.h"

namespace optimize {
namespace pre_process {

int64_t GenUniqueNumber();
void ResetUniqueNumber();

ge::Status GetPeerOutNode(const ge::NodePtr &node, ge::NodePtr &peer_out_node, int32_t idx);
ge::Status GetPeerOutNodes(const ge::NodePtr &node, std::vector<ge::NodePtr> &peer_out_nodes);
ge::Status GetPeerInNodes(const ge::NodePtr &node, std::vector<ge::NodePtr> &peer_in_nodes, int32_t out_data_idx);
ge::Status GetOutputTensorDesc(const ge::NodePtr &node, ge::GeTensorDescPtr &output_tensor_desc);

ge::Status DelNode(ge::AscGraph &asc_graph, const ge::NodePtr &node);
ge::Status UpdateTopoId(ge::AscGraph &asc_graph, const ge::NodePtr &node, int64_t topo_id_increment);
ge::Status FromDtypeToOtherDtype(const ge::NodePtr &node, ge::DataType s_dtype, ge::DataType d_dtype);

void TopologicalSorting(const ge::ComputeGraphPtr &graph);

}  // namespace pre_process
}  // namespace optimize

#endif  // AUTOFUSE_OPTIMIZE_PRE_PROCESS_PRE_PROCESS_UTILS_H
