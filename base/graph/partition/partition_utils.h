/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_BASE_GRAPH_PARTITION_PARTITION_UTILS_H
#define D_BASE_GRAPH_PARTITION_PARTITION_UTILS_H

#include "graph/node.h"
namespace ge {
constexpr size_t kUniqueStageNameNum = 1UL;
class PartitionUtils {
 public:
  static bool IsDataLike(const NodePtr &node);
  static graphStatus CheckWritableVarNode(const ComputeGraphPtr &root_graph);
  static graphStatus CheckDtResourceNodes(const ComputeGraphPtr &root_graph);
  static graphStatus GetStageNames(const NodePtr &node, std::vector<std::string> &stage_names);
  static bool CheckSameStageName(const std::vector<std::string> &name1, const std::vector<std::string> &name2);
  static graphStatus SetSubgraphGraphId(const ComputeGraphPtr &root_graph,
                                        const ComputeGraphPtr &subgraph);
  static bool IsOutNode(const NodePtr &node);
  static graphStatus SetSubgraphLogicDeviceId(const ComputeGraphPtr &root_graph, const ComputeGraphPtr &subgraph);
  static graphStatus GetParentDataAndOutIdx(const NodePtr &sub_data, int32_t &in_idx,
                                            NodePtr &root_data, int32_t &out_idx);
  static graphStatus GetParentNetoutputAndInIdx(const NodePtr &sub_netoutput, const uint32_t in_tensor_idx,
                                                NodePtr &root_netoutput, int32_t &in_idx);
};
} // namespace ge
#endif  // D_BASE_GRAPH_PARTITION_PARTITION_UTILS_H
