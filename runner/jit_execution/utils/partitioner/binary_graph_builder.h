/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#pragma once

#include <cstdint>
#include <vector>
#include <string>
#include <unordered_map>

#include "graph/compute_graph.h"
#include "ge/ge_api_types.h"

namespace ge {
// <output_idx, <input_node_name, input_idx>>
using OutIdxToInput = std::unordered_map<uint32_t, std::list<std::pair<std::string, uint32_t>>>;
// <output_node_name, <output_idx, <input_node_name, input_idx>>>
using GraphMapping = std::unordered_map<std::string, OutIdxToInput>;
struct BinaryGraphIOLinkage {
  ComputeGraphPtr sliced_graph{nullptr};
  ComputeGraphPtr remaining_graph{nullptr};
  std::vector<NodePtr> infered_nodes;
  std::vector<NodePtr> uninfer_nodes;
  GraphMapping binary_graph_mapping;
  std::vector<std::pair<int64_t, int64_t>> out_idx_2_in_idxs;
};


class BinaryGraphBuilder {
 public:
  BinaryGraphBuilder() = default;
  ~BinaryGraphBuilder() = default;
  BinaryGraphBuilder(const BinaryGraphBuilder&) = delete;
  BinaryGraphBuilder& operator=(const BinaryGraphBuilder&) = delete;
  BinaryGraphBuilder(BinaryGraphBuilder&&) = delete;
  BinaryGraphBuilder& operator=(BinaryGraphBuilder&&) = delete;

  ComputeGraphPtr BuildGraph(const std::vector<NodePtr> &nodes, const std::string name);
  Status GetIOMapping(BinaryGraphIOLinkage &io_link);
  Status ReplaceVarInputNode(BinaryGraphIOLinkage &io_link);
  Status MergeSameInputNode(BinaryGraphIOLinkage &io_link);
  Status SetInputNodeDesc(BinaryGraphIOLinkage &io_link);
 private:
  void RefreshNodeName(const ComputeGraphPtr &graph, const std::string name);
  Status GetIONodeMapping(BinaryGraphIOLinkage &io_link);
  Status GetIOIdxMapping(BinaryGraphIOLinkage &io_link);
  Status FindIOIdxMappingAndSet(BinaryGraphIOLinkage &io_link, std::string out_node_name,
                                int32_t out_node_idx, int32_t out_idx);
  void DebugIOMapping(const BinaryGraphIOLinkage &io_link);
  bool CheckPeerNodeIsValid(std::list<std::pair<std::string, uint32_t>> peer_data,
                            std::vector<NodePtr> peer_nodes);
  bool IsVarNode(const NodePtr &node);
  Status ReplaceNode(const NodePtr &src_node, const NodePtr &dst_node, ComputeGraphPtr graph);
 private:
  GraphMapping binary_graph_mapping_;
};

} // namspace ge