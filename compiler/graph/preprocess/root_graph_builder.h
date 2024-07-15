/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef ROOT_GRAPH_BUILDER__H
#define ROOT_GRAPH_BUILDER__H
#include <string>
#include <map>
#include <vector>
#include "graph/compute_graph.h"
#include "ge/ge_api_error_codes.h"
#include "external/ge/ge_api_types.h"

namespace ge {
class RootGraphBuilder {
 public:
  explicit RootGraphBuilder(std::vector<ComputeGraphPtr> subgraphs);
  ~RootGraphBuilder() = default;
  Status BuildRootGraph(const std::map<std::string, std::string> &options);

  const ComputeGraphPtr GetComputeGraphPtr() const {return root_graph_;}
 private:
  Status PreProcessSubgraph(const ComputeGraphPtr &graph, const std::map<std::string, std::string> &options) const;
  Status MarkAttribute(const ComputeGraphPtr subgraph) const;
  Status MakePartitionedCallNode(const ComputeGraphPtr &subgraph);
  Status ConnectPartitionedCallNodesWithRelation();
  Status ConnectPartitionedCallNodesWithoutRelation();
  Status ConnectInputEdge(const std::map<std::string, std::map<uint32_t, uint32_t>> &input_name_to_indices,
                          const NodePtr curr_partitioned_call);
  Status ConnectInputEdge();
  Status ConnectOutputEdge(const std::map<std::string, std::map<uint32_t, uint32_t>> &output_name_to_indices,
                           const NodePtr curr_partitioned_call);
  Status CreateDataNode(const GeTensorDesc &input_desc, NodePtr &data_node, const uint32_t data_index);
  Status CreatNetoutput();

  ComputeGraphPtr root_graph_;
  NodePtr netoutput_node_;
  std::vector<ComputeGraphPtr> subgraphs_;
  std::map<std::string, NodePtr> src_model_name_to_partitioned_nodes_;
  std::map<int32_t, ge::GeTensorDesc> idx_to_output_desc_;
  std::map<int32_t, DataAnchorPtr> idx_to_output_anchor_;
  // for data parallel
  std::vector<std::vector<DataAnchorPtr>> all_input_anchors_;
  std::vector<std::vector<GeTensorDesc>> all_input_desc_;
  std::vector<std::vector<DataAnchorPtr>> all_output_anchors_;
  std::vector<std::vector<GeTensorDesc>> all_output_desc_;
};
}
#endif  // ROOT_GRAPH_BUILDER__H