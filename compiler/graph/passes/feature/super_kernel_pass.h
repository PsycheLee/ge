/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_GRAPH_PASSES_SUPER_KERNEL_PASS_H_
#define GE_GRAPH_PASSES_SUPER_KERNEL_PASS_H_

#include "inc/graph_pass.h"

namespace ge {

struct InputNodeInfo {
  std::string node_name;
  NodePtr cur_node;
  size_t out_data_anchor_id; // 输入节点的输出anchor id
  size_t in_data_anchor_id; // 本阶段的输入anchor_id
};
  
struct OutputNodeInfo {
  std::string node_name;
  NodePtr cur_node;
  size_t in_data_anchor_id; // 输出节点输入anchor_id
  size_t out_data_anchor_id; // 本节点的输出anchor id
};

struct NodeIoInfo {
  std::string node_name;
  NodePtr cur_node;
  std::vector<InputNodeInfo> input_nodes_info;
  std::vector<std::vector<OutputNodeInfo>> output_nodes_info;
};

class SuperKernelPass : public GraphPass {
 public:
  SuperKernelPass() {}

  virtual ~SuperKernelPass() {}

  Status Run(ge::ComputeGraphPtr graph) override;

 private:
  Status SelectFusionScope(const ComputeGraph::Vistor<NodePtr> &all_nodes,
                           std::unordered_map<std::string, std::vector<NodePtr>> &super_nodes_,
                           std::unordered_map<std::string, std::vector<size_t>> &super_nodes_id);
};

class SuperKernelScope {
public:
  SuperKernelScope() {}
  virtual ~SuperKernelScope() {}
  
  Status Init(const std::string &name, const std::vector<NodePtr> &sk_nodes, size_t topo_begin_index);
  
  Status MergeSuperKernelsToSubgraph();

  size_t GetScopeNodeSize();
  
private:
  Status GetSuperNodesIoInfo();

  Status GetSkNodeLinkInfo();

  NodePtr ConstructSkNode();
  
  Status ConstructSubgraph();

  Status LinkSkInputNode();

  Status LinkSkOutputNode(NodePtr inner_netoutput_node);

  Status LinkInnerNodes(NodePtr inner_netoutput_node);

  NodePtr ConstructInnerOutputNode();

  std::vector<NodePtr> super_nodes_;
  std::set<std::string> super_nodes_set_;
  std::unordered_map<std::string, NodeIoInfo> super_nodes_info_;
  std::string super_scope_name_;
  NodePtr super_node_;
  std::vector<std::pair<NodePtr, size_t>> merge_node_input_vec_;
  std::vector<std::vector<std::pair<NodePtr, size_t>>> merge_node_output_vec_;
  std::map<std::string, std::vector<std::pair<size_t, size_t>>> out_nodes_order_;
  std::map<std::string, NodePtr> newNodeMap_;
  ComputeGraphPtr origin_graph_;
  ComputeGraphPtr sub_graph_;
  size_t topo_begin_id_;
};

}  // namespace ge
#endif  // GE_GRAPH_PASSES_SUPER_KERNEL_PASS_H_
