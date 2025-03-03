/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/passes/feature/super_kernel_pass.h"
#include <set>
#include <memory>
#include <string>

#include "framework/common/debug/log.h"
#include "framework/common/debug/ge_log.h"
#include "common/plugin/ge_util.h"
#include "framework/common/debug/ge_log.h"
#include "graph/anchor.h"
#include "common/omg_util.h"
#include "external/graph/graph.h"
#include "graph/node.h"
#include "graph/passes/pass_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "runtime/mem.h"
#include "graph/manager/graph_var_manager.h"
#include "graph/ge_context.h"
#include "common/checker.h"

namespace ge {
namespace {
  const std::string super_scope_key = "_super_kernel_scope";
}
Status SuperKernelPass::Run(ge::ComputeGraphPtr graph) {
  GE_CHECK_NOTNULL(graph);
  GELOGI("SuperKernelPass start graph is [%s]", graph->GetName().c_str());
  auto root_graph = GraphUtils::FindRootGraph(graph);
  GE_ASSERT_NOTNULL(root_graph);
  if (root_graph->GetGraphUnknownFlag()) {
    GELOGI("SuperKernelPass only support static graph[%s]", root_graph->GetName().c_str());
    return SUCCESS;
  }
  // 先找出所有的scope的节点
  std::unordered_map<std::string, std::vector<NodePtr>> super_nodes;
  std::unordered_map<std::string, std::vector<size_t>> super_nodes_id;
  auto all_nodes = graph->GetDirectNode();
  for (size_t i = 0; i < all_nodes.size(); ++i) {
    auto node = all_nodes.at(i);
    GE_ASSERT_NOTNULL(node);
    auto op_desc = node->GetOpDescBarePtr();
    GE_ASSERT_NOTNULL(op_desc);
    std::string super_scope_name;
    if (!AttrUtils::GetStr(op_desc, super_scope_key, super_scope_name)) {
      continue;
    }
    GELOGI("find super kernel sub op %s(%s), super_scope_name %s",
        op_desc->GetNamePtr(), op_desc->GetTypePtr(), super_scope_name.c_str());
    super_nodes[super_scope_name].emplace_back(node);
    super_nodes_id[super_scope_name].emplace_back(i);
  }

  // 对每个scope进行校验，是否能融合，执行序列不连续的都不融合
  GE_ASSERT_SUCCESS(SelectFusionScope(all_nodes, super_nodes, super_nodes_id));
 
  // 对每个scope进行合并
  size_t cur_nodes_size = root_graph->GetAllNodesSize();
  for (auto &super_ops_it : super_nodes) {
    SuperKernelScope kerne_scope;
    GE_ASSERT_SUCCESS(kerne_scope.Init(super_ops_it.first, super_ops_it.second, cur_nodes_size));
    GE_ASSERT_SUCCESS(kerne_scope.MergeSuperKernelsToSubgraph());
    cur_nodes_size += kerne_scope.GetScopeNodeSize();
  }
  return ge::SUCCESS;
}

Status SuperKernelPass::SelectFusionScope(const ComputeGraph::Vistor<NodePtr> &all_nodes,
                                    std::unordered_map<std::string, std::vector<NodePtr>> &super_nodes,
                                    std::unordered_map<std::string, std::vector<size_t>> &super_nodes_id) {
  std::vector<std::string> no_fusion_scope;
  for (auto &super_ops_it : super_nodes) {
    GE_ASSERT_TRUE(super_ops_it.second.size() > 1);
    auto cur_scope_str = super_ops_it.first;
    // 校验执行序列
    int64_t target_stream_id = super_ops_it.second[0]->GetOpDesc()->GetStreamId();
    auto it = super_nodes_id.find(cur_scope_str);
    GE_ASSERT_TRUE(it != super_nodes_id.end());
    auto begin_id = it->second[0];
    size_t cur_sub_nodes_size = it->second.size();
    auto end_id = it->second[cur_sub_nodes_size - 1];
    GELOGI("start to verify %s from %zu to %zu, target_stream_id %ld",
           cur_scope_str.c_str(), begin_id, end_id, target_stream_id);
    for (size_t i = begin_id; i <= end_id; ++i) {
      auto cur_node = all_nodes.at(i);
      GE_ASSERT_NOTNULL(cur_node);
      // CMO is control edge, need to ignore
      bool ignore_node_type = ((cur_node->GetType() == ge::CONSTANT) ||
                               (cur_node->GetType() == ge::CONSTANTOP) ||
                               (cur_node->GetType() == ge::CONSTPLACEHOLDER) ||
                               (cur_node->GetType() == "Cmo"));
      if (ignore_node_type) {
        continue;
      }
      int64_t cur_stream_id = cur_node->GetOpDesc()->GetStreamId();
      std::string super_scope_name;
      (void)AttrUtils::GetStr(cur_node->GetOpDesc(), super_scope_key, super_scope_name);
      if ((cur_stream_id != target_stream_id) || (super_scope_name != cur_scope_str)) {
        GELOGI("node %s stream id %ld is not equal target stream id %ld, or scope %s is not equal %s, can not fusion",
            cur_node->GetNamePtr(), cur_stream_id, target_stream_id, super_scope_name.c_str(), cur_scope_str.c_str());
        no_fusion_scope.emplace_back(cur_scope_str);
        continue;
      }
    }
  }
  // 删除不能融合的
  for (const auto &scope : no_fusion_scope) {
    (void)super_nodes.erase(scope);
    (void)super_nodes_id.erase(scope);
  }
  return SUCCESS;
}

Status SuperKernelScope::Init(const std::string &name, const std::vector<NodePtr> &sk_nodes, size_t topo_begin_index) {
  super_nodes_ = sk_nodes;
  // to ensure topo id not repeat
  topo_begin_id_ = topo_begin_index;
  for (const auto &sub_node : super_nodes_) {
    super_nodes_set_.insert(sub_node->GetName());
  }
  super_scope_name_ = name;
  origin_graph_ = super_nodes_[0]->GetOwnerComputeGraph();
  GELOGI("start to process scope %s, topo begin id is %zu", super_scope_name_.c_str(), topo_begin_id_);
  GE_ASSERT_NOTNULL(origin_graph_);
  return SUCCESS;
}

Status SuperKernelScope::GetSuperNodesIoInfo() {
  // 得到所有节点的输入输出连边关系
  for (const auto &node : super_nodes_) {
    ge::AttrUtils::SetBool(node->GetOpDesc(), ATTR_NAME_NOTASK, true);
    NodeIoInfo cur_node_info;
    cur_node_info.node_name = node->GetName();
    cur_node_info.cur_node = node;
    // 获取输入信息
    for (const auto &in_data_anchor : node->GetAllInDataAnchorsPtr()) {
      InputNodeInfo cur_input_node_info;
      GE_ASSERT_NOTNULL(in_data_anchor);
      cur_input_node_info.in_data_anchor_id = in_data_anchor->GetIdx();
      auto input_out_data_anchor = in_data_anchor->GetPeerOutAnchor();
      if (input_out_data_anchor == nullptr) {
        continue;
      }
      cur_input_node_info.out_data_anchor_id = input_out_data_anchor->GetIdx();
      cur_input_node_info.cur_node = input_out_data_anchor->GetOwnerNode();
      GE_ASSERT_NOTNULL(cur_input_node_info.cur_node);
      cur_input_node_info.node_name = input_out_data_anchor->GetOwnerNode()->GetName();

      GELOGI("super node %s input %zu link node %s output %zu",
        node->GetNamePtr(), cur_input_node_info.in_data_anchor_id,
        cur_input_node_info.node_name.c_str(), cur_input_node_info.out_data_anchor_id);
      cur_node_info.input_nodes_info.emplace_back(cur_input_node_info);
    }

    for (const auto &out_data_anchor : node->GetAllOutDataAnchorsPtr()) {
      std::vector<OutputNodeInfo> cur_output_nodes_info;
      GE_ASSERT_NOTNULL(out_data_anchor);
      for (const auto &peer_in_anchor : out_data_anchor->GetPeerInDataAnchors()) {
        if (peer_in_anchor == nullptr) {
          continue;
        }
        OutputNodeInfo cur_out_node_info;
        cur_out_node_info.out_data_anchor_id = out_data_anchor->GetIdx();
        cur_out_node_info.in_data_anchor_id = peer_in_anchor->GetIdx();
        auto out_node = peer_in_anchor->GetOwnerNode();
        GE_ASSERT_NOTNULL(out_node);
        cur_out_node_info.node_name = out_node->GetName();
        cur_out_node_info.cur_node = out_node;
        cur_output_nodes_info.emplace_back(cur_out_node_info);
        GELOGI("super node %s output %zu link node %s input %zu",
          node->GetNamePtr(), cur_out_node_info.out_data_anchor_id,
          cur_out_node_info.node_name.c_str(), cur_out_node_info.in_data_anchor_id);
      }
      cur_node_info.output_nodes_info.emplace_back(cur_output_nodes_info);
    }
    super_nodes_info_[node->GetName()] = cur_node_info;
  }
  return SUCCESS;
}

Status SuperKernelScope::GetSkNodeLinkInfo() {
  for (auto &super_node_info_it : super_nodes_info_) {
    for (const auto &input_node_info : super_node_info_it.second.input_nodes_info) {
      if (super_nodes_set_.find(input_node_info.node_name) == super_nodes_set_.end()) {
        merge_node_input_vec_.emplace_back(std::make_pair(input_node_info.cur_node, input_node_info.out_data_anchor_id));
        GELOGI("find node %s output %zu should link merge node",
          input_node_info.cur_node->GetNamePtr(), input_node_info.out_data_anchor_id);
      }
    }
    for (const auto &output_nodes_info : super_node_info_it.second.output_nodes_info) {
      std::vector<std::pair<NodePtr, size_t>> tmp_out_node_info;
      for (const auto &output_node_info : output_nodes_info) {
        if (super_nodes_set_.find(output_node_info.node_name) == super_nodes_set_.end()) {
          tmp_out_node_info.emplace_back(std::make_pair(output_node_info.cur_node, output_node_info.in_data_anchor_id));
          GELOGI("find merge node should link node %s input %zu, current linked node %s",
            output_node_info.cur_node->GetNamePtr(), output_node_info.in_data_anchor_id,
            super_node_info_it.second.node_name.c_str());
        }
      }
      if (tmp_out_node_info.empty()) {
        continue;
      }
      merge_node_output_vec_.emplace_back(tmp_out_node_info);
      size_t parent_index = merge_node_output_vec_.size() - 1;
      size_t out_data_anchor_id = output_nodes_info[0].out_data_anchor_id;
      GELOGI("find node %s is sub_graph output node out_index %zu, parent_index %zu",
              super_node_info_it.second.node_name.c_str(), out_data_anchor_id, parent_index);
      out_nodes_order_[super_node_info_it.second.node_name].emplace_back(std::make_pair(parent_index, out_data_anchor_id));
    }
  }
  return SUCCESS;
}

NodePtr SuperKernelScope::ConstructSkNode() {
  static size_t name_index = 0;
  std::string super_node_name = "super_kernel_" + to_string(name_index);
  ++name_index;
  OpDescBuilder op_builder(super_node_name, "SuperKernel");
  uint32_t input_num = merge_node_input_vec_.size();
  op_builder.AddDynamicInput("args", input_num);
  uint32_t output_num = merge_node_output_vec_.size();
  op_builder.AddDynamicOutput("output", output_num);
  auto super_op_desc = op_builder.Build();
  GE_ASSERT_NOTNULL(super_op_desc);
  // set some aicore op attr
  super_op_desc->SetOpKernelLibName("AIcoreEngine");
  int64_t imply_type = 6;
  AttrUtils::SetInt(super_op_desc, "_fe_imply_type", imply_type);
  AttrUtils::SetInt(super_op_desc, "imply_type", 1);
  super_op_desc->SetId(super_nodes_[0]->GetOpDesc()->GetId());
  // should set super kernel stream id as this pass is after stream allocator
  super_op_desc->SetStreamId(super_nodes_[0]->GetOpDesc()->GetStreamId());
  // 需要使用insertnode，插在super_ops第一个后面，super_ops后边会删除，这样保证superkernel节点在图中的顺序
  return origin_graph_->InsertNode(super_nodes_[0], super_op_desc);
}

Status SuperKernelScope::ConstructSubgraph() {
  auto super_op_desc = super_node_->GetOpDesc();
  static size_t name_index = 0;
  std::string sub_graph_name = "super_kernel_sub_graph" + to_string(name_index);
  sub_graph_ = MakeShared<ComputeGraph>(sub_graph_name);
  GE_ASSERT_NOTNULL(sub_graph_);
  sub_graph_->SetParentNode(super_node_);
  GELOGI("construct super kernel sub graph %s successfully", sub_graph_->GetName().c_str());
  return SUCCESS;
}

Status SuperKernelScope::LinkSkInputNode() {
  // 连接父节点输入并更新newNodeMap_
  auto super_op_desc = super_node_->GetOpDesc();
  for (size_t id = 0; id < merge_node_input_vec_.size(); ++id) {
    auto in_node = merge_node_input_vec_[id].first;
    auto output_idx = merge_node_input_vec_[id].second;
    auto in_node_output_tensordesc = in_node->GetOpDesc()->GetOutputDesc(output_idx);
    super_op_desc->UpdateInputDesc(id, in_node_output_tensordesc);
    GELOGI("link in node %s %zu to node %s %zu",
           in_node->GetNamePtr(), output_idx, super_node_->GetNamePtr(), id);
    GE_ASSERT_SUCCESS(GraphUtils::AddEdge(in_node->GetOutDataAnchor(output_idx), super_node_->GetInDataAnchor(id)));
    std::string data_node_name = sub_graph_->GetName() + "_innerdata_" + to_string(id);
    auto data_op_desc = MakeShared<OpDesc>(data_node_name, ge::DATA);
    GE_ASSERT_NOTNULL(data_op_desc);
    GE_ASSERT_SUCCESS(data_op_desc->AddInputDesc(in_node_output_tensordesc));
    GE_ASSERT_SUCCESS(data_op_desc->AddOutputDesc(in_node_output_tensordesc));
    GE_ASSERT_TRUE(AttrUtils::SetInt(data_op_desc, ATTR_NAME_PARENT_NODE_INDEX, id));
    auto inner_data_node = sub_graph_->AddNode(data_op_desc);
    GE_ASSERT_NOTNULL(inner_data_node);
    newNodeMap_[in_node->GetName()] = inner_data_node;
    GELOGI("mapping origin node %s inner node %s", in_node->GetNamePtr(), inner_data_node->GetNamePtr());
  }
  return SUCCESS;
}

Status SuperKernelScope::LinkSkOutputNode(NodePtr inner_netoutput_node) {
  for (size_t i = 0; i < merge_node_output_vec_.size(); ++i) {
    for (auto &out_lin_node_index : merge_node_output_vec_[i]) {
      auto dst_node = out_lin_node_index.first;
      auto dst_in_data_anchor_id = out_lin_node_index.second;
      super_node_->GetOpDesc()->UpdateOutputDesc(i, dst_node->GetOpDesc()->GetInputDesc(dst_in_data_anchor_id));
      GELOGI("link input node %s %zu to node %s %zu",
             super_node_->GetNamePtr(), i, dst_node->GetNamePtr(), dst_in_data_anchor_id);
      GE_ASSERT_SUCCESS(GraphUtils::AddEdge(super_node_->GetOutDataAnchor(i),
                                            dst_node->GetInDataAnchor(dst_in_data_anchor_id)));
      inner_netoutput_node->GetOpDesc()->UpdateInputDesc(i, dst_node->GetOpDesc()->GetInputDesc(dst_in_data_anchor_id));
      newNodeMap_[dst_node->GetName()] = inner_netoutput_node;
      GELOGI("mapping origin node %s inner node %s", dst_node->GetNamePtr(), inner_netoutput_node->GetNamePtr());
    }
  }
  return SUCCESS;
}

Status SuperKernelScope::LinkInnerNodes(NodePtr inner_netoutput_node) {
  for (auto &super_node_info_it : super_nodes_info_) {
    auto it = newNodeMap_.find(super_node_info_it.second.node_name);
    GE_ASSERT_TRUE(it != newNodeMap_.end());
    super_node_info_it.second.cur_node = it->second;
    for (auto &input_node_info : super_node_info_it.second.input_nodes_info) {
      it = newNodeMap_.find(input_node_info.node_name);
      GE_ASSERT_TRUE(it != newNodeMap_.end());
      input_node_info.cur_node = it->second;
      if (input_node_info.cur_node->GetType() == ge::DATA) {
        input_node_info.out_data_anchor_id = 0;
      }
      GELOGI("link node %s output %zu to node %s input %zu",
             input_node_info.cur_node->GetNamePtr(), input_node_info.out_data_anchor_id,
             super_node_info_it.second.cur_node->GetNamePtr(), input_node_info.in_data_anchor_id);
      GE_ASSERT_SUCCESS(GraphUtils::AddEdge(
          input_node_info.cur_node->GetOutDataAnchor(input_node_info.out_data_anchor_id),
          super_node_info_it.second.cur_node->GetInDataAnchor(input_node_info.in_data_anchor_id)));
    }
  }

  // 连接子图内部netoutput节点
  for (const auto &ele : out_nodes_order_) {
    auto it = newNodeMap_.find(ele.first);
    GE_ASSERT_TRUE(it != newNodeMap_.end());
    auto &out_nodes = ele.second;
    for (const auto &out_node : out_nodes) {
      size_t parent_id = out_node.first;
      size_t out_data_anchor_id = out_node.second;
      GELOGI("link node %s output %zu to node %s input %zu", it->second->GetNamePtr(), out_data_anchor_id,
             inner_netoutput_node->GetNamePtr(), parent_id);
      GE_ASSERT_SUCCESS(GraphUtils::AddEdge(it->second->GetOutDataAnchor(out_data_anchor_id),
                                            inner_netoutput_node->GetInDataAnchor(parent_id)));
      GE_ASSERT_TRUE(AttrUtils::SetInt(inner_netoutput_node->GetOpDesc()->MutableInputDesc(parent_id),
                                       ATTR_NAME_PARENT_NODE_INDEX, parent_id));
    }
  }
  return SUCCESS;
}

NodePtr SuperKernelScope::ConstructInnerOutputNode() {
  std::string netoutput_node_name = sub_graph_->GetName() + "_inner_netoutput";
  auto netoutput_op_desc = MakeShared<OpDesc>(netoutput_node_name, ge::NETOUTPUT);
  for (size_t i = 0; i < merge_node_output_vec_.size(); ++i) {
    netoutput_op_desc->AddInputDesc(GeTensorDesc());
  }
  // 必须构造好inputdesc占位才能addnode生成node，否则会没有输入anchor
  return sub_graph_->AddNode(netoutput_op_desc);
}

Status SuperKernelScope::MergeSuperKernelsToSubgraph() {
  // 得到所有节点的输入输出连边关系
  GE_ASSERT_SUCCESS(GetSuperNodesIoInfo());

  // 获取父节点的需要连接的连边关系
  GE_ASSERT_SUCCESS(GetSkNodeLinkInfo());

  // 构造SuperKernel节点和子图
  super_node_ = ConstructSkNode();
  GE_ASSERT_NOTNULL(super_node_);
  GE_ASSERT_SUCCESS(ConstructSubgraph());

  // 主图断边并生成子图内节点
  for (const auto &super_sub_node : super_nodes_) {
    NodeUtils::UnlinkAll(*super_sub_node);
    GraphUtils::RemoveNodeWithoutRelink(origin_graph_, super_sub_node);
    auto inner_super_node = sub_graph_->AddNode(super_sub_node->GetOpDesc());
    GE_ASSERT_NOTNULL(inner_super_node);
    newNodeMap_[inner_super_node->GetName()] = inner_super_node;
  }

  GE_ASSERT_SUCCESS(LinkSkInputNode());
  auto inner_netoutput_node = ConstructInnerOutputNode();
  GE_ASSERT_NOTNULL(inner_netoutput_node);
  GE_ASSERT_SUCCESS(LinkSkOutputNode(inner_netoutput_node));
  GE_ASSERT_SUCCESS(LinkInnerNodes(inner_netoutput_node));
  //  不对子图做拓扑排序，仅仅更新id，防止与原图id重复
  for (auto &sub_node : sub_graph_->GetAllNodesPtr()) {
    sub_node->GetOpDescBarePtr()->SetId(topo_begin_id_);
    ++topo_begin_id_;
  }
  GE_DUMP(sub_graph_, sub_graph_->GetName());
  super_node_->GetOpDesc()->SetExtAttr("_sk_sub_graph", sub_graph_);
  return SUCCESS;
}

size_t SuperKernelScope::GetScopeNodeSize() {
  return (sub_graph_ != nullptr) ? sub_graph_->GetDirectNodesSize() : 0;
}
}  // namespace ge
