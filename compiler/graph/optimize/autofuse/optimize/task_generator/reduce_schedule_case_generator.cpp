/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <queue>
#include "graph/utils/graph_utils.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "ascir_utils.h"
#include "ascir_ops_utils.h"
#include "ascir_ops.h"
#include "schedule_utils.h"
#include "reduce_schedule_case_generator.h"

#include "flow_graph/process_point.h"
#include "register/op_def_factory.h"

namespace optimize {
namespace {
std::string GetNewNodeName(const ge::AscNodePtr &src_node, const ge::AscNodePtr &dst_node, const std::string& type) {
  return src_node->GetName() + "_to_" + dst_node->GetName() + "_" + type;
}

}

Status ReducePartitionCaseGenerator::Generate(ascir::HintGraph &graph,
                                              std::vector<ascir::ImplGraph> &graphs,
                                              std::vector<std::string> &score_functions) {
  if (!HasReduce(graph)) {
    return ge::GRAPH_SUCCESS;
  }
  ascir::ImplGraph optimize_graph(graph.GetName().c_str());
  optimize_graph.CopyFrom(graph);

  // 以多输出节点为起点遍历，找环路的终点：如有环路则返回终点的列表
  std::vector<std::pair<ge::AscNodePtr, ge::AscNodePtr>> loop_start_end;
  for (auto node : optimize_graph.GetAllNodes()) {
    if (node->GetOutNodes().size() <= 1UL) {
      continue;
    }
    std::vector<ge::AscNodePtr> loop_ends;
    FindLoop(node, loop_ends);
    for (const auto& end : loop_ends) {
      loop_start_end.emplace_back(node, end);
    }
  }

  // 遍历环路起点到终点的路径，如果有遍历到reduce节点，则判断为norm接口，需要切开
  for (auto it = loop_start_end.begin(); it != loop_start_end.end(); ) {
    if (IsNorm(*it)) {
      ++it;
    } else {
      it = loop_start_end.erase(it);
    }
  }

  // reduce 后融合切分
  GE_CHK_STATUS_RET(ReducePartitionPostFusion(optimize_graph));

  // 按照前面获取的环路起点、终点，进行norm的切分
  GE_CHK_STATUS_RET(PartitionNorm(optimize_graph, loop_start_end));

  if (partition) {
    graphs.emplace_back(optimize_graph);
    score_functions.resize(graphs.size());
  }
  return ge::GRAPH_SUCCESS;
}

Status ReducePartitionCaseGenerator::ReducePartitionPostFusion(ascir::ImplGraph &impl_graph) {
  for (auto node : impl_graph.GetAllNodes()) {
    if (ScheduleUtils::IsReduce(node)) {
      if (IsReduceCastStore(node)) {
        continue;
      }
      ge::AscNodePtr out_node = std::dynamic_pointer_cast<ge::AscNode>(node->GetOutNodes().at(0UL));
      GE_CHK_STATUS_RET(PartitionByNode(node, out_node, impl_graph));
    }
  }
  return ge::GRAPH_SUCCESS;
}

bool ReducePartitionCaseGenerator::IsReduceCastStore(const ge::AscNodePtr &reduce_node) {
  const std::shared_ptr<ge::Node> reduce_output_node = reduce_node->GetOutNodes().at(0UL);
  GE_CHECK_NOTNULL(reduce_output_node);
  if (ge::ops::IsOps<ge::ascir_op::Store>(reduce_output_node)) {
    return true;
  }
  if (!ge::ops::IsOps<ge::ascir_op::Cast>(reduce_output_node)) {
    return false;
  }
  const std::shared_ptr<ge::Node> cast_output_node = reduce_output_node->GetOutNodes().at(0UL);
  GE_CHECK_NOTNULL(cast_output_node);
  if (!ge::ops::IsOps<ge::ascir_op::Store>(cast_output_node)) {
    return false;
  }
  return true;
}

Status ReducePartitionCaseGenerator::PartitionByNode(ge::AscNodePtr &src_node, ge::AscNodePtr &dst_node,
                                                     ascir::ImplGraph &impl_graph) {
  partition = true;
  if (ScheduleUtils::IsLoad(src_node)) {
    return PartitionLoad(src_node, dst_node, impl_graph);
  }
  ge::ascir_op::Workspace workspace_pre(GetNewNodeName(src_node, dst_node, "Workspace").c_str());
  ge::ascir_op::Workspace workspace_post(GetNewNodeName(src_node, dst_node, "Workspace").c_str());
  ge::ascir_op::Load load(GetNewNodeName(src_node, dst_node, "Load").c_str());
  ge::ascir_op::Store store(GetNewNodeName(src_node, dst_node, "Store").c_str());
  auto workspace_pre_node = impl_graph.AddNode(workspace_pre);
  auto workspace_post_node = impl_graph.AddNode(workspace_post);
  auto load_node = impl_graph.AddNode(load);
  auto store_node = impl_graph.AddNode(store);
  GE_CHK_STATUS_RET(DoCopyAscNodeTensorAttr(src_node, load_node));
  GE_CHK_STATUS_RET(DoCopyAscNodeTensorAttr(src_node, store_node));

  for (const auto &out_anchor : src_node->GetAllOutDataAnchors()) {
    GE_CHK_BOOL_EXEC(out_anchor != nullptr,
                     REPORT_INNER_ERROR("E18888", "out data anchor is null, node:%s.", src_node->GetName().c_str());
                     return ge::GRAPH_FAILED, "[Check][Param] Out data anchor is null, node:%s", src_node->GetName().c_str());
    for (const auto &peer_in_anchor : out_anchor->GetPeerInDataAnchors()) {
      GE_CHECK_NOTNULL(peer_in_anchor);
      GE_CHK_BOOL_EXEC(peer_in_anchor->GetOwnerNodeBarePtr() != nullptr,
                       REPORT_INNER_ERROR("E18888", "Peer in node:%s is null", src_node->GetName().c_str());
                       return ge::GRAPH_FAILED, "Peer in node:%s is null", src_node->GetName().c_str());
      if (peer_in_anchor->GetOwnerNodeBarePtr()->GetName() == dst_node->GetName()) {
        // remove src->dst
        GE_CHK_STATUS_RET(ge::GraphUtils::RemoveEdge(src_node->GetOutAnchor(out_anchor->GetIdx()),
                                                     dst_node->GetInAnchor(peer_in_anchor->GetIdx())));
        // add src->store->workspace_pre_node
        GE_CHK_STATUS_RET(ge::GraphUtils::AddEdge(src_node->GetOutAnchor(out_anchor->GetIdx()),
                                                  store_node->GetInAnchor(0UL)));
        GE_CHK_STATUS_RET(ge::GraphUtils::AddEdge(store_node->GetOutAnchor(0UL),
                                                  workspace_pre_node->GetInAnchor(0UL)));
        // add workspace_post_node->load->dst
        GE_CHK_STATUS_RET(ge::GraphUtils::AddEdge(workspace_post_node->GetOutAnchor(0UL),
                                                  load_node->GetInAnchor(0UL)));
        GE_CHK_STATUS_RET(ge::GraphUtils::AddEdge(load_node->GetOutAnchor(0UL),
                                                  dst_node->GetInAnchor(peer_in_anchor->GetIdx())));
        return ge::GRAPH_SUCCESS;
      }
    }
  }
  return ge::GRAPH_FAILED;
}

Status ReducePartitionCaseGenerator::PartitionLoad(ge::AscNodePtr &src_node, ge::AscNodePtr &dst_node,
                                                   ascir::ImplGraph &impl_graph) {
  auto load_input_node = src_node->GetInNodes().at(0UL);
  auto load_input_asc_node = std::dynamic_pointer_cast<ge::AscNode>(load_input_node);
  GE_ASSERT_TRUE(ge::ops::IsOps<ge::ascir_op::Data>(load_input_asc_node));
  ge::ascir_op::Data data(("copy_from_" + load_input_asc_node->GetName()).c_str());
  ge::ascir_op::Load load(("copy_from_" + src_node->GetName()).c_str());

  auto data_node = impl_graph.AddNode(data);
  auto load_node = impl_graph.AddNode(load);
  DoCopyAscNodeTensorAttr(load_input_asc_node, data_node);
  DoCopyAscNodeTensorAttr(src_node, load_node);
  for (const auto &out_anchor : src_node->GetAllOutDataAnchors()) {
    GE_CHK_BOOL_EXEC(out_anchor != nullptr,
                     REPORT_INNER_ERROR("E18888", "out data anchor is null, node:%s.", src_node->GetName().c_str());
                     return ge::GRAPH_FAILED, "[Check][Param] Out data anchor is null, node:%s", src_node->GetName().c_str());
    for (const auto &peer_in_anchor : out_anchor->GetPeerInDataAnchors()) {
      GE_CHECK_NOTNULL(peer_in_anchor);
      GE_CHK_BOOL_EXEC(peer_in_anchor->GetOwnerNodeBarePtr() != nullptr,
                       REPORT_INNER_ERROR("E18888", "Peer in node:%s is null", src_node->GetName().c_str());
                       return ge::GRAPH_FAILED, "Peer in node:%s is null", src_node->GetName().c_str());
      if (peer_in_anchor->GetOwnerNodeBarePtr()->GetName() == dst_node->GetName()) {
        // remove load->dst
        GE_CHK_STATUS_RET(ge::GraphUtils::RemoveEdge(src_node->GetOutAnchor(out_anchor->GetIdx()),
                                                     dst_node->GetInAnchor(peer_in_anchor->GetIdx())));
        // add new_data->new_load->dst
        GE_CHK_STATUS_RET(ge::GraphUtils::AddEdge(data_node->GetOutAnchor(0UL),
                                                  load_node->GetInAnchor(0UL)));
        GE_CHK_STATUS_RET(ge::GraphUtils::AddEdge(load_node->GetOutAnchor(0UL),
                                                  dst_node->GetInAnchor(peer_in_anchor->GetIdx())));
        return ge::GRAPH_SUCCESS;
      }
    }
  }
  return ge::GRAPH_SUCCESS;
}

Status ReducePartitionCaseGenerator::DoCopyAscNodeTensorAttr(const ge::AscNodePtr &src_node, ge::AscNodePtr &dst_node) {
  auto op_desc = dst_node->GetOpDesc();
  auto dst_asc_node_attr = op_desc->GetOrCreateAttrsGroup<ge::AscNodeAttr>();
  auto src_asc_node_attr = src_node->GetOpDesc()->GetOrCreateAttrsGroup<ge::AscNodeAttr>();
  if (src_asc_node_attr != nullptr && dst_asc_node_attr != nullptr) {
    dst_asc_node_attr->sched = src_asc_node_attr->sched;
    if (src_asc_node_attr->ir_attr) {
      dst_asc_node_attr->ir_attr = src_asc_node_attr->ir_attr->Clone();
    }
  }
  for (size_t i = 0U; i < src_node->outputs().size(); i++) {
    GE_CHECK_NOTNULL(op_desc->MutableOutputDesc(i));
    auto tensor_attr_group = op_desc->MutableOutputDesc(i)->GetOrCreateAttrsGroup<ge::AscTensorAttr>();
    GE_CHECK_NOTNULL(tensor_attr_group);
    const auto &output_attr = src_node->outputs[i].attr;
    tensor_attr_group->dtype = static_cast<ge::DataType>(output_attr.dtype);
    tensor_attr_group->axis = output_attr.axis;
    tensor_attr_group->repeats = output_attr.repeats;
    tensor_attr_group->strides = output_attr.strides;
  }
  return ge::SUCCESS;
}

bool ReducePartitionCaseGenerator::IsInputNodePartitoned(const std::shared_ptr<ge::Node>& start, const std::shared_ptr<ge::Node>& node) {
  // 向前找 start 节点，如找到则未经过切分，到根节点未找到则已切分或不需要切分
  if (node == start) {
    return false;
  }
  bool partitoned = true;
  if (node->GetInNodes().empty()) {
    return partitoned;
  }
  for (const auto& in_node : node->GetInNodes()) {
    partitoned = partitoned && IsInputNodePartitoned(start, in_node);
  }
  return partitoned;
}

Status ReducePartitionCaseGenerator::FindLoop(const ge::AscNodePtr &start, std::vector<ge::AscNodePtr> &ends) {
  std::set<ge::NodePtr> visited{start};
  std::list<ge::NodePtr> next_nodes{start};
  while (!next_nodes.empty()) {
    const auto node = next_nodes.front();
    next_nodes.pop_front();
    for (auto &out_node : node->GetOutDataNodes()) {
      if (visited.find(out_node) == visited.cend()) {
        next_nodes.emplace_back(out_node);
        visited.emplace(out_node);
      }
      else {
        auto asc_node = std::dynamic_pointer_cast<ge::AscNode>(out_node);
        ends.emplace_back(asc_node);
      }
    }
  }
  return ge::GRAPH_SUCCESS;
}

void ReducePartitionCaseGenerator::FindAllPathNode(const ge::AscNodePtr& start, const ge::AscNodePtr& end,
                                                   std::vector<ge::AscNodePtr> &path, std::vector<ge::AscNodePtr> &all_path_nodes) {
  // 需保证图为有向无环图
  path.emplace_back(start);
  if (start == end) {
    for (const auto node : path) {
      all_path_nodes.emplace_back(node);
    }
  }
  for (const auto& out_node : start->GetOutNodes()) {
    const auto asc_node = std::dynamic_pointer_cast<ge::AscNode>(out_node);
    FindAllPathNode(asc_node, end, path, all_path_nodes);
  }
  path.pop_back();
}

bool ReducePartitionCaseGenerator::IsNorm(std::pair<ge::AscNodePtr, ge::AscNodePtr> &loop) {
  std::vector<ge::AscNodePtr> path;
  std::vector<ge::AscNodePtr> all_path_nodes;
  FindAllPathNode(loop.first, loop.second, path, all_path_nodes);
  for (const auto& node : all_path_nodes) {
    if (ScheduleUtils::IsReduce(node)) {
      return true;
    }
  }
  return false;
}

Status ReducePartitionCaseGenerator::PartitionNorm(ascir::ImplGraph &impl_graph, std::vector<std::pair<ge::AscNodePtr,
                                                   ge::AscNodePtr>> &loop_start_end) {
  for (auto loop : loop_start_end) {
    for (auto &in_node : loop.second->GetInNodes()) {
      if(IsInputNodePartitoned(loop.first, in_node)) {
        continue;
      }
      ge::AscNodePtr src_node = std::dynamic_pointer_cast<ge::AscNode>(in_node);
      GE_CHK_STATUS_RET(PartitionByNode(src_node, loop.second, impl_graph));
    }
  }
  return ge::GRAPH_SUCCESS;
}

bool ReducePartitionCaseGenerator::HasReduce(const ascir::ImplGraph &impl_graph) {
  for (const auto &node : impl_graph.GetAllNodes()) {
    if (ScheduleUtils::IsReduce(node)) {
      return true;
    }
  }
  return false;
}
}