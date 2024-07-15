/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/build/memory/node_mem_deps_analyzer.h"
#include <stack>
#include "graph/build/memory/block_mem_assigner.h"
#include "graph/debug/ge_attr_define.h"
#include "common/checker.h"

namespace ge {
namespace {
bool IsOutContinuous(const NodePtr &cur_node) {
  bool is_continuous = false;
  // 无需关注执行结果，没有该属性相当于false
  (void)ge::AttrUtils::GetBool(cur_node->GetOpDesc(), ATTR_NAME_CONTINUOUS_OUTPUT, is_continuous);
  if (is_continuous) {
    return true;
  }
  (void)ge::AttrUtils::GetBool(cur_node->GetOpDesc(), ATTR_NAME_NOPADDING_CONTINUOUS_OUTPUT, is_continuous);
  return is_continuous;
}

bool IsInputContinuous(const NodePtr &cur_node) {
  bool is_continuous = false;
  (void)ge::AttrUtils::GetBool(cur_node->GetOpDesc(), ATTR_NAME_NOPADDING_CONTINUOUS_INPUT, is_continuous);
  if (is_continuous) {
    return true;
  }
  (void)ge::AttrUtils::GetBool(cur_node->GetOpDesc(), ATTR_NAME_CONTINUOUS_INPUT, is_continuous);
  return is_continuous;
}

int64_t GetTopoId(const NodePtr &node) {
  return node->GetOpDescBarePtr()->GetId();
}

int64_t GetTopoId(const ge::Node *node) {
  return node->GetOpDescBarePtr()->GetId();
}
}

bool NodeMemDepsAnalyzer::CanAReuseBOutMem(const ge::Node *a, const ge::Node *b, uint32_t output_index) const {
  if (!init_flag) {
    GELOGE(ge::FAILED, "node memory dependency analyzer is not inited.");
    return false;
  }
  if ((a == nullptr) || (b == nullptr) || (b->GetOutDataAnchor(output_index) == nullptr)
      || (a->GetOpDesc() == nullptr) || (static_cast<size_t>(GetTopoId(a)) >= reusable_nodes_bit_map_table_.size())) {
    GELOGE(FAILED, "invalid param.");
    return false;
  }
  const auto iter = out_data_anchor_2_id_map_.find(b->GetOutDataAnchor(output_index));
  if (iter == out_data_anchor_2_id_map_.end()) {
    return false;
  }
  return reusable_nodes_bit_map_table_[GetTopoId(a)].GetBit(iter->second);
}

ReusableOutAnchorIterator NodeMemDepsAnalyzer::GetReuableOutDataAnchorIterator(const NodePtr &cur_node) const {
  static const LargeBitmap dumy_bit_map(0);
  static vector<OutDataAnchorPtr> dumy_vec(0);
  static ReusableOutAnchorIterator dumy_iter(dumy_bit_map, dumy_vec);
  if (!init_flag) {
    GELOGE(ge::FAILED, "node memory dependency analyzer is not inited.");
    return dumy_iter;
  }
  if ((cur_node == nullptr) || (cur_node->GetOpDesc() == nullptr) ||
      (static_cast<size_t>(GetTopoId(cur_node)) >= reusable_nodes_bit_map_table_.size())) {
    GELOGE(FAILED, "invalid param.");
    return dumy_iter;
  }
  const auto cur_node_topo_id = static_cast<size_t>(GetTopoId(cur_node));
  return {reusable_nodes_bit_map_table_[cur_node_topo_id], id_2_out_data_anchor_table_};
}

void NodeMemDepsAnalyzer::Init(ComputeGraphPtr &graph, AnchorToSymbol anchor_to_symbol,
                               SymbolToAnchors symbol_to_anchors) {
  const auto start_time = GetCurrentTimestamp();
  GELOGI("node memory dependency analyzer init start.");
  compute_graph_ = graph;
  anchor_to_symbol_ = std::move(anchor_to_symbol);
  symbol_to_anchors_ = std::move(symbol_to_anchors);
  InitTables();
  ExtendSymbolMapByContinuousMemory();
  InitSameOutBlockNodesMap();
  InitReachNodesMap();
  InitOutReusableNodesMap();
  ClearSymbolMap();
  GELOGI("node memory dependency analyzer init finish.");
  const auto end_time = GetCurrentTimestamp();
  GELOGT(TRACE_RUNNING, "cost time: %llu microseconds, graph: %s has %zu nodes and %zu out data anchors",
         end_time - start_time,
         compute_graph_->GetName().c_str(), graph_all_nodes_size_, id_2_out_data_anchor_table_.size());
}

void NodeMemDepsAnalyzer::InitTables() {
  const auto all_nodes = compute_graph_->GetAllNodes();
  graph_all_nodes_.insert(graph_all_nodes_.cend(), all_nodes.begin(), all_nodes.end());
  graph_all_nodes_size_ = graph_all_nodes_.size();
  same_out_block_nodes_table_.resize(graph_all_nodes_size_);
  reach_nodes_bit_map_table_.resize(graph_all_nodes_size_, LargeBitmap(graph_all_nodes_size_));
  InitOutDataAnchorId(all_nodes);
  init_flag = true;
  GELOGI("init tables finish.");
}

void NodeMemDepsAnalyzer::InitOutDataAnchorId(const ComputeGraph::Vistor<NodePtr> &all_nodes) {
  GELOGI("init out data anchor id begin.");
  size_t num = 0U;
  for (const auto &node : all_nodes) {
    num += node->GetAllOutDataAnchorsSize();
  }
  id_2_out_data_anchor_table_.resize(num);
  out_data_anchor_2_id_map_.reserve(num);
  size_t id = 0U;
  for (const auto &node : all_nodes) {
    for (const auto &out_data_anchor : node->GetAllOutDataAnchors()) {
      id_2_out_data_anchor_table_[id] = out_data_anchor;
      out_data_anchor_2_id_map_[out_data_anchor] = id;
      ++id;
    }
  }
  reusable_nodes_bit_map_table_.resize(graph_all_nodes_size_, LargeBitmap(id_2_out_data_anchor_table_.size()));
  GELOGI("init out data anchor id finish.");
}

// a b
// \ /
//  c
// c需要连续输入内存, anchor a_0_out和anchor b_0_out共用一个block，将a_0_out和b_0_out符号表合并
void NodeMemDepsAnalyzer::ExtendSymbolMapByContinuousMemory() {
  for (const auto &cur_node : graph_all_nodes_) {
    if (IsOutContinuous(cur_node)) {
      OutContinuousMergeSymbol(cur_node);
    }
    if (IsInputContinuous(cur_node)) {
      InContinuousMergeSymbol(cur_node);
    }
  }
  GELOGI("extend symbols finish.");
}

std::list<NodePtr> NodeMemDepsAnalyzer::GetAllUseSameInBlockNodes(
    const NodePtr &node, uint32_t out_index) {
  return GetAllUseSameBlockNodesByType(node, out_index, kIn);
}

std::list<NodePtr> NodeMemDepsAnalyzer::GetAllUseSameOutBlockNodes(
    const NodePtr &node, uint32_t out_index) {
  return GetAllUseSameBlockNodesByType(node, out_index, kOut);
}

std::list<OutDataAnchorPtr> NodeMemDepsAnalyzer::GetAllUseSameOutBlockAnchors(
    const NodePtr &node, uint32_t out_index) {
  const auto cur_anchor = NodeIndexIO(node, out_index, kOut);
  const auto &symbol = anchor_to_symbol_[cur_anchor.ToString()];
  std::list<OutDataAnchorPtr> use_same_block_anchors;
  std::for_each(symbol_to_anchors_[symbol].cbegin(), symbol_to_anchors_[symbol].cend(),
                [&use_same_block_anchors, &node] (const NodeIndexIO &anchor) {
                  if ((anchor.io_type_ == kOut) && (anchor.node_ != nullptr)) {
                    if (node->GetOwnerComputeGraph() == anchor.node_->GetOwnerComputeGraph()) {
                      use_same_block_anchors.emplace_back(anchor.node_->GetOutDataAnchor(anchor.index_));
                    }
                  }
                });
  return use_same_block_anchors;
}

// 同一个子图内的节点
std::list<NodePtr> NodeMemDepsAnalyzer::GetAllUseSameBlockNodesByType(
    const NodePtr &node, uint32_t out_index, IOType type) {
  const auto cur_anchor = NodeIndexIO(node, out_index, kOut);
  const auto &symbol = anchor_to_symbol_[cur_anchor.ToString()];
  std::list<NodePtr> use_same_block_nodes;
  std::for_each(symbol_to_anchors_[symbol].begin(), symbol_to_anchors_[symbol].end(),
                [&use_same_block_nodes, type, &node] (const NodeIndexIO &anchor) {
                  if ((anchor.io_type_ == type) && (anchor.node_ != nullptr)) {
                    if (node->GetOwnerComputeGraph() == anchor.node_->GetOwnerComputeGraph()) {
                      use_same_block_nodes.emplace_back(anchor.node_);
                    }
                  }
                });
  return use_same_block_nodes;
}

void NodeMemDepsAnalyzer::ClearSymbolMap() {
  symbol_to_anchors_.clear();
  anchor_to_symbol_.clear();
  same_out_block_nodes_table_.clear();
  reach_nodes_bit_map_table_.clear();
  same_block_nodes_holder_.clear();
  graph_all_nodes_.clear();
  GELOGI("clear all maps finish.");
}

void NodeMemDepsAnalyzer::InContinuousMergeSymbol(const NodePtr &cur_node) {
  std::vector<OutDataAnchorPtr> out_anchors;
  for (const auto &in_anchor : cur_node->GetAllInDataAnchors()) {
    if ((in_anchor != nullptr) && (in_anchor->GetPeerOutAnchor() != nullptr)) {
      out_anchors.emplace_back(in_anchor->GetPeerOutAnchor());
    }
  }
  if (!out_anchors.empty()) {
    MergeOutAnchorSymbol(out_anchors);
  }
}

void NodeMemDepsAnalyzer::OutContinuousMergeSymbol(const NodePtr &cur_node) {
  std::vector<OutDataAnchorPtr> out_anchors;
  for (const auto &out_anchor : cur_node->GetAllOutDataAnchors()) {
    if (out_anchor != nullptr) {
      out_anchors.emplace_back(out_anchor);
    }
  }
  if (!out_anchors.empty()) {
    MergeOutAnchorSymbol(out_anchors);
  }
}

void NodeMemDepsAnalyzer::MergeOutAnchorSymbol(const std::vector<OutDataAnchorPtr> &out_anchors) {
  std::vector<NodeIndexIO> anchors_vec;
  std::unordered_set<std::string> symbols_set;
  for (const auto &out_anchor : out_anchors) {
    const auto out_node_index_io = NodeIndexIO(out_anchor->GetOwnerNode(), out_anchor->GetIdx(), kOut);
    if (anchor_to_symbol_.find(out_node_index_io.ToString()) == anchor_to_symbol_.end()) {
      GELOGE(ge::FAILED, "%s is not in anchor_to_symbol", out_node_index_io.ToString().c_str());
      continue;
    }
    const auto &symbol = anchor_to_symbol_[out_node_index_io.ToString()];
    if (!symbols_set.insert(symbol).second) {
      continue;
    }
    for (const auto &node_index_io : symbol_to_anchors_[symbol]) {
      anchors_vec.emplace_back(node_index_io);
    }
  }
  MergeSymbols(anchors_vec, symbols_set);
}

void NodeMemDepsAnalyzer::MergeSymbols(const std::vector<NodeIndexIO> &anchors_vec,
                                       const std::unordered_set<std::string> &symbols_set) {
  if (symbols_set.size() <= 1U) {
    return;
  }
  const std::string &the_one_symbol = *symbols_set.begin();
  symbol_to_anchors_[the_one_symbol].clear();
  for (const auto &anchor : anchors_vec) {
    anchor_to_symbol_[anchor.ToString()] = the_one_symbol;
    symbol_to_anchors_[the_one_symbol].emplace_back(anchor);
  }
  auto iter = symbols_set.begin();
  ++iter;
  for (; iter != symbols_set.end(); ++iter) {
    symbol_to_anchors_.erase(*iter);
  }
}

void NodeMemDepsAnalyzer::InitSameOutBlockNodesMap() {
  for (auto &node : graph_all_nodes_) {
    for (uint32_t i = 0U; i < node->GetAllOutDataAnchorsSize(); ++i) {
      auto nodes_with_same_block = GetAllUseSameOutBlockNodes(node, i);
      same_block_nodes_holder_.emplace_back(std::move(nodes_with_same_block));
      auto *list_in_holder = &same_block_nodes_holder_.back();
      for (const auto &key : same_block_nodes_holder_.back()) {
        same_out_block_nodes_table_[GetTopoId(key)] = list_in_holder;
      }
    }
  }
  GELOGI("init same output block nodes map finish.");
}

// A通过控制边连接B，也算是A能到达B
void NodeMemDepsAnalyzer::InitReachNodesMap() {
  std::stack<NodePtr> node_stack;
  vector_bit_t visited_flag(graph_all_nodes_size_, false);
  vector_bit_t searched_flag(graph_all_nodes_size_, false);
  for (auto &node : graph_all_nodes_) {
    if (node->GetType() == NETOUTPUT) {
      node_stack.push(node);
    }
  }

  while (!node_stack.empty()) {
    const auto cur_node = node_stack.top();
    node_stack.pop();
    const auto cur_node_topo_id = GetTopoId(cur_node);
    if (visited_flag[cur_node_topo_id]) {
      continue;
    }
    visited_flag[cur_node_topo_id] = true;
    InitReachNodesMap(cur_node, searched_flag);
    searched_flag[cur_node_topo_id] = true;
    for (auto &pre_node : cur_node->GetInAllNodes()) {
      node_stack.push(pre_node);
    }
  }
  GELOGI("init reach nodes map finish.");
}

void NodeMemDepsAnalyzer::InitReachNodesMap(const NodePtr &root_node, const vector_bit_t &searched_flag) {
  std::stack<NodePtr> nodes_stack;
  std::unordered_set<NodePtr> visited_set;
  for (const auto &next_node : root_node->GetOutAllNodes()) {
    nodes_stack.push(next_node);
  }

  while (!nodes_stack.empty()) {
    const auto cur_node = nodes_stack.top();
    const auto cur_node_topo_id = GetTopoId(cur_node);
    nodes_stack.pop();
    if (!visited_set.insert(cur_node).second) {
      continue;
    }
    const auto root_node_topo_id = GetTopoId(root_node);
    reach_nodes_bit_map_table_[root_node_topo_id].SetBit(cur_node_topo_id);
    if (searched_flag[cur_node_topo_id]) {
      reach_nodes_bit_map_table_[root_node_topo_id].Or(reach_nodes_bit_map_table_[cur_node_topo_id]);
    } else {
      for (const auto &next_node : cur_node->GetOutAllNodes()) {
        nodes_stack.push(next_node);
      }
    }
  }
}

void NodeMemDepsAnalyzer::InitOutReusableNodesMap() {
  vector_bit_t visited_flag(id_2_out_data_anchor_table_.size(), false);
  for (auto &node : graph_all_nodes_) {
    const auto node_topo_id = static_cast<size_t>(GetTopoId(node));
    for (uint32_t i = 0U; i < node->GetAllOutDataAnchorsSize(); ++i) {
      const auto out_anchor = node->GetOutDataAnchor(i);
      const auto iter = out_data_anchor_2_id_map_.find(out_anchor);
      if ((out_anchor == nullptr) || (iter == out_data_anchor_2_id_map_.end()) || (visited_flag[iter->second])) {
        continue;
      }

      if (!CanBeReused(node, i)) {
        continue;
      }
      const auto same_in_block_nodes = GetAllUseSameInBlockNodes(node, i);
      auto all_reach_nodes_bit_map = GetReachNodesBitmapIntersection(same_in_block_nodes);
      SameOutBlockNodesProc(all_reach_nodes_bit_map, node_topo_id);
      SetReusableNodesOutMap(node, i, all_reach_nodes_bit_map, visited_flag);
    }
  }
  GELOGI("init output reusable nodes map finish.");
}

bool NodeMemDepsAnalyzer::CanBeReused(const ge::NodePtr &node, uint32_t out_index) const {
  // 暂时不复用子图输入内存
  if (IsNodeOutputUseSameMemWithData(node, out_index)) {
    return false;
  }
  return true;
}

bool NodeMemDepsAnalyzer::IsNodeOutputUseSameMemWithData(const ge::NodePtr &node, uint32_t out_index) const {
  const auto cur_node_index_io = NodeIndexIO(node, out_index, kOut);
  const auto &symbol_iter = anchor_to_symbol_.find(cur_node_index_io.ToString());
  if (symbol_iter == anchor_to_symbol_.end()) {
    return false;
  }
  const auto &anchors_iter = symbol_to_anchors_.find(symbol_iter->second);
  if (anchors_iter == symbol_to_anchors_.end()) {
    return false;
  }
  for (const auto &anchor : anchors_iter->second) {
    if ((anchor.node_ != nullptr) && (anchor.node_->GetType() == DATA)) {
      return true;
    }
  }
  return false;
}

LargeBitmap NodeMemDepsAnalyzer::GetReachNodesBitmapIntersection(
    const std::list<NodePtr> &nodes_group) {
  if (nodes_group.empty()) {
    return LargeBitmap(graph_all_nodes_size_);
  }
  auto iter = nodes_group.begin();
  LargeBitmap intersection_bit_map = reach_nodes_bit_map_table_[GetTopoId(*iter)];
  while (++iter != nodes_group.end()) {
    intersection_bit_map.And(reach_nodes_bit_map_table_[GetTopoId(*iter)]);
  }
  return intersection_bit_map;
}

// a
// |
// b
// |
// c   d
//  \ /
//   e
// e需要连续输入，那么cd使用同一个内存块，虽然a可以到达c，但是无法到达d，所以c也不能复用a的内存
// 对于连续内存，多个节点输出共用一个内存块，这些节点是一个整体，要么都在，要么都不在。
void NodeMemDepsAnalyzer::SameOutBlockNodesProc(
    LargeBitmap &all_reach_nodes_bit_map, const size_t start_index) {
  for (auto topo_id = start_index; topo_id < graph_all_nodes_size_; ++topo_id) {
    if (all_reach_nodes_bit_map.GetBit(topo_id)) {
      if (same_out_block_nodes_table_[topo_id] == nullptr) {
        continue;
      }
      for (const auto &same_out_block_node : *same_out_block_nodes_table_[topo_id]) {
        const auto same_out_node_topo_id = GetTopoId(same_out_block_node);
        if (!all_reach_nodes_bit_map.GetBit(same_out_node_topo_id)) {
          all_reach_nodes_bit_map.ClearBit(topo_id);
          break;
        }
      }
    }
  }
}

void NodeMemDepsAnalyzer::SetReusableNodesOutMap(const NodePtr &node, uint32_t out_index,
                                                 const LargeBitmap &all_reach_nodes_bit_map,
                                                 vector_bit_t &visited_flag) {
  std::vector<size_t> same_block_out_anchor_ids;
  const auto same_out_block_anchors = GetAllUseSameOutBlockAnchors(node, out_index);
  for (const auto &cur_anchor : same_out_block_anchors) {
    const auto iter = out_data_anchor_2_id_map_.find(cur_anchor);
    if (iter == out_data_anchor_2_id_map_.end()) {
      continue;
    }
    const auto anchor_id = iter->second;
    same_block_out_anchor_ids.emplace_back(anchor_id);
    visited_flag[anchor_id] = true;
  }
  const auto node_topo_id = static_cast<size_t>(GetTopoId(node));
  for (size_t topo_id = node_topo_id; topo_id < graph_all_nodes_size_; ++topo_id) {
    if (all_reach_nodes_bit_map.GetBit(topo_id)) {
      for (const auto out_anchor_id : same_block_out_anchor_ids) {
        reusable_nodes_bit_map_table_[topo_id].SetBit(out_anchor_id);
      }
    }
  }
}
}
