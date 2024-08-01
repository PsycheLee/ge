/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_GRAPH_BUILD_MEMORY_NODE_MEM_DEPENDENCY_ANALYZER_H_
#define GE_GRAPH_BUILD_MEMORY_NODE_MEM_DEPENDENCY_ANALYZER_H_

#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <string>
#include <map>
#include <list>

#include "runtime/rt.h"
#include "inc/graph/compute_graph.h"
#include "inc/graph/node.h"
#include "graph/utils/graph_utils.h"
#include "common/large_bm.h"

namespace ge {
struct NodeIndexIO;

class ReusableOutAnchorIterator {
 public:
  ReusableOutAnchorIterator(const LargeBitmap &reusable_anchor_bit_map,
                            const std::vector<OutDataAnchorPtr> &id_2_out_data_anchor_table)
      : index_(0U),
        reusable_anchor_bit_map_(reusable_anchor_bit_map),
        id_2_out_data_anchor_table_(id_2_out_data_anchor_table) {
    for (; index_ < id_2_out_data_anchor_table_.size(); ++index_) {
      if (reusable_anchor_bit_map_.GetBit(index_)) {
        break;
      }
    }
  }

  ReusableOutAnchorIterator(const ReusableOutAnchorIterator &src)
      : ReusableOutAnchorIterator(src.reusable_anchor_bit_map_, src.id_2_out_data_anchor_table_) {}
  ReusableOutAnchorIterator(const ReusableOutAnchorIterator &&src)
      : ReusableOutAnchorIterator(src.reusable_anchor_bit_map_, src.id_2_out_data_anchor_table_) {}

  const OutDataAnchorPtr &operator*() {
    static OutDataAnchorPtr dumy_anchor_ptr = nullptr;
    if (index_ >= id_2_out_data_anchor_table_.size()) {
      return dumy_anchor_ptr;
    }
    return id_2_out_data_anchor_table_[index_];
  }

  ReusableOutAnchorIterator &operator++() {
    ++index_;
    for (; index_ < id_2_out_data_anchor_table_.size(); ++index_) {
      if (reusable_anchor_bit_map_.GetBit(index_)) {
        break;
      }
    }
    return *this;
  }

 private:
  size_t index_;
  const LargeBitmap &reusable_anchor_bit_map_;
  const std::vector<OutDataAnchorPtr> &id_2_out_data_anchor_table_;
};

class NodeMemDepsAnalyzer {
 public:
  NodeMemDepsAnalyzer() = default;
  ~NodeMemDepsAnalyzer() = default;

  /// @ingroup ge
  /// @brief Initialize maps, which stores the mapping of nodes to its reusable nodes set
  /// @param [in] graph
  /// @param [in] anchor_to_symbol
  /// @param [in] symbol_to_anchors
  void Init(ComputeGraphPtr &graph,
            AnchorToSymbol anchor_to_symbol,
            SymbolToAnchors symbol_to_anchors);

  /// @ingroup GE
  /// @brief check if can a use b with the output_index'th output memory
  /// @param [in] a
  /// @param [in] b
  /// @param [in] output_index, output index of b
  /// @return bool
  bool CanAReuseBOutMem(const ge::Node *a, const ge::Node *b, uint32_t output_index) const;

  /// @ingroup GE
  /// @brief get the out data anchor iterator that can be reused by cur_node with output memory
  /// @param [in] cur_node
  /// @return anchor iterator that can be reused by cur_node with output memory
  ReusableOutAnchorIterator GetReuableOutDataAnchorIterator(const NodePtr &cur_node) const;

  bool IsInit() const { return init_flag; }
 private:
  // extend anchor_to_symbol_ and symbol_to_anchors_
  void ExtendSymbolMapByContinuousMemory();
  void OutContinuousMergeSymbol(const NodePtr &cur_node);
  void InContinuousMergeSymbol(const NodePtr &cur_node);
  void MergeOutAnchorSymbol(const std::vector<OutDataAnchorPtr> &out_anchors);
  void MergeSymbols(const std::vector<NodeIndexIO> &anchors_vec,
                    const std::unordered_set<std::string> &symbols_set);

  // clear assist maps after init
  void ClearSymbolMap();

  // init same_out_block_nodes_table_
  void InitSameOutBlockNodesMap();
  std::list<NodePtr> GetAllUseSameBlockNodesByType(const NodePtr &node, uint32_t out_index, IOType type);
  std::list<NodePtr> GetAllUseSameOutBlockNodes(const NodePtr &node, uint32_t out_index);
  std::list<NodePtr> GetAllUseSameInBlockNodes(const NodePtr &node, uint32_t out_index);
  std::list<OutDataAnchorPtr> GetAllUseSameOutBlockAnchors(const NodePtr &node, uint32_t out_index);

  // init reach_nodes_table_
  void InitReachNodesMap();
  void InitReachNodesMap(const NodePtr &root_node, const vector_bit_t &searched_flag);
  // init reusable_nodes_table_
  void InitOutReusableNodesMap();
  LargeBitmap GetReachNodesBitmapIntersection(const std::list<NodePtr> &nodes_group);
  void SameOutBlockNodesProc(LargeBitmap &all_reach_nodes_bit_map, const size_t start_index = 0U);
  void SetReusableNodesOutMap(const NodePtr &node, uint32_t out_index,
                              const LargeBitmap &all_reach_nodes_bit_map,
                              vector_bit_t &visited_flag);
  bool IsNodeOutputUseSameMemWithData(const ge::NodePtr &node, uint32_t out_index) const;
  bool CanBeReused(const ge::NodePtr &node, uint32_t out_index) const;

  void InitTables();
  void InitOutDataAnchorId(const ComputeGraph::Vistor<NodePtr> &all_nodes);
 private:
  friend ReusableOutAnchorIterator;
  ComputeGraphPtr compute_graph_;
  bool init_flag = false;

  // assist maps, will be cleared after init
  AnchorToSymbol anchor_to_symbol_;
  SymbolToAnchors symbol_to_anchors_;

  std::vector<NodePtr> graph_all_nodes_;
  size_t graph_all_nodes_size_;

  // 由于引用节点及连续内存的场景的存在，有一些节点输出内存使用同一个内存块，把这些节点保存到一个集合中，并用topo_id索引。
  std::vector<std::list<NodePtr> *> same_out_block_nodes_table_;
  std::list<std::list<NodePtr>> same_block_nodes_holder_;

  // 为了reusable_nodes_bit_map_table_中能够使用id表示out data anchor，将其映射为一个整数
  std::unordered_map<OutDataAnchorPtr, size_t> out_data_anchor_2_id_map_;
  std::vector<OutDataAnchorPtr> id_2_out_data_anchor_table_;

  // 保存了节点能到达的节点集合，（控制边到达也统计在内）,topo_id作为索引
  // reach_nodes_bit_map_table_[topoid0]是一个bit map，长度为图上所有节点个数，对应bit为1的表示topoid0能够到达的节点
  std::vector<LargeBitmap> reach_nodes_bit_map_table_;

  // 保存节点能够复用的所有输出anchor集合,节点使用topoid索引，anchor也映射到一个id
  // reusable_nodes_bit_map_table_[topoid]表示topoid对应的节点能够复的anchor的bitmap
  std::vector<LargeBitmap> reusable_nodes_bit_map_table_;
};
}
#endif  // GE_GRAPH_BUILD_MEMORY_NODE_MEM_DEPENDENCY_ANALYZER_H_
