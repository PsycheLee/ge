/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include "graph/build/memory/node_mem_deps_analyzer.h"
#include "common/share_graph.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "graph/utils/graph_utils_ex.h"
#include "stub/gert_runtime_stub.h"

namespace ge{
namespace {
struct NodeNameIndex {
  std::string name;
  uint32_t index;
};

void CheckAllReusableNodes(const ComputeGraphPtr &graph, const std::unordered_set<OutDataAnchorPtr> &out_anchors,
                        const std::vector<NodeNameIndex> &node_out_indexes) {
  ASSERT_EQ(out_anchors.size(), node_out_indexes.size());
  for (const auto &node_out_index : node_out_indexes) {
    auto node = graph->FindNode(node_out_index.name);
    EXPECT_NE(node, nullptr);
    auto anchor = node->GetOutDataAnchor(node_out_index.index);
    EXPECT_NE(anchor, nullptr);
    EXPECT_NE(out_anchors.find(anchor), out_anchors.cend());
  }
}

std::unordered_set<OutDataAnchorPtr> GetAllReuableOutAnchors(const NodeMemDepsAnalyzer &nmda, const NodePtr &cur_node) {
  std::unordered_set<OutDataAnchorPtr> ret;
  for (auto reusable_out_anchor_iter = nmda.GetReuableOutDataAnchorIterator(cur_node); *reusable_out_anchor_iter != nullptr; ++reusable_out_anchor_iter) {
    const auto out_anchor = *reusable_out_anchor_iter;
    ret.insert(out_anchor);
  }
  return ret;
}

using ReusalbeMap = std::map<std::string, std::vector<NodeNameIndex>>;
void CheckAllReusableNodes(ComputeGraphPtr &graph, const ReusalbeMap &reusable_map) {
  SymbolToAnchors symbol_to_anchors;
  AnchorToSymbol anchor_to_symbol;
  auto ret = GraphUtils::GetRefMapping(graph, symbol_to_anchors, anchor_to_symbol);
  EXPECT_EQ(ret, GRAPH_SUCCESS);

  NodeMemDepsAnalyzer nmda = NodeMemDepsAnalyzer();
  nmda.Init(graph, anchor_to_symbol, symbol_to_anchors);

  for (const auto &name_to_anchor : reusable_map) {
    const auto cur_node = graph->FindNode(name_to_anchor.first);
    ASSERT_NE(cur_node, nullptr);
    const auto reusable_nodes = GetAllReuableOutAnchors(nmda, cur_node);
    CheckAllReusableNodes(graph, reusable_nodes, name_to_anchor.second);
  }
}

void CheckNoReusalbeNodes(ComputeGraphPtr &graph, const std::vector<std::string> &names) {
  SymbolToAnchors symbol_to_anchors;
  AnchorToSymbol anchor_to_symbol;
  auto ret = GraphUtils::GetRefMapping(graph, symbol_to_anchors, anchor_to_symbol);
  EXPECT_EQ(ret, GRAPH_SUCCESS);

  NodeMemDepsAnalyzer nmda = NodeMemDepsAnalyzer();
  nmda.Init(graph, anchor_to_symbol, symbol_to_anchors);
  for (const auto &name : names) {
    const auto cur_node = graph->FindNode(name);
    ASSERT_NE(cur_node, nullptr);
    const auto reusable_nodes = GetAllReuableOutAnchors(nmda, cur_node);
    EXPECT_TRUE(reusable_nodes.empty());
  }
}
}
class UtestNodeMemDependencyAnalyzer : public testing::Test {
 protected:
  void SetUp() {
  }
  void TearDown() {
  }
};

// ┌────────┐  (1,0)   ┌───┐  (0,0)   ┌───┐  (0,1)   ┌───────────┐
// │   A    │ ───────> │ D │ ───────> │ E │ ───────> │ NetOutput │
// └────────┘          └───┘          └───┘          └───────────┘
//   │                                                 ∧
//   │ (0,0)                                           │
//   ∨                                                 │
// ┌────────┐  (0,0)   ┌───┐  (0,0)                    │
// │   B    │ ───────> │ C │ ──────────────────────────┘
// └────────┘          └───┘
TEST_F(UtestNodeMemDependencyAnalyzer, SinleOutSingleReference) {
  DEF_GRAPH(g1) {
                  CHAIN(NODE("A", "A")->NODE("B", "B")->NODE("C", "C")->NODE("NetOutput", "NetOutput"));
                  CHAIN(NODE("A", "A")->NODE("D", "D")->NODE("E", "E")->NODE("NetOutput", "NetOutput"));
                };

  auto graph1 = ToGeGraph(g1);
  auto graph = ge::GraphUtilsEx::GetComputeGraph(graph1);
  graph->TopologicalSortingGraph();

  ReusalbeMap reusable_map;
  reusable_map["C"] = {{"A", 0}};
  reusable_map["E"] = {{"A", 1}};
  CheckAllReusableNodes(graph, reusable_map);

  std::vector<std::string> no_reusalbe_nodes = {"A", "B", "D"};
  CheckNoReusalbeNodes(graph, no_reusalbe_nodes);
}

//                     (0,0)
//                 ┌──────────────┐
//                 │              │
//                 │              │        (0,1)
//            ┌────┼──────────────┼─────────────────────────────────────────────────┐
//            │    ∨              │                                                 ∨
//┌────────┐  │  ┌───┐          ┌────────┐  (1,0)   ┌───┐  (0,0)   ┌───┐  (0,2)   ┌───────────┐
//│   E    │ ─┘  │ C │ ─┐       │   A    │ ───────> │ F │ ───────> │ G │ ───────> │ NetOutput │
//└────────┘     └───┘  │       └────────┘          └───┘          └───┘          └───────────┘
//  ∧              │    │         │                                                 ∧
//  │ (0,0)        │    │         │ (0,0)                                           │
//  │              │    │         ∨                                                 │
//  │              │    │       ┌────────┐  (0,0)   ┌───┐  (0,0)                    │
//  └──────────────┼────┘       │   B    │ ───────> │ D │ ──────────────────────────┘
//                 │            └────────┘          └───┘
//                 │   (1,1)                          ∧
//                 └──────────────────────────────────┘
//
// A的第0个输出是单数出多引用，给到BC，BC连接D，所以D可以复用A的第0个输出；
// 由于B无法到达E，所以E无法复用A的内存。
// A的第1个输出可以被G复用。
TEST_F(UtestNodeMemDependencyAnalyzer, SinleOutMultiReference) {
  DEF_GRAPH(g1) {
                  CHAIN(NODE("A", "A")->EDGE(0, 0)->NODE("B", "B")->NODE("D", "D")->NODE("NetOutput", "NetOutput"));
                  CHAIN(NODE("A", "A")->EDGE(0, 0)->NODE("C", "C")->NODE("E", "E")->NODE("NetOutput", "NetOutput"));
                  CHAIN(NODE("C", "C")->NODE("D", "D"));
                  CHAIN(NODE("A", "A")->EDGE(1, 0)->NODE("F", "F")->NODE("G", "G")->NODE("NetOutput", "NetOutput"));
                };

  auto graph1 = ToGeGraph(g1);
  auto graph = ge::GraphUtilsEx::GetComputeGraph(graph1);
  graph->TopologicalSortingGraph();

  ReusalbeMap reusable_map;
  reusable_map["D"] = {{"A", 0}};
  reusable_map["G"] = {{"A", 1}};
  CheckAllReusableNodes(graph, reusable_map);

  std::vector<std::string> no_reusalbe_nodes = {"A", "B", "C", "F"};
  CheckNoReusalbeNodes(graph, no_reusalbe_nodes);
}

//                     ┌────────┐
//                     │   E    │
//                     └────────┘
//                       ∧
//                       │ (1,0)
//                       │
// ┌────────┐  (0,0)   ┌────────┐  (0,0)   ┌───┐  (0,0)   ┌───┐  (0,0)   ┌───────────┐
// │   A    │ ───────> │   B    │ ───────> │ C │ ───────> │ F │ ───────> │ NetOutput │
// └────────┘          └────────┘          └───┘          └───┘          └───────────┘
//   │                            (1,0)      │                             ∧
//   │ (0,0)             ┌───────────────────┘                             │
//   ∨                   ∨                                                 │
// ┌────────┐  (0,1)   ┌────────┐  (0,1)                                   │
// │   D    │ ───────> │   G    │ ─────────────────────────────────────────┘
// └────────┘          └────────┘
// B的第0个输出引用输入。
// A的一个输出给到B和D，虽然B和D都到达E，但是E无法复用A的内存。因为A的输出内存也会给到C，C和E并行。
// ABCD都可以到达的点，才能复用A。G可以复用A
TEST_F(UtestNodeMemDependencyAnalyzer, RefNodeCheckBeReused) {
  DEF_GRAPH(g1) {
                  CHAIN(NODE("A", "A")->EDGE(0, 0)->NODE("B", "B")->NODE("C", "C")->NODE("F", "F")
                            ->NODE("NetOutput", "NetOutput"));
                  CHAIN(NODE("B", "B")->NODE("E", "E"));
                  CHAIN(NODE("C", "C")->NODE("G", "G"));
                  CHAIN(NODE("D", "D")->NODE("E", "E"));
                  CHAIN(NODE("A", "A")->EDGE(0, 0)->NODE("D", "D")->NODE("G", "G")->NODE("NetOutput", "NetOutput"));
                };

  auto graph1 = ToGeGraph(g1);
  auto graph = ge::GraphUtilsEx::GetComputeGraph(graph1);
  graph->TopologicalSortingGraph();

  // b is RefNode
  auto b = graph->FindNode("B");
  ASSERT_NE(b, nullptr);
  auto b_op_desc = b->GetOpDesc();
  ASSERT_NE(b_op_desc, nullptr);
  (void)ge::AttrUtils::SetBool(b_op_desc, ATTR_NAME_REFERENCE, true);
  b_op_desc->UpdateOutputName({std::make_pair("x", 0), std::make_pair("y", 1)});
  b_op_desc->UpdateInputName({std::make_pair("x", 0)});

  ReusalbeMap reusable_map;
  reusable_map["G"] = {{"A", 0}, {"B", 0}};
  CheckAllReusableNodes(graph, reusable_map);

  std::vector<std::string> no_reusalbe_nodes = {"A", "B", "C", "D", "E", "F"};
  CheckNoReusalbeNodes(graph, no_reusalbe_nodes);
}

// ┌───┐  (0,0)   ┌────────┐  (0,0)   ┌───┐  (0,0)   ┌───────────┐
// │ A │ ───────> │   B    │ ───────> │ C │ ───────> │ NetOutput │
// └───┘          └────────┘          └───┘          └───────────┘
//                  ∧
//                  │ (0,1)
//                  │
// ┌───┐  (0,0)   ┌────────┐
// │ D │ ───────> │   E    │
// └───┘          └────────┘
// B的第0个输出引用输入。B的输出不能复用D的输出内存
TEST_F(UtestNodeMemDependencyAnalyzer, RefNodeCheckReuseOthers_NotReuse) {
  DEF_GRAPH(g1) {
                  CHAIN(NODE("A", "A")->EDGE(0, 0)->NODE("B", "B")->NODE("C", "C")->NODE("NetOutput", "NetOutput"));
                  CHAIN(NODE("D", "D")->NODE("E", "E")->NODE("B", "B"));
                };

  auto graph1 = ToGeGraph(g1);
  auto graph = ge::GraphUtilsEx::GetComputeGraph(graph1);
  graph->TopologicalSortingGraph();
  // b is RefNode
  auto b = graph->FindNode("B");
  ASSERT_NE(b, nullptr);
  auto b_op_desc = b->GetOpDesc();
  ASSERT_NE(b_op_desc, nullptr);
  (void)ge::AttrUtils::SetBool(b_op_desc, ATTR_NAME_REFERENCE, true);
  b_op_desc->UpdateOutputName({std::make_pair("x", 0)});
  b_op_desc->UpdateInputName({std::make_pair("x", 0), std::make_pair("y", 1)});

  ReusalbeMap reusable_map;
  reusable_map["C"] = {{"D", 0}, {"E", 0}};
  CheckAllReusableNodes(graph, reusable_map);

  std::vector<std::string> no_reusalbe_nodes = {"A", "B", "D", "E"};
  CheckNoReusalbeNodes(graph, no_reusalbe_nodes);
}

// ┌────────┐  (1,0)   ┌───┐  (0,0)   ┌───┐  (0,0)   ┌───┐  (0,0)   ┌───────────┐
// │   D    │ ───────> │ F │ ───────> │ A │ ───────> │ B │ ───────> │ NetOutput │
// └────────┘          └───┘          └───┘          └───┘          └───────────┘
//   │                                                 ∧
//   │ (0,0)                                           │
//   ∨                                                 │
// ┌────────┐  (0,1)                                   │
// │   E    │ ─────────────────────────────────────────┘
// └────────┘
// B的第0个输出引用输入。AB可以使用D的1th输出内存
TEST_F(UtestNodeMemDependencyAnalyzer, RefNodeCheckReuseOthers_CanReuse) {
  DEF_GRAPH(g1) {
                  CHAIN(NODE("A", "A")->EDGE(0, 0)->NODE("B", "B")->NODE("NetOutput", "NetOutput"));
                  CHAIN(NODE("D", "D")->NODE("E", "E")->NODE("B", "B"));
                  CHAIN(NODE("D", "D")->NODE("F", "F")->NODE("A", "A"));
                };

  auto graph1 = ToGeGraph(g1);
  auto graph = ge::GraphUtilsEx::GetComputeGraph(graph1);
  graph->TopologicalSortingGraph();
  // b is RefNode
  auto b = graph->FindNode("B");
  ASSERT_NE(b, nullptr);
  auto b_op_desc = b->GetOpDesc();
  ASSERT_NE(b_op_desc, nullptr);
  (void)ge::AttrUtils::SetBool(b_op_desc, ATTR_NAME_REFERENCE, true);
  b_op_desc->UpdateOutputName({std::make_pair("x", 0)});
  b_op_desc->UpdateInputName({std::make_pair("x", 0), std::make_pair("y", 1)});

  ReusalbeMap reusable_map;
  reusable_map["B"] = {{"D", 1}};
  reusable_map["A"] = {{"D", 1}};
  CheckAllReusableNodes(graph, reusable_map);

  std::vector<std::string> no_reusalbe_nodes = {"D", "E", "F"};
  CheckNoReusalbeNodes(graph, no_reusalbe_nodes);
}

void SetNoPaddingContinousInputs(ComputeGraphPtr &graph, const std::string &name) {
  auto node = graph->FindNode(name);
  ASSERT_NE(node, nullptr);
  auto op_desc = node->GetOpDesc();
  ASSERT_NE(op_desc, nullptr);
  (void)AttrUtils::SetBool(op_desc, ATTR_NAME_NOPADDING_CONTINUOUS_INPUT, true);
  (void)AttrUtils::SetBool(op_desc, ATTR_NAME_OUTPUT_REUSE_INPUT, true);
}

void SetNoPaddingContinousOutputs(ComputeGraphPtr &graph, const std::string &name) {
  auto node = graph->FindNode(name);
  ASSERT_NE(node, nullptr);
  auto op_desc = node->GetOpDesc();
  ASSERT_NE(op_desc, nullptr);
  (void)AttrUtils::SetBool(op_desc, ATTR_NAME_NOPADDING_CONTINUOUS_OUTPUT, true);
  (void)AttrUtils::SetBool(op_desc, ATTR_NAME_OUTPUT_REUSE_INPUT, true);
}

// ───┐  (0,0)   ┌─────────────┐  (0,0)   ┌───┐  (0,0)   ┌───┐   (0,0)   ┌───┐ (0,0)   ┌───────────┐
//  A │ ───────> │ PhonyConcat │ ───────> │ D │ ───────> │ F │  ───────> │ G │───────> │ NetOutput │
// ───┘          └─────────────┘          └───┘          └───┘           └───┘         └───────────┘
//                 ∧
//                 │ (0,1)
//                 │
//               ┌─────────────┐
//               │      B      │
//               └─────────────┘
// PhonyConcat需要no pading连续内存，并且输出引用输入。所以A/B/Phonyconcat成为了一个整体，它们的输出要么都被复用，要么都不能被复用。
// 所以D节点不能复用B的输出内存
TEST_F(UtestNodeMemDependencyAnalyzer, NoPaddingContinuousInputsCheckBeReused) {
  DEF_GRAPH(g1) {
                  CHAIN(NODE("A", "A")->EDGE(0, 0)->NODE("PhonyConcat", "PhonyConcat")->NODE("D", "D")
                            ->NODE("F", "F")->NODE("G", "G")->NODE("NetOutput", "NetOutput"));
                  CHAIN(NODE("B", "B")->NODE("PhonyConcat", "PhonyConcat"));
                };

  auto graph1 = ToGeGraph(g1);
  auto graph = ge::GraphUtilsEx::GetComputeGraph(graph1);
  graph->TopologicalSortingGraph();

  // no pading continuous inputs
  SetNoPaddingContinousInputs(graph, "PhonyConcat");

  ReusalbeMap reusable_map;
  reusable_map["F"] = {{"A", 0}, {"B", 0}, {"PhonyConcat", 0}};
  CheckAllReusableNodes(graph, reusable_map);

  std::vector<std::string> no_reusalbe_nodes = {"A", "B", "PhonyConcat", "D"};
  CheckNoReusalbeNodes(graph, no_reusalbe_nodes);
}

//┌───┐  (0,0)   ┌───┐  (0,0)   ┌───┐  (0,0)   ┌─────────────┐  (0,0)   ┌───┐  (0,0)   ┌───┐  (0,0)   ┌───────────┐
//│ A │ ───────> │ B │ ───────> │ E │ ───────> │ PhonyConcat │ ───────> │ G │ ───────> │ H │ ───────> │ NetOutput │
//└───┘          └───┘          └───┘          └─────────────┘          └───┘          └───┘          └───────────┘
//                 │   (1,0)                     ∧
//                 └──────────────┐              │
//                                ∨              │
//┌───┐  (0,0)   ┌───┐  (0,1)   ┌───┐  (0,1)     │
//│ C │ ───────> │ D │ ───────> │ F │ ───────────┘
//└───┘          └───┘          └───┘
// PhonyConcat需要no pading连续内存，并且输出引用输入。所以E/F/Phonyconcat成为了一个整体，它们的输出要么都被复用，要么都不能被复用。
// 由于C不能到达E，所以E/F/PhonyConcat都不能复用C的内存
TEST_F(UtestNodeMemDependencyAnalyzer, NoPaddingContinuousInputsCheckReusOthers) {
  DEF_GRAPH(g1) {
                  CHAIN(NODE("A", "A")->NODE("B", "B")->NODE("E", "E")->NODE("PhonyConcat", "PhonyConcat")
                            ->NODE("G", "G")->NODE("H", "H")->NODE("NetOutput", "NetOutput"));
                  CHAIN(NODE("B", "B")->NODE("F", "F")->NODE("PhonyConcat", "PhonyConcat"));
                  CHAIN(NODE("C", "C")->NODE("D", "D")->NODE("F", "F"));
                };

  auto graph1 = ToGeGraph(g1);
  auto graph = ge::GraphUtilsEx::GetComputeGraph(graph1);
  graph->TopologicalSortingGraph();

  // no pading continuous inputs
  SetNoPaddingContinousInputs(graph, "PhonyConcat");

  ReusalbeMap reusable_map;
  reusable_map["E"] = {{"A", 0}};
  reusable_map["F"] = {{"A", 0}};
  reusable_map["PhonyConcat"] = {{"A", 0}};
  reusable_map["G"] = {{"A", 0}, {"B", 0}, {"B", 1},
                       {"C", 0}, {"D", 0}};
  CheckAllReusableNodes(graph, reusable_map);

  std::vector<std::string> no_reusalbe_nodes = {"A", "B", "C", "D"};
  CheckNoReusalbeNodes(graph, no_reusalbe_nodes);
}

// ┌───┐  (0,0)   ┌────────┐  (1,0)   ┌───┐  (0,1)   ┌───┐  (0,1)   ┌───────────┐
// │ A │ ───────> │   B    │ ───────> │ D │ ───────> │ F │ ───────> │ NetOutput │
// └───┘          └────────┘          └───┘          └───┘          └───────────┘
//                  │                                  ∧              ∧
//                  │ (0,0)                            │              │
//                  ∨                                  │              │
//                ┌────────┐  (1,0)                    │              │
//                │   C    │ ──────────────────────────┘              │
//                └────────┘                                          │
//                  │                                                 │
//                  │ (0,0)                                           │
//                  ∨                                                 │
//                ┌────────┐  (0,0)                                   │
//                │   E    │ ─────────────────────────────────────────┘
//                └────────┘
//
// B需要连续输出内存，并引用A的输入。E不能复用B的输出内存，因为F无法到达E，F可以复用AB输出内存
TEST_F(UtestNodeMemDependencyAnalyzer, NoPaddingContinuousOutputCheckBeReused) {
  DEF_GRAPH(g1) {
                  CHAIN(NODE("A", "A")->NODE("B", "B")->NODE("C", "C")->NODE("E", "E")->NODE("NetOutput", "NetOutput"));
                  CHAIN(NODE("C", "C")->NODE("F", "F"));
                  CHAIN(NODE("B", "B")->NODE("D", "D")->NODE("F", "F")->NODE("NetOutput", "NetOutput"));
                };

  auto graph1 = ToGeGraph(g1);
  auto graph = ge::GraphUtilsEx::GetComputeGraph(graph1);
  graph->TopologicalSortingGraph();

  // no pading continuous inputs
  SetNoPaddingContinousOutputs(graph, "B");

  ReusalbeMap reusable_map;
  reusable_map["F"] = {{"A", 0}, {"B", 0}, {"B", 1}};
  CheckAllReusableNodes(graph, reusable_map);

  std::vector<std::string> no_reusalbe_nodes = {"A", "B", "C", "D", "E"};
  CheckNoReusalbeNodes(graph, no_reusalbe_nodes);
}

// ┌──────────────┐  (0,0)   ┌──────────────┐  (0,0)   ┌────────┐  (0,0)   ┌───┐  (0,0)   ┌──────────────┐  (0,0)   ┌───────────┐
// │      A       │ ───────> │ PhonyConcat0 │ ───────> │   C    │ ───────> │ D │ ───────> │ PhonyConcat2 │ ───────> │ NetOutput │
// └──────────────┘          └──────────────┘          └────────┘          └───┘          └──────────────┘          └───────────┘
//                             ∧                         │                                  ∧
//                             │ (0,1)                   │ (1,0)                            │
//                             │                         │                                  │
// ┌──────────────┐          ┌──────────────┐            │                                  │
// │      G       │          │      B       │            │                                  │
// └──────────────┘          └──────────────┘            │                                  │
//   │                                                   │                                  │
//   │ (0,1)                                             │                                  │
//   ∨                                                   ∨                                  │
// ┌──────────────┐  (0,0)   ┌──────────────┐  (0,1)   ┌────────┐  (0,1)                    │
// │ PhonyConcat1 │ ───────> │      H       │ ───────> │   E    │ ──────────────────────────┘
// └──────────────┘          └──────────────┘          └────────┘
//   ∧
//   │ (0,0)
//   │
// ┌──────────────┐
// │      F       │
// └──────────────┘
// group0:A,B,PhonyConcat0;
// group1:F,G,PhonyConcat1;
// group2:D,E,PhonyConcat2：
// group2中的都可以复用group0的，group2不能复用group1的
TEST_F(UtestNodeMemDependencyAnalyzer, MultiPhonyConcatCheckBeReusedAndReuseOthers) {
  DEF_GRAPH(g1) {
                  // group 0
                  CHAIN(NODE("A", "A")->NODE("PhonyConcat0", "PhonyConcat0")->NODE("C", "C"));
                  CHAIN(NODE("B", "B")->NODE("PhonyConcat0", "PhonyConcat0"));

                  // group1
                  CHAIN(NODE("F", "F")->NODE("PhonyConcat1", "PhonyConcat1")->NODE("H", "H"));
                  CHAIN(NODE("G", "G")->NODE("PhonyConcat1", "PhonyConcat1"));

                  // group2
                  CHAIN(NODE("D", "D")->NODE("PhonyConcat2", "PhonyConcat2")->NODE("NetOutput", "NetOutput"));
                  CHAIN(NODE("E", "E")->NODE("PhonyConcat2", "PhonyConcat2"));

                  CHAIN(NODE("C", "C")->NODE("D", "D"));
                  CHAIN(NODE("C", "C")->NODE("E", "E"));
                  CHAIN(NODE("H", "H")->NODE("E", "E"));
                };

  auto graph1 = ToGeGraph(g1);
  auto graph = ge::GraphUtilsEx::GetComputeGraph(graph1);
  graph->TopologicalSortingGraph();

  // no pading continuous inputs
  SetNoPaddingContinousInputs(graph, "PhonyConcat0");
  SetNoPaddingContinousInputs(graph, "PhonyConcat1");
  SetNoPaddingContinousInputs(graph, "PhonyConcat2");

  ReusalbeMap reusable_map;
  std::vector<NodeNameIndex> nodes_group0 =  {{"A", 0}, {"B", 0},
                                              {"PhonyConcat0", 0}};
  reusable_map["D"] = nodes_group0;
  reusable_map["D"] = nodes_group0;
  reusable_map["E"] = nodes_group0;
  reusable_map["PhonyConcat2"] = nodes_group0;
  CheckAllReusableNodes(graph, reusable_map);

  std::vector<std::string> no_reusalbe_nodes = {"A", "B", "PhonyConcat0", "C", "F", "G", "PhonyConcat1", "H"};
  CheckNoReusalbeNodes(graph, no_reusalbe_nodes);
}

TEST_F(UtestNodeMemDependencyAnalyzer, CanAReuseBOutMem_Failed_NotInit) {
  DEF_GRAPH(g1) {
                  CHAIN(NODE("A", "A")->NODE("B", "B"));
                };

  auto graph1 = ToGeGraph(g1);
  auto graph = ge::GraphUtilsEx::GetComputeGraph(graph1);

  const auto a = graph->FindNode("A");
  const auto b = graph->FindNode("B");

  gert::GertRuntimeStub stub;
  stub.GetSlogStub().Clear();
  NodeMemDepsAnalyzer nmda;
  EXPECT_FALSE(nmda.CanAReuseBOutMem(a.get(), b.get(), 0));

  // 接口无法返回error，需要校验日志。
  EXPECT_GE(stub.GetSlogStub().FindErrorLogEndsWith("is not inited."), 0);
}

TEST_F(UtestNodeMemDependencyAnalyzer, GetAllReusableNodesByOutputMemory_Failed_NotInit) {
  DEF_GRAPH(g1) {
                  CHAIN(NODE("A", "A")->NODE("B", "B"));
                };

  auto graph1 = ToGeGraph(g1);
  auto graph = ge::GraphUtilsEx::GetComputeGraph(graph1);

  const auto a = graph->FindNode("A");

  gert::GertRuntimeStub stub;
  stub.GetSlogStub().Clear();
  NodeMemDepsAnalyzer nmda;
  EXPECT_TRUE(GetAllReuableOutAnchors(nmda, a).empty());

  // 接口无法返回error，需要校验日志。
  EXPECT_GE(stub.GetSlogStub().FindErrorLogEndsWith("is not inited."), 0);
}

TEST_F(UtestNodeMemDependencyAnalyzer, CanAReuseBOutMem_Failed_ParamIsNullptr) {
  DEF_GRAPH(g1) {
                  CHAIN(NODE("A", "A")->NODE("B", "B"));
                };

  auto graph1 = ToGeGraph(g1);
  auto graph = ge::GraphUtilsEx::GetComputeGraph(graph1);
  graph->TopologicalSortingGraph();

  const auto a = graph->FindNode("A");

  gert::GertRuntimeStub stub;
  stub.GetSlogStub().Clear();
  NodeMemDepsAnalyzer nmda;
  nmda.Init(graph, {}, {});
  EXPECT_FALSE(nmda.CanAReuseBOutMem(nullptr, a.get(), 0));

  // 接口无法返回error，需要校验日志。
  EXPECT_GE(stub.GetSlogStub().FindErrorLogEndsWith("invalid param."), 0);
}

TEST_F(UtestNodeMemDependencyAnalyzer, GetAllReusableNodesByOutputMemory_Failed_ParamIsNullptr) {
  DEF_GRAPH(g1) {
                  CHAIN(NODE("A", "A")->NODE("B", "B"));
                };

  auto graph1 = ToGeGraph(g1);
  auto graph = ge::GraphUtilsEx::GetComputeGraph(graph1);
  graph->TopologicalSortingGraph();

  const auto a = graph->FindNode("A");

  gert::GertRuntimeStub stub;
  NodeMemDepsAnalyzer nmda;
  nmda.Init(graph, {}, {});
  stub.GetSlogStub().Clear();
  EXPECT_TRUE(GetAllReuableOutAnchors(nmda, nullptr).empty());

  // 接口无法返回error，需要校验日志。
  EXPECT_GE(stub.GetSlogStub().FindErrorLogEndsWith("invalid param."), 0);
}
}
