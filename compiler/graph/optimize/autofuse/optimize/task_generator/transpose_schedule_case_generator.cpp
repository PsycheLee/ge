/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "transpose_schedule_case_generator.h"
#include <queue>
#include <unordered_map>
#include "graph/utils/graph_utils.h"
#include "graph/ascendc_ir/utils/asc_graph_utils.h"
#include "graph/symbolizer/symbolic.h"
#include "graph/symbolizer/symbolic_utils.h"
#include "ascir_utils.h"
#include "ascir_ops_utils.h"
#include "ascir_ops.h"
#include "schedule_utils.h"


namespace optimize {
namespace {
constexpr size_t kExpectedTransposeNodeNum = 1UL;      // 当前支持Ascgraph中含单个Transpose，后续考虑多个的情况。
constexpr int32_t transposeNoNeedUBConvertSize = 512;  // 以512Byte作为是否需要消除Transpose的阈值
}

std::vector<ge::AscNodePtr> TransposeFusionCaseGenerator::FindTransposeNodes(const ascir::HintGraph &owner_graph) {
  std::vector<ge::AscNodePtr> transpose_nodes;
  for (const auto &node : owner_graph.GetAllNodes()) {
    if (ge::ops::IsOps<ge::ascir_op::Transpose>(node)) {
      transpose_nodes.emplace_back(node);
    }
  }
  return transpose_nodes;
}

bool TransposeFusionCaseGenerator::IsTransposeNeedConvert(ascir::HintGraph &graph,
                                                          const ge::AscNodePtr &transpose_node) {
  const auto &input_axis = transpose_node->inputs[0].attr.axis;
  const auto &output_axis = transpose_node->outputs[0].attr.axis;
  // 判断是否尾轴转置，若非尾轴转置并且尾轴size大于等于512B，则需要删除Transpose
  bool is_need_convert = false;
  auto last_idx = input_axis.size() - 1;
  if (input_axis[last_idx] == output_axis[last_idx]) {
    auto last_axis_ength = transpose_node->inputs[0].attr.repeats[last_idx];
    // 512B比较
    auto type_size = ge::Expression(ge::Symbol(GetSizeByDataType(transpose_node->inputs[0].attr.dtype)));
    if (type_size == 0) {
      return false;
    }
    auto transpose_limit_sym_size = ge::Symbol(transposeNoNeedUBConvertSize);
    if (ge::SymbolicUtils::StaticCheckGe(last_axis_ength, transpose_limit_sym_size / type_size) == ge::TriBool::kTrue) {
      is_need_convert = true;
    }
  }
  return is_need_convert;
}

Status TransposeFusionCaseGenerator::TransposeNodeInputsAndOutputsCheck(const ge::AscNodePtr &transpose_node) {
  const auto &transpose_in_data_nodes = transpose_node->GetInDataNodes();
  GE_ASSERT_TRUE(transpose_in_data_nodes.size() == 1UL, "%zu nodes links to transpose node:%s",
                 transpose_in_data_nodes.size(), transpose_node->GetNamePtr());

  const auto &transpose_out_data_nodes = transpose_node->GetOutDataNodes();
  GE_ASSERT_TRUE(transpose_out_data_nodes.size() == 1UL, "transpose node:%s links to %zu nodes",
                 transpose_node->GetNamePtr(), transpose_out_data_nodes.size());
  return ge::SUCCESS;
}

void TransposeFusionCaseGenerator::UpdateAxisByPath(::ascir::ImplGraph &owner_graph, const ge::NodePtr &input_node,
                                                    std::set<ge::Node *> &visited_nodes,
                                                    const std::vector<int64_t> &reordered_axis,
                                                    const std::vector<int64_t> &reordered_sched_axis) {
  std::queue<ge::NodePtr> path_nodes;
  path_nodes.emplace(input_node);
  while (!path_nodes.empty()) {
    auto top = path_nodes.front();
    path_nodes.pop();
    visited_nodes.emplace(top.get());
    ::ascir::NodeView input_view = std::dynamic_pointer_cast<ge::AscNode>(top);
    if (!ScheduleUtils::IsBuffer(input_view)) {
      owner_graph.ApplyTensorAxisReorder(input_view, reordered_axis);
      owner_graph.ApplySchedAxisReorder(input_view, reordered_sched_axis);
    }
    // 向上遍历。 暂时不考虑transpose之上的节点有额外向下的分支，如果有额外分支，则不能将transpose消除。
    for (size_t idx = 0UL; idx < top->GetInDataNodesSize(); ++idx) {
      if (visited_nodes.count(top->GetInDataNodes().at(idx).get()) == 0UL) {
        path_nodes.push(top->GetInDataNodes().at(idx));
      }
    }
  }
}

void TransposeFusionCaseGenerator::UpdateAxis(ascir::HintGraph &graph, const ge::AscNodePtr &transpose_node) {
  std::vector<std::pair<int64_t, int64_t>> transpose_info;
  const auto &reordered_axis = transpose_node->outputs[0].attr.axis;
  const auto &reordered_sched_axis = transpose_node->attr.sched.axis;
  std::set<ge::Node *> unused_visited_nodes;
  UpdateAxisByPath(graph, transpose_node, unused_visited_nodes, reordered_axis, reordered_sched_axis);
}

Status TransposeFusionCaseGenerator::TransposeConvertProcess(ascir::HintGraph &graph,
                                                             const ge::AscNodePtr &transpose_node) {
  GE_CHK_STATUS_RET(TransposeNodeInputsAndOutputsCheck(transpose_node), "TransposeNode Check failed");
  UpdateAxis(graph, transpose_node);

  auto owner_compute_graph = transpose_node->GetOwnerComputeGraph();
  GE_CHK_STATUS_RET(owner_compute_graph->RemoveNode(transpose_node), "Failed to remote node: %s",
                    transpose_node->GetNamePtr());

  GE_ASSERT_GRAPH_SUCCESS(ScheduleUtils::TopologicalSorting(graph));
  ascir::utils::DumpGraph(graph, "AfterConvertTranspose");
  return ge::SUCCESS;
}

Status TransposeFusionCaseGenerator::Generate(ascir::HintGraph &graph, std::vector<ascir::ImplGraph> &graphs, std::vector<std::string> &score_functions) {
  auto transpose_nodes = FindTransposeNodes(graph);
  if (transpose_nodes.size() != kExpectedTransposeNodeNum) {
    GELOGI("Transpose node num = %zu, not equal to 1, skip", transpose_nodes.size());
    return ge::SUCCESS;
  }
  auto transpose_node = transpose_nodes.front();

  // step1: 判断tranpose类型，场景1、3走Transpose保留模板（不改图），场景2走Transpose消除模板（改图）
  // 场景1： 尾轴转置， 需要UB重排，Transpose节点保留；
  // 场景2：非尾轴转置，尾轴大于等于512Byte，不需要UB重排，Transpose删除，刷新load/store表示；
  // 场景3：非尾轴转置，尾轴小于等于512Byte，需要UB重排，Transpose节点保留；
  bool transpose_need_convert = IsTransposeNeedConvert(graph, transpose_node);
  if (transpose_need_convert == true) {
    GE_CHK_STATUS_RET(TransposeConvertProcess(graph, transpose_node), "TransposeConvertProcess failed");
  }
  graphs.emplace_back(graph);
  return ge::SUCCESS;
}
}