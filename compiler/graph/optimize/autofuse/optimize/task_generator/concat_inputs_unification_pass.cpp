/**
* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "optimize/task_generator/concat_inputs_unification_pass.h"

#include "ascir_utils.h"
#include "graph_utils.h"
#include "schedule_utils.h"

namespace optimize {

Status ConcatInputUnificationPass::Run(std::vector<ascir::ImplGraph> &graphs) {
  for (auto &graph : graphs) {
    GE_ASSERT_SUCCESS(RunOneGraph(graph));
  }
  return ge::SUCCESS;
}

Status ConcatInputUnificationPass::RunOneGraph(ascir::ImplGraph &graph) {
  for (const auto &node : graph.GetAllNodes()) {
    if (ge::ops::IsOps<ge::ascir_op::Concat>(node)) {
      const auto need_optimize = NeedOptimize(node);
      GELOGD("graph: %s, node %s need optimize = %d", graph.GetName().c_str(), node->GetNamePtr(),
             static_cast<int32_t>(need_optimize));
      if (need_optimize) {
        GE_ASSERT_SUCCESS(DoOptimize(graph, node));
      }
    }
  }
  return ge::SUCCESS;
}

bool ConcatInputUnificationPass::NeedOptimize(const ge::AscNodePtr &concat_node) {
  constexpr int64_t kDstColSizeLimit = 128;
  constexpr int64_t kCopyNumLimit = 128;
  // 1. 输入shape相同
  if (ascir::utils::AreConcatInputShapesEqual(concat_node) != ge::TriBool::kTrue) {
    GELOGD("input shapes of Concat may not be the same, do not optimize");
    return false;
  }
  // 2. 非首轴concat
  size_t concat_dim;
  bool is_first_dim = false;
  GE_CHK_STATUS_RET(ScheduleUtils::ResolveDiffDim(concat_node, concat_dim, is_first_dim), "ResolveConcatDim failed");
  GE_CHK_BOOL_RET_SPECIAL_STATUS(is_first_dim, false, "concat on the first dim, do not optimize");

  // 3. dst_col_size超过阈值不需要
  const auto dtype_size = ge::GetSizeByDataType(concat_node->outputs[0].attr.dtype);
  GE_WARN_ASSERT(dtype_size > 0, "unsupported output data type");
  const int64_t dst_col_size = ascir::utils::GetConcatDstColSize(*concat_node);
  if (dst_col_size <= 0 || (dst_col_size * dtype_size) > kDstColSizeLimit) {
    GELOGD("dst_col_size = %ld, dtype_size = %d, do not optimize", dst_col_size, dtype_size);
    return false;
  }

  // 4. 输入对齐不需要
  const int32_t kAlignSize = 32 / dtype_size;
  GE_WARN_ASSERT(concat_node->inputs.Size() > 0);
  const auto src_col_size = dst_col_size / static_cast<int64_t>(concat_node->inputs.Size());
  if (src_col_size % kAlignSize == 0) {
    GELOGD("all input size are aligned, src_col_size = %zu, dtype_size = %d, do not optimize", src_col_size,
           dtype_size);
    return false;
  }

  // 5. 输入不能共用
  size_t load_num = 0;
  std::set<const ge::Node *> distinct_nodes;
  for (const auto &in_node : concat_node->GetInDataNodes()) {
    if (!distinct_nodes.emplace(in_node.get()).second) {
      GELOGD("%s: multiple inputs share same input: %s", concat_node->GetNamePtr(), in_node->GetNamePtr());
      return false;
    }
    const auto asc_node = std::dynamic_pointer_cast<ge::AscNode>(in_node);
    GE_WARN_ASSERT(asc_node != nullptr);
    if (asc_node->attr.api.compute_type == ge::ComputeType::kComputeLoad) {
      ++load_num;
    }
  }
  // 6. 输入全来自于Load不需要
  if (load_num == distinct_nodes.size()) {
    GELOGD("All inputs are of compute type Load, no need for optimization");
    return false;
  }

  // 7. 需要增加的Ub2Ub节点数不能超过阈值
  if (load_num > kCopyNumLimit) {
    GELOGD("Load num = %zu, over limit = %zu, do not optimize", load_num, kCopyNumLimit);
    return false;
  }
  return true;
}

Status ConcatInputUnificationPass::DoOptimize(ascir::ImplGraph &graph, const ge::AscNodePtr &concat_node) {
  for (const auto &in_anchor : concat_node->GetAllInDataAnchors()) {
    GE_ASSERT_NOTNULL(in_anchor);
    const auto out_anchor = in_anchor->GetPeerOutAnchor();
    GE_ASSERT_NOTNULL(out_anchor);
    const auto in_node = out_anchor->GetOwnerNode();
    GE_ASSERT_NOTNULL(in_node);
    const auto asc_node = std::dynamic_pointer_cast<ge::AscNode>(in_node);
    GE_ASSERT_NOTNULL(asc_node);
    if (asc_node->attr.api.compute_type != ge::ComputeType::kComputeLoad) {
      continue;
    }

    const std::string ub_name = "ub_cpy_" + asc_node->GetName();
    ge::ascir_op::Ub2ub ub2ub(ub_name.c_str());
    ge::AscNodePtr ub2ub_node = graph.AddNode(ub2ub);
    GE_ASSERT_NOTNULL(ub2ub_node);
    ub2ub_node->attr.sched = asc_node->attr.sched;
    ub2ub_node->attr.api.compute_type = ge::ComputeType::kComputeElewise;
    ub2ub_node->attr.api.type = ge::ApiType::kAPITypeCompute;
    ub2ub_node->attr.api.unit = ge::ComputeUnit::kUnitVector;
    ub2ub_node->outputs[0].attr = asc_node->outputs[0].attr;
    ub2ub_node->outputs[0].attr.buf = {};
    ub2ub_node->outputs[0].attr.que = {};

    GE_ASSERT_SUCCESS(ge::GraphUtils::RemoveEdge(out_anchor, in_anchor));
    GE_ASSERT_SUCCESS(ge::GraphUtils::AddEdge(ub2ub_node->GetOutDataAnchor(0), in_anchor));
    GE_ASSERT_SUCCESS(ge::GraphUtils::AddEdge(out_anchor, ub2ub_node->GetInDataAnchor(0)));
    GELOGD("Ub2ub node: %s added", ub2ub_node->GetNamePtr());
  }
  return ge::SUCCESS;
}
}  // optimize