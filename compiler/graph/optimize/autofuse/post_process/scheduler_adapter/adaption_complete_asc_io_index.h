/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef CANN_GRAPH_ENGINE_ADAPTION_COMPLETE_ASC_IO_INDEX_H
#define CANN_GRAPH_ENGINE_ADAPTION_COMPLETE_ASC_IO_INDEX_H

#include "common/checker.h"
#include "graph/optimize/autofuse/post_process/post_process_util.h"
#include "graph/optimize/autofuse/lowering/loop_ascir_ops.h"

namespace ge {
namespace asc_adapt {
inline Status CompleteAscIoIndex(AscGraph &asc_graph, const NodePtr &asc_node) {
  // asc graph输入输出index值对应设置
  int64_t index = -1;
  auto input_nodes = asc_graph.GetInputNodes();
  for (const auto &input_node : input_nodes) {
    if (input_node->GetType() != kDataType) {
      GELOGW("input_node %s(%s) is not data type", input_node->GetNamePtr(), input_node->GetType().c_str());
      continue;
    }
    // data添加index
    const auto attr = input_node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
    GE_ASSERT_NOTNULL(attr);
    auto *data_attr = dynamic_cast<AscDataIrAttrDef *>(attr->ir_attr.get());
    GE_ASSERT_NOTNULL(data_attr);
    GE_ASSERT_SUCCESS(data_attr->SetIndex(++index));
    GELOGD("node: %s(%s) now index=%ld", input_node->GetNamePtr(), input_node->GetType().c_str(), index);
  }
  auto &inter_attrs = GetInterAttrs(asc_node->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>());
  GE_ASSERT_NOTNULL(&inter_attrs);
  auto output_nodes = inter_attrs.fused_subgraph_outputs;

  // Eliminate Duplicates
  RemoveDuplicates(output_nodes);

  index = -1;
  for (const auto &output_node : output_nodes) {
    if (output_node->GetType() != kOutputType) {
      GELOGW("output_node %s(%s) is not output type", output_node->GetNamePtr(), output_node->GetType().c_str());
      continue;
    }
    // output添加index
    const auto attr = output_node->GetOpDesc()->GetAttrsGroup<AscNodeAttr>();
    GE_ASSERT_NOTNULL(attr);
    auto *output_attr = dynamic_cast<ascir_op::Output::AscOutputIrAttrDef *>(attr->ir_attr.get());
    GE_ASSERT_NOTNULL(output_attr);
    GE_ASSERT_SUCCESS(output_attr->SetIndex(++index));
    GELOGD("node: %s(%s) now index=%ld", output_node->GetNamePtr(), output_node->GetType().c_str(), index);
  }
  return SUCCESS;
}

inline Status CompleteIndexAttrForAscGraph(const ComputeGraphPtr &ge_or_fused_asc_backend_graph) {
  GE_ASSERT_SUCCESS(ProcessAscBackendNodes(ge_or_fused_asc_backend_graph, CompleteAscIoIndex, "complete_asc_io_index"));
  return SUCCESS;
}
}  // namespace asc_adapt
}  // namespace ge
#endif  // CANN_GRAPH_ENGINE_ADAPTION_COMPLETE_ASC_IO_INDEX_H
