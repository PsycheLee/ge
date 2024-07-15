/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "exe_graph/runtime/extended_kernel_context.h"
#include "graph/ge_error_codes.h"
#include "register/kernel_registry_impl.h"
#include "kernel/tensor_attr.h"
#include "kernel/kernel_log.h"

namespace gert {
namespace kernel {
ge::graphStatus CheckOutputShapesEmpty(KernelContext *context) {
  if (context == nullptr) {
    GELOGE(ge::FAILED, "[R2][Kernel][CheckOutShape]Context is null.");
    return ge::GRAPH_FAILED;
  }
  auto extend_context = reinterpret_cast<ExtendedKernelContext *>(context);
  auto compute_node_info = extend_context->GetComputeNodeInfo();
  if (compute_node_info == nullptr) {
    GELOGE(ge::FAILED, "[R2][Kernel][CheckOutShape]Compute node is null.");
    return ge::GRAPH_FAILED;
  }
  size_t out_num = compute_node_info->GetOutputsNum();
  // no output do as normal
  bool all_empty = (out_num != 0U);
  for (size_t i = 0U; i < out_num; ++i) {
    auto storage_shape = context->GetInputPointer<StorageShape>(i);
    if (storage_shape == nullptr) {
      GELOGE(ge::FAILED, "[R2][Kernel][CheckOutShape]Storage shape of index:%zu is null.", i);
      return ge::GRAPH_FAILED;
    }
    auto &shape = storage_shape->GetStorageShape();
    bool empty = false;
    for (size_t j = 0U, dim_num = shape.GetDimNum(); j < dim_num; ++j) {
      if (shape[j] == 0) {
        empty = true;
        break;
      }
    }
    if (!empty) {
      all_empty = false;
      break;
    }
  }
  auto cond = context->GetOutputPointer<uint32_t>(0);
  if (cond == nullptr) {
    GELOGE(ge::FAILED, "[R2][Kernel][CheckOutShape]Output pointer is null.");
    return ge::GRAPH_FAILED;
  }
  GELOGD("Node[%s] check output empty result is:%d.", compute_node_info->GetNodeName(), all_empty);
  (*cond) = all_empty ? 0U : 1U;
  return ge::GRAPH_SUCCESS;
}
REGISTER_KERNEL(CheckOutputShapesEmpty).RunFunc(CheckOutputShapesEmpty);
}  // namespace kernel
}  // namespace gert
