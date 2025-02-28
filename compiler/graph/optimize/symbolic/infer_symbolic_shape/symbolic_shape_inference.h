/* Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_SYMBOLIC_INFER_SYMBOLIC_SHAPE_SYMBOLIC_SHAPE_INFERENCE_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_SYMBOLIC_INFER_SYMBOLIC_SHAPE_SYMBOLIC_SHAPE_INFERENCE_H_

#include "ge_common/ge_api_types.h"
#include "graph/compute_graph.h"
#include "exe_graph/runtime/infer_symbol_shape_context.h"
#include "register/op_impl_kernel_registry.h"

namespace ge {
class SymbolicShapeInference {
 public:
  Status Infer(const ComputeGraphPtr &graph) const;

 private:
  Status InferOneNode(NodePtr &node) const;
  Status UpdateSymbolShapeAndDtypeToPeerInputs(const NodePtr &node, bool need_update_dtype = false) const;
  bool IsSameSymbolicTensor(const GeTensorDescPtr &src, const GeTensorDescPtr &dst) const;
  bool NoNeedSymbolicShapeInfer(const NodePtr &node) const;
  Status UseStaticShapeIfWeCan(NodePtr &node, OpDescPtr &op_desc) const;
  Status DoInferAndUpdate(NodePtr &node, OpDescPtr &op_desc,
                          const gert::OpImplKernelRegistry::OpImplFunctionsV2 &func) const;
};
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_SYMBOLIC_INFER_SYMBOLIC_SHAPE_SYMBOLIC_SHAPE_INFERENCE_H_
