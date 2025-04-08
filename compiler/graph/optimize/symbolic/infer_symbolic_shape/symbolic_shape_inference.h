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
#include "graph/optimize/symbolic/symbolic_kernel_factory.h"

namespace ge {
class SymbolicShapeInference {
 public:
  /**
   * 符号化，根据本次执行的输入 shape、Data 节点的 -1 标注，将未知维度的 shape 符号化，并将符号化的 shape 保存到 graph
   * 的属性中。
   *
   * 默认的符号化规则为：
   * 1. 若确定某维度为固定值，则创建常量符号
   * 2. 若某维度为动态，则创建变量符号
   * 3. 若两个动态维度对应的`graph_inputs` Tensor 中的实际值相同，先创建不同符号，后续由guard消减符号，减少重编译次数
   *
   * 若外部用户指定了符号，那么要求：外部用户需要一次执行全部输入 Data 的符号，此时直接使用外部用户指定的符号
   */
  static Status Symbolize(const ComputeGraphPtr &graph, const std::vector<GeTensor> &graph_inputs);

  Status Infer(const ComputeGraphPtr &graph) const;

 private:
  graphStatus CheckOutputSymbolDimNumValid(const OpDescPtr &op_desc) const;
  graphStatus PrintSymbolShapeInfo(const OpDescPtr &op_desc, const std::string &stage) const;
  Status SimplifyTensorSymbol(const GeTensorDescPtr &ge_tensor_desc) const;
  Status Simplify(const ComputeGraphPtr &graph) const;
  Status InferOneNode(NodePtr &node) const;
  Status UpdateSymbolShapeAndDtypeToPeerInputs(const NodePtr &node, bool need_update_dtype = false) const;
  bool IsSameSymbolicTensor(const GeTensorDescPtr &src, const GeTensorDescPtr &dst) const;
  bool NoNeedSymbolicShapeInfer(const NodePtr &node) const;
  Status UseStaticShapeIfWeCan(OpDescPtr &op_desc) const;
  Status DoComputeAndUpdate(const NodePtr &node, const OpDescPtr &op_desc,
                            const InferSymbolComputeKernelFunc &kernel_func) const;
  Status DoInferAndUpdate(const NodePtr &node, const OpDescPtr &op_desc,
                          const gert::OpImplKernelRegistry::OpImplFunctionsV2 *func) const;
};
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_AUTOFUSE_SYMBOLIC_INFER_SYMBOLIC_SHAPE_SYMBOLIC_SHAPE_INFERENCE_H_
