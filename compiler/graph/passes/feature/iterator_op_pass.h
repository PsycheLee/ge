/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef GE_GRAPH_PASSES_ITERATOR_OP_PASS_H_
#define GE_GRAPH_PASSES_ITERATOR_OP_PASS_H_

#include "external/graph/graph.h"
#include "inc/graph_pass.h"
#include "runtime/rt.h"

namespace ge {
class IteratorOpPass : public GraphPass {
 public:
  IteratorOpPass() {}

  virtual ~IteratorOpPass() {}

  Status Run(ge::ComputeGraphPtr graph);

  Status GetVariableValue(uint64_t session_id, const ge::GeTensorDesc &tensor_desc,
                          const std::string &var_name, void *dest) const;

 private:
  /// @brief Insert EndOfSequence node
  /// @param preNode
  /// @param graph
  /// @return ge::NodePtr
  ge::NodePtr InsertEndOfSequenceNode(const ge::NodePtr &pre_node, const ge::NodePtr &memcpy_node,
                                      const ge::ComputeGraphPtr &graph) const;
  /// @brief Create a EndOfSequence Op object
  /// @param preNode
  /// @return ge::OpDescPtr
  ge::OpDescPtr CreateEndOfSequenceOp(const ge::NodePtr &pre_node) const;

  /// @brief Insert memcpy node
  /// @param preNode
  /// @param graph
  /// @return ge::NodePtr
  ge::NodePtr InsertMemcpyAsyncNode(const ge::NodePtr &pre_node, const ge::ComputeGraphPtr &graph);

  /// @brief Create a Memcpy Async Op object
  /// @param preNode
  /// @return ge::OpDescPtr
  ge::OpDescPtr CreateMemcpyAsyncOp(const ge::NodePtr &pre_node) const;

  Status SetRtContext(uint64_t session_id, uint32_t graph_id, rtContext_t rt_context, rtCtxMode_t mode);
};
}  // namespace ge
#endif  // GE_GRAPH_PASSES_ITERATOR_OP_PASS_H_
