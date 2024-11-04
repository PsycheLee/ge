/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_CORE_BUILDER_EXECUTION_DATA_BUILDER_EXECUTION_DATA_BUILDER_H_
#define AIR_CXX_RUNTIME_V2_CORE_BUILDER_EXECUTION_DATA_BUILDER_EXECUTION_DATA_BUILDER_H_
#include "core/builder/graph_executor_builder.h"
namespace gert {
class ExecutionDataBuilder {
 public:
  explicit ExecutionDataBuilder(GraphExecutorBuilder &executor_builder) : executor_builder_(executor_builder) {}
  virtual ~ExecutionDataBuilder() = default;

  virtual ResourceGuardPtr Build() = 0;
  /**
   * 获取ExecutionData中nodes相同顺序的、执行图上node与ExecutionData上node的pair列表
   * @return
   */
  virtual std::vector<std::pair<ge::FastNode *, Node *>> &GetOrderedGraphToExeNodes() = 0;

  virtual std::pair<ExeGraphExecutor::ExecuteFunc, ExeGraphExecutor::ExecuteWithCallbackFunc> GetExecuteFunc()
      const = 0;

  static bool HasOutputsNeedCreate(const ge::FastNode &node);

 protected:
  GraphExecutorBuilder &GetExecutorBuilder() {
    return executor_builder_;
  }
  const GraphExecutorBuilder &GetExecutorBuilder() const {
    return executor_builder_;
  }
  ge::graphStatus CreateKernelOutputs(vector<std::pair<ge::FastNode *, Node *>> &graph_nodes_to_executor_node) const;

 private:
  GraphExecutorBuilder &executor_builder_;
};
}  // namespace gert
#endif  // AIR_CXX_RUNTIME_V2_CORE_BUILDER_EXECUTION_DATA_BUILDER_EXECUTION_DATA_BUILDER_H_
