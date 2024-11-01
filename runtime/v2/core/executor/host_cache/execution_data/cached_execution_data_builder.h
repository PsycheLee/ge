/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_CORE_BUILDER_EXECUTION_DATA_BUILDER_CACHED_EXECUTION_DATA_BUILDER_H_
#define AIR_CXX_RUNTIME_V2_CORE_BUILDER_EXECUTION_DATA_BUILDER_CACHED_EXECUTION_DATA_BUILDER_H_
#include <utility>
#include "cached_execution_data.h"
#include "core/executor/host_cache/executor/cached_executor.h"
#include "core/executor/priority_topological/execution_data/priority_topological_execution_data_builder.h"
namespace gert {
class CachedExecutionDataBuilder : public ExecutionDataBuilder {
 public:
  explicit CachedExecutionDataBuilder(GraphExecutorBuilder &executor_builder);

  ResourceGuardPtr Build() override;
  ResourceGuardPtr Build(GraphNode &graph_nodes);

  std::vector<std::pair<ge::FastNode *, Node *>> &GetOrderedGraphToExeNodes() override {
    return topo_ed_builder_.GetOrderedGraphToExeNodes();
  }

  std::pair<ExeGraphExecutor::ExecuteFunc, ExeGraphExecutor::ExecuteWithCallbackFunc> GetExecuteFunc() const override {
    return {ExecuteWithCache, ExecuteWithCacheWithCallback};
  }

private:
  ge::graphStatus InitFrozenIndegree(const CachedExecutionData *execution_data, GraphNode &graph_nodes);

  PriorityTopologicalExecutionDataBuilder topo_ed_builder_;
};

class ExecutionDataWithCacheBuilder : public ExecutionDataBuilder {
 public:
  explicit ExecutionDataWithCacheBuilder(GraphExecutorBuilder &executor_builder);

  ResourceGuardPtr Build() override;

  std::vector<std::pair<ge::FastNode *, Node *>> &GetOrderedGraphToExeNodes() override {
    return empty_;
  }

  std::pair<ExeGraphExecutor::ExecuteFunc, ExeGraphExecutor::ExecuteWithCallbackFunc> GetExecuteFunc() const override {
    return {ExecuteWithCache, ExecuteWithCacheWithCallback};
  }

 private:
  std::vector<std::pair<ge::FastNode *, Node *>> empty_;
};
}  // namespace gert
#endif  // AIR_CXX_RUNTIME_V2_CORE_BUILDER_EXECUTION_DATA_BUILDER_CACHED_EXECUTION_DATA_BUILDER_H_
