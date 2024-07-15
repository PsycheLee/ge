/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_COMPILER_GRAPH_BUILD_ASSIGN_SUB_STREAM_PASS_H_
#define AIR_CXX_COMPILER_GRAPH_BUILD_ASSIGN_SUB_STREAM_PASS_H_
#include <vector>
#include "logical_stream_allocator.h"

namespace ge {
class AssignSubStreamPass : public LogicalStreamPass {
 public:
  using Branches = std::vector<std::vector<NodePtr>>;
  enum class ExecuteMode { kParallel = 0, kStrictSerial = 1, kPartialSerial = 2, kInvalidMode = 3 };
  STREAM_PASS_DEFAULT_FUNC(AssignSubStreamPass);
  Status Run(ComputeGraphPtr graph, const std::vector<SubgraphPtr> &subgraphs, Context &context) override;

 private:
  Status GetExecuteModeInnerThread(const ComputeGraphPtr &graph);
  Status SetExecuteInfo(const ComputeGraphPtr &graph);
  static Status CheckAndSetSubStreamId(const OpDescPtr &op_desc, int64_t sub_stream_id);
  static Status GraphPartitonToBranches(const ComputeGraphPtr &graph, Branches &branches);
  Status SetExecuteInfoByBranches(const ComputeGraphPtr &graph, Branches &branches);
  Status SetExecuteInfoByGraph(const ComputeGraphPtr &graph) const;

  ExecuteMode execute_mode_{ExecuteMode::kInvalidMode};
  int64_t sub_stream_id_{0};
};
}  // namespace ge
#endif  // AIR_CXX_COMPILER_GRAPH_BUILD_ASSIGN_SUB_STREAM_PASS_H_
