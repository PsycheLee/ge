/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_GE_COMPILE_PNE_PARTITION_PARALLEL_PIPELINE_BUILD_POLICY_H
#define D_GE_COMPILE_PNE_PARTITION_PARALLEL_PIPELINE_BUILD_POLICY_H

#include "graph/partition/base_subgraph_build_policy.h"
#include "framework/common/types.h"
namespace ge {
class ParallelPipelineBuildPolicy : public BaseSubgraphBuildPolicy {
 public:
  ParallelPipelineBuildPolicy() : BaseSubgraphBuildPolicy(PartitionSubgraphType::kDefaultSubgraph, true) {}
  ~ParallelPipelineBuildPolicy() override = default;

  bool IsNeedBuildSubgraph(const NodesClusterPtr &cluster) const override;
  // 生成子图名的策略
  std::string GetSubgraphName(const NodesClusterPtr &cluster) const override;
};
} // namespace ge
#endif  // D_GE_COMPILE_PNE_PARTITION_PARALLEL_PIPELINE_BUILD_POLICY_H
