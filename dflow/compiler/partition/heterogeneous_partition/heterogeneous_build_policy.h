/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_GE_COMPILE_PNE_PARTITION_HETEROGENEOUS_PARTITION_HETEROGENEOUS_BUILD_POLICY_H
#define D_GE_COMPILE_PNE_PARTITION_HETEROGENEOUS_PARTITION_HETEROGENEOUS_BUILD_POLICY_H

#include "dflow/compiler/partition/base/base_subgraph_build_policy.h"
#include "framework/common/types.h"

namespace ge {
// policy of build subgraphs
class HeterogeneousBuildPolicy : public BaseSubgraphBuildPolicy {
 public:
  HeterogeneousBuildPolicy() : BaseSubgraphBuildPolicy(PartitionSubgraphType::kDefaultSubgraph, true) {}
  ~HeterogeneousBuildPolicy() override = default;
  bool IsNeedBuildSubgraph(const NodesClusterPtr &cluster) const override;
  std::string GetPneEngineName(const NodesClusterPtr &cluster) const;

  // Strategy for generating subgraph name
  std::string GetSubgraphName(const NodesClusterPtr &cluster) const override;
};
}  // namespace ge
#endif  // D_GE_COMPILE_PNE_PARTITION_HETEROGENEOUS_PARTITION_HETEROGENEOUS_BUILD_POLICY_H
