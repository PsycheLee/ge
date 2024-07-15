/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef D_BASE_GRAPH_PARTITION_SUBGRAPH_BUILDER_FOR_OPTIMIZATION_H
#define D_BASE_GRAPH_PARTITION_SUBGRAPH_BUILDER_FOR_OPTIMIZATION_H

#include "graph/partition/base_subgraph_builder.h"
namespace ge {
class SubgraphBuilderForOptimization : public BaseSubgraphBuilder {
 public:
  SubgraphBuilderForOptimization() = default;
  ~SubgraphBuilderForOptimization() override = default;
  Status BuildSubgraph() override;
};
} // namespace ge
#endif  // D_BASE_GRAPH_PARTITION_SUBGRAPH_BUILDER_FOR_OPTIMIZATION_H
