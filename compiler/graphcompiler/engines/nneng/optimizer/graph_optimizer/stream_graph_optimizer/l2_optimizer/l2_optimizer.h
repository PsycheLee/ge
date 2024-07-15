/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_STREAM_GRAPH_OPTIMIZER_L2_OPTIMIZER_L2_OPTIMIZER_H_
#define FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_STREAM_GRAPH_OPTIMIZER_L2_OPTIMIZER_L2_OPTIMIZER_H_

#include "graph/compute_graph.h"
#include "runtime/base.h"
#include "register/graph_optimizer/graph_optimize_register_error_codes.h"

namespace fe {
class L2Optimizer {
 public:
  explicit L2Optimizer(const std::string &engine_name);

  ~L2Optimizer();
  Status GetL2DataAlloc(ge::ComputeGraph &stream_graph, uint64_t mem_base, const rtStream_t &streamId) const;
  Status UpdateInputForL2Fusion(const ge::ComputeGraph &stream_graph) const;
  Status UpdateDDRForL2Fusion(const ge::ComputeGraph &stream_graph, uint64_t mem_base) const;

 private:
  std::string engine_name_;
};
using L2OptimizerPtr = std::shared_ptr<L2Optimizer>;
}  // namespace fe
#endif  // FUSION_ENGINE_OPTIMIZER_GRAPH_OPTIMIZER_STREAM_GRAPH_OPTIMIZER_L2_OPTIMIZER_L2_OPTIMIZER_H_
