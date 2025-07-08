/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef COMPILE_PROCESS_NODE_ENGINE_PS_PROCESS_NODE_ENGINE_H_
#define COMPILE_PROCESS_NODE_ENGINE_PS_PROCESS_NODE_ENGINE_H_

#include <map>
#include <string>
#include <vector>

#include "dflow/compiler/npu/npu_process_node_engine.h"
#include "framework/common/ge_inner_error_codes.h"
#include "framework/common/ge_types.h"
#include "graph/types.h"

namespace ge {
class PsProcessNodeEngine : public NPUProcessNodeEngine {
 public:
  PsProcessNodeEngine() = default;
  ~PsProcessNodeEngine() override = default;

  Status BuildGraph(ComputeGraphPtr &compute_graph, PneModelPtr &model) override;
  const std::string &GetEngineName(const ge::NodePtr &node_ptr = nullptr) const override;
  Status OptimizeGraph(const std::vector<GeTensor> &inputs, ComputeGraphPtr &compute_graph) override;
 private:
  const NodePtr FindFirstEmbeddingNode(const ComputeGraphPtr &root_graph) const;
  int32_t GetEmbeddingGraphFlag(const NodePtr &embedding_identifier) const;
};
} // namespace ge

#endif // COMPILE_PROCESS_NODE_ENGINE_PS_PROCESS_NODE_ENGINE_H_
