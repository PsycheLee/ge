/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef COMPILE_PROCESS_NODE_ENGINE_NPU_PROCESS_NODE_ENGINE_H_
#define COMPILE_PROCESS_NODE_ENGINE_NPU_PROCESS_NODE_ENGINE_H_

#include <map>
#include <string>
#include <vector>

#include "inc/framework/pne/process_node_engine.h"
#include "framework/common/ge_inner_error_codes.h"
#include "framework/common/ge_types.h"
#include "graph/types.h"
#include "dflow/compiler/npu/npu_process_node_engine_impl.h"

namespace ge {
class NPUProcessNodeEngine : public ProcessNodeEngine {
 public:
  Status Initialize(const std::map<std::string, std::string> &options) override;

  Status Finalize() override;

  Status ParallelPartition(ComputeGraphPtr &compute_graph) override;

  Status AddGraph(const ComputeGraphPtr &compute_graph, const map<std::string, std::string> &options) override;

  Status RemoveGraph(const uint32_t graph_id) override;

  Status OptimizeGraph(const std::vector<GeTensor> &inputs, ComputeGraphPtr &compute_graph) override;

  Status BuildGraph(ComputeGraphPtr &compute_graph, PneModelPtr &model) override;

  const std::string &GetEngineName(const ge::NodePtr &node_ptr = nullptr) const override;

  void SetImpl(ProcessNodeEngineImplPtr impl) override;

 private:
  static bool IsPartitioned(const ComputeGraphPtr &compute_graph);

  NpuProcessNodeEngineImpl *engine_impl_ = nullptr;
};
}  // namespace ge

#endif  // COMPILE_PROCESS_NODE_ENGINE_NPU_PROCESS_NODE_ENGINE_H_
