/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_COMPILER_PNE_NPU_NPU_PROCESS_NODE_ENGINE_IMPL_H_
#define AIR_COMPILER_PNE_NPU_NPU_PROCESS_NODE_ENGINE_IMPL_H_

#include <atomic>
#include "dflow/inc/data_flow/pne/process_node_engine.h"
#include "graph/manager/graph_manager.h"

namespace ge {
class NpuProcessNodeEngineImpl : public ProcessNodeEngineImpl {
 public:
  explicit NpuProcessNodeEngineImpl(GraphManager *graph_manager);
  ~NpuProcessNodeEngineImpl() override = default;

  Status AddGraph(const ComputeGraphPtr &compute_graph, const std::map<std::string, std::string> &options) const;
  Status RemoveGraph(const uint32_t inner_graph_id) const;
  Status OptimizeGraph(const std::vector<GeTensor> &inputs, ComputeGraphPtr &compute_graph) override;
  Status BuildGraph(ComputeGraphPtr &compute_graph, PneModelPtr &model) override;

 private:
  GraphManager *graph_manager_;
};
}  // namespace ge
#endif  // AIR_COMPILER_PNE_NPU_NPU_PROCESS_NODE_ENGINE_IMPL_H_
