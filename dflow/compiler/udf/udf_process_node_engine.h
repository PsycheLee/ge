/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef UDF_UDF_PROCESS_NODE_ENGINE_H
#define UDF_UDF_PROCESS_NODE_ENGINE_H

#include "dflow/inc/data_flow/pne/process_node_engine.h"

namespace ge {
class UdfProcessNodeEngine : public ProcessNodeEngine {
 public:
  UdfProcessNodeEngine() {
    engine_id_ = PNE_ID_UDF;
  }
  ~UdfProcessNodeEngine() override = default;

  Status Initialize(const std::map<std::string, std::string> &options) override;

  Status Finalize() override;

  Status OptimizeGraph(const std::vector<GeTensor> &inputs, ComputeGraphPtr &compute_graph) override;

  Status BuildGraph(ComputeGraphPtr &compute_graph, PneModelPtr &model) override;

  const std::string &GetEngineName(const ge::NodePtr &node_ptr = nullptr) const override {
    (void)node_ptr;
    return engine_id_;
  }

  Status ParallelPartition(ComputeGraphPtr &compute_graph) override;

  void SetImpl(ProcessNodeEngineImplPtr impl) override {
    impl_ = impl;
  }
};
}  // namespace ge

#endif  // UDF_UDF_PROCESS_NODE_ENGINE_H_
