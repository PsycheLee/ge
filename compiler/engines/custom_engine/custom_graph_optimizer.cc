/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "custom_graph_optimizer.h"

#include "custom_op_factory.h"
#include "common/ge_common/ge_types.h"
#include "graph/utils/attr_utils.h"
#include "common/checker.h"
#include "lowering/kernel_run_context_builder.h"

namespace ge {
CustomGraphOptimizer::~CustomGraphOptimizer() = default;

Status CustomGraphOptimizer::Initialize(const std::map<std::string, std::string> &options,
    ge::OptimizeUtility *const optimize_utility) {
  (void)options;
  (void)optimize_utility;
  return SUCCESS;
}

ge::Status CustomGraphOptimizer::Finalize() {
  return SUCCESS;
}

ge::Status CustomGraphOptimizer::OptimizeOriginalGraph(ge::ComputeGraph &graph) {
  (void)graph;
  return SUCCESS;
}

ge::Status CustomGraphOptimizer::OptimizeFusedGraph(ge::ComputeGraph &graph) {
  (void)graph;
  return SUCCESS;
}

ge::Status CustomGraphOptimizer::OptimizeWholeGraph(ge::ComputeGraph &graph) {
  (void)graph;
  return SUCCESS;
}

ge::Status CustomGraphOptimizer::GetAttributes(ge::GraphOptimizerAttribute &attrs) const {
  attrs.engineName = kEngineNameCustom;
  return SUCCESS;
}

Status CustomGraphOptimizer::OptimizeSubgraphPostProc(ComputeGraph &graph) {
  GELOGI("entering optimize subgraph post proc");
  for (const auto &node : graph.GetAllNodes()) {
    auto op_type = node->GetType();
    AscendString op_type_(op_type.c_str());
    if (CustomOpFactory::IsExistOp(op_type_)) {
      GELOGI("during optimize subgraph post proc, %s is custom op", op_type_.GetString());
      auto *base_custom_op_ptr = CustomOpFactory::CreateCustomOp(op_type_);
      auto *compilable_op_ptr = dynamic_cast<CompilableOp *>(base_custom_op_ptr);
      if (compilable_op_ptr == nullptr) {
        GELOGI("%s is custom op but did not implement compilable_op", op_type_.GetString());
        continue;
      }
      const auto op_compile_context_holder = gert::KernelRunContextBuilder().Build(node->GetOpDesc());
      const auto op_compile_context = reinterpret_cast<gert::OpCompileContext *>(op_compile_context_holder.context_);
      GELOGI("call compile for custom op %s", op_type_.GetString());
      compilable_op_ptr->Compile(op_compile_context);
    }
  }
  return SUCCESS;
}
} // namespace ge
