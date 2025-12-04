/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "compile_context.h"
#include "graph/utils/graph_utils_ex.h"
#include "common/memory/tensor_trans_utils.h"

namespace ge {
// todo refactor func name to AddAndCompile
Status CompileContext::Compile(uint32_t graph_id, const ComputeGraphPtr &graph, const std::vector<gert::Tensor> &inputs,
                               const std::map<std::string, std::string> &options, uint64_t session_id) {
  Graph graph_to_add = GraphUtilsEx::CreateGraphFromComputeGraph(graph);  // todo check if need more info in graph
  GE_ASSERT_SUCCESS(graph_manager_.AddGraph(graph_id, graph_to_add, options, domi::GetContext()));
  GELOGI("[Session: ][AddGraph] success to add slice graph id: %ld", graph_id);
  std::vector<Tensor> inputs_to_ge;
  GE_ASSERT_SUCCESS(TensorTransUtils::TransRtTensorToTensor(inputs, inputs_to_ge, false));
  GE_ASSERT_TRUE(inputs_to_ge.size() == inputs.size());
  GE_ASSERT_SUCCESS(graph_manager_.CompileGraph(graph_id, session_id, inputs_to_ge));
  return SUCCESS;
}

Status CompileContext::Compile(uint32_t graph_id, const ComputeGraphPtr &graph, const std::vector<ge::Tensor> &inputs,
    uint64_t session_id) {
  Graph graph_to_add = GraphUtilsEx::CreateGraphFromComputeGraph(graph);
  GE_ASSERT_SUCCESS(graph_manager_.AddGraph(graph_id, graph_to_add, {}, domi::GetContext()));
  GELOGI("[Session: ][AddGraph] success to add slice graph id: %ld", graph_id);
  GE_ASSERT_SUCCESS(graph_manager_.CompileGraph(graph_id, session_id, inputs));
  return SUCCESS;
}

Status CompileContext::Load(uint32_t graph_id, rtStream_t stream) {
  GraphNodePtr graph_node = nullptr;
  GE_ASSERT_SUCCESS(graph_manager_.GetGraphNode(graph_id, graph_node));
  GE_ASSERT_NOTNULL(graph_node);
  GeRootModelPtr ge_root_model = graph_node->GetGeRootModel();
  GE_CHECK_NOTNULL(ge_root_model);
  GE_ASSERT_SUCCESS(graph_manager_.LoadGraph(graph_id, ge_root_model, graph_node, stream));
  GELOGI("[Session: ][AddGraph] success to load slice_graph_id: %ld", graph_id);
  return SUCCESS;
}

Status CompileContext::Load(uint32_t graph_id, const std::map<AscendString, AscendString> &options,
                            rtStream_t stream) {
  (void)options;
  GraphNodePtr graph_node = nullptr;
  GE_ASSERT_SUCCESS(graph_manager_.GetGraphNode(graph_id, graph_node));
  GE_ASSERT_NOTNULL(graph_node);
  GeRootModelPtr ge_root_model = graph_node->GetGeRootModel();
  GE_CHECK_NOTNULL(ge_root_model);
  GE_ASSERT_SUCCESS(graph_manager_.LoadGraph(graph_id, ge_root_model, graph_node, stream));
  GELOGI("[Session: ][LoadGraph] success to load slice_graph_id: %ld", graph_id);
  return SUCCESS;
}

Status CompileContext::Fork(uint32_t origin_graph_id, uint32_t forked_graph_id) {
  GE_ASSERT_SUCCESS(graph_manager_.ForkGraph(origin_graph_id, forked_graph_id));
  GELOGI("[Session: ][ForkGraph] success to fork graph: %u from graph:%u", forked_graph_id, origin_graph_id);
  return SUCCESS;
}
bool CompileContext::IsGraphNeedRebuild(uint32_t graph_id) {
  return graph_manager_.IsGraphNeedRebuild(graph_id);
}

Status CompileContext::GetCompiledGraphSummary(uint32_t graph_id, CompiledGraphSummaryPtr &summary) const {
  GE_ASSERT_SUCCESS(graph_manager_.GetCompiledGraphSummary(graph_id, summary));
  GELOGI("[Session: ][GetCompiledGraphSummary] success to get compiled graph: %u", graph_id);
  return SUCCESS;
}
} // ge