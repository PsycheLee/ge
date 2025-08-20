/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "ffts_subgraph_converter.h"
#include "lowering/graph_converter.h"
#include "engine/aicore/converter/aicore_ffts_node_converter.h"
#include "sgt_plugin_manager.h"
#include "ffts_plus_proto_transfer.h"
#include "engine/aicore/fe_rt2_common.h"

namespace gert {
namespace{
const LowerResult *LoweringFFTSPlusStaticSubgraph(const ge::NodePtr &node, const ge::ComputeGraphPtr &sub_graph,
    const LowerInput &lower_input) {
  FFTSAllMemPara all_args_para;
  auto ret = AllocGraphAllMem(node, sub_graph, lower_input, all_args_para);
  FE_RET_NULL_RET_IF((ret != ge::SUCCESS), "Graph[%s] pre alloc memory failed.", sub_graph->GetName().c_str());
  auto task_info_para = FFTSTaskInfoPreProc(node, all_args_para);
  FE_RET_NULL_RET_IF(task_info_para.empty(), "Task info pre proc failed.");

  FFTSLowerInput inputs;
  InitStaticFFTSInputs(sub_graph, inputs, lower_input, task_info_para[static_cast<size_t>(TaskPreOutKey::TASK_INFO)]);
  const LowerResult *graph_result = nullptr;
  std::vector<bg::ValueHolderPtr> free_vec;
  std::vector<bg::ValueHolderPtr> alloc_vec;
  HistoryMemInfoPtr *history_mem_info_ptr_ptr = nullptr;
  for (const auto &sub_node : sub_graph->GetDirectNode()) {
    if (sub_node->GetType() == ge::DATA_TYPE) {
      ge::AttrUtils::SetStr(sub_node->GetOpDesc(), ge::kAttrLowingFunc, kLowerFFTSPlusGraphInput);
    }
    FE_RET_NULL_RET_IF((sub_node->GetOpDesc() == nullptr), "Op desc is nullptr.");
    auto lowering_reg = GetFFTSNodeConvertData(sub_node);
    if (lowering_reg == nullptr || lowering_reg->converter == nullptr) {
      GELOGE(ge::FAILED, "Failed to get lowering func for node %s", sub_node->GetName().c_str());
      return nullptr;
    }
    OrderInputs order_inputs;
    ret = ConstructFFTSInputs(sub_node, lowering_reg->require_placement, order_inputs, inputs, all_args_para);
    if (ret != ge::SUCCESS) {
      GELOGE(ge::FAILED, "Failed to construct inputs for node %s.", sub_node->GetName().c_str());
      return nullptr;
    }
    auto ret1 = LoweringFFTSNode(sub_node, inputs, order_inputs.ordered_inputs_list, lowering_reg->converter);
    if (!ret1.IsSuccess()) {
      GELOGE(ge::FAILED, "Failed to lowering node %s, reason %s", sub_node->GetName().c_str(), ret1.GetErrorMessage());
      return nullptr;
    }
    if (LowingNodePostProc(sub_node, free_vec, alloc_vec, history_mem_info_ptr_ptr, &graph_result) == ge::FAILED) {
      GELOGE(ge::FAILED, "Node %s post proc failed.", sub_node->GetName().c_str());
      return nullptr;
    }
  }
  auto task_ret = FFTSTaskAndArgsLaunch({node, lower_input.global_data, false, nullptr, nullptr}, all_args_para,
                                        task_info_para);
  FE_RET_NULL_RET_IF(task_ret.empty(), "Task and args launch failed.");
  alloc_vec.insert(alloc_vec.cbegin(), lower_input.input_addrs.cbegin(), lower_input.input_addrs.cend());
  ret = LoweringGraphPostProc(graph_result, task_ret, free_vec, alloc_vec);
  FE_RET_NULL_RET_IF((ret != ge::SUCCESS), "Lowering graph post proc failed.");
  return graph_result;
}

LowerResult LoweringFFTSPlusStaticGraph(const ge::NodePtr &node, const LowerInput &lower_input) {
  if ((node == nullptr) || !IsFftsSubgraphNode(node)) {
    return {HyperStatus::ErrorStatus(static_cast<const char *>("Not FFTSPlus graph.")), {}, {}, {}};
  }
  LOWER_REQUIRE_NOTNULL(node->GetOpDesc());
  auto root_graph = ge::GraphUtils::FindRootGraph(node->GetOwnerComputeGraph());
  LOWER_REQUIRE_NOTNULL(root_graph);
  auto sub_graph = root_graph->GetSubgraph(node->GetOpDesc()->GetSubgraphInstanceName(0U));
  LOWER_REQUIRE_NOTNULL(sub_graph, "Root graph %s has no subgraph named %s", root_graph->GetName().c_str(),
                        node->GetOpDesc()->GetSubgraphInstanceName(0U).c_str());
  GELOGD("Starting to lower FFTSPlus static graph %s.", sub_graph->GetName().c_str());
  auto net_output = sub_graph->FindFirstNodeMatchType(ge::NETOUTPUT);
  LOWER_REQUIRE_NOTNULL(net_output, "Graph %s has no net-output node", sub_graph->GetName().c_str());
  ge::AttrUtils::SetStr(net_output->GetOpDesc(), ge::kAttrLowingFunc, kLowerFFTSPlusGraphOutput);
  const LowerResult *lower_ret = LoweringFFTSPlusStaticSubgraph(node, sub_graph, lower_input);
  LOWER_REQUIRE_NOTNULL(lower_ret, "Lowering static graph[%s] failed.", sub_graph->GetName().c_str());
  return *lower_ret;
}
REGISTER_NODE_CONVERTER(ge::kFFTSStaticGraphLowerFunc.c_str(), LoweringFFTSPlusStaticGraph);
}  // namespace
ge::graphStatus InitStaticFFTSInputs(const ge::ComputeGraphPtr &sub_graph, FFTSLowerInput &inputs,
                                     const LowerInput &lower_input, const bg::ValueHolderPtr task_info) {
  uint32_t window_size = 0;
  uint32_t thread_dim = 0;
  for (const auto &sub_node : sub_graph->GetDirectNode()) {
    if (!sub_node->GetOpDesc()->HasAttr(kFFTSWindowSize)) {
      continue;
    }
    (void)ge::AttrUtils::GetInt(sub_node->GetOpDesc(), kFFTSWindowSize, window_size);
    (void)ge::AttrUtils::GetInt(sub_node->GetOpDesc(), kFFTSThreadDim, thread_dim);
    if (window_size == 0 || thread_dim == 0) {
      GELOGE(ge::FAILED, "Window size[%u] or thread dim[%u] is invalid.", window_size, thread_dim);
      return ge::GRAPH_FAILED;
    }
    break;
  }
  if (window_size > 0) {
    inputs.thread_dim = bg::ValueHolder::CreateConst(&thread_dim, sizeof(thread_dim));
    inputs.window_size = bg::ValueHolder::CreateConst(&window_size, sizeof(window_size));
    inputs.ffts_mem_allocator = bg::CreateFftsMemAllocator(inputs.window_size, *(lower_input.global_data));
    FE_ASSERT_NOTNULL(inputs.ffts_mem_allocator);
  }
  inputs.global_data = lower_input.global_data;
  inputs.task_info = task_info;
  return ge::GRAPH_SUCCESS;
}
} // namespace gert
