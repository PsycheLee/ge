/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "ffts_subgraph_converter.h"
#include "ffts_plus_common.h"
#include "lowering/graph_converter.h"
#include "engine/aicore/converter/aicore_ffts_node_converter.h"
#include "engine/node_converter_utils.h"
#include "sgt_plugin_manager.h"
#include "ffts_plus_proto_transfer.h"
#include "engine/aicore/fe_rt2_common.h"

namespace gert {
namespace {
void FFTSGraphPreThread(const ge::ComputeGraphPtr sub_graph, const LowerInput &lower_input,
                        std::vector<bg::ValueHolderPtr> &ret) {
  auto pre_thread_func = SgtPluginManager::GetInstance().GetPreThreadFunc();
  if (pre_thread_func == nullptr) {
    GELOGE(ge::FAILED, "Graph pre thread func is null.");
    return;
  }
  std::vector<bg::ValueHolderPtr> input_addr(lower_input.input_addrs.cbegin(), lower_input.input_addrs.cend());
  (void)pre_thread_func(sub_graph, lower_input.input_shapes, input_addr, ret);
  return;
}

bg::ValueHolderPtr FFTSCommonUpdate(const ge::ComputeGraphPtr sub_graph, std::vector<bg::ValueHolderPtr> &thread_info,
                                    std::vector<bg::ValueHolderPtr>& task_info_para) {
  std::vector<int32_t> ctx_id_vec;
  (void)ge::AttrUtils::GetListInt(sub_graph, "_all_ctx_id_list", ctx_id_vec);
  GE_ASSERT_TRUE(!ctx_id_vec.empty());
  auto ids_holder = bg::CreateContVecHolder(ctx_id_vec);
  std::vector<bg::ValueHolderPtr> inputs;
  inputs.reserve(static_cast<size_t>(CommonUpdateIn::kNumMax));
  inputs.emplace_back(ids_holder);
  // threaddim && windowsize
  inputs.emplace_back(thread_info[static_cast<size_t>(PreThreadOut::kThreadDim)]);
  inputs.emplace_back(thread_info[static_cast<size_t>(PreThreadOut::kWindowSize)]);
  inputs.emplace_back(task_info_para[static_cast<size_t>(TaskPreOutKey::TASK_INFO)]);
  auto update_ret = bg::ValueHolder::CreateVoid<bg::ValueHolder>("FftsUpdateCommonCtx", inputs);
  return update_ret;
}

bg::ValueHolderPtr FFTSSetSkipCtx(const FFTSLowerInput &inputs, std::vector<uint32_t> &out_ctx_id_v,
                                  bg::ValueHolderPtr task_info, std::vector<bg::ValueHolderPtr> &pre_thread) {
  auto ctx_holder = bg::CreateContVecHolder(out_ctx_id_v);
  return bg::ValueHolder::CreateSingleDataOutput("FFTSSetSkipCtx", {inputs.skip_ctx_holder, task_info,
    pre_thread[static_cast<size_t>(PreThreadOut::kThreadDim)], ctx_holder});
}

/*
 *                NodeA     NodeB   Node.n   FFTSUpdateCommon
 *                     \     \       |             /
 *                      \     \      |            /
 *                          FFTSSetSkipCtx       /
 *                                     |        /
 *                             FFTSTaskAndArgsCopy
 *                                     |
 *                           LaunchFFTSPlusTaskNoCopy
 *                                     |
 *                              FFTSRollbackSkipCtx
 * */
ge::Status FFTSDependProc(const LowerResult *graph_result, bg::ValueHolderPtr skip_ret,
    const FFTSLowerInput &inputs, bg::ValueHolderPtr task_info, const std::vector<bg::ValueHolderPtr> &task_ret) {
  for (const auto &order_holder : graph_result->order_holders) {
    FE_ASSERT_HYPER_SUCCESS(bg::ValueHolder::AddDependency(order_holder, skip_ret));
  }
  auto graph_res = const_cast<LowerResult*>(graph_result);
  graph_res->order_holders.clear();
  graph_res->order_holders.emplace_back(skip_ret);
  auto rollback_ctx = bg::ValueHolder::CreateVoid<bg::ValueHolder>("FFTSRollbackSkipCtx",
                                                                   {inputs.skip_ctx_holder, task_info});
  FE_ASSERT_HYPER_SUCCESS(bg::ValueHolder::AddDependency(task_ret[static_cast<size_t>(TaskProcKey::TASK_LAUNCH)],
                                                         rollback_ctx));
  return ge::SUCCESS;
}

ge::Status InitFFTSInputs(FFTSLowerInput &inputs, const LowerInput &lower_input,
                          const bg::ValueHolderPtr task_info, const std::vector<bg::ValueHolderPtr> &pre_thread) {
  inputs.global_data = lower_input.global_data;
  inputs.task_info = task_info;
  inputs.thread_dim = pre_thread[static_cast<size_t>(PreThreadOut::kThreadDim)];
  inputs.window_size = pre_thread[static_cast<size_t>(PreThreadOut::kWindowSize)];
  inputs.ffts_mem_allocator = bg::CreateFftsMemAllocator(pre_thread[static_cast<size_t>(PreThreadOut::kWindowSize)],
                                                         *(lower_input.global_data));
  FE_ASSERT_NOTNULL(inputs.ffts_mem_allocator);
  inputs.ffts_thread_fun = SgtPluginManager::GetInstance().GetThreadFunc();
  inputs.skip_ctx_holder = bg::ValueHolder::CreateSingleDataOutput("FFTSSkipCtxHolder", {});
  FE_ASSERT_NOTNULL(inputs.skip_ctx_holder);
  return ge::SUCCESS;
}

ge::Status FFTSSubGraphTransfer(const ge::NodePtr &node, const ge::ComputeGraphPtr &sub_graph,
    const LoweringGlobalData *global_data, size_t &total_size, std::unique_ptr<uint8_t[]> &pre_data_ptr) {
  std::map<uint32_t, ge::OpDescPtr> op_by_index;
  for (const auto &sub_node : sub_graph->GetDirectNode()) {
    const auto &sub_desc = sub_node->GetOpDesc();
    GELOGD("[%s] Init Sgt node[%s] Id:%ld", node->GetName().c_str(), sub_desc->GetName().c_str(), sub_desc->GetId());
    op_by_index[static_cast<uint32_t>(sub_desc->GetId())] = sub_desc;
  }
  const auto find_node_handle = [&op_by_index](const uint32_t op_index) -> ge::OpDescPtr {
    const std::map<uint32_t, ge::OpDescPtr>::const_iterator it = op_by_index.find(op_index);
    return (it == op_by_index.cend()) ? nullptr : it->second;
  };
  const auto ffts_save_aicpu_ctx = [](const ge::OpDescPtr &op_desc, const domi::aicpuKernelDef &kernel_def) {
    GE_CHECK_NOTNULL(op_desc);
    (void)ge::AttrUtils::SetStr(op_desc, "_aicpu_ffts_args", kernel_def.args());
    (void)ge::AttrUtils::SetStr(op_desc, "_aicpu_ffts_ext_info", kernel_def.kernel_ext_info());
    GELOGD("Node[%s] set kernel info.", op_desc->GetName().c_str());
    return ge::SUCCESS;
  };

  std::vector<uintptr_t> io_addrs;
  std::vector<size_t> mode_addr_idx;
  const ge::RuntimeParam runtime_param;
  std::vector<void *> ext_args;
  FftsPlusProtoTransfer ffts_proto_transfer(0U, io_addrs, runtime_param, ext_args, mode_addr_idx);
  ffts_proto_transfer.SetFindNodeHandle(find_node_handle);
  ffts_proto_transfer.SetSaveAicpuCtxHandle(ffts_save_aicpu_ctx);

  auto compile_result = global_data->FindCompiledResult(node);
  if (compile_result == nullptr) {
    GELOGE(ge::PARAM_INVALID, "Can not find compile result for node[%s].", node->GetName().c_str());
    return ge::FAILED;
  }
  if (compile_result->task_defs.empty()) {
    return ge::FAILED;
  }
  const domi::TaskDef &task_def = compile_result->task_defs.at(0U);
  const domi::FftsPlusTaskDef &ffts_plus_task_def = task_def.ffts_plus_task();
  auto trans_task_info = ffts_proto_transfer.Transfer(node->GetOpDesc(), ffts_plus_task_def, total_size);
  if (trans_task_info == nullptr) {
    GELOGD("[%s] Protocol transfer did not succeed.", node->GetName().c_str());
    return ge::FAILED;
  }
  pre_data_ptr = std::move(trans_task_info);
  return ge::SUCCESS;
}

/*
 * Trans all class 2 op's depend input to host tensor, and replace partitioncall's LowerInput
 * */
ge::Status Class2OpInputProc(const ge::NodePtr &part_node, const ge::ComputeGraphPtr &sub_graph,
                             const LowerInput &lower_input) {
  std::vector<uint32_t> depend_index;
  const auto &input_nodes = sub_graph->GetInputNodes();
  for (const auto &node : input_nodes) {
    const auto anchor = node->GetOutDataAnchor(0);
    FE_ASSERT_NOTNULL(anchor);
    for (const auto &peer_anchor : anchor->GetPeerInDataAnchors()) {
      const auto next_node = peer_anchor->GetOwnerNodeBarePtr();
      FE_ASSERT_NOTNULL(next_node);
      const auto anchor_index = peer_anchor->GetIdx();
      std::vector<int32_t> depend_idx;
      if (!ge::AttrUtils::GetListInt(next_node->GetOpDesc(), kThreadDependInputVal, depend_idx) ||
          std::find(depend_idx.cbegin(), depend_idx.cend(), anchor_index) == depend_idx.cend()) {
        continue;
      }
      uint32_t index = 0U;
      if (!ge::AttrUtils::GetInt(node->GetOpDesc(), ge::ATTR_NAME_PARENT_NODE_INDEX, index)) {
        GELOGE(ge::FAILED, "Get node[%s] parent node index failed.", node->GetNamePtr());
        return ge::FAILED;
      }
      GELOGD("Node [%s] is of class 2, with a dependency index of %u.", next_node->GetNamePtr(), index);
      depend_index.emplace_back(index);
      break;
    }
  }
  for (auto index : depend_index) {
    const auto in_anchor = part_node->GetInDataAnchor(static_cast<int32_t>(index));
    FE_ASSERT_NOTNULL(in_anchor);
    const auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
    FE_ASSERT_NOTNULL(peer_out_anchor);
    // peer node is FFTS partitioncall's pre node
    const auto peer_in_node = peer_out_anchor->GetOwnerNode();
    FE_ASSERT_NOTNULL(peer_in_node);
    GELOGD("Class 2 peer node [%s] with index [%ld].", peer_in_node->GetNamePtr(), peer_out_anchor->GetIdx());
    const auto *const_lower_result = peer_in_node->GetOpDesc()->GetExtAttr<PlacedLoweringResult>(kLoweringResult);
    FE_ASSERT_NOTNULL(const_lower_result);
    auto *lower_result = const_cast<PlacedLoweringResult *>(const_lower_result);
    auto holder = bg::ValueHolder::SetScopedCurrentComputeNode(peer_in_node);
    // pre node's depend output trans to host tensor
    auto result =
        lower_result->GetOutputResult(*lower_input.global_data, peer_out_anchor->GetIdx(), {-1, bg::kMainStream}, true);
    FE_ASSERT_NOTNULL(result);
    // replace old address with new host tensor, sgt get tensor val
    auto ori_lower_input = const_cast<LowerInput*>(&lower_input);
    FE_ASSERT_TRUE(index < ori_lower_input->input_addrs.size());
    ori_lower_input->input_addrs[index] = std::dynamic_pointer_cast<bg::DevMemValueHolder>(result->shape);
  }
  return ge::SUCCESS;
}

void CollectOutCtxId(const ge::NodePtr &node, std::vector<uint32_t> &ctx_id_v) {
  if (!node->GetOpDesc()->HasAttr(kAutoAtEndCtxIdList)) {
    return;
  }
  std::vector<uint32_t> ctx_id_vec;
  (void)ge::AttrUtils::GetListInt(node->GetOpDesc(), kContextIdList, ctx_id_vec);
  ctx_id_v.insert(ctx_id_v.cend(), ctx_id_vec.cbegin(), ctx_id_vec.cend());
}

const LowerResult *LoweringFFTSPlusSubgraph(const ge::NodePtr &node, const ge::ComputeGraphPtr &sub_graph,
                                            const LowerInput &lower_input) {
  FFTSAllMemPara all_args_para;
  auto ret = AllocGraphAllMem(node, sub_graph, lower_input, all_args_para); // 计算子图的args的和taskinfo的
  FE_RET_NULL_RET_IF((ret != ge::SUCCESS), "Graph[%s] pre alloc memory failed.", sub_graph->GetName().c_str());
  auto task_info_para = FFTSTaskInfoPreProc(node, all_args_para);
  CHECK_HOLDERS_ALL_OK_RET(task_info_para, static_cast<size_t>(TaskPreOutKey::kNUM), return nullptr);
  FE_RET_NULL_RET_IF((Class2OpInputProc(node, sub_graph, lower_input) != ge::SUCCESS),
                     "Graph[%s] class 2 op proc failed.", sub_graph->GetName().c_str());
  std::vector<bg::ValueHolderPtr> pre_thread;
  pre_thread.reserve(static_cast<size_t>(PreThreadOut::kNumMax));
  FFTSGraphPreThread(sub_graph, lower_input, pre_thread);
  if (pre_thread.size() != static_cast<size_t>(PreThreadOut::kNumMax)) {
    GELOGE(ge::FAILED, "Graph[%s] pre thread failed.", sub_graph->GetName().c_str());
    return nullptr;
  }
  auto update_ret = FFTSCommonUpdate(sub_graph, pre_thread, task_info_para);
  FE_RET_NULL_RET_IF((update_ret == nullptr), "Graph[%s] update common failed.", sub_graph->GetName().c_str());

  FFTSLowerInput inputs;
  if (InitFFTSInputs(inputs, lower_input, task_info_para[static_cast<size_t>(TaskPreOutKey::TASK_INFO)],
                     pre_thread) != ge::SUCCESS) {
    GELOGE(ge::FAILED, "Graph[%s] init ffts inputs failed.", sub_graph->GetName().c_str());
    return nullptr;
  }
  const LowerResult *graph_result = nullptr;
  std::vector<bg::ValueHolderPtr> free_vec;
  std::vector<bg::ValueHolderPtr> alloc_vec;
  HistoryMemInfoPtr history_mem_info_ptr = nullptr;
  GE_MAKE_SHARED(history_mem_info_ptr = std::make_shared<HistoryMemInfo>(), return nullptr);
  HistoryMemInfoPtr *history_mem_info_ptr_ptr = &history_mem_info_ptr;
  std::vector<uint32_t> out_ctx_id_v;
  for (const auto &sub_node : sub_graph->GetDirectNode()) {
    if (sub_node->GetType() == ge::DATA_TYPE) {
      (void)ge::AttrUtils::SetStr(sub_node->GetOpDesc(), ge::kAttrLowingFunc, kLowerFFTSPlusGraphInput);
    }
    FE_RET_NULL_RET_IF((sub_node->GetOpDesc() == nullptr), "Op desc is nullptr.");
    auto lowering_reg = GetFFTSNodeConvertData(sub_node);
    if (lowering_reg == nullptr || lowering_reg->converter == nullptr) {
      GELOGE(ge::FAILED, "Failed to get lowering func for node %s", sub_node->GetName().c_str());
      return nullptr;
    }
    OrderInputs order_inputs;
    auto construct_ret = ConstructFFTSInputs(sub_node, lowering_reg->require_placement, order_inputs, inputs, all_args_para);
    if (construct_ret != ge::SUCCESS) {
      GELOGE(ge::FAILED, "Failed to construct inputs for node %s.", sub_node->GetName().c_str());
      return nullptr;
    }
    (void)sub_node->GetOpDesc()->SetExtAttr(kFftsMemAllocVecHolder, *history_mem_info_ptr_ptr);
    auto lowering_ret = LoweringFFTSNode(sub_node, inputs, order_inputs.ordered_inputs_list, lowering_reg->converter);
    if (!lowering_ret.IsSuccess()) {
      GELOGE(ge::FAILED, "Failed to lowering node %s, reason %s", sub_node->GetName().c_str(), lowering_ret.GetErrorMessage());
      return nullptr;
    }
    if (LowingNodePostProc(sub_node, free_vec, alloc_vec, history_mem_info_ptr_ptr, &graph_result) == ge::FAILED) {
      GELOGE(ge::FAILED, "Node %s post proc failed.", sub_node->GetName().c_str());
      return nullptr;
    }
    CollectOutCtxId(sub_node, out_ctx_id_v);
  }
  auto skip_ret = FFTSSetSkipCtx(inputs, out_ctx_id_v, task_info_para[static_cast<size_t>(TaskPreOutKey::TASK_INFO)],
                                 pre_thread);

  auto task_ret = FFTSTaskAndArgsLaunch({node, lower_input.global_data, false, skip_ret, nullptr},
                                        all_args_para, task_info_para);
  CHECK_HOLDERS_ALL_OK_RET(task_ret, static_cast<size_t>(TaskProcKey::kNUM), return nullptr);
  FE_ASSERT_HYPER_SUCCESS(bg::ValueHolder::AddDependency(update_ret,
                                                         task_ret[static_cast<size_t>(TaskProcKey::H2D_COPY)]));
  ret = FFTSDependProc(graph_result, skip_ret, inputs,
                       task_info_para[static_cast<size_t>(TaskPreOutKey::TASK_INFO)], task_ret);
  FE_RET_NULL_RET_IF((ret != ge::SUCCESS), "Graph[%s] proc depend failed.", sub_graph->GetName().c_str());

  alloc_vec.insert(alloc_vec.cbegin(), lower_input.input_addrs.cbegin(), lower_input.input_addrs.cend());
  ret = LoweringGraphPostProc(graph_result, task_ret, free_vec, alloc_vec);
  FE_RET_NULL_RET_IF((ret != ge::SUCCESS), "Lowering graph post proc failed.");
  auto recycle_ret = bg::RecycleFftsMems(inputs.ffts_mem_allocator);
  GELOGD("Graph[%s] Free ffts memory allocator after launch.", sub_graph->GetName().c_str());
  bg::ValueHolder::AddDependency(task_ret[static_cast<size_t>(TaskProcKey::TASK_LAUNCH)], recycle_ret);
  return graph_result;
}

LowerResult LoweringFFTSPlusGraphInput(const ge::NodePtr &node, const FFTSLowerInput &lower_input) {
  GELOGD("Start lowering FFTSPlus subgraph inner data %s.", node->GetName().c_str());
  uint32_t index = 0U;
  if (!ge::AttrUtils::GetInt(node->GetOpDesc(), ge::ATTR_NAME_PARENT_NODE_INDEX, index)) {
    GELOGE(ge::FAILED, "Node[%s] get %s failed", node->GetName().c_str(), ge::ATTR_NAME_PARENT_NODE_INDEX.c_str());
    return {HyperStatus::ErrorStatus(static_cast<const char *>("Get index failed.")), {}, {}, {}};
  }
  LOWER_REQUIRE_NOTNULL(node->GetOwnerComputeGraph());
  const auto parent_partitioned_call = node->GetOwnerComputeGraph()->GetParentNode();
  FE_LOWER_REQUIRE_NOTNULL(parent_partitioned_call);

  const auto in_anchor = parent_partitioned_call->GetInDataAnchor(static_cast<int32_t>(index));
  FE_LOWER_REQUIRE_NOTNULL(in_anchor);
  FE_LOWER_REQUIRE_NOTNULL(in_anchor->GetPeerOutAnchor());
  FE_LOWER_REQUIRE_NOTNULL(in_anchor->GetPeerOutAnchor()->GetOwnerNode());

  const auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
  const auto peer_in_node = in_anchor->GetPeerOutAnchor()->GetOwnerNode();
  LOWER_REQUIRE_NOTNULL(peer_in_node);
  const auto *const_lower_result = peer_in_node->GetOpDesc()->GetExtAttr<PlacedLoweringResult>(kLoweringResult);
  FE_LOWER_REQUIRE_NOTNULL(const_lower_result, "get lowering result failed. peer in node:%s, current inner data:%s",
                           peer_in_node->GetName().c_str(), node->GetName().c_str());
  auto *lower_result = const_cast<PlacedLoweringResult *>(const_lower_result);
  auto holder = bg::ValueHolder::SetScopedCurrentComputeNode(peer_in_node);
  auto result =
      lower_result->GetOutputResult(*lower_input.global_data, peer_out_anchor->GetIdx(), {-1, bg::kMainStream}, false);
  FE_LOWER_REQUIRE_NOTNULL(result);
  return {HyperStatus::Success(), {result->order_holders}, {result->shape}, {result->address}};
}
FFTS_REGISTER_NODE_CONVERTER(kLowerFFTSPlusGraphInput, LoweringFFTSPlusGraphInput);

LowerResult LoweringFFTSPlusGraphOutput(const ge::NodePtr &node, const FFTSLowerInput &lower_input) {
  GELOGD("Starting to lower fftsplus output by %s.", node->GetName().c_str());
  LowerResult ret;
  ret.out_addrs.insert(ret.out_addrs.cbegin(), lower_input.input_addrs.cbegin(), lower_input.input_addrs.cend());
  ret.out_shapes.insert(ret.out_shapes.cbegin(), lower_input.input_shapes.cbegin(), lower_input.input_shapes.cend());
  return ret;
}
FFTS_REGISTER_NODE_CONVERTER(kLowerFFTSPlusGraphOutput, LoweringFFTSPlusGraphOutput);

ge::Status SetNodeOutputsAllocateMemoryType(const ge::NodePtr &node, const int32_t &out_index) {
  auto *sub_graph_outputs_index = node->GetOpDesc()->GetExtAttr<std::set<int32_t>>(kFtfsSubGraphOutputsIndex);
  if (sub_graph_outputs_index == nullptr) {
    GELOGD("Node [%s] output index [%d] is referenced.", node->GetName().c_str(), out_index);
    node->GetOpDesc()->SetExtAttr(kFtfsSubGraphOutputsIndex, std::set<int32_t>{out_index});
    return ge::SUCCESS;
  }
  GELOGD("Node [%s] adds another output index [%d].", node->GetName().c_str(), out_index);
  sub_graph_outputs_index->insert(out_index);
  node->GetOpDesc()->SetExtAttr(kFtfsSubGraphOutputsIndex, *sub_graph_outputs_index);
  return ge::SUCCESS;
}

ge::Status FindOutputRefMemory(const ge::NodePtr &node, int32_t out_index) {
    if (node == nullptr) {
      GELOGE(ge::FAILED, "Node is null.");
      return ge::FAILED;
    }
    if (node->GetType() == ge::DATA) {
      GELOGD("Node [%s] data type has not been referenced.", node->GetName().c_str());
      return ge::SUCCESS;
    }
    // if not DATA node, set the output as graph output
    if (SetNodeOutputsAllocateMemoryType(node, out_index) != ge::SUCCESS) {
      GELOGE(ge::FAILED, "Node [%s] add output index [%d] ref fail.", node->GetName().c_str(), out_index);
      return ge::FAILED;
    }
    // check if the ouput is ref input
    std::map<size_t, size_t> ref_map;
    if (bg::GetNodeRefMap(node, ref_map) != ge::SUCCESS) {
      GELOGE(ge::FAILED, "Node [%s] get ref fail.", node->GetName().c_str());
      return ge::FAILED;
    }

    auto iter = ref_map.find(out_index);
    if (iter != ref_map.end()) {
      auto ref_input_index = iter->second;
      auto input_anchor = node->GetInDataAnchor(static_cast<int32_t>(ref_input_index));
      GE_CHECK_NOTNULL(input_anchor);
      auto peer_output_anchor = input_anchor->GetPeerOutAnchor();
      GE_CHECK_NOTNULL(peer_output_anchor);
      GELOGI("Node [%s] output index [%d] ref input index [%zu].", node->GetName().c_str(), out_index, ref_input_index);

      if (FindOutputRefMemory(peer_output_anchor->GetOwnerNode(), peer_output_anchor->GetIdx()) != ge::SUCCESS) {
        GELOGE(ge::FAILED, "Node [%s] find output index [%d] ref fail.",
               peer_output_anchor->GetOwnerNode()->GetName().c_str(), peer_output_anchor->GetIdx());
        return ge::FAILED;
      }
    }

    return ge::SUCCESS;
}

ge::Status MarkSubGraphOutputs(const ge::NodePtr &net_output) {
  for (auto &peer_node_and_anchor : net_output->GetInDataNodesAndAnchors()) {
    const auto &peer_node = peer_node_and_anchor.first;
    auto out_index = peer_node_and_anchor.second->GetIdx();
    if (FindOutputRefMemory(peer_node, out_index) != ge::SUCCESS) {
      GELOGE(ge::FAILED, "Node [%s] find ref input node [%s] and out index %d fail.",
             net_output->GetName().c_str(), peer_node->GetName().c_str(), out_index);
      return ge::FAILED;
    }
  }
  return ge::SUCCESS;
}

LowerResult LoweringFFTSPlusGraph(const ge::NodePtr &node, const LowerInput &lower_input) {
  if ((node == nullptr) || !IsFftsSubgraphNode(node)) {
    return {HyperStatus::ErrorStatus(static_cast<const char *>("Not FFTSPlus graph.")), {}, {}, {}};
  }
  FE_LOWER_REQUIRE_NOTNULL(node->GetOpDesc());
  auto root_graph = ge::GraphUtils::FindRootGraph(node->GetOwnerComputeGraph());
  FE_LOWER_REQUIRE_NOTNULL(root_graph);
  auto sub_graph = root_graph->GetSubgraph(node->GetOpDesc()->GetSubgraphInstanceName(0U));
  FE_LOWER_REQUIRE_NOTNULL(sub_graph, "Root graph %s has no subgraph named %s", root_graph->GetName().c_str(),
                           node->GetOpDesc()->GetSubgraphInstanceName(0U).c_str());
  GELOGD("Start lowering FFTSPlus dynamic graph %s.", sub_graph->GetName().c_str());
  auto net_output = sub_graph->FindFirstNodeMatchType(ge::NETOUTPUT);
  FE_LOWER_REQUIRE_NOTNULL(net_output, "Graph %s has no net-output node", sub_graph->GetName().c_str());
  ge::AttrUtils::SetStr(net_output->GetOpDesc(), ge::kAttrLowingFunc, kLowerFFTSPlusGraphOutput);
  if (MarkSubGraphOutputs(net_output) != ge::SUCCESS) {
    return {HyperStatus::ErrorStatus(static_cast<const char *>("Mark ffts subgraph outputs failed.")), {}, {}, {}};
  }

  if (SgtPluginManager::GetInstance().Initialize() != ge::SUCCESS) {
    return {HyperStatus::ErrorStatus(static_cast<const char *>("Sgt init failed.")), {}, {}, {}};
  }
  const LowerResult *lower_ret = LoweringFFTSPlusSubgraph(node, sub_graph, lower_input);
  FE_LOWER_REQUIRE_NOTNULL(lower_ret, "Lowering graph[%s] failed.", sub_graph->GetName().c_str());
  return *lower_ret;
}
REGISTER_NODE_CONVERTER(ge::kFFTSGraphLowerFunc.c_str(), LoweringFFTSPlusGraph);
} // namespace

// todo add hash value between each memory block to check
ge::Status AllocGraphAllMem(const ge::NodePtr &node, const ge::ComputeGraphPtr &sub_graph,
    const LowerInput &lower_input, FFTSAllMemPara &all_mem_para) {
  std::unique_ptr<uint8_t[]> task_data = nullptr;
  size_t task_size = 0;
  if (FFTSSubGraphTransfer(node, sub_graph, lower_input.global_data, task_size, task_data) != ge::GRAPH_SUCCESS) {
    return ge::FAILED;
  }
  all_mem_para.task_data = bg::ValueHolder::CreateConst(task_data.get(), task_size); // 申请的是task ctx的内存
  FFTSAddNodeMemPara(all_mem_para, task_size, task_size, nullptr, node->GetName());
  for (const auto &sub_node : sub_graph->GetDirectNode()) {
    if (IsNoNeedCalcSize(sub_node)) {
      GELOGD("Node[%s] type[%s] no need calc args size.", sub_node->GetName().c_str(), sub_node->GetType().c_str());
      continue;
    }
    size_t size = 0;
    size_t pre_size = 0;
    std::unique_ptr<uint8_t[]> pre_args_data;
    auto cal_func = GetNodeCalculater(sub_node);
    if (cal_func == nullptr) {
      GELOGE(ge::FAILED, "Node[%s] not find calc args size func.", sub_node->GetName().c_str());
      return ge::FAILED;
    }
    if (cal_func(sub_node, lower_input.global_data, size, pre_size, pre_args_data) != ge::GRAPH_SUCCESS) {
      GELOGE(ge::FAILED, "Node[%s] calc args size failed.", sub_node->GetName().c_str());
      return ge::FAILED;
    }
    FFTSAddNodeMemPara(all_mem_para, size, pre_size, std::move(pre_args_data), sub_node->GetName());
  }
  GELOGD("Alloc graph total size: %zu.", all_mem_para.total_size);
  if (!EnableHostCache()) {
    all_mem_para.host_addr_base = bg::AllocMemOnInit(kOnHost, all_mem_para.total_size, *lower_input.global_data);
  } else {
    GELOGD("Allocate ffts memory on main graph.");
    auto args_size = bg::ValueHolder::CreateConst(&all_mem_para.total_size, sizeof(all_mem_para.total_size));
    all_mem_para.host_addr_base = bg::AllocMem(kOnHost, {args_size}, *lower_input.global_data,
                                               node->GetOpDesc()->GetStreamId());
  }
  GE_ASSERT_NOTNULL(all_mem_para.host_addr_base);
  all_mem_para.dev_addr_base = bg::AllocMemOnInit(kOnDeviceHbm, all_mem_para.total_size, *lower_input.global_data);
  GE_ASSERT_NOTNULL(all_mem_para.dev_addr_base);
  if (CreateMemoryGuard(all_mem_para) != ge::SUCCESS) {
    GELOGE(ge::FAILED, "Create memory guard failed.");
    return ge::FAILED;
  }
  return ge::SUCCESS;
}
} // namespace gert
