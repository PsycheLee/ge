/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "ffts_plus_common.h"
#include "engine/node_converter_utils.h"
#include "engine/aicore/fe_rt2_common.h"
#include "graph/utils/graph_utils.h"
#include "engine/aicore/converter/bg_kernel_launch.h"
#include "engine/aicore/kernel/rt_ffts_plus_launch_args.h"
#include "exe_graph/lowering/value_holder_utils.h"
#include "engine/aicore/converter/aicore_node_converter.h"
namespace gert {
namespace {
HyperStatus AddDependencyForFFTSOrder(const std::vector<bg::ValueHolderPtr> &ordered_inputs,
                                      const LowerResult &node_lower_result) {
  if ((ordered_inputs.empty()) || (node_lower_result.order_holders.empty())) {
    return HyperStatus::Success();
  }
  for (const auto &src : ordered_inputs) {
    for (const auto &dst : node_lower_result.order_holders) {
      bg::ValueHolder::AddDependency(src, dst);
    }
  }
  return HyperStatus::Success();
}

std::vector<uint32_t> ConstructMemoryTypes(const ge::NodePtr &node) {
  std::vector<uint32_t> input_mem_pool_types;
  for (const auto &peer_node_and_anchor : node->GetInDataNodesAndAnchors()) {
    const auto &peer_node = peer_node_and_anchor.first;
    auto out_index = peer_node_and_anchor.second->GetIdx();

    const auto *mem_pool_types =
        peer_node->GetOpDesc()->GetExtAttr<std::vector<uint32_t>>(kFtfsMemoryPoolType);
    if (mem_pool_types != nullptr && mem_pool_types->size() == peer_node->GetAllOutDataAnchorsSize()) {
      input_mem_pool_types.emplace_back((*mem_pool_types)[out_index]);
    } else {
      // only pre node is data, it will be level 1 mem pool, others should have this attr
      GELOGD("Peer node[%s] has no kFtfsMemoryPoolType attr, as first memory pool.", peer_node->GetName().c_str());
      input_mem_pool_types.emplace_back(0);
    }
    GELOGD("Node[%s]'s input at index [%zu] with memory type [%u].",
           node->GetName().c_str(), input_mem_pool_types.size() - 1, *(input_mem_pool_types.rbegin()));
  }
  return input_mem_pool_types;
}
}  // namespace

FFTSNodeCalculaterRegistry::NodeCalculater GetNodeCalculater(const ge::NodePtr &node) {
  auto calc_func = ge::AttrUtils::GetStr(node->GetOpDesc(), ge::kAttrCalcArgsSizeFunc);
  if (calc_func != nullptr) {
    auto func = FFTSNodeCalculaterRegistry::GetInstance().FindNodeCalculater(*calc_func);
    if (func == nullptr) {
      GELOGE(ge::FAILED, "Get null calculater of node[%s] by attr.", node->GetName().c_str());
      return nullptr;
    }
    return func;
  }
  auto func = FFTSNodeCalculaterRegistry::GetInstance().FindNodeCalculater(node->GetOpDesc()->GetOpKernelLibName());
  if (func != nullptr) {
    return func;
  }
  GELOGE(ge::FAILED, "Failed to find the calculater for node %s type %s", node->GetName().c_str(),
         node->GetType().c_str());
  return nullptr;
}

ge::Status CreateMemoryGuard(FFTSAllMemPara &all_mem_para) {
  size_t total_size = 0;
  auto guard_holder = ContinuousVector::Create<MemGuard>(all_mem_para.node_to_args_para.size(), total_size);
  if (guard_holder == nullptr) {
    GELOGE(ge::FAILED, "Create memory guard vector failed.");
    return ge::FAILED;
  }
  auto vec = reinterpret_cast<ContinuousVector *>(guard_holder.get());
  vec->SetSize(0);
  all_mem_para.mem_guarder = bg::ValueHolder::CreateConst(vec, total_size);
  FE_ASSERT_NOTNULL(all_mem_para.mem_guarder);
  return ge::SUCCESS;
}

bg::ValueHolderPtr CreateNodeMemParam(const ge::NodePtr &node, FFTSAllMemPara &all_mem_para, std::string key) {
  if (IsNoNeedCalcSize(node)) {
    GELOGD("Node[%s] does not need to calculate size.", node->GetName().c_str());
    return nullptr;
  }
  std::string para_key = key.empty() ? node->GetName() : key;
  const auto iter = all_mem_para.node_to_args_para.find(para_key);
  if (iter == all_mem_para.node_to_args_para.end()) {
    GELOGE(ge::FAILED, "Node[%s] not find args para.", node->GetName().c_str());
    return nullptr;
  }
  auto node_ori_para = bg::ValueHolder::CreateConst(&iter->second, sizeof(iter->second));
  if (node_ori_para == nullptr) {
    GELOGE(ge::FAILED, "Node[%s] create para const failed.", node->GetName().c_str());
    return nullptr;
  }
  auto holder = bg::ValueHolder::SetScopedCurrentComputeNode(node);
  auto ret = bg::ValueHolder::CreateDataOutput("NodeMemParaAssign",
      {node_ori_para, iter->second.args_data, all_mem_para.dev_addr_base, all_mem_para.host_addr_base},
      static_cast<size_t>(MemParaOutKey::kNUM));
  CHECK_HOLDERS_ALL_OK_RET(ret, static_cast<size_t>(MemParaOutKey::kNUM), return nullptr);
  bg::ValueHolder::AddDependency(all_mem_para.mem_guarder, ret[static_cast<size_t>(MemParaOutKey::MEM_GUARD)]);
  ret[static_cast<size_t>(MemParaOutKey::MEM_GUARD)]->RefFrom(all_mem_para.mem_guarder);
  GELOGD("Node [%s] successfully created with memory parameters.", node->GetNamePtr());
  return ret[static_cast<size_t>(MemParaOutKey::NODE_PARA)];
}

std::vector<bg::ValueHolderPtr> FFTSTaskInfoPreProc(const ge::NodePtr &node, FFTSAllMemPara &all_mem_para) {
  auto task_para = CreateNodeMemParam(node, all_mem_para);
  if (task_para == nullptr) {
    return {};
  }
  auto task_info = bg::ValueHolder::CreateSingleDataOutput("FftsTaskInfoPreProc", {all_mem_para.task_data, task_para});
  return {task_para, task_info};
}

std::vector<bg::ValueHolderPtr> FFTSTaskAndArgsLaunch(FFTSLuanchArg launch_arg, FFTSAllMemPara &all_mem_para,
                                                      std::vector<bg::ValueHolderPtr> &task_info_vec) {
  if (launch_arg.need_launch == nullptr) {
    uint32_t need_flag = 1U;
    launch_arg.need_launch = bg::ValueHolder::CreateConst(&need_flag, sizeof(need_flag));
  }
  auto h2d_ret = bg::ValueHolder::CreateVoid<bg::ValueHolder>("FFTSTaskAndArgsCopy",
      {launch_arg.global_data->GetStream(), all_mem_para.dev_addr_base,
       all_mem_para.host_addr_base, all_mem_para.mem_guarder, launch_arg.need_launch});
  auto task_info_para = task_info_vec[static_cast<size_t>(TaskPreOutKey::NODE_PARA)];
  DfxExeArg dfx_exe_arg = GetOpDfxExeArg(launch_arg.node);
  auto dfx_holder = bg::ValueHolder::CreateConst(&dfx_exe_arg, sizeof(dfx_exe_arg));
  auto launch_ret = bg::LaunchFFTSPlusTaskNoCopy(launch_arg.global_data->GetStream(), task_info_para,
                                                 launch_arg.need_launch, dfx_holder, launch_arg.workspaces_addr);
  if (launch_ret == nullptr) {
    GELOGE(ge::FAILED, "Lowing launch ffts task failed with copy flag[%d].", launch_arg.do_copy);
    return {};
  }
  bg::ValueHolder::AddDependency(h2d_ret, launch_ret);
  if (EnableHostCache()) {
    all_mem_para.host_addr_base->ReleaseAfter(launch_ret);
  }
  return {h2d_ret, launch_ret};
}

ge::Status LoweringGraphPostProc(const LowerResult *graph_result, const std::vector<bg::ValueHolderPtr> &task_ret,
    const std::vector<bg::ValueHolderPtr> &free_vec, const std::vector<bg::ValueHolderPtr> &alloc_vec) {
  if (task_ret.size() != static_cast<size_t>(TaskProcKey::kNUM)) {
    GELOGE(ge::FAILED, "Task launch return num[%zu] is error", task_ret.size());
    return ge::FAILED;
  }
  if (graph_result == nullptr || graph_result->order_holders.empty()) {
    GELOGE(ge::FAILED, "Graph result IS NULL.");
    return ge::FAILED;
  }
  for (const auto &order_holder : graph_result->order_holders) {
    FE_ASSERT_HYPER_SUCCESS(bg::ValueHolder::AddDependency(order_holder,
                                                           task_ret[static_cast<size_t>(TaskProcKey::H2D_COPY)]));
  }
  auto graph_res = const_cast<LowerResult*>(graph_result);
  graph_res->order_holders.clear();
  graph_res->order_holders.emplace_back(task_ret[static_cast<size_t>(TaskProcKey::TASK_LAUNCH)]);
  for (const auto &free_ptr : free_vec) {
    GELOGD("Available free nodes: %s after launch.", bg::ValueHolderUtils::GetNodeNameBarePtr(free_ptr));
    FE_ASSERT_HYPER_SUCCESS(bg::ValueHolder::AddDependency(task_ret[static_cast<size_t>(TaskProcKey::TASK_LAUNCH)],
                                                           free_ptr));
  }
  for (const auto &alloc_ptr : alloc_vec) {
    GELOGD("Alloc node %s after launch.", bg::ValueHolderUtils::GetNodeNameBarePtr(alloc_ptr));
    alloc_ptr->ReleaseAfter(task_ret[static_cast<size_t>(TaskProcKey::TASK_LAUNCH)]);
  }
  return ge::SUCCESS;
}
std::vector<bg::ValueHolderPtr> RedirectLaunchArgs(const bg::ValueHolderPtr args_para) {
  if (args_para == nullptr) {
    GELOGE(ge::FAILED, "Node args para is null.");
    return {};
  }
  auto launch_arg = bg::ValueHolder::CreateDataOutput("RedirectLaunchArgs", {args_para},
                                                      static_cast<size_t>(AllocFFTSArgOutputs::kNum));
  return launch_arg;
}

const FFTSNodeConverterRegistry::ConverterRegisterData *GetFFTSNodeConvertData(const ge::NodePtr &node) {
  auto lowering_func = ge::AttrUtils::GetStr(node->GetOpDesc(), ge::kAttrLowingFunc);
  if (lowering_func != nullptr) {
    auto data = FFTSNodeConverterRegistry::GetInstance().FindRegisterData(*lowering_func);
    FE_ASSERT_NOTNULL(data);
    return data;
  }
  std::string type;
  if (ge::GetOriginalType(node, type) != ge::SUCCESS) {
    GELOGE(ge::FAILED, "Failed to get original type from %s(%s).", node->GetName().c_str(), node->GetType().c_str());
    return nullptr;
  }
  auto data = FFTSNodeConverterRegistry::GetInstance().FindRegisterData(type);
  if (data != nullptr) {
    return data;
  }

  data = FFTSNodeConverterRegistry::GetInstance().FindRegisterData(node->GetOpDesc()->GetOpKernelLibName());
  if (data != nullptr) {
    return data;
  }
  GELOGE(ge::FAILED, "Failed to find the converter for node %s type %s", node->GetName().c_str(),
         node->GetType().c_str());
  return nullptr;
}

ge::Status ConstructFFTSInputs(const ge::NodePtr &node, int32_t inputs_placement, OrderInputs &order_inputs,
                               FFTSLowerInput &ffts_input, FFTSAllMemPara &all_mem_para) {
  LowerInput lower_input{{}, {}, ffts_input.global_data};
  auto ret =  ConstructInputs(node, inputs_placement, lower_input, order_inputs);
  if (!ret.IsSuccess()) {
    return ge::FAILED;
  }
  ffts_input.input_shapes.clear();
  ffts_input.input_addrs.clear();
  ffts_input.input_shapes.insert(ffts_input.input_shapes.cbegin(), lower_input.input_shapes.cbegin(),
                                 lower_input.input_shapes.cend());
  ffts_input.input_addrs.insert(ffts_input.input_addrs.cbegin(), lower_input.input_addrs.cbegin(),
                                lower_input.input_addrs.cend());

  ffts_input.mem_pool_types.clear();
  auto mem_pool_types = ConstructMemoryTypes(node);
  ffts_input.mem_pool_types.insert(ffts_input.mem_pool_types.cbegin(),
                                   mem_pool_types.cbegin(), mem_pool_types.cend());

  ffts_input.args_para = CreateNodeMemParam(node, all_mem_para);
  return ge::SUCCESS;
}

HyperStatus LoweringFFTSNode(const ge::NodePtr &node, const FFTSLowerInput &input,
                             const std::vector<bg::ValueHolderPtr> &ordered_inputs,
                             const FFTSNodeConverterRegistry::NodeConverter &func) {
  const auto *const_lower_result = node->GetOpDesc()->GetExtAttr<PlacedLoweringResult>(kLoweringResult);
  if (const_lower_result != nullptr) {
    GELOGD("%s has a lowering result, skipping lowering.", node->GetName().c_str());
    return HyperStatus::Success();
  }

  LowerInputInfo lower_input_info;
  lower_input_info.input_shapes = input.input_shapes;
  lower_input_info.input_addrs = input.input_addrs;
  (void)node->GetOpDescBarePtr()->SetExtAttr(kLoweringInputInfo, lower_input_info);

  bg::ValueHolder::SetCurrentComputeNode(node);
  auto lowering_result = func(node, input);
  if (!lowering_result.result.IsSuccess()) {
    return lowering_result.result;
  }
  if (lowering_result.order_holders.empty()) {
    lowering_result.order_holders = ordered_inputs;
  } else {
    auto ret = AddDependencyForFFTSOrder(ordered_inputs, lowering_result);
    if (!ret.IsSuccess()) {
      return ret;
    }
  }
  if (!node->GetOpDesc()->SetExtAttr(kLoweringResult, PlacedLoweringResult(node, std::move(lowering_result)))) {
    return HyperStatus::ErrorStatus("Failed to add lowering result to node %s", node->GetName().c_str());
  }
  return HyperStatus::Success();
}

ge::Status LowingNodePostProc(const ge::NodePtr &sub_node, std::vector<bg::ValueHolderPtr> &free_vec,
                              std::vector<bg::ValueHolderPtr> &alloc_vec, HistoryMemInfoPtr *&history_mem_info_ptr_ptr,
                              const LowerResult **graph_result) {
  auto *free_vec_ptr = sub_node->GetOpDesc()->GetExtAttr<std::vector<bg::ValueHolderPtr>>(kFftsFreeVecHolder);
  if (free_vec_ptr != nullptr) {
    for (const auto& free_ptr : *free_vec_ptr) {
      FE_ASSERT_NOTNULL(free_ptr);
      GELOGD("Free node name: %s.", bg::ValueHolderUtils::GetNodeNameBarePtr(free_ptr));
      free_vec.emplace_back(free_ptr);
    }
  }
  auto *alloc_vec_ptr = sub_node->GetOpDesc()->GetExtAttr<std::vector<bg::ValueHolderPtr>>(kFftsAllocVecHolder);
  if (alloc_vec_ptr != nullptr) {
    for (const auto& alloc_ptr : *alloc_vec_ptr) {
      FE_ASSERT_NOTNULL(alloc_ptr);
      GELOGD("Free node name: %s.", bg::ValueHolderUtils::GetNodeNameBarePtr(alloc_ptr));
      alloc_vec.emplace_back(alloc_ptr);
    }
  }
  history_mem_info_ptr_ptr = sub_node->GetOpDesc()->GetExtAttr<HistoryMemInfoPtr>(kFftsMemAllocVecHolder);

  if (sub_node->GetType() == ge::NETOUTPUT) {
    auto place_ret = sub_node->GetOpDesc()->GetExtAttr<PlacedLoweringResult>(kLoweringResult);
    if (place_ret == nullptr) {
      GELOGE(ge::FAILED, "Node[%s] not find lowering result.", sub_node->GetName().c_str());
      return ge::FAILED;
    }
    auto result = place_ret->GetResult();
    if (result == nullptr) {
      GELOGE(ge::FAILED, "Node[%s] not get result.", sub_node->GetName().c_str());
      return ge::FAILED;
    }
    *graph_result = result;
  }
  return ge::SUCCESS;
}
} // namespace gert
