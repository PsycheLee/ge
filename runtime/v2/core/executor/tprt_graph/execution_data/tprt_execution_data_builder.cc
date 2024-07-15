/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "tprt_execution_data_builder.h"
#include "tprt_execution_data.h"
#include "tprt_exe_graph_resource_guard.h"
#include "framework/runtime/executor_option/multi_thread_executor_option.h"
#include "register/kernel_registry.h"

namespace gert {
TprtExecutionDataBuilder::TprtExecutionDataBuilder(GraphExecutorBuilder &executor_builder)
    : ExecutionDataBuilder(executor_builder), priority_topo_ed_builder_(executor_builder) {}

ResourceGuardPtr TprtExecutionDataBuilder::Build() {
  GraphNode graph_nodes;
  return Build(graph_nodes);
}

ResourceGuardPtr TprtExecutionDataBuilder::Build(GraphNode &graph_nodes) {
  auto resource_guard = ge::MakeUnique<TprtResourceGuard>();
  GE_ASSERT_NOTNULL(resource_guard);
  auto execution_data_holder = ge::MakeUnique<uint8_t[]>(sizeof(TprtExecutionData));
  GE_ASSERT_NOTNULL(execution_data_holder);
  auto execution_data = reinterpret_cast<TprtExecutionData *>(execution_data_holder.get());
  GE_ASSERT_GRAPH_SUCCESS(
      priority_topo_ed_builder_.Build(&(execution_data->topo_ed), resource_guard.get(), graph_nodes));
  GE_ASSERT_SUCCESS(CreateKernelOutputs(GetOrderedGraphToExeNodes()));
  auto multi_thread_executor_option =
      reinterpret_cast<MultiThreadExecutorOption *>(GetExecutorBuilder().GetExecutorOption());
  auto thread_num = multi_thread_executor_option->GetThreadNum();
  if (thread_num < kLeastThreadNumber) {
    GELOGW("new thread num is less than least %u", kLeastThreadNumber);
    return nullptr;
  } else {
    auto tprt_graph_scheduler = ge::MakeUnique<TprtGraphScheduler>(thread_num);
    GE_ASSERT_NOTNULL(tprt_graph_scheduler);
    execution_data->scheduler = resource_guard->ResetTprtTaskScheduler(std::move(tprt_graph_scheduler));
    GE_ASSERT_GRAPH_SUCCESS(execution_data->scheduler->Prepare(&(execution_data->topo_ed)));
  }
  resource_guard->ResetExecutionData(std::move(execution_data_holder));
  return resource_guard;
}

ge::graphStatus TprtExecutionDataBuilder::CreateKernelOutputs(
    std::vector<std::pair<ge::FastNode *, Node *>> &graph_nodes_to_executor_node) const {
  for (const auto &graph_node_to_exe_node : graph_nodes_to_executor_node) {
    auto &org_node = graph_node_to_exe_node.first;
    auto &exe_node = graph_node_to_exe_node.second;

    if (!HasOutputsNeedCreate(*org_node)) {
      GELOGD("The node %s type %s does not need to create outputs", org_node->GetNamePtr(), org_node->GetTypePtr());
      continue;
    }

    auto kernel_type = reinterpret_cast<const ExtendedKernelContext *>(&exe_node->context)->GetKernelType();
    if ((kernel_type != nullptr) && (IsSwitchNotifyNode(kernel_type) || IsCondSwitchNotifyNode(kernel_type))) {
      GELOGD("The node %s type %s does not need to create outputs", org_node->GetNamePtr(), org_node->GetTypePtr());
      continue;
    }

    auto kernel_funcs = KernelRegistry::GetInstance().FindKernelFuncs(org_node->GetType());
    GE_ASSERT_NOTNULL(kernel_funcs);

    // todo:这里处理是基于主体代码已上库，引擎再修改
    if (kernel_funcs->outputs_creator != nullptr) {
      GE_ASSERT_GRAPH_SUCCESS(
          kernel_funcs->outputs_creator(org_node, reinterpret_cast<KernelContext *>(&exe_node->context)));
    } else {
      if (kernel_funcs->outputs_creator_func != nullptr) {
        GE_ASSERT_GRAPH_SUCCESS(
            kernel_funcs->outputs_creator_func(nullptr, reinterpret_cast<KernelContext *>(&exe_node->context)));
      }
    }
  }
  return ge::GRAPH_SUCCESS;
}
}  // namespace gert
