/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "tprt_graph_scheduler.h"
#include <algorithm>
#include "tprt_run_class.h"
#include "common/checker.h"
#include "common/plugin/ge_util.h"
#include "core/executor_error_code.h"
#include "core/executor/executor_base_def.h"
#include "exe_graph/runtime/extended_kernel_context.h"
#include "core/executor/topological/execution_data/topological_execution_data.h"
#include "core/executor/multi_thread_topological/executor/schedule/producer/producers/kernel_tags/critical_section_config.h"
#include "core/builder/node_types.h"
#include "register/kernel_registry.h"

namespace gert {
namespace {
constexpr uint32_t kParallelNum = 1U;
constexpr uint32_t kCondSwitchNotifyBranchNum = 2U;
constexpr uint32_t kKernelTypeIndex = 0U;
constexpr uint32_t kKernelNameIndex = 1U;
}

ge::graphStatus TprtGraphScheduler::Prepare(const void *execution_data) {
  GE_ASSERT_NOTNULL(execution_data);
  execution_data_ = execution_data;
  tprt::config conf;
  int32_t device_id = 0;
  GE_ASSERT_TRUE(rtGetDevice(&device_id) == RT_ERROR_NONE);
  conf.set_device_id(device_id);
  conf.set_cpu_worker_num(thread_num_);
  conf.set_create_thread_on_activation(true);
  rtContext_t ctx = nullptr;
  GetCurrentCtx(ctx);
  GE_ASSERT_NOTNULL(ctx);
  const error_message::Context &error_context = ErrorManager::GetInstance().GetErrorManagerContext();
  conf.set_worker_init_callback(TprtWorkerInitFunc(ctx, error_context));
  conf.set_sched_policy(tprt::SchedPolicy::FIFO_WITH_PARALLEL_CONSTRAINT);
  tprtErr_t ret = tprt::initialization(conf);
  GE_ASSERT_TRUE(ret == TPRT_ERROR_NONE);

  // 创建 tprt graph
  tprt_graph_ = ge::MakeUnique<tprt::graph>();
  GE_ASSERT_NOTNULL(tprt_graph_);
  auto top_exe_data = static_cast<const TopologicalExecutionData *>(execution_data);
  auto sequential_exe_data = top_exe_data->base_ed;
  std::unordered_map<size_t, tprt_task_handle_t> exe_node_to_tprt_node;

  // 创建无依赖的tprt node
  for (size_t i = 0UL; i < sequential_exe_data.node_num; ++i) {
    Node *node = sequential_exe_data.nodes[i];
    const auto kernel_type = GetKernelExtInfo(node)[kKernelTypeIndex];
    if (IsWatcherPlaceholderNode(kernel_type.c_str())) {
      continue;
    }
    tprt::task_attr attr;
    GE_ASSERT_SUCCESS(SetTprtTaskAttr(node, attr));
    tprt_node_handle_t tprt_node = tprt_graph_->add_node(GetTaskFuncWrapper(node, tprt_graph_.get()), {}, attr);
    GE_ASSERT_NOTNULL(tprt_node);
    exe_node_to_tprt_node[node->node_id] = tprt_node;
  }

  // 给tprt node增加后继 node
  for (size_t i = 0U; i < sequential_exe_data.node_num; ++i) {
    Node *node = sequential_exe_data.nodes[i];
    if (exe_node_to_tprt_node.find(node->node_id) == exe_node_to_tprt_node.end()) {
      continue;
    }
    tprt_node_handle_t cur_tprt_node = exe_node_to_tprt_node[node->node_id];
    std::vector<tprt_node_handle_t> succ_tprt_nodes{};
    const auto kernel_info = GetKernelExtInfo(node);
    Watcher *watcher = top_exe_data->node_watchers[node->node_id];
    const auto cur_kernel_info = GetKernelExtInfo(node);
    for (size_t j = 0U; j < watcher->watch_num; ++j) {
      NodeIdentity node_id = watcher->node_ids[j];
      auto watch_node = sequential_exe_data.nodes[node_id];
      const auto watch_kernel_info = GetKernelExtInfo(watch_node);
      // WatherPlaceholder not add to tprt graph
      if (IsWatcherPlaceholderNode(watch_kernel_info[kKernelTypeIndex].c_str())) {
        continue;
      }
      succ_tprt_nodes.emplace_back(exe_node_to_tprt_node[node_id]);
      GELOGI("current kernel type: %s, current kernel name: %s, watch kernel type: %s, watch kernel name: %s",
             cur_kernel_info[kKernelTypeIndex].c_str(), cur_kernel_info[kKernelNameIndex].c_str(),
             watch_kernel_info[kKernelTypeIndex].c_str(), watch_kernel_info[kKernelNameIndex].c_str());
    }
    GE_ASSERT_TRUE(tprt_graph_->add_succ(cur_tprt_node, succ_tprt_nodes) == TPRT_ERROR_NONE);
  }
  return ge::GRAPH_SUCCESS;
}

tprt::task_func TprtGraphScheduler::GetTaskFuncWrapper(Node *node, tprt::graph *graph) {
  const auto kernel_type = GetKernelExtInfo(node)[kKernelTypeIndex];
  if (IsSwitchNotifyNode(kernel_type.c_str())) {
    return [node, graph](tprt_task_result *result) -> tprtErr_t {
      auto kernel_context = reinterpret_cast<const KernelContext *>(&node->context);
      tprtErr_t tprt_error = 0;
      graph->set_task_branch_idx(result, kernel_context->GetInputValue<uint32_t>(0UL));
      return tprt_error;
    };
  }

  if (IsCondSwitchNotifyNode(kernel_type.c_str())) {
    return [node, graph](tprt_task_result *result) -> tprtErr_t {
      auto kernel_context = reinterpret_cast<const KernelContext *>(&node->context);
      size_t branch_index = kernel_context->GetInputValue<bool>(0) ? 0U : 1U;
      tprtErr_t tprt_error = 0;
      graph->set_task_branch_idx(result, branch_index);
      return tprt_error;
    };
  }
  return TprtRunClass(&es_info_, node, graph);
}

KernelStatus TprtGraphScheduler::Schedule() {
  KernelStatus ret = kStatusSuccess;
  tprtErr_t tprt_error_code = tprt_graph_->exec_sync();
  if (tprt_error_code != TPRT_ERROR_NONE) {
    ret = *(static_cast<KernelStatus *>(tprt_graph_->get_error_storage()));
  }
  return ret;
}

KernelStatus TprtGraphScheduler::Schedule(int sub_graph_type, ExecutorSubscriber *es) {
  GE_ASSERT_NOTNULL(es);
  GE_ASSERT_NOTNULL(es->callback);
  es_info_.SetExecutorSubscriber(es);
  es_info_.SetSubGraphType(sub_graph_type);

  KernelStatus ret = kStatusSuccess;
  es->callback(sub_graph_type, es->arg, kModelStart, nullptr, kStatusSuccess);
  tprtErr_t tprt_error_code = tprt_graph_->exec_sync();
  if (tprt_error_code != TPRT_ERROR_NONE) {
    ret = *(static_cast<KernelStatus *>(tprt_graph_->get_error_storage()));
  }
  es->callback(sub_graph_type, es->arg, kModelEnd, nullptr, ret);
  return ret;
}

tprt_parallel_constraint_t TprtGraphScheduler::GetParallelConstraint(const std::string &kernel_type) {
  const auto kernel_info = KernelRegistry::GetInstance().FindKernelInfo(kernel_type);
  GE_ASSERT_NOTNULL(kernel_info);
  if (kernel_info->critical_section.empty()) {
    return nullptr;
  }
  auto iter = constraints_.find(kernel_info->critical_section);
  if (iter != constraints_.end()) {
    return iter->second;
  }

  tprt_parallel_constraint_t constraint = tprt_graph_->add_parallel_constraint(kParallelNum);
  constraints_[kernel_info->critical_section] = constraint;
  return constraint;
}

ge::graphStatus TprtGraphScheduler::SetTprtTaskAttr(const Node *node, tprt::task_attr &attr) {
  const auto kernel_info = GetKernelExtInfo(node);
  const auto &kernel_type = kernel_info[kKernelTypeIndex];
  const auto &kernel_name = kernel_info[kKernelNameIndex];
  const auto tprt_node_name = kernel_type + "@" + kernel_name;
  attr.set_name(tprt_node_name.c_str());
  const auto constraint = GetParallelConstraint(kernel_type);
  if (constraint != nullptr) {
    attr.set_parallel_constraint(constraint);
  }

  if (IsWaitAnyone(kernel_type.c_str())) {
    attr.set_wait_any();
    return ge::GRAPH_SUCCESS;
  }

  if (IsFreeNode(kernel_type.c_str())) {
    attr.set_priority(static_cast<uint8_t>(tprt::TaskPriority::HIGH));
    return ge::GRAPH_SUCCESS;
  }

  if (IsSwitchNotifyNode(kernel_type.c_str())) {
    auto branch_node_num = GetBranchNodeNum(node);
    attr.set_branch_node_num(branch_node_num);
    return ge::GRAPH_SUCCESS;
  }

  if (IsCondSwitchNotifyNode(kernel_type.c_str())) {
    attr.set_branch_node_num(kCondSwitchNotifyBranchNum);
    return ge::GRAPH_SUCCESS;
  }

  return ge::GRAPH_SUCCESS;
}
std::vector<std::string> TprtGraphScheduler::GetKernelExtInfo(const Node *node) const {
  std::string kernel_type;
  std::string kernel_name;
  auto kernel_context = reinterpret_cast<const KernelContext *>(&node->context);
  if (kernel_context != nullptr) {
    const auto *ext_info = reinterpret_cast<const KernelExtendInfo *>(kernel_context->GetKernelExtend());
    if (ext_info != nullptr) {
      kernel_type = ext_info->GetKernelType();
      kernel_name = ext_info->GetKernelName();
    }
  }
  return {std::move(kernel_type), std::move(kernel_name)};
}

uint32_t TprtGraphScheduler::GetBranchNodeNum(const Node *node) const {
  uint32_t branch_node_num = 0U;
  const auto kernel_type = GetKernelExtInfo(node)[kKernelTypeIndex];
  if (!IsSwitchNotifyNode(kernel_type.c_str())) {
    return branch_node_num;
  }

  auto top_exe_data = static_cast<const TopologicalExecutionData *>(execution_data_);
  Watcher *watchers = top_exe_data->node_watchers[node->node_id];
  for (size_t i = 0; i < watchers->watch_num; ++i) {
    NodeIdentity node_id = watchers->node_ids[i];
    auto watch_node = top_exe_data->base_ed.nodes[node_id];
    const auto watch_kernel_type = GetKernelExtInfo(watch_node)[kKernelTypeIndex];
    if (IsBranchPivot(watch_kernel_type.c_str())) {
      branch_node_num++;
    }
  }
  return branch_node_num;
}

void TprtGraphScheduler::GetCurrentCtx(rtContext_t &ctx) const {
  auto ret = rtCtxGetCurrent(&ctx);
  if ((ret == RT_ERROR_NONE) && (ctx != nullptr)) {
    return;
  }
  int32_t device_id = 0;
  auto rtErr = rtGetDevice(&device_id);
  if (rtErr != RT_ERROR_NONE) {
    GELOGW("Failed to get device id, ret 0x%X", rtErr);
  }
  ret = rtGetPriCtxByDeviceId(device_id, &ctx);
  if ((ret == RT_ERROR_NONE) && (ctx != nullptr)) {
    return;
  }
  GELOGW("Failed to get current context, ret 0x%X", ret);
  return;
}

std::function<tprtErr_t(uint32_t)> TprtGraphScheduler::TprtWorkerInitFunc(
    const rtContext_t ctx, const error_message::Context &error_context) const {
  return [ctx, error_context](uint32_t) -> tprtErr_t {
    auto rtErr = rtCtxSetCurrent(ctx);
    if (rtErr != RT_ERROR_NONE) {
      GELOGW("Failed to set current context, ret 0x%X", rtErr);
      REPORT_CALL_ERROR("E19999", "Set current context, ret 0x%X", rtErr);
      return TPRT_ERROR_THREAD_LOOP;
    }
    ErrorManager::GetInstance().SetErrorContext(error_context);
    return TPRT_ERROR_NONE;
  };
}
}  // namespace gert
