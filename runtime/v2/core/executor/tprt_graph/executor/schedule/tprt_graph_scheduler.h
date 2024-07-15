/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_TPRT_GRAPH_SCHEDULER_H
#define AIR_CXX_TPRT_GRAPH_SCHEDULER_H

#include <memory>
#include <vector>
#include <array>
#include <unordered_map>
#include "runtime/subscriber/executor_subscriber_c.h"
#include "executor_subscriber_info.h"
#include "ge/ge_api_types.h"
#include "graph/ge_error_codes.h"
#include "core/executor/executor_base_def.h"
#include "framework/runtime/exe_graph_executor.h"
#include "tprt/src/api/cpp/task.hpp"
#include "tprt/src/api/cpp/graph.hpp"
#include "runtime/rt.h"
#include "common/util/error_manager/error_manager.h"
namespace gert {

class TprtGraphScheduler {
 public:
  explicit TprtGraphScheduler(size_t thread_num) : thread_num_(thread_num){};
  ~TprtGraphScheduler() {
    tprt_graph_ = nullptr;
    (void)tprt::destroy();
  };

  ge::graphStatus Prepare(const void *execution_data);
  KernelStatus Schedule();
  KernelStatus Schedule(int sub_graph_type, ExecutorSubscriber *es);

 private:
  tprt::task_func GetTaskFuncWrapper(Node *node, tprt::graph *graph);
  ge::graphStatus SetTprtTaskAttr(const Node *node, tprt::task_attr &attr);
  tprt_parallel_constraint_t GetParallelConstraint(const std::string &kernel_type);
  std::vector<std::string> GetKernelExtInfo(const Node *node) const;
  uint32_t GetBranchNodeNum(const Node *node) const;
  void GetCurrentCtx(rtContext_t &ctx) const;
  std::function<tprtErr_t(uint32_t)> TprtWorkerInitFunc(const rtContext_t ctx,
                                                        const error_message::Context &error_context) const;

 private:
  size_t thread_num_;
  const void *execution_data_{nullptr};
  std::unique_ptr<tprt::graph> tprt_graph_;
  std::unordered_map<std::string, tprt_parallel_constraint_t> constraints_;
  ExecutorSubscriberInfo es_info_;
};
}  // namespace gert

#endif  // AIR_CXX_TPRT_GRAPH_SCHEDULER_H
