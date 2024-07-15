/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_TPRT_RUN_CLASS_H
#define AIR_CXX_TPRT_RUN_CLASS_H

#include "executor_subscriber_info.h"
#include "tprt/src/api/cpp/task.hpp"
#include "tprt/src/api/cpp/graph.hpp"
#include "exe_graph/runtime/extended_kernel_context.h"
#include "framework/common/debug/ge_log.h"
#include "core/executor_error_code.h"
#include "core/executor/executor_base_def.h"

namespace gert {
class TprtRunClass {
 public:
  TprtRunClass(ExecutorSubscriberInfo *es_info, Node *node, tprt::graph *graph)
      : es_info_(es_info), node_(node), tprt_graph_(graph) {}
  tprtErr_t operator()(tprt_task_result *result) const {
    KernelStatus ret = kStatusSuccess;
    if (es_info_->IsEnable()) {
      ExecutorSubscriber *es = es_info_->GetExecutorSubscriber();
      es->callback(es_info_->GetSubGraphType(), es_info_->GetExecutorSubscriber()->arg, kExecuteStart, node_,
                   kStatusSuccess);
      ret = node_->func(&node_->context);
      es->callback(es_info_->GetSubGraphType(), es_info_->GetExecutorSubscriber()->arg, kExecuteEnd, node_, ret);
    } else {
      ret = node_->func(&node_->context);
    }

    tprtErr_t tprt_error = 0;
    if (ret != kStatusSuccess) {
      tprt_graph_->set_task_error(result, &ret, sizeof(KernelStatus));
      if (ret == ge::END_OF_SEQUENCE) {
        GELOGI("kernel exec normal exit, kernel name: %s, kernel type: %s",
               reinterpret_cast<const ExtendedKernelContext *>(&node_->context)->GetKernelName(),
               reinterpret_cast<const ExtendedKernelContext *>(&node_->context)->GetKernelType());
        tprt_error = TPRT_ERROR_NORMAL_EXIT;
      } else {
        GELOGE(ge::FAILED, "kernel exec failed, kernel name: %s, kernel type: %s",
               reinterpret_cast<const ExtendedKernelContext *>(&node_->context)->GetKernelName(),
               reinterpret_cast<const ExtendedKernelContext *>(&node_->context)->GetKernelType());
        tprt_error = TPRT_ERROR_GRAPH_EXE_FAILED;
      }
    }
    return tprt_error;
  }

 private:
  ExecutorSubscriberInfo *es_info_;
  Node *node_;
  tprt::graph *tprt_graph_;
};
}  // namespace gert

#endif  // AIR_CXX_TPRT_RUN_CLASS_H
