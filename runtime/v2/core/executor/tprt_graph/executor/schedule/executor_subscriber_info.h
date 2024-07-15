/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_EXECUTOR_SUBSCRIBER_INFO_H
#define AIR_CXX_EXECUTOR_SUBSCRIBER_INFO_H

#include "runtime/subscriber/executor_subscriber_c.h"
#include "framework/runtime/exe_graph_executor.h"

namespace gert {
class ExecutorSubscriberInfo {
 public:
  ExecutorSubscriberInfo() {}
  ExecutorSubscriberInfo(const ExecutorSubscriberInfo &) = delete;
  ExecutorSubscriberInfo &operator=(const ExecutorSubscriberInfo &) = delete;
  ~ExecutorSubscriberInfo() {}
  bool IsEnable() const {
    return es_ != nullptr;
  }
  void SetExecutorSubscriber(ExecutorSubscriber *es) {
    es_ = es;
  }
  ExecutorSubscriber *GetExecutorSubscriber() const {
    return es_;
  }
  void SetSubGraphType(const int sub_graph_type) {
    sub_graph_type_ = sub_graph_type;
  }
  int GetSubGraphType() const {
    return sub_graph_type_;
  }
 private:
  ExecutorSubscriber *es_ = nullptr;
  int sub_graph_type_ = kMainExeGraph;
};
}  // namespace gert

#endif  // AIR_CXX_EXECUTOR_SUBSCRIBER_INFO_H
