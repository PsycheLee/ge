/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef USER_GRAPH_CTRL_H
#define USER_GRAPH_CTRL_H
#include <vector>
#include <queue>
#include <stack>
#include <memory>

#include "exe_graph/runtime/tensor.h"
#include "external/ge/ge_api_types.h"

#include "graph/compute_graph.h"

#include "compile_context.h"
#include "exe_points/execution_order.h"
#include "jit_executor.h"
#include "common/thread_pool.h"

namespace ge {
namespace {
constexpr uint32_t kDefaultJitExeThreadPoolSize = 8U;
}
class JitExecutorPool {
 public:
  Status AddJitExecutor(std::unique_ptr<JitExecutor> &jit_executor);
  JitExecutor *GetIdleExecutor();
  void BackToIdle(JitExecutor *jit_executor);
  Status Finalize();
  size_t Size();
  bool IsGraphNeedRebuild();

 private:
  std::mutex executors_mutex_;
  std::vector<std::unique_ptr<JitExecutor>> executors;
  std::mutex idle_mutex_;
  std::stack<JitExecutor *> idle_executors;
};
class UserGraphControl {
 public:
  UserGraphControl(uint32_t user_graph_id, const ComputeGraphPtr &graph, CompileContext &compile_context,
                   InnerSession &inner_session)
      : user_graph_id_(user_graph_id),
        order_(UserGraph({user_graph_id, graph})),
        compile_context_(compile_context),
        inner_session_(inner_session),
        jit_exe_thread_pool_("jit_exe", kDefaultJitExeThreadPoolSize, true) {
    user_graph_exe_thread_ = std::thread(&UserGraphControl::ExecuteUserGraph, this);
  }
  ~UserGraphControl() {
    (void)Finalize();
  }

  Status AddGraphInstance();
  void RunGraphAsync(std::unique_ptr<UserGraphExecution> &task);
  Status ExecuteGraphWithStreamAsync(std::unique_ptr<UserGraphExecution> &task);
  Status CompileGraph(std::unique_ptr<UserGraphExecution> &task);
  CompiledGraphSummaryPtr GetCompiledGraphSummary(std::unique_ptr<UserGraphExecution> &task);
  Status LoadGraph(std::unique_ptr<UserGraphExecution> &task);
  Status Finalize();
  bool IsUserGraphNeedRebuild();
  Status ConstructInputTensors(const ComputeGraphPtr &compute_graph);
  std::vector<Tensor> GetInputTensors(bool &is_unknown_input_shape) const;
  void SetLoadOptions(const std::map<AscendString, AscendString> &load_options);
  std::map<AscendString, AscendString> GetLoadOptions() const;

 private:
  void StopQueue();
  void ExecuteUserGraph();

  uint32_t user_graph_id_;
  ExecutionOrder order_;
  CompileContext &compile_context_;
  InnerSession &inner_session_;
  std::mutex compile_mutex_;

  std::mutex add_execution_mutex_;
  std::atomic_bool thread_is_stopped_{false};
  UserGraphExecutionQueue executions_;
  std::thread user_graph_exe_thread_;

  // mutext is inside
  JitExecutorPool jit_executor_pool_;
  ThreadPool jit_exe_thread_pool_;
  std::mutex jit_futures_mutex_;
  std::queue<std::future<Status>> jit_futures_;
  std::vector<Tensor> user_graph_inputs_;
  bool is_unknown_input_shape_{false};
  mutable std::mutex options_mutex_;
  std::map<AscendString, AscendString> load_options_;
  // std::vector<std::unique_ptr<JitExecutor>> executors_; // 实例
};
}  // namespace ge

#endif  // USER_GRAPH_CTRL_H
