/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "user_graph_ctrl.h"
#include "common/memory/tensor_trans_utils.h"

#define JIT_CTRL_ASSERT(exp, ...)               \
  do {                                          \
    bool tmp_ret = (exp);                       \
    if (!tmp_ret) {                             \
      Finalize();                                \
      GE_ASSERT_TRUE(tmp_ret, __VA_ARGS__);     \
      return ::ErrorResult();                   \
    }                                           \
  } while (false)

#define JIT_CTRL_ASSERT_NOTNULL(v, ...) JIT_CTRL_ASSERT(((v) != nullptr), __VA_ARGS__)
#define JIT_CTRL_ASSERT_TRUE(v, ...) JIT_CTRL_ASSERT(((v)), __VA_ARGS__)
#define JIT_CTRL_ASSERT_SUCCESS(v, ...) JIT_CTRL_ASSERT(((v) == ge::SUCCESS), __VA_ARGS__)
#define JIT_CTRL_ASSERT_RT_OK(v, ...) JIT_CTRL_ASSERT(((v) == 0), __VA_ARGS__)
namespace ge {
namespace {
std::string UserGraphExecutionToString(const std::unique_ptr<UserGraphExecution> &task) {
  std::stringstream ss;
  ss << "ExeTask inputs_size: [" << task->rt_inputs.size() << "],";
  for (size_t i = 0U; i < task->external_inputs.size(); ++i) {
    auto ge_tensor = TensorAdapter::AsGeTensor(task->external_inputs[i]);
    ss << i << ":[";
    ss << "shape:[" << ge_tensor.GetTensorDesc().GetShape().ToString() << "],";
    ss << "origin_shape:[" << ge_tensor.GetTensorDesc().GetOriginShape().ToString() << "],";
    ss << "format:[" << TypeUtils::FormatToSerialString(ge_tensor.GetTensorDesc().GetFormat()) << "],";
    ss << "origin_format:[" << TypeUtils::FormatToSerialString(ge_tensor.GetTensorDesc().GetOriginFormat()) << "],";
    ss << "dtype:[" << TypeUtils::DataTypeToSerialString(ge_tensor.GetTensorDesc().GetDataType()) << "]";
    ss << "]";
  }
  return ss.str();
}
} // namespace
Status JitExecutorPool::AddJitExecutor(unique_ptr<JitExecutor> &jit_executor) {
  auto idle_executor = jit_executor.get();
  std::lock_guard<std::mutex> locker(executors_mutex_);
  executors.emplace_back(std::move(jit_executor));

  std::lock_guard<std::mutex> idle_locker(idle_mutex_);
  idle_executors.push(idle_executor);
  GELOGD("Add new jit executor, total num is %zu.", executors.size());
  return SUCCESS;
}

JitExecutor *JitExecutorPool::GetIdleExecutor() {
  std::lock_guard<std::mutex> locker(idle_mutex_);
  if (idle_executors.empty()) {
    return nullptr;
  }
  auto idle_executor = idle_executors.top();
  idle_executors.pop();
  return idle_executor;
}

void JitExecutorPool::BackToIdle(JitExecutor *jit_executor) {
  std::lock_guard<std::mutex> locker(idle_mutex_);
  idle_executors.push(jit_executor);
}

Status JitExecutorPool::Finalize() {
  std::lock_guard<std::mutex> locker(executors_mutex_);
  for (const auto &executor : executors) {
    GE_ASSERT_SUCCESS(executor->Finalize());
  }
  executors.clear();
  return SUCCESS;
}
size_t JitExecutorPool::Size() {
  std::lock_guard<std::mutex> locker(executors_mutex_);
  return executors.size();
}
bool JitExecutorPool::IsGraphNeedRebuild() {
  std::lock_guard<std::mutex> locker(executors_mutex_);
  for (const auto &executor : executors) {
    if (executor->IsUserGraphNeedRebuild()) {
      return true;
    }
  }
  return false;
}

Status UserGraphControl::Finalize() {
  GELOGD("Start to finalize user graph ctrl");
  std::unique_lock<std::mutex> lock(add_execution_mutex_);
  while (!jit_futures_.empty()) {
    try {
      GELOGI("Wait jit thread to finish.");
      const Status ret_status = jit_futures_.front().get();
      if (ret_status != SUCCESS) {
        REPORT_CALL_ERROR("E19999", "UserGraph %u run failed", user_graph_id_);
        GELOGE(ret_status, "[UserGraphCtrl][RunGraphAsync] UserGraph %u run failed", user_graph_id_);
      }
    } catch (std::runtime_error &e) {
      GELOGE(INTERNAL_ERROR, "Got an exception, reason[%s].", e.what());
    }
    jit_futures_.pop();
  }

  StopQueue();
  lock.unlock();
  GE_ASSERT_SUCCESS(jit_executor_pool_.Finalize());
  return SUCCESS;
}

Status UserGraphControl::AddGraphInstance() {
  auto jit_executor = JitExecutor::Create(inner_session_, executions_, order_, compile_context_, compile_mutex_);
  JIT_CTRL_ASSERT_NOTNULL(jit_executor, "[Session:%lu][UserGraph:%u]Failed to create jit executor instance.",
                          inner_session_.GetSessionId(), user_graph_id_);
  JIT_CTRL_ASSERT_SUCCESS(jit_executor_pool_.AddJitExecutor(jit_executor));
  const auto size = jit_executor_pool_.Size();
  GELOGD("[AddGraphInstance]Add new jit executor for graph[%u], total instance is %zu.", user_graph_id_,
         size);
  return SUCCESS;
}

void UserGraphControl::RunGraphAsync(std::unique_ptr<UserGraphExecution> &task) {
  GELOGI("RunGraphAsync USER_GRAPH[%u] with %s", user_graph_id_, UserGraphExecutionToString(task).c_str());
  std::lock_guard<std::mutex> lock(add_execution_mutex_);
  executions_.push(std::move(task));
}

Status UserGraphControl::ConstructInputTensors(const ComputeGraphPtr &compute_graph) {
  std::vector<GeTensor> inputs_temp;
  is_unknown_input_shape_ = false;
  user_graph_inputs_.clear();
  for (const auto &node : compute_graph->GetInputNodes()) {
    JIT_CTRL_ASSERT_NOTNULL(node);
    JIT_CTRL_ASSERT_NOTNULL(node->GetOpDesc());
    const auto &tensor_desc = node->GetOpDesc()->GetOutputDesc(0U);
    JIT_CTRL_ASSERT_TRUE(!tensor_desc.IsValid(), "The tensor desc of input node %s:%s is invalid", node->GetName().c_str(),
                         node->GetType().c_str());
    GELOGD("Set input node[%s] tensor desc original shape[%s], shape[%s]", node->GetNamePtr(),
           tensor_desc.GetOriginShape().ToString().c_str(), tensor_desc.GetShape().ToString().c_str());
    if (tensor_desc.GetShape().IsUnknownShape()) {
      is_unknown_input_shape_ = true;
    }
    GeTensor tensor_tmp(tensor_desc);
    inputs_temp.emplace_back(TensorAdapter::NormalizeGeTensor(tensor_tmp));
    GELOGD("Normalize graph %s input %s[%s] -> %s[%s] addr %lu size %lu", compute_graph->GetName().c_str(),
            ge::TypeUtils::FormatToSerialString(tensor_tmp.GetTensorDesc().GetFormat()).c_str(),
            tensor_tmp.GetTensorDesc().GetShape().ToString().c_str(),
            ge::TypeUtils::FormatToSerialString(inputs_temp.back().MutableTensorDesc().GetFormat()).c_str(),
            inputs_temp.back().MutableTensorDesc().GetShape().ToString().c_str(),
            PtrToValue(inputs_temp.back().GetData().GetData()),
            inputs_temp.back().GetData().GetSize());
  }
  user_graph_inputs_.reserve(inputs_temp.size());
  for (const auto &input : inputs_temp) {
    user_graph_inputs_.emplace_back(TensorAdapter::AsTensor(input));
  }
  return SUCCESS;
}

std::vector<Tensor> UserGraphControl::GetInputTensors(bool &is_unknown_input_shape) const {
  is_unknown_input_shape = is_unknown_input_shape_;
  return user_graph_inputs_;
}

void UserGraphControl::SetLoadOptions(const std::map<AscendString, AscendString> &load_options) {
  std::unique_lock<std::mutex> lock(options_mutex_);
  load_options_ = load_options;
}


std::map<AscendString, AscendString> UserGraphControl::GetLoadOptions() const {
  std::unique_lock<std::mutex> lock(options_mutex_);
  return load_options_;
}

Status UserGraphControl::CompileGraph() {
  bool is_unknown_input_shape;
  auto inputs = GetInputTensors(is_unknown_input_shape);
  if (is_unknown_input_shape) {
    GELOGI("CompileGraph dynamic graph %u skip.", user_graph_id_);
    return SUCCESS;
  }
  auto compile_task = MakeUnique<UserGraphExecution>(user_graph_id_, std::move(inputs), nullptr);
  GE_ASSERT_NOTNULL(compile_task);

  GELOGI("CompileGraph USER_GRAPH[%u] with %s", user_graph_id_, UserGraphExecutionToString(compile_task).c_str());
  auto jit_executor = jit_executor_pool_.GetIdleExecutor();
  JIT_CTRL_ASSERT_NOTNULL(jit_executor);
  GELOGD("Start to CompileGraph");
  GE_ASSERT_SUCCESS(jit_executor->CompileGraph(std::move(*compile_task)));
  jit_executor_pool_.BackToIdle(jit_executor);
  return SUCCESS;
}

CompiledGraphSummaryPtr UserGraphControl::GetCompiledGraphSummary() {
  bool is_unknown_input_shape;
  auto inputs = GetInputTensors(is_unknown_input_shape);
  if (is_unknown_input_shape) {
    GELOGI("dynamic graph %u skip.", user_graph_id_);
    return nullptr;
  }

  GELOGI("GetCompiledGraphSummary USER_GRAPH[%u]", user_graph_id_);
  std::vector<GeTensor> ge_tensors;
  std::vector<gert::Tensor> rt_inputs;
  rt_inputs.resize(inputs.size());
  for (size_t i = 0U; i < inputs.size(); ++i) {
    GE_ASSERT_SUCCESS(TensorTransUtils::TransTensorToGertTensor(inputs[i], rt_inputs[i]));
    ge_tensors.emplace_back(TensorAdapter::AsGeTensor(inputs[i]));
  }
  ExecutionPoint *ep;
  GE_ASSERT_SUCCESS(order_.FirstPoint(ge_tensors, ep));
  GELOGD("Get EP[%ld] of USER_GRAPH[%u] for GetCompiledGraphSummary", ep->GetId(), user_graph_id_);
  if (!ep->IsLast()) {
    GELOGD("CompiledGraph is not last");
    return nullptr;
  }

  auto gep = ep->FindGuarded(rt_inputs);
  if (gep == nullptr || !gep->Compiled()) {
    GELOGD("Guarde is not exist or Compiled");
    return nullptr;
  }
  GELOGD("Get GEP[compiled_graph_id:%u] [compiled? %d] of EP[%ld] USER_GRAPH[%u].", gep->GetCompiledGraphId(),
         gep->Compiled(), ep->GetId(), user_graph_id_);
  CompiledGraphSummaryPtr ret{nullptr};
  GE_ASSERT_SUCCESS(compile_context_.GetCompiledGraphSummary(gep->GetCompiledGraphId(), ret));
  return ret;
}

Status UserGraphControl::LoadGraph(const std::map<AscendString, AscendString> &options, void *stream) {
  bool is_unknown_input_shape;
  auto inputs = GetInputTensors(is_unknown_input_shape);
  if (is_unknown_input_shape) {
    GELOGI("CompileGraph dynamic graph %u skip.", user_graph_id_);
    SetLoadOptions(options);
    return SUCCESS;
  }
  auto load_task = MakeUnique<UserGraphExecution>(user_graph_id_, std::move(inputs), nullptr);
  GE_ASSERT_NOTNULL(load_task);
  load_task->stream = stream;
  load_task->load_options = options;

  GELOGI("LoadGraph USER_GRAPH[%u] with %s", user_graph_id_, UserGraphExecutionToString(load_task).c_str());
  auto jit_executor = jit_executor_pool_.GetIdleExecutor();
  JIT_CTRL_ASSERT_NOTNULL(jit_executor);
  GELOGD("Start to LoadGraph");
  GE_ASSERT_SUCCESS(jit_executor->LoadGraph(std::move(*load_task)));
  jit_executor_pool_.BackToIdle(jit_executor);
  return SUCCESS;
}

Status UserGraphControl::ExecuteGraphWithStreamAsync(std::unique_ptr<UserGraphExecution> &task) {
  GELOGI("ExecuteGraphWithStreamAsync USER_GRAPH[%u] with %s", user_graph_id_, UserGraphExecutionToString(task).c_str());
  auto jit_executor = jit_executor_pool_.GetIdleExecutor();
  JIT_CTRL_ASSERT_NOTNULL(jit_executor);
  GELOGD("Start to ExecuteGraphWithStreamAsync");
  GE_ASSERT_SUCCESS(jit_executor->Execute(std::move(*task)));
  jit_executor_pool_.BackToIdle(jit_executor);
  return SUCCESS;
}

void UserGraphControl::StopQueue() {
  thread_is_stopped_.store(true);
  if (user_graph_exe_thread_.joinable()) {
    user_graph_exe_thread_.join();
  }
  jit_exe_thread_pool_.Destroy();
}

void UserGraphControl::ExecuteUserGraph() {
  while (!thread_is_stopped_) {
    if (executions_.empty()) {
      continue;
    }
    std::unique_lock<std::mutex> lock(add_execution_mutex_);
    auto jit_executor = jit_executor_pool_.GetIdleExecutor();
    if (jit_executor == nullptr) {
      // 当前没有可用执行器，task要等等
      return;
    }
    std::shared_ptr<UserGraphExecution> exe_task = std::move(executions_.front());
    executions_.pop();
    GELOGD("Start to commit user graph execution task");
    lock.unlock();

    auto fut = jit_exe_thread_pool_.commit(
        [pool = &jit_executor_pool_, executor = jit_executor, task = std::move(exe_task)]() -> Status {
          GELOGI("Start to commit user graph execution task in thread");
          GE_MAKE_GUARD(jit_executor_to_idle, ([&pool, &executor]() { pool->BackToIdle(executor); }));
          GE_ASSERT_SUCCESS(executor->Run(std::move(*task)));
          return SUCCESS;
        });
    std::lock_guard<std::mutex> futs_lock(jit_futures_mutex_);
    if (!fut.valid()) {
      GELOGE(GRAPH_FAILED, "Failed to commit new task.");
      StopQueue();
      return;
    }
    jit_futures_.emplace(std::move(fut));
  }
}
bool UserGraphControl::IsUserGraphNeedRebuild() {
  const auto is_need_rebuild = jit_executor_pool_.IsGraphNeedRebuild();
  GELOGI("Graph instance id %u need rebuild : %d", user_graph_id_, is_need_rebuild);
  return is_need_rebuild;
}
}  // namespace ge