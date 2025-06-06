/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "jit_executor.h"

#include <checker.h>
#include <runtime/stream.h>
#include "framework/runtime/gert_api.h"
#include "common/memory/tensor_trans_utils.h"
#include "graph/manager/util/rt_context_util.h"
#include "graph/ge_context.h"

#define JIT_ASSERT(exp, tsk, ...)              \
  do {                                          \
    bool tmp_ret = (exp);                       \
    if (!tmp_ret) {                             \
      std::vector<Tensor> error_outputs;        \
      tsk.callback(ge::FAILED, error_outputs); \
      GE_ASSERT_TRUE(tmp_ret, __VA_ARGS__);     \
      return ::ErrorResult();                   \
    }                                           \
  } while (false)

#define JIT_ASSERT_NOTNULL(v, t, ...) JIT_ASSERT(((v) != nullptr), (t), __VA_ARGS__)
#define JIT_ASSERT_SUCCESS(v, t, ...) JIT_ASSERT(((v) == ge::SUCCESS), (t),  __VA_ARGS__)
#define JIT_ASSERT_RT_OK(v, t, ...) JIT_ASSERT(((v) == 0), (t),  __VA_ARGS__)

namespace ge {
namespace {
void PrepareOutputs(const ExecutionPoint &ep, std::vector<gert::Tensor> &outputs,
                    std::vector<GeTensor> &output_ge_tensors) {
  outputs.resize(ep.GetEpOutNum());
  output_ge_tensors.resize(ep.GetEpOutNum());
  for (auto &tensor : outputs) {
    tensor.SetOriginFormat(FORMAT_RESERVED);
    tensor.SetData(gert::TensorData());
  }
}
// todo if host exec option, remember to handle
Status CopyHostInputsToDevice(UserGraphExecution &execution_task, Allocator *const allocator) {
  auto &external_inputs = execution_task.external_inputs;
  auto &inputs = execution_task.rt_inputs;
  auto &inputs_memblocks = execution_task.inputs_memblocks;
  for (size_t i = 0U; i < external_inputs.size(); ++i) {
    GE_ASSERT_SUCCESS(TensorTransUtils::TransHostTensorToDeviceGertTensor(allocator, external_inputs[i], inputs[i],
                                                                          inputs_memblocks[i]));
  }
  return SUCCESS;
}

Status FreeInputsAllocByJit(std::vector<MemBlock *> &input_blocks) {
  for (auto &mem_block: input_blocks) {
    GE_ASSERT_NOTNULL(mem_block);
    mem_block->Free();
  }
  return SUCCESS;
}
}  // namespace
JitExecutor::JitExecutor(InnerSession &inner_session, UserGraphExecutionQueue &task_queue, ExecutionOrder &order,
                         CompileContext &compile_context, std::mutex &mutex)
    : inner_session_(inner_session),
      task_queue_(task_queue),
      order_(order),
      compile_context_(compile_context),
      mutex_(mutex) {}

std::unique_ptr<JitExecutor> JitExecutor::Create(InnerSession &inner_session, UserGraphExecutionQueue &task_queue,
                                                 ExecutionOrder &order, CompileContext &compile_context,
                                                 std::mutex &mutex) {
  auto jit = std::unique_ptr<JitExecutor>(new JitExecutor(inner_session, task_queue, order, compile_context, mutex));
  GE_ASSERT_NOTNULL(jit);

  // add rt context before create jix executor
  jit.get()->device_id_ = static_cast<int32_t>(GetContext().DeviceId());
  GE_ASSERT_RT_OK(rtSetDevice(jit.get()->device_id_));
  GELOGI("Set device, session id %lu,device id:%u.", inner_session.GetSessionId(), GetContext().DeviceId());
  GE_ASSERT_RT_OK(rtStreamCreate(&(jit.get()->stream_), 0));
  // prepare allocator
  auto device_allocator = gert::AllocatorFactory::Create("usergraph", gert::kOnDeviceHbm);
  GE_ASSERT_NOTNULL(device_allocator);
  jit.get()->device_allocator_ = std::move(device_allocator);
  GE_ASSERT_SUCCESS(inner_session.RegisterExternalAllocator(jit.get()->stream_, jit.get()->device_allocator_));
  return jit;
}

Status JitExecutor::Finalize() {
  for (const auto &gep_2_id : geps_to_inner_ge_graph_id_) {
    if (gep_2_id.first->GetCompiledGraphId() == gep_2_id.second) {
      GELOGI("[Jit]RemoveGraph %u from session %u", gep_2_id.second, inner_session_.GetSessionId());
      GE_ASSERT_SUCCESS(inner_session_.RemoveGraph(gep_2_id.second));
    }
  }
  geps_to_inner_ge_graph_id_.clear();
  compiled_ge_graph_id_.clear();
  GE_ASSERT_RT_OK(rtSetDevice(device_id_));
  GE_ASSERT_SUCCESS(inner_session_.UnregisterExternalAllocator(stream_));
  device_allocator_ = nullptr;
  GE_ASSERT_RT_OK(rtStreamDestroy(stream_));
  GE_ASSERT_RT_OK(rtDeviceReset(device_id_));
  return SUCCESS;
}
Status JitExecutor::Run(UserGraphExecution &&task) {
  ExecutionPoint *ep;
  GE_ASSERT_RT_OK(rtSetDevice(device_id_));
  JIT_ASSERT_SUCCESS(CopyHostInputsToDevice(task, device_allocator_.get()), task);
  std::vector<GeTensor> ge_tensors;
  for (auto &input_tensor : task.external_inputs) {
    ge_tensors.emplace_back(TensorAdapter::AsGeTensor(input_tensor));
  }
  JIT_ASSERT_SUCCESS(order_.FirstPoint(ge_tensors, ep), task);
  GELOGD("Get EP[%ld] of USER_GRAPH[%u]", ep->GetId(), task.user_graph_id);

  std::vector<gert::Tensor> tensors0 = std::move(task.rt_inputs);
  std::vector<gert::Tensor> tensors1;
  auto inputs = &tensors0;
  auto outputs = &tensors1;

  while (ep != nullptr) {
    auto gep = ep->FindOrCreateGuarded(*inputs);
    JIT_ASSERT_NOTNULL(gep, task);
    GELOGD("Get GEP[compiled_graph_id:%u] [compiled? %d] of EP[%ld] USER_GRAPH[%u].", gep->GetCompiledGraphId(),
           gep->Compiled(), ep->GetId(), task.user_graph_id);

    uint32_t guarded_ep_instance_id;
    JIT_ASSERT_SUCCESS(CompileAndLoad(*inputs, gep, guarded_ep_instance_id, stream_), task);
    PrepareOutputs(*ep, *outputs, ge_tensors);
    GELOGD("ExecuteGraphWithStreamAsync GEP[ins_id:%u] of EP[%ld] USER_GRAPH[%u].", guarded_ep_instance_id,
           gep->GetOwnerEp()->GetId(), task.user_graph_id);
    GE_ASSERT_RT_OK(rtSetDevice(device_id_));
    JIT_ASSERT_SUCCESS(inner_session_.ExecuteGraphWithStreamAsync(guarded_ep_instance_id, stream_, *inputs, *outputs), task);

    for (size_t i = 0U; i < ge_tensors.size(); ++i) {
      JIT_ASSERT_SUCCESS(TensorTransUtils::TransRtTensorToGeTensor((*outputs)[i], ge_tensors[i]), task);
    }
    JIT_ASSERT_SUCCESS(order_.NextPoint(*ep, ge_tensors, ep), task);
    if (ep != nullptr) {
      std::swap(inputs, outputs);
    }
  }
  std::vector<Tensor> final_outputs;
  JIT_ASSERT_RT_OK(rtStreamSynchronize(stream_), task);
  JIT_ASSERT_SUCCESS(TensorTransUtils::TransRtTensorToTensor(*outputs, final_outputs, true), task);
  GE_CHECK_NOTNULL(task.callback);
  task.callback(SUCCESS, final_outputs);
  GE_ASSERT_GRAPH_SUCCESS(FreeInputsAllocByJit(task.inputs_memblocks));
  return SUCCESS;
}
Status JitExecutor::CompileAndLoad(const std::vector<gert::Tensor> &inputs, GuardedExecutionPoint *gep,
                                   uint32_t &instance_id, rtStream_t stream) {
  /*
   * | epm status    | instance exists | instance does not exist |
   * |---------------|-----------------|--------------------|
   * | not compiled  | ERROR           | compile + load     |
   * | compiled      | load            | fork + load        |
   * | loaded        | do nothing      | ERROR              |
   *
   *  NOTE: The "Compiled & Instance Exists" scenario represents a cache aged case,
   *        which has not been implemented yet.
   */
  // todo handle mutex here
  // compile and load need to lock mutex_
  // find instance just read mutex
  std::lock_guard<std::mutex> locker(mutex_);
  if (!gep->Compiled()) {
    instance_id = compile_context_.GenNewGraphId();
    GELOGI("Start to compile GEP[%u] for EP[%ld].", instance_id, gep->GetOwnerEp()->GetId());
    GE_ASSERT_TRUE(geps_to_inner_ge_graph_id_.emplace(gep, instance_id).second);

    GE_ASSERT_SUCCESS(compile_context_.Compile(instance_id, gep->GetGraph(), inputs));
    GE_ASSERT_RT_OK(rtSetDevice(device_id_));
    // todo 编译失败的时候，需要处理死锁问题
    compiled_ge_graph_id_.emplace_back(instance_id);
    GE_ASSERT_TRUE(gep->SetCompiled(instance_id, gep->GetGraph()));
    GE_ASSERT_SUCCESS(compile_context_.Load(instance_id, stream));
  } else {
    auto iter = geps_to_inner_ge_graph_id_.find(gep);
    if (iter == geps_to_inner_ge_graph_id_.end()) {
      instance_id = compile_context_.GenNewGraphId();
      GE_ASSERT_SUCCESS(compile_context_.Fork(gep->GetCompiledGraphId(), instance_id));
      GE_ASSERT_RT_OK(rtSetDevice(device_id_));
      GE_ASSERT_SUCCESS(compile_context_.Load(instance_id, stream));
      GE_ASSERT_TRUE(geps_to_inner_ge_graph_id_.emplace(gep, instance_id).second);
      gep->SetForked(instance_id);
    } else {
      instance_id = iter->second;
    }
  }
  return SUCCESS;
}
bool JitExecutor::IsUserGraphNeedRebuild() {
  return std::any_of(compiled_ge_graph_id_.cbegin(), compiled_ge_graph_id_.cend(), [this](uint32_t graph_id) {
    const auto is_graph_need_rebuild = compile_context_.IsGraphNeedRebuild(graph_id);
    GELOGI("Graph instance id %u need rebuild : %d", graph_id, is_graph_need_rebuild);
    return is_graph_need_rebuild;
  });
}
}  // namespace ge