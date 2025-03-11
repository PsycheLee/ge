/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "faker/kernel_run_context_facker.h"
#include "register/kernel_registry.h"
#include "register/ffts_node_calculater_registry.h"
#include "common/plugin/ge_util.h"
#include <kernel/memory/mem_block.h>
#include "engine/aicore/kernel/aicore_update_kernel.h"
#include "kernel/common_kernel_impl/sink_node_bin.h"
#include "stub/gert_runtime_stub.h"
#include "exe_graph/runtime/tensor.h"
#include "engine/ffts_plus/kernel/ffts_update_kernel.h"
#include "engine/aicore/kernel/rt_ffts_plus_launch_args.h"
#include "engine/ffts_plus/converter/ffts_plus_proto_transfer.h"
#include "engine/ffts_plus/converter/ffts_plus_common.h"
namespace gert {
namespace kernel {
}
using namespace kernel;

class FFTSUpdateKernelTestUT : public testing::Test {
 public:
  KernelRegistryImpl &registry = KernelRegistryImpl::GetInstance();
};

TEST_F(FFTSUpdateKernelTestUT, test_NodeMemParaAssign) {
  MemPrePara node_para{};
  auto guard_holder = ContinuousVector::Create<MemGuard*>(3);
  auto guard_holder_vector = reinterpret_cast<ContinuousVector *>(guard_holder.get());
  auto device_data = std::vector<int8_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  GertTensorData tensor_data = {(uint8_t *)device_data.data(), 0U, kTensorPlacementEnd, -1};
  auto run_context = BuildKernelRunContext(4, 2);
  run_context.value_holder[0].Set(&node_para, nullptr);
  run_context.value_holder[1].Set(nullptr, nullptr);
  run_context.value_holder[2].Set(&tensor_data, nullptr);
  run_context.value_holder[3].Set(&tensor_data, nullptr);
  run_context.value_holder[5].Set(guard_holder_vector, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("NodeMemParaAssign")->outputs_creator(nullptr, run_context),
  ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("NodeMemParaAssign")->run_func(run_context),
      ge::GRAPH_SUCCESS);

  rtStream_t stream = reinterpret_cast<void *>(0x12);
  auto run_context1 = BuildKernelRunContext(static_cast<size_t>(kernel::H2DInKey::RESERVED), 0);
  run_context1.value_holder[static_cast<size_t>(kernel::H2DInKey::STREAM_ID)].Set(reinterpret_cast<void *>(stream), nullptr);
  run_context1.value_holder[static_cast<size_t>(kernel::H2DInKey::DEV_ADDR)].Set(&tensor_data, nullptr);
  run_context1.value_holder[static_cast<size_t>(kernel::H2DInKey::HOST_ADDR)].Set(&tensor_data, nullptr);
  run_context1.value_holder[static_cast<size_t>(kernel::H2DInKey::MEM_GUARD)].Set(guard_holder_vector, nullptr);
  uint32_t launch_flag = 1;
  run_context1.value_holder[static_cast<size_t>(kernel::H2DInKey::LAUNCH_FLAG)].Set(reinterpret_cast<void *>(launch_flag), nullptr);
  // ASSERT_EQ(registry.FindKernelFuncs("FFTSTaskAndArgsCopy")->outputs_creator(nullptr, run_context1),
  // ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSTaskAndArgsCopy")->run_func(run_context1),
      ge::GRAPH_SUCCESS);
  launch_flag = 0;
  run_context1.value_holder[static_cast<size_t>(kernel::H2DInKey::LAUNCH_FLAG)].Set(reinterpret_cast<void *>(launch_flag), nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSTaskAndArgsCopy")->run_func(run_context1),
      ge::GRAPH_SUCCESS);

  auto run_context_trace = BuildKernelRunContext(0, 0);
  auto trace_res = registry.FindKernelFuncs("FFTSTaskAndArgsCopy")->trace_printer(run_context_trace);
  ASSERT_EQ(trace_res.size(), 0);
}

TEST_F(FFTSUpdateKernelTestUT, test_skip_context) {
  auto run_context = BuildKernelRunContext(0, 1);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSSkipCtxHolder")->outputs_creator(nullptr, run_context),
  ge::GRAPH_SUCCESS);
  auto context = run_context.GetContext<KernelContext>();
  auto skip_holder = context->GetOutputPointer<SkipCtxRecord>(0);
  ASSERT_NE(skip_holder, nullptr);

  auto run_context1 = BuildKernelRunContext(static_cast<size_t>(kernel::SkipCtxKey::RESERVED), 1);
  run_context1.value_holder[static_cast<size_t>(kernel::SkipCtxKey::SKIP_HOLDER)].Set(skip_holder, nullptr);

  size_t descBufLen = sizeof(rtFftsPlusComCtx_t) * static_cast<size_t>(6);
  size_t total_size = sizeof(TransTaskInfo) + descBufLen + sizeof(rtFftsPlusSqe_t) ;
  auto holder = ge::MakeUnique<uint8_t[]>(total_size);
  TransTaskInfo *task_info_ptr = reinterpret_cast<TransTaskInfo*>(holder.get());
  size_t buf_offset = sizeof(rtFftsPlusSqe_t);
  task_info_ptr->rt_task_info.descBufLen = descBufLen;
  auto *buff_ptr = &task_info_ptr->args[buf_offset];
  task_info_ptr->rt_task_info.descBuf = buff_ptr;
  auto *const ffts_plus_sqe = ge::PtrToPtr<uint8_t, rtFftsPlusSqe_t>(task_info_ptr->args);
  ffts_plus_sqe->totalContextNum = 6;
  task_info_ptr->rt_task_info.fftsPlusSqe = ffts_plus_sqe;

  run_context1.value_holder[static_cast<size_t>(kernel::SkipCtxKey::TASK_INFO)].Set(&task_info_ptr->rt_task_info, nullptr);
  rtFftsPlusComCtx_t *context_head = reinterpret_cast<rtFftsPlusComCtx_t*>(buff_ptr);
  auto ctx_tmp = context_head + 0;
  ctx_tmp->contextType = RT_CTX_TYPE_LABEL;
  ctx_tmp = context_head + 1;
  ctx_tmp->contextType = RT_CTX_TYPE_AT_START;
  ctx_tmp = context_head + 2;
  ctx_tmp->contextType = RT_CTX_TYPE_AICORE;
  ctx_tmp = context_head + 3;
  ctx_tmp->contextType = RT_CTX_TYPE_AIV;
  ctx_tmp = context_head + 4;
  ctx_tmp->contextType = RT_CTX_TYPE_AT_END;
  ctx_tmp = context_head + 5;
  ctx_tmp->contextType = RT_CTX_TYPE_LABEL;

  skip_holder->SetSkipCtx(2, static_cast<uint32_t>(RT_CTX_TYPE_AICORE));
  skip_holder->SetSkipCtx(3, static_cast<uint32_t>(RT_CTX_TYPE_AIV));

  uint32_t thread_dim = 2;
  run_context1.value_holder[static_cast<size_t>(kernel::SkipCtxKey::THREAD_DIM)].Set(reinterpret_cast<void *>(thread_dim), nullptr);

  auto node_ctx = ContinuousVector::Create<uint32_t>(2);
  auto node_ctx_vec = reinterpret_cast<ContinuousVector *>(node_ctx.get());
  node_ctx_vec->SetSize(1);
  auto node_ctx_ptr = reinterpret_cast<uint32_t *>(node_ctx_vec->MutableData());
  node_ctx_ptr[0] = 2;
  run_context1.value_holder[static_cast<size_t>(kernel::SkipCtxKey::CTX_IDS)].Set(node_ctx_vec, nullptr);

  ASSERT_EQ(registry.FindKernelFuncs("FFTSSetSkipCtx")->run_func(run_context1), ge::GRAPH_SUCCESS);
  auto context1 = run_context1.GetContext<KernelContext>();
  auto launch_flag = context1->GetOutputPointer<uint32_t>(0U);
  ASSERT_EQ(*launch_flag, 0);
  ctx_tmp = context_head + 2;
  ASSERT_EQ(ctx_tmp->contextType, RT_CTX_TYPE_LABEL);
  ctx_tmp->contextType = RT_CTX_TYPE_AICORE;
  ctx_tmp = context_head + 3;
  ASSERT_EQ(ctx_tmp->contextType, RT_CTX_TYPE_LABEL);
  ctx_tmp->contextType = RT_CTX_TYPE_AIV;
  skip_holder->ClearRecord();
  skip_holder->SetSkipCtx(3, static_cast<uint32_t>(RT_CTX_TYPE_AIV));
  run_context1.value_holder[static_cast<size_t>(kernel::SkipCtxKey::CTX_IDS)].Set(node_ctx_vec, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSSetSkipCtx")->run_func(run_context1), ge::GRAPH_SUCCESS);
  launch_flag = context1->GetOutputPointer<uint32_t>(0U);
  ASSERT_EQ(*launch_flag, 1);
  ctx_tmp = context_head + 3;
  ASSERT_EQ(ctx_tmp->contextType, RT_CTX_TYPE_LABEL);

  auto run_context2 = BuildKernelRunContext(2, 0);
  run_context2.value_holder[0].Set(skip_holder, nullptr);
  run_context2.value_holder[1].Set(&task_info_ptr->rt_task_info, nullptr);
  ASSERT_EQ(registry.FindKernelFuncs("FFTSRollbackSkipCtx")->run_func(run_context2), ge::GRAPH_SUCCESS);
  ctx_tmp = context_head + 3;
  ASSERT_EQ(ctx_tmp->contextType, RT_CTX_TYPE_AIV);

  skip_holder->ClearRecord();
  ASSERT_EQ(registry.FindKernelFuncs("FFTSSetSkipCtx")->run_func(run_context1), ge::GRAPH_SUCCESS);
  launch_flag = context1->GetOutputPointer<uint32_t>(0U);
  ASSERT_EQ(*launch_flag, 1);
}

TEST_F(FFTSUpdateKernelTestUT, test_ExecuteOpFunc) {
  auto run_context = BuildKernelRunContext(0, 1);
  ASSERT_EQ(registry.FindKernelFuncs("ExecuteOpFunc")->outputs_creator(nullptr, run_context),
  ge::GRAPH_SUCCESS);
}
}  // namespace gert
