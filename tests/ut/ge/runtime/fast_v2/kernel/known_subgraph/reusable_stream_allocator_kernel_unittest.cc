/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>

#include "depends/runtime/src/runtime_stub.h"
#include "faker/kernel_run_context_facker.h"
#include "macro_utils/dt_public_scope.h"
#include "graph/load/model_manager/reusable_stream_allocator.h"
#include "register/kernel_registry.h"

using namespace ge;
namespace gert {
namespace {
KernelRegistry &registry = KernelRegistry::GetInstance();
}
class ReusableStreamAllocatorKernelUt : public testing::Test {};

TEST_F(ReusableStreamAllocatorKernelUt, exec_reusable_stream_allocator_kernel_succ) {
  auto context_holder = KernelRunContextFaker().KernelIONum(0, 1).Inputs({}).Build();
  auto run_context = context_holder.GetContext<KernelContext>();
  ASSERT_EQ(registry.FindKernelFuncs("ReusableStreamAllocator")->run_func(run_context), ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("ReusableStreamAllocator")->outputs_creator(nullptr, run_context),
            ge::GRAPH_SUCCESS);
  auto allocator = run_context->GetOutputPointer<ReusableStreamAllocator>(0);
  ASSERT_NE(allocator, nullptr);
  ASSERT_EQ(allocator->is_support_reuse_stream_, false);
  ASSERT_EQ(allocator->max_task_num_, 1024);
}

TEST_F(ReusableStreamAllocatorKernelUt, stream_allocator_support_reuse_stream) {
  g_runtime_stub_mock = "rtSupportModelStreamReuse";
  auto context_holder = KernelRunContextFaker().KernelIONum(0, 1).Inputs({}).Build();
  auto run_context = context_holder.GetContext<KernelContext>();
  ASSERT_EQ(registry.FindKernelFuncs("ReusableStreamAllocator")->run_func(run_context), ge::GRAPH_SUCCESS);
  ASSERT_EQ(registry.FindKernelFuncs("ReusableStreamAllocator")->outputs_creator(nullptr, run_context),
            ge::GRAPH_SUCCESS);
  auto allocator = run_context->GetOutputPointer<ReusableStreamAllocator>(0);
  ASSERT_NE(allocator, nullptr);
  ASSERT_EQ(allocator->is_support_reuse_stream_, true);
  ASSERT_EQ(allocator->max_task_num_, 1024);
  g_runtime_stub_mock = "";
}
}  // namespace gert