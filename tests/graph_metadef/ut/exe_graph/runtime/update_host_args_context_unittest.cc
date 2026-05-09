/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "exe_graph/runtime/update_host_args_context.h"
#include "exe_graph/runtime/eager_op_execution_context.h"
#include "faker/kernel_run_context_faker.h"
#include "exe_graph/runtime/gert_mem_block.h"
#include "exe_graph/runtime/tensor.h"

namespace gert {
namespace {

class UtestUpdateHostArgsContext : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

TEST_F(UtestUpdateHostArgsContext, GetInputTensorAddr_Success) {
  auto tensor_addr = reinterpret_cast<void*>(0x12345678ULL);
  auto context_holder = KernelRunContextFaker()
                            .NodeIoNum(1, 1)
                            .IrInputNum(1)
                            .IrOutputNum(1)
                            .Inputs({tensor_addr})
                            .Outputs({reinterpret_cast<void*>(0x87654321ULL)})
                            .Build();
  
  auto* ctx = context_holder.GetContext<UpdateHostArgsContext>();
  ASSERT_NE(ctx, nullptr);
  
  uintptr_t addr = ctx->GetInputTensorAddr(0);
  EXPECT_EQ(addr, 0x12345678ULL);
  
  addr = ctx->GetInputTensorAddr(100);
  EXPECT_EQ(addr, 0ULL);
}

TEST_F(UtestUpdateHostArgsContext, GetOutputTensorAddr_Success) {
  auto tensor_addr = reinterpret_cast<void*>(0x87654321ULL);
  auto context_holder = KernelRunContextFaker()
                            .NodeIoNum(1, 1)
                            .IrInputNum(1)
                            .IrOutputNum(1)
                            .Inputs({reinterpret_cast<void*>(0x12345678ULL)})
                            .Outputs({tensor_addr})
                            .Build();
  
  auto* ctx = context_holder.GetContext<UpdateHostArgsContext>();
  ASSERT_NE(ctx, nullptr);
  
  uintptr_t addr = ctx->GetOutputTensorAddr(0);
  EXPECT_EQ(addr, 0x87654321ULL);
  
  addr = ctx->GetOutputTensorAddr(100);
  EXPECT_EQ(addr, 0ULL);
}

TEST_F(UtestUpdateHostArgsContext, GetWorkspaceAddr_Success) {
  std::vector<GertMemBlock*> ws_vec;
  auto ws_block = new GertMemBlock();
  ws_block->SetAddr(reinterpret_cast<void*>(0xAAAA0000ULL));
  ws_vec.push_back(ws_block);
  
  auto context_holder = KernelRunContextFaker()
                            .NodeIoNum(1, 1)
                            .IrInputNum(1)
                            .IrOutputNum(1)
                            .Inputs({reinterpret_cast<void*>(0x12345678ULL)})
                            .Outputs({reinterpret_cast<void*>(0x87654321ULL), &ws_vec})
                            .Build();
  
  auto* ctx = context_holder.GetContext<UpdateHostArgsContext>();
  ASSERT_NE(ctx, nullptr);
  
  uintptr_t addr = ctx->GetWorkspaceAddr();
  EXPECT_EQ(addr, 0xAAAA0000ULL);
  
  delete ws_block;
}

TEST_F(UtestUpdateHostArgsContext, GetWorkspaceAddr_EmptyVector) {
  std::vector<GertMemBlock*> ws_vec;
  
  auto context_holder = KernelRunContextFaker()
                            .NodeIoNum(1, 1)
                            .IrInputNum(1)
                            .IrOutputNum(1)
                            .Inputs({reinterpret_cast<void*>(0x12345678ULL)})
                            .Outputs({reinterpret_cast<void*>(0x87654321ULL), &ws_vec})
                            .Build();
  
  auto* ctx = context_holder.GetContext<UpdateHostArgsContext>();
  ASSERT_NE(ctx, nullptr);
  
  uintptr_t addr = ctx->GetWorkspaceAddr();
  EXPECT_EQ(addr, 0ULL);
}

TEST_F(UtestUpdateHostArgsContext, GetHostArgsBuffer_Success) {
  auto host_args_buffer = reinterpret_cast<void*>(0xBBBB0000ULL);
  auto args_size = reinterpret_cast<void*>(1024ULL);
  auto device_args = reinterpret_cast<void*>(0xCCCC0000ULL);
  
  auto context_holder = KernelRunContextFaker()
                            .NodeIoNum(1, 1)
                            .IrInputNum(1)
                            .IrOutputNum(1)
                            .Inputs({reinterpret_cast<void*>(0x12345678ULL),
                                     reinterpret_cast<void*>(0x11111111ULL),  // allocator
                                     reinterpret_cast<void*>(0x22222222ULL),  // stream
                                     reinterpret_cast<void*>(0x33333333ULL),  // self_ptr
                                     reinterpret_cast<void*>(0x44444444ULL),  // launch_func
                                     host_args_buffer,
                                     args_size,
                                     device_args})
                            .Outputs({reinterpret_cast<void*>(0x87654321ULL)})
                            .Build();
  
  auto* ctx = context_holder.GetContext<UpdateHostArgsContext>();
  ASSERT_NE(ctx, nullptr);
  
  void* buffer = ctx->GetHostArgsBuffer();
  EXPECT_EQ(buffer, host_args_buffer);
}

TEST_F(UtestUpdateHostArgsContext, GetHostArgsBuffer_AdditionalInputStartNegative) {
  auto context_holder = KernelRunContextFaker()
                            .NodeIoNum(0, 0)
                            .IrInputNum(0)
                            .IrOutputNum(0)
                            .Inputs({})
                            .Outputs({})
                            .Build();
  
  auto* ctx = context_holder.GetContext<UpdateHostArgsContext>();
  ASSERT_NE(ctx, nullptr);
  
  void* buffer = ctx->GetHostArgsBuffer();
  EXPECT_EQ(buffer, nullptr);
}

TEST_F(UtestUpdateHostArgsContext, GetHostArgsSize_Success) {
  auto host_args_buffer = reinterpret_cast<void*>(0xBBBB0000ULL);
  auto args_size_ptr = reinterpret_cast<void*>(2048ULL);
  auto device_args = reinterpret_cast<void*>(0xCCCC0000ULL);
  
  auto context_holder = KernelRunContextFaker()
                            .NodeIoNum(1, 1)
                            .IrInputNum(1)
                            .IrOutputNum(1)
                            .Inputs({reinterpret_cast<void*>(0x12345678ULL),
                                     reinterpret_cast<void*>(0x11111111ULL),
                                     reinterpret_cast<void*>(0x22222222ULL),
                                     reinterpret_cast<void*>(0x33333333ULL),
                                     reinterpret_cast<void*>(0x44444444ULL),
                                     host_args_buffer,
                                     args_size_ptr,
                                     device_args})
                            .Outputs({reinterpret_cast<void*>(0x87654321ULL)})
                            .Build();
  
  auto* ctx = context_holder.GetContext<UpdateHostArgsContext>();
  ASSERT_NE(ctx, nullptr);
  
  size_t size = ctx->GetHostArgsSize();
  EXPECT_EQ(size, 2048ULL);
}

TEST_F(UtestUpdateHostArgsContext, GetHostArgsSize_AdditionalInputStartNegative) {
  auto context_holder = KernelRunContextFaker()
                            .NodeIoNum(0, 0)
                            .IrInputNum(0)
                            .IrOutputNum(0)
                            .Inputs({})
                            .Outputs({})
                            .Build();
  
  auto* ctx = context_holder.GetContext<UpdateHostArgsContext>();
  ASSERT_NE(ctx, nullptr);
  
  size_t size = ctx->GetHostArgsSize();
  EXPECT_EQ(size, 0ULL);
}

TEST_F(UtestUpdateHostArgsContext, GetDeviceArgs_Success) {
  auto host_args_buffer = reinterpret_cast<void*>(0xBBBB0000ULL);
  auto args_size_ptr = reinterpret_cast<void*>(4096ULL);
  auto device_args = reinterpret_cast<void*>(0xCCCC0000ULL);
  
  auto context_holder = KernelRunContextFaker()
                            .NodeIoNum(1, 1)
                            .IrInputNum(1)
                            .IrOutputNum(1)
                            .Inputs({reinterpret_cast<void*>(0x12345678ULL),
                                     reinterpret_cast<void*>(0x11111111ULL),
                                     reinterpret_cast<void*>(0x22222222ULL),
                                     reinterpret_cast<void*>(0x33333333ULL),
                                     reinterpret_cast<void*>(0x44444444ULL),
                                     host_args_buffer,
                                     args_size_ptr,
                                     device_args})
                            .Outputs({reinterpret_cast<void*>(0x87654321ULL)})
                            .Build();
  
  auto* ctx = context_holder.GetContext<UpdateHostArgsContext>();
  ASSERT_NE(ctx, nullptr);
  
  void* dev_ptr = ctx->GetDeviceArgs();
  EXPECT_EQ(dev_ptr, device_args);
}

TEST_F(UtestUpdateHostArgsContext, GetDeviceArgs_AdditionalInputStartNegative) {
  auto context_holder = KernelRunContextFaker()
                            .NodeIoNum(0, 0)
                            .IrInputNum(0)
                            .IrOutputNum(0)
                            .Inputs({})
                            .Outputs({})
                            .Build();
  
  auto* ctx = context_holder.GetContext<UpdateHostArgsContext>();
  ASSERT_NE(ctx, nullptr);
  
  void* dev_ptr = ctx->GetDeviceArgs();
  EXPECT_EQ(dev_ptr, nullptr);
}

TEST_F(UtestUpdateHostArgsContext, PODConstraintCheck) {
  EXPECT_EQ(sizeof(UpdateHostArgsContext), sizeof(EagerOpExecutionContext));
  EXPECT_TRUE(std::is_standard_layout<UpdateHostArgsContext>::value);
}

}  // namespace
}  // namespace gert