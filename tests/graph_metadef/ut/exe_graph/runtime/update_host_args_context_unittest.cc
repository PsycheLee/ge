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
#include "exe_graph/runtime/storage_shape.h"

namespace gert {
namespace {

class MockGertMemBlock : public GertMemBlock {
 public:
  explicit MockGertMemBlock(void* addr) : addr_(addr) {}
  void Free(int64_t stream_id) override {}
  void* GetAddr() override { return addr_; }
 private:
  void* addr_;
};

class UtestUpdateHostArgsContext : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

TEST_F(UtestUpdateHostArgsContext, GetInputTensorAddr_Success) {
  gert::Tensor in_tensor = {{{8, 3, 224, 224}, {8, 1, 224, 224, 16}},
                             {ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, {}},
                             kOnDeviceHbm,
                             ge::DT_FLOAT16,
                             reinterpret_cast<void*>(0x12345678ULL)};
  
  auto context_holder = KernelRunContextFaker()
                             .KernelIONum(1, 1)
                             .NodeIoNum(1, 1)
                             .IrInputNum(1)
                             .IrOutputNum(1)
                             .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
                             .Inputs({reinterpret_cast<void*>(&in_tensor)})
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
  gert::Tensor in_tensor = {{{8, 3, 224, 224}, {8, 1, 224, 224, 16}},
                             {ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, {}},
                             kOnDeviceHbm,
                             ge::DT_FLOAT16,
                             reinterpret_cast<void*>(0x12345678ULL)};
  gert::Tensor out_tensor = {{{8, 3, 224, 224}, {8, 1, 224, 224, 16}},
                              {ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ, {}},
                              kOnDeviceHbm,
                              ge::DT_FLOAT16,
                              reinterpret_cast<void*>(0x87654321ULL)};
  
  auto context_holder = KernelRunContextFaker()
                             .KernelIONum(1, 1)
                             .NodeIoNum(1, 1)
                             .IrInputNum(1)
                             .IrOutputNum(1)
                             .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
                             .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ)
                             .Inputs({reinterpret_cast<void*>(&in_tensor)})
                             .Outputs({reinterpret_cast<void*>(&out_tensor)})
                             .Build();
  
  auto* ctx = context_holder.GetContext<UpdateHostArgsContext>();
  ASSERT_NE(ctx, nullptr);
  
  uintptr_t addr = ctx->GetOutputTensorAddr(0);
  EXPECT_EQ(addr, 0x87654321ULL);
  
  addr = ctx->GetOutputTensorAddr(100);
  EXPECT_EQ(addr, 0ULL);
}

TEST_F(UtestUpdateHostArgsContext, GetWorkspaceAddr_Success) {
  auto context_holder = KernelRunContextFaker()
                             .KernelIONum(0, 1)
                             .NodeIoNum(0, 1)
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
  gert::Tensor in_tensor = {{{8, 3, 224, 224}, {8, 1, 224, 224, 16}},
                             {ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, {}},
                             kOnDeviceHbm,
                             ge::DT_FLOAT16,
                             reinterpret_cast<void*>(0x12345678ULL)};
  auto host_args_buffer = reinterpret_cast<void*>(0xBBBB0000ULL);
  auto args_size = 2048ULL;
  auto device_args = reinterpret_cast<void*>(0xCCCC0000ULL);
  
  auto context_holder = KernelRunContextFaker()
                             .KernelIONum(8, 1)
                             .NodeIoNum(1, 1)
                             .IrInputNum(1)
                             .IrOutputNum(1)
                             .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
                             .Inputs({reinterpret_cast<void*>(&in_tensor),
                                      reinterpret_cast<void*>(0x11111111ULL),  // allocator
                                      reinterpret_cast<void*>(0x22222222ULL),  // stream
                                      reinterpret_cast<void*>(0x33333333ULL),  // self_ptr
                                      reinterpret_cast<void*>(0x44444444ULL),  // launch_func
                                      host_args_buffer,
                                      reinterpret_cast<void*>(args_size),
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
                             .KernelIONum(0, 0)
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
  gert::Tensor in_tensor = {{{8, 3, 224, 224}, {8, 1, 224, 224, 16}},
                             {ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0, {}},
                             kOnDeviceHbm,
                             ge::DT_FLOAT16,
                             reinterpret_cast<void*>(0x12345678ULL)};
  auto host_args_buffer = reinterpret_cast<void*>(0xBBBB0000ULL);
  auto args_size = 4096ULL;
  auto device_args = reinterpret_cast<void*>(0xCCCC0000ULL);
  
  auto context_holder = KernelRunContextFaker()
                             .KernelIONum(8, 1)
                             .NodeIoNum(1, 1)
                             .IrInputNum(1)
                             .IrOutputNum(1)
                             .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NC1HWC0)
                             .Inputs({reinterpret_cast<void*>(&in_tensor),
                                      reinterpret_cast<void*>(0x11111111ULL),
                                      reinterpret_cast<void*>(0x22222222ULL),
                                      reinterpret_cast<void*>(0x33333333ULL),
                                      reinterpret_cast<void*>(0x44444444ULL),
                                      host_args_buffer,
                                      reinterpret_cast<void*>(args_size),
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
                             .KernelIONum(0, 0)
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