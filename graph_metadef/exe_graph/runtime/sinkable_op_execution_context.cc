/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/runtime/sinkable_op_execution_context.h"
#include "exe_graph/runtime/gert_mem_allocator.h"
#include "common/checker.h"
#include "graph/ge_context.h"

namespace gert {
namespace {
} // namespace

rtStream SinkableOpExecutionContext::GetStream() const {
  auto start_index = GetComputeNodeInputNum() + GetComputeNodeOutputNum();
  const auto av = GetInput(start_index + static_cast<int64_t>(AdditionalInputIndex::kStream));
  GE_ASSERT_NOTNULL(av);
  return av->GetValue<rtStream>();
}

void *SinkableOpExecutionContext::MallocWorkSpace(size_t size) {
  auto additional_input_index = GetComputeNodeInputNum() + GetComputeNodeOutputNum();
  auto allocator = GetInputValue<ge::VirtualMemoryBlockManager *>(additional_input_index +
                                                       static_cast<int64_t>(AdditionalInputIndex::kDeviceAllocator));
  GE_ASSERT_NOTNULL(allocator);
  auto memory_vec =
      GetOutputPointer<std::vector<void *>>(static_cast<size_t>(AdditionalOutputIndex::kWorkSpace));
  GE_ASSERT_NOTNULL(memory_vec);
  auto op_kernel_args =
      GetOutputPointer<ge::SinkableOpKernelArgs>(static_cast<size_t>(AdditionalOutputIndex::KKernelArgs));
  GE_ASSERT_NOTNULL(op_kernel_args);

  auto p = allocator->Malloc("custom op malloc", size);
  GE_ASSERT_NOTNULL(p);
  if (op_kernel_args->workspace_addr == nullptr) {
    op_kernel_args->workspace_addr = p;
  }
  (void)memory_vec->emplace_back(p);
  return p;
}

ge::graphStatus SinkableOpExecutionContext::SpecifyIoOffset(SinkableOpIo type, size_t offset[], size_t offset_num) {
  auto op_kernel_args =
      GetOutputPointer<ge::SinkableOpKernelArgs>(static_cast<size_t>(AdditionalOutputIndex::KKernelArgs));
  GE_ASSERT_NOTNULL(op_kernel_args);
  GE_ASSERT_SUCCESS(op_kernel_args->SpecifyIoOffset(type, offset, offset_num));
  GELOGI("HostArgsToDevice %p, io_addrs size is %zu", op_kernel_args, op_kernel_args->io_addrs.size());
  return ge::GRAPH_SUCCESS;
}

void *SinkableOpExecutionContext::HostArgsToDevice(const void* host_args, size_t arg_size) {
  auto op_kernel_args =
      GetOutputPointer<ge::SinkableOpKernelArgs>(static_cast<size_t>(AdditionalOutputIndex::KKernelArgs));
  GE_ASSERT_NOTNULL(op_kernel_args);
  auto additional_input_index = GetComputeNodeInputNum() + GetComputeNodeOutputNum();
  auto allocator = GetInputValue<ge::VirtualMemoryBlockManager *>(additional_input_index +
                                                                  static_cast<int64_t>(AdditionalInputIndex::kDeviceAllocator));
  GE_ASSERT_NOTNULL(allocator);
  size_t cnt = (arg_size + 7) / 8;  // 向上取整
  op_kernel_args->io_addrs.resize(cnt);
  GE_ASSERT_EOK(memcpy_s(op_kernel_args->io_addrs.data(), op_kernel_args->io_addrs.size() * sizeof(uint64_t), host_args, arg_size));
  GELOGI("HostArgsToDevice %p host_args %p ,size %zu, io_addrs size is %zu", op_kernel_args, host_args, arg_size, op_kernel_args->io_addrs.size());
  return op_kernel_args->HostArgsToDevice(allocator, host_args, arg_size);
}

ge::graphStatus SinkableOpExecutionContext::SetBlockDim(uint32_t block_dim) {
  auto op_kernel_args =
      GetOutputPointer<ge::SinkableOpKernelArgs>(static_cast<size_t>(AdditionalOutputIndex::KKernelArgs));
  GE_ASSERT_NOTNULL(op_kernel_args);
  op_kernel_args->block_dim = block_dim;
  return ge::GRAPH_SUCCESS;
}

uint32_t SinkableOpExecutionContext::GetBlockDim() const {
  auto op_kernel_args =
      GetOutputPointer<ge::SinkableOpKernelArgs>(static_cast<size_t>(AdditionalOutputIndex::KKernelArgs));
  GE_ASSERT_NOTNULL(op_kernel_args);
  return op_kernel_args->block_dim;
}

ge::graphStatus SinkableOpExecutionContext::SetCustomKernelName(std::string custom_kernel_name) {
  auto op_kernel_args =
      GetOutputPointer<ge::SinkableOpKernelArgs>(static_cast<size_t>(AdditionalOutputIndex::KKernelArgs));
  GE_ASSERT_NOTNULL(op_kernel_args);
  op_kernel_args->custom_kernel_name = custom_kernel_name;
  return ge::GRAPH_SUCCESS;
}

std::string SinkableOpExecutionContext::GetCustomKernelName() {
  auto op_kernel_args =
      GetOutputPointer<ge::SinkableOpKernelArgs>(static_cast<size_t>(AdditionalOutputIndex::KKernelArgs));
  GE_ASSERT_NOTNULL(op_kernel_args);
  return op_kernel_args->custom_kernel_name;
}

ge::graphStatus SinkableOpExecutionContext::SetStubFuncName(std::string stub_func_name) {
  auto op_kernel_args =
      GetOutputPointer<ge::SinkableOpKernelArgs>(static_cast<size_t>(AdditionalOutputIndex::KKernelArgs));
  GE_ASSERT_NOTNULL(op_kernel_args);
  op_kernel_args->stub_func_name = stub_func_name;
  return ge::GRAPH_SUCCESS;
}

std::string SinkableOpExecutionContext::GetStubFuncName() {
  auto op_kernel_args =
      GetOutputPointer<ge::SinkableOpKernelArgs>(static_cast<size_t>(AdditionalOutputIndex::KKernelArgs));
  GE_ASSERT_NOTNULL(op_kernel_args);
  return op_kernel_args->stub_func_name;
}

ge::graphStatus SinkableOpExecutionContext::SetKernelBin(std::shared_ptr<const void> data, uint32_t size) {
  GE_ASSERT_NOTNULL(data);
  GE_ASSERT_TRUE(size > 0U, "kernel bin size must be > 0");
  auto op_kernel_args =
      GetOutputPointer<ge::SinkableOpKernelArgs>(static_cast<size_t>(AdditionalOutputIndex::KKernelArgs));
  GE_ASSERT_NOTNULL(op_kernel_args);
  op_kernel_args->kernel_bin_addr = std::shared_ptr<const uint8_t[]>(data, static_cast<const uint8_t*>(data.get()));
  op_kernel_args->kernel_bin_size = size;
  return ge::GRAPH_SUCCESS;
}

const uint8_t *SinkableOpExecutionContext::GetKernelBinAddr() const {
  auto op_kernel_args =
      GetOutputPointer<ge::SinkableOpKernelArgs>(static_cast<size_t>(AdditionalOutputIndex::KKernelArgs));
  GE_ASSERT_NOTNULL(op_kernel_args);
  return op_kernel_args->kernel_bin_addr.get();
}

uint32_t SinkableOpExecutionContext::GetKernelBinSize() const {
  auto op_kernel_args =
      GetOutputPointer<ge::SinkableOpKernelArgs>(static_cast<size_t>(AdditionalOutputIndex::KKernelArgs));
  GE_ASSERT_NOTNULL(op_kernel_args);
  return op_kernel_args->kernel_bin_size;
}

std::vector<uint64_t> SinkableOpExecutionContext::GetIoAddrs() const {
  auto op_kernel_args =
      GetOutputPointer<ge::SinkableOpKernelArgs>(static_cast<size_t>(AdditionalOutputIndex::KKernelArgs));
  GE_ASSERT_NOTNULL(op_kernel_args);
  return op_kernel_args->io_addrs;
}
}  // namespace gert