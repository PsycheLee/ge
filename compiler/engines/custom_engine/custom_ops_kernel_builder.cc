/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "engines/custom_engine/custom_ops_kernel_builder.h"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>
#include "framework/common/ge_inner_error_codes.h"
#include "framework/common/debug/ge_log.h"
#include "register/ops_kernel_builder_registry.h"
#include "common/ge_common/ge_types.h"
#include "common/checker.h"
#include "graph/utils/args_format_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/type_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/op_kernel_bin.h"
#include "graph/buffer.h"
#include "graph/debug/ge_attr_define.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "runtime/rt_model.h"
#include "graph/custom_op_factory.h"
#include "graph/custom_op.h"
#include "graph/ge_context.h"
#include "graph/debug/ge_util.h"
#include "exe_graph/lowering/kernel_run_context_builder.h"

#include <acl_rt.h>

namespace {
class CompileTimeMemoryBlockManager final : public ge::VirtualMemoryBlockManager {
 public:
  ~CompileTimeMemoryBlockManager() override {
    Release();
  }

  void *Malloc(const std::string &, const size_t size) override {
    // 适配点
    const auto alloc_size = (size == 0U) ? 1U : size;
    void *ptr = std::malloc(alloc_size);
    GE_ASSERT_NOTNULL(ptr);
    (void)blocks_.emplace_back(ptr);
    GELOGI("malloc memory with CompileTimeMemoryBlockManager, addr: %p", ptr);
    return ptr;
  }

  void CopyH2d(void *dev_addr, size_t dev_size, const void *host_addr, size_t host_size) override {
    if ((dev_addr == nullptr) || (host_addr == nullptr) || (host_size > dev_size)) {
      return;
    }
    (void)std::memcpy(dev_addr, host_addr, host_size);
  }

  void Release() override {
    for (auto ptr : blocks_) {
      std::free(ptr);
    }
    blocks_.clear();
  }

 private:
  std::vector<void *> blocks_;
};
}  // namespace

namespace {
bool IsInputDescValid(const ge::GeTensorDesc &input_desc, size_t &invalid_index_num) {
  if (input_desc.IsValid() != ge::GRAPH_SUCCESS) {
    if (invalid_index_num < std::numeric_limits<size_t>::max()) {
      invalid_index_num++;
    }
    return false;
  }
  return true;
}

void GetStorageShape(const ge::GeTensorDesc &input_desc, gert::StorageShape &storage_shape) {
  const auto &dims = input_desc.GetShape().GetDims();
  GELOGI("********************** shape is %s", input_desc.GetShape().ToString().c_str());
  for (const auto &dim : dims) {
    (void)storage_shape.MutableOriginShape().AppendDim(dim);
    (void)storage_shape.MutableStorageShape().AppendDim(dim);
  }
}

std::vector<void *> GetHoldersRawPtr(const std::vector<std::unique_ptr<uint8_t[]>> &holders) {
  std::vector<void *> holder_raw_ptr;
  holder_raw_ptr.reserve(holders.size());
  for (const auto &holder : holders) {
    (void)holder_raw_ptr.emplace_back(holder.get());
  }
  return holder_raw_ptr;
}
}


namespace ge {
namespace {
  // A5上没有sqe的限制，此处后续要打开限制
  constexpr uint32_t kMaxCustomOpSqeNum = 5;
}
namespace custom {
REGISTER_OPS_KERNEL_BUILDER(kCustomOpKernelLibName, CustomOpsKernelBuilder);

CustomOpsKernelBuilder::~CustomOpsKernelBuilder() {
  GELOGI("CustomOpsKernelBuilder destroyed");
}

Status CustomOpsKernelBuilder::Initialize(const std::map<std::string, std::string> &options) {
  (void)options;
  return SUCCESS;
}

Status CustomOpsKernelBuilder::Finalize() {
  return SUCCESS;
}

Status CustomOpsKernelBuilder::CalcOpRunningParam(Node &node) {
  auto op_desc = node.GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  for (size_t i = 0; i < op_desc->GetOutputsSize(); i++) {
    if (op_desc->GetOutputDesc(i).GetShape().IsUnknownShape()) {
      GELOGI("Node[%s] output[%zu] is unknown shape.", op_desc->GetName().c_str(), i);
      continue;
    }
    int64_t tensor_size = 0;
    GE_ASSERT_SUCCESS(TensorUtils::GetTensorMemorySizeInBytes(*op_desc->MutableOutputDesc(i), tensor_size));
    TensorUtils::SetSize(*op_desc->MutableOutputDesc(i), tensor_size);
    GELOGI("************* thj set %s output %zu, size %ld", op_desc->GetNamePtr(), i, tensor_size);
  }
  return SUCCESS;
}

Status CustomOpsKernelBuilder::ConstructSinkableKernelContextInputs(const ge::OpDescPtr &op_desc,
                                    std::vector<std::unique_ptr<uint8_t[]>> &inputs) {
  size_t invalid_index_num = 0UL;
  for (size_t i = 0UL; i < op_desc->GetAllInputsSize(); i++) {
    if (!IsInputDescValid(op_desc->GetInputDesc(static_cast<uint32_t>(i)), invalid_index_num)) {
      GELOGD("input desc is not valid, skip add input[%zu] into context inputs.", i);
      continue;
    }
    gert::StorageShape storage_shape;
    auto input_desc = op_desc->MutableInputDesc(i);
    GE_ASSERT_NOTNULL(input_desc);
    GetStorageShape(*input_desc, storage_shape);
    // init tensor address, if can not get const tensor input, set it to nullptr
    const size_t instance_index = i - invalid_index_num;
    GE_ASSERT_TRUE((input_data_addrs_.size() > instance_index),
                   "instance_index %zu is invalid, %zu - %zu, total input size %zu",
                   instance_index, i, invalid_index_num, input_data_addrs_.size() );
    gert::TensorAddress address = ValueToPtr(input_data_addrs_[instance_index]);
    std::unique_ptr<uint8_t[]> tensor_holder = ge::ComGraphMakeUnique<uint8_t[]>(sizeof(gert::Tensor));
    GE_ASSERT_NOTNULL(tensor_holder, "Create context holder inputs failed.");
    new (tensor_holder.get())
        gert::Tensor(storage_shape, {input_desc->GetOriginFormat(), input_desc->GetFormat(), {}},
                     gert::kOnDeviceHbm, input_desc->GetDataType(), address);
    (void)inputs.emplace_back(std::move(tensor_holder));
  }
  for (size_t i = 0UL; i < op_desc->GetOutputsSize(); i++) {
    gert::StorageShape storage_shape;
    auto output_desc = op_desc->MutableOutputDesc(i);
    GE_ASSERT_NOTNULL(output_desc);
    GetStorageShape(*output_desc, storage_shape);
    GE_ASSERT_TRUE((output_data_addrs_.size() > i),
                   "output index %zu is invalid, total output size %zu", i, output_data_addrs_.size() );
    gert::TensorAddress address = ValueToPtr(output_data_addrs_[i]);
    std::unique_ptr<uint8_t[]> tensor_holder = ge::ComGraphMakeUnique<uint8_t[]>(sizeof(gert::Tensor));
    GE_ASSERT_NOTNULL(tensor_holder, "Create context holder inputs failed.");
    new (tensor_holder.get())
        gert::Tensor(storage_shape, {output_desc->GetOriginFormat(), output_desc->GetFormat(), {}},
                     gert::kOnDeviceHbm, output_desc->GetDataType(), address);
    (void)inputs.emplace_back(std::move(tensor_holder));
  }
  return SUCCESS;
}

Status CustomOpsKernelBuilder::GenerateTask(const Node &node,
    RunContext &context, std::vector<domi::TaskDef> &tasks) {
  auto op_desc = node.GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  op_desc_ = op_desc;

  input_data_addrs_.clear();
  output_data_addrs_.clear();

  const std::vector<int64_t> input_offsets = op_desc->GetInputOffset();
  input_data_addrs_.reserve(input_offsets.size());
  for (const auto offset : input_offsets) {
    if (offset >= 0) {
      input_data_addrs_.push_back(PtrToValue(context.dataMemBase + offset));
    } else {
      input_data_addrs_.push_back(0U);
    }
  }

  const std::vector<int64_t> output_offsets = op_desc->GetOutputOffset();
  output_data_addrs_.reserve(output_offsets.size());
  for (const auto offset : output_offsets) {
    if (offset >= 0) {
      output_data_addrs_.push_back(PtrToValue(context.dataMemBase + offset));
    } else {
      output_data_addrs_.push_back(0U);
    }
  }

  domi::TaskDef task_def = {};
  task_def.set_stream_id(op_desc->GetStreamId());
  task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_CUSTOM_KERNEL));
  task_def.set_sqe_num(kMaxCustomOpSqeNum);
  domi::KernelDef *kernel_def = task_def.mutable_kernel();
  GE_ASSERT_NOTNULL(kernel_def);
  kernel_def->mutable_context()->set_op_index(op_desc->GetId());

  auto custom_op_ptr = ge::CustomOpFactory::CreateCustomOp(op_desc->GetType().c_str());
  GE_ASSERT_NOTNULL(custom_op_ptr);

  CompileTimeMemoryBlockManager compile_time_allocator;
  void *compile_time_stream = nullptr;

  std::vector<std::unique_ptr<uint8_t[]>> inputs_holder;
  GE_ASSERT_SUCCESS(ConstructSinkableKernelContextInputs(op_desc_, inputs_holder));

  std::vector<void *> ws_vec;
  SinkableOpKernelArgs sinkable_kernel_args;
  sinkable_kernel_args.len = 1024;

  sinkable_context_holder_ = gert::KernelRunContextBuilder()
      .Inputs(GetHoldersRawPtr(inputs_holder))
      .Inputs({&compile_time_allocator, compile_time_stream})
      .Outputs({&ws_vec, &sinkable_kernel_args})
      .Build(op_desc_);

  auto sinkable_context = reinterpret_cast<gert::SinkableOpExecutionContext *>(sinkable_context_holder_.context_);
  GE_ASSERT_NOTNULL(sinkable_context);
  const auto ret = custom_op_ptr->PrepareExecute(sinkable_context);
  if (ret != SUCCESS) {
    GELOGE(FAILED,
           "PrepareExecute failed, node %s, type %s, ret %u, input_size %zu, output_size %zu",
           op_desc->GetNamePtr(), op_desc->GetType().c_str(), ret, op_desc->GetInputsSize(), op_desc->GetOutputsSize());
    return FAILED;
  }

  const auto *kernel_bin_addr = sinkable_context->GetKernelBinAddr();
  const auto kernel_bin_size = sinkable_context->GetKernelBinSize();
  auto kernel_name = sinkable_context->GetCustomKernelName();
  kernel_name = kernel_name.empty() ? op_desc->GetType() : kernel_name;
  auto stub_func_name = sinkable_context->GetStubFuncName();
  stub_func_name = stub_func_name.empty() ? op_desc->GetType() : stub_func_name;
  const bool has_kernel_bin = (kernel_bin_addr != nullptr) && (kernel_bin_size > 0U);
  if (has_kernel_bin) {
    std::vector<char> kernel_data(kernel_bin_addr, kernel_bin_addr + kernel_bin_size);
    auto tbe_kernel = std::make_shared<OpKernelBin>(kernel_name, std::move(kernel_data));
    GE_ASSERT_NOTNULL(tbe_kernel);
    GE_ASSERT_TRUE(op_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, tbe_kernel),
                   "Set ext attr %s failed, node %s", OP_EXTATTR_NAME_TBE_KERNEL, op_desc->GetNamePtr());
    GE_ASSERT_TRUE(AttrUtils::SetStr(op_desc, ATTR_NAME_TBE_KERNEL_NAME, kernel_name),
                   "Set attr %s failed, node %s", ATTR_NAME_TBE_KERNEL_NAME.c_str(), op_desc->GetNamePtr());
    const Buffer kernel_buffer = Buffer::CopyFrom(kernel_bin_addr, kernel_bin_size);
    GE_ASSERT_TRUE(AttrUtils::SetBytes(op_desc, ATTR_NAME_TBE_KERNEL_BUFFER, kernel_buffer),
                   "Set attr %s failed, node %s", ATTR_NAME_TBE_KERNEL_BUFFER.c_str(), op_desc->GetNamePtr());
    GELOGI("Set custom kernel bin to attrs, node %s, kernel_name %s, bin_size %zu",
           op_desc->GetNamePtr(), kernel_name.c_str(), kernel_bin_size);
  }

  std::vector<ArgDesc> arg_descs;
  for (size_t i = 0U; i < op_desc->GetInputsSize(); ++i) {
    if (i > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      GELOGE(FAILED, "Input index overflow, node %s, index %zu", op_desc->GetNamePtr(), i);
      return FAILED;
    }
    ArgsFormatDescUtils::Append(arg_descs, AddrType::INPUT, static_cast<int32_t>(i));
  }
  arg_descs.reserve(op_desc->GetInputsSize() + op_desc->GetOutputsSize() + 1); // +1 for workspace
  for (size_t i = 0U; i < op_desc->GetOutputsSize(); ++i) {
    if (i > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      GELOGE(FAILED, "Output index overflow, node %s, index %zu", op_desc->GetNamePtr(), i);
      return FAILED;
    }
    ArgsFormatDescUtils::Append(arg_descs, AddrType::OUTPUT, static_cast<int32_t>(i));
  }
  ArgsFormatDescUtils::Append(arg_descs, AddrType::WORKSPACE, static_cast<int32_t>(0));

  const std::string args_format = ArgsFormatDescUtils::Serialize(arg_descs);


  std::vector<uint64_t> device_addrs = sinkable_context->GetIoAddrs();
  uint32_t args_size = static_cast<uint32_t>(device_addrs.size() * sizeof(uint64_t));
  kernel_def->set_args_size(args_size);
  if (args_size > 0U) {
    kernel_def->set_args(device_addrs.data(), args_size);
  }

  domi::KernelContext *kernel_context = kernel_def->mutable_context();
  GE_ASSERT_NOTNULL(kernel_context);
  kernel_context->set_args_format(args_format);

  auto args_count = static_cast<uint32_t>(device_addrs.size());
  kernel_context->set_args_count(args_count);

  std::vector<uint16_t> args_offset(args_count, 0);
  for (size_t i = 0; i < args_count; ++i) {
    args_offset[i] = static_cast<uint16_t>(i * sizeof(void *));
  }
  kernel_context->set_args_offset(args_offset.data(), args_count * sizeof(uint16_t));

  kernel_context->set_op_index(static_cast<uint32_t>(op_desc->GetId()));

  const auto block_dim = sinkable_context->GetBlockDim();
  kernel_def->set_block_dim((block_dim == 0U) ? 1U : block_dim);
  GELOGI("stub func name is %s, kernel name is %s", stub_func_name.c_str(), kernel_name.c_str());
  kernel_def->set_stub_func(stub_func_name);
  kernel_def->set_kernel_name(kernel_name);

  tasks.push_back(task_def);
  GELOGI(
      "Generate custom task success, task type %d, topo id %ld, stream id %ld, sinkable_prepare %d, args_size %u, "
      "args_format %s, block_dim %u, kernel_name %s",
      static_cast<int32_t>(ModelTaskType::MODEL_TASK_CUSTOM_KERNEL), op_desc->GetId(), op_desc->GetStreamId(), 1,
      kernel_def->args_size(), kernel_def->context().args_format().c_str(), kernel_def->block_dim(),
      kernel_def->kernel_name().c_str());
  return SUCCESS;
}
}  // namespace custom
}  // namespace ge
