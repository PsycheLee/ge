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
#include <vector>
#include "framework/common/ge_inner_error_codes.h"
#include "framework/common/debug/ge_log.h"
#include "register/ops_kernel_builder_registry.h"
#include "common/ge_common/ge_types.h"
#include "graph/utils/args_format_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/type_utils.h"
#include "graph/utils/node_utils.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "runtime/rt_model.h"
#include "graph/custom_op_factory.h"
#include "graph/custom_op.h"
#include "graph/ge_context.h"
#include "exe_graph/lowering/kernel_run_context_builder.h"

namespace {
class CompileTimeMemoryBlockManager final : public ge::VirtualMemoryBlockManager {
 public:
  ~CompileTimeMemoryBlockManager() override {
    Release();
  }

  void *Malloc(const std::string &, const size_t size) override {
    const auto alloc_size = (size == 0U) ? 1U : size;
    void *ptr = std::malloc(alloc_size);
    GE_ASSERT_NOTNULL(ptr);
    (void)blocks_.emplace_back(ptr);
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


namespace ge {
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
  for (size_t i = 0; i < op_desc->GetOutputsSize(); ++i) {
    int64_t tensor_size = 0;
    TensorUtils::GetTensorMemorySizeInBytes(*op_desc->MutableOutputDesc(i), tensor_size);
    TensorUtils::SetSize(*op_desc->MutableOutputDesc(i), tensor_size);
    GELOGI("************* thj set %s output %zu, size %ld", op_desc->GetNamePtr(), i, tensor_size);
  }
  return SUCCESS;
}

Status CustomOpsKernelBuilder::GenerateTask(const Node &node,
    RunContext &context, std::vector<domi::TaskDef> &tasks) {
  (void)context;
  auto op_desc = node.GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);

  domi::TaskDef task_def = {};
  task_def.set_stream_id(op_desc->GetStreamId());
  task_def.set_type(RT_MODEL_TASK_CUSTOM_KERNEL);
  domi::KernelDef *kernel_def = task_def.mutable_kernel();
  GE_ASSERT_NOTNULL(kernel_def);
  kernel_def->mutable_context()->set_op_index(op_desc->GetId());

  auto custom_op_ptr = ge::CustomOpFactory::CreateCustomOp(op_desc->GetType().c_str());
  GE_ASSERT_NOTNULL(custom_op_ptr);

  CompileTimeMemoryBlockManager compile_time_allocator;
  void *compile_time_stream = nullptr;

  gert::KernelContextHolder sinkable_context_holder;
  std::vector<void *> inputs(op_desc->GetInputsSize(), nullptr);
  (void)inputs.emplace_back(&compile_time_allocator);
  (void)inputs.emplace_back(compile_time_stream);

  std::vector<void *> outputs(op_desc->GetOutputsSize(), nullptr);
  std::vector<void *> ws_vec;
  SinkableOpKernelArgs sinkable_kernel_args;
  (void)outputs.emplace_back(&ws_vec);
  (void)outputs.emplace_back(&sinkable_kernel_args);

  sinkable_context_holder = gert::KernelRunContextBuilder()
      .Inputs(inputs)
      .Outputs(outputs)
      .Build(op_desc);

  auto sinkable_context = reinterpret_cast<gert::SinkableOpExecutionContext *>(sinkable_context_holder.context_);
  GE_ASSERT_NOTNULL(sinkable_context);
  const auto ret = custom_op_ptr->PrepareExecute(sinkable_context);
  if (ret != SUCCESS) {
    GELOGE(FAILED,
           "PrepareExecute failed, node %s, type %s, ret %u, input_size %zu, output_size %zu",
           op_desc->GetNamePtr(), op_desc->GetType().c_str(), ret, op_desc->GetInputsSize(), op_desc->GetOutputsSize());
    return FAILED;
  }

  const auto workspace_offsets = op_desc->GetWorkspace();
  const auto workspace_bytes = op_desc->GetWorkspaceBytes();
  if (workspace_offsets.size() != workspace_bytes.size()) {
    GELOGE(FAILED,
           "Workspace meta mismatch, node %s, offsets %zu, bytes %zu",
           op_desc->GetNamePtr(), workspace_offsets.size(), workspace_bytes.size());
    return FAILED;
  }

  std::vector<ArgDesc> arg_descs;
  arg_descs.reserve(op_desc->GetInputsSize() + op_desc->GetOutputsSize() + workspace_offsets.size());
  for (size_t i = 0U; i < op_desc->GetOutputsSize(); ++i) {
    if (i > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      GELOGE(FAILED, "Output index overflow, node %s, index %zu", op_desc->GetNamePtr(), i);
      return FAILED;
    }
    ArgsFormatDescUtils::Append(arg_descs, AddrType::OUTPUT, static_cast<int32_t>(i));
  }
  for (size_t i = 0U; i < op_desc->GetInputsSize(); ++i) {
    if (i > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      GELOGE(FAILED, "Input index overflow, node %s, index %zu", op_desc->GetNamePtr(), i);
      return FAILED;
    }
    ArgsFormatDescUtils::Append(arg_descs, AddrType::INPUT, static_cast<int32_t>(i));
  }
  for (size_t i = 0U; i < workspace_offsets.size(); ++i) {
    if (i > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      GELOGE(FAILED, "Workspace index overflow, node %s, index %zu", op_desc->GetNamePtr(), i);
      return FAILED;
    }
    ArgsFormatDescUtils::Append(arg_descs, AddrType::WORKSPACE, static_cast<int32_t>(i));
  }

  const std::string args_format = ArgsFormatDescUtils::Serialize(arg_descs);
  kernel_def->mutable_context()->set_args_format(args_format);

  const auto io_addrs_num = sinkable_kernel_args.io_addrs.size();
  if (io_addrs_num != arg_descs.size()) {
    GELOGE(FAILED,
           "Args count mismatch, node %s, io_addrs_num %zu, args_desc_num %zu",
           op_desc->GetNamePtr(), io_addrs_num, arg_descs.size());
    return FAILED;
  }
  if (io_addrs_num > (std::numeric_limits<uint32_t>::max() / sizeof(uint64_t))) {
    GELOGE(FAILED, "Args bytes overflow, node %s, io_addrs_num %zu", op_desc->GetNamePtr(), io_addrs_num);
    return FAILED;
  }
  const auto args_size = static_cast<uint32_t>(io_addrs_num * sizeof(uint64_t));
  kernel_def->set_args_size(args_size);
  if (args_size == 0U) {
    kernel_def->set_args("", 0U);
  } else {
    kernel_def->set_args(reinterpret_cast<const char *>(sinkable_kernel_args.io_addrs.data()), args_size);
  }
  const auto block_dim = sinkable_context->GetBlockDim();
  kernel_def->set_block_dim((block_dim == 0U) ? 1U : block_dim);
  kernel_def->set_stub_func(op_desc->GetType());
  kernel_def->set_kernel_name(op_desc->GetType());

  tasks.push_back(task_def);
  GELOGI(
      "Generate custom task success, task type %d, topo id %ld, stream id %ld, sinkable_prepare %d, args_size %u, "
      "args_format %s, block_dim %u, kernel_name %s",
      static_cast<int32_t>(RT_MODEL_TASK_CUSTOM_KERNEL), op_desc->GetId(), op_desc->GetStreamId(), 1,
      kernel_def->args_size(), kernel_def->context().args_format().c_str(), kernel_def->block_dim(),
      kernel_def->kernel_name().c_str());
  return SUCCESS;
}
}  // namespace custom
}  // namespace ge
