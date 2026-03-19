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
#include <memory>
#include "framework/common/ge_inner_error_codes.h"
#include "framework/common/debug/ge_log.h"
#include "register/ops_kernel_builder_registry.h"
#include "common/ge_common/ge_types.h"
#include "common/checker.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/type_utils.h"
#include "graph/utils/node_utils.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "graph/debug/ge_attr_define.h"
#include "engines/nn_engine/inc/common/aicore_util_attr_define.h"
#include "framework/common/taskdown_common.h"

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
  }
  (void)node;
  return SUCCESS;
}

Status CustomOpsKernelBuilder::GenerateTask(const Node &node,
    RunContext &context, std::vector<domi::TaskDef> &tasks) {
  OpDescPtr op_desc = node.GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  GE_ASSERT_NOTNULL(context.dataMemBase);

  domi::TaskDef task_def = {};
  task_def.set_stream_id(op_desc->GetStreamId());
  task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_CUSTOM_KERNEL));

  domi::KernelDef *kernel_def = task_def.mutable_kernel();
  GE_ASSERT_NOTNULL(kernel_def);

  std::string stub_func;
  if (!ge::AttrUtils::GetStr(op_desc, fe::ATTR_NAME_KERNEL_LIST_FIRST_NAME, stub_func)) {
    if (!ge::AttrUtils::GetStr(op_desc, ge::ATTR_NAME_KERNEL_BIN_ID, stub_func)) {
      stub_func = op_desc->GetName() + "_custom_kernel";
    }
  }
  kernel_def->set_stub_func(stub_func);

  uint32_t block_dim = 1U;
  (void)ge::AttrUtils::GetInt(op_desc, ge::TVM_ATTR_NAME_BLOCKDIM, block_dim);
  kernel_def->set_block_dim(block_dim);

  std::vector<void *> device_addrs;
  std::vector<int64_t> output_offsets = op_desc->GetOutputOffset();
  for (size_t i = 0; i < output_offsets.size(); ++i) {
    int64_t offset = output_offsets[i];
    if (offset >= 0) {
      device_addrs.push_back(context.dataMemBase + offset);
    } else {
      device_addrs.push_back(nullptr);
    }
  }

  std::vector<int64_t> input_offsets = op_desc->GetInputOffset();
  for (size_t i = 0; i < input_offsets.size(); ++i) {
    int64_t offset = input_offsets[i];
    if (offset >= 0) {
      device_addrs.push_back(context.dataMemBase + offset);
    } else {
      device_addrs.push_back(nullptr);
    }
  }

  std::vector<int64_t> workspace_offsets = op_desc->GetWorkspace();
  for (size_t i = 0; i < workspace_offsets.size(); ++i) {
    int64_t offset = workspace_offsets[i];
    if (offset >= 0) {
      device_addrs.push_back(context.dataMemBase + offset);
    } else {
      device_addrs.push_back(nullptr);
    }
  }

  uint32_t args_size = static_cast<uint32_t>(device_addrs.size() * sizeof(void *));
  kernel_def->set_args_size(args_size);
  if (args_size > 0U) {
    kernel_def->set_args(device_addrs.data(), args_size);
  }

  domi::KernelContext *kernel_context = kernel_def->mutable_context();
  GE_ASSERT_NOTNULL(kernel_context);

  uint32_t args_count = static_cast<uint32_t>(device_addrs.size());
  kernel_context->set_args_count(args_count);

  std::vector<uint16_t> args_offset(args_count, 0);
  for (size_t i = 0; i < args_count; ++i) {
    args_offset[i] = static_cast<uint16_t>(i * sizeof(void *));
  }
  kernel_context->set_args_offset(args_offset.data(), args_count * sizeof(uint16_t));

  kernel_context->set_op_index(static_cast<uint32_t>(op_desc->GetId()));
  kernel_context->set_kernel_type(static_cast<uint32_t>(ge::ccKernelType::TE));
  kernel_context->set_is_flowtable(false);

  std::string kernel_name;
  if (ge::AttrUtils::GetStr(op_desc, fe::kKernelName, kernel_name)) {
    kernel_def->set_kernel_name(kernel_name);
  }

  tasks.push_back(task_def);
  GELOGI("CustomOpsKernelBuilder::GenerateTask success, node=%s, stub_func=%s, args_count=%u, block_dim=%u",
         op_desc->GetName().c_str(), stub_func.c_str(), args_count, block_dim);
  return SUCCESS;
}
}  // namespace custom
}  // namespace ge
