/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_ex_task_code_builder.h"
#include "common/om2/codegen/task_code_builder_factory.h"
#include "common/om2/codegen/om2_model_utils.h"
#include "aicpu_engine_struct.h"

namespace ge {

Expr *KernelExTaskCodeBuilder::BuildLaunchConfigExpr(const LaunchConfigSemantic &launch_config) const {
  return ast_.InitList({
      ast_.UInt(launch_config.schedule_mode),
      launch_config.engine_type,
      ast_.UInt(launch_config.block_dim_offset),
      launch_config.is_block_task_prefetch,
      launch_config.is_data_dump,
      ast_.UInt(launch_config.time_out)});
}

VarRef KernelExTaskCodeBuilder::AppendLaunchConfigSetup(size_t op_index, std::vector<BodyItem> &items) const {
  const std::string cfg_holder_var_name = "op" + std::to_string(op_index) + "_cfg_holder";
  auto cfg_holder = ast_.Var("LaunchKernelCfgHolder", cfg_holder_var_name);
  items.emplace_back(ast_.VarDecl(cfg_holder));
  items.emplace_back(ast_.Call("AssembleLaunchConfig", {cfg_holder, BuildLaunchConfigExpr(semantic_.launch.config)}));
  return cfg_holder;
}

Status KernelExTaskCodeBuilder::Contribute(TaskSemanticContributeContext &context) {
  GE_ASSERT_SUCCESS(TaskCodeBuilder::Contribute(context));
  GE_ASSERT_NOTNULL(context.next_args_table_index);
  GE_ASSERT_NOTNULL(context.next_host_args_offset);
  semantic_.launch.block_dim = 1U;
  semantic_.launch.stream_id = context.task_def.stream_id();
  const auto func_handle_it = context.func_handle_indices->find(context.op_desc->GetType());
  GE_ASSERT_TRUE(func_handle_it != context.func_handle_indices->end(),
                "[OM2] func handle not found, key: %s", context.op_desc->GetType().c_str());
  semantic_.launch.func_handle_index = func_handle_it->second;
  semantic_.args_table_entry.emplace();
  semantic_.args_table_entry->table_index = *context.next_args_table_index;

  const size_t inputs_size = context.op_desc->GetInputsSize();
  const size_t outputs_size = context.op_desc->GetOutputsSize();
  uint32_t mem_size = static_cast<uint32_t>(sizeof(uint64_t) * (inputs_size + outputs_size));
  GE_ASSERT_SUCCESS(Om2ModelUtils::ResolveInputAddrs(context, semantic_.input_addrs));
  GE_ASSERT_SUCCESS(Om2ModelUtils::ResolveOutputAddrs(context, false, semantic_.output_addrs));
  const uint32_t mem_size_t =
    static_cast<uint32_t>(sizeof(uint64_t) * (semantic_.input_addrs.size() + semantic_.output_addrs.size()));
  mem_size = (mem_size > mem_size_t) ? mem_size :mem_size_t;
  semantic_.args_table_entry->args_size = static_cast<int64_t>(mem_size) + 8;

  semantic_.args_table_entry->host_offset = *context.next_host_args_offset;
  args_table_entry_ = &(*semantic_.args_table_entry);

  if (semantic_.args_table_entry.has_value()) {
    ++(*context.next_args_table_index);
    *context.next_host_args_offset += Om2ModelUtils::ArgsSizeAlign8(semantic_.args_table_entry->args_size);
  }
  return SUCCESS;
}

Status KernelExTaskCodeBuilder::RenderDistribution(std::vector<BodyItem> &items) {
  GELOGD("[OM2] start to generate ex task distribute code.");
  const auto op_index = header_.op_index;
  items.emplace_back(ast_.Comment("============================= " + header_.op_name + " ==============================="));
  auto args_var = ast_.Var("std::vector<uint8_t>", "op" + std::to_string(op_index) + "_args");
  items.emplace_back(ast_.VarDecl(args_var));
  items.emplace_back(args_var.Resize(static_cast<uint32_t>(sizeof(STR_FWK_OP_KERNEL))));
  auto kernel_buf_dev_ptr = ast_.Var("void *", "kernel_buf_dev_ptr");
  ast_.VarDecl(kernel_buf_dev_ptr, nullptr);
  items.emplace_back(ast_.VarDecl(kernel_buf_dev_ptr));
  //TODO
  ChkStatus(AclrtMallocAlign32(kernel_buf_dev_ptr.Addr(), 100, "ACL_MEM_MALLOC_HUGE_FIRST"));
  ChkStatus(AclrtMemcpy(kernel_buf_dev_ptr, 100, args_var.GetPtr(), 100, "ACL_MEMCPY_HOST_TO_DEVICE"));
  auto cfg_holder = AppendLaunchConfigSetup(op_index, items);
  items.emplace_back(ChkStatus(ast_.Call("AicpuKernelTaskDistribute", {
    args_var,
    args_table_.Attr("GetArgsInfo")(static_cast<int64_t>(semantic_.args_table_entry->table_index)),
    func_handles_[static_cast<int64_t>(semantic_.launch.func_handle_index)],
    static_cast<int64_t>(semantic_.launch.block_dim),
    stream_list_[static_cast<int64_t>(semantic_.launch.stream_id)],
    cfg_holder.Attr("cfg").Addr()})));
  return SUCCESS;
}

Status KernelExTaskCodeBuilder::RenderDistHelper(std::vector<DeclNode *> &items) {
  (void)items;
  return SUCCESS;
}

int64_t KernelExTaskCodeBuilder::ParseOpIndex(const domi::TaskDef &task_def) {
  const auto &kernel_ex_def = task_def.kernel_ex();
  return static_cast<int64_t>(kernel_ex_def.op_index());
}

REGISTER_TASK_CODE_BUILDER(MODEL_TASK_KERNEL_EX, KernelExTaskCodeBuilder);
}  // namespace ge
