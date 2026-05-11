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
#include "common/ge_common/debug/ge_log.h"
#include "common/om2/codegen/om2_aicpu_ext_info_handler.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/math_util.h"

namespace ge {
namespace {
  const std::string kAttrAicpuAllshape = "_AllShape";
  const std::string kTfSessionTask = "TfSessionTask";
  const int64_t kOffset = 8;
  const int32_t kWidthPerChar = 3;
}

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
  items.emplace_back(ast_.Call("AssembleLaunchConfig",{
                                 cfg_holder,
                                 BuildLaunchConfigExpr(semantic_.launch.config)}));
  return cfg_holder;
}

FunctionDef *KernelExTaskCodeBuilder::BuildTfAicpuKernelTaskDistribute() const {
  auto io_addrs = ast_.Var("const std::vector<uint64_t> &", "io_addrs");
  auto args_info = ast_.Var("ArgsInfo *", "args_info");
  auto kernel_buf = ast_.Var("void *", "kernel_buf");
  auto kernel_buf_size = ast_.Var("uint32_t", "kernel_buf_size");
  auto func_handle = ast_.Var("aclrtFuncHandle", "func_handle");
  auto block_dim = ast_.Var("uint32_t", "block_dim");
  auto stream = ast_.Var("aclrtStream", "stream");
  auto config = ast_.Var("aclrtLaunchKernelCfg *", "config");
  return ast_.DefineFunction("TfAicpuKernelTaskDistribute", {
    io_addrs, args_info, kernel_buf, kernel_buf_size, func_handle, block_dim, stream, config },
    "aclError", {
      ast_.If(io_addrs != nullptr && args_info != nullptr, {
        ChkStatus(MemcpyS(args_info.Arrow("host_addr"), args_info.Arrow("size"),
            io_addrs.Data(), io_addrs.Size() * ast_.Sizeof("uint64_t"))),
      }),
      ChkStatus(AclrtLaunchKernelV2(func_handle,block_dim,kernel_buf,kernel_buf_size,config,stream)),
      ast_.Return("ACL_SUCCESS"),
    });
}

std::string KernelExTaskCodeBuilder::SerializeBytesToOctalString(const std::vector<uint8_t> &buffer) {
  std::ostringstream code_stream;
  for (size_t i = 0; i < buffer.size(); ++i) {
    code_stream << "\\";
    code_stream << std::oct << std::setw(kWidthPerChar) << std::setfill('0') << static_cast<int>(buffer[i]);
  }
  return code_stream.str();
}

Status KernelExTaskCodeBuilder::InitIowAddrRefreshInfo(uint64_t current_offset) {
  for (const auto &input_addr : semantic_.input_addrs) {
    if (input_addr.memory_app == MemoryAppType::kModelIo) {
      io_addr_refresh_records_.push_back(
        IoAddrRefreshRecord{static_cast<uint64_t>(input_addr.compile_state_io_addr_offset), current_offset});
      current_offset += static_cast<uint32_t>(sizeof(uint64_t));
    }
    semantic_.ordered_arg_values.push_back(input_addr);
  }
  for (const auto &out_addr : semantic_.output_addrs) {
    if (out_addr.memory_app == MemoryAppType::kModelIo) {
      io_addr_refresh_records_.push_back(
        IoAddrRefreshRecord{static_cast<uint64_t>(out_addr.compile_state_io_addr_offset), current_offset});
      current_offset += static_cast<uint32_t>(sizeof(uint64_t));
    }
    semantic_.ordered_arg_values.push_back(out_addr);
  }
  return SUCCESS;
}

Status KernelExTaskCodeBuilder::InitArgsTableInfo(const TaskSemanticContributeContext &context) {
  const size_t inputs_size = context.op_desc->GetInputsSize();
  const size_t outputs_size = context.op_desc->GetOutputsSize();
  REQUIRE_COMPAT_UINT32(sizeof(uint64_t) * (inputs_size + outputs_size));
  uint32_t mem_size = static_cast<uint32_t>(sizeof(uint64_t) * (inputs_size + outputs_size));
  const uint32_t mem_size_t =
    static_cast<uint32_t>(sizeof(uint64_t) * (semantic_.input_addrs.size() + semantic_.output_addrs.size()));
  GELOGD("[OM2] mem_size %u, inputs_size %zu, outputs_size %zu, input_data_addrs size %zu, output_data_addrs size %zu.",
    mem_size, inputs_size, outputs_size, semantic_.input_addrs.size(), semantic_.output_addrs.size());
  mem_size = (mem_size > mem_size_t) ? mem_size :mem_size_t;
  int32_t deploy_type_flag = static_cast<int32_t>(RT_KERNEL_DEVICE_FIRST);
  const auto &ext_info = context.task_def.kernel_ex().kernel_ext_info();
  if (!ext_info.empty()) {
    int32_t unknown_shape_type_val = 0;
    (void)AttrUtils::GetInt(context.op_desc, ATTR_NAME_UNKNOWN_SHAPE_TYPE, unknown_shape_type_val);
    const auto unknown_type = static_cast<UnknowShapeOpType>(unknown_shape_type_val);
    const uint32_t num_inputs = static_cast<uint32_t>(context.op_desc->GetInputsSize());
    const uint32_t num_outputs = static_cast<uint32_t>(context.op_desc->GetOutputsSize());
    om2::Om2AicpuExtInfoHandler ext_handle(context.op_desc->GetName(), num_inputs, num_outputs, unknown_type);
    GE_CHK_STATUS_RET(ext_handle.Parse(ext_info), "[OM2]Parse kernel ext info failed, ext_info_size: %zu", ext_info.size());
    deploy_type_flag = ext_handle.GetDeployTypeFlag();
  }
  GELOGI("kernel task name %s, args_size %u, args_size_t %u, deploy_type_flag %d", context.op_desc->GetName().c_str(),
    mem_size, mem_size_t, deploy_type_flag);
  semantic_.args_table_entry.emplace();
  semantic_.args_table_entry->table_index = *context.next_args_table_index;
  semantic_.args_table_entry->host_offset = *context.next_host_args_offset;
  semantic_.args_table_entry->args_size = static_cast<int64_t>(mem_size) + kOffset;
  args_table_entry_ = &(*semantic_.args_table_entry);
  if (semantic_.args_table_entry.has_value()) {
    ++(*context.next_args_table_index);
    *context.next_host_args_offset += Om2ModelUtils::ArgsSizeAlign8(semantic_.args_table_entry->args_size);
  }
  uint64_t current_offset = args_table_entry_->host_offset;
  GE_ASSERT_SUCCESS(InitIowAddrRefreshInfo(current_offset));
  return SUCCESS;
}

Status KernelExTaskCodeBuilder::InitTaskExInfo(const TaskSemanticContributeContext &context) {
  task_def_kernel_ex_args_ = context.task_def.kernel_ex().args();
  task_def_kernel_ex_args_size_ = context.task_def.kernel_ex().args().size();
  task_def_kernel_ex_task_info_ = context.task_def.kernel_ex().task_info();
  task_def_kernel_ex_task_info_size_ = context.task_def.kernel_ex().task_info().size();
  task_def_kernel_ex_ext_info_ = context.task_def.kernel_ex().kernel_ext_info();
  task_def_kernel_ex_ext_info_size_ = context.task_def.kernel_ex().kernel_ext_info().size();
  return SUCCESS;
}

Status KernelExTaskCodeBuilder::InitTaskExtInfo(const TaskSemanticContributeContext &context) {
  const auto &ext_info = context.task_def.kernel_ex().kernel_ext_info();
  if (ext_info.empty()) {
    return SUCCESS;
  }
  int32_t unknown_shape_type_val = 0;
  (void)AttrUtils::GetInt(context.op_desc, ATTR_NAME_UNKNOWN_SHAPE_TYPE, unknown_shape_type_val);
  const auto unknown_type = static_cast<UnknowShapeOpType>(unknown_shape_type_val);
  const uint32_t num_inputs = static_cast<uint32_t>(context.op_desc->GetInputsSize());
  const uint32_t num_outputs = static_cast<uint32_t>(context.op_desc->GetOutputsSize());
  om2::Om2AicpuExtInfoHandler ext_handle(context.op_desc->GetName(), num_inputs, num_outputs, unknown_type);
  GE_CHK_STATUS_RET(ext_handle.Parse(ext_info), "[OM2][Parse][KernelExtInfo] failed, ext_info_size: %zu", ext_info.size());
  GE_CHK_STATUS_RET(ext_handle.UpdateExecuteMode(false), "[OM2][Update][ExecuteMode] failed.");
  deploy_type_flag_ = ext_handle.GetDeployTypeFlag();
  mem_type_ = ext_handle.GetMemType();
  memcpy_kind_ = ext_handle.GetMemcpyKind();
  bool all_shape = false;
  (void)AttrUtils::GetBool(context.op_desc, kAttrAicpuAllshape, all_shape);
  if (all_shape) {
    GELOGD("[OM2]Aicpu all_shape kernel need to update io shape.");
    for (uint32_t i = 0U; i < num_inputs; i++) {
      const auto input_desc = context.op_desc->MutableInputDesc(i);
      GE_CHECK_NOTNULL(input_desc);
      GE_CHK_STATUS_RET(ext_handle.UpdateInputShapeAndType(i, *input_desc),
                        "[OM2][Call][UpdateInputShapeAndType] Input[%u] update input shape failed, op:%s.",
                        i, context.op_desc->GetName().c_str());
    }
    if (unknown_type != DEPEND_COMPUTE) {
      for (uint32_t i = 0U; i < num_outputs; ++i) {
        const auto output_desc = context.op_desc->MutableOutputDesc(i);
        GE_CHECK_NOTNULL(output_desc);
        GE_CHK_STATUS_RET(ext_handle.UpdateOutputShapeAndType(i, *output_desc),
                          "[OM2][Call][UpdateOutputShapeAndType] Output[%u] update output shape failed, op:%s.",
                          i, context.op_desc->GetName().c_str());
      }
    }
  }
  ext_info_len_ = ext_handle.GetExtInfoLen();
  ext_info_ = ext_handle.GetExtInfo();
  ext_info_buffer_.resize(ext_info_len_);
  if (memcpy_s(ext_info_buffer_.data(), ext_info_buffer_.size(),  ext_info_, ext_info_len_) != EOK) {
    GELOGE(FAILED, "[OM2]Failed to copy ext info", context.op_desc->GetName().c_str());
    REPORT_INNER_ERR_MSG("E19999", "[OM2]Failed to copy ext info.",context.op_desc->GetName().c_str());
    return FAILED;
  }
  return SUCCESS;
}

Status KernelExTaskCodeBuilder::InitLaunchInfo(const TaskSemanticContributeContext &context) {
   GE_ASSERT_NOTNULL(context.func_handle_indices);
   semantic_.launch.stream_id = context.task_def.stream_id();
   semantic_.launch.block_dim = 1U;
   const auto func_handle_it = context.func_handle_indices->find(context.op_desc->GetType());
   GE_ASSERT_TRUE(func_handle_it != context.func_handle_indices->end(),
     "[OM2] func handle not found, key: %s", context.op_desc->GetType().c_str());
   semantic_.launch.func_handle_index = func_handle_it->second;
   const auto session_func_handle_it = context.func_handle_indices->find(kTfSessionTask);
   GE_ASSERT_TRUE(session_func_handle_it != context.func_handle_indices->end(),
     "[OM2] tf session func handle not found");
   semantic_.launch.tf_session_func_handle_index = session_func_handle_it->second;
   return SUCCESS;
 }

Status KernelExTaskCodeBuilder::RenderGetAddrInfo(std::vector<BodyItem> &items) const {
  for (const auto &input_addr : semantic_.input_addrs) {
    if (!input_addr.is_reused_from_upstream) {
      items.push_back(ast_.VarDecl("auto", input_addr.symbol_hint,
        GetAddr(total_dev_mem_ptr_, input_addr.mem_offset)));
    }
  }
  for (const auto &output_addr : semantic_.output_addrs) {
    if (!output_addr.is_reused_from_upstream) {
      items.push_back(ast_.VarDecl("auto", output_addr.symbol_hint,
        GetAddr(total_dev_mem_ptr_, output_addr.mem_offset)));
     }
  }
  return SUCCESS;
}


Status KernelExTaskCodeBuilder::RenderExArgsInfo(std::vector<BodyItem> &items, int64_t op_index) const {
  const std::string kernel_ex_args_str_var_name = "op" + std::to_string(op_index) + "_kernel_ex_args_str";
  auto kernel_ex_args_str_var = ast_.Var("const char *", kernel_ex_args_str_var_name);
  std::vector<uint8_t> kernel_ex_args_buffer(task_def_kernel_ex_args_.begin(), task_def_kernel_ex_args_.end());
  items.emplace_back(ast_.VarDecl(kernel_ex_args_str_var,
    Arg::StringLiteral(SerializeBytesToOctalString(kernel_ex_args_buffer))));
  return SUCCESS;
}

Status KernelExTaskCodeBuilder::RenderExTaskInfo(std::vector<BodyItem> &items, int64_t op_index) const {
  const std::string kernel_ex_task_info_str_var_name = "op" + std::to_string(op_index) + "_kernel_ex_task_info_str";
  auto kernel_ex_task_info_str_var = ast_.Var("const char *", kernel_ex_task_info_str_var_name);
  std::vector<uint8_t>  kernel_ex_task_info_buffer(task_def_kernel_ex_task_info_.begin(),
    task_def_kernel_ex_task_info_.end());
  items.emplace_back(ast_.VarDecl(kernel_ex_task_info_str_var,
    Arg::StringLiteral(SerializeBytesToOctalString(kernel_ex_task_info_buffer))));
  return SUCCESS;
}

Status KernelExTaskCodeBuilder::RenderExExtInfo(std::vector<BodyItem> &items, int64_t op_index) const {
  const std::string kernel_ex_ext_info_str_var_name = "op" + std::to_string(op_index) + "_kernel_ex_ext_info_str";
  auto kernel_ex_ext_info_str_var = ast_.Var("const char *", kernel_ex_ext_info_str_var_name);
  items.emplace_back(ast_.VarDecl(kernel_ex_ext_info_str_var,
    Arg::StringLiteral(SerializeBytesToOctalString(ext_info_buffer_))));
  return SUCCESS;
}

Status KernelExTaskCodeBuilder::Contribute(TaskSemanticContributeContext &context) {
  GE_ASSERT_SUCCESS(TaskCodeBuilder::Contribute(context));
  GE_ASSERT_NOTNULL(context.next_args_table_index);
  GE_ASSERT_NOTNULL(context.next_host_args_offset);
  GE_ASSERT_NOTNULL(context.op_desc);
  semantic_.task_type = context.task_type;
  GE_ASSERT_SUCCESS(Om2ModelUtils::ResolveInputAddrs(context, semantic_.input_addrs));
  GE_ASSERT_SUCCESS(Om2ModelUtils::ResolveOutputAddrs(context, false, semantic_.output_addrs));
  GE_ASSERT_SUCCESS(InitArgsTableInfo(context));
  GE_ASSERT_SUCCESS(InitTaskExInfo(context));
  GE_ASSERT_SUCCESS(InitTaskExtInfo(context));
  GE_ASSERT_SUCCESS(InitLaunchInfo(context));
  return SUCCESS;
}

Status KernelExTaskCodeBuilder::RenderDistribution(std::vector<BodyItem> &items) {
  GELOGD("[OM2] start to generate kernel ex task distribute code.");
  const int64_t op_index = header_.op_index;
  items.emplace_back(
    ast_.Comment("============================= " + header_.op_name + " ==============================="));
  GE_ASSERT_SUCCESS(RenderGetAddrInfo(items));
  GE_ASSERT_SUCCESS(RenderExArgsInfo(items, op_index));
  GE_ASSERT_SUCCESS(RenderExTaskInfo(items, op_index));
  GE_ASSERT_SUCCESS(RenderExExtInfo(items, op_index));

  auto cfg_holder = AppendLaunchConfigSetup(op_index, items);
  auto args_var = ast_.Var("std::vector<uint8_t>", "op" + std::to_string(op_index) + "_args");
  items.emplace_back(ast_.VarDecl(args_var));
  items.emplace_back(args_var.Resize(sizeof(STR_FWK_OP_KERNEL)));
  auto kernel_buf_var = ast_.Var("void *", "op" + std::to_string(op_index) + "_kernel_buf");
  items.emplace_back(ast_.VarDecl(kernel_buf_var, nullptr));
  items.emplace_back(ChkStatus(AclrtMallocAlign32(kernel_buf_var.Addr(),
    sizeof(STR_FWK_OP_KERNEL), "ACL_MEM_MALLOC_HUGE_FIRST")));
  items.emplace_back(ChkStatus(AclrtMemcpy(kernel_buf_var, sizeof(STR_FWK_OP_KERNEL),
    args_var.Data(),sizeof(STR_FWK_OP_KERNEL), "ACL_MEMCPY_HOST_TO_DEVICE")));
  items.emplace_back(ChkStatus(ast_.Call("TfAicpuKernelTaskDistribute", {
    nullptr,
    args_table_.Attr("GetArgsInfo")(static_cast<int64_t>(semantic_.args_table_entry->table_index)),
    kernel_buf_var,
    static_cast<uint32_t>(sizeof(STR_FWK_OP_KERNEL)),
    func_handles_[static_cast<int64_t>(semantic_.launch.func_handle_index)],
    static_cast<int64_t>(semantic_.launch.block_dim),
    stream_list_[static_cast<int64_t>(semantic_.launch.stream_id)],
    cfg_holder.Attr("cfg").Addr()})));
  BuildTfAicpuKernelTaskDistribute();
  return SUCCESS;
}

Status KernelExTaskCodeBuilder::RenderDistHelper(std::vector<DeclNode *> &items) {
  items.push_back(BuildTfAicpuKernelTaskDistribute());
  return SUCCESS;
}

int64_t KernelExTaskCodeBuilder::ParseOpIndex(const domi::TaskDef &task_def) {
  const auto &kernel_ex_def = task_def.kernel_ex();
  return static_cast<int64_t>(kernel_ex_def.op_index());
}

REGISTER_TASK_CODE_BUILDER(MODEL_TASK_KERNEL_EX, KernelExTaskCodeBuilder);
}  // namespace ge
