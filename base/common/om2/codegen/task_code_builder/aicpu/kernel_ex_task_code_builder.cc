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
#include "common/om2/codegen/om2_aicpu_ext_info_handler.h"
#include "graph/debug/ge_attr_define.h"

namespace ge {
namespace {
const std::string kAttrAicpuAllshape = "_AllShape";
}

std::string KernelExTaskCodeBuilder::SerializeBytesToOctalString(const std::vector<uint8_t> &buffer) const {
  std::ostringstream code_stream;
  for (size_t i = 0; i < buffer.size(); ++i) {
    code_stream << "\\";
    code_stream << std::oct << std::setw(3) << std::setfill('0') << static_cast<int>(buffer[i]);
  }
  return code_stream.str();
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

FunctionDef *KernelExTaskCodeBuilder::BuildAssembleTfAicpuArgs() const {
  auto kernel_ex_args = ast_.Var("uint8_t *", "kernel_ex_args");
  auto kernel_ex_args_len = ast_.Var("size_t", "kernel_ex_args_len");
  auto target_args_ptr = ast_.Var("void *", "target_args_ptr");
  auto target_args_len = ast_.Var("size_t", "target_args_len");
  auto tf_ai_cpu_ex_info = ast_.Var("TfAiCpuExInfo *", "tf_ai_cpu_ex_info");

  auto tmp_args = ast_.Var("std::vector<uint8_t>", "tmp_args");

  return ast_.DefineFunction("AssembleTfAicpuArgs",
    { kernel_ex_args, kernel_ex_args_len, target_args_ptr, target_args_len, tf_ai_cpu_ex_info },
    "aclError", {
      ast_.VarDecl(tmp_args),
      tmp_args.Resize(target_args_len),

      MemcpyS(tmp_args.Data(), target_args_len, kernel_ex_args, kernel_ex_args_len),

      MemcpyS(tmp_args.Data() + ast_.Sizeof("uint32_t") * 2,
        ast_.Sizeof("uint64_t"),tf_ai_cpu_ex_info.Arrow("sessionID").Addr(), ast_.Sizeof("uint64_t")),

      MemcpyS(tmp_args.Data() + ast_.Sizeof("uint32_t") * 2 + ast_.Sizeof("uint64_t") * 2,
        ast_.Sizeof("uint64_t"), tf_ai_cpu_ex_info.Arrow("kernelID").Addr(), ast_.Sizeof("uint64_t")),

      MemcpyS(tmp_args.Data() + ast_.Sizeof("uint32_t") * 2 + ast_.Sizeof("uint64_t") * 9,
        ast_.Sizeof("uint64_t"), tf_ai_cpu_ex_info.Arrow("workspaceBaseAddr").Addr(), ast_.Sizeof("uint64_t")),

      MemcpyS(tmp_args.Data() + ast_.Sizeof("uint32_t") * 2 + ast_.Sizeof("uint64_t") * 10,
        ast_.Sizeof("uint64_t"), tf_ai_cpu_ex_info.Arrow("inputOutputAddr").Addr(), ast_.Sizeof("uint64_t")),

      MemcpyS(tmp_args.Data() + ast_.Sizeof("uint32_t") * 2 + ast_.Sizeof("uint64_t") * 11,
        ast_.Sizeof("uint64_t"), tf_ai_cpu_ex_info.Arrow("extInfoLen").Addr(), ast_.Sizeof("uint64_t")),

      MemcpyS(tmp_args.Data() + ast_.Sizeof("uint32_t") * 2 + ast_.Sizeof("uint64_t") * 12,
        ast_.Sizeof("uint64_t"), tf_ai_cpu_ex_info.Arrow("extInfoAddr").Addr(), ast_.Sizeof("uint64_t")),

      MemcpyS(target_args_ptr, target_args_len, tmp_args.Data(), target_args_len),
      ast_.Return("ACL_SUCCESS")
    });
}

FunctionDef *KernelExTaskCodeBuilder::BuildAssembleTfAicpuExSessionIdInfo() const {
  auto session_id = ast_.Var("uint64_t *", "session_id");
  auto tf_ai_cpu_ex_info = ast_.Var("TfAiCpuExInfo *", "tf_ai_cpu_ex_info");

  return ast_.DefineFunction("AssembleTfAicpuExSessionIdInfo",{session_id, tf_ai_cpu_ex_info },
    "aclError", {
      ast_.Assign(tf_ai_cpu_ex_info.Arrow("sessionID"), ast_.Deref(session_id)),
      ast_.Return("ACL_SUCCESS")
    });
}

FunctionDef *KernelExTaskCodeBuilder::BuildAssembleTfAicpuExKernelIdInfo() const {
  auto kernel_id = ast_.Var("uint64_t *", "kernel_id");
  auto tf_ai_cpu_ex_info = ast_.Var("TfAiCpuExInfo *", "tf_ai_cpu_ex_info");

  return ast_.DefineFunction("AssembleTfAicpuExKernelIdInfo",{kernel_id, tf_ai_cpu_ex_info },
    "aclError", {
      ast_.Assign(tf_ai_cpu_ex_info.Arrow("kernelID"), ast_.Deref(kernel_id)),
      ast_.PostInc(ast_.Deref(kernel_id)),
      ast_.Return("ACL_SUCCESS")
    });
}

FunctionDef *KernelExTaskCodeBuilder::BuildAssembleTfAicpuExWorkSpaceAddrInfo() const {
  auto kernel_ex_task_info = ast_.Var("uint8_t *", "kernel_ex_task_info");
  auto kernel_ex_task_info_len = ast_.Var("size_t", "kernel_ex_task_info_len");
  auto tf_ai_cpu_ex_info = ast_.Var("TfAiCpuExInfo *", "tf_ai_cpu_ex_info");

  auto tmp_task_info = ast_.Var("std::unique_ptr<uint8_t[]>", "tmp_task_info");
  auto workspace_dev_ptr = ast_.Var("void *", "workspace_dev_ptr");

  return ast_.DefineFunction("AssembleTfAicpuExWorkSpaceAddrInfo",{kernel_ex_task_info,
    kernel_ex_task_info_len,tf_ai_cpu_ex_info },
    "aclError", {
      ast_.VarDecl(tmp_task_info, ast_.MakeUniqueArray(BuiltinType::kUInt8, kernel_ex_task_info_len)),
      MemcpyS(tmp_task_info.GetPtr(), kernel_ex_task_info_len, kernel_ex_task_info, kernel_ex_task_info_len),
      ast_.VarDecl(workspace_dev_ptr, nullptr),
      ChkStatus(AclrtMallocAlign32(workspace_dev_ptr.Addr(), kernel_ex_task_info_len, "ACL_MEM_MALLOC_HUGE_FIRST")),
      ChkStatus(AclrtMemcpy(workspace_dev_ptr, kernel_ex_task_info_len, tmp_task_info.GetPtr(), kernel_ex_task_info_len, "ACL_MEMCPY_HOST_TO_DEVICE")),
      ast_.Assign(tf_ai_cpu_ex_info.Arrow("workspaceBaseAddr"), ast_.StaticCast("uint64_t", ast_.ReinterpretCast("uintptr_t", workspace_dev_ptr))),
      ast_.Return("ACL_SUCCESS")
    });
}

FunctionDef *KernelExTaskCodeBuilder::BuildAssembleTfAicpuExInputOutputAddrInfo() const {
  auto tf_ai_cpu_ex_info = ast_.Var("TfAiCpuExInfo *", "tf_ai_cpu_ex_info");

  return ast_.DefineFunction("AssembleTfAicpuExInputOutputAddrInfo",{tf_ai_cpu_ex_info },
    "aclError", {
      ast_.Return("ACL_SUCCESS")
    });
}

FunctionDef *KernelExTaskCodeBuilder::BuildAssembleTfAicpuExExtInfo() const {
  auto kernel_ex_ext_info = ast_.Var("uint8_t *", "kernel_ex_ext_info");
  auto kernel_ex_ext_info_len = ast_.Var("size_t", "kernel_ex_ext_info_len");
  auto tf_ai_cpu_ex_info = ast_.Var("TfAiCpuExInfo *", "tf_ai_cpu_ex_info");

  auto tmp_ext_info = ast_.Var("std::unique_ptr<uint8_t[]>", "tmp_ext_info");
  auto ext_info_dev_ptr = ast_.Var("void *", "ext_info_dev_ptr");

  return ast_.DefineFunction("AssembleTfAicpuExExtInfo",{
    kernel_ex_ext_info,
    kernel_ex_ext_info_len,
    tf_ai_cpu_ex_info },
    "aclError", {
      ast_.VarDecl(tmp_ext_info, ast_.MakeUniqueArray(BuiltinType::kUInt8, kernel_ex_ext_info_len)),
      MemcpyS(tmp_ext_info.GetPtr(), kernel_ex_ext_info_len, kernel_ex_ext_info, kernel_ex_ext_info_len),
      ast_.VarDecl(ext_info_dev_ptr, nullptr),
      ChkStatus(AclrtMallocAlign32(ext_info_dev_ptr.Addr(), kernel_ex_ext_info_len, "ACL_MEM_MALLOC_HUGE_FIRST")),
      ChkStatus(AclrtMemcpy(ext_info_dev_ptr, kernel_ex_ext_info_len, tmp_ext_info.GetPtr(), kernel_ex_ext_info_len, "ACL_MEMCPY_HOST_TO_DEVICE")),
      ast_.Assign(tf_ai_cpu_ex_info.Arrow("extInfoAddr"), ast_.StaticCast("uint64_t", ast_.ReinterpretCast("uintptr_t", ext_info_dev_ptr))),
      ast_.Assign(tf_ai_cpu_ex_info.Arrow("extInfoLen"), ast_.StaticCast("uint64_t", kernel_ex_ext_info_len)),
      ast_.Return("ACL_SUCCESS")
    });
}

Status KernelExTaskCodeBuilder::ParseExtInfo(const std::string &ext_info, const OpDescPtr &op_desc) {
  if (ext_info.empty()) {
    return SUCCESS;
  }
  int32_t unknown_shape_type_val = 0;
  (void)AttrUtils::GetInt(op_desc, ATTR_NAME_UNKNOWN_SHAPE_TYPE, unknown_shape_type_val);
  const auto unknown_type = static_cast<UnknowShapeOpType>(unknown_shape_type_val);
  const uint32_t num_inputs = static_cast<uint32_t>(op_desc->GetInputsSize());
  const uint32_t num_outputs = static_cast<uint32_t>(op_desc->GetOutputsSize());
  om2::Om2AicpuExtInfoHandler om2_ai_cpu_ext_handle(op_desc->GetName(), num_inputs, num_outputs, unknown_type);
  GE_CHK_STATUS_RET(om2_ai_cpu_ext_handle.Parse(ext_info), "[OM2][Parse][KernelExtInfo] failed, ext_info_size: %zu", ext_info.size());
  GE_CHK_STATUS_RET(om2_ai_cpu_ext_handle.UpdateExecuteMode(true), "[OM2][Update][ExecuteMode] failed.");
  bool all_shape = false;
  (void)AttrUtils::GetBool(op_desc, kAttrAicpuAllshape, all_shape);
  if (all_shape) {
    GELOGD("[OM2] Aicpu all_shape kernel need to update io shape.");
    for (uint32_t i = 0U; i < num_inputs; i++) {
      const auto input_desc = op_desc->MutableInputDesc(i);
      GE_CHECK_NOTNULL(input_desc);
      GE_CHK_STATUS_RET(om2_ai_cpu_ext_handle.UpdateInputShapeAndType(i, *input_desc),
                        "[OM2][Call][UpdateInputShapeAndType] Input[%u] update input shape failed, op:%s.",
                        i, op_desc->GetName().c_str());
    }
    if (unknown_type != DEPEND_COMPUTE) {
      for (uint32_t i = 0U; i < num_outputs; ++i) {
        const auto output_desc = op_desc->MutableOutputDesc(i);
        GE_CHECK_NOTNULL(output_desc);
        GE_CHK_STATUS_RET(om2_ai_cpu_ext_handle.UpdateOutputShapeAndType(i, *output_desc),
                          "[Call][UpdateOutputShapeAndType] Output[%u] update output shape failed, op:%s.",
                          i, op_desc->GetName().c_str());
      }
    }
  }
  handle_ext_info_ = om2_ai_cpu_ext_handle.GetExtInfo();
  handle_ext_info_len_ = om2_ai_cpu_ext_handle.GetExtInfoLen();
  return SUCCESS;
}

Status KernelExTaskCodeBuilder::Contribute(TaskSemanticContributeContext &context) {
  GE_ASSERT_SUCCESS(TaskCodeBuilder::Contribute(context));
  GE_ASSERT_NOTNULL(context.next_args_table_index);
  GE_ASSERT_NOTNULL(context.next_host_args_offset);

  task_def_kernel_ex_args_ = context.task_def.kernel_ex().args();
  task_def_kernel_ex_args_size_ = context.task_def.kernel_ex().args().size();

  task_def_kernel_ex_task_info_ = context.task_def.kernel_ex().task_info();
  task_def_kernel_ex_task_info_size_ = context.task_def.kernel_ex().task_info().size();

  task_def_kernel_ex_ext_info_ = context.task_def.kernel_ex().kernel_ext_info();
  task_def_kernel_ex_ext_info_size_ = context.task_def.kernel_ex().kernel_ext_info().size();

  semantic_.task_type = context.task_type;

  semantic_.launch.stream_id = context.task_def.stream_id();
  semantic_.launch.block_dim = 1U;

  const auto func_handle_it = context.func_handle_indices->find(context.op_desc->GetType());
  GE_ASSERT_TRUE(func_handle_it != context.func_handle_indices->end(), "[OM2] func handle not found, key: %s", context.op_desc->GetType().c_str());
  semantic_.launch.func_handle_index = func_handle_it->second;

  semantic_.args_table_entry.emplace();
  semantic_.args_table_entry->table_index = *context.next_args_table_index;
  semantic_.args_table_entry->host_offset = *context.next_host_args_offset;
  semantic_.args_table_entry->args_size = sizeof(STR_FWK_OP_KERNEL);
  args_table_entry_ = &(*semantic_.args_table_entry);

  if (semantic_.args_table_entry.has_value()) {
    ++(*context.next_args_table_index);
    *context.next_host_args_offset += Om2ModelUtils::ArgsSizeAlign8(semantic_.args_table_entry->args_size);
  }

  ParseExtInfo(context.task_def.kernel_ex().kernel_ext_info(), context.op_desc);

  return SUCCESS;
}

Status KernelExTaskCodeBuilder::RenderDistribution(std::vector<BodyItem> &items) {
  GELOGD("[OM2] start to generate kernel ex task distribute code.");
  const auto op_index = header_.op_index;

  items.emplace_back(ast_.Comment("============================= " + header_.op_name + " ==============================="));

  auto args_var = ast_.Var("std::vector<uint8_t>", "op" + std::to_string(op_index) + "_args");
  items.emplace_back(ast_.VarDecl(args_var));
  items.emplace_back(args_var.Resize(semantic_.args_table_entry->args_size));

  auto tf_ai_cpu_ex_info_var = ast_.Var("TfAiCpuExInfo", "op" + std::to_string(op_index) + "_tf_ai_cpu_ex_info");
  items.emplace_back(ast_.VarDecl(tf_ai_cpu_ex_info_var));

  const std::string kernel_ex_args_str_var_name = "op" + std::to_string(op_index) + "_kernel_ex_args_str";
  auto kernel_ex_args_str_var = ast_.Var("const char *", kernel_ex_args_str_var_name);
  std::vector<uint8_t> kernel_ex_args_buffer(task_def_kernel_ex_args_.begin(), task_def_kernel_ex_args_.end());
  items.emplace_back(ast_.VarDecl(kernel_ex_args_str_var, Arg::StringLiteral(SerializeBytesToOctalString(kernel_ex_args_buffer))));

  const std::string kernel_ex_task_info_str_var_name = "op" + std::to_string(op_index) + "_kernel_ex_task_info_str";
  auto kernel_ex_task_info_str_var = ast_.Var("const char *", kernel_ex_task_info_str_var_name);
  std::vector<uint8_t>  kernel_ex_task_info_buffer(task_def_kernel_ex_task_info_.begin(), task_def_kernel_ex_task_info_.end());
  items.emplace_back(ast_.VarDecl(kernel_ex_task_info_str_var, Arg::StringLiteral(SerializeBytesToOctalString(kernel_ex_task_info_buffer))));

  const std::string kernel_ex_ext_info_str_var_name = "op" + std::to_string(op_index) + "_kernel_ex_ext_info_str";
  auto kernel_ex_ext_info_str_var = ast_.Var("const char *", kernel_ex_ext_info_str_var_name);
  std::vector<uint8_t>  kernel_ex_ext_info_buffer(task_def_kernel_ex_ext_info_.begin(), task_def_kernel_ex_ext_info_.end());
  items.emplace_back(ast_.VarDecl(kernel_ex_ext_info_str_var, Arg::StringLiteral(SerializeBytesToOctalString(kernel_ex_ext_info_buffer))));

  auto handle_ext_info_var = ast_.Var("uint8_t *", "handle_ext_info_");

  items.emplace_back(ast_.Call("AssembleTfAicpuExSessionIdInfo", {
    session_id_,
    tf_ai_cpu_ex_info_var.Addr()}));

  items.emplace_back(ast_.Call("AssembleTfAicpuExKernelIdInfo", {
    kernel_id_.Addr(),
    tf_ai_cpu_ex_info_var.Addr()}));

  items.emplace_back(ast_.Call("AssembleTfAicpuExWorkSpaceAddrInfo", {
    ast_.ReinterpretCast("uint8_t *", ast_.ConstCast("char *", kernel_ex_task_info_str_var)),
    static_cast<int64_t>(task_def_kernel_ex_task_info_size_),
    tf_ai_cpu_ex_info_var.Addr()}));

  items.emplace_back(ast_.Call("AssembleTfAicpuExInputOutputAddrInfo", {
    tf_ai_cpu_ex_info_var.Addr()}));

  items.emplace_back(ast_.Call("AssembleTfAicpuExExtInfo", {
    handle_ext_info_var.Addr(),
    static_cast<int64_t>(handle_ext_info_len_),
    tf_ai_cpu_ex_info_var.Addr()}));

  items.emplace_back(ast_.Call("AssembleTfAicpuArgs", {
    ast_.ReinterpretCast("uint8_t *", ast_.ConstCast("char *", kernel_ex_args_str_var)),
    static_cast<int64_t>(task_def_kernel_ex_args_size_),
    args_var.Data(),
    semantic_.args_table_entry->args_size,
    tf_ai_cpu_ex_info_var.Addr()}));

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
  items.push_back(BuildAssembleTfAicpuExSessionIdInfo());
  items.push_back(BuildAssembleTfAicpuExKernelIdInfo());
  items.push_back(BuildAssembleTfAicpuExWorkSpaceAddrInfo());
  items.push_back(BuildAssembleTfAicpuExInputOutputAddrInfo());
  items.push_back(BuildAssembleTfAicpuExExtInfo());
  items.push_back(BuildAssembleTfAicpuArgs());
  return SUCCESS;
}

int64_t KernelExTaskCodeBuilder::ParseOpIndex(const domi::TaskDef &task_def) {
  const auto &kernel_ex_def = task_def.kernel_ex();
  return static_cast<int64_t>(kernel_ex_def.op_index());
}

REGISTER_TASK_CODE_BUILDER(MODEL_TASK_KERNEL_EX, KernelExTaskCodeBuilder);
}  // namespace ge
