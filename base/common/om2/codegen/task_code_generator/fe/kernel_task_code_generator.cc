/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "kernel_task_code_generator.h"
#include "common/om2/codegen/task_code_generator/task_code_generator_factory.h"
#include "common/checker.h"
#include "common/helper/om2/om2_utils.h"
#include "common/ge_common/debug/ge_log.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "graph/utils/attr_utils.h"
#include "graph/debug/ge_attr_define.h"

namespace ge {
namespace {
ge::Status GetMagic(const OpDescPtr &op_desc, std::string &magic) {
  std::string json_string;
  GE_IF_BOOL_EXEC(AttrUtils::GetStr(op_desc, TVM_ATTR_NAME_MAGIC, json_string),
                  GELOGI("Get json_string of tvm_magic from op_desc."));

  if (json_string == "RT_DEV_BINARY_MAGIC_ELF_AICPU" || json_string == "RT_DEV_BINARY_MAGIC_ELF" ||
      json_string == "RT_DEV_BINARY_MAGIC_ELF_AIVEC" || json_string == "RT_DEV_BINARY_MAGIC_ELF_AICUBE") {
    magic = json_string;
  } else {
    GELOGE(PARAM_INVALID, "[Check][JsonStr]Attr:%s in op:%s(%s), value:%s check invalid", TVM_ATTR_NAME_MAGIC.c_str(),
           op_desc->GetName().c_str(), op_desc->GetType().c_str(), json_string.c_str());
    REPORT_INNER_ERR_MSG("E19999", "Attr:%s in op:%s(%s), value:%s check invalid", TVM_ATTR_NAME_MAGIC.c_str(),
                         op_desc->GetName().c_str(), op_desc->GetType().c_str(), json_string.c_str());
    return PARAM_INVALID;
  }

  return SUCCESS;
}

bool IsAllKernel(const ModelTaskType task_type) {
  return (task_type == ModelTaskType::MODEL_TASK_ALL_KERNEL) ||
         (task_type == ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL);
}
}  // namespace
Status KernelTaskCodeGenerator::GenBinRegisterCode(
    Om2CodePrinter &code_printer, const OpDescPtr &op_desc, const domi::TaskDef &task_def,
    std::unordered_map<std::string, std::string> &func_handle_var_names) {
  const auto &kernel_name = task_def.kernel().kernel_name();
  if (func_handle_var_names.find(kernel_name) != func_handle_var_names.end()) {
    return SUCCESS;
  }
  std::string magic;
  GE_CHK_STATUS_RET(GetMagic(op_desc, magic), "Magic value is invalid.");
  std::string func_handle_var_name = "op_kernel" + std::to_string(func_handle_var_names.size()) + "_func_handle";
  code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kBinRegister, "    rtFuncHandle " + func_handle_var_name + ";");
  auto kernel_file_name = Om2Utils::GetKernelNameWithExtension(kernel_name);
  code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kBinRegister,
                               "    APP_CHK_STATUS(AicoreRegisterKernel(" + func_handle_var_name + ", " + magic +
                                   ", \"" + kernel_name + "\", \"" + kernel_file_name + "\"));");
  func_handle_var_names[kernel_name] = func_handle_var_name;
  return SUCCESS;
}

Status KernelTaskCodeGenerator::GenArgsPreparationCode(
    Om2CodePrinter &code_printer, const OpDescPtr &op_desc, const domi::TaskDef &task_def,
    std::unordered_map<std::string, std::string> &func_handle_var_names) {
  const auto &kernel_name = task_def.kernel().kernel_name();
  GE_ASSERT_TRUE(func_handle_var_names.find(kernel_name) != func_handle_var_names.end());
  std::string task_info_var_name = Om2Utils::GetOpName(op_desc) + "_task_info";
  // TODO：其他的一些attrs要组装到config里面
  code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kArgsPreparation,
                               "    TaskInfo " + task_info_var_name + " = {" + func_handle_var_names[kernel_name] +
                                   ", " + std::to_string(task_def.kernel().block_dim()) + "};");
  code_printer.AddTaskCodeLine(
      TaskCodeSectionIndex::kArgsPreparation,
      "    args_table_.InsertTaskInfo(\"" + Om2Utils::GetOpName(op_desc) + "\", " + task_info_var_name + ");");
  return SUCCESS;
}

Status KernelTaskCodeGenerator::GenTaskDistributionCode(Om2CodePrinter &code_printer, const OpDescPtr &op_desc,
                                                        std::unordered_map<int64_t, std::string> &offset_to_varname) {
  const auto &input_offsets = op_desc->GetInputOffset();
  const auto &output_offsets = op_desc->GetOutputOffset();
  std::vector<std::string> input_var_names;
  for (size_t i = 0U; i < input_offsets.size(); ++i) {
    if (offset_to_varname.find(input_offsets[i]) != offset_to_varname.end()) {
      input_var_names.push_back(offset_to_varname[input_offsets[i]]);
      continue;
    }
    // TODO: 看一下是否可以改成dev_model_input_n_ptr
    std::string input_ptr_name = "dev_" + Om2Utils::GetOpName(op_desc) + "_input" + std::to_string(i) + "_ptr";
    code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kTaskDistribution,
                                 "    auto " + input_ptr_name + " = reinterpret_cast<void *>(dev_mem_base" +
                                     (input_offsets[i] == 0L ? "" : (" + " + std::to_string(input_offsets[i]))) + ");");
    input_var_names.push_back(input_ptr_name);
  }
  std::vector<std::string> output_var_names;
  for (size_t i = 0U; i < output_offsets.size(); ++i) {
    std::string output_ptr_name = "dev_" + Om2Utils::GetOpName(op_desc) + "_output" + std::to_string(i) + "_ptr";
    code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kTaskDistribution,
                                 "    auto " + output_ptr_name + " = reinterpret_cast<void *>(dev_mem_base" +
                                     (output_offsets[i] == 0L ? "" : (" + " + std::to_string(output_offsets[i]))) +
                                     ");");
    offset_to_varname[output_offsets[i]] = output_ptr_name;
    output_var_names.push_back(output_ptr_name);
  }
  std::stringstream call_launch_func_str;
  call_launch_func_str << "    APP_CHK_STATUS((kernel_task_info_distribute<" + std::to_string(input_offsets.size()) +
                              ", " + std::to_string(output_offsets.size()) + ">(\"" + Om2Utils::GetOpName(op_desc) + "\", {";
  for (size_t i = 0U; i < input_var_names.size(); i++) {
    if (i != 0U) {
      call_launch_func_str << ", ";
    }
    call_launch_func_str << input_var_names[i];
  }
  call_launch_func_str << "}, {";
  for (size_t i = 0U; i < output_var_names.size(); i++) {
    if (i != 0U) {
      call_launch_func_str << ", ";
    }
    call_launch_func_str << output_var_names[i];
  }
  call_launch_func_str << "}, args_table_, sink_stream_)));";
  code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kTaskDistribution, call_launch_func_str.str());

  return SUCCESS;
}

Status KernelTaskCodeGenerator::GenDistributionImplCode(Om2CodePrinter &code_printer) {
  code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kDistributionImpl, R"(
template <size_t N_IN, size_t N_OUT>
utor::Status kernel_task_info_distribute(const char *op_index, const std::array<TensorHandle, N_IN>& inputs, const std::array<TensorHandle, N_OUT>& outputs,
                                 ModelArgsTable &model_args_table, aclrtStream stream) {
  // 1. 获取 task_info
  auto task_info = model_args_table.GetTaskInfoByIndex(op_index);

  // 2. 构造 args_pack
  ArgsPack<N_IN, N_OUT> args_pack;
  std::copy(inputs.begin(), inputs.end(), args_pack.in);
  std::copy(outputs.begin(), outputs.end(), args_pack.out);

  // 3. 调用底层接口
  APP_CHK_RT_STATUS(
      rtsLaunchKernelWithHostArgs(
          task_info->func_handle,
          task_info->block_dim,
          stream,
          &task_info->rt_launch_config,
          static_cast<void*>(&args_pack),
          sizeof(args_pack),
          nullptr,
          0
      )
  );

  return utor::SUCCESS;
})");
  return SUCCESS;
}

int64_t KernelTaskCodeGenerator::ParseOpIndex(const domi::TaskDef &task_def) const {
  const auto task_type = static_cast<ModelTaskType>(task_def.type());
  domi::KernelContext context;
  if (!IsAllKernel(task_type)) {
    const domi::KernelDef &kernel_def = task_def.kernel();
    context = kernel_def.context();
  } else {
    const domi::KernelDefWithHandle &kernel_def = task_def.kernel_with_handle();
    context = kernel_def.context();
  }
  return static_cast<int64_t>(context.op_index());
}

REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_KERNEL, KernelTaskCodeGenerator);
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_ALL_KERNEL, KernelTaskCodeGenerator);
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_VECTOR_KERNEL, KernelTaskCodeGenerator);
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_VECTOR_ALL_KERNEL, KernelTaskCodeGenerator);
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_PREPROCESS_KERNEL, KernelTaskCodeGenerator);
}  // namespace ge