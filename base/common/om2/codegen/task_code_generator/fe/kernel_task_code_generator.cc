/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#include "kernel_task_code_generator.h"
#include "common/om2/codegen/code_generator_factory.h"
#include "common/checker.h"
#include "common/helper/om2/om2_utils.h"
#include "common/ge_common/debug/ge_log.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "framework/common/taskdown_common.h"

namespace ge {
namespace {
constexpr uint32_t k2BitsMask = 0x00000003U;
bool IsAllKernel(const ModelTaskType task_type) {
 return (task_type == ModelTaskType::MODEL_TASK_ALL_KERNEL) ||
        (task_type == ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL);
}

bool IsAICoreKernel(const ge::ccKernelType kernel_type) {
 static std::set<ge::ccKernelType> aicore_kernel_type{ge::ccKernelType::TE, ge::ccKernelType::MIX_AICORE,
                                                      ge::ccKernelType::MIX_VECTOR_CORE};
 return aicore_kernel_type.count(kernel_type) > 0UL;
}

inline std::string GetConfigString(const LaunchKernelConfig &cfg) {
 std::ostringstream oss;
 oss << "{" << static_cast<uint32_t>(cfg.schedule_mode) << "U, " << cfg.engineType << ", " << cfg.block_dim_offset
     << "U, " << (cfg.is_block_taks_prefetch ? "true" : "false") << ", " << (cfg.is_data_dump ? "true" : "false")
     << ", " << cfg.time_out << "U" << "}";
 return oss.str();
}
}  // namespace
Status KernelTaskCodeGenerator::GenBinRegisterCode(
   Om2CodePrinter &code_printer, const OpDescPtr &op_desc, const domi::TaskDef &task_def,
   std::unordered_map<std::string, uint32_t> &func_handle_indices) {
 const auto &kernel_name = task_def.kernel().kernel_name();
 if (func_handle_indices.find(kernel_name) != func_handle_indices.end()) {
   return SUCCESS;
 }
 std::string magic;
 GE_CHK_STATUS_RET(Om2Utils::GetMagic(op_desc, magic), "Magic value is invalid.");
 auto kernel_file_name = Om2Utils::GetKernelNameWithExtension(kernel_name);
 uint32_t func_handle_index = func_handle_indices.size();
 code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kBinRegister,
                              "  OM2_CHK_STATUS(RegisterAicoreKernel(bin_handles_[" +
                                  std::to_string(func_handle_index) + "], func_handles_[" +
                                  std::to_string(func_handle_index) + "], {" + magic + ", \"" + kernel_name +
                                  "\", \"" + kernel_file_name + "\"}, bin_info_map_));");
 func_handle_indices[kernel_name] = func_handle_index;
 return SUCCESS;
}

Status KernelTaskCodeGenerator::GenTaskDistributionCode(
   Om2CodePrinter &code_printer, const OpDescPtr &op_desc, const domi::TaskDef &task_def,
   std::unordered_map<int64_t, std::string> &data_offset_to_varname,
   std::unordered_map<int64_t, std::string> &weight_offset_to_varname,
   std::unordered_map<std::string, uint32_t> &func_handle_indices) {
 const vector_bit_t &v_is_input_const = op_desc->GetIsInputConst();
 const auto &input_offsets = op_desc->GetInputOffset();
 const auto &op_index = ParseOpIndex(task_def);
 const auto &kernel_name = task_def.kernel().kernel_name();
 GE_ASSERT_TRUE(func_handle_indices.find(kernel_name) != func_handle_indices.end());
 code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kTaskDistribution, ("  // " + Om2Utils::GetOpName(op_desc)));

 // gen inputs code
 std::vector<std::string> input_var_names;
 for (size_t i = 0U; i < op_desc->GetAllInputsSize(); ++i) {
   const GeTensorDescPtr tensor_desc = op_desc->MutableInputDesc(static_cast<uint32_t>(i));
   GE_IF_BOOL_EXEC(tensor_desc == nullptr, GELOGD("Op: %s, Index: %zu, has no input", op_desc->GetName().c_str(), i);
                   continue);
   int64_t data_offset = 0L;
   data_offset = input_offsets[i];
   std::string input_ptr_name;
   if ((i < v_is_input_const.size()) && v_is_input_const[i]) {
     if (weight_offset_to_varname.find(data_offset) != weight_offset_to_varname.end()) {
       input_var_names.push_back(weight_offset_to_varname[data_offset]);
       continue;
     }
     input_ptr_name = "const_" + std::to_string(weight_offset_to_varname.size());
     code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kModelConst,
                                  "  auto " + input_ptr_name + " = GET_TENSOR_ADDR(total_weight_mem_ptr_, " +
                                      std::to_string(input_offsets[i]) + ");");
     weight_offset_to_varname[data_offset] = input_ptr_name;
   } else {
     if (data_offset_to_varname.find(data_offset) != data_offset_to_varname.end()) {
       input_var_names.push_back(data_offset_to_varname[data_offset]);
       continue;
     }
     input_ptr_name = "op" + std::to_string(op_index) + "_input" + std::to_string(i);
     code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kTaskDistribution,
                                  "  auto " + input_ptr_name + " = GET_TENSOR_ADDR(total_dev_mem_ptr_, " +
                                      std::to_string(input_offsets[i]) + ");");
     data_offset_to_varname[data_offset] = input_ptr_name;
   }
   input_var_names.push_back(input_ptr_name);
 }

 // gen outputs code
 const auto &output_offsets = op_desc->GetOutputOffset();
 std::vector<std::string> output_var_names;
 for (size_t i = 0U; i < output_offsets.size(); ++i) {
   std::string output_ptr_name = "op" + std::to_string(op_index) + "_output" + std::to_string(i);
   code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kTaskDistribution,
                                "  auto " + output_ptr_name + " = GET_TENSOR_ADDR(total_dev_mem_ptr_, " +
                                    std::to_string(output_offsets[i]) + ");");
   data_offset_to_varname[output_offsets[i]] = output_ptr_name;
   output_var_names.push_back(output_ptr_name);
 }

 // gather params
 std::stringstream io_tensor_handle_list;
 for (size_t i = 0U; i < input_var_names.size(); i++) {
   if (i != 0U) {
     io_tensor_handle_list << ", ";
   }
   io_tensor_handle_list << input_var_names[i];
 }
 for (const auto & output_var_name : output_var_names) {
   io_tensor_handle_list << ", ";
   io_tensor_handle_list << output_var_name;
 }
 const std::string &cfg_holder_var_name = "op" + std::to_string(op_index) + "_cfg_holder";
 LaunchKernelParam param;
 AssembleLaunchKernelConfig(op_desc, task_def, param);
 code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kTaskDistribution,
                              "  LaunchKernelCfgHolder " + cfg_holder_var_name + ";");
 code_printer.AddTaskCodeLine(
     TaskCodeSectionIndex::kTaskDistribution,
     "  AssembleLaunchConfig(" + cfg_holder_var_name + ", " + GetConfigString(param.launch_config) + ");");
 // gen kernel launch code
 std::stringstream call_launch_func_str;
 call_launch_func_str << "  OM2_CHK_STATUS((KernelTaskDistribute<" << input_offsets.size() << ", "
                      << output_offsets.size() << ">({" << io_tensor_handle_list.str() << "}, func_handles_["
                      << func_handle_indices[kernel_name] << "], " << param.block_dim << ", stream_list_["
                      << param.stream_id << "], &" << cfg_holder_var_name << ".cfg)));";
 code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kTaskDistribution, call_launch_func_str.str());

 return SUCCESS;
}

Status KernelTaskCodeGenerator::GenDistributionImplCode(Om2CodePrinter &code_printer) {
 code_printer.AddTaskCodeLine(TaskCodeSectionIndex::kDistributionImpl, R"(struct LaunchKernelCfgHolder {
 aclrtLaunchKernelCfg cfg{};
 aclrtLaunchKernelAttr attrs[max_launch_cfg_num];
};

struct LaunchKernelConfig {
 uint8_t schedule_mode{0U};
 aclrtEngineType engine_type{ACL_RT_ENGINE_TYPE_AIC};
 uint32_t block_dim_offset{0U};
 bool is_block_task_prefetch{false};
 bool is_data_dump{false};
 uint16_t time_out{0U};
 uint32_t local_memory_size{0U};
};

void AssembleLaunchConfig(LaunchKernelCfgHolder &holder, const LaunchKernelConfig &launch_config) {
 size_t actual_cfg_num = 0UL;
 holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_SCHEM_MODE;
 holder.attrs[actual_cfg_num].value.schemMode = launch_config.schedule_mode;
 actual_cfg_num++;
 holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_ENGINE_TYPE;
 holder.attrs[actual_cfg_num].value.engineType = launch_config.engine_type;
 actual_cfg_num++;
 holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_BLOCKDIM_OFFSET;
 holder.attrs[actual_cfg_num].value.blockDimOffset = launch_config.block_dim_offset;
 actual_cfg_num++;
 holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_BLOCK_TASK_PREFETCH;
 holder.attrs[actual_cfg_num].value.isBlockTaskPrefetch =
     static_cast<uint8_t>(launch_config.is_block_task_prefetch);
 actual_cfg_num++;
 holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_DATA_DUMP;
 holder.attrs[actual_cfg_num].value.isDataDump = static_cast<uint8_t>(launch_config.is_data_dump);
 actual_cfg_num++;
 holder.attrs[actual_cfg_num].id = ACL_RT_LAUNCH_KERNEL_ATTR_TIMEOUT;
 holder.attrs[actual_cfg_num].value.timeout = launch_config.time_out;
 actual_cfg_num++;
 holder.cfg.attrs = &holder.attrs[0];
 holder.cfg.numAttrs = actual_cfg_num;
}

template <size_t N_IN, size_t N_OUT>
aclError KernelTaskDistribute(std::array<GeTensorHandle, N_IN + N_OUT>&& io_tensor_handles,
                                    aclrtFuncHandle func_handle, uint32_t block_dim, aclrtStream stream, aclrtLaunchKernelCfg *config) {
 OM2_CHK_STATUS(
     aclrtLaunchKernelWithHostArgs(
         func_handle,
         block_dim,
         stream,
         config,
         io_tensor_handles.data(),
         sizeof(io_tensor_handles),
         nullptr,
         0
     )
 );
 return ACL_SUCCESS;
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

void KernelTaskCodeGenerator::AssembleLaunchKernelConfig(const OpDescPtr &op_desc, const domi::TaskDef &task_def,
                                                        LaunchKernelParam &launch_param) {
 const auto task_type = static_cast<ModelTaskType>(task_def.type());
 launch_param.stream_id = task_def.stream_id();
 auto &cfg = launch_param.launch_config;
 GELOGE(0, "op %s has task type %u", op_desc->GetName().c_str(), task_def.type());
 if ((task_type == ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL) ||
     (task_type == ModelTaskType::MODEL_TASK_VECTOR_KERNEL)) {
   cfg.engineType = "ACL_RT_ENGINE_TYPE_AIV";
 }
 bool op_exec_never_timeout = false;
 if (AttrUtils::GetBool(op_desc, public_attr::OP_EXEC_NEVER_TIMEOUT, op_exec_never_timeout) && op_exec_never_timeout) {
   cfg.time_out = op_exec_never_timeout;
   GELOGI("op %s type %s set nevet timeout", op_desc->GetName().c_str(), op_desc->GetTypePtr());
 }
 if (IsAllKernel(task_type)) {
   const auto &kernel_def = task_def.kernel_with_handle();
   cfg.block_dim_offset = kernel_def.block_dim_offset();
   cfg.is_block_taks_prefetch = kernel_def.is_block_task_prefetch();
   launch_param.block_dim = kernel_def.block_dim() == 0U ? 1U : kernel_def.block_dim();
   cfg.schedule_mode = static_cast<uint8_t>(kernel_def.schedule_mode() & k2BitsMask);
   // soft sync op场景tiling
 } else {
   const auto &kernel_def = task_def.kernel();
   cfg.block_dim_offset = kernel_def.block_dim_offset();
   cfg.is_block_taks_prefetch = kernel_def.is_block_task_prefetch();
   launch_param.block_dim = kernel_def.block_dim() == 0U ? 1U : kernel_def.block_dim();
   auto kernel_type = static_cast<ccKernelType>(kernel_def.context().kernel_type());
   if (IsAICoreKernel(kernel_type)) { // 其他场景下，可能会从RunInfo中获取，待后续补齐
     cfg.schedule_mode = static_cast<uint8_t>(kernel_def.schedule_mode() & k2BitsMask);
   }
 }
}

REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_KERNEL, KernelTaskCodeGenerator);
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_ALL_KERNEL, KernelTaskCodeGenerator);
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_VECTOR_KERNEL, KernelTaskCodeGenerator);
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_VECTOR_ALL_KERNEL, KernelTaskCodeGenerator);
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_PREPROCESS_KERNEL, KernelTaskCodeGenerator);
}  // namespace ge