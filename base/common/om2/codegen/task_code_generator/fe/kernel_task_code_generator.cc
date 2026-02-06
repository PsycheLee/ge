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
#include "common/om2/codegen/om2_codegen_utils.h"
#include "common/ge_common/debug/ge_log.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "framework/common/taskdown_common.h"

namespace ge {
namespace {
constexpr uint32_t k2BitsMask = 0x00000003U;

inline std::string GetConfigString(const LaunchKernelConfig &cfg) {
  std::ostringstream oss;
  oss << "{" << static_cast<uint32_t>(cfg.schedule_mode) << "U, " << cfg.engineType << ", " << cfg.block_dim_offset
      << "U, " << (cfg.is_block_taks_prefetch ? "true" : "false") << ", " << (cfg.is_data_dump ? "true" : "false")
      << ", " << cfg.time_out << "U"
      << "}";
  return oss.str();
}
}  // namespace

Status KernelTaskCodeGenerator::GenTaskDistributionCode(TaskDistributionContext &context) {
  std::stringstream code_stream;
  const vector_bit_t &v_is_input_const = context.op_desc->GetIsInputConst();
  const auto &input_offsets = context.op_desc->GetInputOffset();
  const auto op_index = context.op_index;
  const auto &kernel_name = context.task_def.kernel().kernel_name();
  auto task_type = static_cast<ModelTaskType>(context.task_def.type());
  auto kernel_type = Om2CodegenUtils::IsAllKernel(task_type) ? context.task_def.kernel_with_handle().context().kernel_type()
                                                      : context.task_def.kernel().context().kernel_type();
  GE_ASSERT_TRUE(context.func_handle_indices.find(kernel_name) != context.func_handle_indices.end());
  code_stream << "  // " << Om2CodegenUtils::GetOpName(context.op_desc) << "\n";
  // aicore
  if (Om2CodegenUtils::IsAllKernel(task_type) || Om2CodegenUtils::IsAICoreKernel(static_cast<ccKernelType>(kernel_type))) {
    // gen inputs code
    std::vector<std::string> input_var_names;
    for (size_t i = 0U; i < context.op_desc->GetAllInputsSize(); ++i) {
      const GeTensorDescPtr tensor_desc = context.op_desc->MutableInputDesc(static_cast<uint32_t>(i));
      GE_IF_BOOL_EXEC(tensor_desc == nullptr,
                      GELOGD("Op: %s, Index: %zu, has no input", context.op_desc->GetName().c_str(), i);
                      continue);
      int64_t data_offset = input_offsets[i];
      std::string input_ptr_name;
      if ((i < v_is_input_const.size()) && v_is_input_const[i]) {
        GE_ASSERT_TRUE(context.weight_offset_to_varname.find(data_offset) != context.weight_offset_to_varname.end());
        input_ptr_name = context.weight_offset_to_varname[data_offset];
      } else {
        if (context.data_offset_to_varname.find(data_offset) != context.data_offset_to_varname.end()) {
          input_var_names.push_back(context.data_offset_to_varname[data_offset]);
          continue;
        }
        input_ptr_name = "op" + std::to_string(op_index) + "_input" + std::to_string(i);
        code_stream << "  auto " << input_ptr_name << " = GET_TENSOR_ADDR(total_dev_mem_ptr_, " << input_offsets[i]
                    << ");\n";
        context.data_offset_to_varname[data_offset] = input_ptr_name;
      }
      input_var_names.push_back(input_ptr_name);
    }

    // gen outputs code
    const auto &output_offsets = context.op_desc->GetOutputOffset();
    std::vector<std::string> output_var_names;
    for (size_t i = 0U; i < output_offsets.size(); ++i) {
      std::string output_ptr_name = "op" + std::to_string(op_index) + "_output" + std::to_string(i);
      code_stream << "  auto " << output_ptr_name << " = GET_TENSOR_ADDR(total_dev_mem_ptr_, " << output_offsets[i]
                  << ");\n";
      context.data_offset_to_varname[output_offsets[i]] = output_ptr_name;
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
    for (const auto &output_var_name : output_var_names) {
      io_tensor_handle_list << ", ";
      io_tensor_handle_list << output_var_name;
    }
    const std::string &cfg_holder_var_name = "op" + std::to_string(op_index) + "_cfg_holder";
    LaunchKernelParam param;
    AssembleLaunchKernelConfig(context.op_desc, context.task_def, param);
    code_stream << "  LaunchKernelCfgHolder " << cfg_holder_var_name << ";\n";
    code_stream << "  AssembleLaunchConfig(" << cfg_holder_var_name << ", " << GetConfigString(param.launch_config)
                << ");\n";
    // gen kernel launch code
    code_stream << "  OM2_CHK_STATUS((KernelTaskDistribute<" << input_offsets.size() << ", " << output_offsets.size()
                << ">({" << io_tensor_handle_list.str() << "}, func_handles_[" << context.func_handle_indices[kernel_name]
                << "], " << param.block_dim << ", stream_list_[" << param.stream_id << "], &" << cfg_holder_var_name
                << ".cfg)));\n";
  } else if () {
    // aicpu
  } else {
  }

  context.nodes.push_back(RAW_CODE_STMT(code_stream.str()));
  return SUCCESS;
}

Status KernelTaskCodeGenerator::GenDistributionImplCode(TaskDistributionImplContext &context) {
  std::stringstream code_stream;
  code_stream << R"(struct LaunchKernelCfgHolder {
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

aclError KernelTaskDistribute(ArgsInfo *args_info, aclrtFuncHandle func_handle, uint32_t block_dim, aclrtStream stream,
                              aclrtLaunchKernelCfg *config) {
  OM2_CHK_STATUS(args_info);
  OM2_CHK_STATUS(
     aclrtLaunchKernelWithHostArgs(
         func_handle,
         block_dim,
         stream,
         config,
         args_info->addr,
         args_info->size,
         nullptr,
         0
     )
  );
  return ACL_SUCCESS;
}

aclError AssembleAicpuArgs(uint8_t *ext_info, uint32_t ext_info_len, void *ext_info_mem_ptr, void *args_mem_ptr)
{
  std::unique_ptr<uint8_t[]> ext_info_ = std::make_unique<uint8_t[]>(ext_info_len);
  auto ret = memcpy_s(ext_info_.get(), ext_info_len, ext_info, ext_info_len);
  if (ret != 0) {
    return ACL_ERROR_FAILURE;
  }
  std::vector<AicpuShapeAndType *> input_shape_and_type;
  std::vector<AicpuShapeAndType *> output_shape_and_type_;
  uint32_t *update_addr_ = nullptr;
  input_shape_and_type.clear();
  output_shape_and_type_.clear();

  const auto ext_info_data = ext_info_.get();
  size_t offset = 0UL;
  while((offset + sizeof(AicpuExtInfo)) <= ext_info_len) {
    auto tmp_ext_info_data = PtrAdd(ext_info_data, ext_info_len, offset);
    auto &aicpu_ext_info = *(PtrToPtr<uint8_t, AicpuExtInfo>(tmp_ext_info_data));
    switch (aicpu_ext_info.infoType) {
      case FWK_ADPT_EXT_SHAPE_TYPE: {
        break;
      }
      case FWK_ADPT_EXT_INPUT_SHAPE: {
        const auto input = PtrToPtr<char, AicpuShapeAndType>(aicpu_ext_info.infoMsg);
        for (uint32_t index = 0U; index < ) {
        }
      }
    }
  }
  const auto aicpu_param_head = PtrToPtr<uint8_t, AicpuParamHead>(args_.data());
}

)";
  context.nodes.push_back(RAW_CODE_STMT(code_stream.str()));
  return SUCCESS;
}

int64_t KernelTaskCodeGenerator::ParseOpIndex(const domi::TaskDef &task_def) {
  const auto task_type = static_cast<ModelTaskType>(task_def.type());
  domi::KernelContext context;
  if (!Om2CodegenUtils::IsAllKernel(task_type)) {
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
  GELOGD("op %s has task type %u", op_desc->GetName().c_str(), task_def.type());
  if ((task_type == ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL) ||
      (task_type == ModelTaskType::MODEL_TASK_VECTOR_KERNEL)) {
    cfg.engineType = "ACL_RT_ENGINE_TYPE_AIV";
  }
  bool op_exec_never_timeout = false;
  if (AttrUtils::GetBool(op_desc, public_attr::OP_EXEC_NEVER_TIMEOUT, op_exec_never_timeout) && op_exec_never_timeout) {
    cfg.time_out = op_exec_never_timeout;
    GELOGI("op %s type %s set never timeout", op_desc->GetName().c_str(), op_desc->GetTypePtr());
  }
  if (Om2CodegenUtils::IsAllKernel(task_type)) {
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
    if (Om2CodegenUtils::IsAICoreKernel(kernel_type)) {  // 其他场景下，可能会从RunInfo中获取，待后续补齐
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