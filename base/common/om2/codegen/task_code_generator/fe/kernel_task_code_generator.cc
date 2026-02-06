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
const std::string kAllShapeInAicpu = "_AllShape";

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
  static int32_t args_index = 0;
  std::stringstream code_stream;
  const vector_bit_t &v_is_input_const = context.op_desc->GetIsInputConst();
  const auto &input_offsets = context.op_desc->GetInputOffset();
  const auto op_index = context.op_index;
  const auto &kernel_name = context.task_def.kernel().kernel_name();
<<<<<<< HEAD
  GE_ASSERT_TRUE(context.func_handle_indices.find(kernel_name) != context.func_handle_indices.end());
  code_stream << "  // " << context.op_desc->GetName() << "\n";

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
=======
  auto task_type = static_cast<ModelTaskType>(context.task_def.type());
  auto kernel_type = Om2CodegenUtils::IsAllKernel(task_type) ? context.task_def.kernel_with_handle().context().kernel_type()
                                                      : context.task_def.kernel().context().kernel_type();
  code_stream << "  // " << Om2CodegenUtils::GetOpName(context.op_desc) << "\n";
  // aicore
  if (Om2CodegenUtils::IsAllKernel(task_type) || Om2CodegenUtils::IsAICoreKernel(static_cast<ccKernelType>(kernel_type))) {
    // gen inputs code
    GE_ASSERT_TRUE(context.func_handle_indices.find(kernel_name) != context.func_handle_indices.end());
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
>>>>>>> codegen support aicpu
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
  } else if (static_cast<ccKernelType>(kernel_type) == ge::ccKernelType::AI_CPU) {
    // aicpu
    std::string op_type = context.op_desc->GetType();
    std::string aicpu_kernel_sign = op_type + kernel_name;
    GE_ASSERT_TRUE(context.func_handle_indices.find(aicpu_kernel_sign) != context.func_handle_indices.end());
    
    const std::string &cfg_holder_var_name = "op" + std::to_string(op_index) + "_cfg_holder";
    LaunchKernelParam param;
    AssembleLaunchKernelConfig(context.op_desc, context.task_def, param);
    code_stream << "  LaunchKernelCfgHolder " << cfg_holder_var_name << ";\n";
    code_stream << "  AssembleLaunchConfig(" << cfg_holder_var_name << ", " << GetConfigString(param.launch_config)
                << ");\n";
    code_stream << "  OM2_CHK_STATUS((KernelTaskDistribute(com2ArgsTable.GetHostArgs(" << args_index << "), func_handles_[" << context.func_handle_indices[kernel_name]
                << "], " << param.block_dim << ", stream_list_[" << param.stream_id << "], &" << cfg_holder_var_name
                << ".cfg)));\n";
  }

  context.nodes.push_back(RAW_CODE_STMT(code_stream.str()));
  args_index++;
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
)";
  context.nodes.push_back(RAW_CODE_STMT(code_stream.str()));
  return SUCCESS;
}

Status KernelTaskCodeGenerator::GenArgsCode(TaskArgsContext &context) {
  std::stringstream code_stream;
  auto task_type = static_cast<ModelTaskType>(context.task_def.type());
  auto kernel_type = Om2CodegenUtils::IsAllKernel(task_type) ? context.task_def.kernel_with_handle().context().kernel_type()
                                                      : context.task_def.kernel().context().kernel_type();
  if (Om2CodegenUtils::IsAllKernel(task_type) || Om2CodegenUtils::IsAICoreKernel(static_cast<ccKernelType>(kernel_type))) {
    
  } else if (static_cast<ccKernelType>(kernel_type) == ge::ccKernelType::AI_CPU) {
    auto args = context.task_def.kernel().args();
    auto ext_info = context.task_def.kernel().kernel_ext_info();
    auto args_size = context.task_def.kernel().args_size();
    auto ext_info_size = context.task_def.kernel().kernel_ext_info_size();
    auto op_name = Om2CodegenUtils::GetOpName(context.op_desc);
    size_t input_size = context.op_desc->GetAllInputsSize();
    size_t output_size = context.op_desc->GetAllOutputsDescSize();
    const auto &input_offsets = context.op_desc->GetInputOffset();
    const auto &output_offsets = context.op_desc->GetOutputOffset();

    int32_t session_info_offset = -1;

    auto ret = InitAicpuTaskExtInfo(reinterpret_cast<uint8_t *>(ext_info.data()), ext_info_size, context.op_desc, context.task_def, session_info_offset);
    if (ret != SUCCESS) {
      GELOGW("InitAicpuTaskExtInfo failed.");
      return ret;
    }
    EMIT_CODE(code_stream, "  uint8_t *" + op_name + "_args = \"" + args.c_str() + "\";");
    EMIT_CODE(code_stream, "  uint8_t *" + op_name + "_ext_info = \"" + ext_info.c_str() + "\";");
    EMIT_CODE(code_stream, "  std::vector<uint64_t> " + op_name + "_io_addr = {");
    for (size_t inputIndex = 0; inputIndex < input_size; inputIndex++) {
      EMIT_CODE(code_stream, "            PtrToValue(GET_TENSOR_ADDR(mem_base, "
                              + std::to_string(input_offsets[inputIndex]) +")),");
    }
    for (size_t outputIndex = 0; outputIndex < output_size; outputIndex++) {
      EMIT_CODE(code_stream, "            PtrToValue(GET_TENSOR_ADDR(mem_base, "
                              + std::to_string(output_offsets[outputIndex]) +")),");
    }
    EMIT_CODE(code_stream, "  };");
    EMIT_CODE(code_stream, "  AssembleAicpuExtInfo("+ op_name +"_ext_info, "+ std::to_string(ext_info_size) + ", " + std::to_string(session_info_offset)
                           + ", session_id, kernel_id, &(dev_ext_info_mem_ptrs_[" + std::to_string(context.aicpu_task_index) + "]));");
    EMIT_CODE(code_stream, "  AssembleAicpuArgs("+ op_name +"_args, " + std::to_string(args_size) +
                           ", &(dev_ext_info_mem_ptrs_[" + std::to_string(context.aicpu_task_index) + "]), "
                           + std::to_string(ext_info_size) + ", " + op_name + "_io_addr, &(host_args_[" + std::to_string(context.args_offset) + "]));");
  } else {
    
  }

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

Status KernelTaskCodeGenerator::UpdateShapeAndType(const std::vector<int64_t> &dims, const DataType data_type,
                                                   AicpuShapeAndType &shape_and_type) const {
  const auto dim_num = dims.size();
  if (dim_num > aicpu::FWKAdapter::kMaxShapeDims) {
    return ACL_ERROR_GE_PARAM_INVALID;
  }

  size_t index = 0U;
  for (; index < dim_num; ++index) {
    shape_and_type.dims[index] = dims[index];
  }
  if (index < aicpu::FWKAdapter::kMaxShapeDims) {
    shape_and_type.dims[index] = kDimEndFlag;
  }

  shape_and_type.type = static_cast<int32_t>(data_type);
  return SUCCESS;
}

Status KernelTaskCodeGenerator::UpdateShapeAndType(const GeShape &shape, const DataType data_type,
                                               AicpuShapeAndType *const shape_and_type) {
  static_cast<void>(data_type);
  const auto dim_num = shape.GetDimNum();
  if (dim_num > aicpu::FWKAdapter::kMaxShapeDims) {
    GELOGE(ACL_ERROR_GE_PARAM_INVALID,
           "[Check][DimNum]Update shape and type failed, as dim_num %zu is over max shape dims %u.",
           dim_num, aicpu::FWKAdapter::kMaxShapeDims);
    REPORT_INNER_ERR_MSG("E19999", "Update shape and type failed, as dim_num %zu is over max shape dims %u.",
                       dim_num, aicpu::FWKAdapter::kMaxShapeDims);
    return ACL_ERROR_GE_PARAM_INVALID;
  }
  size_t index = 0U;
  for (; index < dim_num; ++index) {
    shape_and_type->dims[index] = shape.GetDim(index);
  }
  if (index < aicpu::FWKAdapter::kMaxShapeDims) {
    shape_and_type->dims[index] = kDimEndFlag;
  }

  // now only support update shape, type is not support
  return SUCCESS;
}


Status KernelTaskCodeGenerator::InitAicpuTaskExtInfo(uint8_t *ext_info, size_t ext_info_len, const OpDescPtr op_desc, const domi::TaskDef &task_def, int32_t &session_info_offset) {
  (void)task_def;
  std::string node_name = op_desc->GetName();
  const uint32_t num_inputs = static_cast<uint32_t>(op_desc->GetInputsSize());
  const uint32_t num_outputs = static_cast<uint32_t>(op_desc->GetOutputsSize());

  std::vector<AicpuShapeAndType *> input_shape_and_type;
  std::vector<AicpuShapeAndType *> output_shape_and_type;
  input_shape_and_type.clear();
  output_shape_and_type.clear();

  bool all_shape = false;
  (void)AttrUtils::GetBool(op_desc, kAllShapeInAicpu, all_shape);

  size_t offset = 0UL;
  while ((offset + sizeof(AicpuExtInfo)) <= ext_info_len) {
    auto tmp_ext_info_data = PtrAdd(ext_info, ext_info_len, offset);
    GE_CHECK_NOTNULL(tmp_ext_info_data);
    auto &aicpu_ext_info = *(reinterpret_cast<AicpuExtInfo *>(tmp_ext_info_data));
    GELOGD("Ext infoType=%d, infoLen=%u.", aicpu_ext_info.infoType, aicpu_ext_info.infoLen);
    switch (aicpu_ext_info.infoType) {
      case aicpu::FWKAdapter::FWK_ADPT_EXT_INPUT_SHAPE: {
        GE_IF_BOOL_EXEC(aicpu_ext_info.infoLen != (num_inputs * sizeof(AicpuShapeAndType)),
                  REPORT_INNER_ERR_MSG("E19999", "Node[%s] parse ext input shape failed as infoLen must be "
                                     "input_num[%u]*sizeof(ShapeAndType)[%zu] but %u.",
                                     node_name.c_str(), num_inputs, sizeof(AicpuShapeAndType),
                                     aicpu_ext_info.infoLen);
                  GELOGE(ACL_ERROR_GE_PARAM_INVALID,
                         "[Check][DataLen]Node[%s] parse ext input shape failed as infoLen must be "
                         "input_num[%u]*sizeof(ShapeAndType)[%zu] but %u.",
                         node_name.c_str(), num_inputs, sizeof(AicpuShapeAndType), aicpu_ext_info.infoLen);
                  return ACL_ERROR_GE_PARAM_INVALID;);

        const auto input = reinterpret_cast<AicpuShapeAndType *>(aicpu_ext_info.infoMsg);
        if (all_shape) {
          for (uint32_t i = 0U; i < num_inputs; ++i) {
            input_shape_and_type.emplace_back(PtrAdd<AicpuShapeAndType>(input, static_cast<size_t>(num_inputs),
                                                                        static_cast<size_t>(i)));
            const auto input_desc = op_desc->MutableInputDesc(i);
            GE_CHECK_NOTNULL(input_desc);
            const auto &shape = input_desc->GetShape();
            GE_CHK_STATUS_RET(UpdateShapeAndType(shape, input_desc->GetDataType(),
                                       input_shape_and_type[static_cast<size_t>(i)]),
                    "[Update][ShapeAndType] failed, Node[%s] input[%u] .",
                    node_name.c_str(), i);
          }
        }
        GELOGI("Node[%s] parse ext input shape success infoLen=%u.", node_name.c_str(), aicpu_ext_info.infoLen);
        break;
      }
      case aicpu::FWKAdapter::FWK_ADPT_EXT_OUTPUT_SHAPE:{
        GE_IF_BOOL_EXEC(aicpu_ext_info.infoLen != (num_outputs * sizeof(AicpuShapeAndType)),
                        REPORT_INNER_ERR_MSG("E19999", "Node[%s] parse ext output shape failed as infoLen must be "
                                          "output_num[%u]*sizeof(ShapeAndType)[%zu] but %u.",
                                          node_name.c_str(), num_outputs, sizeof(AicpuShapeAndType),
                                          aicpu_ext_info.infoLen);
                        GELOGE(ACL_ERROR_GE_PARAM_INVALID,
                              "[Check][DataLen]Node[%s] parse ext output shape failed as infoLen must be "
                              "output_num[%u]*sizeof(ShapeAndType)[%zu] but %u.",
                              node_name.c_str(), num_outputs, sizeof(AicpuShapeAndType), aicpu_ext_info.infoLen);
                        return ACL_ERROR_GE_PARAM_INVALID;);

        const auto output = reinterpret_cast<AicpuShapeAndType *>(aicpu_ext_info.infoMsg);
        if (all_shape) {
          for (uint32_t i = 0U; i < num_outputs; ++i) {
            output_shape_and_type.emplace_back(PtrAdd<AicpuShapeAndType>(output, static_cast<size_t>(num_outputs),
                                                                        static_cast<size_t>(i)));
            const auto output_desc = op_desc->MutableOutputDesc(i);
            GE_CHECK_NOTNULL(output_desc);
            const auto &shape = output_desc->GetShape();
            GE_CHK_STATUS_RET(UpdateShapeAndType(shape, output_desc->GetDataType(),
                                       output_shape_and_type[static_cast<size_t>(i)]),
                    "[Update][ShapeAndType] failed, Node[%s] input[%u] .", node_name.c_str(), i);
          }
        }
        GELOGI("Node[%s] parse ext output shape success infoLen=%u.", node_name.c_str(), aicpu_ext_info.infoLen);
        break;
      }
      case aicpu::FWKAdapter::FWK_ADPT_EXT_SESSION_INFO:
        session_info_offset = offset + 8;
        break;
      case aicpu::FWKAdapter::FWK_ADPT_EXT_BITMAP: {
        GE_IF_BOOL_EXEC(aicpu_ext_info.infoLen != sizeof(uint64_t),
                        REPORT_INNER_ERR_MSG("E19999",
                                          "Node[%s] parse bit_map info failed as infoLen must be %zu but %u.",
                                          node_name.c_str(), sizeof(uint64_t), aicpu_ext_info.infoLen);
                        GELOGE(PARAM_INVALID,
                              "[Check][DataLen]Node[%s] parse bit_map info failed as infoLen must be %zu but %u.",
                              node_name.c_str(), sizeof(uint64_t), aicpu_ext_info.infoLen);
                        return PARAM_INVALID;);

        uint64_t *bit_map = reinterpret_cast<uint64_t *>(aicpu_ext_info.infoMsg);
        *(bit_map) |= 1UL;
        GELOGI("Node[%s] bit_map info success infoLen=%u, value = %lu.", node_name.c_str(), aicpu_ext_info.infoLen, *(bit_map));
        break;
      }
      default:
        GELOGD("Node[%s] ignore infoType=%d, infoLen=%u.",
               node_name.c_str(), aicpu_ext_info.infoType, aicpu_ext_info.infoLen);
        break;
    }
    offset += sizeof(AicpuExtInfo);
    offset += aicpu_ext_info.infoLen;
  }

  GE_IF_BOOL_EXEC(offset != ext_info_len,
                  REPORT_INNER_ERR_MSG("E19999", "Node[%s] ext_info format error, parse not reach end,"
                                     "offset=%zu, ext_info_len=%zu.", node_name.c_str(), offset, ext_info_len);
                  GELOGE(ACL_ERROR_GE_PARAM_INVALID, "[Check][Size]Node[%s] ext_info format error,"
                         "parse not reach end, offset=%zu, ext_info_len=%zu.",
                         node_name.c_str(), offset, ext_info_len);
                  return ACL_ERROR_GE_PARAM_INVALID;);
  GELOGI("Node[%s] parse ext info end.", node_name.c_str());
  return SUCCESS;
}

REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_KERNEL, KernelTaskCodeGenerator);
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_ALL_KERNEL, KernelTaskCodeGenerator);
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_VECTOR_KERNEL, KernelTaskCodeGenerator);
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_VECTOR_ALL_KERNEL, KernelTaskCodeGenerator);
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_PREPROCESS_KERNEL, KernelTaskCodeGenerator);
}  // namespace ge