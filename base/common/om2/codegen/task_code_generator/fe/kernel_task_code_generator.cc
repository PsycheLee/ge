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
#include "common/ge_common/debug/ge_log.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "common/math/math_util.h"
#include "graph/args_format_desc.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "framework/common/types.h"


namespace ge {
namespace {
constexpr uint32_t k2BitsMask = 0x00000003U;
const std::string kAllShapeInAicpu = "_AllShape";
constexpr int64_t kDefaultDimInfo = 0x100000001;
constexpr uint64_t kDefaultShapeNum = 0x100000000U;
const std::string kWspUnfoldedMode = "unfolded";
const std::string kWspFoldedMode = "folded";
const std::string kAttrNameAtomicWspMode = "wspMode";
constexpr char_t const *kMaxTilingSize = "op_para_size";
constexpr char_t const *kMaxAtomicCleanTilingSize = "atomic_op_para_size";
constexpr uint32_t kUBAlignedLen = 32U;
constexpr uint64_t kSessionScopeMemoryMask = 0x100000000UL;
constexpr int32_t kSessionNoReuse = 1;

inline std::string GetConfigString(const LaunchKernelConfig &cfg) {
  std::ostringstream oss;
  oss << "{" << static_cast<uint32_t>(cfg.schedule_mode) << "U, " << cfg.engineType << ", " << cfg.block_dim_offset
      << "U, " << (cfg.is_block_taks_prefetch ? "true" : "false") << ", " << (cfg.is_data_dump ? "true" : "false")
      << ", " << cfg.time_out << "U"
      << "}";
  return oss.str();
}

void AppendShapeDesc(const ge::GeTensorDesc &tensor_desc, std::vector<int64_t> &shape_infos) {
  const auto &shape = tensor_desc.GetShape();
  if (shape.IsScalar()) {
    shape_infos.push_back(kDefaultDimInfo);
    shape_infos.push_back(0x1);  // shape value [1]
  } else {
    uint64_t dim_info{kDefaultShapeNum};
    dim_info |= (static_cast<uint64_t>(shape.GetDimNum()));
    shape_infos.push_back(static_cast<int64_t>(dim_info));
    for (const int64_t dim : shape.GetDims()) {
      shape_infos.push_back(dim);
    }
  }
}

bool IsWspAddrFolded(const OpDescPtr &op_desc) {
  std::string wsp_mode = kWspUnfoldedMode;
  return ge::AttrUtils::GetStr(op_desc, kAttrNameAtomicWspMode, wsp_mode) && (wsp_mode == kWspFoldedMode);
}

uint64_t GetWorkspaceMemTypeByPriority(const bool is_p2p_memory, const bool is_l1_memory, const bool is_ub_memory,
                                       const bool session_scope_memory) {
  if (is_p2p_memory) {
    return RT_MEMORY_P2P_DDR;
  }
  if (is_l1_memory) {
    return RT_MEMORY_L1;
  }
  if (is_ub_memory) {
    return kRtMemoryUB;
  }
  if (session_scope_memory) {
    return kSessionScopeMemoryMask | RT_MEMORY_HBM;
  }
  return RT_MEMORY_HBM;
}

bool ValidateMemRange(const ConstOpDescPtr &op_desc, const uint64_t total_size, const int64_t offset,
                      const int64_t size) {
  if (CheckInt64AddOverflow(offset, size) != SUCCESS) {
    GELOGE(PARAM_INVALID, "Int64 %" PRId64 " and %" PRId64 " addition can result in overflow!", offset, size);
    return false;
  }
  const int64_t mem_range = offset + size;
  if (total_size < static_cast<uint64_t>(mem_range)) {
    REPORT_INNER_ERR_MSG("E19999", "Node:%s(%s) memory out of range, offset:%" PRId64 ", size:"
                       "%" PRId64 ", exceed total size:%" PRIu64 ".", op_desc->GetName().c_str(),
                       op_desc->GetType().c_str(), offset, size, total_size);
    GELOGE(OUT_OF_MEMORY, "[Check][Param]Node:%s(%s) memory out of range, offset:%" PRId64
           ", size:%" PRId64 ", exceed total size:%" PRIu64 ".",
           op_desc->GetName().c_str(), op_desc->GetType().c_str(), offset, size, total_size);
    return false;
  }
  return true;
}

std::string GenShapeData(const std::vector<int64_t>& shape) {
  std::ostringstream oss;
  oss << "{";
  for (size_t i = 0; i < shape.size(); ++i) {
    oss << shape[i];
    if (i + 1 != shape.size()) {
      oss << ", ";
    }
  }
  oss << "}";
  return oss.str();
}
}  // namespace

Status KernelTaskCodeGenerator::GenTaskDistributionCode(TaskDistributionContext &context) {
  static int32_t args_index = 0;
  std::stringstream code_stream;
  const auto op_index = context.op_index;
  const auto &kernel_name = context.task_def.kernel().kernel_name();
  auto task_type = static_cast<ModelTaskType>(context.task_def.type());
  auto kernel_type = Om2CodegenUtils::IsAllKernel(task_type) ? context.task_def.kernel_with_handle().context().kernel_type()
                                                      : context.task_def.kernel().context().kernel_type();
  context.nodes.push_back(RAW_CODE_STMT(
    "  // ============================= " + Om2CodegenUtils::GetOpName(context.op_desc)
    + " ==============================="));
  GE_ASSERT_SUCCESS(GenArgsCode(context));
  std::stringstream args_var_names;
  for (const auto & args_addr_node : args_addr_nodes_) {
    (void) context.nodes.insert(context.nodes.cend(), args_addr_node.nodes.cbegin(), args_addr_node.nodes.cend());
    if (!args_var_names.str().empty()) {
      args_var_names << ", ";
    }
    args_var_names << args_addr_node.var_name;
  }
  // aicore
  if (Om2CodegenUtils::IsAllKernel(task_type) || Om2CodegenUtils::IsAICoreKernel(static_cast<ccKernelType>(kernel_type))) {
    GE_ASSERT_TRUE(context.func_handle_indices.find(kernel_name) != context.func_handle_indices.end());
    const std::string &cfg_holder_var_name = "op" + std::to_string(op_index) + "_cfg_holder";
    LaunchKernelParam param;
    AssembleLaunchKernelConfig(context.op_desc, context.task_def, param);
    code_stream << "  LaunchKernelCfgHolder " << cfg_holder_var_name << ";\n";
    code_stream << "  AssembleLaunchConfig(" << cfg_holder_var_name << ", " << GetConfigString(param.launch_config)
                << ");\n";
    // gen kernel launch code
    code_stream << "  OM2_CHK_STATUS((KernelTaskDistribute(FlattenHostArgs(" + args_var_names.str() +
        "), args_table_.GetArgsInfo(" << args_index
        << "), func_handles_[" << context.func_handle_indices[kernel_name] << "], " << param.block_dim
        << ", stream_list_[" << param.stream_id << "], &" << cfg_holder_var_name << ".cfg)));\n";
  } else if (static_cast<ccKernelType>(kernel_type) == ge::ccKernelType::AI_CPU) {
    // aicpu
    std::string op_type = context.op_desc->GetType();
    std::string aicpu_kernel_sign = op_type + kernel_name;
    GE_ASSERT_TRUE(context.func_handle_indices.find(aicpu_kernel_sign) != context.func_handle_indices.end());
    const std::string ioaddr_var_name = "op" + std::to_string(op_index) + "_iow_addr";
    code_stream << "std::vector<uint64_t> " << ioaddr_var_name << " = FlattenHostArgs(" + args_var_names.str() + ");\n";
    const std::string args_var_name = "op" + std::to_string(context.op_index) + "_args";
    GE_ASSERT_SUCCESS(AssembleAicpuArgsCode(context, code_stream, ioaddr_var_name, args_var_name));
    const std::string &cfg_holder_var_name = "op" + std::to_string(op_index) + "_cfg_holder";
    LaunchKernelParam param;
    AssembleLaunchKernelConfig(context.op_desc, context.task_def, param);
    code_stream << "  LaunchKernelCfgHolder " << cfg_holder_var_name << ";\n";
    code_stream << "  AssembleLaunchConfig(" << cfg_holder_var_name << ", " << GetConfigString(param.launch_config)
                << ");\n";
    // iow
    // ext_info处理
    // args处理
    // code_stream << "  OM2_CHK_STATUS((KernelTaskDistribute(FlattenHostArgs(" + args_var_names.str() +
    //     "), args_table_.GetHostArgs(" << args_index
    //     << "), func_handles_[" << context.func_handle_indices[kernel_name] << "], " << param.block_dim
    //     << ", stream_list_[" << param.stream_id << "], &" << cfg_holder_var_name << ".cfg)));\n";            
    code_stream << "  OM2_CHK_STATUS((AicpuKernelTaskDistribute("+ args_var_name +", args_table_.GetHostArgs(" << args_index
                << "), func_handles_[" << context.func_handle_indices[kernel_name] << "], " << param.block_dim
                << ", stream_list_[" << param.stream_id << "], &" << cfg_holder_var_name << ".cfg)));\n";
  } else {
    return FAILED;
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

aclError KernelTaskDistribute(const std::vector<uint64_t>& io_addrs, ArgsInfo *args_info, aclrtFuncHandle func_handle,
                              uint32_t block_dim, aclrtStream stream, aclrtLaunchKernelCfg *config) {
  OM2_CHK_NOTNULL(args_info);
  OM2_CHK_STATUS(memcpy_s(args_info->host_addr, args_info->size, io_addrs.data(), io_addrs.size() * sizeof(uint64_t)));
  OM2_CHK_STATUS(
    aclrtLaunchKernelV2(
      func_handle,
      block_dim,
      args_info->dev_addr,
      args_info->size,
      config,
      stream
    )
  );
  return ACL_SUCCESS;
}

aclError AicpuKernelTaskDistribute(const std::vector<uint8_t>& args, ArgsInfo *args_info, aclrtFuncHandle func_handle,
                              uint32_t block_dim, aclrtStream stream, aclrtLaunchKernelCfg *config) {
  OM2_CHK_NOTNULL(args_info);
  OM2_CHK_STATUS(memcpy_s(args_info->addr, args_info->size, args.data(), args.size()));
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

Status KernelTaskCodeGenerator::GenArgsCode(TaskDistributionContext &context) {
  domi::KernelContext kernel_context;
  uint32_t args_size = 0U;
  auto task_type = static_cast<ModelTaskType>(context.task_def.type());
  uint32_t kernel_type = 0U;
  if (Om2CodegenUtils::IsAllKernel(task_type)) {
    const domi::KernelDefWithHandle &kernel_def = context.task_def.kernel_with_handle();
    args_size = static_cast<uint32_t>(kernel_def.args().size());
    kernel_context = kernel_def.context();
    kernel_type = kernel_context.kernel_type();
  } else {
    const domi::KernelDef &kernel_def = context.task_def.kernel();
    args_size = static_cast<uint32_t>(kernel_def.args().size());
    kernel_context = kernel_def.context();
    kernel_type = kernel_context.kernel_type();
  }

  // 需要确认以下是否这样处理合适，IsAllKernel是否代表是Aicore
  if (Om2CodegenUtils::IsAllKernel(task_type) || Om2CodegenUtils::IsAICoreKernel(static_cast<ccKernelType>(kernel_type))) {
    GE_ASSERT_TRUE(!kernel_context.args_format().empty());
    ArgsFormatInfo args_format_holder;
    GE_ASSERT_SUCCESS(
        ArgsFormatDesc::Parse(context.op_desc, kernel_context.args_format(), args_format_holder.arg_descs),
        "[OM2] Formatted args [%s] parsed failed.", kernel_context.args_format().c_str());
    const size_t format_args_size = GetArgsSizeByFormat(context.op_desc, args_format_holder);
    GE_ASSERT_SUCCESS(ParseArgsFormat(context, args_format_holder), "[OM2] ParseArgsFormat failed, op:[%s].",
                      context.op_desc->GetNamePtr());
    args_size = std::max(args_size, static_cast<uint32_t>(format_args_size));
    const size_t extra_args_size =
        GetExtraArgsSize(context.op_desc, static_cast<ccKernelType>(kernel_type), args_format_holder);
    GELOGD("Op:[%s] args size from_task:[%u], extra_size:[%zu]", context.op_desc->GetNamePtr(), args_size,
           extra_args_size);
    GE_ASSERT_TRUE(!AddOverflow(args_size, static_cast<uint32_t>(extra_args_size), args_size));
    context.args_info.args_sizes.push_back(args_size);
    context.args_info.args_offset.push_back(context.args_info.host_args_len);

    // 生成args代码
    GE_ASSERT_SUCCESS(GenWorkspaceAddrsCode(context));
    GE_ASSERT_SUCCESS(GenInputAddrCode(context));
    GE_ASSERT_SUCCESS(GenOutputAddrCode(context, true));
    GE_ASSERT_SUCCESS(GenArgsByArgsFormat(context, args_format_holder));

    context.args_info.host_args_len += args_size;
  } else if (static_cast<ccKernelType>(kernel_type) == ge::ccKernelType::AI_CPU) {
    GE_ASSERT_SUCCESS(GenInputAddrCode(context));
    GE_ASSERT_SUCCESS(GenOutputAddrCode(context, true));
    args_addr_nodes_.resize(input_addr_nodes_.size() + output_addr_nodes_.size());
    (void)args_addr_nodes_.insert(args_addr_nodes_.cend(), input_addr_nodes_.cbegin(), input_addr_nodes_.cend());
    (void)args_addr_nodes_.insert(args_addr_nodes_.cend(), output_addr_nodes_.cbegin(), output_addr_nodes_.cend());
  } else {
    return FAILED;
  }

  GELOGI("ldm GenArgsCode end.");
  return SUCCESS;
}

Status KernelTaskCodeGenerator::AssembleAicpuArgsCode(TaskDistributionContext &context, std::stringstream &code_stream, const std::string iow_addr_var_name, const std::string args_var_name) {
  GELOGI("ldm AssembleAicpuArgsCode end.");
  domi::KernelContext kernel_context;
  uint32_t args_size = 0U;
  auto task_type = static_cast<ModelTaskType>(context.task_def.type());
  uint32_t kernel_type = 0U;
  if (Om2CodegenUtils::IsAllKernel(task_type)) {
    const domi::KernelDefWithHandle &kernel_def = context.task_def.kernel_with_handle();
    args_size = static_cast<uint32_t>(kernel_def.args().size());
    kernel_context = kernel_def.context();
    kernel_type = kernel_context.kernel_type();
  } else {
    const domi::KernelDef &kernel_def = context.task_def.kernel();
    args_size = static_cast<uint32_t>(kernel_def.args().size());
    kernel_context = kernel_def.context();
    kernel_type = kernel_context.kernel_type();
  }
  if (static_cast<ccKernelType>(kernel_type) == ge::ccKernelType::AI_CPU) {
    auto args = context.task_def.kernel().args();
    auto ext_info = context.task_def.kernel().kernel_ext_info();
    context.args_info.args_sizes.push_back(args_size);
    context.args_info.args_offset.push_back(context.args_info.host_args_len);
    // aicpu场景考虑一下什么时候在io_addr_offset记录model io地址
    context.args_info.host_args_len += args_size;
    auto ext_info_size = static_cast<size_t>(ext_info.size());
    auto op_name = Om2CodegenUtils::GetOpName(context.op_desc);
    const auto &input_offsets = context.op_desc->GetInputOffset();
    const auto &output_offsets = context.op_desc->GetOutputOffset();

    int32_t session_info_offset = -1;
    GELOGI("ldm InitAicpuTaskExtInfo start.");

    std::vector<uint8_t> args_buffer(args.begin(), args.end());
    std::vector<uint8_t> ext_info_buffer(ext_info.begin(), ext_info.end());

    auto ret = InitAicpuTaskExtInfo(ext_info_buffer.data(), ext_info_size, context.op_desc,
                                    context.task_def, session_info_offset);
    if (ret != SUCCESS) {
      GELOGW("InitAicpuTaskExtInfo failed.");
      return ret;
    }

    std::ostringstream args_str;
    for(size_t i = 0; i < args_buffer.size(); i++) {
      args_str << "\\";
      args_str << std::oct << std::setw(3) << std::setfill('0') << static_cast<int>(args_buffer[i]);
    }

    std::ostringstream ext_info_str;
    for(size_t i = 0; i < ext_info_buffer.size(); i++) {
      ext_info_str << "\\";
      ext_info_str << std::oct << std::setw(3) << std::setfill('0') << static_cast<int>(ext_info_buffer[i]);
    }
    
    const std::string &args_str_var_name = "op" + std::to_string(context.op_index) + "_args_str";
    const std::string &ext_info_str_var_name = "op" + std::to_string(context.op_index) + "_ext_info_str";
    EMIT_CODE(code_stream, "  const char* " + args_str_var_name + " = \"" + args_str.str() + "\";");
    EMIT_CODE(code_stream, "  const char* " + ext_info_str_var_name + " = \"" + ext_info_str.str() + "\";");
    EMIT_CODE(code_stream, "  std::vector<uint8_t> " + args_var_name + "(" + std::to_string(args_size) + ");");
    EMIT_CODE(code_stream, "  AssembleAicpuExtInfo(reinterpret_cast<uint8_t*>(const_cast<char*>(" + ext_info_str_var_name + ")), " + std::to_string(ext_info_size) + ", " +
                               std::to_string(session_info_offset) +
                               ", session_id, kernel_id, dev_ext_info_mem_ptrs_, " +
                               std::to_string(context.aicpu_task_index) + ");");
    EMIT_CODE(code_stream, "  AssembleAicpuArgs(reinterpret_cast<uint8_t*>(const_cast<char*>(" + args_str_var_name + ")), " + std::to_string(args_size) +
                               ", dev_ext_info_mem_ptrs_[" + std::to_string(context.aicpu_task_index) + "], " +
                               std::to_string(ext_info_size) + ", " + iow_addr_var_name + ", " + args_var_name + ".data());");
    context.nodes.push_back(RAW_CODE_STMT(code_stream.str()));
  } else {
    return FAILED;
  }
  GELOGI("ldm AssembleAicpuArgsCode end.");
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

Status KernelTaskCodeGenerator::ParseArgsFormat(TaskDistributionContext &context, ArgsFormatInfo &args_format_holder) {
  (void)OpDescUtils::GetIrInputInstanceDescRange(context.op_desc, args_format_holder.ir_input_2_range);
  (void)OpDescUtils::GetIrOutputDescRange(context.op_desc, args_format_holder.ir_output_2_range);
  auto &arg_descs = args_format_holder.arg_descs;
  auto input_descs = context.op_desc->GetAllInputsDescPtr();
  for (const auto &arg_format : arg_descs) {
    if (arg_format.addr_type == AddrType::INPUT_DESC) {
      GE_ASSERT(arg_format.ir_idx >= 0 &&
                static_cast<size_t>(arg_format.ir_idx) < args_format_holder.ir_input_2_range.size());
      const auto &ir_range = args_format_holder.ir_input_2_range[static_cast<size_t>(arg_format.ir_idx)];
      std::vector<int64_t> shape_info{0};  // placeholder for offset
      for (size_t idx = 0UL; idx < ir_range.second; ++idx) {
        const size_t instance_idx = static_cast<size_t>(ir_range.first + idx);
        GE_ASSERT_TRUE(instance_idx < input_descs.size(), "Instance index [%zu] is out of range, max_size:[%zu].",
                       instance_idx, input_descs.size());
        AppendShapeDesc(*input_descs.at(instance_idx), shape_info);
      }
      shape_info[0UL] = static_cast<int64_t>(shape_info.size() * sizeof(uintptr_t));
      args_format_holder.level1_addr_cnt += ir_range.second + shape_info.size();
      args_format_holder.shape_infos.push_back(shape_info);
    } else if (arg_format.addr_type == AddrType::OUTPUT_DESC) {
      GE_ASSERT(arg_format.ir_idx >= 0 &&
                static_cast<size_t>(arg_format.ir_idx) < args_format_holder.ir_output_2_range.size());
      const auto &ir_range = args_format_holder.ir_output_2_range[static_cast<size_t>(arg_format.ir_idx)];
      std::vector<int64_t> shape_info{0};  // placeholder for offset
      args_format_holder.level1_addr_cnt += ir_range.second;
      for (size_t idx = 0UL; idx < ir_range.second; ++idx) {
        auto output_desc = context.op_desc->MutableOutputDesc(static_cast<uint32_t>(ir_range.first + idx));
        GE_ASSERT_NOTNULL(output_desc);
        AppendShapeDesc(*output_desc, shape_info);
      }
      shape_info[0UL] = static_cast<int64_t>(shape_info.size() * sizeof(uintptr_t));
      args_format_holder.level1_addr_cnt += ir_range.second + shape_info.size();
      args_format_holder.shape_infos.push_back(shape_info);
    }
  }
  return SUCCESS;
}

size_t KernelTaskCodeGenerator::GetArgsSizeByFormat(const OpDescPtr op_desc, ArgsFormatInfo &args_format_holder) const {
  const auto &arg_descs = args_format_holder.arg_descs;
  size_t tmp_size = 0U;
  for (const auto &arg_desc : arg_descs) {
    (void)ArgsFormatDesc::GetArgSize(op_desc, arg_desc, tmp_size);
  }
  return tmp_size;
}

size_t KernelTaskCodeGenerator::GetExtraArgsSize(const OpDescPtr &op_desc, const ccKernelType kernel_type,
                                                 ArgsFormatInfo &args_format_holder) {
  size_t extra_size = 0UL;
  int32_t max_tiling_len{-1};
  (void)AttrUtils::GetInt(op_desc, kMaxTilingSize, max_tiling_len);
  int32_t max_atomic_tiling_len{-1};
  (void)AttrUtils::GetInt(op_desc, kMaxAtomicCleanTilingSize, max_atomic_tiling_len);
  if ((max_tiling_len > 0) || (max_atomic_tiling_len > 0)) {
    extra_size += kAddressLen;
  }

  if (kernel_type == ccKernelType::TE) {
    const auto is_wsp_addr_folded = IsWspAddrFolded(op_desc);
    if (is_wsp_addr_folded) {
      // kAddressLen: if folded mode, need add a memory for point to wsl addr list
      // kUBAlignedLen:
      // reserved 32B for aligned start with wsl addr list
      // -----------------------------------------------------------
      // | point to wsl addr list | over flow addr | wsl addr list |
      // -----------------------------------------------------------
      extra_size += kAddressLen + kUBAlignedLen;
    }
  }

  // level2 addr
  const size_t shape_info_size = args_format_holder.level1_addr_cnt * sizeof(int64_t);
  extra_size += shape_info_size;

  return extra_size;
}

Status KernelTaskCodeGenerator::GenInputOutputAddrByInstanceIndex(TaskDistributionContext &context, size_t inst_idx, bool is_input) {
  std::vector<AddrGenInfo> &addrs = is_input ? input_addr_nodes_ : output_addr_nodes_;
  GE_ASSERT_TRUE(inst_idx < addrs.size(), "[OM2] Instance idx [%zu] is invalid, size:[%zu]", inst_idx, addrs.size());
  AppendIoAddrNodes(context, addrs[inst_idx]);
  return SUCCESS;
}

Status KernelTaskCodeGenerator::GenInputOutputAddr(TaskDistributionContext &context, ArgsFormatInfo &args_format_holder,
                                                   size_t ir_idx, bool is_input) {
  const std::map<size_t, std::pair<size_t, size_t>> &ir_2_range =
      is_input ? args_format_holder.ir_input_2_range : args_format_holder.ir_output_2_range;
  const auto iter = ir_2_range.find(ir_idx);
  GE_ASSERT(iter != ir_2_range.end(), "Ir idx [%zu] is not found, input flag %u.", ir_idx, is_input);
  const auto &range_pair = iter->second;
  if (is_input && range_pair.second == 0UL) {
    // optional input placeholder
    AppendPlaceholder(context);
    return SUCCESS;
  }
  size_t begin_idx = range_pair.first;

  std::vector<AddrGenInfo> &addrs = is_input ? input_addr_nodes_ : output_addr_nodes_;
  for (size_t i = 0UL; i < range_pair.second; ++i, ++begin_idx) {
    GE_ASSERT(begin_idx < addrs.size(), "[OM2] ir_idx:[%zu], begin_index [%zu] is out of range, max_size:[%zu].",
              ir_idx, begin_idx, addrs.size());
    AppendIoAddrNodes(context, addrs[begin_idx]);
  }
  return SUCCESS;
}

Status KernelTaskCodeGenerator::GenWorkspaceAddr(TaskDistributionContext &context, int32_t ir_idx) {
  auto host_args_offset = context.args_info.host_args_len + host_args_offset_;
  auto host_args_offset_str = host_args_offset == 0 ? "" : " + " + std::to_string(host_args_offset);
  if (ir_idx < 0) {
    for (const auto &inner : workspace_addr_nodes_) {
      AppendIoAddrNodes(context, inner);
    }
  } else {
    const size_t idx = static_cast<size_t>(ir_idx);
    GE_ASSERT(idx < workspace_addr_nodes_.size(),
              "[OM2] workspace index[%zu] is output of workspace addr nodes range[%zu]", idx,
              workspace_addr_nodes_.size());
    AppendIoAddrNodes(context, workspace_addr_nodes_[idx]);
  }
  return SUCCESS;
}

Status KernelTaskCodeGenerator::GetOrCreateInputVarName(TaskDistributionContext &context, size_t input_idx,
                                                         size_t non_const_idx, const std::vector<int64_t> &input_offsets,
                                                         std::string &input_ptr_name, std::vector<AstNode *> &input_nodes) {
  const int64_t current_op_id = context.op_desc->GetId();
  const int64_t op_index = context.op_index;
  GE_ASSERT_TRUE(context.op_id_to_input_edges.find(current_op_id) != context.op_id_to_input_edges.end(),
                 "[OM2] Current op_id %ld not found in op_id_to_input_edges", current_op_id);
  const OpInputEdges &current_edges = context.op_id_to_input_edges.at(current_op_id);
  GE_ASSERT_TRUE(input_idx < current_edges.input_op_ids.size(),
                 "[OM2] Input index %zu out of range for op_id %ld", input_idx, current_op_id);
  const int64_t src_op_id = current_edges.input_op_ids[input_idx];
  const int32_t src_anchor_idx = current_edges.input_anchor_indices[input_idx];
  if (src_op_id == kInvalidOpId) {
    GELOGE(FAILED, "[OM2] Input %zu of op %s(%ld) is unconnected optional input, not supported",
           input_idx, context.op_desc->GetName().c_str(), current_op_id);
    return FAILED;
  }
  GE_ASSERT_TRUE(context.op_id_to_input_edges.find(src_op_id) != context.op_id_to_input_edges.end(),
                 "[OM2] Source op_id %ld not found in op_id_to_input_edges", src_op_id);
  OpInputEdges &src_edges = context.op_id_to_input_edges.at(src_op_id);
  GE_ASSERT_TRUE(src_anchor_idx < static_cast<int32_t>(src_edges.output_var_names.size()),
                 "[OM2] Source anchor index %d out of range for src_op_id %ld", src_anchor_idx, src_op_id);
  if (!src_edges.output_var_names[src_anchor_idx].empty()) {
    input_ptr_name = src_edges.output_var_names[src_anchor_idx];
  } else {
    input_ptr_name = "op" + std::to_string(op_index) + "_input" + std::to_string(non_const_idx);
    input_nodes.push_back(RAW_CODE_STMT(
      "  auto " + input_ptr_name + " = GET_ADDR(total_dev_mem_ptr_, " +
      std::to_string(input_offsets[non_const_idx]) + ");"));
    src_edges.output_var_names[src_anchor_idx] = input_ptr_name;
  }
  return SUCCESS;
}

Status KernelTaskCodeGenerator::GenInputAddrCode(TaskDistributionContext &context) {
  GE_CHECK_NOTNULL_EXEC(context.op_desc, return FAILED);
  const size_t inputs_size = context.op_desc->GetInputsSize();
  const vector_bit_t &v_is_input_const = context.op_desc->GetIsInputConst();
  const auto &input_offsets = context.op_desc->GetInputOffset();
  std::vector<int64_t> v_memory_type;
  const bool has_mem_type_attr = AttrUtils::GetListInt(context.op_desc, ATTR_NAME_INPUT_MEM_TYPE_LIST, v_memory_type);
  const bool check_failed = has_mem_type_attr && (v_memory_type.size() != inputs_size);
  if (check_failed) {
    REPORT_INNER_ERR_MSG("E19999", "Attr:%s, memory_type.size:%zu != input_desc.size:%zu, op:%s(%s), check invalid",
                       ATTR_NAME_INPUT_MEM_TYPE_LIST.c_str(), v_memory_type.size(), inputs_size,
                       context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    GELOGE(PARAM_INVALID, "[Check][Param] Attr:%s, memory_type.size:%zu != input_desc.size:%zu, op:%s(%s)",
           ATTR_NAME_INPUT_MEM_TYPE_LIST.c_str(), v_memory_type.size(), inputs_size,
           context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    return FAILED;
  }

  input_addr_nodes_.reserve(inputs_size);
  size_t non_const_index = 0UL;
  for (size_t i = 0U; i < context.op_desc->GetAllInputsSize(); ++i) {
    const GeTensorDescPtr tensor_desc = context.op_desc->MutableInputDesc(static_cast<uint32_t>(i));
    GE_IF_BOOL_EXEC(tensor_desc == nullptr,
                    GELOGD("[OM2] Op: %s, Index: %zu, has no input", context.op_desc->GetName().c_str(), i);
                    continue);
    int64_t tensor_size = 0;
    GE_CHK_STATUS_EXEC(TensorUtils::GetSize(*tensor_desc, tensor_size), return FAILED);

    input_addr_nodes_.emplace_back();
    input_addr_nodes_.back().mem_type = MemoryAppType::kMemoryTypeFix;
    std::string input_ptr_name;
    // TODO: 需要考虑fileconstant和var场景怎么报错
    if ((i < v_is_input_const.size()) && v_is_input_const[i]) {
      // Add weights address to input
      int64_t data_offset = 0;
      GE_CHK_STATUS(TensorUtils::GetDataOffset(*tensor_desc, data_offset));
      int64_t weight_size = 0;
      // The reason why GetTensorSizeInBytes is used here is that the weight is allocated based on the size of
      // TensorData in function AdjustConstWeightSize. and the size is zero when the tensor is empty.
      GE_CHK_STATUS(TensorUtils::GetTensorSizeInBytes(*tensor_desc, weight_size));
      GE_IF_BOOL_EXEC(!ValidateMemRange(context.op_desc, context.runtime_param.weight_size, data_offset, weight_size),
                      return FAILED);
      GE_ASSERT_TRUE(context.weight_offset_to_varname.find(data_offset) != context.weight_offset_to_varname.end(),
                     "[OM2] Const input offset %ld not found, op %s, index %zu", data_offset,
                     context.op_desc->GetName().c_str(), i);
      input_ptr_name = context.weight_offset_to_varname[data_offset];
    } else {
      int64_t tensor_mem_type = -1;
      const bool tensor_has_mem_type = AttrUtils::GetInt(tensor_desc, ATTR_NAME_TENSOR_MEM_TYPE, tensor_mem_type);
      uint64_t memory_type(RT_MEMORY_DEFAULT);
      if (tensor_has_mem_type) {
        memory_type = static_cast<uint64_t>(tensor_mem_type);
      } else if (v_memory_type.size() > i) {
        memory_type = static_cast<uint64_t>(v_memory_type[i]);
      } else {  // do nothing, use default type
      }

      // 临时校验，全部类型支持后移除
      if (memory_type != RT_MEMORY_HBM && memory_type != RT_MEMORY_DEFAULT) {
        GELOGE(ge::FAILED,
               "[OM2] Workspace mem type[%lu] is invalid, must be RT_MEMORY_HBM.",
               memory_type);
        return FAILED;
      }
      const int64_t input_offset = input_offsets[non_const_index];
      GE_IF_BOOL_EXEC(non_const_index >= input_offsets.size(), return FAILED);
      if (!ValidateMemRange(context.op_desc, context.runtime_param.mem_size, input_offset, 0)) {
        return FAILED;
      }
      if (context.model_io_offsets.find(input_offset) != context.model_io_offsets.end()) {
        input_addr_nodes_.back().mem_type = MemoryAppType::kMemoryTypeModelIo;
      }
      GE_ASSERT_SUCCESS(GetOrCreateInputVarName(context, i, non_const_index, input_offsets,
                                                   input_ptr_name, input_addr_nodes_.back().nodes));
    }
    input_addr_nodes_.back().var_name = input_ptr_name;
    non_const_index++;
  }
  return SUCCESS;
}

Status KernelTaskCodeGenerator::GenOutputAddrCode(TaskDistributionContext &context, const bool has_optional_addr) {
  GE_CHECK_NOTNULL_EXEC(context.op_desc, return FAILED);
  GELOGD("Start GetOutputDataAddrs: op_name[%s]", context.op_desc->GetName().c_str());
  const int64_t op_index = context.op_index;
  const size_t outputs_size = context.op_desc->GetOutputsSize();
  const int64_t current_op_id = context.op_desc->GetId();
  const std::vector<int64_t> v_output_offset = context.op_desc->GetOutputOffset();
  GE_IF_BOOL_EXEC(
      v_output_offset.size() != outputs_size,
      GELOGW("[OM2] Output param invalid: output_offset=%zu, outputs=%zu.", v_output_offset.size(), outputs_size);
      return FAILED);
  std::vector<int64_t> v_memory_type;
  const bool has_mem_type_attr = AttrUtils::GetListInt(context.op_desc, ATTR_NAME_OUTPUT_MEM_TYPE_LIST, v_memory_type);
  if (has_mem_type_attr && (v_memory_type.size() != outputs_size)) {
    REPORT_INNER_ERR_MSG("E19999", "[OM2] Attr:%s, memory_type.size:%zu != output_desc.size:%zu, op:%s(%s), check invalid",
                       ATTR_NAME_OUTPUT_MEM_TYPE_LIST.c_str(), v_memory_type.size(), outputs_size,
                       context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    GELOGE(PARAM_INVALID, "[OM2][Check][Param] Attr:%s, memory_type.size:%zu != output_desc.size:%zu, op:%s(%s)",
           ATTR_NAME_OUTPUT_MEM_TYPE_LIST.c_str(), v_memory_type.size(), outputs_size,
           context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    return FAILED;
  }
  GE_ASSERT_TRUE(context.op_id_to_input_edges.find(current_op_id) != context.op_id_to_input_edges.end(),
                 "[OM2] Current op_id %ld not found in op_id_to_input_edges", current_op_id);
  OpInputEdges &current_edges = context.op_id_to_input_edges.at(current_op_id);
  GE_ASSERT_TRUE(current_edges.output_var_names.size() == outputs_size,
                 "[OM2] output_var_names size %zu != outputs_size %zu for op_id %ld",
                 current_edges.output_var_names.size(), outputs_size, current_op_id);

  output_addr_nodes_.reserve(outputs_size);
  // TODO: 需要考虑fileconstant和var场景怎么报错
  for (size_t i = 0U; i < outputs_size; ++i) {
    const GeTensorDescPtr tensor_desc = context.op_desc->MutableOutputDesc(static_cast<uint32_t>(i));
    // skip some addr
    if (tensor_desc == nullptr) {
      GELOGW("[OM2] Op: %s, Index: %zu, Tensor Desc is null", context.op_desc->GetName().c_str(), i);
      continue;
    }
    output_addr_nodes_.emplace_back();
    output_addr_nodes_.back().mem_type = MemoryAppType::kMemoryTypeFix;
    std::string output_ptr_name = "op" + std::to_string(op_index) + "_output" + std::to_string(i);
    int32_t calc_type = 0;
    (void)AttrUtils::GetInt(tensor_desc, ATTR_NAME_MEMORY_SIZE_CALC_TYPE, calc_type);
    if (calc_type == static_cast<int32_t>(MemorySizeCalcType::ALWAYS_EMPTY)) {
      if (has_optional_addr) {
        output_addr_nodes_.back().nodes.push_back(RAW_CODE_STMT("  auto " + output_ptr_name + " = nullptr;"));
        output_addr_nodes_.back().var_name = output_ptr_name;
        current_edges.output_var_names[i] = output_ptr_name;  // Record even for optional output
      }
      GELOGD("[OM2] %s is an optional output, has option addr:%d.",
        context.op_desc->GetName().c_str(), static_cast<int32_t>(has_optional_addr));
      continue;
    }

    int64_t tensor_size = 0;
    GE_CHK_STATUS_EXEC(TensorUtils::GetSize(*tensor_desc, tensor_size), return FAILED);
    int64_t tensor_mem_type = -1;
    const bool tensor_has_mem_type = AttrUtils::GetInt(tensor_desc, ATTR_NAME_TENSOR_MEM_TYPE, tensor_mem_type);
    uint64_t memory_type(RT_MEMORY_DEFAULT);
    if (tensor_has_mem_type) {
      memory_type = static_cast<uint64_t>(tensor_mem_type);
    } else if (v_memory_type.size() > i) {
      memory_type = static_cast<uint64_t>(v_memory_type[i]);
    } else {  // do nothing, use default type
    }

    // 临时校验，全部类型支持后移除
    if (memory_type != RT_MEMORY_HBM && memory_type != RT_MEMORY_DEFAULT) {
      GELOGE(ge::FAILED,
             "[OM2] Workspace mem type[%lu] is invalid, must be RT_MEMORY_HBM.",
             memory_type);
      return FAILED;
    }
    if (!ValidateMemRange(context.op_desc, context.runtime_param.mem_size, v_output_offset[i], 0)) {
      return FAILED;
    }
    if (context.model_io_offsets.find(v_output_offset[i]) != context.model_io_offsets.end()) {
      output_addr_nodes_.back().mem_type = MemoryAppType::kMemoryTypeModelIo;
    }
    output_addr_nodes_.back().nodes.push_back(RAW_CODE_STMT(
      "  auto " + output_ptr_name + " = GET_ADDR(total_dev_mem_ptr_, " +
      std::to_string(v_output_offset[i]) + ");"));
    current_edges.output_var_names[i] = output_ptr_name;  // Record output variable name
    output_addr_nodes_.back().var_name = output_ptr_name;
  }
  return SUCCESS;
}

Status KernelTaskCodeGenerator::GenWorkspaceAddrsCode(TaskDistributionContext &context) {
  GE_CHECK_NOTNULL_EXEC(context.op_desc, return FAILED);
  GELOGD("[OM2] Start GenWorkspaceAddrCode: op_name[%s].", context.op_desc->GetName().c_str());
  const std::vector<int64_t> v_workspace_offset = context.op_desc->GetWorkspace();
  const std::vector<int64_t> v_workspace_bytes = context.op_desc->GetWorkspaceBytes();
  if (v_workspace_offset.size() != v_workspace_bytes.size()) {
    GELOGW("[OM2] v_workspace_offset.size()[%zu] != v_workspace_bytes.size()[%zu]", v_workspace_offset.size(),
           v_workspace_bytes.size());
    return FAILED;
  }

  vector_bit_t workspace_reuse_flag;
  const bool has_workspace_reuse = AttrUtils::GetListBool(context.op_desc, "workspace_reuse_flag", workspace_reuse_flag);
  std::vector<int64_t> v_memory_type;
  std::vector<int64_t> workspace_memory_type;
  const bool has_mem_type_attr = AttrUtils::GetListInt(context.op_desc, TVM_ATTR_NAME_WORKSPACE_TYPE, v_memory_type);
  const bool has_mem_type_workspace =
      AttrUtils::GetListInt(context.op_desc, ATTR_NAME_WORKSPACE_TYPE_LIST, workspace_memory_type);
  if ((has_mem_type_attr && (v_memory_type.size() != v_workspace_offset.size())) ||
      (has_mem_type_workspace && (workspace_memory_type.size() != v_workspace_offset.size()))) {
    REPORT_INNER_ERR_MSG("E19999",
                       "[OM2] Attr:%s, memory_type.size:%zu and %s, memory_type.size:%zu and workspaces num:%zu should be "
                       "same, op:%s(%s), check invalid",
                       TVM_ATTR_NAME_WORKSPACE_TYPE.c_str(), v_memory_type.size(),
                       ATTR_NAME_WORKSPACE_TYPE_LIST.c_str(), workspace_memory_type.size(), v_workspace_offset.size(),
                       context.op_desc->GetName().c_str(), context.op_desc->GetType().c_str());
    GELOGE(PARAM_INVALID,
           "[OM2][Check][Param] Attr:%s, memory_type.size:%zu and %s, memory_type.size:%zu and workspaces num:%zu should be "
           "same, op:%s(%s), check invalid",
           TVM_ATTR_NAME_WORKSPACE_TYPE.c_str(), v_memory_type.size(), ATTR_NAME_WORKSPACE_TYPE_LIST.c_str(),
           workspace_memory_type.size(), v_workspace_offset.size(), context.op_desc->GetName().c_str(),
           context.op_desc->GetType().c_str());
    return FAILED;
  }
  std::vector<int32_t> workspace_no_reuse_scope;
  const bool has_workspace_no_reuse_scope =
      AttrUtils::GetListInt(context.op_desc, ATTR_NAME_WORKSPACE_MEMORY_NO_REUSE_SCOPE, workspace_no_reuse_scope);
  workspace_addr_nodes_.reserve(v_workspace_bytes.size());
  for (size_t i = 0U; i < v_workspace_bytes.size(); ++i) {
    // Temporary solution, the aicpu workspace of multiple images cannot be shared.
    const bool aicpu_work_space =
        (has_workspace_reuse && (i < workspace_reuse_flag.size()) && (!workspace_reuse_flag[i]));
    // 要确认一下aicpu的怎么弄，是否有个单独的内存池aicpu_mem_mall
    if (aicpu_work_space) {
      GELOGE(FAILED, "[OM2] Aicpu task not support append workspace addrs for now.");
      return FAILED;
    }
    const bool session_scope_memory = (has_workspace_no_reuse_scope) && (i < workspace_no_reuse_scope.size()) &&
        (workspace_no_reuse_scope[i] == kSessionNoReuse);
    const bool is_p2p_memory =
        has_mem_type_workspace && (static_cast<uint64_t>(workspace_memory_type[i]) == RT_MEMORY_P2P_DDR);
    const bool is_l1_memory = has_mem_type_attr && (static_cast<uint64_t>(v_memory_type[i]) == RT_MEMORY_L1);
    const bool is_ub_memory = has_mem_type_attr && (static_cast<uint64_t>(v_memory_type[i]) == kRtMemoryUB);
    const uint64_t memory_type = GetWorkspaceMemTypeByPriority(is_p2p_memory, is_l1_memory, is_ub_memory,
                                                               session_scope_memory);
    // 未来支持所有类型内存后移除
    if (memory_type != RT_MEMORY_HBM) {
      GELOGE(ge::FAILED,
             "[OM2] Workspace mem type[%lu] is invalid, must be RT_MEMORY_HBM.",
             memory_type);
      return FAILED;
    }
    if (!ValidateMemRange(context.op_desc, context.runtime_param.mem_size, v_workspace_offset[i], 0)) {
      return FAILED;
    }

    const auto op_index = context.op_index;
    std::string ws_ptr_name = "op" + std::to_string(op_index) + "_ws" + std::to_string(i);
    output_addr_nodes_.emplace_back();
    workspace_addr_nodes_.back().nodes.push_back(RAW_CODE_STMT(
      "  auto " + ws_ptr_name + " = GET_ADDR(total_dev_mem_ptr_, " +
      std::to_string(v_workspace_offset[i]) + ");"));
    workspace_addr_nodes_.back().var_name = ws_ptr_name;
    workspace_addr_nodes_.back().mem_type = MemoryAppType::kMemoryTypeFix;
  }
  return SUCCESS;
}

void KernelTaskCodeGenerator::AppendPlaceholder(TaskDistributionContext &context) {
  const auto op_index = context.op_index;
  AddrGenInfo addr_gen_info;
  addr_gen_info.var_name = "op" + std::to_string(op_index) + "_place_holder" + std::to_string(place_holder_var_index_);
  addr_gen_info.nodes.push_back(RAW_CODE_STMT("  uint64_t " + addr_gen_info.var_name + " = 0UL);"));
  AppendIoAddrNodes(context, addr_gen_info);
  place_holder_var_index_++;
}

void KernelTaskCodeGenerator::GenCustomValue(TaskDistributionContext &context, const uint64_t custom_value) {
  const auto op_index = context.op_index;
  AddrGenInfo addr_gen_info;
  addr_gen_info.var_name = "op" + std::to_string(op_index) + "_custom_value" + std::to_string(place_holder_var_index_);
  addr_gen_info.nodes.push_back(
    RAW_CODE_STMT("  auto " + addr_gen_info.var_name + " = " + std::to_string(custom_value) + ";"));
  AppendIoAddrNodes(context, addr_gen_info);
  cust_value_var_index_++;
}

Status KernelTaskCodeGenerator::AssembleShapeInfoAddrs(TaskDistributionContext &context,
                                                       const std::vector<ArgDesc> &dynamic_args_desc,
                                                       const std::vector<size_t> &level2_addr_idx,
                                                       ArgsFormatInfo &args_format_holder) {
  std::map<size_t, std::pair<size_t, size_t>> &ir_input_2_range = args_format_holder.ir_input_2_range;
  std::map<size_t, std::pair<size_t, size_t>> &ir_output_2_range = args_format_holder.ir_output_2_range;
  // append additional level1 addr
  GE_ASSERT(dynamic_args_desc.size() == args_format_holder.shape_infos.size());
  const auto op_index = context.op_index;
  for (size_t i = 0UL; i < dynamic_args_desc.size(); ++i) {
    auto &shape_info = args_format_holder.shape_infos[i];
    GE_ASSERT(level2_addr_idx[i] < args_addr_nodes_.size());

    // addr to ptr offset
    std::string io_desc_var_name = "op" + std::to_string(op_index) + "_io_desc" + std::to_string(i);
    auto host_args_offset = context.args_info.host_args_len + host_args_offset_;
    auto host_args_offset_str = host_args_offset == 0 ? "" : " + " + std::to_string(host_args_offset);
    args_addr_nodes_[level2_addr_idx[i]].nodes.push_back(RAW_CODE_STMT(
      "  auto " + io_desc_var_name + " = GET_ADDR(GetDevArgAddr(" + host_args_offset_str + ");"));
    args_addr_nodes_[level2_addr_idx[i]].nodes.push_back(RAW_CODE_STMT("  OM2_CHK_NOTNULL( " + io_desc_var_name + ")"));
    GELOGD("[OM2] Set ptr_offset idx:[%zu], io index:[%zu]", args_addr_nodes_.size(), level2_addr_idx[i]);

    // copy shape_infos
    AddrGenInfo addr_gen_info;
    addr_gen_info.var_name = "op" + std::to_string(op_index) + "_shape_info" + std::to_string(i);
    addr_gen_info.nodes.push_back(
        RAW_CODE_STMT("  std::vector<int64_t> " + addr_gen_info.var_name + " = " + GenShapeData(shape_info) + ";"));
    AppendIoAddrNodes(context, addr_gen_info, shape_info.size() * kAddressLen);

    auto addr_type = dynamic_args_desc[i].addr_type;
    if (addr_type != AddrType::INPUT_DESC && addr_type != AddrType::OUTPUT_DESC) {
      continue;
    }
    const size_t ir_idx = static_cast<size_t>(dynamic_args_desc[i].ir_idx);
    const auto &range_pair = addr_type == AddrType::INPUT_DESC ? ir_input_2_range[ir_idx] : ir_output_2_range[ir_idx];
    size_t begin_idx = range_pair.first;
    std::vector<AddrGenInfo> &addrs = addr_type == AddrType::INPUT_DESC ? input_addr_nodes_ : output_addr_nodes_;
    for (size_t idx = 0UL; idx < range_pair.second; ++idx) {
      AppendIoAddrNodes(context, addrs[begin_idx]);
      ++begin_idx;
    }
  }
  return SUCCESS;
}

Status KernelTaskCodeGenerator::GenArgsByArgsFormat(TaskDistributionContext &context, ArgsFormatInfo &args_format_holder) {
  const auto &arg_descs = args_format_holder.arg_descs;
  std::vector<ArgDesc> dynamic_args_desc;
  std::vector<uint64_t> level_addr_idx;
  std::vector<void *> context_addrs;
  for (const auto &arg_format : arg_descs) {
    switch (arg_format.addr_type) {
      case AddrType::INPUT_INSTANCE: {
        GE_ASSERT_SUCCESS(GenInputOutputAddrByInstanceIndex(context, static_cast<size_t>(arg_format.ir_idx), true));
        break;
      }
      case AddrType::OUTPUT_INSTANCE: {
        GE_ASSERT_SUCCESS(GenInputOutputAddrByInstanceIndex(context, static_cast<size_t>(arg_format.ir_idx), false));
        break;
      }
      case AddrType::INPUT_DESC:
      case AddrType::OUTPUT_DESC:
        level_addr_idx.push_back(args_addr_nodes_.size());
        dynamic_args_desc.push_back(arg_format);
        args_addr_nodes_.emplace_back();
        break;
      case AddrType::INPUT: {
        GE_ASSERT_SUCCESS(
            GenInputOutputAddr(context, args_format_holder, static_cast<size_t>(arg_format.ir_idx), true));
        break;
      }
      case AddrType::OUTPUT: {
        GE_ASSERT_SUCCESS(
            GenInputOutputAddr(context, args_format_holder, static_cast<size_t>(arg_format.ir_idx), false));
        break;
      }
      case AddrType::WORKSPACE: {
        GE_ASSERT_SUCCESS(GenWorkspaceAddr(context, arg_format.ir_idx));
        break;
      }
      case AddrType::HIDDEN_INPUT:
      case AddrType::TILING: // 是否需要支持待定
      case AddrType::OVERFLOW_ADDR:
      case AddrType::PLACEHOLDER: {
        AppendPlaceholder(context);
        break;
      }
      case AddrType::OP_TYPE:
      case AddrType::TILING_CONTEXT:
      case AddrType::CUSTOM_VALUE: {
        GenCustomValue(context, *reinterpret_cast<const uint64_t *>(arg_format.reserved));
        break;
      }
      case AddrType::FFTS_ADDR:
      case AddrType::EVENT_ADDR: // 是否需要支持待定
      default:
        GELOGE(FAILED, "[OM2] Args Format type %d is currently not supported.",
               static_cast<int32_t>(arg_format.addr_type));
        return FAILED;
    }
  }
  GE_ASSERT_SUCCESS(AssembleShapeInfoAddrs(context, dynamic_args_desc, level_addr_idx, args_format_holder));

  return SUCCESS;
}

void KernelTaskCodeGenerator::AppendIoAddrNodes(TaskDistributionContext &context, const AddrGenInfo &src, uint64_t args_len) {
  args_addr_nodes_.emplace_back();
  (void) args_addr_nodes_.back().nodes.insert(args_addr_nodes_.back().nodes.cend(), src.nodes.cbegin(),
                                              src.nodes.cend());
  args_addr_nodes_.back().var_name = src.var_name;
  if (src.mem_type == MemoryAppType::kMemoryTypeModelIo) {
    context.args_info.io_addr_offset.push_back(context.args_info.host_args_len + host_args_offset_);
  }
  host_args_offset_ += args_len;
}

REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_KERNEL, KernelTaskCodeGenerator);
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_ALL_KERNEL, KernelTaskCodeGenerator);
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_VECTOR_KERNEL, KernelTaskCodeGenerator);
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_VECTOR_ALL_KERNEL, KernelTaskCodeGenerator);
REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_PREPROCESS_KERNEL, KernelTaskCodeGenerator);
}  // namespace ge