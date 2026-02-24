/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_RTS_KERNEL_TASK_CODE_GENERATOR_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_RTS_KERNEL_TASK_CODE_GENERATOR_H_

#include "common/om2/codegen/task_code_generator/task_code_generator.h"
#include "rts/rts_kernel.h"
#include "fwk_adpt_struct.h"
#include "ge/ge_error_codes.h"
#include "graph/utils/args_format_desc_utils.h"
#include "framework/common/taskdown_common.h"
#include "common/om2/codegen/om2_codegen_utils.h"

namespace ge {
using AicpuShapeAndType = aicpu::FWKAdapter::ShapeAndType;
using AicpuExtInfo = aicpu::FWKAdapter::ExtInfo;
#define EMIT_CODE(ss, code) (ss << code << '\n')
constexpr int64_t kDimEndFlag = std::numeric_limits<int64_t>::min();
constexpr uint32_t kAddressLen = static_cast<uint32_t>(sizeof(uint64_t));

struct LaunchKernelConfig {
  uint8_t schedule_mode{0U};
  uint32_t local_memory_size{0U};  // ACL接口暂未支持
  std::string engineType{"ACL_RT_ENGINE_TYPE_AIC"};
  uint32_t block_dim_offset{0U};
  bool is_block_taks_prefetch{false};
  bool is_data_dump{false};  // 待补齐Data Dump能力后做
  uint16_t time_out{0U};
};

struct LaunchKernelParam {
  uint32_t block_dim{0U};
  uint32_t stream_id{0U};
  LaunchKernelConfig launch_config;
};



struct ArgsFormatInfo {
  std::map<size_t, std::pair<size_t, size_t>> ir_input_2_range;
  std::map<size_t, std::pair<size_t, size_t>> ir_output_2_range;
  std::vector<ArgDesc> arg_descs;
  // header for shape infos
  std::vector<std::vector<int64_t>> shape_infos;
  size_t level1_addr_cnt{0UL};
};
class KernelTaskCodeGenerator : public TaskCodeGenerator {
 public:
  KernelTaskCodeGenerator() : host_args_offset_(0UL), cust_value_var_index_(0), place_holder_var_index_(0) {}
  Status GenTaskDistributionCode(TaskDistributionContext &context) override;
  Status GenDistributionImplCode(TaskDistributionImplContext &context) override;

  int64_t ParseOpIndex(const domi::TaskDef &task_def) override;

 private:
  Status AssembleAicpuArgsCode(TaskDistributionContext &context, std::stringstream &code_stream, const std::string iow_addr_var_name, const std::string args_var_name);
  Status GenArgsCode(TaskDistributionContext &context);
  void AssembleLaunchKernelConfig(const OpDescPtr &op_desc, const domi::TaskDef &task_def,
                                  LaunchKernelParam &launch_param);
  Status InitAicpuTaskExtInfo(uint8_t *ext_info, size_t ext_info_len, const OpDescPtr op_desc,
                              const domi::TaskDef &task_def, int32_t &session_info_offset);
  Status UpdateShapeAndType(const std::vector<int64_t> &dims, const DataType data_type,
                            AicpuShapeAndType &shape_and_type) const;
  Status UpdateShapeAndType(const GeShape &shape, const DataType data_type, AicpuShapeAndType *const shape_and_type);
  Status ParseArgsFormat(TaskDistributionContext &context, ArgsFormatInfo &args_format_holder);
  size_t GetArgsSizeByFormat(const OpDescPtr op_desc, ArgsFormatInfo &args_format_holder) const;
  size_t GetExtraArgsSize(const OpDescPtr &op_desc, const ccKernelType kernel_type, ArgsFormatInfo &args_format_holder);
  Status GenInputOutputAddrByInstanceIndex(TaskDistributionContext &context, size_t inst_idx, bool is_input);
  Status GenWorkspaceAddr(TaskDistributionContext &context, int32_t ir_idx);
  Status GenInputOutputAddr(TaskDistributionContext &context, ArgsFormatInfo &args_format_holder, size_t ir_idx, bool is_input);
  Status GenArgsByArgsFormat(TaskDistributionContext &context, ArgsFormatInfo &args_format_holder);
  // Get or create variable name for non-const input
  Status GetOrCreateInputVarName(TaskDistributionContext &context, size_t input_idx, size_t non_const_idx,
                                  const std::vector<int64_t> &input_offsets,
                                  std::string &input_ptr_name, std::vector<AstNode *> &input_nodes);
  Status GenInputAddrCode(TaskDistributionContext &context);
  Status GenOutputAddrCode(TaskDistributionContext &context, const bool has_optional_addr);
  Status GenWorkspaceAddrsCode(TaskDistributionContext &context);
  void GenCustomValue(TaskDistributionContext &context, const uint64_t custom_value);
  void AppendPlaceholder(TaskDistributionContext &context);
  Status AssembleShapeInfoAddrs(TaskDistributionContext &context, const std::vector<ArgDesc> &dynamic_args_desc,
                                const std::vector<size_t> &level2_addr_idx, ArgsFormatInfo &args_format_holder);
  void AppendIoAddrNodes(TaskDistributionContext &context, const AddrGenInfo &src, uint64_t args_len = kAddressLen);
 private:
  uint64_t host_args_offset_;
  std::vector<AddrGenInfo> input_addr_nodes_;
  std::vector<AddrGenInfo> output_addr_nodes_;
  std::vector<AddrGenInfo> workspace_addr_nodes_;
  std::vector<AddrGenInfo> args_addr_nodes_;
  int32_t cust_value_var_index_;
  int32_t place_holder_var_index_;
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_RTS_KERNEL_TASK_CODE_GENERATOR_H_