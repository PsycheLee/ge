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

namespace ge {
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
class KernelTaskCodeGenerator : public TaskCodeGenerator {
 public:
  Status GenBinRegisterCode(AstContext &ast_ctx, std::vector<AstNode *> &nodes, const OpDescPtr &op_desc,
                            const domi::TaskDef &task_def,
                            std::unordered_map<std::string, uint32_t> &func_handle_indices) override;
  Status GenTaskDistributionCode(TaskDistributionContext &context) override;
  Status GenDistributionImplCode(AstContext &ast_ctx, std::vector<AstNode *> &nodes) override;

 private:
  void AssembleLaunchKernelConfig(const OpDescPtr &op_desc, const domi::TaskDef &task_def,
                                  LaunchKernelParam &launch_param);
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_RTS_KERNEL_TASK_CODE_GENERATOR_H_