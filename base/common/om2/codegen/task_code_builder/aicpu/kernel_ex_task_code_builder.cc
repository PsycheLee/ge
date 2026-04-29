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
  (void)context;
  return SUCCESS;
}

Status KernelExTaskCodeBuilder::RenderDistribution(std::vector<BodyItem> &items) {
  GELOGD("[OM2] start to generate ex task distribute code.");
  const auto op_index = header_.op_index;
  items.emplace_back(ast_.Comment("============================= " + header_.op_name + " ==============================="));
  AppendLaunchConfigSetup(op_index, items);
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
