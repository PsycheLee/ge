/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "fusion_task_code_generator.h"
#include "common/om2/codegen/code_generator_factory.h"

namespace ge {
Status FusionTaskCodeGenerator::GenTaskDistributionCode(TaskDistributionContext &context) {
  (void)context;
  return SUCCESS;
}

Status FusionTaskCodeGenerator::GenDistributionImplCode(TaskDistributionImplContext &context) {
  (void)context;
  return SUCCESS;
}

int64_t FusionTaskCodeGenerator::ParseOpIndex(const domi::TaskDef &task_def) {
  const domi::FusionTaskDef &fusion_task = task_def.fusion_task();
  return static_cast<int64_t>(fusion_task.op_index());
}

REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_FUSION_KERNEL, FusionTaskCodeGenerator);
}  // namespace ge
