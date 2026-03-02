/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "dsa_task_code_generator.h"
#include "common/om2/codegen/code_generator_factory.h"

namespace ge {
Status DSATaskCodeGenerator::GenTaskDistributionCode(TaskDistributionContext &context) {
  (void)context;
  return SUCCESS;
}

Status DSATaskCodeGenerator::GenDistributionImplCode(TaskDistributionImplContext &context) {
  (void)context;
  return SUCCESS;
}

int64_t DSATaskCodeGenerator::ParseOpIndex(const domi::TaskDef &task_def) {
  const domi::DSATaskDef &dsa_task = task_def.dsa_task();
  return static_cast<int64_t>(dsa_task.op_index());
}

REGISTER_TASK_CODE_GENERATOR(MODEL_TASK_DSA, DSATaskCodeGenerator);
}  // namespace ge
