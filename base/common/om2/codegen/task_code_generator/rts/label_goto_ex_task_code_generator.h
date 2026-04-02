/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_RTS_LABEL_GOTO_EX_TASK_CODE_GENERATOR_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_RTS_LABEL_GOTO_EX_TASK_CODE_GENERATOR_H_

#include "common/om2/codegen/task_code_generator/task_code_generator.h"

namespace ge {
constexpr uint8_t kGotoBranchMax = 1U;

class LabelGotoExTaskCodeGenerator : public TaskCodeGenerator {
 public:
  Status GenTaskInitCode(TaskInitContext &context) override;
  Status GenTaskDistributionCode(TaskDistributionContext &context) override;
  Status GenDistributionImplCode(TaskDistributionImplContext &context) override;
  int64_t ParseOpIndex(const domi::TaskDef &task_def) override;
private:
  Status GenMallocDynamicMemoryFunc(TaskDistributionImplContext &context);
  Status GenGetLabelGotoAddrFunc(TaskDistributionImplContext &context);
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_RTS_LABEL_GOTO_EX_TASK_CODE_GENERATOR_H_
