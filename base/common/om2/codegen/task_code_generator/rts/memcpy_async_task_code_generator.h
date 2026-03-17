/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_RTS_MEMCPY_ASYNC_TASK_CODE_GENERATOR_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_RTS_MEMCPY_ASYNC_TASK_CODE_GENERATOR_H_

#include <map>
#include "common/om2/codegen/task_code_generator/task_code_generator.h"

namespace ge {
class MemcpyAsyncTaskCodeGenerator : public TaskCodeGenerator {
public:
  Status GenTaskDistributionCode(TaskDistributionContext &context) override;
  Status GenDistributionImplCode(TaskDistributionImplContext &context) override;
  int64_t ParseOpIndex(const domi::TaskDef &task_def) override;
private:
  // memcpy async task 存在一个 op_index 对应多个task的场景，需要用map记录当前处理的是op_index对应的第几个task
  static map<int64_t, int32_t> op_index_to_task_num;
};
}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_GENERATOR_RTS_MEMCPY_ASYNC_TASK_CODE_GENERATOR_H_
