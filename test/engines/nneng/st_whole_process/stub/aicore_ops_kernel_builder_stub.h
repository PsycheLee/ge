/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "framework/fe_running_env/include/fe_running_env.h"
#include "ops_kernel_builder/aicore_ops_kernel_builder.h"

namespace fe {
class AICoreOpsKernelSubBuilder : public AICoreOpsKernelBuilder {
 public:
  /**
   * Constructor for AICoreOpsKernelSubBuilder
   */
  AICoreOpsKernelSubBuilder();

  /**
   * Deconstruction for AICoreOpsKernelSubBuilder
   */
  ~AICoreOpsKernelSubBuilder() override;
  Status GenerateTask(const ge::Node &node, ge::RunContext &context, std::vector<domi::TaskDef> &tasks) override;
};
}
