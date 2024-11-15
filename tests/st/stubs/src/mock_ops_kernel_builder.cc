/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "utils/mock_ops_kernel_builder.h"
namespace ge {
MockOpsKernelBuilderPtr MockForGenerateTask(const std::string &engine_name, const GenerateTaskFun &func,
                                            MockOpsKernelBuilderPtr builder) {
  if (builder == nullptr) {
    builder = std::make_shared<MockOpsKernelBuilder>();
  }
  OpsKernelBuilderRegistry::GetInstance().kernel_builders_[engine_name] = builder;
  EXPECT_CALL(*builder, GenerateTask).WillRepeatedly(testing::Invoke(func));
  return builder;
}

void TearDownForGenerateTask(const std::string &engine_name) {
  OpsKernelBuilderRegistry::GetInstance().Unregister(engine_name);
}
MockOpsKernelBuilderPtr MockOnceForOnceSkipGenerateTask(const std::string &name, const GenerateTaskFun &func1,
                                                        const GenerateTaskFun &func2, MockOpsKernelBuilderPtr builder) {
  if (builder == nullptr) {
    builder = std::make_shared<MockOpsKernelBuilder>();
  }
  OpsKernelBuilderRegistry::GetInstance().kernel_builders_[name] = builder;
  EXPECT_CALL(*builder, GenerateTask).WillOnce(testing::Invoke(func1)).WillRepeatedly(testing::Invoke(func2));
  return builder;
}
}  // namespace ge
