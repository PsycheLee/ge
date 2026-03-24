/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "graph/operator_factory_impl.h"
#include "api/gelib/gelib.h"
#include "ge/ge_api.h"
#include "engines/manager/opskernel_manager/ops_kernel_builder_manager.h"
#include "ge_running_env/fake_ops_kernel_builder.h"
#include "ge_running_env/ge_running_env_faker.h"
#include "ge_running_env/fake_op.h"

FAKE_NS_BEGIN

class GeRunningEvnFakerTest : public testing::Test {
 protected:
  void SetUp() {}
  OpsKernelManager &kernel_manager = OpsKernelManager::GetInstance();
  OpsKernelBuilderManager &builder_manager = OpsKernelBuilderManager::Instance();
  DNNEngineManager &dnnengine_manager = DNNEngineManager::GetInstance();
};

TEST_F(GeRunningEvnFakerTest, test_fake_graph_optimizer_success) {
  GeRunningEnvFaker ge_env;
  ge_env.Install(FakeEngine("DNN_VM_AICPU").GraphOptimizer("op1").GraphOptimizer("op2"));

  ASSERT_EQ(kernel_manager.GetAllGraphOptimizerObjsByPriority().size(), 2);
  ASSERT_EQ(kernel_manager.GetAllGraphOptimizerObjsByPriority()[0].first, "op1");
  ASSERT_EQ(kernel_manager.GetAllGraphOptimizerObjsByPriority()[1].first, "op2");
  ASSERT_EQ(kernel_manager.GetAllGraphOptimizerObjs().size(), 3);
}
FAKE_NS_END
