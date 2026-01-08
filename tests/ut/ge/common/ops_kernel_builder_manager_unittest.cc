/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <vector>

#include "macro_utils/dt_public_scope.h"
#include "engines/manager/opskernel_manager/ops_kernel_builder_manager.h"
#include "macro_utils/dt_public_unscope.h"

using namespace std;
using namespace testing;

namespace ge {

class UtestOpsKernelBuilderManager : public testing::Test {
 protected:
  void SetUp() {
  }
  void TearDown() {
  }
};

TEST_F(UtestOpsKernelBuilderManager, GetAllOpsKernelBuilders) {
    auto &instance = OpsKernelBuilderManager::Instance();
    EXPECT_EQ(instance.GetAllOpsKernelBuilders().size(), 2);
}

TEST_F(UtestOpsKernelBuilderManager, GetOpsKernelBuilder) {
    auto &instance = OpsKernelBuilderManager::Instance();
    EXPECT_EQ(instance.GetOpsKernelBuilder("name"), nullptr);
}


} // namespace ge
