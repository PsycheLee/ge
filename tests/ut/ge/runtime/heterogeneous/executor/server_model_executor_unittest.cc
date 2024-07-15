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
#include <thread>
#include "common/ge_inner_attrs.h"

#include "macro_utils/dt_public_scope.h"
#include "executor/server_model_executor.h"
#include "macro_utils/dt_public_unscope.h"

using namespace std;
using namespace ::testing;

namespace ge {
class ServerModelExecutorTest : public testing::Test {
 protected:
  void SetUp() override {
  }
  void TearDown() override {
  }
};

TEST_F(ServerModelExecutorTest, TestLoadModel) {
  ServerModelExecutor executor;
  uint32_t model_id;
  auto root_model = std::make_shared<GeRootModel>();
  auto ret = executor.LoadModel(root_model, 6, model_id);
  EXPECT_NE(ret, SUCCESS);
  ret = executor.LoadModel(root_model, 2, model_id);
  EXPECT_NE(ret, SUCCESS);
  executor.UnloadModel();
}
}  // namespace ge


