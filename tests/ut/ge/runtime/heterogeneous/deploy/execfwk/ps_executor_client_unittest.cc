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
#include <string>
#include <map>
#include <runtime_stub.h>
#include "framework/common/debug/ge_log.h"
#include "hccl/hccl_types.h"
#include "graph/ge_local_context.h"
#include "macro_utils/dt_public_scope.h"
#include "common/subprocess/subprocess_manager.h"
#include "deploy/execfwk/ps_executor_client.h"
#include "macro_utils/dt_public_unscope.h"

namespace ge {
class PsExecutorClientTest : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {
    RuntimeStub::Reset();
  }
};

TEST_F(PsExecutorClientTest, PsExecutorClient_Init_Succeed) {
  PsExecutorClient client(0);
  std::map<std::string, std::string> kv_args;
  EXPECT_EQ(client.GenerateKvArgs(kv_args), SUCCESS);
}
}  // namespace ge
