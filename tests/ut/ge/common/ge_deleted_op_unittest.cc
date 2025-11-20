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
#include "engines/local_engine/ops_kernel_store/op/ge_deleted_op.h"
#include "engines/local_engine/ops_kernel_store/ge_local_ops_kernel_builder.h"
#include "macro_utils/dt_public_unscope.h"
#include "ge_local_context.h"
#include "toolchain/dlog_pub.h"
#include "optimization_option_registry.h"

using namespace std;
using namespace testing;

namespace ge {
namespace ge_local{

class UtestGeDeletedOp : public testing::Test {
 protected:
  void SetUp() {
  }
  void TearDown() {
  }
};

TEST_F(UtestGeDeletedOp, Normal) {
  RunContext runContext;
  OpDescPtr opdesc = std::make_shared<OpDesc>("test", "test");
  ComputeGraphPtr graph;
  const NodePtr node = std::make_shared<Node>(opdesc, graph);
  std::shared_ptr<GeDeletedOp> op = std::make_shared<GeDeletedOp>(*node, runContext);
  EXPECT_EQ(op->Run(), FAILED);
}

TEST_F(UtestGeDeletedOp, Shape) {
  RunContext runContext;
  OpDescPtr opdesc = std::make_shared<OpDesc>("test", "Shape");
  GetThreadLocalContext().GetOo().Initialize({}, OptionRegistry::GetInstance().GetRegisteredOptTable());
  ComputeGraphPtr graph;
  const NodePtr node = std::make_shared<Node>(opdesc, graph);
  std::shared_ptr<GeDeletedOp> op = std::make_shared<GeDeletedOp>(*node, runContext);
  EXPECT_EQ(op->Run(), FAILED);
}

TEST_F(UtestGeDeletedOp, Shape_ConsantFoling_Off) {
  RunContext runContext;
  OpDescPtr opdesc = std::make_shared<OpDesc>("test", "Shape");
  GetThreadLocalContext().GetOo().Initialize({{ge::OO_LEVEL, "O1"}, {ge::OO_CONSTANT_FOLDING, "false"}}, OptionRegistry::GetInstance().GetRegisteredOptTable());

  ComputeGraphPtr graph;
  const NodePtr node = std::make_shared<Node>(opdesc, graph);
  std::shared_ptr<GeDeletedOp> op = std::make_shared<GeDeletedOp>(*node, runContext);
  EXPECT_EQ(op->Run(), FAILED);
  GetThreadLocalContext().SetGlobalOption({});
}

TEST_F(UtestGeDeletedOp, Shape_ConsantFoling_On) {
  RunContext runContext;
  OpDescPtr opdesc = std::make_shared<OpDesc>("test", "Shape");
  GetThreadLocalContext().GetOo().Initialize({{ge::OO_LEVEL, "O3"}}, OptionRegistry::GetInstance().GetRegisteredOptTable());
  ComputeGraphPtr graph;
  const NodePtr node = std::make_shared<Node>(opdesc, graph);
  std::shared_ptr<GeDeletedOp> op = std::make_shared<GeDeletedOp>(*node, runContext);
  EXPECT_EQ(op->Run(), FAILED);
}

}
} // namespace ge
