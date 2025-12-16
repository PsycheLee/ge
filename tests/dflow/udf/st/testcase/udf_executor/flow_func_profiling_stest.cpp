/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "toolchain/profiling/udf_profiling_manager.h"

namespace FlowFunc {
class ProfilingSTest : public testing::Test {
 protected:
  virtual void SetUp() {}

  virtual void TearDown() {}
};

TEST_F(ProfilingSTest, profiling_not_support) {
  EXPECT_EQ(UdfProfilingManager::GetInstance().Report(), FLOW_FUNC_ERR_NOT_SUPPORT);
}
}  // namespace FlowFunc
