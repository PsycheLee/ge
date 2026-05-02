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
#include "graph/load/model_manager/task_info/ge/custom_task_info.h"
#include "exe_graph/runtime/update_host_args_context.h"
#include "exe_graph/runtime/annotated_kernel_args.h"

namespace ge {
namespace {

class CustomTaskInfoTest : public testing::Test {
 protected:
  void SetUp() override {}
};

TEST_F(CustomTaskInfoTest, IsArgsUpdateSinkableOpDefaultFalse) {
  CustomTaskInfo task_info;
  EXPECT_FALSE(task_info.IsArgsUpdateSinkableOp());
}

TEST_F(CustomTaskInfoTest, GetArgsSizeDefaultZero) {
  CustomTaskInfo task_info;
  EXPECT_EQ(task_info.GetArgsSize(), 0U);
}

TEST_F(CustomTaskInfoTest, GetHostArgsOffsetDefaultZero) {
  CustomTaskInfo task_info;
  EXPECT_EQ(task_info.GetHostArgsOffset(), 0U);
}

TEST_F(CustomTaskInfoTest, GetTaskArgsRefreshInfosEmpty) {
  CustomTaskInfo task_info;
  std::vector<TaskArgsRefreshInfo> infos;
  Status ret = task_info.GetTaskArgsRefreshInfos(infos);
  EXPECT_EQ(ret, SUCCESS);
  EXPECT_TRUE(infos.empty());
}

TEST_F(CustomTaskInfoTest, UpdateHostArgsWithoutSinkableOp) {
  CustomTaskInfo task_info;
  std::vector<uint64_t> active_mem_base_addr;
  uint8_t host_args[64U] = {0U};
  Status ret = task_info.UpdateHostArgs(active_mem_base_addr, host_args, 64U);
  EXPECT_EQ(ret, SUCCESS);
}

}  // namespace
}  // namespace ge