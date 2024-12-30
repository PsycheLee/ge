/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <memory>

#include "graph/anchor.h"
#include "graph/attr_value.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "omg/omg_inner_types.h"

#include "macro_utils/dt_public_scope.h"
#include "graph/manager/mem_manager.h"
#include "graph/manager/active_memory_allocator.h"
#include "macro_utils/dt_public_unscope.h"

using namespace std;
using namespace testing;
using namespace ge;
using domi::GetContext;

class UtestActiveMemoryAllocatorTest : public testing::Test {
 protected:
  void SetUp() {}

  void TearDown() {}
};

TEST_F(UtestActiveMemoryAllocatorTest, RemoveAllocatorByDeviceId_Success) {
  auto allocator_origin = SessionMemAllocator<ExpandableActiveMemoryAllocator>::Instance().GetMemAllocator(1, 0);
  SessionMemAllocator<ExpandableActiveMemoryAllocator>::Instance().RemoveAllocator(1, 0);
  auto allocator_new = SessionMemAllocator<ExpandableActiveMemoryAllocator>::Instance().GetMemAllocator(1, 0);
  EXPECT_NE(allocator_new, allocator_origin);
}

TEST_F(UtestActiveMemoryAllocatorTest, RemoveAllocatorByDeviceId_DeviceAbsent) {
  auto allocator_origin = SessionMemAllocator<ExpandableActiveMemoryAllocator>::Instance().GetMemAllocator(1, 0);
  SessionMemAllocator<ExpandableActiveMemoryAllocator>::Instance().RemoveAllocator(1, 2);
  auto allocator_new = SessionMemAllocator<ExpandableActiveMemoryAllocator>::Instance().GetMemAllocator(1, 0);
  EXPECT_TRUE(allocator_new == allocator_origin);
}

TEST_F(UtestActiveMemoryAllocatorTest, RemoveAllocatorByDeviceId_SessionIdAbsent) {
  auto allocator_origin = SessionMemAllocator<ExpandableActiveMemoryAllocator>::Instance().GetMemAllocator(1, 0);
  SessionMemAllocator<ExpandableActiveMemoryAllocator>::Instance().RemoveAllocator(2, 2);
  auto allocator_new = SessionMemAllocator<ExpandableActiveMemoryAllocator>::Instance().GetMemAllocator(1, 0);
  EXPECT_TRUE(allocator_new == allocator_origin);
}

TEST_F(UtestActiveMemoryAllocatorTest, RemoveAllocatorBySessionId_Success) {
  auto allocator_origin = SessionMemAllocator<ExpandableActiveMemoryAllocator>::Instance().GetMemAllocator(1, 0);
  SessionMemAllocator<ExpandableActiveMemoryAllocator>::Instance().RemoveAllocator(1);
  auto allocator_new = SessionMemAllocator<ExpandableActiveMemoryAllocator>::Instance().GetMemAllocator(1, 0);
  EXPECT_NE(allocator_new, allocator_origin);
}

TEST_F(UtestActiveMemoryAllocatorTest, RemoveAllocatorBySessionId_SessionIdAbsent) {
  auto allocator_origin = SessionMemAllocator<ExpandableActiveMemoryAllocator>::Instance().GetMemAllocator(1, 0);
  SessionMemAllocator<ExpandableActiveMemoryAllocator>::Instance().RemoveAllocator(2);
  auto allocator_new = SessionMemAllocator<ExpandableActiveMemoryAllocator>::Instance().GetMemAllocator(1, 0);
  EXPECT_TRUE(allocator_new == allocator_origin);
}
