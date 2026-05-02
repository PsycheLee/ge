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
#include <memory>
#include "graph/load/model_manager/va_pool_manager.h"
#include "tests/depends/ascendcl/src/ascendcl_stub.h"

namespace ge {
namespace {

class VaPoolManagerTest : public testing::Test {
 protected:
  void SetUp() override {
    stub_ = std::make_shared<AclRuntimeStub>();
    AclRuntimeStub::SetInstance(stub_);
  }

  void TearDown() override {
    AclRuntimeStub::Reset();
  }

  std::shared_ptr<AclRuntimeStub> stub_;
};

TEST_F(VaPoolManagerTest, InitSuccess) {
  VaPoolManager manager;
  Status ret = manager.Init(0U, 1024U, 16UL * 1024UL * 1024UL);
  EXPECT_EQ(ret, SUCCESS);
  EXPECT_EQ(manager.GetSegDefaultUsedOffset(), 1024U);
}

TEST_F(VaPoolManagerTest, AllocateSuccess) {
  VaPoolManager manager;
  manager.Init(0U, 0U, 16UL * 1024UL * 1024UL);

  VaPoolManager::AllocationResult result = manager.Allocate(128U);
  EXPECT_NE(result.va_ptr, nullptr);
  EXPECT_NE(result.host_addr, nullptr);
  EXPECT_EQ(manager.GetSegDefaultUsedOffset(), 128U);
}

TEST_F(VaPoolManagerTest, AllocateMultiple) {
  VaPoolManager manager;
  manager.Init(0U, 0U, 16UL * 1024UL * 1024UL);

  VaPoolManager::AllocationResult result1 = manager.Allocate(64U);
  VaPoolManager::AllocationResult result2 = manager.Allocate(64U);

  EXPECT_NE(result1.va_ptr, nullptr);
  EXPECT_NE(result2.va_ptr, nullptr);
  EXPECT_NE(result1.va_ptr, result2.va_ptr);
  EXPECT_EQ(manager.GetSegDefaultUsedOffset(), 128U);
}

TEST_F(VaPoolManagerTest, GetDefaultSegInfoSuccess) {
  VaPoolManager manager;
  manager.Init(0U, 0U, 16UL * 1024UL * 1024UL);

  VaPoolManager::SegDefaultInfo info = manager.GetDefaultSegInfo();
  EXPECT_NE(info.host_args, nullptr);
  EXPECT_NE(info.va_base, 0U);
}

TEST_F(VaPoolManagerTest, BindAllPhysicalMemorySuccess) {
  VaPoolManager manager;
  manager.Init(0U, 0U, 16UL * 1024UL * 1024UL);
  manager.Allocate(128U);

  Status ret = manager.BindAllPhysicalMemory();
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(VaPoolManagerTest, ReleaseSuccess) {
  VaPoolManager manager;
  manager.Init(0U, 0U, 16UL * 1024UL * 1024UL);
  manager.Allocate(128U);
  manager.BindAllPhysicalMemory();

  manager.Release();
  EXPECT_EQ(manager.GetSegDefaultUsedOffset(), 0U);
}

TEST_F(VaPoolManagerTest, H2DExtendedSegmentsNoExtended) {
  VaPoolManager manager;
  manager.Init(0U, 0U, 16UL * 1024UL * 1024UL);
  manager.Allocate(128U);

  Status ret = manager.H2DExtendedSegments(nullptr);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(VaPoolManagerTest, InitWithoutCustomSize) {
  VaPoolManager manager;
  Status ret = manager.Init(0U, 1024U);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(VaPoolManagerTest, AllocateBeforeInit) {
  VaPoolManager manager;
  VaPoolManager::AllocationResult result = manager.Allocate(128U);
  EXPECT_EQ(result.va_ptr, nullptr);
  EXPECT_EQ(result.host_addr, nullptr);
}

TEST_F(VaPoolManagerTest, GetDefaultSegInfoBeforeInit) {
  VaPoolManager manager;
  VaPoolManager::SegDefaultInfo info = manager.GetDefaultSegInfo();
  EXPECT_EQ(info.host_args, nullptr);
  EXPECT_EQ(info.va_base, 0U);
}

}  // namespace
}  // namespace ge