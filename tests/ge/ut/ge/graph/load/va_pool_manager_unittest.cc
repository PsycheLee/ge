/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/load/model_manager/va_pool_manager.h"
#include <gtest/gtest.h>

namespace ge {

class UtestVaPoolManager : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

TEST_F(UtestVaPoolManager, Init_Success) {
  VaPoolManager va_pool;
  Status ret = va_pool.Init(0, 1024ULL, 4ULL * 1024ULL * 1024ULL);
  EXPECT_EQ(ret, SUCCESS);
  
  EXPECT_EQ(va_pool.GetBuiltInTotalLen(), 1024ULL);
}

TEST_F(UtestVaPoolManager, Allocate_Success) {
  VaPoolManager va_pool;
  va_pool.Init(0, 1024ULL, 4ULL * 1024ULL * 1024ULL);
  
  AllocationResult result = va_pool.Allocate(1024ULL);
  EXPECT_EQ(result.status, SUCCESS);
  EXPECT_NE(result.va_ptr, nullptr);
  EXPECT_NE(result.host_addr, nullptr);
  EXPECT_EQ(result.segment_index, 0U);
  
  size_t used_offset = va_pool.GetSegDefaultUsedOffset();
  EXPECT_GE(used_offset, 1024ULL);
}

TEST_F(UtestVaPoolManager, Allocate_MultipleTimes_Success) {
  VaPoolManager va_pool;
  va_pool.Init(0, 2048ULL, 4ULL * 1024ULL * 1024ULL);
  
  AllocationResult result1 = va_pool.Allocate(512ULL);
  EXPECT_EQ(result1.status, SUCCESS);
  
  AllocationResult result2 = va_pool.Allocate(512ULL);
  EXPECT_EQ(result2.status, SUCCESS);
  
  EXPECT_EQ(result1.segment_index, result2.segment_index);  // same segment
  
  size_t used_offset = va_pool.GetSegDefaultUsedOffset();
  EXPECT_GE(used_offset, 1024ULL);
}

TEST_F(UtestVaPoolManager, GetDefaultSegInfo_Success) {
  VaPoolManager va_pool;
  va_pool.Init(0, 1024ULL, 4ULL * 1024ULL * 1024ULL);
  
  VaPoolManager::SegDefaultInfo seg_info = va_pool.GetDefaultSegInfo();
  EXPECT_NE(seg_info.host_args.get(), nullptr);
  EXPECT_NE(seg_info.va_base, 0ULL);
}

TEST_F(UtestVaPoolManager, GetBuiltInTotalLen_Success) {
  VaPoolManager va_pool;
  size_t built_in_len = 4096ULL;
  va_pool.Init(0, built_in_len, 4ULL * 1024ULL * 1024ULL);
  
  EXPECT_EQ(va_pool.GetBuiltInTotalLen(), built_in_len);
}

TEST_F(UtestVaPoolManager, HasCustomOp_True_AfterInit) {
  VaPoolManager va_pool;
  va_pool.Init(0, 1024ULL, 4ULL * 1024ULL * 1024ULL);
  
  EXPECT_TRUE(va_pool.HasCustomOp());  // Init sets has_custom_op_ = true
}

TEST_F(UtestVaPoolManager, Release_Success) {
  VaPoolManager va_pool;
  va_pool.Init(0, 1024ULL, 4ULL * 1024ULL * 1024ULL);
  
  va_pool.Allocate(512ULL);
  
  va_pool.Release();
  
  size_t used_offset = va_pool.GetSegDefaultUsedOffset();
  EXPECT_EQ(used_offset, 0ULL);
}

}  // namespace ge