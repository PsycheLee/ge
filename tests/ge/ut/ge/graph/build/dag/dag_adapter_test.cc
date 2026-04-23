/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include "graph/build/stream/dag_adapter.h"
#include "graph/build/dag/dag_types.h"
#include "framework/common/ge_inner_error_codes.h"

namespace minidag {

class DAGAdapterToGEStatusTest : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

// Test 1: SUCCESS 映射
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusSuccess) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::SUCCESS), ge::GRAPH_SUCCESS);
}

// Test 2: FAILED 映射
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusFailed) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::FAILED), ge::GRAPH_FAILED);
}

// Test 3: INVALID_NODE 映射
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusInvalidNode) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::INVALID_NODE), ge::GE_GRAPH_PARAM_NULLPTR);
}

// Test 4: INVALID_EDGE 映射
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusInvalidEdge) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::INVALID_EDGE), ge::GE_GRAPH_PARAM_NULLPTR);
}

// Test 5: DUPLICATE_NODE 映射
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusDuplicateNode) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::DUPLICATE_NODE), ge::GE_GRAPH_GRAPH_ALREADY_EXIST);
}

// Test 6: NODE_NOT_FOUND 映射
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusNodeNotFound) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(graphStatus::NODE_NOT_FOUND), ge::GE_GRAPH_GRAPH_NOT_EXIST);
}

// Test 7: 未知错误码返回 GRAPH_FAILED
TEST_F(DAGAdapterToGEStatusTest, ToGEStatusUnknown) {
  EXPECT_EQ(DAGAdapter::ToGEStatus(static_cast<graphStatus>(999)), ge::GRAPH_FAILED);
}

}  // namespace minidag