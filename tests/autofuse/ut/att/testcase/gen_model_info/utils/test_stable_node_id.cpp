/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "utils/stable_node_id.h"

namespace att {
namespace test {

class TestStableNodeId : public ::testing::Test {
 public:
  static void SetUpTestCase() {}
  static void TearDownTestCase() {}
  void SetUp() override {}
  void TearDown() override {}
};

// 测试用例 1：测试 GetVarPrefix 格式（包含形状信息）
TEST_F(TestStableNodeId, TestGetVarPrefixWithShapes) {
  StableNodeId id;
  id.op_type = "Mul";
  id.input_shapes = {"[32,64]"};
  id.output_shapes = {"[32,64]"};

  std::string prefix = id.GetVarPrefix();
  EXPECT_EQ(prefix, "Mul_in[32,64]_out[32,64]");
}

// 测试用例 2：测试多个输入形状
TEST_F(TestStableNodeId, TestMultipleInputShapes) {
  StableNodeId id;
  id.op_type = "Add";
  id.input_shapes = {"[32,64]", "[32,64]"};
  id.output_shapes = {"[32,64]"};

  std::string prefix = id.GetVarPrefix();
  EXPECT_EQ(prefix, "Add_in[32,64],[32,64]_out[32,64]");
}

// 测试用例 3：测试空形状情况
TEST_F(TestStableNodeId, TestEmptyShapes) {
  StableNodeId id;
  id.op_type = "Scalar";
  // input_shapes 和 output_shapes 默认为空

  std::string prefix = id.GetVarPrefix();
  EXPECT_EQ(prefix, "Scalar_in[]_out[]");
}

// 测试用例 4：测试单输入单输出
TEST_F(TestStableNodeId, TestSingleShape) {
  StableNodeId id;
  id.op_type = "Reduce";
  id.input_shapes = {"[1024]"};
  id.output_shapes = {"[1]"};

  std::string prefix = id.GetVarPrefix();
  EXPECT_EQ(prefix, "Reduce_in[1024]_out[1]");
}

// 测试用例 5：测试多维度形状
TEST_F(TestStableNodeId, TestMultiDimShapes) {
  StableNodeId id;
  id.op_type = "Conv2D";
  id.input_shapes = {"[1,64,56,56]", "[64,64,3,3]"};
  id.output_shapes = {"[1,64,56,56]"};

  std::string prefix = id.GetVarPrefix();
  EXPECT_EQ(prefix, "Conv2D_in[1,64,56,56],[64,64,3,3]_out[1,64,56,56]");
}

// 测试用例 6：测试变量名不含随机性信息
TEST_F(TestStableNodeId, TestNoRandomInfo) {
  StableNodeId id;
  id.op_type = "Mul";
  id.input_shapes = {"[32,64]"};
  id.output_shapes = {"[32,64]"};

  std::string prefix = id.GetVarPrefix();

  // 验证不包含索引（topo_index 已移除）
  EXPECT_TRUE(prefix.find("42") == std::string::npos);
  EXPECT_TRUE(prefix.find("idx") == std::string::npos);

  // 验证包含算子类型和形状
  EXPECT_TRUE(prefix.find("Mul") != std::string::npos);
  EXPECT_TRUE(prefix.find("[32,64]") != std::string::npos);
}

} // namespace test
} // namespace att
