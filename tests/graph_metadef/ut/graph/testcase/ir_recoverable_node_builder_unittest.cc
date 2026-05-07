/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <memory>
#include <string>

#define protected public
#define private public

#include "external/graph/ir_recoverable_node_builder.h"
#include "graph/op_desc.h"
#include "graph/normal_graph/op_desc_impl.h"
#include "graph/ir/ir_meta.h"
#include "graph/utils/node_adapter.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/recover_ir_utils.h"
#include "graph/operator_reg.h"

#undef private
#undef protected

namespace ge {

// ===== 注册测试算子 =====

// 简单双输入算子
REG_OP(TestAddForIRBuilder)
    .INPUT(x1, TensorType({DT_FLOAT}))
    .INPUT(x2, TensorType({DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT}))
    .ATTR(axis, Int, 0)
    .OP_END_FACTORY_REG(TestAddForIRBuilder)

// 带可选输入的算子
REG_OP(TestConvForIRBuilder)
    .INPUT(x, TensorType({DT_FLOAT}))
    .INPUT(w, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(bias, TensorType({DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT}))
    .REQUIRED_ATTR(strides, ListInt)
    .ATTR(pad_mode, Int, 0)
    .OP_END_FACTORY_REG(TestConvForIRBuilder)

// 带动态输入/输出的算子
REG_OP(TestDynamicForIRBuilder)
    .DYNAMIC_INPUT(x, TensorType({DT_FLOAT}))
    .DYNAMIC_OUTPUT(y, TensorType({DT_FLOAT}))
    .ATTR(N, Int, 1)
    .OP_END_FACTORY_REG(TestDynamicForIRBuilder)

// ===== 测试类 =====

class IrRecoverableNodeBuilderTest : public testing::Test {
 protected:
  void SetUp() override {}
  void TearDown() override {}
};

// ===== 功能测试 =====

// 基本构建：Type + Name + Input + Output，验证 IR 恢复成功
TEST_F(IrRecoverableNodeBuilderTest, BuildBasic_RecoverIRSuccess) {
  Graph graph("test_graph");
  AscendString error_msg;

  auto node = IrRecoverableNodeBuilder(graph)
      .Type("TestAddForIRBuilder")
      .Name("add_node")
      .AddInput("x1")
      .AddInput("x2")
      .AddOutput("y")
      .Build(error_msg);

  ASSERT_NE(node, nullptr) << "Build failed: " << (error_msg.GetString() != nullptr ? error_msg.GetString() : "");

  // 验证节点已添加到图
  AscendString node_name;
  ASSERT_EQ(node->GetName(node_name), GRAPH_SUCCESS);
  EXPECT_STREQ(node_name.GetString(), "add_node");

  AscendString node_type;
  ASSERT_EQ(node->GetType(node_type), GRAPH_SUCCESS);
  EXPECT_STREQ(node_type.GetString(), "TestAddForIRBuilder");

  // 验证端口数量
  EXPECT_EQ(node->GetInputsSize(), 2U);
  EXPECT_EQ(node->GetOutputsSize(), 1U);
}

// 验证 IR inputs 被正确恢复
TEST_F(IrRecoverableNodeBuilderTest, BuildBasic_IrInputsRecovered) {
  Graph graph("test_graph");
  AscendString error_msg;

  auto node = IrRecoverableNodeBuilder(graph)
      .Type("TestAddForIRBuilder")
      .Name("add_node")
      .AddInput("x1")
      .AddInput("x2")
      .AddOutput("y")
      .Build(error_msg);

  ASSERT_NE(node, nullptr) << "Build failed: " << (error_msg.GetString() != nullptr ? error_msg.GetString() : "");

  // 通过 Node 获取 OpDesc 验证 IR 恢复结果
  auto node_ptr = NodeAdapter::GNode2Node(*node);
  ASSERT_NE(node_ptr, nullptr);
  auto op_desc = node_ptr->GetOpDesc();
  ASSERT_NE(op_desc, nullptr);

  const auto &ir_inputs = op_desc->GetIrInputs();
  EXPECT_EQ(ir_inputs.size(), 2U);
  EXPECT_EQ(ir_inputs[0].first, "x1");
  EXPECT_EQ(ir_inputs[1].first, "x2");
}

// 验证 IR outputs 被正确恢复
TEST_F(IrRecoverableNodeBuilderTest, BuildBasic_IrOutputsRecovered) {
  Graph graph("test_graph");
  AscendString error_msg;

  auto node = IrRecoverableNodeBuilder(graph)
      .Type("TestAddForIRBuilder")
      .Name("add_node")
      .AddInput("x1")
      .AddInput("x2")
      .AddOutput("y")
      .Build(error_msg);

  ASSERT_NE(node, nullptr);

  auto node_ptr = NodeAdapter::GNode2Node(*node);
  auto op_desc = node_ptr->GetOpDesc();

  const auto &ir_outputs = op_desc->GetIrOutputs();
  EXPECT_EQ(ir_outputs.size(), 1U);
  EXPECT_EQ(ir_outputs[0].first, "y");
}

// 验证 IR attr names 被正确恢复
TEST_F(IrRecoverableNodeBuilderTest, BuildBasic_IrAttrNamesRecovered) {
  Graph graph("test_graph");
  AscendString error_msg;

  auto node = IrRecoverableNodeBuilder(graph)
      .Type("TestAddForIRBuilder")
      .Name("add_node")
      .AddInput("x1")
      .AddInput("x2")
      .AddOutput("y")
      .Build(error_msg);

  ASSERT_NE(node, nullptr);

  auto node_ptr = NodeAdapter::GNode2Node(*node);
  auto op_desc = node_ptr->GetOpDesc();

  const auto &ir_attr_names = op_desc->GetIrAttrNames();
  EXPECT_FALSE(ir_attr_names.empty());
  // TestAddForIRBuilder 注册了一个属性: axis
  bool has_axis = false;
  for (const auto &name : ir_attr_names) {
    if (name == "axis") {
      has_axis = true;
      break;
    }
  }
  EXPECT_TRUE(has_axis);
}

// 验证默认属性被补全
TEST_F(IrRecoverableNodeBuilderTest, BuildBasic_DefaultAttrRecovered) {
  Graph graph("test_graph");
  AscendString error_msg;

  auto node = IrRecoverableNodeBuilder(graph)
      .Type("TestAddForIRBuilder")
      .Name("add_node")
      .AddInput("x1")
      .AddInput("x2")
      .AddOutput("y")
      .Build(error_msg);

  ASSERT_NE(node, nullptr);

  // axis 默认值为 0
  int64_t axis_val = -1;
  AscendString axis_name("axis");
  EXPECT_EQ(node->GetAttr(axis_name, axis_val), GRAPH_SUCCESS);
  EXPECT_EQ(axis_val, 0);
}

// 用户属性设置，验证不被 Recover 覆盖
TEST_F(IrRecoverableNodeBuilderTest, BuildWithAttr_UserAttrPreserved) {
  Graph graph("test_graph");
  AscendString error_msg;

  AttrValue axis_val;
  axis_val.SetAttrValue(static_cast<int64_t>(42));

  auto node = IrRecoverableNodeBuilder(graph)
      .Type("TestAddForIRBuilder")
      .Name("add_node")
      .AddInput("x1")
      .AddInput("x2")
      .AddOutput("y")
      .Attr("axis", axis_val)
      .Build(error_msg);

  ASSERT_NE(node, nullptr);

  // 用户设置的值应保留
  int64_t result = -1;
  AscendString axis_name("axis");
  EXPECT_EQ(node->GetAttr(axis_name, result), GRAPH_SUCCESS);
  EXPECT_EQ(result, 42);
}

// 带可选输入的算子：只连接必选输入
TEST_F(IrRecoverableNodeBuilderTest, BuildWithOptionalInput_OnlyRequiredConnected) {
  Graph graph("test_graph");
  AscendString error_msg;

  auto node = IrRecoverableNodeBuilder(graph)
      .Type("TestConvForIRBuilder")
      .Name("conv_node")
      .AddInput("x")
      .AddInput("w")
      .AddOutput("y")
      .Build(error_msg);

  ASSERT_NE(node, nullptr) << "Build failed: " << (error_msg.GetString() != nullptr ? error_msg.GetString() : "");

  auto node_ptr = NodeAdapter::GNode2Node(*node);
  auto op_desc = node_ptr->GetOpDesc();

  const auto &ir_inputs = op_desc->GetIrInputs();
  EXPECT_EQ(ir_inputs.size(), 3U);  // x, w, bias

  // required attr 应该还在（Recover 不删除 required attr）
  const auto &ir_attr_names = op_desc->GetIrAttrNames();
  bool has_strides = false;
  for (const auto &name : ir_attr_names) {
    if (name == "strides") {
      has_strides = true;
      break;
    }
  }
  EXPECT_TRUE(has_strides);
}

// 动态输入/输出
TEST_F(IrRecoverableNodeBuilderTest, BuildDynamicInputOutput) {
  Graph graph("test_graph");
  AscendString error_msg;

  auto node = IrRecoverableNodeBuilder(graph)
      .Type("TestDynamicForIRBuilder")
      .Name("dynamic_node")
      .AddDynamicInput("x", 3)
      .AddDynamicOutput("y", 2)
      .Build(error_msg);

  ASSERT_NE(node, nullptr) << "Build failed: " << (error_msg.GetString() != nullptr ? error_msg.GetString() : "");

  // 验证展开后的端口数量
  EXPECT_EQ(node->GetInputsSize(), 3U);  // x0, x1, x2
  EXPECT_EQ(node->GetOutputsSize(), 2U); // y0, y1
}

// 带描述的输入/输出
TEST_F(IrRecoverableNodeBuilderTest, BuildWithTensorDesc) {
  Graph graph("test_graph");
  AscendString error_msg;

  TensorDesc x_desc(Shape({3, 4}), FORMAT_ND, DT_FLOAT);
  TensorDesc y_desc(Shape({3, 4}), FORMAT_ND, DT_FLOAT);

  auto node = IrRecoverableNodeBuilder(graph)
      .Type("TestAddForIRBuilder")
      .Name("add_node")
      .AddInput("x1", x_desc)
      .AddInput("x2", x_desc)
      .AddOutput("y", y_desc)
      .Build(error_msg);

  ASSERT_NE(node, nullptr);

  // 验证输入描述符
  TensorDesc result_desc;
  EXPECT_EQ(node->GetInputDesc(0, result_desc), GRAPH_SUCCESS);
  EXPECT_EQ(result_desc.GetDataType(), DT_FLOAT);

  auto shape = result_desc.GetShape();
  EXPECT_EQ(shape.GetDimNum(), 2U);
  EXPECT_EQ(shape.GetDim(0), 3);
  EXPECT_EQ(shape.GetDim(1), 4);
}

// ===== 异常测试 =====

// Type 未设置
TEST_F(IrRecoverableNodeBuilderTest, BuildWithoutType_ReturnsNullptr) {
  Graph graph("test_graph");
  AscendString error_msg;

  auto node = IrRecoverableNodeBuilder(graph)
      .Name("no_type_node")
      .AddInput("x")
      .AddOutput("y")
      .Build(error_msg);

  EXPECT_EQ(node, nullptr);
  EXPECT_NE(error_msg.GetString(), nullptr);
  EXPECT_NE(std::string(error_msg.GetString()).find("Type"), std::string::npos);
}

// 未注册的算子类型：Build 返回 nullptr
TEST_F(IrRecoverableNodeBuilderTest, BuildWithUnregisteredType_ReturnsNullptr) {
  Graph graph("test_graph");
  AscendString error_msg;

  auto node = IrRecoverableNodeBuilder(graph)
      .Type("NonExistentOp")
      .Name("bad_node")
      .AddInput("x")
      .AddOutput("y")
      .Build(error_msg);

  EXPECT_EQ(node, nullptr);
  EXPECT_NE(error_msg.GetString(), nullptr);
  EXPECT_NE(std::string(error_msg.GetString()).find("not registered"), std::string::npos);
}

// Build 后再次调用 Build 应返回 nullptr
TEST_F(IrRecoverableNodeBuilderTest, BuildCalledTwice_ReturnsNullptrOnSecondCall) {
  Graph graph("test_graph");
  AscendString error_msg;

  auto builder = std::make_unique<IrRecoverableNodeBuilder>(graph);
  auto node1 = builder->Type("TestAddForIRBuilder")
      .Name("add_node")
      .AddInput("x1")
      .AddInput("x2")
      .AddOutput("y")
      .Build(error_msg);

  ASSERT_NE(node1, nullptr);

  // 第二次调用 Build 应失败
  auto node2 = builder->Build(error_msg);
  EXPECT_EQ(node2, nullptr);
  EXPECT_NE(error_msg.GetString(), nullptr);
  EXPECT_NE(std::string(error_msg.GetString()).find("already been called"), std::string::npos);
}

// ===== 与 torchair 状态一致性测试 =====

// 验证 Build 后的 OpDesc 状态与 torchair 反序列化一致
TEST_F(IrRecoverableNodeBuilderTest, OpDescStateMatchesTorchairPattern) {
  Graph graph("test_graph");
  AscendString error_msg;

  auto node = IrRecoverableNodeBuilder(graph)
      .Type("TestAddForIRBuilder")
      .Name("add_node")
      .AddInput("x1")
      .AddInput("x2")
      .AddOutput("y")
      .Build(error_msg);

  ASSERT_NE(node, nullptr);

  auto node_ptr = NodeAdapter::GNode2Node(*node);
  auto op_desc = node_ptr->GetOpDesc();

  // Recover 后 IR 信息应该非空
  EXPECT_FALSE(op_desc->GetIrInputs().empty());
  EXPECT_FALSE(op_desc->GetIrOutputs().empty());
  EXPECT_FALSE(op_desc->GetIrAttrNames().empty());

  // input_name_idx_ 应该有值（由 AddInputDesc 填充）
  auto all_input_names = op_desc->GetAllInputNames();
  EXPECT_EQ(all_input_names.size(), 2U);

  // register_input_name_ 应该有值（由 AddInputDesc -> AddRegisterInputName 填充）
  EXPECT_EQ(op_desc->GetRegisterInputName().size(), 2U);
}

}  // namespace ge
