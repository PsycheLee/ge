/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/


#include <gtest/gtest.h>
#include "faker/space_registry_faker.h"
#include <map>
#include <numeric>
#include "graph/attribute_group/attr_group_symbolic_desc.h"
#include "graph/utils/graph_utils.h"
#include "utils/autofuse_attrs.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_inference.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_symbolizer.h"
#include "compiler/graph/passes/feature/auto_fuse_pass.h"
#include "graph/ge_local_context.h"
#include "toolchain/slog.h"
#include "framework/ge_runtime_stub/include/common/env_path.h"
#include "graph/ascendc_ir/ascendc_ir_core/ascendc_ir.h"
#include "tests/framework/ge_runtime_stub/include/common/topo_checker.h"
#include "tests/framework/ge_runtime_stub/include/common/summary_checker.h"
#include "tests/framework/ge_runtime_stub/include/faker/space_registry_faker.h"
#include "mmpa/mmpa_api.h"
#include "graph/debug/ge_attr_define.h"
#include "framework/ge_runtime_stub/include/common/compliant_share_graph.h"
#include "attribute_group/attr_group_shape_env.h"
#include "easy_graph/builder/graph_dsl.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "ge_graph_dsl/op_desc/op_desc_cfg_box.h"
#include "graph/operator_reg.h"

namespace ge {
class AutofuserUT : public testing::Test {
  void SetUp() override {
    gert::SpaceRegistryFaker::CreateDefaultSpaceRegistry();
    setenv("AUTOFUSE_FLAGS", "--enable_autofuse=true", 1);
  }
  void TearDown() override {
    unsetenv("AUTOFUSE_FLAGS");
  }
};

REG_OP(Tile)
    .INPUT(x, TensorType::BasicType())
    .INPUT(multiples, TensorType::IndexNumberType())
    .OUTPUT(y, TensorType::BasicType())
    .OP_END_FACTORY_REG(Tile)

REG_OP(Fill)
    .INPUT(dims, TensorType::IndexNumberType())
    .INPUT(value, TensorType({DT_FLOAT, DT_DOUBLE, DT_INT32, DT_UINT8, DT_INT16,
                              DT_INT8, DT_COMPLEX64, DT_INT64, DT_BOOL, DT_QINT8,
                              DT_QUINT8, DT_QINT32, DT_QINT16, DT_QUINT16, DT_UINT16,
                              DT_COMPLEX128, DT_FLOAT16, DT_UINT32, DT_UINT64}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_DOUBLE, DT_INT32, DT_UINT8, DT_INT16,
                              DT_INT8, DT_COMPLEX64, DT_INT64, DT_BOOL, DT_QINT8,
                              DT_QUINT8, DT_QINT32, DT_QINT16, DT_QUINT16, DT_UINT16,
                              DT_COMPLEX128, DT_FLOAT16, DT_UINT32, DT_UINT64}))
    .OP_END_FACTORY_REG(Fill)

/*
 * 普通的fuse流程
 */
//TEST_F(AutofuserUT, AddFuse) {
//  const auto graph = cg::BuildAbsAddReluReluGraph({4, 5, 6});
//  ASSERT_NE(graph, nullptr);
//  std::vector<GeTensor> inputs;
//  GeTensorDesc td;
//  td.SetShape((GeShape({4, 5, 6})));
//  td.SetOriginShape((GeShape({4, 5, 6})));
//  inputs.emplace_back(td);
//
//  ASSERT_EQ(SymbolicShapeSymbolizer::Symbolize(graph, inputs), SUCCESS);
//  AutoFusePass pass;
//  EXPECT_EQ(pass.Run(graph), ge::SUCCESS);
//}

TEST_F(AutofuserUT, Symbolic_AllConstDimValue_AllConstSymbol) {
  const auto graph = cg::BuildAddGraph({-1, -1, -1}, {-1, -1, -1});
  ASSERT_NE(graph, nullptr);

  std::vector<GeTensor> inputs;
  GeTensorDesc td;
  td.SetShape((GeShape({4, 5, 6})));
  td.SetOriginShape((GeShape({4, 5, 6})));
  inputs.emplace_back(td);
  inputs.emplace_back(td);

  ASSERT_EQ(SymbolicShapeSymbolizer::Symbolize(graph, inputs), SUCCESS);
  SymbolicShapeInference symbolic_shape_inference;
  ASSERT_EQ(symbolic_shape_inference.Infer(graph), SUCCESS);

  auto data0 = graph->FindNode("input_0");
  ASSERT_NE(data0, nullptr);
  auto attr0 = data0->GetOpDescBarePtr()->GetOutputDescPtr(0)->GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr0, nullptr);
  auto input_symbol_shape0 = attr0->symbolic_tensor.GetOriginSymbolShape();
  ASSERT_EQ(input_symbol_shape0.GetDimNum(), 3);
  EXPECT_EQ(std::string(input_symbol_shape0.GetDim(0).Serialize().get()), "s3");
  EXPECT_EQ(std::string(input_symbol_shape0.GetDim(1).Serialize().get()), "s4");
  EXPECT_EQ(std::string(input_symbol_shape0.GetDim(2).Serialize().get()), "s5");

  auto data1 = graph->FindNode("input_1");
  ASSERT_NE(data1, nullptr);
  auto attr1 = data1->GetOpDescBarePtr()->GetOutputDescPtr(0)->GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr1, nullptr);
  auto input_symbol_shape1 = attr1->symbolic_tensor.GetOriginSymbolShape();
  ASSERT_EQ(input_symbol_shape1.GetDimNum(), 3);
  EXPECT_EQ(std::string(input_symbol_shape1.GetDim(0).Serialize().get()), "s3");
  EXPECT_EQ(std::string(input_symbol_shape1.GetDim(1).Serialize().get()), "s4");
  EXPECT_EQ(std::string(input_symbol_shape1.GetDim(2).Serialize().get()), "s5");
}

TEST_F(AutofuserUT, Symbolic_DynamicShapeTest_InputIsEmpty_Fail) {
  const auto graph = cg::BuildAddGraph({-1, -1, -1}, {1, -1, 3});
  ASSERT_NE(graph, nullptr);

  std::vector<GeTensor> inputs;
  GeTensorDesc td;
  td.SetShape((GeShape()));
  td.SetOriginShape((GeShape()));
  inputs.emplace_back(td);
  inputs.emplace_back(td);
  ASSERT_NE(SymbolicShapeSymbolizer::Symbolize(graph, inputs), SUCCESS); // test input not match
}

TEST_F(AutofuserUT, test_decompose_const_not_needed) {
  auto dtype = DT_INT32;
  auto shape = GeShape(std::vector<int64_t>({2, 128, 128}));
  GeTensorDesc desc(shape, FORMAT_ND, dtype);
  auto num_elements = shape.GetShapeSize();
  std::vector<int32_t> buffer(shape.GetShapeSize());
  auto const_tensor = std::make_shared<GeTensor>(desc, reinterpret_cast<uint8_t *>(buffer.data()),
                                                 GetSizeByDataType(dtype) * num_elements);
  auto const_0 = OP_CFG(CONSTANT)
                     .TensorDesc(desc.GetFormat(), dtype, shape.GetDims())
                     .OutCnt(1)
                     .Weight(const_tensor)
                     .Build("const_0");
  DEF_GRAPH(test_graph) {
    CHAIN(NODE(const_0)->NODE("output_0", NETOUTPUT));
  };
  auto graph = ToComputeGraph(test_graph);
  AutoFusePass pass;
  EXPECT_EQ(pass.Run(graph), SUCCESS);
  EXPECT_TRUE(graph->FindNode("const_0") != nullptr);
}

TEST_F(AutofuserUT, test_decompose_const_not_broadcasted) {
  auto dtype = DT_INT32;
  auto shape = GeShape(std::vector<int64_t>({32, 1024, 1024}));
  GeTensorDesc desc(shape, FORMAT_ND, dtype);
  auto num_elements = shape.GetShapeSize();
  std::vector<int32_t> buffer(shape.GetShapeSize());
  std::iota(buffer.begin(), buffer.end(), 0);
  auto const_tensor = std::make_shared<GeTensor>(desc, reinterpret_cast<uint8_t *>(buffer.data()),
                                                 GetSizeByDataType(dtype) * num_elements);
  auto const_0 = OP_CFG(CONSTANT)
                     .TensorDesc(desc.GetFormat(), dtype, shape.GetDims())
                     .OutCnt(1)
                     .Weight(const_tensor)
                     .Build("const_0");
  DEF_GRAPH(test_graph) {
    CHAIN(NODE(const_0)->NODE("output_0", NETOUTPUT));
  };
  auto graph = ToComputeGraph(test_graph);
  AutoFusePass pass;
  EXPECT_EQ(pass.Run(graph), SUCCESS);
  EXPECT_TRUE(graph->FindNode("const_0") != nullptr);
}

TEST_F(AutofuserUT, test_decompose_const_brc_first_dim) {
  auto dtype = DT_INT32;
  auto shape = GeShape(std::vector<int64_t>({32, 1024, 1024}));
  GeTensorDesc desc(shape, FORMAT_ND, dtype);
  auto num_elements = shape.GetShapeSize();
  std::vector<int32_t> buffer(shape.GetShapeSize());
  for (int i = 0; i < 32; ++i) {
    std::iota(buffer.begin() + i * 1024 * 1024, buffer.begin() + (i + 1) * 1024 * 1024, 0);
  }
  auto const_tensor = std::make_shared<GeTensor>(desc, reinterpret_cast<uint8_t *>(buffer.data()),
                                                 GetSizeByDataType(dtype) * num_elements);
  auto const_0 = OP_CFG(CONSTANT)
                     .TensorDesc(desc.GetFormat(), dtype, shape.GetDims())
                     .OutCnt(1)
                     .Weight(const_tensor)
                     .Build("const_0");
  DEF_GRAPH(test_graph) {
    CHAIN(NODE(const_0)->NODE("output_0", NETOUTPUT));
  };
  auto graph = ToComputeGraph(test_graph);
  AutoFusePass pass;
  EXPECT_EQ(pass.Run(graph), SUCCESS);
  EXPECT_TRUE(graph->FindNode("const_0") == nullptr);
  auto new_const_node = graph->FindFirstNodeMatchType(CONSTANT);
  EXPECT_TRUE(new_const_node != nullptr);
  EXPECT_TRUE(graph->FindFirstNodeMatchType(TILE) != nullptr);
}

TEST_F(AutofuserUT, test_decompose_const_brc_all) {
  auto dtype = DT_INT32;
  auto shape = GeShape(std::vector<int64_t>({32, 1024, 1024}));
  GeTensorDesc desc(shape, FORMAT_ND, dtype);
  auto num_elements = shape.GetShapeSize();
  std::vector<int32_t> buffer(shape.GetShapeSize());
  auto const_tensor = std::make_shared<GeTensor>(desc, reinterpret_cast<uint8_t *>(buffer.data()),
                                                 GetSizeByDataType(dtype) * num_elements);
  auto const_0 = OP_CFG(CONSTANT)
                     .TensorDesc(desc.GetFormat(), dtype, shape.GetDims())
                     .OutCnt(1)
                     .Weight(const_tensor)
                     .Build("const_0");
  DEF_GRAPH(test_graph) {
    CHAIN(NODE(const_0)->NODE("output_0", NETOUTPUT));
  };
  auto graph = ToComputeGraph(test_graph);
  AutoFusePass pass;
  EXPECT_EQ(pass.Run(graph), SUCCESS);
  EXPECT_TRUE(graph->FindNode("const_0") == nullptr);
  EXPECT_TRUE(graph->FindFirstNodeMatchType(FILL) != nullptr);
  auto new_const_node = graph->FindFirstNodeMatchType(CONSTANT);
  EXPECT_TRUE(new_const_node != nullptr);
  EXPECT_TRUE(new_const_node->GetOpDesc()->GetOutputDesc(0).GetShape().IsScalar());
}
} // namespace ge