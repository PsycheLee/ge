/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <string>
#include "compiler/graph/passes/feature/auto_fuse_pass.h"

#include <symengine/symengine_rcp.h>

#include <numeric>

#include "graph/operator_reg.h"
#include "common/compliant_share_graph.h"
#include "compiler/graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_inference.h"
#include "tests/framework/ge_runtime_stub/include/common/summary_checker.h"
#include "faker/space_registry_faker.h"
#include "common/env_path.h"
#include "easy_graph/builder/graph_dsl.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "ge_graph_dsl/op_desc/op_desc_cfg_box.h"

namespace ge {
class AutoFuseTestPass : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    gert::LoadDefaultSpaceRegistry();
    auto ascend_install_path = EnvPath().GetAscendInstallPath();
    setenv("ASCEND_OPP_PATH", (ascend_install_path + "/opp").c_str(), 1);
    setenv("LD_LIBRARY_PATH", (ascend_install_path + "/runtime/lib64").c_str(), 1);
  }

  static void TearDownTestSuite() {
    gert::UnLoadDefaultSpaceRegistry();
    unsetenv("ASCEND_OPP_PATH");
    unsetenv("LD_LIBRARY_PATH");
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

TEST_F(AutoFuseTestPass, test_auto_fuse_base) {
  const auto graph = cg::BuildAddReluReluGraph({4, 5, 6}, {4, 5, 6});
  EXPECT_NE(graph, nullptr);
  std::vector<GeTensor> inputs;
  GeTensorDesc td;
  td.SetShape((GeShape({4, 5, 6})));
  td.SetOriginShape((GeShape({4, 5, 6})));
  inputs.emplace_back(td);
  inputs.emplace_back(td);

  EXPECT_EQ(SymbolicShapeSymbolizer::Symbolize(graph, inputs), SUCCESS);
  SymbolicShapeInference symbolic;
  symbolic.Infer(graph);
  AutoFusePass pass;
  EXPECT_EQ(pass.Run(graph), ge::SUCCESS);

  // 动态shape，输入数据shape不匹配，结果fail
  const auto graph2 = cg::BuildAddReluReluGraph({4, -1, 6}, {-1, 5, 6});
  std::vector<GeTensor> inputs2;
  GeTensorDesc td2;
  td2.SetShape((GeShape()));
  td2.SetOriginShape((GeShape()));
  inputs2.emplace_back(td2);
  inputs2.emplace_back(td2);
  EXPECT_NE(SymbolicShapeSymbolizer::Symbolize(graph2, inputs2), SUCCESS);
}

TEST_F(AutoFuseTestPass, test_decompose_const_not_needed) {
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

TEST_F(AutoFuseTestPass, test_decompose_const_not_broadcasted) {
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

TEST_F(AutoFuseTestPass, test_decompose_const_brc_first_dim) {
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

TEST_F(AutoFuseTestPass, test_decompose_const_brc_all) {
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
}


