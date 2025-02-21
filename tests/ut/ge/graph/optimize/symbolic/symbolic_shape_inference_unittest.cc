/* Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================
*/
#include <gtest/gtest.h>
#include "graph/utils/graph_utils_ex.h"
#include "graph/debug/ge_util.h"
#include "eager_style_graph_builder/esb_graph.h"
#include "eager_style_graph_builder/all_ops.h"
#include "eager_style_graph_builder/all_ops_cpp.h"
#include "compiler/graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_inference.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_utils.h"
#include "faker/space_registry_faker.h"
#include "graph/utils/tensor_adapter.h"

namespace ge {
class SymbolicShapeInferenceUT : public testing::Test {
 public:
 protected:
  void SetUp() override {
    graph_ = EsCreateGraph("Hello");
    gert::LoadDefaultSpaceRegistry();
  }
  void TearDown() override {
    EsDestroyGraph(graph_);
    graph_ = nullptr;
  }
  EsbGraph *graph_{nullptr};
};

/**
 *      Data0     Data1
 *        |  \     /
 *        |   Add
 *        |   /
 *         Mul
 *          |
 *         Relu
 *          |
 *       NetOutput
 */

TEST_F(SymbolicShapeInferenceUT, InferShapeForSimpleGraph) {
  auto data0 = EsCreateGraphInputWithDetails(graph_, 0, "data0", nullptr);
  auto data1 = EsCreateGraphInputWithDetails(graph_, 1, "data1", nullptr);
  ASSERT_EQ(EsSetSymbolShape(data0, std::vector<const char *>({"s2", "s1", "s0", "s0"}).data(), 4), 0);
  ASSERT_EQ(EsSetSymbolShape(data1, std::vector<const char *>({"s1", "1", "s0"}).data(), 3), 0);
  ASSERT_NE(data0, nullptr);
  ASSERT_NE(data1, nullptr);

  auto s0 = ge::Symbol("s0");
  auto s1 = ge::Symbol("s1");
  auto s2 = ge::Symbol("s2");
  auto one = ge::Symbol(1);

  auto add = EsAdd(data0, data1);
  auto mul = EsMul(data0, add);
  auto relu = EsRelu(mul);
  ASSERT_EQ(EsSetGraphOutput(relu, 0), 0);
  auto graph = std::unique_ptr<Graph>(static_cast<Graph *>(EsBuildGraph(graph_)));

  auto cg = GraphUtilsEx::GetComputeGraph(*graph);
  ASSERT_NE(cg, nullptr);

  SymbolicShapeInference ssi;
  ASSERT_EQ(ssi.Infer(cg), ge::SUCCESS);
  auto node = cg->FindNode("Relu_2");
  ASSERT_NE(node, nullptr);
  auto op_desc = node->GetOpDesc();
  ASSERT_NE(op_desc, nullptr);

  auto attr = op_desc->GetOutputDesc(0).GetAttrsGroup<SymbolicDescAttr>();
  ASSERT_NE(attr, nullptr);

  EXPECT_EQ(attr->symbolic_tensor.GetOriginSymbolShape(), gert::SymbolShape({s2, s1, s0, s0}));
}

}  // namespace ge
