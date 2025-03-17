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
#include "common/compliant_share_graph.h"
#include "compiler/graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_inference.h"
#include "compiler/graph/optimize/autofuse/utils/autofuse_attrs.h"
#include "tests/framework/ge_runtime_stub/include/common/summary_checker.h"
#include "faker/space_registry_faker.h"

namespace ge {
class AutoFuseTestPass : public testing::Test {
 protected:
  void SetUp() {
    gert::LoadDefaultSpaceRegistry();
  }

  void TearDown() {
    gert::UnLoadDefaultSpaceRegistry();
  }
};

TEST_F(AutoFuseTestPass, test_auto_fuse_base) {
  const auto graph = cg::BuildAddReluReluGraph({4, 5, 6}, {4, 5, 6});
  EXPECT_NE(graph, nullptr);
  std::vector<GeTensor> inputs;
  GeTensorDesc td;
  td.SetShape((GeShape({4, 5, 6})));
  td.SetOriginShape((GeShape({4, 5, 6})));
  inputs.emplace_back(td);
  inputs.emplace_back(td);

  EXPECT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
  SymbolicShapeInference symbolic;
  symbolic.Infer(graph);
  AutoFusePass pass;
  EXPECT_EQ(pass.Run(graph), ge::SUCCESS);

  auto asc_bc = graph->FindFirstNodeMatchType("AscBackend");
  EXPECT_NE(asc_bc, nullptr);

  auto attr = asc_bc->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>();
  EXPECT_NE(attr, nullptr);
  auto asc_graph = attr->GetAscGraph();
  EXPECT_NE(asc_graph, nullptr);

  std::map<std::string, size_t> node_types_to_count;
  node_types_to_count.emplace("Data", 2);
  node_types_to_count.emplace("Load", 2);
  node_types_to_count.emplace("Add", 1);
  node_types_to_count.emplace("Relu", 1);
  node_types_to_count.emplace("Abs", 1);
  node_types_to_count.emplace("Store", 1);
  node_types_to_count.emplace("Output", 1);

  EXPECT_EQ(gert::AscGraphSummaryChecker(asc_graph).StrictDirectNodeTypes(node_types_to_count), "success");
}
}


