/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "graph/passes/format_optimize/transop_symmetry_elimination_pass.h"
#include "graph_builder_utils.h"
#include "utils/op_desc_utils.h"

namespace ge {
class UtestTransopSymmetryEliminationPass : public testing::Test {
 protected:
  void SetUp() {}

  void TearDown() {}
};
namespace {
/**
 *       data
 *         |
 *      transdata1(NCHW->FZ)
 *         |
 *      transdata2(FZ->NCHW)
 *         |
 *      netoutput
 */
ComputeGraphPtr BuildGraphTransDataNotSymm() {
  auto builder = ut::GraphBuilder("test");
  auto data = builder.AddNode("data", DATA, 0, 1);
  auto transdata1 = builder.AddNode("transdata1", TRANSDATA, 1, 1);
  auto transdata2 = builder.AddNode("transdata2", TRANSDATA, 1, 1);
  auto netoutput = builder.AddNode("netoutput", NETOUTPUT, 1, 0);
  // set transdata1 format&shape
  auto transdata1_input_desc = transdata1->GetOpDesc()->MutableInputDesc(0);
  transdata1_input_desc->SetFormat(FORMAT_FRACTAL_Z);  //src format
  transdata1_input_desc->SetShape(GeShape({1, 1, 16, 16})); //src shape
  transdata1_input_desc->SetOriginFormat(FORMAT_NCHW); // src origin format
  transdata1_input_desc->SetOriginShape(GeShape({16, 1})); // src orgin shape
  auto transdata1_output_desc = transdata1->GetOpDesc()->MutableOutputDesc(0);
  transdata1_output_desc->SetFormat(FORMAT_NCHW);
  transdata1_output_desc->SetShape(GeShape({1, 16, 1, 1}));
  transdata1_output_desc->SetOriginFormat(FORMAT_NCHW);
  transdata1_output_desc->SetOriginShape(GeShape({16, 1}));

  auto transdata2_input_desc = transdata2->GetOpDesc()->MutableInputDesc(0);
  transdata2_input_desc->SetFormat(FORMAT_NCHW);
  transdata2_input_desc->SetShape(GeShape({16, 1, 1, 1}));
  transdata2_input_desc->SetOriginFormat(FORMAT_NCHW);
  transdata2_input_desc->SetOriginShape(GeShape({16, 1, 1, 1}));
  auto transdata2_output_desc = transdata2->GetOpDesc()->MutableOutputDesc(0);
  transdata2_output_desc->SetFormat(FORMAT_FRACTAL_Z); // dst format
  transdata2_output_desc->SetShape(GeShape({1, 1, 16, 16})); // dst shape
  transdata2_output_desc->SetOriginFormat(FORMAT_NCHW); // dst origin format
  transdata2_output_desc->SetOriginShape(GeShape({16, 1, 1, 1})); //dst origin shape, only orgin shape not symmetry

  builder.AddDataEdge(data, 0, transdata1, 0);
  builder.AddDataEdge(transdata1, 0, transdata2, 0);
  builder.AddDataEdge(transdata2, 0, netoutput, 0);
  return builder.GetGraph();
}
/**
 *       data
 *         |
 *      transdata1(NCHW->FZ)
 *         |
 *      transdata2(FZ->NCHW)
 *         |
 *      netoutput
 */
ComputeGraphPtr BuildGraphTransDataFormatNotContinous() {
  auto builder = ut::GraphBuilder("test");
  auto data = builder.AddNode("data", DATA, 0, 1);
  auto transdata1 = builder.AddNode("transdata1", TRANSDATA, 1, 1);
  auto transdata2 = builder.AddNode("transdata2", TRANSDATA, 1, 1);
  auto netoutput = builder.AddNode("netoutput", NETOUTPUT, 1, 0);
  // set transdata1 format&shape
  auto transdata1_input_desc = transdata1->GetOpDesc()->MutableInputDesc(0);
  transdata1_input_desc->SetFormat(FORMAT_FRACTAL_Z);  //src format
  transdata1_input_desc->SetShape(GeShape({1, 1, 16, 16})); //src shape
  transdata1_input_desc->SetOriginFormat(FORMAT_NCHW); // src origin format
  transdata1_input_desc->SetOriginShape(GeShape({16, 1})); // src orgin shape
  auto transdata1_output_desc = transdata1->GetOpDesc()->MutableOutputDesc(0);
  transdata1_output_desc->SetFormat(FORMAT_NCHW);
  transdata1_output_desc->SetShape(GeShape({1, 16, 1, 1}));
  transdata1_output_desc->SetOriginFormat(FORMAT_NCHW);
  transdata1_output_desc->SetOriginShape(GeShape({16, 1}));

  auto transdata2_input_desc = transdata2->GetOpDesc()->MutableInputDesc(0);
  transdata2_input_desc->SetFormat(FORMAT_HWCN); // format not continous
  transdata2_input_desc->SetShape(GeShape({16, 1, 1, 1}));
  transdata2_input_desc->SetOriginFormat(FORMAT_HWCN);
  transdata2_input_desc->SetOriginShape(GeShape({16, 1, 1, 1}));
  auto transdata2_output_desc = transdata2->GetOpDesc()->MutableOutputDesc(0);
  transdata2_output_desc->SetFormat(FORMAT_FRACTAL_Z); // dst format
  transdata2_output_desc->SetShape(GeShape({1, 1, 16, 16})); // dst shape
  transdata2_output_desc->SetOriginFormat(FORMAT_NCHW); // dst origin format
  transdata2_output_desc->SetOriginShape(GeShape({16, 1})); //dst origin shape

  builder.AddDataEdge(data, 0, transdata1, 0);
  builder.AddDataEdge(transdata1, 0, transdata2, 0);
  builder.AddDataEdge(transdata2, 0, netoutput, 0);
  return builder.GetGraph();
}
} // namespace

TEST_F(UtestTransopSymmetryEliminationPass, keep_not_symm_transdata) {
  auto graph = BuildGraphTransDataFormatNotContinous();
  TransOpSymmetryEliminationPass transop_symmetry_elimination_pass;
  NamesToPass names_to_pass;
  names_to_pass.emplace_back("TransOpSymmetryEliminationPass", &transop_symmetry_elimination_pass);
  GEPass pass(graph);
  Status status = pass.Run(names_to_pass);
  EXPECT_EQ(SUCCESS, status);
  // no elimination happend
  EXPECT_EQ(graph->GetAllNodesSize(), 4);
}
TEST_F(UtestTransopSymmetryEliminationPass, keep_symm_but_not_continous_transdata) {
  auto graph = BuildGraphTransDataNotSymm();
  TransOpSymmetryEliminationPass transop_symmetry_elimination_pass;
  NamesToPass names_to_pass;
  names_to_pass.emplace_back("TransOpSymmetryEliminationPass", &transop_symmetry_elimination_pass);
  GEPass pass(graph);
  Status status = pass.Run(names_to_pass);
  EXPECT_EQ(SUCCESS, status);
  // no elimination happend
  EXPECT_EQ(graph->GetAllNodesSize(), 4);
}

TEST_F(UtestTransopSymmetryEliminationPass, test_transposed) {
  auto builder = ut::GraphBuilder("test1");
  auto data = builder.AddNode("data", DATA, 0, 1);
  auto transpose1 = builder.AddNode("transpose1", TRANSPOSED, 1, 1);
  auto transpose2 = builder.AddNode("transpose2", TRANSPOSED, 1, 1);
  auto netoutput = builder.AddNode("netoutput", NETOUTPUT, 1, 0);
  
  transpose1->GetOpDesc()->MutableInputDesc(0)->SetFormat(FORMAT_NHWC);
  transpose1->GetOpDesc()->MutableInputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, 224, 224, 3})));
  transpose1->GetOpDesc()->MutableOutputDesc(0)->SetFormat(FORMAT_NCHW);
  transpose1->GetOpDesc()->MutableOutputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, 3, 224, 224})));

  transpose2->GetOpDesc()->MutableInputDesc(0)->SetFormat(FORMAT_NCHW);
  transpose2->GetOpDesc()->MutableInputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, 3, 224, 224})));
  transpose2->GetOpDesc()->MutableOutputDesc(0)->SetFormat(FORMAT_NHWC);
  transpose2->GetOpDesc()->MutableOutputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, 224, 224, 3})));

  builder.AddDataEdge(data, 0, transpose1, 0);
  builder.AddDataEdge(transpose1, 0, transpose2, 0);
  builder.AddDataEdge(transpose2, 0, netoutput, 0);

  auto graph = builder.GetGraph();

  TransOpSymmetryEliminationPass transop_symmetry_elimination_pass;
  NamesToPass names_to_pass;
  names_to_pass.emplace_back("TransOpSymmetryEliminationPass", &transop_symmetry_elimination_pass);
  GEPass pass(graph);
  Status status = pass.Run(names_to_pass);
  EXPECT_EQ(SUCCESS, status);
  // no elimination happend
  EXPECT_EQ(graph->GetAllNodesSize(), 2);
}

TEST_F(UtestTransopSymmetryEliminationPass, CheckCanBeEliminated_Test) {
  auto builder = ut::GraphBuilder("test1");
  auto data = builder.AddNode("data", DATA, 0, 1);
  auto transpose1 = builder.AddNode("transpose1", RESHAPE, 1, 1);
  auto transpose2 = builder.AddNode("transpose2", RESHAPE, 1, 1);
  auto netoutput = builder.AddNode("netoutput", NETOUTPUT, 1, 0);
  
  transpose1->GetOpDesc()->MutableInputDesc(0)->SetFormat(FORMAT_NHWC);
  transpose1->GetOpDesc()->MutableInputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, 224, 224, 3})));
  transpose1->GetOpDesc()->MutableOutputDesc(0)->SetFormat(FORMAT_NCHW);
  transpose1->GetOpDesc()->MutableOutputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, 3, 224, 224})));

  transpose2->GetOpDesc()->MutableInputDesc(0)->SetFormat(FORMAT_NCHW);
  transpose2->GetOpDesc()->MutableInputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, 3, 224, 224})));
  transpose2->GetOpDesc()->MutableOutputDesc(0)->SetFormat(FORMAT_NHWC);
  transpose2->GetOpDesc()->MutableOutputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, 224, 224, 3})));

  builder.AddDataEdge(data, 0, transpose1, 0);
  builder.AddDataEdge(transpose1, 0, transpose2, 0);
  builder.AddDataEdge(transpose2, 0, netoutput, 0);

  auto graph = builder.GetGraph();

  TransOpSymmetryEliminationPass transop_symmetry_elimination_pass;
  NamesToPass names_to_pass;
  names_to_pass.emplace_back("TransOpSymmetryEliminationPass", &transop_symmetry_elimination_pass);
  GEPass pass(graph);
  Status status = pass.Run(names_to_pass);
  EXPECT_EQ(SUCCESS, status);
  // no elimination happend
  EXPECT_EQ(graph->GetAllNodesSize(), 2);
}

TEST_F(UtestTransopSymmetryEliminationPass, DescAreSymmetry_Test) {
  auto builder = ut::GraphBuilder("test1");
  auto data = builder.AddNode("data", DATA, 0, 1);
  auto transpose1 = builder.AddNode("transpose1", CAST, 1, 1);
  auto transpose2 = builder.AddNode("transpose2", CAST, 1, 1);
  auto netoutput = builder.AddNode("netoutput", NETOUTPUT, 1, 0);
  
  transpose1->GetOpDesc()->MutableInputDesc(0)->SetFormat(FORMAT_NHWC);
  transpose1->GetOpDesc()->MutableInputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, 224, 224, 3})));
  transpose1->GetOpDesc()->MutableOutputDesc(0)->SetFormat(FORMAT_NCHW);
  transpose1->GetOpDesc()->MutableOutputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, 3, 224, 224})));

  transpose2->GetOpDesc()->MutableInputDesc(0)->SetFormat(FORMAT_NCHW);
  transpose2->GetOpDesc()->MutableInputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, 3, 224, 224})));
  transpose2->GetOpDesc()->MutableOutputDesc(0)->SetFormat(FORMAT_NHWC);
  transpose2->GetOpDesc()->MutableOutputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, 224, 224, 3})));

  builder.AddDataEdge(data, 0, transpose1, 0);
  builder.AddDataEdge(transpose1, 0, transpose2, 0);
  builder.AddDataEdge(transpose2, 0, netoutput, 0);

  auto graph = builder.GetGraph();

  TransOpSymmetryEliminationPass transop_symmetry_elimination_pass;
  NamesToPass names_to_pass;
  names_to_pass.emplace_back("TransOpSymmetryEliminationPass", &transop_symmetry_elimination_pass);
  GEPass pass(graph);
  Status status = pass.Run(names_to_pass);
  EXPECT_EQ(SUCCESS, status);
  // no elimination happend
  EXPECT_EQ(graph->GetAllNodesSize(), 2);
}

TEST_F(UtestTransopSymmetryEliminationPass, CheckCanBeEliminated_Squeezev2_Test) {
  auto builder = ut::GraphBuilder("test1");
  auto data = builder.AddNode("data", DATA, 0, 1);
  auto squueze1 = builder.AddNode("squueze1", SQUEEZEV2, 1, 1);
  auto unsquueze1 = builder.AddNode("unsquueze1", UNSQUEEZEV2, 1, 1);
  auto netoutput = builder.AddNode("netoutput", NETOUTPUT, 1, 0);
  std::vector<int64_t> axis = {0};
  AttrUtils::SetListInt(squueze1->GetOpDesc(), "axis", axis);
  AttrUtils::SetListInt(unsquueze1->GetOpDesc(), "axis", axis);
  
  squueze1->GetOpDesc()->MutableInputDesc(0)->SetFormat(FORMAT_NCHW);
  squueze1->GetOpDesc()->MutableInputDesc(0)->SetOriginFormat(FORMAT_NCHW);
  squueze1->GetOpDesc()->MutableInputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, 1, -1, -1})));
  squueze1->GetOpDesc()->MutableInputDesc(0)->SetOriginShape(GeShape(std::vector<int64_t>({1, -1, -1})));
  squueze1->GetOpDesc()->MutableOutputDesc(0)->SetFormat(FORMAT_NCHW);
  squueze1->GetOpDesc()->MutableOutputDesc(0)->SetOriginFormat(FORMAT_NCHW);
  squueze1->GetOpDesc()->MutableOutputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, -1, -1})));
  squueze1->GetOpDesc()->MutableOutputDesc(0)->SetOriginShape(GeShape(std::vector<int64_t>({1, -1, -1})));

  unsquueze1->GetOpDesc()->MutableInputDesc(0)->SetFormat(FORMAT_NCHW);
  unsquueze1->GetOpDesc()->MutableInputDesc(0)->SetOriginFormat(FORMAT_NCHW);
  unsquueze1->GetOpDesc()->MutableInputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, -1, -1})));
  unsquueze1->GetOpDesc()->MutableInputDesc(0)->SetOriginShape(GeShape(std::vector<int64_t>({1, -1, -1})));
  unsquueze1->GetOpDesc()->MutableOutputDesc(0)->SetFormat(FORMAT_NCHW);
  unsquueze1->GetOpDesc()->MutableOutputDesc(0)->SetOriginFormat(FORMAT_NCHW);
  unsquueze1->GetOpDesc()->MutableOutputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, 1, -1, -1})));
  unsquueze1->GetOpDesc()->MutableOutputDesc(0)->SetOriginShape(GeShape(std::vector<int64_t>({1, -1, -1})));

  builder.AddDataEdge(data, 0, squueze1, 0);
  builder.AddDataEdge(squueze1, 0, unsquueze1, 0);
  builder.AddDataEdge(unsquueze1, 0, netoutput, 0);

  auto graph = builder.GetGraph();
  EXPECT_EQ(graph->GetAllNodesSize(), 4);

  TransOpSymmetryEliminationPass transop_symmetry_elimination_pass;
  NamesToPass names_to_pass;
  names_to_pass.emplace_back("TransOpSymmetryEliminationPass", &transop_symmetry_elimination_pass);
  GEPass pass(graph);
  Status status = pass.Run(names_to_pass);
  EXPECT_EQ(SUCCESS, status);
  // elimination happend
  EXPECT_EQ(graph->GetAllNodesSize(), 2);
}

TEST_F(UtestTransopSymmetryEliminationPass, CheckCanNotBeEliminated_Squeezev2_Aixs_not_equal) {
  auto builder = ut::GraphBuilder("test1");
  auto data = builder.AddNode("data", DATA, 0, 1);
  auto squueze1 = builder.AddNode("squueze1", SQUEEZEV2, 1, 1);
  auto unsquueze1 = builder.AddNode("unsquueze1", UNSQUEEZEV2, 1, 1);
  auto netoutput = builder.AddNode("netoutput", NETOUTPUT, 1, 0);
  std::vector<int64_t> axis1 = {0};
  std::vector<int64_t> axis2 = {1};
  AttrUtils::SetListInt(squueze1->GetOpDesc(), "axis", axis1);
  AttrUtils::SetListInt(unsquueze1->GetOpDesc(), "axis", axis2);
  
  squueze1->GetOpDesc()->MutableInputDesc(0)->SetFormat(FORMAT_NCHW);
  squueze1->GetOpDesc()->MutableInputDesc(0)->SetOriginFormat(FORMAT_NCHW);
  squueze1->GetOpDesc()->MutableInputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, 1, -1, -1})));
  squueze1->GetOpDesc()->MutableInputDesc(0)->SetOriginShape(GeShape(std::vector<int64_t>({1, -1, -1})));
  squueze1->GetOpDesc()->MutableOutputDesc(0)->SetFormat(FORMAT_NCHW);
  squueze1->GetOpDesc()->MutableOutputDesc(0)->SetOriginFormat(FORMAT_NCHW);
  squueze1->GetOpDesc()->MutableOutputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, -1, -1})));
  squueze1->GetOpDesc()->MutableOutputDesc(0)->SetOriginShape(GeShape(std::vector<int64_t>({1, -1, -1})));

  unsquueze1->GetOpDesc()->MutableInputDesc(0)->SetFormat(FORMAT_NCHW);
  unsquueze1->GetOpDesc()->MutableInputDesc(0)->SetOriginFormat(FORMAT_NCHW);
  unsquueze1->GetOpDesc()->MutableInputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, -1, -1})));
  unsquueze1->GetOpDesc()->MutableInputDesc(0)->SetOriginShape(GeShape(std::vector<int64_t>({1, -1, -1})));
  unsquueze1->GetOpDesc()->MutableOutputDesc(0)->SetFormat(FORMAT_NCHW);
  unsquueze1->GetOpDesc()->MutableOutputDesc(0)->SetOriginFormat(FORMAT_NCHW);
  unsquueze1->GetOpDesc()->MutableOutputDesc(0)->SetShape(GeShape(std::vector<int64_t>({1, 1, -1, -1})));
  unsquueze1->GetOpDesc()->MutableOutputDesc(0)->SetOriginShape(GeShape(std::vector<int64_t>({1, -1, -1})));

  builder.AddDataEdge(data, 0, squueze1, 0);
  builder.AddDataEdge(squueze1, 0, unsquueze1, 0);
  builder.AddDataEdge(unsquueze1, 0, netoutput, 0);

  auto graph = builder.GetGraph();
  EXPECT_EQ(graph->GetAllNodesSize(), 4);

  TransOpSymmetryEliminationPass transop_symmetry_elimination_pass;
  NamesToPass names_to_pass;
  names_to_pass.emplace_back("TransOpSymmetryEliminationPass", &transop_symmetry_elimination_pass);
  GEPass pass(graph);
  Status status = pass.Run(names_to_pass);
  EXPECT_EQ(SUCCESS, status);
  // elimination happend
  EXPECT_EQ(graph->GetAllNodesSize(), 4);
}
}  // namespace ge
