/**
* Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
* http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*/

#include <iostream>
#include "gtest/gtest.h"
#include "ascir_ops.h"
#include "gen_tiling_impl.h"
#define private public
#include "reuse_group_utils/equivalent_graph_recognizer.h"
#undef private
#include "reuse_group_utils/reuse_group_utils.h"
using namespace ge::ascir_op;
namespace ascir {
constexpr int64_t ID_NONE = -1;
using namespace ge;
using HintGraph=AscGraph;
}
using namespace att;

class EquivalentGraphRecongnizerUnitTest : public ::testing::Test {
public:
 void SetUp() override {
   // Code here will be called immediately after the constructor (right
   // before each test).
//   dlog_setlevel(GE, 0, 1);
 }

 void TearDown() override {
   // Code here will be called immediately after each test (right
   // before the destructor).
 }
};

namespace ge {
namespace ascir {
namespace cg {
Status BuildAscendGraphTest1(ge::AscGraph &graph) {
  // create default axis
  auto ND = ge::Symbol("ND");
  auto nd = graph.CreateAxis("nd", ND);
  auto [ndB, ndb] = graph.BlockSplit(nd.id);
  auto [ndbT, ndbt] = graph.TileSplit(ndb->id);
  auto data1 = graph.CreateContiguousData("input1", DT_FLOAT, {nd});
  auto data2 = graph.CreateContiguousData("input2", DT_FLOAT, {nd});
  GELOGD("axis id = [%d, %d, %d, %d, %d]", nd.id, ndB->id, ndb->id, ndbT->id, ndbt->id);
  GELOGD("axis id = [%d, %d]", ndB->id, ndbT->id);
  LOOP(*ndB) {
    LOOP(*ndbT) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 1);
      auto load2_perm = Load("load2", data2).TQue(Position::kPositionVecIn, 1, 2);
      auto store1 = Store("store1", load1);
      auto store2 = Store("store2", load2_perm);
      auto output1 = Output("output1", store1);
      auto output2 = Output("output2", store2);
    }
  }
  return ge::SUCCESS;
}

Status BuildAscendGraphTest2(ge::AscGraph &graph) {
  // create default axis
  auto ND = ge::Symbol("ND");
  auto nd = graph.CreateAxis("nd", ND);
  auto [ndB, ndb] = graph.BlockSplit(nd.id);
  auto [ndbT, ndbt] = graph.TileSplit(ndb->id);
  auto data1 = graph.CreateContiguousData("input1", DT_FLOAT, {nd});
  auto data2 = graph.CreateContiguousData("input2", DT_FLOAT, {nd});
  LOOP(*ndB) {
    LOOP(*ndbT) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 1);
      auto load2_perm = Load("load2", data2).TQue(Position::kPositionVecIn, 1, 2);
      auto abs = Abs("abs", load2_perm).TQue(Position::kPositionVecCalc, 1, 2);
      auto store1 = Store("store1", load1);
      auto store2 = Store("store2", abs);
      auto output1 = Output("output1", store1);
      auto output2 = Output("output2", store2);
    }
  }
  return ge::SUCCESS;
}

Status BuildAscendGraphTest3(ge::AscGraph &graph) {
  auto A = ge::Symbol("A");
  auto ND = ge::Symbol("ND");
  auto a = graph.CreateAxis("a", A);
  auto nd = graph.CreateAxis("nd", ND);
  auto [ndB, ndb] = graph.BlockSplit(nd.id);
  auto [ndbT, ndbt] = graph.TileSplit(ndb->id);
  auto data1 = graph.CreateContiguousData("input1", DT_FLOAT, {nd});
  auto data2 = graph.CreateContiguousData("input2", DT_FLOAT, {nd});
  LOOP(*ndB) {
    LOOP(*ndbT) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 1);
      auto load2_perm = Load("load2", data2).TQue(Position::kPositionVecIn, 1, 2);
      auto store1 = Store("store1", load1);
      auto store2 = Store("store2", load2_perm);
      auto output1 = Output("output1", store1);
      auto output2 = Output("output2", store2);
    }
  }
  return ge::SUCCESS;
}

Status BuildAscendGraphTest4(ge::AscGraph &graph) {
  // create default axis
  auto ND = ge::Symbol("ND");
  auto nd = graph.CreateAxis("nd", ND);
  auto [ndB, ndb] = graph.BlockSplit(nd.id);
  auto [ndbT, ndbt] = graph.TileSplit(ndb->id);
  auto data1 = graph.CreateContiguousData("input1", DT_FLOAT, {nd});
  auto data2 = graph.CreateContiguousData("input2", DT_FLOAT, {nd});
  LOOP(*ndB) {
    LOOP(*ndbT) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 1);
      auto load2_perm = Load("load2", data2).TQue(Position::kPositionVecIn, 1, 2);
      auto exp = Exp("exp", load2_perm).TQue(Position::kPositionVecCalc, 1, 2);
      auto store1 = Store("store1", load1);
      auto store2 = Store("store2", exp);
      auto output1 = Output("output1", store1);
      auto output2 = Output("output2", store2);
    }
  }
  return ge::SUCCESS;
}

Status BuildAscendGraphTest5(ge::AscGraph &graph) {
  auto ND = ge::Symbol("ND");
  auto nd = graph.CreateAxis("nd", ND);
  auto [ndB, ndb] = graph.BlockSplit(nd.id);
  auto [ndbT, ndbt] = graph.TileSplit(ndb->id);
  auto data1 = graph.CreateContiguousData("input1", DT_FLOAT16, {nd});
  auto data2 = graph.CreateContiguousData("input2", DT_FLOAT, {nd});
  LOOP(*ndB) {
    LOOP(*ndbT) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 1);
      auto load2_perm = Load("load2", data2).TQue(Position::kPositionVecIn, 1, 2);
      auto store1 = Store("store1", load1);
      auto store2 = Store("store2", load2_perm);
      auto output1 = Output("output1", store1);
      auto output2 = Output("output2", store2);
    }
  }
  auto node = graph.FindNode("input1");
  GE_ASSERT_NOTNULL(node);
  node->outputs[0].attr.dtype = DT_FLOAT16;
  return ge::SUCCESS;
}

Status BuildAscendGraphTest6(ge::AscGraph &graph) {
  // create default axis
  auto ND = ge::Symbol("ND");
  auto nd = graph.CreateAxis("nd", ND);
  auto [ndT, ndt] = graph.TileSplit(nd.id);
  auto [ndTB, ndTb] = graph.BlockSplit(ndt->id);
  std::swap(ndTB->id, ndT->id);
  std::swap(ndTb->id, ndt->id);
  auto data1 = graph.CreateContiguousData("input1", DT_FLOAT, {nd});
  auto data2 = graph.CreateContiguousData("input2", DT_FLOAT, {nd});
  GELOGD("axis id = [%d, %d, %d, %d, %d]", nd.id, ndT->id, ndt->id, ndTB->id, ndTb->id);
  GELOGD("axis id = [%d, %d]", ndTB->id, ndT->id);
  LOOP(*ndTB) {
    LOOP(*ndT) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 1);
      auto load2_perm = Load("load2", data2).TQue(Position::kPositionVecIn, 1, 2);
      auto store1 = Store("store1", load1);
      auto store2 = Store("store2", load2_perm);
      auto output1 = Output("output1", store1);
      auto output2 = Output("output2", store2);
    }
  }
  return ge::SUCCESS;
}

Status BuildAscendGraphTest1_Equal(ge::AscGraph &graph) {
  // create default axis
  auto S0 = ge::Symbol("S0");
  auto z0 = graph.CreateAxis("z0", S0);
  auto [ndB, ndb] = graph.BlockSplit(z0.id);
  auto [ndbT, ndbt] = graph.TileSplit(ndb->id);
  auto data1 = graph.CreateContiguousData("input1", DT_FLOAT, {z0});
  auto data2 = graph.CreateContiguousData("input2", DT_FLOAT, {z0});
  GELOGD("axis id = [%d, %d, %d, %d, %d]", z0.id, ndB->id, ndb->id, ndbT->id, ndbt->id);
  GELOGD("axis id = [%d, %d]", ndB->id, ndbT->id);
  LOOP(*ndB) {
    LOOP(*ndbT) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 1);
      auto load2_perm = Load("load2", data2).TQue(Position::kPositionVecIn, 1, 2);
      auto store1 = Store("store1", load1);
      auto store2 = Store("store2", load2_perm);
      auto output1 = Output("output1", store1);
      auto output2 = Output("output2", store2);
    }
  }
  return ge::SUCCESS;
}

Status BuildAscendGraphTest7_AddDefaultInput(ge::AscGraph &graph) {
  auto S0 = ge::Symbol("S0");
  auto z0 = graph.CreateAxis("z0", S0);
  auto [ndB, ndb] = graph.BlockSplit(z0.id);
  auto [ndbT, ndbt] = graph.TileSplit(ndb->id);
  auto data1 = graph.CreateContiguousData("input1", DT_FLOAT, {z0});
  auto data2 = graph.CreateContiguousData("input2", DT_FLOAT, {z0});
  GELOGD("axis id = [%d, %d, %d, %d, %d]", z0.id, ndB->id, ndb->id, ndbT->id, ndbt->id);
  GELOGD("axis id = [%d, %d]", ndB->id, ndbT->id);
  LOOP(*ndB) {
    LOOP(*ndbT) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 1);
      auto load2_perm = Load("load2", data2).TQue(Position::kPositionVecIn, 1, 2);
      auto add = Add("add", load1, load2_perm).TQue(Position::kPositionVecCalc, 1, 2);
      auto store1 = Store("store1", load1);
      auto output1 = Output("output1", store1);
    }
  }
  return ge::SUCCESS;
}

Status BuildAscendGraphTest7_AddSwapInput(ge::AscGraph &graph) {
  auto S0 = ge::Symbol("S0");
  auto S1 = ge::Symbol("S1");
  auto z0 = graph.CreateAxis("z0", S0);
  auto z1 = graph.CreateAxis("z1", S1);
  auto [ndB, ndb] = graph.BlockSplit(z0.id);
  auto [ndbT, ndbt] = graph.TileSplit(ndb->id);
  auto data1 = graph.CreateContiguousData("input1", DT_FLOAT, {z0});
  auto data2 = graph.CreateContiguousData("input2", DT_FLOAT, {z1});
  GELOGD("axis id = [%d, %d, %d, %d, %d]", z0.id, ndB->id, ndb->id, ndbT->id, ndbt->id);
  GELOGD("axis id = [%d, %d]", ndB->id, ndbT->id);
  LOOP(*ndB) {
    LOOP(*ndbT) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 1);
      auto load2_perm = Load("load2", data2).TQue(Position::kPositionVecIn, 1, 2);
      auto add = Add("add", load2_perm, load1).TQue(Position::kPositionVecCalc, 1, 2);
      auto store1 = Store("store1", load1);
      auto output1 = Output("output1", store1);
    }
  }
  return ge::SUCCESS;
}

Status BuildAscendGraphTest1_ConstND(ge::AscGraph &graph) {
  // create default axis
  auto ND = ge::Symbol(20);
  auto nd = graph.CreateAxis("nd", ND);
  auto [ndB, ndb] = graph.BlockSplit(nd.id);
  auto [ndbT, ndbt] = graph.TileSplit(ndb->id);
  auto data1 = graph.CreateContiguousData("input1", DT_FLOAT, {nd});
  auto data2 = graph.CreateContiguousData("input2", DT_FLOAT, {nd});
  GELOGD("axis id = [%d, %d, %d, %d, %d]", nd.id, ndB->id, ndb->id, ndbT->id, ndbt->id);
  GELOGD("axis id = [%d, %d]", ndB->id, ndbT->id);
  LOOP(*ndB) {
    LOOP(*ndbT) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 1);
      auto load2_perm = Load("load2", data2).TQue(Position::kPositionVecIn, 1, 2);
      auto store1 = Store("store1", load1);
      auto store2 = Store("store2", load2_perm);
      auto output1 = Output("output1", store1);
      auto output2 = Output("output2", store2);
    }
  }
  return ge::SUCCESS;
}

Status BuildAscendGraphTest1_EqualValue(ge::AscGraph &graph) {
  // create default axis
  auto S0 = ge::Symbol("S0");
  auto z0 = graph.CreateAxis("z0", S0);
  auto [ndB, ndb] = graph.BlockSplit(z0.id);
  auto [ndbT, ndbt] = graph.TileSplit(ndb->id);
  auto data1 = graph.CreateContiguousData("input1", DT_FLOAT, {z0});
  auto data2 = graph.CreateContiguousData("input2", DT_FLOAT, {z0});
  GELOGD("axis id = [%d, %d, %d, %d, %d]", z0.id, ndB->id, ndb->id, ndbT->id, ndbt->id);
  GELOGD("axis id = [%d, %d]", ndB->id, ndbT->id);
  LOOP(*ndB) {
    LOOP(*ndbT) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 1);
      auto load2_perm = Load("load2", data2).TQue(Position::kPositionVecIn, 1, 2);
      auto store1 = Store("store1", load1);
      auto store2 = Store("store2", load2_perm);
      auto output1 = Output("output1", store1);
      auto output2 = Output("output2", store2);
    }
  }
  return ge::SUCCESS;
}

Status BuildAscendGraphTest1_NotEqualValue(ge::AscGraph &graph) {
  // create default axis
  auto S0 = ge::Symbol(40) * ge::Symbol("ND");
  auto z0 = graph.CreateAxis("z0", S0);
  auto [ndB, ndb] = graph.BlockSplit(z0.id);
  auto [ndbT, ndbt] = graph.TileSplit(ndb->id);
  auto data1 = graph.CreateContiguousData("input1", DT_FLOAT, {z0});
  auto data2 = graph.CreateContiguousData("input2", DT_FLOAT, {z0});
  GELOGD("axis id = [%d, %d, %d, %d, %d]", z0.id, ndB->id, ndb->id, ndbT->id, ndbt->id);
  GELOGD("axis id = [%d, %d]", ndB->id, ndbT->id);
  LOOP(*ndB) {
    LOOP(*ndbT) {
      auto load1 = Load("load1", data1).TQue(Position::kPositionVecIn, 1, 1);
      auto load2_perm = Load("load2", data2).TQue(Position::kPositionVecIn, 1, 2);
      auto store1 = Store("store1", load1);
      auto store2 = Store("store2", load2_perm);
      auto output1 = Output("output1", store1);
      auto output2 = Output("output2", store2);
    }
  }
  return ge::SUCCESS;
}

Status BuildAscendGraphTest1_NotEqualValue2(ge::AscGraph &graph) {
  GE_ASSERT_SUCCESS(BuildAscendGraphTest1_NotEqualValue(graph));
  auto node = graph.FindNode("input1");
  GE_ASSERT_NOTNULL(node);
  node->outputs[0].attr.repeats.emplace_back(ge::Symbol(21));
  node->outputs[0].attr.repeats.emplace_back(ge::Symbol(22));
  return ge::SUCCESS;
}

Status BuildAscendGraphTest1_NotEqualValue3(ge::AscGraph &graph) {
  GE_ASSERT_SUCCESS(BuildAscendGraphTest1_NotEqualValue(graph));
  auto node = graph.FindNode("input1");
  GE_ASSERT_NOTNULL(node);
  node->outputs[0].attr.repeats.emplace_back(ge::Symbol(222));
  node->outputs[0].attr.repeats.emplace_back(ge::Symbol(222));
  return ge::SUCCESS;
}
}
}
}
TEST_F(EquivalentGraphRecongnizerUnitTest, GroupGraphGraphSizeNotEqual) {
  std::vector<ge::AscGraph> group_graphs1;
  ge::AscGraph graph1("graph");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest1(graph1), ge::SUCCESS);
  group_graphs1.emplace_back(graph1);
  group_graphs1.emplace_back(graph1);
  std::vector<ge::AscGraph> group_graphs2;
  ge::AscGraph graph2("graph2");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest2(graph2), ge::SUCCESS);
  group_graphs2.emplace_back(graph1);
  EXPECT_FALSE(ReuseGroupUtils::IsGroupGraphsEquivalent(group_graphs1, group_graphs2));
}

TEST_F(EquivalentGraphRecongnizerUnitTest, GroupGraphSizeNotEqual) {
  std::vector<ge::AscGraph> group_graphs1;
  ge::AscGraph graph1("graph");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest1(graph1), ge::SUCCESS);
  group_graphs1.emplace_back(graph1);
  std::vector<ge::AscGraph> group_graphs2;
  ge::AscGraph graph2("graph2");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest2(graph2), ge::SUCCESS);
  group_graphs2.emplace_back(graph2);
  EXPECT_FALSE(ReuseGroupUtils::IsGroupGraphsEquivalent(group_graphs1, group_graphs2));
}

TEST_F(EquivalentGraphRecongnizerUnitTest, GroupGraphAxesNumNotEqual) {
  std::vector<ge::AscGraph> group_graphs1;
  ge::AscGraph graph1("graph");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest1(graph1), ge::SUCCESS);
  group_graphs1.emplace_back(graph1);
  std::vector<ge::AscGraph> group_graphs2;
  ge::AscGraph graph2("graph2");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest3(graph2), ge::SUCCESS);
  group_graphs2.emplace_back(graph2);
  EXPECT_FALSE(ReuseGroupUtils::IsGroupGraphsEquivalent(group_graphs1, group_graphs2));
}

TEST_F(EquivalentGraphRecongnizerUnitTest, GroupGraphApiTypeNotEqual) {
  std::vector<ge::AscGraph> group_graphs1;
  ge::AscGraph graph1("graph");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest2(graph1), ge::SUCCESS);
  group_graphs1.emplace_back(graph1);
  std::vector<ge::AscGraph> group_graphs2;
  ge::AscGraph graph2("graph2");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest4(graph2), ge::SUCCESS);
  group_graphs2.emplace_back(graph2);
  EXPECT_FALSE(ReuseGroupUtils::IsGroupGraphsEquivalent(group_graphs1, group_graphs2));
}

TEST_F(EquivalentGraphRecongnizerUnitTest, GroupGraphTensorDTypeNotEqual) {
  std::vector<ge::AscGraph> group_graphs1;
  ge::AscGraph graph1("graph");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest1(graph1), ge::SUCCESS);
  group_graphs1.emplace_back(graph1);
  std::vector<ge::AscGraph> group_graphs2;
  ge::AscGraph graph2("graph2");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest5(graph2), ge::SUCCESS);
  group_graphs2.emplace_back(graph2);
  EXPECT_FALSE(ReuseGroupUtils::IsGroupGraphsEquivalent(group_graphs1, group_graphs2));
}

TEST_F(EquivalentGraphRecongnizerUnitTest, GroupGraphAxisSplitNotEqual) {
  std::vector<ge::AscGraph> group_graphs1;
  ge::AscGraph graph1("graph");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest1(graph1), ge::SUCCESS);
  group_graphs1.emplace_back(graph1);
  std::vector<ge::AscGraph> group_graphs2;
  ge::AscGraph graph2("graph2");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest6(graph2), ge::SUCCESS);
  group_graphs2.emplace_back(graph2);
  EXPECT_FALSE(ReuseGroupUtils::IsGroupGraphsEquivalent(group_graphs1, group_graphs2));
}

TEST_F(EquivalentGraphRecongnizerUnitTest, GroupGraphAxisSplitNotEqual2) {
  std::vector<ge::AscGraph> group_graphs1;
  ge::AscGraph graph1("graph");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest1(graph1), ge::SUCCESS);
  group_graphs1.emplace_back(graph1);
  std::vector<ge::AscGraph> group_graphs2;
  ge::AscGraph graph2("graph2");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest1(graph2), ge::SUCCESS);
  auto axis1_all = graph2.GetAllAxis();
  for (auto &axis : axis1_all) {
    if (axis->type == ge::Axis::Type::kAxisTypeOriginal) {
      axis->type = ge::Axis::Type::kAxisTypeMerged;
    }
  }
  group_graphs2.emplace_back(graph2);
  EXPECT_FALSE(ReuseGroupUtils::IsGroupGraphsEquivalent(group_graphs1, group_graphs2));
}

TEST_F(EquivalentGraphRecongnizerUnitTest, GroupGraphEqual1) {
  std::vector<ge::AscGraph> group_graphs1;
  ge::AscGraph graph1("graph");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest1(graph1), ge::SUCCESS);
  group_graphs1.emplace_back(graph1);
  std::vector<ge::AscGraph> group_graphs2;
  ge::AscGraph graph2("graph1_equal");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest1_Equal(graph2), ge::SUCCESS);
  group_graphs2.emplace_back(graph2);
  EXPECT_TRUE(ReuseGroupUtils::IsGroupGraphsEquivalent(group_graphs1, group_graphs2));
}

TEST_F(EquivalentGraphRecongnizerUnitTest, GroupGraphDifferentInput) {
  std::vector<ge::AscGraph> group_graphs1;
  ge::AscGraph graph1("graph");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest7_AddDefaultInput(graph1), ge::SUCCESS);
  group_graphs1.emplace_back(graph1);
  std::vector<ge::AscGraph> group_graphs2;
  ge::AscGraph graph2("graph1_equal");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest7_AddSwapInput(graph2), ge::SUCCESS);
  group_graphs2.emplace_back(graph2);
  EXPECT_FALSE(ReuseGroupUtils::IsGroupGraphsEquivalent(group_graphs1, group_graphs2));
}

TEST_F(EquivalentGraphRecongnizerUnitTest, GroupGraphDifferentExprType) {
  std::vector<ge::AscGraph> group_graphs1;
  ge::AscGraph graph1("graph");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest1(graph1), ge::SUCCESS);
  group_graphs1.emplace_back(graph1);
  std::vector<ge::AscGraph> group_graphs2;
  ge::AscGraph graph2("graph1_equal");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest1_ConstND(graph2), ge::SUCCESS);
  group_graphs2.emplace_back(graph2);
  EXPECT_FALSE(ReuseGroupUtils::IsGroupGraphsEquivalent(group_graphs1, group_graphs2));
}

TEST_F(EquivalentGraphRecongnizerUnitTest, GroupGraphSameExprValue) {
  std::vector<ge::AscGraph> group_graphs1;
  ge::AscGraph graph1("graph");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest1(graph1), ge::SUCCESS);
  group_graphs1.emplace_back(graph1);
  std::vector<ge::AscGraph> group_graphs2;
  ge::AscGraph graph2("graph1_equal");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest1_EqualValue(graph2), ge::SUCCESS);
  group_graphs2.emplace_back(graph2);
  EXPECT_TRUE(ReuseGroupUtils::IsGroupGraphsEquivalent(group_graphs1, group_graphs2));
}

TEST_F(EquivalentGraphRecongnizerUnitTest, GroupGraphDifferentExprValue) {
  std::vector<ge::AscGraph> group_graphs1;
  ge::AscGraph graph1("graph");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest1_NotEqualValue2(graph1), ge::SUCCESS);
  group_graphs1.emplace_back(graph1);
  std::vector<ge::AscGraph> group_graphs2;
  ge::AscGraph graph2("graph1_equal");
  ASSERT_EQ(ge::ascir::cg::BuildAscendGraphTest1_NotEqualValue3(graph2), ge::SUCCESS);
  group_graphs2.emplace_back(graph2);
  EXPECT_FALSE(ReuseGroupUtils::IsGroupGraphsEquivalent(group_graphs1, group_graphs2));
}

TEST_F(EquivalentGraphRecongnizerUnitTest, IsTensorViewEquivalentViewNotSame) {
  ge::AscGraph graph1("graph");
  ge::AscGraph graph2("graph1_equal");
  EquivalentGraphRecognizer recognizer(graph1, graph2);
  ge::AscTensorAttr tensor1;
  tensor1.repeats.emplace_back(ge::Symbol(1));
  ge::AscTensorAttr tensor2;
  tensor2.repeats.emplace_back(ge::Symbol(1));
  tensor2.repeats.emplace_back(ge::Symbol(1));
  EXPECT_EQ(recognizer.IsTensorViewEquivalent(tensor1, tensor2), false);
}

TEST_F(EquivalentGraphRecongnizerUnitTest, IsTensorViewEquivalentViewNotSame2) {
  ge::AscGraph graph1("graph");
  ge::AscGraph graph2("graph1_equal");
  EquivalentGraphRecognizer recognizer(graph1, graph2);
  ge::AscTensorAttr tensor1;
  tensor1.strides.emplace_back(ge::Symbol(1));
  ge::AscTensorAttr tensor2;
  tensor2.strides.emplace_back(ge::Symbol(1));
  tensor2.strides.emplace_back(ge::Symbol(1));
  EXPECT_EQ(recognizer.IsTensorViewEquivalent(tensor1, tensor2), false);
}

TEST_F(EquivalentGraphRecongnizerUnitTest, IsTensorViewEquivalentViewNotSame3) {
  ge::AscGraph graph1("graph");
  ge::AscGraph graph2("graph1_equal");
  EquivalentGraphRecognizer recognizer(graph1, graph2);
  ge::AscTensorAttr tensor1;
  tensor1.vectorized_strides.emplace_back(ge::Symbol(1));
  ge::AscTensorAttr tensor2;
  tensor2.vectorized_strides.emplace_back(ge::Symbol(1));
  tensor2.vectorized_strides.emplace_back(ge::Symbol(1));
  EXPECT_EQ(recognizer.IsTensorViewEquivalent(tensor1, tensor2), false);
}

TEST_F(EquivalentGraphRecongnizerUnitTest, IsTensorViewEquivalentStrideExprNotSame) {
  ge::AscGraph graph1("graph");
  ge::AscGraph graph2("graph1_equal");
  EquivalentGraphRecognizer recognizer(graph1, graph2);
  ge::AscTensorAttr tensor1;
  tensor1.repeats.emplace_back(ge::Symbol(10));
  tensor1.repeats.emplace_back(ge::Symbol(5));
  tensor1.strides.emplace_back(ge::Symbol(5));
  tensor1.strides.emplace_back(ge::Symbol(1));
  ge::AscTensorAttr tensor2;
  tensor2.repeats.emplace_back(ge::Symbol(10));
  tensor2.repeats.emplace_back(ge::Symbol(5));
  tensor2.strides.emplace_back(ge::Symbol(8));
  tensor2.strides.emplace_back(ge::Symbol(1));
  EXPECT_EQ(recognizer.IsTensorViewEquivalent(tensor1, tensor2), false);
}

TEST_F(EquivalentGraphRecongnizerUnitTest, IsTensorViewEquivalentVectorizedStrideExprNotSame) {
  ge::AscGraph graph1("graph");
  ge::AscGraph graph2("graph1_equal");
  EquivalentGraphRecognizer recognizer(graph1, graph2);
  ge::AscTensorAttr tensor1;
  tensor1.repeats.emplace_back(ge::Symbol(10));
  tensor1.repeats.emplace_back(ge::Symbol(5));
  tensor1.strides.emplace_back(ge::Symbol(5));
  tensor1.strides.emplace_back(ge::Symbol(1));
  tensor1.vectorized_strides.emplace_back(ge::Symbol(5));
  tensor1.vectorized_strides.emplace_back(ge::Symbol(1));
  ge::AscTensorAttr tensor2;
  tensor2.repeats.emplace_back(ge::Symbol(10));
  tensor2.repeats.emplace_back(ge::Symbol(5));
  tensor2.strides.emplace_back(ge::Symbol(5));
  tensor2.strides.emplace_back(ge::Symbol(1));
  tensor2.vectorized_strides.emplace_back(ge::Symbol(8));
  tensor2.vectorized_strides.emplace_back(ge::Symbol(1));
  EXPECT_EQ(recognizer.IsTensorViewEquivalent(tensor1, tensor2), false);
}

TEST_F(EquivalentGraphRecongnizerUnitTest, IsTensorViewEquivalentFreeSymbolsNotSameSize) {
  ge::AscGraph graph1("graph");
  ge::AscGraph graph2("graph1_equal");
  EquivalentGraphRecognizer recognizer(graph1, graph2);
  ge::AscTensorAttr tensor1;
  tensor1.repeats.emplace_back(ge::Symbol(10) * ge::Symbol("ND") + ge::Symbol("A") * ge::Symbol("B"));
  tensor1.repeats.emplace_back(ge::Symbol(5));
  tensor1.strides.emplace_back(ge::Symbol(5));
  tensor1.strides.emplace_back(ge::Symbol(1));
  tensor1.vectorized_strides.emplace_back(ge::Symbol(5));
  tensor1.vectorized_strides.emplace_back(ge::Symbol(1));
  ge::AscTensorAttr tensor2;
  tensor2.repeats.emplace_back(ge::Symbol(10) / ge::Symbol("B"));
  tensor2.repeats.emplace_back(ge::Symbol(5));
  tensor2.strides.emplace_back(ge::Symbol(5));
  tensor2.strides.emplace_back(ge::Symbol(1));
  tensor2.vectorized_strides.emplace_back(ge::Symbol(5));
  tensor2.vectorized_strides.emplace_back(ge::Symbol(1));
  EXPECT_EQ(recognizer.IsTensorViewEquivalent(tensor1, tensor2), false);
}

TEST_F(EquivalentGraphRecongnizerUnitTest, IsTensorViewEquivalentFreeSymbolsNotSameType) {
  ge::AscGraph graph1("graph");
  ge::AscGraph graph2("graph1_equal");
  EquivalentGraphRecognizer recognizer(graph1, graph2);
  ge::AscTensorAttr tensor1;
  tensor1.repeats.emplace_back(ge::Symbol(100) + ge::Symbol("A") * ge::Symbol("B"));
  tensor1.repeats.emplace_back(ge::Symbol(5));
  tensor1.strides.emplace_back(ge::Symbol(5));
  tensor1.strides.emplace_back(ge::Symbol(1));
  tensor1.vectorized_strides.emplace_back(ge::Symbol(5));
  tensor1.vectorized_strides.emplace_back(ge::Symbol(1));
  ge::AscTensorAttr tensor2;
  tensor2.repeats.emplace_back(ge::Symbol(10) + ge::Symbol(10) / ge::Symbol("D") +
                               ge::Symbol(10) / ge::Symbol("E"));
  tensor2.repeats.emplace_back(ge::Symbol(5));
  tensor2.strides.emplace_back(ge::Symbol(5));
  tensor2.strides.emplace_back(ge::Symbol(1));
  tensor2.vectorized_strides.emplace_back(ge::Symbol(8));
  tensor2.vectorized_strides.emplace_back(ge::Symbol(1));
  EXPECT_EQ(recognizer.IsTensorViewEquivalent(tensor1, tensor2), false);
}