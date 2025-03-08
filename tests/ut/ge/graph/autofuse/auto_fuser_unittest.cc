/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/
#include "autofuser.h"
#include <gtest/gtest.h>
#include <map>
#include "common/compliant_share_graph.h"
#include "graph/manager/graph_manager.h"
#include "graph/attribute_group/attr_group_symbolic_desc.h"
#include "graph/utils/graph_utils.h"
#include "compiler/graph/optimize/autofuse/utils/autofuse_attrs.h"
#include "inc/graph/ge_local_context.h"
#include "toolchain/slog.h"
#include "common/env_path.h"
#include "graph/ascend_ir/ascend_ir_core/ascend_ir.h"
#include "tests/framework/ge_runtime_stub/include/common/topo_checker.h"
#include "tests/framework/ge_runtime_stub/include/common/summary_checker.h"
#include "faker/space_registry_faker.h"
#include "mmpa/mmpa_api.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_inference.h"

namespace ge {
class AutofuserUT : public testing::Test {
 void SetUp() override {
   dlog_setlevel(0, 0, 0);
   setenv("ENABLE_AUTO_FUSE", "1", 1);
   gert::LoadDefaultSpaceRegistry();
 }
 void TearDown() override {
   gert::UnLoadDefaultSpaceRegistry();
   unsetenv("DUMP_GE_GRAPH");
   unsetenv("DUMP_GRAPH_LEVEL");
   unsetenv("ENABLE_AUTO_FUSE");
 }
};
TEST_F(AutofuserUT, Symbolic_AllConstDimValue_AllConstSymbol) {
 const auto graph = cg::BuildAddGraph({4, 5, 6}, {4, 5, 6});
 ASSERT_NE(graph, nullptr);

 std::vector<GeTensor> inputs;
 GeTensorDesc td;
 td.SetShape((GeShape({4, 5, 6})));
 td.SetOriginShape((GeShape({4, 5, 6})));
 inputs.emplace_back(td);
 inputs.emplace_back(td);

 ASSERT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
 SymbolicShapeInference symbolic;
 symbolic.Infer(graph);

 std::vector<Expression> expect{Symbol(4), Symbol(5), Symbol(6)};

 auto data0 = graph->FindNode("input_0");
 ASSERT_NE(data0, nullptr);
 auto attr0 = data0->GetOpDescBarePtr()->GetOutputDescPtr(0)->GetAttrsGroup<SymbolicDescAttr>();
 ASSERT_NE(attr0, nullptr);
 ASSERT_EQ(attr0->symbolic_tensor.GetOriginSymbolShape().GetDims(), expect);
 // ASSERT_EQ(attr0->symbolic_tensor.GetStorageSymbolShape().GetDims(), expect);

 auto data1 = graph->FindNode("input_1");
 ASSERT_NE(data1, nullptr);
 auto attr1 = data1->GetOpDescBarePtr()->GetOutputDescPtr(0)->GetAttrsGroup<SymbolicDescAttr>();
 ASSERT_NE(attr1, nullptr);
 ASSERT_EQ(attr1->symbolic_tensor.GetOriginSymbolShape().GetDims(), expect);
 // ASSERT_EQ(attr1->symbolic_tensor.GetStorageSymbolShape().GetDims(), expect);
}
/*
* 普通的fuse流程
*/
TEST_F(AutofuserUT, AddFuse) {
 const auto graph = cg::BuildAddGraph({4, 5, 6}, {4, 5, 6});
 ASSERT_NE(graph, nullptr);
 std::vector<GeTensor> inputs;
 GeTensorDesc td;
 td.SetShape((GeShape({4, 5, 6})));
 td.SetOriginShape((GeShape({4, 5, 6})));
 inputs.emplace_back(td);
 inputs.emplace_back(td);

 ASSERT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
 SymbolicShapeInference symbolic;
 symbolic.Infer(graph);
 Autofuser autofuser;
 ASSERT_EQ(autofuser.Fuse(graph), SUCCESS);
}

/*
* 单算子流程不会进入fuse流程
*/
TEST_F(AutofuserUT, AddFuseSingleOpNoFuse) {
 const auto graph = cg::BuildAddGraph({4, 5, 6}, {4, 5, 6});
 ASSERT_NE(graph, nullptr);
 ge::AttrUtils::SetBool(graph, ge::ATTR_SINGLE_OP_SCENE, true);
 std::vector<GeTensor> inputs;
 GeTensorDesc td;
 td.SetShape((GeShape({4, 5, 6})));
 td.SetOriginShape((GeShape({4, 5, 6})));
 inputs.emplace_back(td);
 inputs.emplace_back(td);

 ASSERT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
 SymbolicShapeInference symbolic;
 symbolic.Infer(graph);
 Autofuser autofuser;
 ASSERT_EQ(autofuser.Fuse(graph), SUCCESS);
 auto node = graph->FindFirstNodeMatchType("Add");
 ASSERT_NE(node, nullptr);
 node = graph->FindFirstNodeMatchType("AscBackend");
 ASSERT_EQ(node, nullptr);
}
/**
*  netoutput
*   /   \
* Relu  Relu
*   \  /
*    Add
*/
TEST_F(AutofuserUT, DISABLED_AddReluReluFuse) {
 const auto graph = cg::BuildAddReluReluGraph({4, 5, 6}, {4, 5, 6});
 ASSERT_NE(graph, nullptr);
 std::vector<GeTensor> inputs;
 GeTensorDesc td;
 td.SetShape((GeShape({4, 5, 6})));
 td.SetOriginShape((GeShape({4, 5, 6})));
 inputs.emplace_back(td);
 inputs.emplace_back(td);

 ASSERT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
 SymbolicShapeInference symbolic;
 symbolic.Infer(graph);
 Autofuser autofuser;
 ASSERT_EQ(autofuser.Fuse(graph), SUCCESS);

 std::map<std::string, size_t> node_types_to_count0;
 node_types_to_count0.emplace("Data", 2);
 node_types_to_count0.emplace("AscBackend", 1);
 node_types_to_count0.emplace("NetOutput", 1);
 EXPECT_EQ(gert::SummaryChecker(graph).StrictDirectNodeTypes(node_types_to_count0), "success");
 // auto asc_bc = graph->FindFirstNodeMatchType("AscBackend");
 // ASSERT_NE(asc_bc, nullptr);
 // auto attr = asc_bc->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>();
 // ASSERT_NE(attr, nullptr);
 // ASSERT_NE(attr->fused_graph, nullptr);
 // const auto &fused_graph = attr->fused_graph;
 // std::map<std::string, size_t> node_types_to_count;
 // node_types_to_count.emplace("Data", 2);
 // node_types_to_count.emplace("Load", 2);
 // node_types_to_count.emplace("Add", 1);
 // node_types_to_count.emplace("Relu", 1);
 // node_types_to_count.emplace("Abs", 1);
 // node_types_to_count.emplace("Store", 1);
 // node_types_to_count.emplace("Output", 1);
 // EXPECT_EQ(gert::SummaryChecker(fused_graph).StrictDirectNodeTypes(node_types_to_count), "success");
}

/**
*  netoutput
*       \
*      add
*   /       \
* Relu      Relu
*  \        /
*  \      tranposed(0,2,1)
*   \      /
*    \   transposed(0,2,1)
*     \  /
*    data
*/
TEST_F(AutofuserUT, DISABLED_AddReluReluTransposeDFuse) {
 const auto graph = cg::BuildAddReluTransposeGraph({4, 5, 6});
 ASSERT_NE(graph, nullptr);
 std::vector<GeTensor> inputs;
 GeTensorDesc td;
 td.SetShape((GeShape({4, 5, 6})));
 td.SetOriginShape((GeShape({4, 5, 6})));
 inputs.emplace_back(td);

 ASSERT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
 SymbolicShapeInference symbolic;
 symbolic.Infer(graph);
 Autofuser autofuser;
 ASSERT_EQ(autofuser.Fuse(graph), SUCCESS);

 std::map<std::string, size_t> node_types_to_count0;
 node_types_to_count0.emplace("Data", 1);
 node_types_to_count0.emplace("AscBackend", 1);
 node_types_to_count0.emplace("TransposeD", 2);
 node_types_to_count0.emplace("NetOutput", 1);
 EXPECT_EQ(gert::SummaryChecker(graph).StrictDirectNodeTypes(node_types_to_count0), "success");
 // auto asc_bc = graph->FindFirstNodeMatchType("AscBackend");
 // ASSERT_NE(asc_bc, nullptr);
 // auto attr = asc_bc->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>();
 // ASSERT_NE(attr, nullptr);
 // ASSERT_NE(attr->fused_graph, nullptr);
 // const auto &fused_graph = attr->fused_graph;
 // GE_DUMP(fused_graph, "fused_graph");
 // std::map<std::string, size_t> node_types_to_count;
 // node_types_to_count.emplace("Data", 2);
 // node_types_to_count.emplace("Load", 2);
 // node_types_to_count.emplace("Add", 1);
 // node_types_to_count.emplace("Relu", 2);
 // node_types_to_count.emplace("Store", 1);
 // node_types_to_count.emplace("Output", 1);
 // EXPECT_EQ(gert::SummaryChecker(fused_graph).StrictDirectNodeTypes(node_types_to_count), "success");
}

/**
*     data0
*       \
*       relu
*         \
*       ReduceSumD   data1
*             \      /
*               add
*                \
*             netoutput
*/
TEST_F(AutofuserUT, DISABLED_ReduceCase1Fuse) {
 const auto graph = cg::BuildReduceCase1Graph({4, 5, 6}, {4, 5, 6});
 ASSERT_NE(graph, nullptr);
 std::vector<GeTensor> inputs;
 GeTensorDesc td;
 td.SetShape((GeShape({4, 5, 6})));
 td.SetOriginShape((GeShape({4, 5, 6})));
 inputs.emplace_back(td);
 inputs.emplace_back(td);

 ASSERT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
 SymbolicShapeInference symbolic;
 symbolic.Infer(graph);
 Autofuser autofuser;
 ASSERT_EQ(autofuser.Fuse(graph), SUCCESS);

 std::map<std::string, size_t> node_types_to_count;
 node_types_to_count.emplace("Data", 2);
 node_types_to_count.emplace("Add", 1);
 node_types_to_count.emplace("AscBackend", 1);
 node_types_to_count.emplace("NetOutput", 1);
 EXPECT_EQ(gert::SummaryChecker(graph).StrictDirectNodeTypes(node_types_to_count), "success");

 // auto asc_bc = graph->FindFirstNodeMatchType("AscBackend");
 // ASSERT_NE(asc_bc, nullptr);
 // auto attr = asc_bc->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>();
 // ASSERT_NE(attr, nullptr);
 // ASSERT_NE(attr->fused_graph, nullptr);
 // const auto &fused_graph = attr->fused_graph;
 // std::map<std::string, size_t> node_types_to_count_in_fuse_graph;
 // node_types_to_count_in_fuse_graph.emplace("Data", 1);
 // node_types_to_count_in_fuse_graph.emplace("Load", 1);
 // node_types_to_count_in_fuse_graph.emplace("Relu", 1);
 // node_types_to_count_in_fuse_graph.emplace("ReduceSumD", 1);
 // node_types_to_count_in_fuse_graph.emplace("Store", 1);
 // node_types_to_count_in_fuse_graph.emplace("Output", 1);
 // EXPECT_EQ(gert::SummaryChecker(fused_graph).StrictDirectNodeTypes(node_types_to_count_in_fuse_graph),
 //           "success");
 // check node edge
 auto netoutput = graph->FindFirstNodeMatchType("NetOutput");
 ASSERT_NE(netoutput, nullptr);
 auto add = graph->FindFirstNodeMatchType("Add");
 ASSERT_NE(add, nullptr);
 ASSERT_TRUE(gert::NodeTopoChecker(netoutput).ConnectFrom(std::vector<std::string>{add->GetName()}));
}

/**
*     data0
*       \
*       sigmoid
*         \
*       ReduceSumD   data1
*             \      /
*               add
*                \
*                abs
*                 |
*             netoutput
*/
TEST_F(AutofuserUT, DISABLED_ReduceCase2Fuse) {
 const auto graph = cg::BuildReduceCase2Graph({4, 5, 6}, {4, 5, 6});
 ASSERT_NE(graph, nullptr);
 std::vector<GeTensor> inputs;
 GeTensorDesc td;
 td.SetShape((GeShape({4, 5, 6})));
 td.SetOriginShape((GeShape({4, 5, 6})));
 inputs.emplace_back(td);
 inputs.emplace_back(td);

 ASSERT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
 SymbolicShapeInference symbolic;
 symbolic.Infer(graph);
 Autofuser autofuser;
 ASSERT_EQ(autofuser.Fuse(graph), SUCCESS);

 std::map<std::string, size_t> node_types_to_count;
 node_types_to_count.emplace("Data", 2);
 node_types_to_count.emplace("AscBackend", 1);
 node_types_to_count.emplace("NetOutput", 1);
 EXPECT_EQ(gert::SummaryChecker(graph).StrictDirectNodeTypes(node_types_to_count), "success");

 // auto asc_bc = graph->FindFirstNodeMatchType("AscBackend");
 // ASSERT_NE(asc_bc, nullptr);
 // auto attr = asc_bc->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>();
 // ASSERT_NE(attr, nullptr);
 // ASSERT_NE(attr->fused_graph, nullptr);
 // const auto &fused_graph = attr->fused_graph;
 // std::map<std::string, size_t> node_types_to_count_in_fuse_graph;
 // node_types_to_count_in_fuse_graph.emplace("Data", 2);
 // node_types_to_count_in_fuse_graph.emplace("Load", 2);
 // node_types_to_count_in_fuse_graph.emplace("Sigmoid", 1);
 // node_types_to_count_in_fuse_graph.emplace("ReduceSumD", 1);
 // node_types_to_count_in_fuse_graph.emplace("Abs", 1);
 // node_types_to_count_in_fuse_graph.emplace("Add", 1);
 // node_types_to_count_in_fuse_graph.emplace("Broadcast", 1);
 // node_types_to_count_in_fuse_graph.emplace("Store", 1);
 // node_types_to_count_in_fuse_graph.emplace("Output", 1);
 // EXPECT_EQ(gert::SummaryChecker(fused_graph).StrictDirectNodeTypes(node_types_to_count_in_fuse_graph),
 //           "success");
}

/**
*        data0
*          |
*       ReduceSumD
*          |
*         abs
*          |
*       netoutput
*/
TEST_F(AutofuserUT, DISABLED_ReduceCase3Fuse) {
 const auto graph = cg::BuildReduceCase3Graph({4, 5, 6}, {4, 5, 6});
 ASSERT_NE(graph, nullptr);
 std::vector<GeTensor> inputs;
 GeTensorDesc td;
 td.SetShape((GeShape({4, 5, 6})));
 td.SetOriginShape((GeShape({4, 5, 6})));
 inputs.emplace_back(td);
 inputs.emplace_back(td);

 ASSERT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
 SymbolicShapeInference symbolic;
 symbolic.Infer(graph);
 Autofuser autofuser;
 ASSERT_EQ(autofuser.Fuse(graph), SUCCESS);

 std::map<std::string, size_t> node_types_to_count;
 node_types_to_count.emplace("Data", 1);
 // reduce 在这种场景下，即使只有一个，也会去做 realize
 node_types_to_count.emplace("AscBackend", 1);
 node_types_to_count.emplace("Abs", 1);
 node_types_to_count.emplace("NetOutput", 1);
 EXPECT_EQ(gert::SummaryChecker(graph).StrictDirectNodeTypes(node_types_to_count), "success");
}

/**
*    netoutput
*     /   \
*  rsqrt   \
*   /       \
* Relu   MatMul
*    \     /   \
*      Add     data3
*     /    \
*  data1  data2
*/
TEST_F(AutofuserUT, DISABLED_AddReluMatmulFuse) {
 const auto graph = cg::BuildAddReluRsqrtMatMulGraph({4, 5}, {4, 5}, {4, 6});
 ASSERT_NE(graph, nullptr);
 std::vector<GeTensor> inputs;
 GeTensorDesc td;
 td.SetShape((GeShape({4, 5})));
 td.SetOriginShape((GeShape({4, 5})));
 GeTensorDesc td1;
 td1.SetShape((GeShape({4, 6})));
 td1.SetOriginShape((GeShape({4, 6})));
 inputs.emplace_back(td);
 inputs.emplace_back(td);
 inputs.emplace_back(td1);

 ASSERT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
 SymbolicShapeInference symbolic;
 symbolic.Infer(graph);
 Autofuser autofuser;
 ASSERT_EQ(autofuser.Fuse(graph), SUCCESS);

 std::map<std::string, size_t> node_types_to_count;
 node_types_to_count.emplace("Data", 3);
 node_types_to_count.emplace("Add", 1);
 node_types_to_count.emplace("AscBackend", 1);
 node_types_to_count.emplace("MatMul", 1);
 node_types_to_count.emplace("NetOutput", 1);
 EXPECT_EQ(gert::SummaryChecker(graph).StrictDirectNodeTypes(node_types_to_count), "success");

 auto asc_bc = graph->FindFirstNodeMatchType("AscBackend");
 ASSERT_NE(asc_bc, nullptr);
 // auto attr = asc_bc->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>();
 // ASSERT_NE(attr, nullptr);
 // ASSERT_NE(attr->fused_graph, nullptr);
 // const auto &fused_graph = attr->fused_graph;
 // GE_DUMP(fused_graph, "fused_graph");
 // std::map<std::string, size_t> node_types_to_count_in_fuse_graph;
 // node_types_to_count_in_fuse_graph.emplace("Data", 2);
 // node_types_to_count_in_fuse_graph.emplace("Load", 2);
 // node_types_to_count_in_fuse_graph.emplace("Add", 1);
 // node_types_to_count_in_fuse_graph.emplace("Relu", 1);
 // node_types_to_count_in_fuse_graph.emplace("Rsqrt", 1);
 // node_types_to_count_in_fuse_graph.emplace("Store", 1);
 // node_types_to_count_in_fuse_graph.emplace("Output", 1);
 // EXPECT_EQ(gert::SummaryChecker(fused_graph).StrictDirectNodeTypes(node_types_to_count_in_fuse_graph),
 //           "success");
 // check node edge
 auto netoutput = graph->FindFirstNodeMatchType("NetOutput");
 ASSERT_NE(netoutput, nullptr);
 ASSERT_TRUE(gert::NodeTopoChecker(netoutput).ConnectFrom(std::vector<std::string>{asc_bc->GetName()}));
 auto matmul = graph->FindFirstNodeMatchType("MatMul");
 ASSERT_NE(matmul, nullptr);
 ASSERT_TRUE(gert::NodeTopoChecker(netoutput).ConnectFrom(std::vector<std::string>{matmul->GetName()}));
 auto data = graph->FindFirstNodeMatchType("Data");
 ASSERT_NE(data, nullptr);
 ASSERT_FALSE(gert::NodeTopoChecker(netoutput).ConnectFrom(std::vector<std::string>{data->GetName()}));
 auto add = graph->FindFirstNodeMatchType("Add");
 ASSERT_TRUE(gert::NodeTopoChecker(matmul).ConnectFrom(std::vector<std::string>{add->GetName()}));
}


TEST_F(AutofuserUT, DISABLED_OnlyOneGeNodeSkipRealizeFuse) {
 const auto graph = cg::BuildOnlyOneNodeSkipRealizeGraph({4, 5}, {4, 5}, {4, 6});
 ASSERT_NE(graph, nullptr);
 std::vector<GeTensor> inputs;
 GeTensorDesc td;
 td.SetShape((GeShape({4, 5})));
 td.SetOriginShape((GeShape({4, 5})));
 GeTensorDesc td1;
 td1.SetShape((GeShape({4, 6})));
 td1.SetOriginShape((GeShape({4, 6})));
 inputs.emplace_back(td);
 inputs.emplace_back(td);
 inputs.emplace_back(td1);

 ASSERT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
 SymbolicShapeInference symbolic;
 symbolic.Infer(graph);
 Autofuser autofuser;
 ASSERT_EQ(autofuser.Fuse(graph), SUCCESS);

 std::map<std::string, size_t> node_types_to_count;
 node_types_to_count.emplace("Data", 3);
 node_types_to_count.emplace("Add", 1);
 node_types_to_count.emplace("AscBackend", 1);
 node_types_to_count.emplace("MatMul", 1);
 node_types_to_count.emplace("TransposeD", 1);
 node_types_to_count.emplace("NetOutput", 1);
 EXPECT_EQ(gert::SummaryChecker(graph).StrictDirectNodeTypes(node_types_to_count), "success");

 // auto asc_bc = graph->FindFirstNodeMatchType("AscBackend");
 // ASSERT_NE(asc_bc, nullptr);
 // auto attr = asc_bc->GetOpDesc()->GetAttrsGroup<AutoFuseAttrs>();
 // ASSERT_NE(attr, nullptr);
 // ASSERT_NE(attr->fused_graph, nullptr);
 // const auto &fused_graph = attr->fused_graph;
 // GE_DUMP(fused_graph, "fused_graph");
 // std::map<std::string, size_t> node_types_to_count_in_fuse_graph;
 // node_types_to_count_in_fuse_graph.emplace("Data", 1);
 // node_types_to_count_in_fuse_graph.emplace("Load", 1);
 // node_types_to_count_in_fuse_graph.emplace("Relu", 2);
 // node_types_to_count_in_fuse_graph.emplace("Abs", 1);
 // node_types_to_count_in_fuse_graph.emplace("Sigmoid", 1);
 // node_types_to_count_in_fuse_graph.emplace("Store", 2);
 // node_types_to_count_in_fuse_graph.emplace("Output", 2);
 // EXPECT_EQ(gert::SummaryChecker(fused_graph).StrictDirectNodeTypes(node_types_to_count_in_fuse_graph),
 //           "success");
}

/**
*        netoutput
*            |
*         ConcatV2D
*        /       \
*      relu1     relu2
*     /            \
*   data1          data2
*/
TEST_F(AutofuserUT, BuildReluReluConcatGraphFuse) {
 const auto graph = cg::BuildReluReluConcatGraph({4, 5}, {4, 5});
 ASSERT_NE(graph, nullptr);
 std::vector<GeTensor> inputs;
 GeTensorDesc td;
 td.SetShape((GeShape({4, 5})));
 td.SetOriginShape((GeShape({4, 5})));
 inputs.emplace_back(td);
 inputs.emplace_back(td);

 ASSERT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
 SymbolicShapeInference symbolic;
 symbolic.Infer(graph);
 Autofuser autofuser;
 ASSERT_EQ(autofuser.Fuse(graph), SUCCESS);

 std::map<std::string, size_t> node_types_to_count;
 node_types_to_count.emplace("Data", 2);
 node_types_to_count.emplace("ConcatV2D", 1);
 node_types_to_count.emplace("Relu", 2);
 node_types_to_count.emplace("NetOutput", 1);
 EXPECT_EQ(gert::SummaryChecker(graph).StrictDirectNodeTypes(node_types_to_count), "success");
}

/**
*        netoutput
*            |
*         ConcatV2
*        /       \
*      relu     square
*     /            \
*   data1          data2
*/
TEST_F(AutofuserUT, BuildReluSquareConcatV2GraphFuse) {
 const auto graph = cg::BuildReluSquareConcatV2Graph({4, 5}, {4, 5});
 ASSERT_NE(graph, nullptr);
 std::vector<GeTensor> inputs;
 GeTensorDesc td;
 td.SetShape((GeShape({4, 5})));
 td.SetOriginShape((GeShape({4, 5})));
 inputs.emplace_back(td);
 inputs.emplace_back(td);

 ASSERT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
 SymbolicShapeInference symbolic;
 symbolic.Infer(graph);
 Autofuser autofuser;
 ASSERT_EQ(autofuser.Fuse(graph), SUCCESS);

 std::map<std::string, size_t> node_types_to_count;
 node_types_to_count.emplace("Data", 2);
 node_types_to_count.emplace("Const", 1);
 node_types_to_count.emplace("ConcatV2", 1);
 node_types_to_count.emplace("Relu", 1);
 node_types_to_count.emplace("Square", 1);
 node_types_to_count.emplace("NetOutput", 1);
 EXPECT_EQ(gert::SummaryChecker(graph).StrictDirectNodeTypes(node_types_to_count), "success");
}

/*
* 测试存在不支持lowing的fuse流程
*/
TEST_F(AutofuserUT, AddFuseAndOthersNot) {
 const auto graph = cg::BuildAddFillGraph({4, 5, 6}, {4, 5, 6});
 ASSERT_NE(graph, nullptr);
 std::vector<GeTensor> inputs;
 GeTensorDesc td;
 td.SetShape((GeShape({4, 5, 6})));
 td.SetOriginShape((GeShape({4, 5, 6})));
 inputs.emplace_back(td);
 inputs.emplace_back(td);

 ASSERT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
 SymbolicShapeInference symbolic;
 symbolic.Infer(graph);
 Autofuser autofuser;
 ASSERT_EQ(autofuser.Fuse(graph), SUCCESS);
}

/*
* 含有decomposed节点的fuse流程
*/
TEST_F(AutofuserUT, SoftMaxFuse) {
 const auto graph = cg::BuildSoftmaxGraph({4, 5, 6});
 ASSERT_NE(graph, nullptr);
 std::vector<GeTensor> inputs;
 GeTensorDesc td;
 td.SetShape((GeShape({4, 5, 6})));
 td.SetOriginShape((GeShape({4, 5, 6})));
 inputs.emplace_back(td);

 ASSERT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
 SymbolicShapeInference symbolic;
 symbolic.Infer(graph);
 Autofuser autofuser;
 ASSERT_EQ(autofuser.Fuse(graph), SUCCESS);
}

/*
* 含有decomposed节点的fuse流程, 且decomposed子图从中间开始realize，realize后剩余的decomposed 节点包含data的场景
*/
TEST_F(AutofuserUT, DecomposedDataLowerAfterRealizeInDecomposedGraph) {
 vector<std::vector<int64_t>> shapes;
 for (size_t i = 0; i < 20; i++) {
   shapes.push_back({4, 5, 6});
 }

 const auto graph = cg::BuildAddNGraph(shapes);
 ASSERT_NE(graph, nullptr);
 std::vector<GeTensor> inputs;
 GeTensorDesc td;
 td.SetShape((GeShape({4, 5, 6})));
 td.SetOriginShape((GeShape({4, 5, 6})));
 for (size_t i = 0; i < 20; i++) {
   inputs.emplace_back(td);
 }

 ASSERT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
 SymbolicShapeInference symbolic;
 symbolic.Infer(graph);
 Autofuser autofuser;
 ASSERT_EQ(autofuser.Fuse(graph), SUCCESS);

 AttrStore as;
 auto attr6 = as.GetOrCreateAttrsGroup<AscTensorAttr>();
 ASSERT_NE(attr6, nullptr);
 attr6->que.name = "Hello";
 AttrStore as1(as);
 auto as1_atr = as1.GetAttrsGroup<AscTensorAttr>();
 ASSERT_NE(as1_atr, nullptr);
}

/*
* 含有decomposed节点的fuse流程
*/
TEST_F(AutofuserUT, SoftMax_AddFuse) {
 const auto graph = cg::BuildSoftmaxAddGraph({4, 5, 6}, {4, 5, 6});
 ASSERT_NE(graph, nullptr);
 std::vector<GeTensor> inputs;
 GeTensorDesc td;
 td.SetShape((GeShape({4, 5, 6})));
 td.SetOriginShape((GeShape({4, 5, 6})));
 inputs.emplace_back(td);
 inputs.emplace_back(td);

 ASSERT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
 SymbolicShapeInference symbolic;
 symbolic.Infer(graph);
 Autofuser autofuser;
 ASSERT_EQ(autofuser.Fuse(graph), SUCCESS);
}

TEST_F(AutofuserUT, SoftMax_AddNFuse) {
 const auto graph = cg::BuildSoftmaxAddNGraph({4, 5, 6}, {{4, 5, 6}, {4, 5, 6}, {4, 5, 6}});
 ASSERT_NE(graph, nullptr);
 std::vector<GeTensor> inputs;
 GeTensorDesc td;
 td.SetShape((GeShape({4, 5, 6})));
 td.SetOriginShape((GeShape({4, 5, 6})));
 inputs.emplace_back(td);
 inputs.emplace_back(td);
 inputs.emplace_back(td);
 inputs.emplace_back(td);

 ASSERT_EQ(SymbolicShapeInference::Symbolize(graph, inputs), SUCCESS);
 SymbolicShapeInference symbolic;
 symbolic.Infer(graph);
 Autofuser autofuser;
 ASSERT_EQ(autofuser.Fuse(graph), SUCCESS);
}

}  // namespace ge
