/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include "fe_llt_utils.h"
#define protected public
#define private public
#include "common/platform_utils.h"
#include "common/configuration.h"
#include "platform/platform_info.h"
#include "ops_kernel_store/fe_ops_kernel_info_store.h"
#include "ops_store/ops_kernel_manager.h"
#include "adapter/tbe_adapter/tbe_op_store_adapter.h"
#include "graph/compute_graph.h"
#include "graph/graph.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/graph_utils.h"
#include "pass_manager.h"
#include "register/graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/cube_trans_fixpipe_fusion_pass.h"
#undef protected
#undef private

using namespace testing;
using namespace ge;
using namespace fe;

namespace fe{

class cube_trans_fixpipe_unittest : public testing::Test {
 public:
  FEOpsKernelInfoStorePtr fe_ops_kernel_info_store_ptr;
 protected:
  static void SetUpTestCase() {
    PlatformInfoManager::Instance().opti_compilation_info_.soc_version = "Ascend310B1";
    PlatformInfoManager::Instance().opti_compilation_infos_.SetSocVersion("Ascend310B1");
    PlatformUtils::Instance().soc_version_ = "Ascend310B1";
  }
  void SetUp()
  {
    fe_ops_kernel_info_store_ptr = make_shared<fe::FEOpsKernelInfoStore>(fe::AI_CORE_NAME);
    FEOpsStoreInfo tbe_builtin {
            0,
            "tbe-builtin",
            EN_IMPL_HW_TBE,
            GetCodeDir() + "/tests/engines/nneng/st/testcase/ops_kernel_store/fe_config/tbe_opinfo",
            "",
            false,
            false};
    vector<FEOpsStoreInfo> store_info;
    store_info.emplace_back(tbe_builtin);
    Configuration::Instance(fe::AI_CORE_NAME).ops_store_info_vector_ = (store_info);
    OpsKernelManager::Instance(AI_CORE_NAME).Finalize();

    std::map<std::string, std::string> options;
    fe_ops_kernel_info_store_ptr->Initialize(options);
  }

  void TearDown()
  {
    fe_ops_kernel_info_store_ptr->Finalize();
  }

  static ComputeGraphPtr CreateCubeTransGraph1() {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test1");
    OpDescPtr conv2d = std::make_shared<OpDesc>("cube", "Conv2D");
    OpDescPtr transdata = std::make_shared<OpDesc>("transdata", "TransData");
    OpDescPtr cast = std::make_shared<OpDesc>("cast", "Cast");
    OpDescPtr relu = std::make_shared<OpDesc>("relu", "Relu");
    OpDescPtr out = std::make_shared<OpDesc>("other", "Other");

    //add descriptor
    GeShape shape_a({1, 17, 17, 16});
    GeShape shape_b({1, 2, 17, 17, 8});
    Format format = static_cast<Format>(ge::GetFormatFromC0(static_cast<int32_t>(FORMAT_NC1HWC0), 4));
    GeTensorDesc tensor_desc(shape_b, format, DT_FLOAT);
    tensor_desc.SetOriginShape(shape_a);
    tensor_desc.SetOriginFormat(FORMAT_NHWC);
    tensor_desc.SetOriginDataType(DT_FLOAT);

    GeShape shape_aa({7, 7, 16, 3});
    GeShape shape_bb({98, 1, 16, 8});
    Format fzformat = static_cast<Format>(ge::GetFormatFromC0(static_cast<int32_t>(FORMAT_FRACTAL_Z), 4));
    GeTensorDesc tensor_desc2(shape_bb, fzformat, DT_FLOAT);
    tensor_desc2.SetOriginShape(shape_aa);
    tensor_desc2.SetOriginFormat(FORMAT_HWCN);
    tensor_desc2.SetOriginDataType(DT_FLOAT);

    GeTensorDesc ori_tensordesc(shape_a, FORMAT_NHWC, DT_FLOAT);
    ori_tensordesc.SetOriginShape(shape_a);
    ori_tensordesc.SetOriginFormat(FORMAT_NHWC);
    ori_tensordesc.SetOriginDataType(DT_FLOAT);
    GeTensorDesc ori_tensordesc2(shape_a, FORMAT_NHWC, DT_FLOAT16);
    ori_tensordesc2.SetOriginShape(shape_a);
    ori_tensordesc2.SetOriginFormat(FORMAT_NHWC);
    ori_tensordesc2.SetOriginDataType(DT_FLOAT);

    conv2d->AddInputDesc(tensor_desc);
    conv2d->AddInputDesc(tensor_desc2);
    conv2d->AddOutputDesc(tensor_desc);
    transdata->AddInputDesc(tensor_desc);
    transdata->AddOutputDesc(ori_tensordesc);
    cast->AddInputDesc(ori_tensordesc);
    cast->AddOutputDesc(ori_tensordesc2);
    relu->AddInputDesc(ori_tensordesc2);
    relu->AddOutputDesc(ori_tensordesc2);
    out->AddInputDesc(ori_tensordesc2);
    out->AddOutputDesc(ori_tensordesc2);
    NodePtr conv2d_node = graph->AddNode(conv2d);
    NodePtr transdata_node = graph->AddNode(transdata);
    NodePtr cast_node = graph->AddNode(cast);
    NodePtr relu_node = graph->AddNode(relu);
    NodePtr out_node = graph->AddNode(out);
    GraphUtils::AddEdge(conv2d_node->GetOutDataAnchor(0), transdata_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(transdata_node->GetOutDataAnchor(0), cast_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(cast_node->GetOutDataAnchor(0), relu_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(relu_node->GetOutDataAnchor(0), out_node->GetInDataAnchor(0));
    return graph;
  }
  static ComputeGraphPtr CreateCubeTransGraph2() {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test1");
    OpDescPtr conv2d = std::make_shared<OpDesc>("cube", "Conv2D");
    OpDescPtr transdata = std::make_shared<OpDesc>("transdata", "TransData");
    OpDescPtr cast = std::make_shared<OpDesc>("cast", "Cast");
    OpDescPtr prelu = std::make_shared<OpDesc>("prelu", "PRelu");
    OpDescPtr relu = std::make_shared<OpDesc>("relu", "Relu");
    OpDescPtr const1 = std::make_shared<OpDesc>("const1", "Const");
    OpDescPtr out = std::make_shared<OpDesc>("other", "Other");

    //add descriptor
    GeShape shape_a({1, 17, 17, 16});
    GeShape shape_b({1, 2, 17, 17, 8});
    Format format = static_cast<Format>(ge::GetFormatFromC0(static_cast<int32_t>(FORMAT_NC1HWC0), 4));
    GeTensorDesc tensor_desc(shape_b, format, DT_FLOAT);
    tensor_desc.SetOriginShape(shape_a);
    tensor_desc.SetOriginFormat(FORMAT_NHWC);
    tensor_desc.SetOriginDataType(DT_FLOAT);

    GeShape shape_aa({7, 7, 16, 3});
    GeShape shape_bb({98, 1, 16, 8});
    Format fzformat = static_cast<Format>(ge::GetFormatFromC0(static_cast<int32_t>(FORMAT_FRACTAL_Z), 4));
    GeTensorDesc tensor_desc2(shape_bb, fzformat, DT_FLOAT);
    tensor_desc2.SetOriginShape(shape_aa);
    tensor_desc2.SetOriginFormat(FORMAT_HWCN);
    tensor_desc2.SetOriginDataType(DT_FLOAT);

    GeTensorDesc ori_tensordesc(shape_a, FORMAT_NHWC, DT_FLOAT);
    ori_tensordesc.SetOriginShape(shape_a);
    ori_tensordesc.SetOriginFormat(FORMAT_NHWC);
    ori_tensordesc.SetOriginDataType(DT_FLOAT);
    GeTensorDesc ori_tensordesc2(shape_a, FORMAT_NHWC, DT_FLOAT16);
    ori_tensordesc2.SetOriginShape(shape_a);
    ori_tensordesc2.SetOriginFormat(FORMAT_NHWC);
    ori_tensordesc2.SetOriginDataType(DT_FLOAT);
    GeShape shape_c({16});
    GeTensorDesc ori_tensordesc3(shape_c, FORMAT_NHWC, DT_FLOAT16);
    ori_tensordesc3.SetOriginShape(shape_c);
    ori_tensordesc3.SetOriginFormat(FORMAT_NHWC);
    ori_tensordesc3.SetOriginDataType(DT_FLOAT);

    conv2d->AddInputDesc(tensor_desc);
    conv2d->AddInputDesc(tensor_desc2);
    conv2d->AddOutputDesc(tensor_desc);
    transdata->AddInputDesc(tensor_desc);
    transdata->AddOutputDesc(ori_tensordesc);
    cast->AddInputDesc(ori_tensordesc);
    cast->AddOutputDesc(ori_tensordesc2);
    const1->AddOutputDesc(ori_tensordesc3);
    prelu->AddInputDesc(ori_tensordesc2);
    prelu->AddInputDesc(ori_tensordesc3);
    prelu->AddOutputDesc(ori_tensordesc2);
    relu->AddInputDesc(ori_tensordesc2);
    relu->AddOutputDesc(ori_tensordesc2);
    out->AddInputDesc(ori_tensordesc2);
    out->AddOutputDesc(ori_tensordesc2);
    NodePtr conv2d_node = graph->AddNode(conv2d);
    NodePtr transdata_node = graph->AddNode(transdata);
    NodePtr cast_node = graph->AddNode(cast);
    NodePtr prelu_node = graph->AddNode(prelu);
    NodePtr const1_node = graph->AddNode(const1);
    NodePtr relu_node = graph->AddNode(relu);
    NodePtr out_node = graph->AddNode(out);
    GraphUtils::AddEdge(conv2d_node->GetOutDataAnchor(0), transdata_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(transdata_node->GetOutDataAnchor(0), cast_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(cast_node->GetOutDataAnchor(0), prelu_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(const1_node->GetOutDataAnchor(0), prelu_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(prelu_node->GetOutDataAnchor(0), relu_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(relu_node->GetOutDataAnchor(0), out_node->GetInDataAnchor(0));
    return graph;
  }
  static ComputeGraphPtr CreateCubeTransGraph3() {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test1");
    OpDescPtr conv2d = std::make_shared<OpDesc>("cube", "Conv2D");
    OpDescPtr transdata = std::make_shared<OpDesc>("transdata", "TransData");
    OpDescPtr relu = std::make_shared<OpDesc>("relu", "Relu");
    OpDescPtr out = std::make_shared<OpDesc>("other", "Other");

    //add descriptor
    GeShape shape_a({1, 17, 17, 16});
    GeShape shape_b({1, 2, 17, 17, 8});
    Format format = static_cast<Format>(ge::GetFormatFromC0(static_cast<int32_t>(FORMAT_NC1HWC0), 4));
    GeTensorDesc tensor_desc(shape_b, format, DT_FLOAT);
    tensor_desc.SetOriginShape(shape_a);
    tensor_desc.SetOriginFormat(FORMAT_NHWC);
    tensor_desc.SetOriginDataType(DT_FLOAT);

    GeShape shape_aa({7, 7, 16, 3});
    GeShape shape_bb({98, 1, 16, 8});
    Format fzformat = static_cast<Format>(ge::GetFormatFromC0(static_cast<int32_t>(FORMAT_FRACTAL_Z), 4));
    GeTensorDesc tensor_desc2(shape_bb, fzformat, DT_FLOAT);
    tensor_desc2.SetOriginShape(shape_aa);
    tensor_desc2.SetOriginFormat(FORMAT_HWCN);
    tensor_desc2.SetOriginDataType(DT_FLOAT);

    GeTensorDesc ori_tensordesc(shape_a, FORMAT_NHWC, DT_FLOAT);
    ori_tensordesc.SetOriginShape(shape_a);
    ori_tensordesc.SetOriginFormat(FORMAT_NHWC);
    ori_tensordesc.SetOriginDataType(DT_FLOAT);

    conv2d->AddInputDesc(tensor_desc);
    conv2d->AddInputDesc(tensor_desc2);
    conv2d->AddOutputDesc(tensor_desc);
    transdata->AddInputDesc(tensor_desc);
    transdata->AddOutputDesc(ori_tensordesc);
    relu->AddInputDesc(ori_tensordesc);
    relu->AddOutputDesc(ori_tensordesc);
    out->AddInputDesc(ori_tensordesc);
    out->AddOutputDesc(ori_tensordesc);
    NodePtr conv2d_node = graph->AddNode(conv2d);
    NodePtr transdata_node = graph->AddNode(transdata);
    NodePtr relu_node = graph->AddNode(relu);
    NodePtr out_node = graph->AddNode(out);
    GraphUtils::AddEdge(conv2d_node->GetOutDataAnchor(0), transdata_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(transdata_node->GetOutDataAnchor(0), relu_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(relu_node->GetOutDataAnchor(0), out_node->GetInDataAnchor(0));
    return graph;
  }
  static void DumpGraph(const ge::ComputeGraphPtr graph, string graph_name) {
    printf("start to dump graph %s...\n", graph_name.c_str());
    for (ge::NodePtr node : graph->GetAllNodes()) {
      printf("node name = %s.\n", node->GetName().c_str());
      for (ge::OutDataAnchorPtr anchor : node->GetAllOutDataAnchors()) {
        for (ge::InDataAnchorPtr peer_in_anchor : anchor->GetPeerInDataAnchors()) {
          printf("    node name = %s[%d], out data node name = %s[%d].\n",
                 node->GetName().c_str(),
                 anchor->GetIdx(),
                 peer_in_anchor->GetOwnerNode()->GetName().c_str(),
                 peer_in_anchor->GetIdx());
        }
      }
      if (node->GetOutControlAnchor() != nullptr) {
        for (ge::InControlAnchorPtr peer_in_anchor : node->GetOutControlAnchor()->GetPeerInControlAnchors()) {
          printf("    node name = %s, out control node name = %s.\n", node->GetName().c_str(),
                 peer_in_anchor->GetOwnerNode()->GetName().c_str());
        }
      }
    }
    return;
  }
};

TEST_F(cube_trans_fixpipe_unittest, cube_trans_cast_01)
{
  ComputeGraphPtr graph = CreateCubeTransGraph1();
  CubeTransFixpipeFusionPass pass;
  DumpGraph(graph, "test1");
  fe::Status status = pass.Run(*graph, fe_ops_kernel_info_store_ptr);
  EXPECT_EQ(fe::SUCCESS, status);
  DumpGraph(graph, "test1");
  ge::NodePtr cast_node = graph->FindNode("cast");
  auto cast_in = cast_node->GetOpDesc()->MutableInputDesc(0);
  auto cast_out = cast_node->GetOpDesc()->MutableOutputDesc(0);
  EXPECT_EQ(ge::GetPrimaryFormat(cast_in->GetFormat()), FORMAT_NC1HWC0);
  vector<int64_t> result_dim1 = {1, 2, 17, 17, 8};
  EXPECT_EQ(cast_in->GetShape().GetDims(), result_dim1);
  EXPECT_EQ(ge::GetPrimaryFormat(cast_out->GetFormat()), FORMAT_NC1HWC0);
  vector<int64_t> result_dim2 = {1, 1, 17, 17, 16};
  EXPECT_EQ(cast_out->GetShape().GetDims(), result_dim2);
  ge::NodePtr relu_node = graph->FindNode("relu");
  auto relu_in = relu_node->GetOpDesc()->MutableInputDesc(0);
  auto relu_out = relu_node->GetOpDesc()->MutableOutputDesc(0);
  EXPECT_EQ(ge::GetPrimaryFormat(relu_in->GetFormat()), FORMAT_NC1HWC0);
  EXPECT_EQ(relu_in->GetShape().GetDims(), result_dim2);
  EXPECT_EQ(ge::GetPrimaryFormat(relu_out->GetFormat()), FORMAT_NC1HWC0);
  EXPECT_EQ(relu_out->GetShape().GetDims(), result_dim2);
  ge::NodePtr transdata_node = relu_node->GetOutDataNodes().at(0);
  EXPECT_EQ(transdata_node->GetType(), TRANSDATA);
  auto transdata_in = transdata_node->GetOpDesc()->MutableInputDesc(0);
  auto transdata_out = transdata_node->GetOpDesc()->MutableOutputDesc(0);
  EXPECT_EQ(ge::GetPrimaryFormat(transdata_in->GetFormat()), FORMAT_NC1HWC0);
  EXPECT_EQ(transdata_in->GetShape().GetDims(), result_dim2);
  EXPECT_EQ(ge::GetPrimaryFormat(transdata_in->GetDataType()), DT_FLOAT16);
  EXPECT_EQ(ge::GetPrimaryFormat(transdata_out->GetFormat()), FORMAT_NHWC);
  vector<int64_t> result_dim3 = {1, 17, 17, 16};
  EXPECT_EQ(transdata_out->GetShape().GetDims(), result_dim3);
  EXPECT_EQ(ge::GetPrimaryFormat(transdata_out->GetDataType()), DT_FLOAT16);
}
TEST_F(cube_trans_fixpipe_unittest, cube_trans_prelu_02)
{
  ComputeGraphPtr graph = CreateCubeTransGraph2();
  CubeTransFixpipeFusionPass pass;
  DumpGraph(graph, "test1");
  fe::Status status = pass.Run(*graph, fe_ops_kernel_info_store_ptr);
  EXPECT_EQ(fe::SUCCESS, status);
  DumpGraph(graph, "test1");
  ge::NodePtr prelunode = graph->FindNode("prelu");
  auto node1_in1 = prelunode->GetOpDesc()->MutableInputDesc(0);
  auto node1_in2 = prelunode->GetOpDesc()->MutableInputDesc(1);
  auto node1_out = prelunode->GetOpDesc()->MutableOutputDesc(0);
  EXPECT_EQ(ge::GetPrimaryFormat(node1_in1->GetFormat()), FORMAT_NC1HWC0);
  vector<int64_t> result_dim1 = {1, 1, 17, 17, 16};
  EXPECT_EQ(node1_in1->GetShape().GetDims(), result_dim1);
  EXPECT_EQ(ge::GetPrimaryFormat(node1_out->GetFormat()), FORMAT_NC1HWC0);
  EXPECT_EQ(node1_out->GetShape().GetDims(), result_dim1);
  EXPECT_EQ(ge::GetPrimaryFormat(node1_in2->GetFormat()), FORMAT_NC1HWC0);
  vector<int64_t> result_dim2 = {1, 1, 1, 1, 16};
  EXPECT_EQ(node1_in2->GetShape().GetDims(), result_dim2);
  
  ge::NodePtr transdata_node = prelunode->GetOutDataNodes().at(0);
  EXPECT_EQ(transdata_node->GetType(), TRANSDATA);
  auto transdata_in = transdata_node->GetOpDesc()->MutableInputDesc(0);
  auto transdata_out = transdata_node->GetOpDesc()->MutableOutputDesc(0);
  EXPECT_EQ(ge::GetPrimaryFormat(transdata_in->GetFormat()), FORMAT_NC1HWC0);
  EXPECT_EQ(transdata_in->GetShape().GetDims(), result_dim1);
  EXPECT_EQ(ge::GetPrimaryFormat(transdata_in->GetDataType()), DT_FLOAT16);
  EXPECT_EQ(ge::GetPrimaryFormat(transdata_out->GetFormat()), FORMAT_NHWC);
  vector<int64_t> result_dim3 = {1, 17, 17, 16};
  EXPECT_EQ(transdata_out->GetShape().GetDims(), result_dim3);
  EXPECT_EQ(ge::GetPrimaryFormat(transdata_out->GetDataType()), DT_FLOAT16);
  
  ge::NodePtr relu_node = graph->FindNode("relu");
  auto relu_in = relu_node->GetOpDesc()->MutableInputDesc(0);
  auto relu_out = relu_node->GetOpDesc()->MutableOutputDesc(0);
  EXPECT_EQ(ge::GetPrimaryFormat(relu_in->GetFormat()), FORMAT_NHWC);
  EXPECT_EQ(relu_in->GetShape().GetDims(), result_dim3);
  EXPECT_EQ(ge::GetPrimaryFormat(relu_out->GetFormat()), FORMAT_NHWC);
  EXPECT_EQ(relu_out->GetShape().GetDims(), result_dim3);
  
  vector<int64_t> squeeze_in_shape = {16};
  vector<int64_t> squeeze_out_shape = {1, 1, 1, 16};
  ge::NodePtr transdata1_node = prelunode->GetInDataNodes().at(1);
  EXPECT_EQ(transdata1_node->GetType(), TRANSDATA);
  auto transdata1_in = transdata1_node->GetOpDesc()->MutableInputDesc(0);
  auto transdata1_out = transdata1_node->GetOpDesc()->MutableOutputDesc(0);
  EXPECT_EQ(ge::GetPrimaryFormat(transdata1_in->GetFormat()), FORMAT_NHWC);
  EXPECT_EQ(transdata1_in->GetShape().GetDims(), squeeze_out_shape);
  EXPECT_EQ(ge::GetPrimaryFormat(transdata1_in->GetDataType()), DT_FLOAT16);
  EXPECT_EQ(ge::GetPrimaryFormat(transdata1_out->GetFormat()), FORMAT_NC1HWC0);
  EXPECT_EQ(transdata1_out->GetShape().GetDims(), result_dim2);
  EXPECT_EQ(ge::GetPrimaryFormat(transdata1_out->GetDataType()), DT_FLOAT16);
  
  ge::NodePtr squeeze_node = transdata1_node->GetInDataNodes().at(0);
  EXPECT_EQ(squeeze_node->GetType(), UNSQUEEZE_V2);
  auto squeeze_in = squeeze_node->GetOpDesc()->MutableInputDesc(0);
  auto squeeze_out = squeeze_node->GetOpDesc()->MutableOutputDesc(0);
  EXPECT_EQ(ge::GetPrimaryFormat(squeeze_in->GetFormat()), FORMAT_NHWC);
  EXPECT_EQ(squeeze_in->GetShape().GetDims(), squeeze_in_shape);
  EXPECT_EQ(ge::GetPrimaryFormat(squeeze_in->GetDataType()), DT_FLOAT16);
  EXPECT_EQ(ge::GetPrimaryFormat(squeeze_out->GetFormat()), FORMAT_NHWC);
  EXPECT_EQ(squeeze_out->GetShape().GetDims(), squeeze_out_shape);
  EXPECT_EQ(ge::GetPrimaryFormat(squeeze_out->GetDataType()), DT_FLOAT16);
}
TEST_F(cube_trans_fixpipe_unittest, cube_trans_relu_03)
{
  ComputeGraphPtr graph = CreateCubeTransGraph3();
  CubeTransFixpipeFusionPass pass;
  DumpGraph(graph, "test1");
  fe::Status status = pass.Run(*graph, fe_ops_kernel_info_store_ptr);
  EXPECT_EQ(fe::SUCCESS, status);
  DumpGraph(graph, "test1");
  
  vector<int64_t> result_dim1 = {1, 2, 17, 17, 8};
  vector<int64_t> result_dim2 = {1, 17, 17, 16};
  ge::NodePtr relu_node = graph->FindNode("relu");
  auto relu_in = relu_node->GetOpDesc()->MutableInputDesc(0);
  auto relu_out = relu_node->GetOpDesc()->MutableOutputDesc(0);
  EXPECT_EQ(ge::GetPrimaryFormat(relu_in->GetFormat()), FORMAT_NC1HWC0);
  EXPECT_EQ(relu_in->GetShape().GetDims(), result_dim1);
  EXPECT_EQ(ge::GetPrimaryFormat(relu_out->GetFormat()), FORMAT_NC1HWC0);
  EXPECT_EQ(relu_out->GetShape().GetDims(), result_dim1);
  
  ge::NodePtr transdata1_node = relu_node->GetOutDataNodes().at(0);
  EXPECT_EQ(transdata1_node->GetType(), TRANSDATA);
  auto transdata1_in = transdata1_node->GetOpDesc()->MutableInputDesc(0);
  auto transdata1_out = transdata1_node->GetOpDesc()->MutableOutputDesc(0);
  EXPECT_EQ(ge::GetPrimaryFormat(transdata1_in->GetFormat()), FORMAT_NC1HWC0);
  EXPECT_EQ(transdata1_in->GetShape().GetDims(), result_dim1);
  EXPECT_EQ(ge::GetPrimaryFormat(transdata1_in->GetDataType()), DT_FLOAT);
  EXPECT_EQ(ge::GetPrimaryFormat(transdata1_out->GetFormat()), FORMAT_NHWC);
  EXPECT_EQ(transdata1_out->GetShape().GetDims(), result_dim2);
  EXPECT_EQ(ge::GetPrimaryFormat(transdata1_out->GetDataType()), DT_FLOAT);
}
}  // namespace fe
