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
#define protected public
#define private public
#include "common/util/op_info_util.h"
#include "common/platform_utils.h"
#include "common/configuration.h"
#include "common/platform_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/bias_optimize_quant_rollback/avgpool_quant_process_fusion_pass.h"
#include "pass_manager.h"
#include "common/configuration.h"
#include "common/fe_log.h"
#undef protected
#undef private
#include "ops_kernel_info_store_stub.h"

using namespace std;
using namespace ge;
using namespace fe;

namespace fe {
const std::string DATA_TYPE = "Data";
class UTEST_avgpool_bias_optimize_quant_rollback : public testing::Test {
protected:
  void SetUp()
  {
    ops_kernel_info_store_ = std::make_shared<OpsKernelInfoStoreStub>();
  }
  void TearDown() {}
  std::shared_ptr<ge::OpsKernelInfoStore> ops_kernel_info_store_;

  void InitDequantOp(NodePtr node)
  {
    //初始化Scale算子OpDef
    uint64_t sample_deq_scale[1] = {0x00000000392BCD31};
    vector<GeTensorPtr> scale_weights = OpDescUtils::MutableWeights(node);

    vector<int64_t> dim{1};
    GeShape shape(dim);
    GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);
    TensorUtils::SetDataOffset(out_desc, 0);

    GeTensorPtr scale_weight = std::make_shared<ge::GeTensor>(out_desc, (uint8_t *)sample_deq_scale, 1 * sizeof(uint64_t));

    scale_weights.push_back(scale_weight);
    OpDescUtils::SetWeights(node, scale_weights);

  }

  static void DumpGraph(const ge::ComputeGraphPtr graph, string graph_name)
  {
    printf("start to dump graph %s...\n", graph_name.c_str());
    for(ge::NodePtr node : graph->GetAllNodes()) {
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

TEST_F(UTEST_avgpool_bias_optimize_quant_rollback, bias_optimize_success){
  //(void)setenv("DUMP_GE_GRAPH", "2", 2);
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");

  //创建待融合网络
  OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
  OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
  OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "AvgPool");
  OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
  OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

  //add descriptor
  vector<int64_t> dim{1, 16, 3, 3};
  GeShape shape(dim);
  GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

  op_desc_0->AddOutputDesc(out_desc);
  op_desc_a->AddInputDesc(out_desc);
  op_desc_a->AddOutputDesc(out_desc);
  op_desc_b->AddInputDesc(out_desc);
  op_desc_b->AddOutputDesc(out_desc);
  op_desc_c->AddInputDesc(out_desc);
  op_desc_c->AddOutputDesc(out_desc);
  op_desc_d->AddInputDesc(out_desc);

  //添加Node
  NodePtr node_0 = graph->AddNode(op_desc_0);
  NodePtr node_a = graph->AddNode(op_desc_a);
  NodePtr node_b = graph->AddNode(op_desc_b);
  NodePtr node_c = graph->AddNode(op_desc_c);
  NodePtr node_d = graph->AddNode(op_desc_d);

  // init avgpool node
  (void)ge::AttrUtils::SetStr(op_desc_b, "padding", "SAME");
  (void)ge::AttrUtils::SetStr(op_desc_b, "data_format", "NHWC");
  vector<int64_t> ksize = {1,3,3,1};
  vector<int64_t> strides = {1,1,1,1};
  (void)ge::AttrUtils::SetListInt(op_desc_b, "strides", strides);
  (void)ge::AttrUtils::SetListInt(op_desc_b, "ksize", ksize);

  InitDequantOp(node_c);
  //构建边
  GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

  DumpGraph(graph, "before_quant_rollback");

  //执行融合
  AvgPoolQuantProcessFusionPass pass1;
  vector<GraphPass*> passes = {&pass1};
  Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
  EXPECT_EQ(fe::SUCCESS, status);
  (void)graph->TopologicalSorting();
  DumpGraph(graph, "after_quant_rollback");

  int32_t op_num = graph->GetDirectNode().size();
  EXPECT_EQ(op_num, 6);

  bool dequant_no_requant = false;
  (void)ge::AttrUtils::GetBool(op_desc_c, ATTR_DEQUANT_NO_REQUANT, dequant_no_requant);
  EXPECT_EQ(dequant_no_requant, true);
}
TEST_F(UTEST_avgpool_bias_optimize_quant_rollback, quant_rollback_pattern_success){
  //(void)setenv("DUMP_GE_GRAPH", "2", 2);
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");

  //创建待融合网络
  OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
  OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
  OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "AvgPool");
  OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
  OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

  //add descriptor
  vector<int64_t> dim{1, 16, 1, 1};
  GeShape shape(dim);
  GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

  op_desc_0->AddOutputDesc(out_desc);
  op_desc_a->AddInputDesc(out_desc);
  op_desc_a->AddOutputDesc(out_desc);
  op_desc_b->AddInputDesc(out_desc);
  op_desc_b->AddOutputDesc(out_desc);
  op_desc_c->AddInputDesc(out_desc);
  op_desc_c->AddOutputDesc(out_desc);
  op_desc_d->AddInputDesc(out_desc);

  //添加Node
  NodePtr node_0 = graph->AddNode(op_desc_0);
  NodePtr node_a = graph->AddNode(op_desc_a);
  NodePtr node_b = graph->AddNode(op_desc_b);
  NodePtr node_c = graph->AddNode(op_desc_c);
  NodePtr node_d = graph->AddNode(op_desc_d);

  // init avgpool node
  (void)ge::AttrUtils::SetStr(op_desc_b, "padding", "SAME");
  (void)ge::AttrUtils::SetStr(op_desc_b, "data_format", "NHWC");
  vector<int64_t> ksize = {1,3,3,1};
  vector<int64_t> strides = {1,1,1,1};
  (void)ge::AttrUtils::SetListInt(op_desc_b, "strides", strides);
  (void)ge::AttrUtils::SetListInt(op_desc_b, "ksize", ksize);

  //构建边
  GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));
  InitDequantOp(node_c);
  DumpGraph(graph, "before_quant_rollback");

  //执行融合
  AvgPoolQuantProcessFusionPass pass1;
  vector<GraphPass*> passes = {&pass1};
  Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
  EXPECT_EQ(fe::SUCCESS, status);
  (void)graph->TopologicalSorting();
  DumpGraph(graph, "after_quant_rollback");

  int32_t op_num = graph->GetDirectNode().size();
  EXPECT_EQ(op_num, 3);
}
TEST_F(UTEST_avgpool_bias_optimize_quant_rollback, quant_rollback_pattern_success_a){
  //(void)setenv("DUMP_GE_GRAPH", "2", 2);
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");

  //创建待融合网络
  OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
  OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
  OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "AvgPool");
  OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
  OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

  //add descriptor
  vector<int64_t> dim{3, 16, 3, 3};
  GeShape shape(dim);
  GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

  op_desc_0->AddOutputDesc(out_desc);
  op_desc_a->AddInputDesc(out_desc);
  op_desc_a->AddOutputDesc(out_desc);
  op_desc_b->AddInputDesc(out_desc);
  op_desc_b->AddOutputDesc(out_desc);
  op_desc_c->AddInputDesc(out_desc);
  op_desc_c->AddOutputDesc(out_desc);
  op_desc_d->AddInputDesc(out_desc);

  //添加Node
  NodePtr node_0 = graph->AddNode(op_desc_0);
  NodePtr node_a = graph->AddNode(op_desc_a);
  NodePtr node_b = graph->AddNode(op_desc_b);
  NodePtr node_c = graph->AddNode(op_desc_c);
  NodePtr node_d = graph->AddNode(op_desc_d);

  // init avgpool node
  (void)ge::AttrUtils::SetStr(op_desc_b, "padding", "SAME");
  (void)ge::AttrUtils::SetStr(op_desc_b, "data_format", "NHWC");
  vector<int64_t> ksize = {1,3,3,1};
  vector<int64_t> strides = {1,64,64,1};
  (void)ge::AttrUtils::SetListInt(op_desc_b, "strides", strides);
  (void)ge::AttrUtils::SetListInt(op_desc_b, "ksize", ksize);

  //构建边
  GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));
  InitDequantOp(node_c);
  DumpGraph(graph, "before_quant_rollback");

  //执行融合
  AvgPoolQuantProcessFusionPass pass1;
  vector<GraphPass*> passes = {&pass1};
  Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
  EXPECT_EQ(fe::SUCCESS, status);
  (void)graph->TopologicalSorting();
  DumpGraph(graph, "after_quant_rollback");

  int32_t op_num = graph->GetDirectNode().size();
  EXPECT_EQ(op_num, 3);
}

TEST_F(UTEST_avgpool_bias_optimize_quant_rollback, quant_rollback_pattern_success1){
  //(void)setenv("DUMP_GE_GRAPH", "2", 2);
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");

  //创建待融合网络
  OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
  OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
  OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "AvgPool");
  OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
  OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");
  OpDescPtr op_desc_e = std::make_shared<OpDesc>("E", "Conv2D");

  //add descriptor
  vector<int64_t> dim{1, 16, 1, 1};
  GeShape shape(dim);
  GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

  op_desc_0->AddOutputDesc(out_desc);
  op_desc_a->AddInputDesc(out_desc);
  op_desc_a->AddOutputDesc(out_desc);
  op_desc_b->AddInputDesc(out_desc);
  op_desc_b->AddOutputDesc(out_desc);
  op_desc_c->AddInputDesc(out_desc);
  op_desc_c->AddOutputDesc(out_desc);
  op_desc_d->AddInputDesc(out_desc);
  op_desc_e->AddInputDesc(out_desc);

  //添加Node
  NodePtr node_0 = graph->AddNode(op_desc_0);
  NodePtr node_a = graph->AddNode(op_desc_a);
  NodePtr node_b = graph->AddNode(op_desc_b);
  NodePtr node_c = graph->AddNode(op_desc_c);
  NodePtr node_d = graph->AddNode(op_desc_d);
  NodePtr node_e = graph->AddNode(op_desc_e);

  // init avgpool node
  (void)ge::AttrUtils::SetStr(op_desc_b, "padding", "SAME");
  (void)ge::AttrUtils::SetStr(op_desc_b, "data_format", "NHWC");
  vector<int64_t> ksize = {1,3,3,1};
  vector<int64_t> strides = {1,1,1,1};
  (void)ge::AttrUtils::SetListInt(op_desc_b, "strides", strides);
  (void)ge::AttrUtils::SetListInt(op_desc_b, "ksize", ksize);

  //构建边
  GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_e->GetInDataAnchor(0));
  InitDequantOp(node_c);
  DumpGraph(graph, "before_quant_rollback");

  //执行融合
  AvgPoolQuantProcessFusionPass pass1;
  vector<GraphPass*> passes = {&pass1};
  Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
  EXPECT_EQ(fe::SUCCESS, status);
  (void)graph->TopologicalSorting();
  DumpGraph(graph, "after_quant_rollback");

  int32_t op_num = graph->GetDirectNode().size();
  EXPECT_EQ(op_num, 5);
}
TEST_F(UTEST_avgpool_bias_optimize_quant_rollback, quant_rollback_pattern_success_with_unknown_shape){
  //(void)setenv("DUMP_GE_GRAPH", "2", 2);
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");

  //创建待融合网络
  OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data", DATA_TYPE);
  OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
  OpDescPtr op_desc_b = std::make_shared<OpDesc>("B", "AvgPool");
  OpDescPtr op_desc_c = std::make_shared<OpDesc>("C", "AscendDequant");
  OpDescPtr op_desc_d = std::make_shared<OpDesc>("D", "Relu");

  //add descriptor
  vector<int64_t> dim{-1, 16, 3, 3};
  GeShape shape(dim);
  GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

  op_desc_0->AddOutputDesc(out_desc);
  op_desc_a->AddInputDesc(out_desc);
  op_desc_a->AddOutputDesc(out_desc);
  op_desc_b->AddInputDesc(out_desc);
  op_desc_b->AddOutputDesc(out_desc);
  op_desc_c->AddInputDesc(out_desc);
  op_desc_c->AddOutputDesc(out_desc);
  op_desc_d->AddInputDesc(out_desc);

  //添加Node
  NodePtr node_0 = graph->AddNode(op_desc_0);
  NodePtr node_a = graph->AddNode(op_desc_a);
  NodePtr node_b = graph->AddNode(op_desc_b);
  NodePtr node_c = graph->AddNode(op_desc_c);
  NodePtr node_d = graph->AddNode(op_desc_d);

  // init avgpool node
  (void)ge::AttrUtils::SetStr(op_desc_b, "padding", "SAME");
  (void)ge::AttrUtils::SetStr(op_desc_b, "data_format", "NHWC");
  vector<int64_t> ksize = {1,3,3,1};
  vector<int64_t> strides = {1,64,64,1};
  (void)ge::AttrUtils::SetListInt(op_desc_b, "strides", strides);
  (void)ge::AttrUtils::SetListInt(op_desc_b, "ksize", ksize);

  //构建边
  GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_a->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_a->GetOutDataAnchor(0), node_b->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_b->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));
  InitDequantOp(node_c);
  DumpGraph(graph, "before_quant_rollback");

  //执行融合
  AvgPoolQuantProcessFusionPass pass1;
  vector<GraphPass*> passes = {&pass1};
  Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
  EXPECT_EQ(fe::SUCCESS, status);
  (void)graph->TopologicalSorting();
  DumpGraph(graph, "after_quant_rollback");

  int32_t op_num = graph->GetDirectNode().size();
  EXPECT_EQ(op_num, 3);
}

TEST_F(UTEST_avgpool_bias_optimize_quant_rollback, set_quant_process_mode_from_strides_ksize_data_format_test) {
  QuantProcessMode quant_process_mode = QuantProcessMode::QUANT_ROLLBACK;
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  OpDescPtr op_desc_a = std::make_shared<OpDesc>("A", "AscendQuant");
  vector<int64_t> dim{-1, 16, 3, 3};
  GeShape shape(dim);
  GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);
  op_desc_a->AddInputDesc(out_desc);
  op_desc_a->AddOutputDesc(out_desc);
  NodePtr cube_node = graph->AddNode(op_desc_a);
  ge::AttrUtils::SetListInt(op_desc_a, "strides", {64, 64,64});
  ge::AttrUtils::SetListInt(op_desc_a, "ksize", {64, 64,64});
  ge::AttrUtils::SetStr(op_desc_a, "data_format", "NHWC");
  AvgPoolQuantProcessFusionPass pass1;
  bool ret = pass1.SetQuantProcessModeFromStridesKsizeDataformat(quant_process_mode, cube_node);
  EXPECT_EQ(ret, true);
}

TEST_F(UTEST_avgpool_bias_optimize_quant_rollback, is_global_pooling) {
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");

  OpDescPtr op_desc_c = std::make_shared<OpDesc>("avgpoolv2", "AvgPoolV2");

  vector<int64_t> dim{3, 2, 2, 3};
  GeShape shape(dim);
  GeTensorDesc out_desc(shape, ge::FORMAT_NHWC);

  op_desc_c->AddInputDesc(out_desc);
  op_desc_c->AddOutputDesc(out_desc);
  // get stride
  vector<int64_t> strides{1, 2, 2, 1};
  (void)ge::AttrUtils::SetListInt(op_desc_c, "strides", strides);
  // get ksize
  vector<int64_t> ksize{1, 2, 2, 1};
  (void)ge::AttrUtils::SetListInt(op_desc_c, "ksize", ksize);
  vector<int64_t> pads{1, 1, 1, 1};
  (void)ge::AttrUtils::SetListInt(op_desc_c, "pads", pads);
  // get data_format
  string data_format = "NHWC";
  (void)ge::AttrUtils::SetStr(op_desc_c, "data_format", data_format);
  (void)ge::AttrUtils::SetBool(op_desc_c, "global_pooling", true);

  NodePtr node_c = graph->AddNode(op_desc_c);

  AvgPoolQuantProcessFusionPass pass1;
  QuantProcessMode quant_process_mode = QuantProcessMode::QUANT_UNDIFINED;
  Status ret = pass1.SetQuantProcessModeFromStridesKsizeDataformat(quant_process_mode, node_c);
  EXPECT_EQ(true, ret);
  EXPECT_EQ(QuantProcessMode::QUANT_ROLLBACK, quant_process_mode);
}

TEST_F(UTEST_avgpool_bias_optimize_quant_rollback, PADDING_MODE_IS_CALCULATED) {
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");

  OpDescPtr op_desc_c = std::make_shared<OpDesc>("avgpoolv2", "AvgPoolV2");

  vector<int64_t> dim{3, 2, 2, 3};
  GeShape shape(dim);
  GeTensorDesc out_desc(shape, ge::FORMAT_NHWC);

  op_desc_c->AddInputDesc(out_desc);
  op_desc_c->AddOutputDesc(out_desc);
  // get stride
  vector<int64_t> strides{1, 2, 2, 1};
  (void)ge::AttrUtils::SetListInt(op_desc_c, "strides", strides);
  // get ksize
  vector<int64_t> ksize{1, 2, 2, 1};
  (void)ge::AttrUtils::SetListInt(op_desc_c, "ksize", ksize);
  vector<int64_t> pads{0, 0, 0, 0};
  (void)ge::AttrUtils::SetListInt(op_desc_c, "pads", pads);
  // get data_format
  string data_format = "NHWC";
  (void)ge::AttrUtils::SetStr(op_desc_c, "data_format", data_format);
  string padding_mode = "CALCULATED";
  (void)ge::AttrUtils::SetStr(op_desc_c, "padding_mode", padding_mode);

  NodePtr node_c = graph->AddNode(op_desc_c);

  AvgPoolQuantProcessFusionPass pass1;
  QuantProcessMode quant_process_mode = QuantProcessMode::QUANT_UNDIFINED;
  Status ret = pass1.SetQuantProcessModeFromStridesKsizeDataformat(quant_process_mode, node_c);
  EXPECT_EQ(true, ret);
  EXPECT_EQ(QuantProcessMode::QUANT_ROLLBACK, quant_process_mode);
}

TEST_F(UTEST_avgpool_bias_optimize_quant_rollback, PADDING_MODE_IS_SAME) {
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");

  OpDescPtr op_desc_c = std::make_shared<OpDesc>("avgpoolv2", "AvgPoolV2");

  vector<int64_t> dim{3, 2, 2, 3};
  GeShape shape(dim);
  GeTensorDesc out_desc(shape, ge::FORMAT_NHWC);

  op_desc_c->AddInputDesc(out_desc);
  op_desc_c->AddOutputDesc(out_desc);
  // get stride
  vector<int64_t> strides{1, 2, 2, 1};
  (void)ge::AttrUtils::SetListInt(op_desc_c, "strides", strides);
  // get ksize
  vector<int64_t> ksize{1, 2, 2, 1};
  (void)ge::AttrUtils::SetListInt(op_desc_c, "ksize", ksize);
  vector<int64_t> pads{0, 0, 0, 0};
  (void)ge::AttrUtils::SetListInt(op_desc_c, "pads", pads);
  // get data_format
  string data_format = "NHWC";
  (void)ge::AttrUtils::SetStr(op_desc_c, "data_format", data_format);
  string padding_mode = "SAME";
  (void)ge::AttrUtils::SetStr(op_desc_c, "padding_mode", padding_mode);

  NodePtr node_c = graph->AddNode(op_desc_c);

  AvgPoolQuantProcessFusionPass pass1;
  QuantProcessMode quant_process_mode = QuantProcessMode::QUANT_UNDIFINED;
  Status ret = pass1.SetQuantProcessModeFromStridesKsizeDataformat(quant_process_mode, node_c);
  EXPECT_EQ(true, ret);
  EXPECT_EQ(QuantProcessMode::QUANT_ROLLBACK, quant_process_mode);
}

TEST_F(UTEST_avgpool_bias_optimize_quant_rollback, JudgePadAttr) {
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");

  OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data0", "Data");
  OpDescPtr op_desc_q = std::make_shared<OpDesc>("quant", "AscendQaunt");
  OpDescPtr op_desc_c = std::make_shared<OpDesc>("avgpoolv2", "AvgPoolV2");
  OpDescPtr op_desc_d = std::make_shared<OpDesc>("dequant", "AscendDeqaunt");

  vector<int64_t> dim{1, 16};
  GeShape shape(dim);
  GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

  op_desc_0->AddOutputDesc(out_desc);
  op_desc_q->AddInputDesc(out_desc);
  op_desc_q->AddOutputDesc(out_desc);
  op_desc_c->AddInputDesc(out_desc);
  op_desc_c->AddOutputDesc(out_desc);
  op_desc_d->AddInputDesc(out_desc);
  op_desc_d->AddOutputDesc(out_desc);

  NodePtr node_0 = graph->AddNode(op_desc_0);
  NodePtr node_q = graph->AddNode(op_desc_q);
  NodePtr node_c = graph->AddNode(op_desc_c);
  NodePtr node_d = graph->AddNode(op_desc_d);

  GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_q->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_q->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));

  AvgPoolQuantProcessFusionPass pass1;
  ge::NodePtr cube_node =  graph->FindNode("avgpoolv2");
  ge::NodePtr dequant_node =  graph->FindNode("dequant");
  Status ret = pass1.JudgePadAttr(cube_node, dequant_node);
  EXPECT_EQ(fe::SUCCESS, ret);
}
}
