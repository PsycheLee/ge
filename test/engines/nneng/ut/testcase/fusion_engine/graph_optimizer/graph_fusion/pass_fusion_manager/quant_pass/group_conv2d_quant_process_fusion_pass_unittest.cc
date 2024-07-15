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
#include "common/platform_utils.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/bias_optimize_quant_rollback/group_conv2d_quant_process_fusion_pass.h"

#undef protected
#undef private

using namespace std;
using namespace ge;
using namespace fe;

class UTEST_GROUP_CONV2D_QUANT_PROCESS_FUSION : public testing::Test {
 protected:
  void SetUp() {}
  void TearDown(){}
};

/*
 *  data0   data1
 *    |       |
 *   conv2d
 */
TEST_F(UTEST_GROUP_CONV2D_QUANT_PROCESS_FUSION, GET_CO_VALUE_SUCCESS) {
  //(void)setenv("DUMP_GE_GRAPH", "2", 2);
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");

  //创建待融合网络
  OpDescPtr op_desc_0 = std::make_shared<OpDesc>("data0", "Data");
  OpDescPtr op_desc_1 = std::make_shared<OpDesc>("data1", "Data");
  OpDescPtr op_desc_c = std::make_shared<OpDesc>("conv2d", "Conv2D");

  //add descriptor
  vector<int64_t> dim{1, 16, 3, 3};
  GeShape shape(dim);
  GeTensorDesc out_desc(shape, ge::FORMAT_NCHW);

  op_desc_0->AddOutputDesc(out_desc);
  op_desc_1->AddOutputDesc(out_desc);
  op_desc_c->AddInputDesc(out_desc);
  op_desc_c->AddInputDesc(out_desc);

  //添加Node
  NodePtr node_0 = graph->AddNode(op_desc_0);
  NodePtr node_1 = graph->AddNode(op_desc_1);
  NodePtr node_c = graph->AddNode(op_desc_c);

  //构建边
  GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_1->GetOutDataAnchor(0), node_c->GetInDataAnchor(1));

  GroupConv2DQuantProcessFusionPass pass1;
  ge::NodePtr cube_node = graph->FindNode("conv2d");
  int64_t co;
  Status ret = pass1.GetCoValue(cube_node, co);
  EXPECT_EQ(fe::SUCCESS, ret);
}
