/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "faker/node_faker.h"
#include "common/bg_test.h"
#include "common/topo_checker.h"
#include "register/node_converter_registry.h"
#include <gtest/gtest.h>
#include "ge_graph_dsl/graph_dsl.h"
#include "faker/global_data_faker.h"
#include "graph/utils/attr_utils.h"

namespace gert {
using namespace bg;
LowerResult LoweringGatherShapesNode(const ge::NodePtr &node, const LowerInput &lower_input);

class GatherShapesConverterUT : public BgTestAutoCreateFrame {};
TEST_F(GatherShapesConverterUT, ConvertGatherShapesOk) {
  Create3StageFrames();
  DEF_GRAPH(g1) {
                  CHAIN(NODE("data1", "Data")->NODE("GatherShapes", "GatherShapes")->NODE("NetOutput", "NetOutput"));
                };
  auto graph = ge::ToComputeGraph(g1);
auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).Build();
  auto data1 = graph->FindNode("data1");
  ge::AttrUtils::SetInt(data1->GetOpDesc(), "index", 0);
  auto shape_node = graph->FindNode("GatherShapes");
  ge::AttrUtils::SetListListInt(shape_node->GetOpDesc(), "axes", {{0, 1}});
  const auto &input_desc = shape_node->GetOpDesc()->MutableInputDesc(static_cast<uint32_t>(0));
  input_desc->SetShape(ge::GeShape({1,2}));

  auto shape_holder = ValueHolder::CreateFeed(0);
  auto address_holder = DevMemValueHolder::CreateSingleDataOutput("Data", {}, 0);

  LowerInput lower_input{{shape_holder}, {address_holder}, &global_data};

  auto result = LoweringGatherShapesNode(shape_node, lower_input);

  EXPECT_TRUE(result.result.IsSuccess());
  EXPECT_EQ(result.order_holders.size(), 0);

  ASSERT_EQ(result.out_shapes.size(), 1);
  ASSERT_EQ(result.out_addrs.size(), 1);
  EXPECT_EQ(result.out_addrs[0]->GetFastNode()->GetType(), "GatherShapesKernel");
  EXPECT_EQ(result.out_addrs[0]->GetPlacement(), kOnHost);
  EXPECT_EQ(FastNodeTopoChecker(result.out_addrs[0]).StrictConnectFrom(std::vector<FastSrcNode>({shape_holder})), "success");

  EXPECT_EQ(FastNodeTopoChecker(address_holder).StrictConnectTo(0, {}), "success");
}
}  // namespace gert