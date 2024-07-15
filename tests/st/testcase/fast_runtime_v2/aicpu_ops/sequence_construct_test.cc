/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <iostream>
#include "faker/fake_value.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_dump_utils.h"
#include "common/share_graph.h"
#include "lowering/graph_converter.h"
#include "faker/global_data_faker.h"
#include "runtime/model_v2_executor.h"
#include "common/bg_test.h"
#include "runtime/dev.h"
#include "kernel/memory/caching_mem_allocator.h"
#include "stub/gert_runtime_stub.h"
#include "faker/ge_model_builder.h"
#include "lowering/model_converter.h"
#include "mmpa/mmpa_api.h"
#include "securec.h"
#include "graph/operator_reg.h"
#include "graph/utils/op_desc_utils.h"
#include "framework/common/ge_types.h"
#include "runtime/gert_api.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "op_impl/sequence_op_impl.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;
namespace gert {
class SequenceConstructSystemTest : public bg::BgTest {
 protected:
  void SetUp() override {
    bg::BgTest::SetUp();
    rtSetDevice(0);
  }
};

TEST_F(SequenceConstructSystemTest, Success) {
  DEF_GRAPH(g1) {
    CHAIN(NODE("data1", "Data")->NODE("SequenceConstructNode", "SequenceConstruct")->NODE("NetOutput", "NetOutput"));
    CHAIN(NODE("data2", "Data")->EDGE(0, 1)->NODE("SequenceConstructNode", "SequenceConstruct"));
  };
  auto graph = ToComputeGraph(g1);
  auto data1 = graph->FindNode("data1");
  AttrUtils::SetInt(data1->GetOpDesc(), "index", 0);
  SetOpInfo(data1->GetOpDesc(), ge::FORMAT_ND, DT_INT32, {2, 6});

  auto data2 = graph->FindNode("data2");
  AttrUtils::SetInt(data2->GetOpDesc(), "index", 1);
  SetOpInfo(data2->GetOpDesc(), ge::FORMAT_ND, DT_INT32, {2});

  auto net_noutput = graph->FindNode("NetOutput");
  net_noutput->GetOpDesc()->SetSrcName({"SequenceConstructNode"});
  net_noutput->GetOpDesc()->SetSrcIndex({0});

  auto sequenceConstruct = graph->FindNode("SequenceConstructNode");
  sequenceConstruct->GetOpDesc()->AppendIrInput("data1", kIrInputRequired);
  sequenceConstruct->GetOpDesc()->AppendIrInput("data2", kIrInputRequired);
  auto &name_index = sequenceConstruct->GetOpDesc()->MutableAllInputName();
  name_index.clear();
  name_index["data1"] = 0;
  name_index["data2"] = 1;

  graph->TopologicalSorting();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).Build();
  ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
  model_desc_holder.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
  auto graph_convert = GraphConverter().SetModelDescHolder(&model_desc_holder);
  auto exe_graph = graph_convert.ConvertComputeGraphToExecuteGraph(graph, global_data);
  ASSERT_NE(exe_graph, nullptr);
  ge::DumpGraph(exe_graph.get(), "E2ESequenceConstructGraph");

  auto model_executor = ModelV2Executor::Create(exe_graph, root_model);
  ASSERT_NE(model_executor, nullptr);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);
  EXPECT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
}

TEST_F(SequenceConstructSystemTest, Failed) {
  DEF_GRAPH(g1) {
    CHAIN(NODE("SequenceConstructNode", "SequenceConstruct")->NODE("NetOutput", "NetOutput"));
  };
  auto graph = ToComputeGraph(g1);

  auto net_noutput = graph->FindNode("NetOutput");
  net_noutput->GetOpDesc()->SetSrcName({"SequenceConstructNode"});
  net_noutput->GetOpDesc()->SetSrcIndex({0});

  auto sequenceConstruct = graph->FindNode("SequenceConstructNode");

  graph->TopologicalSorting();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).Build();
  ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
  model_desc_holder.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
  auto graph_convert = GraphConverter().SetModelDescHolder(&model_desc_holder);
  auto exe_graph = graph_convert.ConvertComputeGraphToExecuteGraph(graph, global_data);
  ASSERT_EQ(exe_graph, nullptr);
}

}  // namespace gert
