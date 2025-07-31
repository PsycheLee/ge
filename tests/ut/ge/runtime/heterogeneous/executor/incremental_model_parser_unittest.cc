/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include "macro_utils/dt_public_scope.h"
#include "deploy/model_send/flow_model_sender.h"
#include "executor/event_handler.h"
#include "macro_utils/dt_public_unscope.h"

#include "graph/build/graph_builder.h"
#include "graph/utils/graph_utils_ex.h"
#include "stub_models.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "generator/ge_generator.h"
#include "ge/ge_api.h"
#include "graph/ge_attr_value.h"
#include "register/op_tiling_info.h"
#include "dflow/inc/data_flow/model/flow_model_helper.h"

using namespace std;

namespace ge {
class IncrementalModelParserTest : public testing::Test {
 protected:
  void SetUp() override {
  }
  void TearDown() override {
  }

  void BuildModel(ModelBufferData &model_buffer_data) {
    vector<std::string> engine_list = {"AIcoreEngine"};
    auto add1 = OP_CFG(ADD).TensorDesc(FORMAT_NCHW, DT_FLOAT, {1, 1, 224, 224});
    auto add2 = OP_CFG(ADD).TensorDesc(FORMAT_NCHW, DT_FLOAT, {1, 1, 224, 224});
    auto data1 = OP_CFG(DATA);
    auto data2 = OP_CFG(DATA);
    DEF_GRAPH(g1) {
      CHAIN(NODE("data_1", data1)->EDGE(0, 0)->NODE("add_1", add1));
      CHAIN(NODE("data_2", data2)->EDGE(0, 1)->NODE("add_1", add1));
      CHAIN(NODE("add_1", add1)->EDGE(0, 0)->NODE("add_2", add2));
      CHAIN(NODE("data_2", data2)->EDGE(0, 1)->NODE("add_2", add2));
    };

    auto graph = ToGeGraph(g1);
    auto compute_graph = GraphUtilsEx::GetComputeGraph(graph);
    auto root_model = StubModels::BuildGeRootModel(compute_graph);
    root_model->Initialize(compute_graph);
    auto ge_model = root_model->GetSubgraphInstanceNameToModel().at(compute_graph->GetName());
    TBEKernelStore tbe_kernel_store;
    auto kernel = std::make_shared<OpKernelBin>("hello", std::vector<char>(128));
    tbe_kernel_store.AddTBEKernel(kernel);
    tbe_kernel_store.Build();
    ge_model->SetTBEKernelStore(tbe_kernel_store);

    CustAICPUKernelStore aicpu_kernel_store;
    auto aicpu_kernel = make_shared<OpKernelBin>("world", std::vector<char>(128));
    aicpu_kernel_store.AddCustAICPUKernel(aicpu_kernel);
    aicpu_kernel_store.Build();
    ge_model->SetCustAICPUKernelStore(aicpu_kernel_store);

    std::string tiling_data = "hahahaha";
    std::shared_ptr<optiling::utils::OpRunInfo> run_info = std::make_shared<optiling::utils::OpRunInfo>();
    run_info->AddTilingData(tiling_data.data(), tiling_data.size());
    auto  add_node = compute_graph->FindNode("add_1");
    ASSERT_TRUE(add_node != nullptr);
    add_node->GetOpDescBarePtr()->SetExtAttr(ATTR_NAME_OP_RUN_INFO, run_info);
    root_model->host_resource_center_->TakeOverHostResources(compute_graph);

    auto graph_model = FlowModelHelper::ToPneModel(root_model);
    EXPECT_EQ(FlowModelSender::SerializeModel(graph_model, model_buffer_data), SUCCESS);
    add_node->GetOpDescBarePtr()->DelExtAttr(ATTR_NAME_OP_RUN_INFO);
  }
};

TEST_F(IncrementalModelParserTest, TestInvalidBufferSize) {
  uint8_t buffer[1024];
  IncrementalModelParser parser(1024);
  EXPECT_EQ(parser.ParseAndDeserialize(0, buffer, sizeof(ModelFileHeader) - 1), PARAM_INVALID);
}

TEST_F(IncrementalModelParserTest, TestInit_InvalidHeaderLength) {
  uint8_t buffer[1024];
  auto *header = reinterpret_cast<ModelFileHeader *>(buffer);
  header->length = 1024;
  IncrementalModelParser parser(1024);
  EXPECT_EQ(parser.ParseAndDeserialize(0, buffer, sizeof(ModelFileHeader)), FAILED);
}

TEST_F(IncrementalModelParserTest, TestInit_Success) {
  uint8_t buffer[1024] = {0};
  auto *header = reinterpret_cast<ModelFileHeader *>(buffer);
  header->length = 1024 - sizeof(ModelFileHeader);
  IncrementalModelParser parser(1024);
  EXPECT_EQ(parser.Init(buffer, sizeof(buffer)), SUCCESS);
}

TEST_F(IncrementalModelParserTest, TestGetModelBeforeComplete) {
  IncrementalModelParser parser(1024);
  GeRootModelPtr root_model;
  EXPECT_EQ(parser.GetModel(root_model), FAILED);
}

TEST_F(IncrementalModelParserTest, TestInvalidPartitionNumber) {
  ModelBufferData model_buffer_data;
  BuildModel(model_buffer_data);
  auto p_tbl = reinterpret_cast<ModelPartitionTable *>(model_buffer_data.data.get() + sizeof(ModelFileHeader));
  p_tbl->num = 0;
  IncrementalModelParser parser(model_buffer_data.length);
  EXPECT_EQ(parser.ParseAndDeserialize(0, model_buffer_data.data.get(), model_buffer_data.length), PARAM_INVALID);
}

TEST_F(IncrementalModelParserTest, TestParseStaticModelSuccess) {
  ModelBufferData model_buffer_data;
  BuildModel(model_buffer_data);
  IncrementalModelParser parser(model_buffer_data.length);
  EXPECT_EQ(parser.ParseAndDeserialize(0, model_buffer_data.data.get(), model_buffer_data.length), SUCCESS);
  GeRootModelPtr root_model;
  EXPECT_EQ(parser.GetModel(root_model), SUCCESS);

  auto add_node = root_model->GetRootGraph()->FindNode("add_1");
  ASSERT_NE(add_node, nullptr);
  std::shared_ptr<optiling::utils::OpRunInfo> tmp_op_run_info;
  tmp_op_run_info = add_node->GetOpDescBarePtr()->TryGetExtAttr(ATTR_NAME_OP_RUN_INFO, tmp_op_run_info);
  ASSERT_NE(tmp_op_run_info, nullptr);
}

TEST_F(IncrementalModelParserTest, TestParseAfterComplete) {
  ModelBufferData model_buffer_data;
  BuildModel(model_buffer_data);
  IncrementalModelParser parser(model_buffer_data.length);
  EXPECT_EQ(parser.ParseAndDeserialize(0, model_buffer_data.data.get(), model_buffer_data.length), SUCCESS);
  uint8_t more_data[1];
  EXPECT_EQ(parser.ParseAndDeserialize(model_buffer_data.length, more_data, 1), FAILED);
}

TEST_F(IncrementalModelParserTest, TestParseAfterComplete_new_header) {
  ModelBufferData model_buffer_data;
  BuildModel(model_buffer_data);
  ModelFileHeader *file_header =
      const_cast<ModelFileHeader *>(reinterpret_cast<const ModelFileHeader *>(model_buffer_data.data.get()));
  file_header->length = file_header->model_length;
  IncrementalModelParser parser(model_buffer_data.length);
  EXPECT_EQ(parser.ParseAndDeserialize(0, model_buffer_data.data.get(), model_buffer_data.length), SUCCESS);
  uint8_t more_data[1];
  EXPECT_EQ(parser.ParseAndDeserialize(model_buffer_data.length, more_data, 1), FAILED);
}

TEST_F(IncrementalModelParserTest, TestParseStaticModelSuccess_multi_part) {
  ModelBufferData model_buffer_data;
  BuildModel(model_buffer_data);
  IncrementalModelParser parser(model_buffer_data.length);
  EXPECT_EQ(parser.ParseAndDeserialize(0, model_buffer_data.data.get(), sizeof(ModelFileHeader)), SUCCESS);
  for (uint64_t offset = sizeof(ModelFileHeader); offset < model_buffer_data.length; ++offset) {
    auto buffer = model_buffer_data.data.get() + offset;
    EXPECT_EQ(parser.ParseAndDeserialize(offset, buffer, 1), SUCCESS);
  }
  GeRootModelPtr root_model;
  EXPECT_EQ(parser.GetModel(root_model), SUCCESS);
}

TEST_F(IncrementalModelParserTest, TestInvalidOffset) {
  ModelBufferData model_buffer_data;
  BuildModel(model_buffer_data);
  IncrementalModelParser parser(model_buffer_data.length);
  EXPECT_EQ(parser.ParseAndDeserialize(0, model_buffer_data.data.get(), sizeof(ModelFileHeader)), SUCCESS);
  EXPECT_EQ(parser.ParseAndDeserialize(sizeof(ModelFileHeader) + 1, model_buffer_data.data.get(), 1), PARAM_INVALID);
}

TEST_F(IncrementalModelParserTest, TestInvalidPartitionType) {
  ModelBufferData model_buffer_data;
  BuildModel(model_buffer_data);
  IncrementalModelParser parser(model_buffer_data.length);
  EXPECT_EQ(parser.ParseAndDeserialize(0, model_buffer_data.data.get(), sizeof(ModelFileHeader)), SUCCESS);
  EXPECT_EQ(parser.ParseAndDeserialize(sizeof(ModelFileHeader) + 1, model_buffer_data.data.get(), 1), PARAM_INVALID);
}

TEST_F(IncrementalModelParserTest, TestParseModelInvalidPath) {
  IncrementalModelParser parser;
  EXPECT_NE(parser.ParseModel(""), SUCCESS);
  EXPECT_NE(parser.ParseModel("test"), SUCCESS);

}
}  // namespace ge
