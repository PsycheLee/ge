/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "ge_graph_dsl/graph_dsl.h"
#include "eager_style_graph_builder/all_ops_cpp.h"
#include "eager_style_graph_builder/esb_graph.h"
#include "eager_style_graph_builder/compliant_op_desc_builder.h"
#include "graph/utils/graph_utils_ex.h"
#include "framework/common/types.h"
#include "jit_execution/exe_points/execution_order.h"
#include <vector>
using namespace std;
using namespace testing;
using namespace ge;

class ExecutionOrderUT : public testing::Test {
 protected:
  void SetUp() override {
    es_graph_ = std::unique_ptr<es::Graph>(new es::Graph("Hi Lowering graph"));
  }
  void TearDown() override {}
  std::unique_ptr<es::Graph> es_graph_;
};

/**
 *      data
 *        |
 *       relu
 *        |
 *       relu1
 *        |
 *    netoutput
 *    该图没有切分机会，进入EO以后，不发生切分，first ep就是last ep。
 */
TEST_F(ExecutionOrderUT, no_slice_tests) {
  [this]() {
    auto data = es_graph_->CreateInput(0, "data", DATA);
    data.SetShape({-1,-1,-1,-1});
    auto relu = es::Relu(data);
    auto relu1 = es::Relu(relu);
    es_graph_->SetOutput(relu1, 0);
  }();
  auto graph = es_graph_->Build();
  auto compute_graph = GraphUtilsEx::GetComputeGraph(*graph.get());

  compute_graph->SetOutputSize(2); // make a wrong output size

  UserGraph user_graph {0, compute_graph};
  ExecutionOrder eo(user_graph);
  std::vector<gert::Tensor> input_tensors(1);
  input_tensors[0] = {{{-1, -1, -1, -1}, {-1, -1, -1, -1}},                  // shape
                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},    // format
                     gert::kOnDeviceHbm,                                                               // placement
                     ge::DT_FLOAT16,                                                                   // data type
                      nullptr};
  ExecutionPoint *first_ep = nullptr;
  EXPECT_EQ(eo.FirstPoint(input_tensors, first_ep), SUCCESS);
  EXPECT_NE(first_ep, nullptr);
  EXPECT_TRUE(first_ep->IsLast());
  EXPECT_EQ(first_ep->GetEpOutNum(), 1);

  ExecutionPoint *next_ep = nullptr;
  EXPECT_EQ(eo.NextPoint(*first_ep, input_tensors, next_ep), SUCCESS);
  EXPECT_EQ(next_ep, nullptr);
}