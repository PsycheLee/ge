/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <string>
#include "graph/passes/shape_optimize/bitcast_pass.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/node_adapter.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph_builder_utils.h"

using namespace std;
using namespace ge;

class UtestBitCastPass : public testing::Test {
 protected:
  void SetUp() {}
  void TearDown() {}
  void BuildGraph() {
    GeTensorDesc td(GeShape({2,2,2,2}), ge::FORMAT_NCHW, ge::DT_INT16);

    auto pre_op_desc = std::make_shared<OpDesc>("pre", "Constant");
    pre_op_desc->AddOutputDesc(td);
    pre_node_ = graph_->AddNode(pre_op_desc);

    auto bitcast_op_desc = std::make_shared<OpDesc>("bitcat", "Bitcast");
    bitcast_op_desc->AddInputDesc(td);
    bitcast_op_desc->AddOutputDesc(td);
    bitcast_node_ = graph_->AddNode(bitcast_op_desc);

    auto peer_op_desc = std::make_shared<OpDesc>("relu", RELU);
    peer_op_desc->AddInputDesc(td);
    peer_op_desc->AddOutputDesc(td);
    peer_node_ = graph_->AddNode(peer_op_desc);

    GraphUtils::AddEdge(pre_node_->GetOutDataAnchor(0), bitcast_node_->GetInDataAnchor(0));
    GraphUtils::AddEdge(bitcast_node_->GetOutDataAnchor(0), peer_node_->GetInDataAnchor(0));
  }

  ComputeGraphPtr graph_;
  BitcastPass pass_;
  NodePtr bitcast_node_;
  NodePtr pre_node_;
  NodePtr peer_node_;
};

TEST_F(UtestBitCastPass, null_node_fail) {
  auto ret = pass_.Run(bitcast_node_);
  EXPECT_EQ(ret, PARAM_INVALID);
}

TEST_F(UtestBitCastPass, no_attr_fail) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  EXPECT_EQ(pass_.Run(bitcast_node_), PARAM_INVALID);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
}

TEST_F(UtestBitCastPass, dtype_not_match_fail) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  auto bitcast_opdesc = bitcast_node_->GetOpDesc();
  ge::AttrUtils::SetDataType(bitcast_opdesc, "type", ge::DT_INT32);

  EXPECT_EQ(pass_.Run(bitcast_node_), PARAM_INVALID);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
}

TEST_F(UtestBitCastPass, keep_dtype_succ) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  auto bitcast_opdesc = bitcast_node_->GetOpDesc();
  ge::AttrUtils::SetDataType(bitcast_opdesc, "type", ge::DT_INT16);

  EXPECT_EQ(pass_.Run(bitcast_node_), SUCCESS);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
}

TEST_F(UtestBitCastPass, dst_dtype_invalid_fail) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  auto bitcast_opdesc = bitcast_node_->GetOpDesc();
  ge::AttrUtils::SetDataType(bitcast_opdesc, "type", ge::DT_UNDEFINED);

  EXPECT_EQ(pass_.Run(bitcast_node_), PARAM_INVALID);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
}

TEST_F(UtestBitCastPass, ori_dtype_invalid_fail) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  auto bitcast_opdesc = bitcast_node_->GetOpDesc();
  ge::AttrUtils::SetDataType(bitcast_opdesc, "type", ge::DT_INT16);
  bitcast_opdesc->MutableInputDesc(0)->SetDataType(ge::DT_UNDEFINED);

  EXPECT_EQ(pass_.Run(bitcast_node_), PARAM_INVALID);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
}

TEST_F(UtestBitCastPass, compress_dim_succ) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  auto bitcast_opdesc = bitcast_node_->GetOpDesc();
  ge::AttrUtils::SetDataType(bitcast_opdesc, "type", ge::DT_INT32);
  bitcast_opdesc->MutableOutputDesc(0)->SetDataType(ge::DT_INT32);
  bitcast_opdesc->MutableOutputDesc(0)->SetShape(GeShape({2,2,2}));

  EXPECT_EQ(pass_.Run(bitcast_node_), SUCCESS);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
  bool reuse_input_flag = false;
  TensorUtils::GetReuseInput(bitcast_opdesc->GetOutputDesc(0), reuse_input_flag);
  EXPECT_EQ(reuse_input_flag, true);
}

TEST_F(UtestBitCastPass, compress_dim_fail_1) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  auto bitcast_opdesc = bitcast_node_->GetOpDesc();
  ge::AttrUtils::SetDataType(bitcast_opdesc, "type", ge::DT_DUAL);
  bitcast_opdesc->MutableOutputDesc(0)->SetDataType(ge::DT_DUAL);
  bitcast_opdesc->MutableOutputDesc(0)->SetShape(GeShape({2,2,2}));

  EXPECT_EQ(pass_.Run(bitcast_node_), PARAM_INVALID);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
}

TEST_F(UtestBitCastPass, compress_dim_fail_2) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  auto bitcast_opdesc = bitcast_node_->GetOpDesc();
  ge::AttrUtils::SetDataType(bitcast_opdesc, "type", ge::DT_INT64);
  bitcast_opdesc->MutableOutputDesc(0)->SetDataType(ge::DT_INT64);
  bitcast_opdesc->MutableOutputDesc(0)->SetShape(GeShape({2,2,2}));

  EXPECT_EQ(pass_.Run(bitcast_node_), PARAM_INVALID);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
}

TEST_F(UtestBitCastPass, compress_dim_fail_3) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  auto bitcast_opdesc = bitcast_node_->GetOpDesc();
  ge::AttrUtils::SetDataType(bitcast_opdesc, "type", ge::DT_INT32);
  bitcast_opdesc->MutableOutputDesc(0)->SetDataType(ge::DT_INT32);
  bitcast_opdesc->MutableOutputDesc(0)->SetShape(GeShape({2,2,2,2}));

  EXPECT_EQ(pass_.Run(bitcast_node_), PARAM_INVALID);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
}

TEST_F(UtestBitCastPass, extend_dim_succ) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  auto bitcast_opdesc = bitcast_node_->GetOpDesc();
  ge::AttrUtils::SetDataType(bitcast_opdesc, "type", ge::DT_INT8);
  bitcast_opdesc->MutableOutputDesc(0)->SetDataType(ge::DT_INT8);
  bitcast_opdesc->MutableOutputDesc(0)->SetShape(GeShape({2,2,2,2,2}));

  EXPECT_EQ(pass_.Run(bitcast_node_), SUCCESS);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
  bool reuse_input_flag = false;
  TensorUtils::GetReuseInput(bitcast_opdesc->GetOutputDesc(0), reuse_input_flag);
  EXPECT_EQ(reuse_input_flag, true);
}

TEST_F(UtestBitCastPass, extend_dim_fail_1) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  auto bitcast_opdesc = bitcast_node_->GetOpDesc();
  ge::AttrUtils::SetDataType(bitcast_opdesc, "type", ge::DT_INT8);
  bitcast_opdesc->MutableOutputDesc(0)->SetDataType(ge::DT_INT8);
  bitcast_opdesc->MutableOutputDesc(0)->SetShape(GeShape({2,2,2,2}));

  EXPECT_EQ(pass_.Run(bitcast_node_), PARAM_INVALID);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
}

TEST_F(UtestBitCastPass, extend_dim_fail_2) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  auto bitcast_opdesc = bitcast_node_->GetOpDesc();
  ge::AttrUtils::SetDataType(bitcast_opdesc, "type", ge::DT_INT16);
  bitcast_opdesc->MutableOutputDesc(0)->SetDataType(ge::DT_DUAL);

  EXPECT_EQ(pass_.Run(bitcast_node_), PARAM_INVALID);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
}

TEST_F(UtestBitCastPass, extend_dim_fail_3) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  auto bitcast_opdesc = bitcast_node_->GetOpDesc();
  ge::AttrUtils::SetDataType(bitcast_opdesc, "type", ge::DT_COMPLEX64);
  bitcast_opdesc->MutableOutputDesc(0)->SetDataType(ge::DT_DUAL);
  bitcast_opdesc->MutableOutputDesc(0)->SetShape(GeShape({2,2,2,2,2}));

  EXPECT_EQ(pass_.Run(bitcast_node_), PARAM_INVALID);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
}


TEST_F(UtestBitCastPass, StaticGraph_Int16ToInt4_ExtendDimAndDeleteBitcast) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  auto bitcast_opdesc = bitcast_node_->GetOpDesc();
  ge::AttrUtils::SetDataType(bitcast_opdesc, "type", ge::DT_INT4);
  bitcast_opdesc->MutableOutputDesc(0)->SetDataType(ge::DT_INT4);
  bitcast_opdesc->MutableOutputDesc(0)->SetShape(GeShape({2,2,2,2,4}));

  EXPECT_EQ(pass_.Run(bitcast_node_), ge::SUCCESS);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
  bool reuse_input_flag = false;
  TensorUtils::GetReuseInput(bitcast_opdesc->GetOutputDesc(0), reuse_input_flag);
  EXPECT_EQ(reuse_input_flag, true);
}

TEST_F(UtestBitCastPass, DynamicGraph_Int16ToInt4_ExtendDimAndNotDeleteBitcast) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  graph_->SetGraphUnknownFlag(true);
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  auto bitcast_opdesc = bitcast_node_->GetOpDesc();
  ge::AttrUtils::SetDataType(bitcast_opdesc, "type", ge::DT_INT4);
  bitcast_opdesc->MutableOutputDesc(0)->SetDataType(ge::DT_INT4);
  bitcast_opdesc->MutableOutputDesc(0)->SetShape(GeShape({2,2,2,2,4}));

  EXPECT_EQ(pass_.Run(bitcast_node_), ge::SUCCESS);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
}

TEST_F(UtestBitCastPass, ScalarToVec_Int16ToInt4_ExtendDimAndDeleteBitcast) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  auto bitcast_opdesc = bitcast_node_->GetOpDesc();
  bitcast_opdesc->MutableInputDesc(0)->SetShape(GeShape());
  ge::AttrUtils::SetDataType(bitcast_opdesc, "type", ge::DT_INT4);
  bitcast_opdesc->MutableOutputDesc(0)->SetDataType(ge::DT_INT4);
  bitcast_opdesc->MutableOutputDesc(0)->SetShape(GeShape({4}));

  EXPECT_EQ(pass_.Run(bitcast_node_), ge::SUCCESS);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
  bool reuse_input_flag = false;
  TensorUtils::GetReuseInput(bitcast_opdesc->GetOutputDesc(0), reuse_input_flag);
  EXPECT_EQ(reuse_input_flag, true);
  uint32_t reuse_idx = 1;
  TensorUtils::GetReuseInputIndex(bitcast_opdesc->GetOutputDesc(0), reuse_idx);
  EXPECT_EQ(reuse_idx, 0);
}

TEST_F(UtestBitCastPass, Scalar_Int4ToInt16_BitcastFailed) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  auto bitcast_opdesc = bitcast_node_->GetOpDesc();
  bitcast_opdesc->MutableInputDesc(0)->SetShape(GeShape());
  bitcast_opdesc->MutableInputDesc(0)->SetDataType(ge::DT_INT4);
  ge::AttrUtils::SetDataType(bitcast_opdesc, "type", ge::DT_INT16);
  bitcast_opdesc->MutableOutputDesc(0)->SetDataType(ge::DT_INT16);
  bitcast_opdesc->MutableOutputDesc(0)->SetShape(GeShape());

  EXPECT_EQ(pass_.Run(bitcast_node_), ge::PARAM_INVALID);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
}

TEST_F(UtestBitCastPass, DynamicGraph_UnknownLastDim_SqueezeDimAndNotDeleteBitcast) {
  graph_ = std::make_shared<ComputeGraph>("g");
  BuildGraph();
  graph_->SetGraphUnknownFlag(true);
  EXPECT_NE(bitcast_node_, nullptr);
  EXPECT_NE(pre_node_, nullptr);
  EXPECT_NE(peer_node_, nullptr);

  auto bitcast_opdesc = bitcast_node_->GetOpDesc();
  bitcast_opdesc->MutableInputDesc(0)->SetShape(GeShape({2,2,2,-1}));
  ge::AttrUtils::SetDataType(bitcast_opdesc, "type", ge::DT_INT64);
  bitcast_opdesc->MutableOutputDesc(0)->SetDataType(ge::DT_INT64);
  bitcast_opdesc->MutableOutputDesc(0)->SetShape(GeShape({2,2,2}));

  EXPECT_EQ(pass_.Run(bitcast_node_), ge::SUCCESS);
  EXPECT_EQ(graph_->GetDirectNodesSize(), 3);
}
