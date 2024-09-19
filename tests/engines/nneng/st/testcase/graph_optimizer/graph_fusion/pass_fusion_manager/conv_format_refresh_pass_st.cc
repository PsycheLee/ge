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

#include "graph/compute_graph.h"
#include "graph/graph.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/op_desc_utils_ex.h"
#include "graph/utils/graph_utils.h"
#include "pass_manager.h"
#include "common/aicore_util_constants.h"
#include "ops_store/ops_kernel_manager.h"
#include "fe_llt_utils.h"
#define protected public
#define private public
#include "common/platform_utils.h"
#include "common/configuration.h"
#include "ops_kernel_store/fe_ops_kernel_info_store.h"
#include "format_selector/manager/format_dtype_querier.h"
#include "register/graph_optimizer/graph_fusion/fusion_pass_manager/fusion_pass_registry.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/conv_format_refresh_fusion_pass.h"
#undef protected
#undef private

using namespace ge;
using namespace fe;

class ConvFormatReFreshPassST : public testing::Test {
protected:
  OpsKernelInfoStorePtr ops_kernel_info_store_ptr_;
  void SetUp() {
    FEOpsStoreInfo tbe_custom {
            2,
            "tbe-custom",
            EN_IMPL_CUSTOM_TBE,
            GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ops_kernel_store/fe_config/conv_format",
            GetCodeDir() + "/tests/engines/nneng/ut/testcase/fusion_engine/ops_kernel_store/fe_config/conv_format",
            false,
            false};

    vector<FEOpsStoreInfo> store_info;
    store_info.emplace_back(tbe_custom);
    Configuration::Instance(AI_CORE_NAME).ops_store_info_vector_ = (store_info);
    OpsKernelManager::Instance(AI_CORE_NAME).Finalize();
    OpsKernelManager::Instance(AI_CORE_NAME).Initialize();
    SubOpsStorePtr sub_ops_store_ptr = std::make_shared<SubOpsStore>(AI_CORE_NAME);
    sub_ops_store_ptr->format_dtype_querier_ptr_ = std::make_shared<FormatDtypeQuerier>(AI_CORE_NAME);

    FEOpsKernelInfoStorePtr fe_ops_kernel_store_ptr = std::make_shared<FEOpsKernelInfoStore>();
    fe_ops_kernel_store_ptr->map_all_sub_store_info_.emplace("tbe-custom", sub_ops_store_ptr);
    ops_kernel_info_store_ptr_ = fe_ops_kernel_store_ptr;
    REGISTER_PASS("ConvFormatRefreshFusionPass", BUILT_IN_BEFORE_TRANSNODE_INSERTION_GRAPH_PASS,
                  ConvFormatRefreshFusionPass);
  }
  void TearDown() {
  }

protected:
  static ComputeGraphPtr CreateAippConvGraph(const std::string &op_type, int type)
  {
    OpDescPtr op_desc_aipp = std::make_shared<OpDesc>("aipp", "Aipp");
    OpDescPtr op_desc_conv = std::make_shared<OpDesc>("conv", op_type);

    //add descriptor
    vector<int64_t> dim_nchw = {1, 32, 8, 8};
    GeShape shape_nchw(dim_nchw);
    vector<int64_t> dim_5hd = {1, 2, 8, 8, 16};
    GeShape shape_5hd(dim_5hd);
    vector<int64_t> dim_hwcn = {8, 8, 16, 3};
    GeShape shape_hwcn(dim_hwcn);
    vector<int64_t> dim_fz = {64, 1, 16, 16 };
    GeShape shape_fz(dim_fz);
    vector<int64_t> dim_nd = {8, 8, 16, 16 };
    GeShape shape_nd(dim_nd);

    GeTensorDesc tensor_desc_a(shape_5hd, FORMAT_NC1HWC0, DT_FLOAT);
    tensor_desc_a.SetOriginFormat(FORMAT_NCHW);
    tensor_desc_a.SetOriginDataType(DT_FLOAT);
    tensor_desc_a.SetOriginShape(shape_nchw);

    GeTensorDesc tensor_desc_b(shape_fz, FORMAT_FRACTAL_Z, DT_FLOAT);
    tensor_desc_b.SetOriginFormat(FORMAT_HWCN);
    tensor_desc_b.SetOriginDataType(DT_FLOAT);
    tensor_desc_b.SetOriginShape(shape_hwcn);

    GeTensorDesc tensor_desc_c(shape_nd, FORMAT_ND, DT_FLOAT);
    tensor_desc_c.SetOriginFormat(FORMAT_ND);
    tensor_desc_c.SetOriginDataType(DT_FLOAT);
    tensor_desc_c.SetOriginShape(shape_nd);

    GeTensorDesc tensor_desc_d(shape_nchw, FORMAT_NCHW, DT_FLOAT);
    tensor_desc_d.SetOriginFormat(FORMAT_NCHW);
    tensor_desc_d.SetOriginDataType(DT_FLOAT);
    tensor_desc_d.SetOriginShape(shape_nchw);

    op_desc_aipp->AddInputDesc("images", tensor_desc_a);

    switch (type) {
      case 1:
        op_desc_aipp->AddOutputDesc("features", tensor_desc_d);
        op_desc_conv->AddInputDesc("x", tensor_desc_d);
        break;
      case 2:
        op_desc_aipp->AddOutputDesc("features", tensor_desc_d);
        op_desc_conv->AddInputDesc("x", tensor_desc_a);
        break;
      case 3:
        op_desc_aipp->AddOutputDesc("features", tensor_desc_a);
        op_desc_conv->AddInputDesc("x", tensor_desc_d);
        break;
      default:
        op_desc_aipp->AddOutputDesc("features", tensor_desc_a);
        op_desc_conv->AddInputDesc("x", tensor_desc_a);
        break;
    }

    op_desc_conv->AddInputDesc("filter", tensor_desc_b);
    op_desc_conv->AddInputDesc("bias", tensor_desc_c);
    op_desc_conv->AddInputDesc("offset_w", tensor_desc_c);
    op_desc_conv->AddOutputDesc("y", tensor_desc_a);

    ge::AttrUtils::SetInt(op_desc_conv, FE_IMPLY_TYPE, 2);
    ge::AttrUtils::SetInt(op_desc_aipp, FE_IMPLY_TYPE, 2);

    ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
    NodePtr node_aipp = graph->AddNode(op_desc_aipp);
    NodePtr node_conv = graph->AddNode(op_desc_conv);

    GraphUtils::AddEdge(node_aipp->GetOutDataAnchor(0), node_conv->GetInDataAnchor(0));
    return graph;
  }
};

TEST_F(ConvFormatReFreshPassST, conv_format_refresh_case_1) {
  // aipp(5HD)->Conv2D(5HD), Conv ND,5HD
  ComputeGraphPtr graph = CreateAippConvGraph("Conv2D", 0);
  std::map<string, FusionPassRegistry::CreateFn> create_fns =
          FusionPassRegistry::GetInstance().GetCreateFnByType(BUILT_IN_BEFORE_TRANSNODE_INSERTION_GRAPH_PASS);
  auto iter = create_fns.find("ConvFormatRefreshFusionPass");
  Status status = fe::FAILED;
  if (iter != create_fns.end()) {
    auto graph_fusion_pass_base_ptr = std::unique_ptr<PatternFusionBasePass>(
            dynamic_cast<PatternFusionBasePass *>(iter->second()));
    if (graph_fusion_pass_base_ptr != nullptr) {
      graph_fusion_pass_base_ptr->SetName(iter->first);
      status = graph_fusion_pass_base_ptr->Run(*graph, ops_kernel_info_store_ptr_);
    }
  }

  EXPECT_EQ(fe::NOT_CHANGED, status);
  vector<int64_t> dim_exp = {1, 2, 8, 8, 16};
  for (NodePtr node : graph->GetDirectNode()) {
    OpDescPtr op_desc = node->GetOpDesc();
    if (op_desc->GetType() == "Conv2D") {
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetFormat(), FORMAT_NC1HWC0);
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetShape().GetDims(), dim_exp);
    }
  }
}

TEST_F(ConvFormatReFreshPassST, conv_format_refresh_case_2) {
  // aipp(ND)->Conv2D(ND), Conv ND,5HD
  ComputeGraphPtr graph = CreateAippConvGraph("Conv2D", 1);
  std::map<string, FusionPassRegistry::CreateFn> create_fns =
          FusionPassRegistry::GetInstance().GetCreateFnByType(BUILT_IN_BEFORE_TRANSNODE_INSERTION_GRAPH_PASS);
  auto iter = create_fns.find("ConvFormatRefreshFusionPass");
  Status status = fe::FAILED;
  if (iter != create_fns.end()) {
    auto graph_fusion_pass_base_ptr = std::unique_ptr<PatternFusionBasePass>(
            dynamic_cast<PatternFusionBasePass *>(iter->second()));
    if (graph_fusion_pass_base_ptr != nullptr) {
      graph_fusion_pass_base_ptr->SetName(iter->first);
      status = graph_fusion_pass_base_ptr->Run(*graph, ops_kernel_info_store_ptr_);
    }
  }

  EXPECT_EQ(fe::NOT_CHANGED, status);
  vector<int64_t> dim_exp = {1, 32, 8, 8};
  for (NodePtr node : graph->GetDirectNode()) {
    OpDescPtr op_desc = node->GetOpDesc();
    if (op_desc->GetType() == "Conv2D") {
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetFormat(), FORMAT_NCHW);
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetShape().GetDims(), dim_exp);
    }
  }
}

TEST_F(ConvFormatReFreshPassST, conv_format_refresh_case_3) {
  // aipp(ND)->Conv2D(5HD), Conv ND,5HD
  ComputeGraphPtr graph = CreateAippConvGraph("Conv2D", 2);
  std::map<string, FusionPassRegistry::CreateFn> create_fns =
          FusionPassRegistry::GetInstance().GetCreateFnByType(BUILT_IN_BEFORE_TRANSNODE_INSERTION_GRAPH_PASS);
  auto iter = create_fns.find("ConvFormatRefreshFusionPass");
  Status status = fe::FAILED;
  if (iter != create_fns.end()) {
    auto graph_fusion_pass_base_ptr = std::unique_ptr<PatternFusionBasePass>(
            dynamic_cast<PatternFusionBasePass *>(iter->second()));
    if (graph_fusion_pass_base_ptr != nullptr) {
      graph_fusion_pass_base_ptr->SetName(iter->first);
      status = graph_fusion_pass_base_ptr->Run(*graph, ops_kernel_info_store_ptr_);
    }
  }

  EXPECT_EQ(fe::SUCCESS, status);
  vector<int64_t> dim_exp = {1, 32, 8, 8};
  for (NodePtr node : graph->GetDirectNode()) {
    OpDescPtr op_desc = node->GetOpDesc();
    if (op_desc->GetType() == "Conv2D") {
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetFormat(), FORMAT_NCHW);
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetShape().GetDims(), dim_exp);
    }
  }
}

TEST_F(ConvFormatReFreshPassST, conv_format_refresh_case_4) {
  // aipp(5HD)->Conv2D(ND), Conv ND,5HD
  ComputeGraphPtr graph = CreateAippConvGraph("Conv2D", 3);
  std::map<string, FusionPassRegistry::CreateFn> create_fns =
          FusionPassRegistry::GetInstance().GetCreateFnByType(BUILT_IN_BEFORE_TRANSNODE_INSERTION_GRAPH_PASS);
  auto iter = create_fns.find("ConvFormatRefreshFusionPass");
  Status status = fe::FAILED;
  if (iter != create_fns.end()) {
    auto graph_fusion_pass_base_ptr = std::unique_ptr<PatternFusionBasePass>(
            dynamic_cast<PatternFusionBasePass *>(iter->second()));
    if (graph_fusion_pass_base_ptr != nullptr) {
      graph_fusion_pass_base_ptr->SetName(iter->first);
      status = graph_fusion_pass_base_ptr->Run(*graph, ops_kernel_info_store_ptr_);
    }
  }

  EXPECT_EQ(fe::SUCCESS, status);
  vector<int64_t> dim_exp = {1, 2, 8, 8, 16};
  for (NodePtr node : graph->GetDirectNode()) {
    OpDescPtr op_desc = node->GetOpDesc();
    if (op_desc->GetType() == "Conv2D") {
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetFormat(), FORMAT_NC1HWC0);
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetShape().GetDims(), dim_exp);
    }
  }
}

TEST_F(ConvFormatReFreshPassST, conv_format_refresh_case_5) {
  // aipp(5HD)->Conv2D(ND), Conv ND,5HD
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::CubeHighPrecison)] = 0;
  ComputeGraphPtr graph = CreateAippConvGraph("Conv2D", 3);
  for (NodePtr node : graph->GetDirectNode()) {
    OpDescPtr op_desc = node->GetOpDesc();
    if (op_desc->GetType() == "Aipp") {
      int32_t c0_bit = GetC0BitValFromC0(16);
      ge::Format format = static_cast<ge::Format>(ge::GetFormatFromC0(static_cast<int32_t>(ge::FORMAT_NC1HWC0), c0_bit));
      op_desc->MutableOutputDesc(0)->SetFormat(format);
    }
  }
  std::map<string, FusionPassRegistry::CreateFn> create_fns =
          FusionPassRegistry::GetInstance().GetCreateFnByType(BUILT_IN_BEFORE_TRANSNODE_INSERTION_GRAPH_PASS);
  auto iter = create_fns.find("ConvFormatRefreshFusionPass");
  Status status = fe::FAILED;
  if (iter != create_fns.end()) {
    auto graph_fusion_pass_base_ptr = std::unique_ptr<PatternFusionBasePass>(
            dynamic_cast<PatternFusionBasePass *>(iter->second()));
    if (graph_fusion_pass_base_ptr != nullptr) {
      graph_fusion_pass_base_ptr->SetName(iter->first);
      status = graph_fusion_pass_base_ptr->Run(*graph, ops_kernel_info_store_ptr_);
    }
  }

  EXPECT_EQ(fe::SUCCESS, status);
  vector<int64_t> dim_exp = {1, 2, 8, 8, 16};
  for (NodePtr node : graph->GetDirectNode()) {
    OpDescPtr op_desc = node->GetOpDesc();
    if (op_desc->GetType() == "Conv2D") {
      ge::Format out_format = static_cast<ge::Format>(GetPrimaryFormat(static_cast<int32_t>(op_desc->GetInputDescPtr(0)->GetFormat())));
      EXPECT_EQ(out_format, FORMAT_NC1HWC0);
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetShape().GetDims(), dim_exp);
    }
  }
}

TEST_F(ConvFormatReFreshPassST, conv_format_refresh_case_6) {
  // aipp(5HD)->Conv2D(ND), Conv ND,5HD
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::CubeHighPrecison)] = 1;
  ComputeGraphPtr graph = CreateAippConvGraph("Conv2D", 3);
  for (NodePtr node : graph->GetDirectNode()) {
    OpDescPtr op_desc = node->GetOpDesc();
    if (op_desc->GetType() == "Aipp") {
      int32_t c0_bit = GetC0BitValFromC0(16);
      ge::Format format = static_cast<ge::Format>(ge::GetFormatFromC0(static_cast<int32_t>(ge::FORMAT_NC1HWC0), c0_bit));
      op_desc->MutableOutputDesc(0)->SetFormat(format);
    }
  }
  std::map<string, FusionPassRegistry::CreateFn> create_fns =
          FusionPassRegistry::GetInstance().GetCreateFnByType(BUILT_IN_BEFORE_TRANSNODE_INSERTION_GRAPH_PASS);
  auto iter = create_fns.find("ConvFormatRefreshFusionPass");
  Status status = fe::FAILED;
  if (iter != create_fns.end()) {
    auto graph_fusion_pass_base_ptr = std::unique_ptr<PatternFusionBasePass>(
            dynamic_cast<PatternFusionBasePass *>(iter->second()));
    if (graph_fusion_pass_base_ptr != nullptr) {
      graph_fusion_pass_base_ptr->SetName(iter->first);
      status = graph_fusion_pass_base_ptr->Run(*graph, ops_kernel_info_store_ptr_);
    }
  }

  EXPECT_EQ(fe::NOT_CHANGED, status);
  vector<int64_t> dim_exp = {1, 32, 8, 8};
  for (NodePtr node : graph->GetDirectNode()) {
    OpDescPtr op_desc = node->GetOpDesc();
    if (op_desc->GetType() == "Conv2D") {
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetFormat(), FORMAT_NCHW);
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetShape().GetDims(), dim_exp);
    }
  }
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::CubeHighPrecison)] = 0;
}

TEST_F(ConvFormatReFreshPassST, conv_format_refresh_case_7) {
  // aipp(5HD)->Conv2D(5HD), Conv 5HD
  ComputeGraphPtr graph = CreateAippConvGraph("Conv2DV2", 0);
  std::map<string, FusionPassRegistry::CreateFn> create_fns =
          FusionPassRegistry::GetInstance().GetCreateFnByType(BUILT_IN_BEFORE_TRANSNODE_INSERTION_GRAPH_PASS);
  auto iter = create_fns.find("ConvFormatRefreshFusionPass");
  Status status = fe::FAILED;
  if (iter != create_fns.end()) {
    auto graph_fusion_pass_base_ptr = std::unique_ptr<PatternFusionBasePass>(
            dynamic_cast<PatternFusionBasePass *>(iter->second()));
    if (graph_fusion_pass_base_ptr != nullptr) {
      graph_fusion_pass_base_ptr->SetName(iter->first);
      status = graph_fusion_pass_base_ptr->Run(*graph, ops_kernel_info_store_ptr_);
    }
  }

  EXPECT_EQ(fe::NOT_CHANGED, status);
  vector<int64_t> dim_exp = {1, 2, 8, 8, 16};
  for (NodePtr node : graph->GetDirectNode()) {
    OpDescPtr op_desc = node->GetOpDesc();
    if (op_desc->GetType() == "Conv2DV2") {
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetFormat(), FORMAT_NC1HWC0);
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetShape().GetDims(), dim_exp);
    }
  }
}

TEST_F(ConvFormatReFreshPassST, conv_format_refresh_case_8) {
  // aipp(ND)->Conv2D(5HD), Conv 5HD
  ComputeGraphPtr graph = CreateAippConvGraph("Conv2DV2", 2);
  std::map<string, FusionPassRegistry::CreateFn> create_fns =
          FusionPassRegistry::GetInstance().GetCreateFnByType(BUILT_IN_BEFORE_TRANSNODE_INSERTION_GRAPH_PASS);
  auto iter = create_fns.find("ConvFormatRefreshFusionPass");
  Status status = fe::FAILED;
  if (iter != create_fns.end()) {
    auto graph_fusion_pass_base_ptr = std::unique_ptr<PatternFusionBasePass>(
            dynamic_cast<PatternFusionBasePass *>(iter->second()));
    if (graph_fusion_pass_base_ptr != nullptr) {
      graph_fusion_pass_base_ptr->SetName(iter->first);
      status = graph_fusion_pass_base_ptr->Run(*graph, ops_kernel_info_store_ptr_);
    }
  }

  EXPECT_EQ(fe::NOT_CHANGED, status);
  vector<int64_t> dim_exp = {1, 2, 8, 8, 16};
  for (NodePtr node : graph->GetDirectNode()) {
    OpDescPtr op_desc = node->GetOpDesc();
    if (op_desc->GetType() == "Conv2DV2") {
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetFormat(), FORMAT_NC1HWC0);
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetShape().GetDims(), dim_exp);
    }
  }
}

TEST_F(ConvFormatReFreshPassST, conv_format_refresh_case_9) {
  // aipp(ND)->Conv2D(ND), Conv 5ND
  ComputeGraphPtr graph = CreateAippConvGraph("Conv2DV3", 1);
  std::map<string, FusionPassRegistry::CreateFn> create_fns =
          FusionPassRegistry::GetInstance().GetCreateFnByType(BUILT_IN_BEFORE_TRANSNODE_INSERTION_GRAPH_PASS);
  auto iter = create_fns.find("ConvFormatRefreshFusionPass");
  Status status = fe::FAILED;
  if (iter != create_fns.end()) {
    auto graph_fusion_pass_base_ptr = std::unique_ptr<PatternFusionBasePass>(
            dynamic_cast<PatternFusionBasePass *>(iter->second()));
    if (graph_fusion_pass_base_ptr != nullptr) {
      graph_fusion_pass_base_ptr->SetName(iter->first);
      status = graph_fusion_pass_base_ptr->Run(*graph, ops_kernel_info_store_ptr_);
    }
  }

  EXPECT_EQ(fe::NOT_CHANGED, status);
  vector<int64_t> dim_exp = {1, 32, 8, 8};
  for (NodePtr node : graph->GetDirectNode()) {
    OpDescPtr op_desc = node->GetOpDesc();
    if (op_desc->GetType() == "Conv2DV3") {
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetFormat(), FORMAT_NCHW);
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetShape().GetDims(), dim_exp);
    }
  }
}

TEST_F(ConvFormatReFreshPassST, conv_format_refresh_case_10) {
  // aipp(5HD)->Conv2D(ND), Conv 5ND
  ComputeGraphPtr graph = CreateAippConvGraph("Conv2DV3", 3);
  std::map<string, FusionPassRegistry::CreateFn> create_fns =
          FusionPassRegistry::GetInstance().GetCreateFnByType(BUILT_IN_BEFORE_TRANSNODE_INSERTION_GRAPH_PASS);
  auto iter = create_fns.find("ConvFormatRefreshFusionPass");
  Status status = fe::FAILED;
  if (iter != create_fns.end()) {
    auto graph_fusion_pass_base_ptr = std::unique_ptr<PatternFusionBasePass>(
            dynamic_cast<PatternFusionBasePass *>(iter->second()));
    if (graph_fusion_pass_base_ptr != nullptr) {
      graph_fusion_pass_base_ptr->SetName(iter->first);
      status = graph_fusion_pass_base_ptr->Run(*graph, ops_kernel_info_store_ptr_);
    }
  }

  EXPECT_EQ(fe::NOT_CHANGED, status);
  vector<int64_t> dim_exp = {1, 32, 8, 8};
  for (NodePtr node : graph->GetDirectNode()) {
    OpDescPtr op_desc = node->GetOpDesc();
    if (op_desc->GetType() == "Conv2DV3") {
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetShape().GetDims(), dim_exp);
      EXPECT_EQ(op_desc->GetInputDescPtr(0)->GetFormat(), FORMAT_NCHW);
    }
  }
}
