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
#include "pass_manager.h"
#include "graph_optimizer/fusion_common/fusion_pass_name.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/bias_optimize_quant_rollback/conv2d_quant_process_fusion_pass.h"
#include "common/math_util.h"
#include "common/fe_inner_attr_define.h"
#include "common/platform_utils.h"
#include "common/configuration.h"
#include "common/graph/fe_graph_utils.h"
#undef protected
#undef private
#include "ops_kernel_info_store_stub.h"

using namespace std;
using namespace ge;
using namespace fe;

class UTEST_CONV2D_QUANT_PROCESS_FUSION : public testing::Test {
 protected:
  void SetUp()
  {
    ops_kernel_info_store_ = std::make_shared<OpsKernelInfoStoreStub>();
  }
  void TearDown() {}
  std::shared_ptr<ge::OpsKernelInfoStore> ops_kernel_info_store_;
};

/*
 *    aipp
 *      |
 *    quant   weight
 *      \      /
 *        conv2d   const
 *          \       /
 *          dequant
 */
TEST_F(UTEST_CONV2D_QUANT_PROCESS_FUSION, Fusion_1) {
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V200);
  PlatformUtils::Instance().soc_version_ = "Ascend310P3";
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  //创建待融合网络
  OpDescPtr op_desc_c0 = std::make_shared<OpDesc>("const", "Const");
  OpDescPtr op_desc_0 = std::make_shared<OpDesc>("aipp", "Aipp");
  OpDescPtr op_desc_1 = std::make_shared<OpDesc>("quant", "AscendQuant");
  OpDescPtr op_desc_w = std::make_shared<OpDesc>("weight", "AscendWeightQuant");
  OpDescPtr op_desc_c = std::make_shared<OpDesc>("conv2d", "Conv2D");
  OpDescPtr op_desc_d = std::make_shared<OpDesc>("dquant", "AscendDequant");
  vector<int64_t> dim0{2, 3, 4, 8};
  GeShape shape0(dim0);
  GeTensorDesc input_desc(shape0, ge::FORMAT_NCHW, DT_FLOAT);
  op_desc_0->AddInputDesc(input_desc);
  //add descriptor
  vector<int64_t> dim{2, 16, 4, 4};
  GeShape shape(dim);
  GeTensorDesc out_desc(shape, ge::FORMAT_NCHW, DT_FLOAT);
  op_desc_0->AddOutputDesc(out_desc);
  op_desc_1->AddInputDesc(out_desc);
  GeTensorDesc out_desc1(shape, ge::FORMAT_NCHW, DT_INT8);
  op_desc_1->AddOutputDesc(out_desc1);
  op_desc_w->AddOutputDesc(out_desc1);
  op_desc_c->AddInputDesc(out_desc1);
  op_desc_c->AddInputDesc(out_desc1);
  GeTensorDesc out_desc2(shape, ge::FORMAT_NCHW, DT_INT32);
  op_desc_c->AddOutputDesc(out_desc2);
  op_desc_d->AddInputDesc(0, out_desc2);
  vector<int64_t> dim1{64};
  GeShape shape1(dim1);
  GeTensorDesc const_desc0(shape1, ge::FORMAT_NCHW, DT_INT32);
  op_desc_c0->AddOutputDesc(const_desc0);
  op_desc_d->AddInputDesc(1, const_desc0);
  //添加Node
  NodePtr node_0 = graph->AddNode(op_desc_0);
  NodePtr node_1 = graph->AddNode(op_desc_1);
  NodePtr node_w = graph->AddNode(op_desc_w);
  NodePtr node_c = graph->AddNode(op_desc_c);
  NodePtr node_d = graph->AddNode(op_desc_d);
  NodePtr node_c0 = graph->AddNode(op_desc_c0);
  int32_t c_data = 8;
  ge::ConstGeTensorPtr const_tensor =
          std::make_shared<GeTensor>(const_desc0, (uint8_t *)&c_data, sizeof(int32_t));
  ge::AttrUtils::SetTensor(op_desc_c0, ge::ATTR_NAME_WEIGHTS, const_tensor);
  (void)ge::AttrUtils::SetFloat(op_desc_1, ATTR_SCALE, 1.0);
  //构建边
  GraphUtils::AddEdge(node_0->GetOutDataAnchor(0), node_1->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_1->GetOutDataAnchor(0), node_c->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_w->GetOutDataAnchor(0), node_c->GetInDataAnchor(1));
  GraphUtils::AddEdge(node_c->GetOutDataAnchor(0), node_d->GetInDataAnchor(0));
  GraphUtils::AddEdge(node_c0->GetOutDataAnchor(0), node_d->GetInDataAnchor(1));
  ge::NamedAttrs aipp_attr;
  int64_t val_i = 2;
  AippSetAttrValue(aipp_attr, std::get<0>(kAippKey[0]), val_i);
  AippSetAttrValue(aipp_attr, std::get<0>(kAippKey[1]), val_i);
  AippSetAttrValue(aipp_attr, std::get<0>(kAippKey[2]), val_i);
  AippSetAttrValue(aipp_attr, std::get<0>(kAippKey[3]), val_i);
  float val_f = 2.2;
  AippSetAttrValue(aipp_attr, std::get<1>(kAippKey[0]), val_f);
  AippSetAttrValue(aipp_attr, std::get<1>(kAippKey[1]), val_f);
  AippSetAttrValue(aipp_attr, std::get<1>(kAippKey[2]), val_f);
  AippSetAttrValue(aipp_attr, std::get<1>(kAippKey[3]), val_f);
  float tmp = 2.0;
  AippSetAttrValue(aipp_attr, std::get<2>(kAippKey[0]), tmp);
  AippSetAttrValue(aipp_attr, std::get<2>(kAippKey[1]), tmp);
  AippSetAttrValue(aipp_attr, std::get<2>(kAippKey[2]), tmp);
  AippSetAttrValue(aipp_attr, std::get<2>(kAippKey[3]), tmp);
  (void)ge::AttrUtils::SetNamedAttrs(node_0->GetOpDesc(), ge::ATTR_NAME_AIPP, aipp_attr);

  (void) ge::AttrUtils::SetInt(node_c->GetOpDesc(), ATTR_NAME_GROUPS, 1);
  Configuration::Instance(AI_CORE_NAME).SetEnableSmallChannel(true);
  Configuration::Instance(AI_CORE_NAME).enable_first_layer_quantization_ = true;
  (void)ge::AttrUtils::SetBool(node_c->GetOpDesc(), IS_FIRST_LAYER_CONV_FOR_OP, true);
  Conv2DQuantProcessFusionPass pass1;
  vector<GraphPass*> passes = {&pass1};
  PlatformUtils::Instance().soc_version_ = "Ascend310B1";
  Status status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
  EXPECT_EQ(fe::SUCCESS, status);
  PlatformUtils::Instance().soc_version_ = "Ascend310P3";
  status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
  EXPECT_EQ(fe::SUCCESS, status);
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V220);
  status = PassManager::Run(*graph, passes, ops_kernel_info_store_);
  EXPECT_EQ(fe::SUCCESS, status);
  EXPECT_EQ(pass1.aipp_with_first_conv_type_, AIPPFirstConvType::NONE_TYPE);
}
