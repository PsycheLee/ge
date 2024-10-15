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
#include "common/util/op_info_util.h"
#include "common/platform_utils.h"
#include "common/configuration.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/requant_fusion_pass/v100_requant_fusion_pass.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/requant_fusion_pass/v200_requant_fusion_pass.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/requant_fusion_pass/v100_not_requant_fusion_pass.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/requant_fusion_pass/v200_not_requant_fusion_pass.h"
#undef protected
#undef private

using namespace std;
using namespace fe;

static const char *RELU2 = "Relu";
static const char *RELUGRAD = "ReluGrad";
static const char *ATTR_REQUANTED  = "_requanted";
static const char *ATTR_SCALE      = "scale";
static const string OP_CONST        = "Const";
static const string OP_CONV2D        = "Conv2D";
const static std::string QUANT_BIAS_OPTIMIZATION = "QuantBiasOptimization";

class STEST_fusion_engine_requant_fusion_pass : public testing::Test {
protected:
  void SetUp() {}
  void TearDown() {}

  ge::NodePtr AddNode(ge::ComputeGraphPtr graph, const string &name, const string &type,
                      int32_t out_anchors_num = 1, int32_t in_anchors_num = 1) {
    ge::GeTensorDesc tensor_desc;
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(name, type);
    for (int32_t i = 0; i < out_anchors_num; i++) {
      opdesc->AddOutputDesc(tensor_desc);
    }
    for (int32_t i = 0; i < in_anchors_num; i++) {
      opdesc->AddInputDesc(tensor_desc);
    }
    ge::NodePtr node = graph->AddNode(opdesc);
    return node;
  }
  ge::NodePtr AddNodeAligned(ge::ComputeGraphPtr graph, const string &name, const string &type,
                      int32_t out_anchors_num = 1, int32_t in_anchors_num = 1) {
    ge::GeTensorDesc tensor_desc(ge::GeShape({16, 32, 16, 16}), ge::FORMAT_NCHW, ge::DT_FLOAT);
    tensor_desc.SetOriginFormat(ge::FORMAT_NCHW);
    tensor_desc.SetOriginShape(ge::GeShape({16, 32, 16, 16}));
    tensor_desc.SetOriginDataType(ge::DT_FLOAT);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(name, type);
    for (int32_t i = 0; i < out_anchors_num; i++) {
      opdesc->AddOutputDesc(tensor_desc);
    }
    for (int32_t i = 0; i < in_anchors_num; i++) {
      opdesc->AddInputDesc(tensor_desc);
    }
    ge::NodePtr node = graph->AddNode(opdesc);
    return node;
  }

  ge::NodePtr AddNodeONE(ge::ComputeGraphPtr graph, const string &name, const string &type,
                      int32_t out_anchors_num = 1, int32_t in_anchors_num = 1) {
    ge::GeTensorDesc tensor_desc(ge::GeShape({1}), ge::FORMAT_NCHW, ge::DT_FLOAT);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(name, type);
    for (int32_t i = 0; i < out_anchors_num; i++) {
      opdesc->AddOutputDesc(tensor_desc);
    }
    for (int32_t i = 0; i < in_anchors_num; i++) {
      opdesc->AddInputDesc(tensor_desc);
    }
    ge::NodePtr node = graph->AddNode(opdesc);
    return node;
  }

  void SetWeightsFloat(ge::NodePtr node, float w) {
    float data[] = {w, w, w, w, w, w, w};
    ge::GeTensorDesc tensor_desc(ge::GeShape({7}), ge::FORMAT_NCHW, ge::DT_FLOAT);
    ge::GeTensorPtr tensor = std::make_shared<ge::GeTensor>(tensor_desc, (uint8_t *) data, sizeof(data));
    vector<ge::GeTensorPtr> weights = {tensor};
    ge::OpDescUtils::SetWeights(node, weights);
    return;
  }

  void SetWeightsUint64(ge::NodePtr node, uint64_t w) {
    uint64_t data[] = {w};
    ge::GeTensorDesc tensor_desc(ge::GeShape({1}), ge::FORMAT_NCHW, ge::DT_UINT64);
    ge::GeTensorPtr tensor = std::make_shared<ge::GeTensor>(tensor_desc, (uint8_t *) data, sizeof(data));
    vector<ge::GeTensorPtr> weights = {tensor};
    ge::OpDescUtils::SetWeights(node, weights);
    return;
  }

  ge::NodePtr AddConst2NodeInt8(ge::ComputeGraphPtr graph, ge::NodePtr &node,
                                int32_t in_anchor_index, int8_t value = 0) {
    static uint32_t newname_id = 0;
    int8_t data[] = {value};
    ge::NodePtr const_node = AddNode(graph, "Const" + std::to_string(newname_id), OP_CONST, 1, 0);
    ge::GeTensorDesc tensor_desc(ge::GeShape({1,1,1,1}), ge::FORMAT_NCHW, ge::DT_FLOAT);
    ge::GeTensor tensor(tensor_desc, (uint8_t *) data, sizeof(data));
    ge::AttrUtils::SetTensor(const_node->GetOpDesc(), "value", tensor);

    ge::GraphUtils::AddEdge(const_node->GetOutDataAnchor(0), node->GetInDataAnchor(in_anchor_index));
    newname_id++;
    return node;
  }
  ge::NodePtr AddConst2NodeInt32(ge::ComputeGraphPtr graph, ge::NodePtr &node,
                                int32_t in_anchor_index, int32_t value = 0) {
    static uint32_t newname_id = 0;
    int32_t data[] = {value};
    ge::NodePtr const_node = AddNode(graph, "Const" + std::to_string(newname_id), OP_CONST, 1, 0);
    ge::GeTensorDesc tensor_desc;
    ge::GeTensor tensor(tensor_desc, (uint8_t *) data, sizeof(data));
    ge::AttrUtils::SetTensor(const_node->GetOpDesc(), "value", tensor);

    ge::GraphUtils::AddEdge(const_node->GetOutDataAnchor(0), node->GetInDataAnchor(in_anchor_index));
    newname_id++;
    return node;
  }

  ge::ComputeGraphPtr CreateSucessGraph() {
    ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>("test_graph");

    ge::NodePtr data       = AddNode(graph, "data", "Data");
    ge::NodePtr conv       = AddNode(graph, "conv", OP_CONV2D, 1, 3);
    ge::NodePtr host_op    = AddNode(graph, "host", QUANT_BIAS_OPTIMIZATION);
    ge::NodePtr dequant    = AddNode(graph, "dequant0", ASCEND_DEQUANT);
    ge::NodePtr relu2_node = AddNode(graph, RELU2, RELU2);
    ge::NodePtr quant      = AddNode(graph, "quant0", ASCEND_QUANT);
    ge::GraphUtils::AddEdge(data->GetOutDataAnchor(0), conv->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(host_op->GetOutDataAnchor(0), conv->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(conv->GetOutDataAnchor(0), dequant->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant->GetOutDataAnchor(0), relu2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(relu2_node->GetOutDataAnchor(0), quant->GetInDataAnchor(0));
    AddConst2NodeInt8(graph, conv, 1);
    AddConst2NodeInt32(graph, host_op, 0);
    SetWeightsUint64(dequant, 0.2);
    ge::AttrUtils::SetFloat(quant->GetOpDesc(), ATTR_SCALE, 0.1);

    return graph;
  }

  ge::ComputeGraphPtr CreateFailGraph() {
    ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>("test_graph");

    ge::NodePtr data       = AddNode(graph, "data", "Data");
    ge::NodePtr const1     = AddNode(graph, "const1", "Const");
    ge::NodePtr conv       = AddNode(graph, "conv", OP_CONV2D, 1, 3);
    ge::NodePtr host_op    = AddNode(graph, "host", "undefined");
    ge::NodePtr dequant    = AddNode(graph, "dequant0", ASCEND_DEQUANT);
    ge::NodePtr relu2_node = AddNode(graph, RELU2, RELU2);
    ge::NodePtr quant      = AddNode(graph, "quant0", ASCEND_QUANT);
    ge::GraphUtils::AddEdge(data->GetOutDataAnchor(0), conv->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(const1->GetOutDataAnchor(0), conv->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(host_op->GetOutDataAnchor(0), conv->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(conv->GetOutDataAnchor(0), dequant->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant->GetOutDataAnchor(0), relu2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(relu2_node->GetOutDataAnchor(0), quant->GetInDataAnchor(0));
    AddConst2NodeInt8(graph, conv, 1);
    AddConst2NodeInt32(graph, host_op, 0);
    SetWeightsUint64(dequant, 0.2);
    ge::AttrUtils::SetFloat(quant->GetOpDesc(), ATTR_SCALE, 0.1);
    ge::AttrUtils::SetStr(dequant->GetOpDesc(), "quant_mode", "quant_high_performance");
    return graph;
  }

  ge::ComputeGraphPtr CreateSucessGraphPattern1() {

    Status ret;
    ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>("test_graph");

    ge::NodePtr data       = AddNode(graph, "data", "Data");
    ge::NodePtr conv       = AddNode(graph, "conv", OP_CONV2D, 1, 3);
    ge::NodePtr conv1       = AddNode(graph, "conv1", OP_CONV2D, 1, 3);
    ge::NodePtr host_op    = AddNode(graph, "host", QUANT_BIAS_OPTIMIZATION);
    ge::NodePtr host_op1    = AddNode(graph, "host1", QUANT_BIAS_OPTIMIZATION);
    ge::NodePtr dequant0   = AddNode(graph, "dequant0", ASCEND_DEQUANT);
    ge::NodePtr relu0      = AddNode(graph, "relu0", RELU2);
    ge::NodePtr dequant1   = AddNode(graph, "dequant1", ASCEND_DEQUANT);
    ge::NodePtr relu1      = AddNode(graph, "relu1", RELU2);
    ge::NodePtr concat     = AddNode(graph, "concat0", "ConcatD", 1, 2);
    ge::NodePtr quant      = AddNode(graph, "quant0", ASCEND_QUANT);
    AddConst2NodeInt8(graph, conv, 1);
    AddConst2NodeInt32(graph, host_op, 0);
    AddConst2NodeInt8(graph, conv1, 1);
    AddConst2NodeInt32(graph, host_op1, 0);
    SetWeightsUint64(dequant0, 0.2);
    SetWeightsUint64(dequant1, 0.000001);
    ge::AttrUtils::SetFloat(quant->GetOpDesc(), ATTR_SCALE, 0.1);

    ge::GraphUtils::AddEdge(data->GetOutDataAnchor(0), conv->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(host_op->GetOutDataAnchor(0), conv->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(conv->GetOutDataAnchor(0), dequant0->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant0->GetOutDataAnchor(0), relu0->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(relu0->GetOutDataAnchor(0), concat->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(data->GetOutDataAnchor(0), conv1->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(host_op1->GetOutDataAnchor(0), conv1->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(conv1->GetOutDataAnchor(0), dequant1->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant1->GetOutDataAnchor(0), relu1->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(relu1->GetOutDataAnchor(0), concat->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(concat->GetOutDataAnchor(0), quant->GetInDataAnchor(0));

    return graph;
  }

  ge::ComputeGraphPtr CreateSucessGraphPattern2() {

    Status ret;
    ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>("test_graph");

    ge::NodePtr data       = AddNode(graph, "data", "Data");
    ge::NodePtr conv       = AddNode(graph, "conv", OP_CONV2D, 1, 3);
    ge::NodePtr conv1       = AddNode(graph, "conv1", OP_CONV2D, 1, 3);
    ge::NodePtr host_op    = AddNode(graph, "host", QUANT_BIAS_OPTIMIZATION);
    ge::NodePtr host_op1    = AddNode(graph, "host1", QUANT_BIAS_OPTIMIZATION);
    ge::NodePtr dequant0   = AddNode(graph, "dequant0", ASCEND_DEQUANT);
    ge::NodePtr relu0      = AddNode(graph, "relu0", RELU2);
    ge::NodePtr dequant1   = AddNode(graph, "dequant1", ASCEND_DEQUANT);
    ge::NodePtr relu1      = AddNode(graph, "relu1", RELU2);
    ge::NodePtr concat     = AddNode(graph, "concat0", "ConcatD", 1, 2);
    ge::NodePtr quant      = AddNode(graph, "quant0", ASCEND_QUANT);
    AddConst2NodeInt8(graph, conv, 1);
    AddConst2NodeInt32(graph, host_op, 0);
    AddConst2NodeInt8(graph, conv1, 1);
    AddConst2NodeInt32(graph, host_op1, 0);
    SetWeightsUint64(dequant0, 0.2);
    SetWeightsUint64(dequant1, 0.000001);
    ge::AttrUtils::SetFloat(quant->GetOpDesc(), ATTR_SCALE, 0.1);
    ge::AttrUtils::SetFloat(quant->GetOpDesc(), "offset", 1.0);
    ge::AttrUtils::SetBool(dequant0->GetOpDesc(), "_need_delrelu_of_dequant", true);
    ge::AttrUtils::SetBool(dequant0->GetOpDesc(), "_need_delrelu_of_dequant", true);

    ge::GraphUtils::AddEdge(data->GetOutDataAnchor(0), conv->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(host_op->GetOutDataAnchor(0), conv->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(conv->GetOutDataAnchor(0), dequant0->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant0->GetOutDataAnchor(0), relu0->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(relu0->GetOutDataAnchor(0), concat->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(data->GetOutDataAnchor(0), conv1->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(host_op1->GetOutDataAnchor(0), conv1->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(conv1->GetOutDataAnchor(0), dequant1->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant1->GetOutDataAnchor(0), relu1->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(relu1->GetOutDataAnchor(0), concat->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(concat->GetOutDataAnchor(0), quant->GetInDataAnchor(0));

    return graph;
  }

  ge::ComputeGraphPtr CreateSucessGraphPattern1WithInt4(int relu_num, bool front_relu) {
    ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>("test_graph");
    ge::NodePtr data       = AddNode(graph, "data", "Data");
    ge::NodePtr conv       = AddNode(graph, "conv", OP_CONV2D, 1, 3);
    ge::NodePtr host_op    = AddNode(graph, "host", QUANT_BIAS_OPTIMIZATION);
    ge::NodePtr conv1       = AddNode(graph, "conv1", OP_CONV2D, 1, 3);
    ge::NodePtr host_op1    = AddNode(graph, "host1", QUANT_BIAS_OPTIMIZATION);
    ge::NodePtr conv2       = AddNode(graph, "conv2", OP_CONV2D, 1, 3);
    ge::NodePtr host_op2    = AddNode(graph, "host2", QUANT_BIAS_OPTIMIZATION);
    ge::NodePtr relu0;
    ge::NodePtr relu1;
    ge::NodePtr relu2;

    ge::NodePtr dequant0   = AddNode(graph, "dequant0", ASCEND_DEQUANT);
    ge::NodePtr dequant1   = AddNode(graph, "dequant1", ASCEND_DEQUANT);
    ge::NodePtr dequant2   = AddNode(graph, "dequant2", ASCEND_DEQUANT);
    ge::NodePtr concat     = AddNode(graph, "concat0", "ConcatD", 1, 3);
    ge::NodePtr quant      = AddNode(graph, "quant0", ASCEND_QUANT);

    if (relu_num == 1) {
      relu0      = AddNode(graph, "relu0", RELU2, 1, 3);
    }

    if (relu_num == 3) {
      relu0      = AddNode(graph, "relu0", RELU2);
      relu1      = AddNode(graph, "relu1", RELU2);
      relu2      = AddNode(graph, "relu2", RELU2);
    }

    //add descriptor
    auto quant_out_desc = quant->GetOpDesc()->MutableOutputDesc(0);
    quant_out_desc->SetOriginDataType(ge::DT_INT4);
    quant_out_desc->SetDataType(ge::DT_INT4);
    auto conv_in_desc0 = conv->GetOpDesc()->MutableInputDesc(0);
    conv_in_desc0->SetOriginDataType(ge::DT_INT4);
    conv_in_desc0->SetDataType(ge::DT_INT4);
    auto conv_in_desc1 = conv->GetOpDesc()->MutableInputDesc(1);
    conv_in_desc1->SetOriginDataType(ge::DT_INT4);
    conv_in_desc1->SetDataType(ge::DT_INT4);

    ge::GraphUtils::AddEdge(data->GetOutDataAnchor(0), conv->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(host_op->GetOutDataAnchor(0), conv->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(conv->GetOutDataAnchor(0), dequant0->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(data->GetOutDataAnchor(0), conv1->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(host_op1->GetOutDataAnchor(0), conv1->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(conv1->GetOutDataAnchor(0), dequant1->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(data->GetOutDataAnchor(0), conv2->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(host_op2->GetOutDataAnchor(0), conv2->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(conv2->GetOutDataAnchor(0), dequant2->GetInDataAnchor(0));
    AddConst2NodeInt8(graph, conv, 1);
    AddConst2NodeInt32(graph, host_op, 0);
    AddConst2NodeInt8(graph, conv1, 1);
    AddConst2NodeInt32(graph, host_op1, 0);
    AddConst2NodeInt8(graph, conv2, 1);
    AddConst2NodeInt32(graph, host_op2, 0);
    SetWeightsUint64(dequant0, 0.2);
    SetWeightsUint64(dequant1, 0.000001);
    SetWeightsUint64(dequant2, 0.000001);
    ge::AttrUtils::SetFloat(quant->GetOpDesc(), ATTR_SCALE, 0.1);

    if (front_relu) {
      if (relu_num == 1) {
        ge::GraphUtils::AddEdge(dequant0->GetOutDataAnchor(0), concat->GetInDataAnchor(0));
        ge::GraphUtils::AddEdge(dequant1->GetOutDataAnchor(0), relu0->GetInDataAnchor(0));
        ge::GraphUtils::AddEdge(relu0->GetOutDataAnchor(0), concat->GetInDataAnchor(1));
        ge::GraphUtils::AddEdge(dequant2->GetOutDataAnchor(0), concat->GetInDataAnchor(2));
      }
      if (relu_num == 3) {
        ge::GraphUtils::AddEdge(dequant0->GetOutDataAnchor(0), relu0->GetInDataAnchor(0));
        ge::GraphUtils::AddEdge(dequant1->GetOutDataAnchor(0), relu1->GetInDataAnchor(0));
        ge::GraphUtils::AddEdge(dequant2->GetOutDataAnchor(0), relu2->GetInDataAnchor(0));
        ge::GraphUtils::AddEdge(relu0->GetOutDataAnchor(0), concat->GetInDataAnchor(0));
        ge::GraphUtils::AddEdge(relu1->GetOutDataAnchor(0), concat->GetInDataAnchor(1));
        ge::GraphUtils::AddEdge(relu2->GetOutDataAnchor(0), concat->GetInDataAnchor(2));
      }
      ge::GraphUtils::AddEdge(concat->GetOutDataAnchor(0), quant->GetInDataAnchor(0));
    } else {
      if (relu_num == 0) {
        ge::GraphUtils::AddEdge(dequant0->GetOutDataAnchor(0), concat->GetInDataAnchor(0));
        ge::GraphUtils::AddEdge(dequant1->GetOutDataAnchor(0), concat->GetInDataAnchor(1));
        ge::GraphUtils::AddEdge(dequant2->GetOutDataAnchor(0), concat->GetInDataAnchor(2));
        ge::GraphUtils::AddEdge(concat->GetOutDataAnchor(0), quant->GetInDataAnchor(0));
      } else {
        ge::GraphUtils::AddEdge(dequant0->GetOutDataAnchor(0), concat->GetInDataAnchor(0));
        ge::GraphUtils::AddEdge(dequant1->GetOutDataAnchor(0), concat->GetInDataAnchor(1));
        ge::GraphUtils::AddEdge(dequant2->GetOutDataAnchor(0), concat->GetInDataAnchor(2));
        ge::GraphUtils::AddEdge(concat->GetOutDataAnchor(0), relu0->GetInDataAnchor(0));
        ge::GraphUtils::AddEdge(relu0->GetOutDataAnchor(0), quant->GetInDataAnchor(0));
      }
    }

    return graph;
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

  ge::ComputeGraphPtr CreateSucessGraphNotRequantV200() {
    ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>("test_graph");

    ge::NodePtr data    = AddNode(graph, "data", "DATA");
    ge::NodePtr dequant    = AddNode(graph, "dequant0", ASCEND_DEQUANT);
    ge::NodePtr relu2_node = AddNode(graph, RELU2, RELU2);
    ge::GraphUtils::AddEdge(data->GetOutDataAnchor(0), dequant->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant->GetOutDataAnchor(0), relu2_node->GetInDataAnchor(0));
    SetWeightsUint64(dequant, 0.2);
    return graph;
  }

  static void check_result(const ge::ComputeGraphPtr graph, int value)
  {

    printf("start to check requant fusion result...\n");

    bool ret;
    int attr_value = 0;

    for(ge::NodePtr node : graph->GetAllNodes()) {

      if (node->GetType() == ASCEND_DEQUANT || node->GetType() == ASCEND_QUANT){
        ret = ge::AttrUtils::GetInt(node->GetOpDesc(), ATTR_REQUANTED, attr_value);
        EXPECT_EQ(true, ret);
        EXPECT_EQ(value, attr_value);
      }
    }

    return;
  }

  static void check_relu_flag(const ge::ComputeGraphPtr graph, vector<bool> has_relu)
  {
    printf("start to check requant graph result...\n");

    bool ret;
    bool relu_flag = false;
    int idx = 0;

    for(ge::NodePtr node : graph->GetAllNodes()) {
      if (node->GetType() == ASCEND_DEQUANT){
        ret = ge::AttrUtils::GetBool(node->GetOpDesc(), "relu_flag", relu_flag);
        EXPECT_EQ(true, ret);
        EXPECT_EQ(has_relu[idx], relu_flag);
        idx++;
      }
    }
    return;
  }

};

TEST_F(STEST_fusion_engine_requant_fusion_pass, requant_pattern0_success) {

  ge::ComputeGraphPtr graph = CreateSucessGraph();

  DumpGraph(graph, "before requant pattern0 fusion");

  fe::V100RequantFusionPass pass;
  vector<fe::GraphPass *> passes = {&pass};
  Status status = fe::PassManager::Run(*graph, passes);

  DumpGraph(graph, "after requant pattern0 fusion");

  EXPECT_EQ(fe::SUCCESS, status);
  check_result(graph, 1);
}

TEST_F(STEST_fusion_engine_requant_fusion_pass, requant_pattern1_success) {

  ge::ComputeGraphPtr graph = CreateSucessGraphPattern1();

  DumpGraph(graph, "before requant pattern1 fusion");

  fe::V100RequantFusionPass pass;
  vector<fe::GraphPass *> passes = {&pass};
  Status status = fe::PassManager::Run(*graph, passes);

  DumpGraph(graph, "after requant pattern1 fusion");

  EXPECT_EQ(fe::SUCCESS, status);
  check_result(graph, 1);
}

TEST_F(STEST_fusion_engine_requant_fusion_pass, not_requant_pattern0_success) {

  ge::ComputeGraphPtr graph = CreateSucessGraph();

  DumpGraph(graph, "before notrequant pattern0 fusion");

  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V100);

  fe::V100NotRequantFusionPass pass;
  vector<fe::GraphPass *> passes = {&pass};
  Status status = fe::PassManager::Run(*graph, passes);

  EXPECT_EQ(fe::SUCCESS, status);
  check_result(graph, 0);
}

TEST_F(STEST_fusion_engine_requant_fusion_pass, requant_pattern0_V200_success) {

  ge::ComputeGraphPtr graph = CreateSucessGraph();

  DumpGraph(graph, "before requant pattern0 fusion");

  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V200);

  fe::V200RequantFusionPass pass;
  vector<fe::GraphPass *> passes = {&pass};
  Status status = fe::PassManager::Run(*graph, passes);

  DumpGraph(graph, "after requant pattern0 fusion");

  EXPECT_EQ(fe::SUCCESS, status);
  check_result(graph, 1);
}

TEST_F(STEST_fusion_engine_requant_fusion_pass, requant_pattern0_V200_fail) {

  ge::ComputeGraphPtr graph = CreateFailGraph();

  DumpGraph(graph, "before requant pattern0 fusion");

  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V200);

  fe::V200RequantFusionPass pass;
  vector<fe::GraphPass *> passes = {&pass};
  Status status = fe::PassManager::Run(*graph, passes);

  DumpGraph(graph, "after requant pattern0 fusion");

  EXPECT_EQ(fe::FAILED, status);
}

TEST_F(STEST_fusion_engine_requant_fusion_pass, requant_pattern1_V200_success) {

  ge::ComputeGraphPtr graph = CreateSucessGraphPattern1();

  DumpGraph(graph, "before requant pattern1 fusion");

  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V200);

  fe::V200RequantFusionPass pass;
  vector<fe::GraphPass *> passes = {&pass};
  Status status = fe::PassManager::Run(*graph, passes);

  DumpGraph(graph, "after requant pattern1 fusion");

  EXPECT_EQ(fe::SUCCESS, status);
  check_result(graph, 1);
}

TEST_F(STEST_fusion_engine_requant_fusion_pass, requant_pattern1_V200_not_changed) {
  ge::ComputeGraphPtr graph = CreateSucessGraphPattern2();

  DumpGraph(graph, "before requant pattern1 fusion");

  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V200);

  fe::V200RequantFusionPass pass;
  vector<fe::GraphPass *> passes = {&pass};
  Status status = fe::PassManager::Run(*graph, passes);

  DumpGraph(graph, "after requant pattern1 fusion");

  EXPECT_EQ(fe::NOT_CHANGED, status);
}

TEST_F(STEST_fusion_engine_requant_fusion_pass, not_requant_pattern0_V200_success) {

  ge::ComputeGraphPtr graph = CreateSucessGraphNotRequantV200();

  DumpGraph(graph, "before notrequant pattern0 fusion");

  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V200);

  fe::V200NotRequantFusionPass pass;
  vector<fe::GraphPass *> passes = {&pass};
  Status status = fe::PassManager::Run(*graph, passes);

  EXPECT_EQ(fe::SUCCESS, status);
  check_result(graph, 0);
}

TEST_F(STEST_fusion_engine_requant_fusion_pass, not_requant_pattern0_V200_not_changed) {
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>("test_graph");
  ge::NodePtr data_node = AddNode(graph, "data", "DATA");
  ge::NodePtr dequant_node = AddNode(graph, "dequant", ASCEND_DEQUANT);
  ge::NodePtr relu1_node = AddNode(graph, "relu1", RELU2);
  ge::NodePtr add_node = AddNode(graph, "add", "Add", 1, 2);
  ge::GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), dequant_node->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(dequant_node->GetOutDataAnchor(0), relu1_node->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(relu1_node->GetOutDataAnchor(0), add_node->GetInDataAnchor(0));
  (void)ge::AttrUtils::SetStr(dequant_node->GetOpDesc(), "quant_mode", "quant_high_performance");
  SetWeightsUint64(dequant_node, 0.2);
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V200);
  fe::V200NotRequantFusionPass pass;
  vector<fe::GraphPass *> passes = {&pass};
  Status status = fe::PassManager::Run(*graph, passes);
  EXPECT_EQ(fe::NOT_CHANGED, status);
}

TEST_F(STEST_fusion_engine_requant_fusion_pass, deal_with_cube_nodes_success) {
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V200);
  ge::ComputeGraphPtr graph = CreateSucessGraph();
  ge::NodePtr node_ = graph->FindNode("conv");
  vector<ge::NodePtr> cube_nodes;
  cube_nodes.push_back(node_);
  bool del_bias_flag = true;
  bool no_bias_s9_flag = false;
  fe::V200RequantFusionPass pass;
  pass.DealWithCubeNodes(*graph, cube_nodes, del_bias_flag, no_bias_s9_flag);
  EXPECT_EQ(del_bias_flag, true);
}

TEST_F(STEST_fusion_engine_requant_fusion_pass, requant_pattern1_success_single_quant_with_int4_v200) {
  ge::ComputeGraphPtr graph = CreateSucessGraphPattern1WithInt4(1, true);
  DumpGraph(graph, "before requant pattern1 fusion");
  ge::GraphUtils::DumpGEGraphToOnnx(*graph, "requant_pattern1_success_single_quant_with_int4_v200_before");
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V200);
  fe::V100RequantFusionPass pass;
  vector<fe::GraphPass *> passes = {&pass};
  Status status = fe::PassManager::Run(*graph, passes);
  DumpGraph(graph, "after requant pattern1 fusion");
  ge::GraphUtils::DumpGEGraphToOnnx(*graph, "requant_pattern1_success_single_quant_with_int4_v200_after");
  EXPECT_EQ(fe::SUCCESS, status);
  check_result(graph, 1);
  vector<bool> has_relu = {false, true};
  // todo need repair: check_relu_flag(graph, has_relu);
}

TEST_F(STEST_fusion_engine_requant_fusion_pass, requant_pattern1_notchanged_single_quant_with_int4_v200) {
  ge::ComputeGraphPtr graph = CreateSucessGraphPattern1WithInt4(1, true);
  DumpGraph(graph, "before requant pattern1 fusion");
  ge::GraphUtils::DumpGEGraphToOnnx(*graph, "requant_pattern1_notchanged_single_quant_with_int4_v200_before");
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V200);
  fe::V200RequantFusionPass pass;
  vector<fe::GraphPass *> passes = {&pass};
  Status status = fe::PassManager::Run(*graph, passes);
  ge::GraphUtils::DumpGEGraphToOnnx(*graph, "requant_pattern1_notchanged_single_quant_with_int4_v200_after");
  DumpGraph(graph, "after requant pattern1 fusion");
  EXPECT_EQ(fe::NOT_CHANGED, status);
}

TEST_F(STEST_fusion_engine_requant_fusion_pass, get_biase_value_success) {
    ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>("test_graph");
    ge::NodePtr data       = AddNode(graph, "data", "Data");
    ge::NodePtr conv       = AddNode(graph, "conv", OP_CONV2D, 1, 3);
    ge::NodePtr host_op    = AddNode(graph, "host", QUANT_BIAS_OPTIMIZATION);
    ge::NodePtr conv1       = AddNode(graph, "conv1", OP_CONV2D, 1, 3);
    ge::NodePtr host_op1    = AddNode(graph, "host1", QUANT_BIAS_OPTIMIZATION);
    ge::NodePtr conv2       = AddNode(graph, "conv2", OP_CONV2D, 1, 3);
    ge::NodePtr host_op2    = AddNode(graph, "host2", QUANT_BIAS_OPTIMIZATION);
    ge::NodePtr dequant   = AddNodeAligned(graph, "dequant", ASCEND_DEQUANT);
    ge::NodePtr concat     = AddNodeAligned(graph, "concat0", "Concat", 1, 3);
    ge::NodePtr quant      = AddNodeAligned(graph, "quant0", ASCEND_QUANT);
    ge::NodePtr weight     = AddNodeONE(graph, "weight", CONSTANT);


    ge::GraphUtils::AddEdge(concat->GetOutDataAnchor(0), dequant->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(conv1->GetOutDataAnchor(0), concat->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(conv2->GetOutDataAnchor(0), concat->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(data->GetOutDataAnchor(0), conv1->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(weight->GetOutDataAnchor(0), conv1->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(host_op1->GetOutDataAnchor(0), conv1->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(data->GetOutDataAnchor(0), conv2->GetInDataAnchor(0));

    ge::AttrUtils::SetInt(concat->GetOpDesc(), "concat_dim", 1);
    SetWeightsUint64(host_op1, 0.2);
    fe::V200RequantFusionPass pass;
    vector<ge::NodePtr> cube_nodes;
    vector<int32_t> bias_value;
    int32_t bias_size = 0;
    bool del_bias_flag = true;
    Status ret = pass.GetBiasValue(dequant, STR_QUANT_HIGH_PERFORMANCE, cube_nodes, bias_size, del_bias_flag, bias_value);
    EXPECT_EQ(fe::SUCCESS, ret);
}

TEST_F(STEST_fusion_engine_requant_fusion_pass, get_biase_value_success2) {
    ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>("test_graph");
    ge::NodePtr data       = AddNode(graph, "data", "Data");
    ge::NodePtr conv       = AddNode(graph, "conv", OP_CONV2D, 1, 3);
    ge::NodePtr host_op    = AddNode(graph, "host", QUANT_BIAS_OPTIMIZATION);
    ge::NodePtr conv1       = AddNode(graph, "conv1", OP_CONV2D, 1, 3);
    ge::NodePtr host_op1    = AddNode(graph, "host1", QUANT_BIAS_OPTIMIZATION);
    ge::NodePtr conv2       = AddNode(graph, "conv2", OP_CONV2D, 1, 3);
    ge::NodePtr host_op2    = AddNode(graph, "host2", QUANT_BIAS_OPTIMIZATION);
    ge::NodePtr dequant   = AddNodeAligned(graph, "dequant", ASCEND_DEQUANT);
    ge::NodePtr concat     = AddNodeAligned(graph, "concat0", "ConcatD", 1, 3);
    ge::NodePtr quant      = AddNodeAligned(graph, "quant0", ASCEND_QUANT);
    ge::NodePtr weight     = AddNodeONE(graph, "weight", CONSTANT);


    ge::GraphUtils::AddEdge(concat->GetOutDataAnchor(0), dequant->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(conv1->GetOutDataAnchor(0), concat->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(conv2->GetOutDataAnchor(0), concat->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(weight->GetOutDataAnchor(0), concat->GetInDataAnchor(2));
     ge::GraphUtils::AddEdge(data->GetOutDataAnchor(0), conv1->GetInDataAnchor(3));

    ge::AttrUtils::SetInt(concat->GetOpDesc(), "concat_dim", 1);
    SetWeightsUint64(weight, 0.2);
    fe::V200RequantFusionPass pass;
    vector<ge::NodePtr> cube_nodes;
    vector<int32_t> bias_value;
    int32_t bias_size = 0;
    bool del_bias_flag = true;
    Status ret = pass.GetBiasValue(dequant, STR_QUANT_HIGH_PERFORMANCE, cube_nodes, bias_size, del_bias_flag, bias_value);
    EXPECT_EQ(fe::SUCCESS, ret);
}
