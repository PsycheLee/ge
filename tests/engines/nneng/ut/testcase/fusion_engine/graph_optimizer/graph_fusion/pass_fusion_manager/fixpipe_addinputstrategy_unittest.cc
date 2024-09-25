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
#include <map>
#include <memory>
#include <string>
#include <vector>

#define protected public
#define prviate public
#include "common/fe_utils.h"
#include "common/math_util.h"
#include "common/fe_fp16_t.h"
#include "pass_manager.h"
#include "common/util/op_info_util.h"
#include "graph/anchor.h"
#include "graph/compute_graph.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/node.h"
#include "graph/range_vistor.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/fixpipe_addinputstrategy.h"
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/fixpipe_common.h"
#include "platform/platform_info.h"
#undef protected
#undef private
using namespace std;
using namespace ge;
using namespace fe;
namespace fe {
const std::string GRAPH_NAME = "test_graph";
const std::string ATTR_OFFSET = "offset";
const std::string ATTR_SCALE = "scale";

class fixpipe_addinputstrategy_ut : public testing::Test {
 public:
 protected:
  void SetUp() {}
  void TearDown() {}
  static void DumpTestGraph(ge::ComputeGraphPtr graph) {
    std::cout << "fixpipe_test : graph_name = " << graph->GetName() << std::endl;
    for (const auto &node : graph->GetAllNodes()) {
      std::cout << "fixpipe_test : node name  = " << node->GetName() << " type = " << node->GetType() << std::endl;
      for (const auto &anchor : node->GetAllOutDataAnchors()) {
        for (const auto &peer_in_anchor : anchor->GetPeerInDataAnchors()) {
          if (peer_in_anchor != nullptr && peer_in_anchor->GetOwnerNode() != nullptr) {
            std::cout << "fixpipe_test : node name  = " << node->GetName() << " type = " << node->GetType()
                      << " outdatanode name = " << peer_in_anchor->GetOwnerNode()->GetName()
                      << " type = " << peer_in_anchor->GetOwnerNode()->GetType() << std::endl;
          }
        }
      }
    }
  }
  static void CreateEdges(ge::NodePtr inputnode, ge::NodePtr outnode, size_t out_index, size_t in_index) {
    if (inputnode->GetOutDataAnchor(out_index) == nullptr) {
      std::cout << "fixpipe_test :inputnode outdataanchor = null" << std::endl;
      return;
    }
    if (outnode->GetInDataAnchor(in_index) == nullptr) {
      std::cout << "fixpipe_test :outputnode indataanchor = null" << std::endl;
      return;
    }
    if (inputnode->GetOutControlAnchor() == nullptr) {
      std::cout << "fixpipe_test :inputnode outcontrolanchor = null" << std::endl;
      return;
    }
    if (outnode->GetInControlAnchor() == nullptr) {
      std::cout << "fixpipe_test :inputnode incontrolanchor = null" << std::endl;
      return;
    }
    ge::GraphUtils::AddEdge(inputnode->GetOutDataAnchor(  out_index), outnode->GetInDataAnchor(in_index));
    ge::GraphUtils::AddEdge(inputnode->GetOutControlAnchor(), outnode->GetInControlAnchor());
  }

  static ge::NodePtr CreateConstNode(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT);
    ge::GeTensorPtr dequant_input = std::make_shared<ge::GeTensor>();
    std::vector<float> inputv01;
    for (int i = 0; i != 3; i++) {
      for (int j = 0; j != 4; j++) {
        for (int k = 0; k != 5; k++) {
          for (int m = 0; m != 6; m++) {
            float dst = i * j * k * m;
            inputv01.push_back(dst);
          }
        }
      }
    }
    std::cout << "fixpipe_test inputv01 size = " << inputv01.size() << std::endl;
    dequant_input->SetData(reinterpret_cast<uint8_t *>(inputv01.data()), 1440);
    ge::OpDescPtr const_opdesc = std::make_shared<ge::OpDesc>(opname, "Const");
    ge::AttrUtils::SetTensor(const_opdesc, ge::ATTR_NAME_WEIGHTS, dequant_input);
    const_opdesc->AddOutputDesc(const_tensor_desc);
    const_opdesc->AddInputDesc(const_tensor_desc);
    auto const_node = graph->AddNode(const_opdesc);
    return const_node;
  }

  static ge::NodePtr CreateFixpipeNode(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "FixPipe");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    return node;

  }
  static ge::NodePtr CreateDequantNode(ge::ComputeGraphPtr graph, std::string opname, bool hasattr = false,
                                       float scale = 0.0, float offset = 0.0) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
    ge::GeTensorPtr dequant_input = std::make_shared<ge::GeTensor>();
    std::vector<float> inputv01;
    for (int i = 0; i != 3; i++) {
      for (int j = 0; j != 4; j++) {
        for (int k = 0; k != 5; k++) {
          for (int m = 0; m != 6; m++) {
            float dst = i * j * k * m;
            inputv01.push_back(dst);
          }
        }
      }
    }
    std::cout << "fixpipe_test inputv01 size = " << inputv01.size() << std::endl;
    dequant_input->SetData(reinterpret_cast<uint8_t *>(inputv01.data()), 720);
    ge::OpDescPtr const_opdesc = std::make_shared<ge::OpDesc>(opname + "_constinput", "Const");
    ge::AttrUtils::SetTensor(const_opdesc, ge::ATTR_NAME_WEIGHTS, dequant_input);
    const_opdesc->AddOutputDesc(const_tensor_desc);
    const_opdesc->AddInputDesc(const_tensor_desc);
    auto const_node = graph->AddNode(const_opdesc);

    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "AscendDequant");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    if (hasattr) {
      ge::AttrUtils::SetFloat(opdesc, ATTR_OFFSET, offset);
      ge::AttrUtils::SetFloat(opdesc, ATTR_SCALE, scale);
    }
    CreateEdges(const_node, node, 0, 1);
    return node;
  }

  static ge::NodePtr CreateQuantNode(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "AscendQuant");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    float offset = 8.0;
    float scale = 4.0;
    ge::AttrUtils::SetFloat(opdesc, ATTR_OFFSET, offset);
    ge::AttrUtils::SetFloat(opdesc, ATTR_SCALE, scale);
    auto node = graph->AddNode(opdesc);
    return node;
  }

  static ge::NodePtr CreateRequantNode(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "AscendRequant");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    auto constnode = CreateConstNode(graph, opname + "_constinput");
    CreateEdges(constnode, node, 0, 1);
    return node;
  }

  static ge::NodePtr CreateCastNode(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "Cast");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    return node;
  }

  static ge::NodePtr CreateAntiQuantNode(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "AscendAntiQuant");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    float offset = 8.0;
    float scale = 4.0;
    ge::AttrUtils::SetFloat(opdesc, ATTR_OFFSET, offset);
    ge::AttrUtils::SetFloat(opdesc, ATTR_SCALE, scale);
    auto node = graph->AddNode(opdesc);
    auto constnode = CreateConstNode(graph, opname + "_inputconstnode");
    CreateEdges(constnode, node, 0, 0);
    return node;
  }

  static ge::NodePtr CreateAddNode(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "Add");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    auto inputnode = CreateAntiQuantNode(graph, opname + "_inputantinode");
    CreateEdges(inputnode, node, 0, 1);
    return node;
  }

  static ge::NodePtr CreateAdd2Node(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "Add");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    auto inputnode = CreateConstNode(graph, opname + "_inputconstnode");
    CreateEdges(inputnode, node, 0, 1);
    return node;
  }

  static ge::NodePtr CreateAdd3Node(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_FRACTAL_NZ, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "Add");
    const_tensor_desc.SetOriginFormat(ge::FORMAT_FRACTAL_NZ);
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    return node;
  }

  static ge::NodePtr CreateAdd4Node(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_FRACTAL_NZ, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "Add");
    const_tensor_desc.SetOriginFormat(ge::FORMAT_ND);
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    return node;
  }

  static ge::NodePtr CreateSubNode(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "Sub");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    auto inputnode = CreateAntiQuantNode(graph, opname + "_inputantinode");
    CreateEdges(inputnode, node, 0, 1);
    return node;
  }

  static ge::NodePtr CreateReluNode(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "Relu");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    return node;
  }

  static ge::NodePtr CreatePReluNode(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "PRelu");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    auto constnode = CreateConstNode(graph, opname + "_inputconstnode");
    CreateEdges(constnode, node, 0, 1);
    return node;
  }

  static ge::NodePtr CreateTanhNode(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "Tanh");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    auto constnode = CreateConstNode(graph, opname + "_inputconstnode");
    CreateEdges(constnode, node, 0, 1);
    return node;
  }

  static ge::NodePtr CreatePRelu2Node(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "PRelu");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    auto constnode = CreateConstNode(graph, opname + "_inputconstnode");
    CreateEdges(constnode, node, 0, 1);
    return node;
  }

  static ge::NodePtr CreatePRelu3Node(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "PRelu");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    //auto constnode = CreateConstNode(graph, opname + "_inputconstnode");
    //CreateEdges(constnode, node, 0, 1);
    return node;
  }

  static ge::NodePtr CreateLReluNode(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "LeakyRelu");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    float negative_slope = 8.0f;
    ge::AttrUtils::SetFloat(opdesc, "negative_slope", negative_slope);
    auto node = graph->AddNode(opdesc);
    return node;
  }

  static ge::NodePtr CreateRelu6Node(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "Relu6");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    return node;
  }

  static ge::NodePtr CreateTransFormNode(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_FRACTAL_NZ, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "TransData");
    opdesc->AddInputDesc(const_tensor_desc);
    const_tensor_desc.SetFormat(ge::FORMAT_ND);
    opdesc->AddOutputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    return node;
  }

  static ge::NodePtr CreateCubeNode(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "Conv2d");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    return node;
  }

  static ge::NodePtr CreateOtherNode(ge::ComputeGraphPtr graph, std::string opname) {
    ge::GeTensorDesc const_tensor_desc(GeShape({3, 4, 5, 6}), ge::FORMAT_NCHW, ge::DT_FLOAT16);
    ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>(opname, "MaxPool");
    opdesc->AddOutputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    opdesc->AddInputDesc(const_tensor_desc);
    auto node = graph->AddNode(opdesc);
    return node;
  }

  static ge::NodePtr CreateNodeSimpleFactorTemplate(ge::ComputeGraphPtr graph, std::string opname,
                                                    std::string opunittype) {
    if (opunittype == "A") {
      return CreateCubeNode(graph, opname);
    } else if (opunittype == "B") {
      return CreateDequantNode(graph, opname);
    } else if (opunittype == "C") {
      return CreateReluNode(graph, opname);
    } else if (opunittype == "D") {
      return CreateAddNode(graph, opname);
    } else if (opunittype == "E") {
      return CreateQuantNode(graph, opname);
    } else if (opunittype == "F") {
      return CreateTransFormNode(graph, opname);
    } else {
      return CreateOtherNode(graph, opname);
    }
  }
};

TEST_F(fixpipe_addinputstrategy_ut, IsScalar01) {
  FixPipeAddInputBase m_testpass{};
  ge::GeShape shape{};
  bool ret = m_testpass.IsScalar(shape);
  EXPECT_EQ(ret, true);
  ge::GeShape original_shape = GeShape({128, 12, 5, 6, 16});
  ret = m_testpass.IsScalar(original_shape);
  EXPECT_EQ(ret, false);
}

TEST_F(fixpipe_addinputstrategy_ut, CreateAndUpdateVectorMulsInput01) {
  FixPipeAddInputBase m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo prelu_node_info(prelu_node);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.CreateAndUpdateVectorMulsInput(*graph, funtcparam, dequant_node_info, prelu_node_info, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, CloneVectorInput01) {
  FixPipeAddInputBase m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo prelu_node_info(prelu_node);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.CloneVectorInput(*graph, prelu_node_info, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, CloneVectorInput02) {
  FixPipeAddInputBase m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePRelu2Node(graph, "prelu");
  prelu_node->GetOpDesc()->MutableInputDesc(1) = nullptr;
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo prelu_node_info(prelu_node);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  std::vector<ge::NodePtr> new_nodes;
  Status ret  = m_testpass.CloneVectorInput(*graph, prelu_node_info, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, CloneVectorInput03) {
  FixPipeAddInputBase m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePRelu3Node(graph, "prelu");
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo prelu_node_info(prelu_node);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.CloneVectorInput(*graph, prelu_node_info, funtcparam, new_nodes);
  EXPECT_EQ(ret, FAILED);
}

TEST_F(fixpipe_addinputstrategy_ut, CloneVectorInput04) {
  FixPipeAddInputBase m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePRelu2Node(graph, "prelu");
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo prelu_node_info(prelu_node);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.CloneVectorInput(*graph, prelu_node_info, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, CloneVectorInput05) {
  FixPipeAddInputBase m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePRelu2Node(graph, "prelu");
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo prelu_node_info(prelu_node);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  fixpipenode->GetInDataAnchor(3) = nullptr;
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.CloneVectorInput(*graph, prelu_node_info, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}
TEST_F(fixpipe_addinputstrategy_ut, CreateAndRelinkCastNode01) {
  FixPipeAddInputBase m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  ge::NodePtr inputnode = nullptr;
  ge::NodePtr outputnode = nullptr;
  int index = 3;
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.CreateAndRelinkCastNode(*graph, inputnode, outputnode, index, new_nodes);
  EXPECT_EQ(ret,  FAILED);
}

TEST_F(fixpipe_addinputstrategy_ut, SetClipValue601) {
  FixPipeAddInputBase m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo prelu_node_info(prelu_node);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  std::vector<ge::NodePtr> new_nodes;
  bool ret = true;
  m_testpass.SetClipValue6(*graph, funtcparam, ge::DT_FLOAT, new_nodes);
  m_testpass.SetClipValue6(*graph, funtcparam, ge::DT_FLOAT16, new_nodes);
  m_testpass.SetClipValue6(*graph, funtcparam, ge::DT_INT8, new_nodes);
  m_testpass.SetClipValue6(*graph, funtcparam, ge::DT_INT4, new_nodes);
  m_testpass.SetClipValue6(*graph, funtcparam, ge::DT_INT32, new_nodes);
  EXPECT_EQ(ret, true);
}

TEST_F(fixpipe_addinputstrategy_ut, DoAddInput22) {
  FixPipeAddInputStrategy22 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipePassInfo match_pass;
  match_pass.pass_index = 2;
  match_pass.m_flag = 1;
  match_pass.unit_index = 2;
  match_pass.m_opnodes.push_back(dequant_node_info);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 0;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  funtcparam->SetFirstIndex(0);
  funtcparam->SetSecondIndex(1);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}

// dequant + relu + quant
TEST_F(fixpipe_addinputstrategy_ut, DoAddInput23) {
  FixPipeAddInputStrategy24 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto relu_node = CreateReluNode(graph, "relu");
  auto quant_node = CreateQuantNode(graph, "quant");
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo relu_node_info(relu_node);
  FixPipeNodeInfo quant_node_info(quant_node);
  FixPipePassInfo match_pass;
  match_pass.pass_index = 2;
  match_pass.m_flag = 1;
  match_pass.unit_index = 2;
  match_pass.m_opnodes.push_back(dequant_node_info);
  match_pass.m_opnodes.push_back(relu_node_info);
  match_pass.m_opnodes.push_back(quant_node_info);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  funtcparam->SetFirstIndex(0);
  funtcparam->SetSecondIndex(1);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, DoAddInput24) {
  FixPipeAddInputStrategy24 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto leaky_relu_node = CreateLReluNode(graph, "lrelu");
  auto quant_node = CreateQuantNode(graph, "quant");
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo lrelu_node_info(leaky_relu_node);
  FixPipeNodeInfo quant_node_info(quant_node);
  FixPipePassInfo match_pass;
  match_pass.pass_index = 2;
  match_pass.m_flag = 1;
  match_pass.unit_index = 2;
  match_pass.m_opnodes.push_back(dequant_node_info);
  match_pass.m_opnodes.push_back(lrelu_node_info);
  match_pass.m_opnodes.push_back(quant_node_info);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  funtcparam->SetFirstIndex(0);
  funtcparam->SetSecondIndex(1);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, DoAddInput25) {
  FixPipeAddInputStrategy25 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  auto quant_node = CreateQuantNode(graph, "quant");
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo prelu_node_info(prelu_node);
  FixPipeNodeInfo quant_node_info(quant_node);
  FixPipePassInfo match_pass;
  match_pass.pass_index = 2;
  match_pass.m_flag = 1;
  match_pass.unit_index = 2;
  match_pass.m_opnodes.push_back(dequant_node_info);
  match_pass.m_opnodes.push_back(prelu_node_info);
  match_pass.m_opnodes.push_back(quant_node_info);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 0;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  funtcparam->SetFirstIndex(0);
  funtcparam->SetSecondIndex(1);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, DoAddInput25_001) {
  FixPipeAddInputStrategy25 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  auto quant_node = CreateQuantNode(graph, "quant");
  GraphUtils::AddEdge(dequant_node->GetOutDataAnchor(0), prelu_node->GetInDataAnchor(0));
  GraphUtils::AddEdge(prelu_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));

  ge::GeShape shape1({1, -1, 14, 14});
  ge::GeShape shape2({1, -1, 14, 14});
  GeTensorDesc out_desc1(shape1, ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
  out_desc1.SetOriginFormat(ge::FORMAT_NCHW);
  out_desc1.SetOriginDataType(ge::DT_FLOAT);
  out_desc1.SetOriginShape(shape1);
  GeTensorDesc out_desc2(shape2, ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
  out_desc2.SetOriginFormat(ge::FORMAT_NCHW);
  out_desc2.SetOriginDataType(ge::DT_FLOAT);
  out_desc2.SetOriginShape(shape2);
  prelu_node->GetOpDesc()->AddInputDesc(out_desc1);
  prelu_node->GetOpDesc()->AddInputDesc(out_desc2);
  quant_node->GetOpDesc()->AddInputDesc(out_desc1);
  quant_node->GetOpDesc()->AddInputDesc(out_desc2);

  ge::Format format1 = static_cast<ge::Format>(ge::GetFormatFromC0(ge::FORMAT_NC1HWC0, 6));
  ge::Format format2 = static_cast<ge::Format>(ge::GetFormatFromC0(ge::FORMAT_NC1HWC0, 6));
  prelu_node->GetOpDesc()->MutableInputDesc(1)->SetFormat(format1);
  quant_node->GetOpDesc()->MutableInputDesc(1)->SetFormat(format2);
  prelu_node->GetOpDesc()->MutableInputDesc(1)->SetOriginFormat(format1);
  quant_node->GetOpDesc()->MutableInputDesc(1)->SetOriginFormat(format2);
  m_testpass.UpdatePostNodeShape(prelu_node, quant_node);
  EXPECT_EQ(quant_node->GetOpDesc()->MutableInputDesc(1)->MutableShape(), shape1);
}

TEST_F(fixpipe_addinputstrategy_ut, DoAddInput25_002) {
  FixPipeAddInputStrategy25 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  auto quant_node = CreateQuantNode(graph, "quant");
  GraphUtils::AddEdge(dequant_node->GetOutDataAnchor(0), prelu_node->GetInDataAnchor(0));
  GraphUtils::AddEdge(prelu_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));

  ge::GeShape shape1({1, -1, 16, 14});
  ge::GeShape shape2({1, -1, 14, 8});
  GeTensorDesc out_desc1(shape1, ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
  out_desc1.SetOriginFormat(ge::FORMAT_NCHW);
  out_desc1.SetOriginDataType(ge::DT_FLOAT);
  out_desc1.SetOriginShape(shape1);
  GeTensorDesc out_desc2(shape2, ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
  out_desc2.SetOriginFormat(ge::FORMAT_NCHW);
  out_desc2.SetOriginDataType(ge::DT_FLOAT);
  out_desc2.SetOriginShape(shape2);
  prelu_node->GetOpDesc()->AddInputDesc(out_desc1);
  prelu_node->GetOpDesc()->AddInputDesc(out_desc2);
  quant_node->GetOpDesc()->AddInputDesc(out_desc1);
  quant_node->GetOpDesc()->AddInputDesc(out_desc2);

  ge::Format format1 = static_cast<ge::Format>(ge::GetFormatFromC0(ge::FORMAT_NC1HWC0, 6));
  ge::Format format2 = static_cast<ge::Format>(ge::GetFormatFromC0(ge::FORMAT_NC1HWC0, 8));
  prelu_node->GetOpDesc()->MutableInputDesc(1)->SetFormat(format1);
  quant_node->GetOpDesc()->MutableInputDesc(1)->SetFormat(format2);
  prelu_node->GetOpDesc()->MutableInputDesc(1)->SetOriginFormat(format1);
  quant_node->GetOpDesc()->MutableInputDesc(1)->SetOriginFormat(format2);
  m_testpass.UpdatePostNodeShape(prelu_node, quant_node);
  EXPECT_EQ(quant_node->GetOpDesc()->MutableInputDesc(1)->MutableShape(), shape1);
}

TEST_F(fixpipe_addinputstrategy_ut, DoAddInput25_003) {
  FixPipeAddInputStrategy25 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  auto quant_node = CreateQuantNode(graph, "quant");
  GraphUtils::AddEdge(dequant_node->GetOutDataAnchor(0), prelu_node->GetInDataAnchor(0));
  GraphUtils::AddEdge(prelu_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));

  ge::GeShape shape1({1, 1, 1, 1});
  ge::GeShape shape2({1, -1, 14, 8});
  GeTensorDesc out_desc1(shape1, ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
  out_desc1.SetOriginFormat(ge::FORMAT_NCHW);
  out_desc1.SetOriginDataType(ge::DT_FLOAT);
  out_desc1.SetOriginShape(shape1);
  GeTensorDesc out_desc2(shape2, ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
  out_desc2.SetOriginFormat(ge::FORMAT_NCHW);
  out_desc2.SetOriginDataType(ge::DT_FLOAT);
  out_desc2.SetOriginShape(shape2);
  prelu_node->GetOpDesc()->AddInputDesc(out_desc1);
  prelu_node->GetOpDesc()->AddInputDesc(out_desc2);
  quant_node->GetOpDesc()->AddInputDesc(out_desc1);
  quant_node->GetOpDesc()->AddInputDesc(out_desc2);

  ge::Format format1 = static_cast<ge::Format>(ge::GetFormatFromC0(ge::FORMAT_NC1HWC0, 6));
  ge::Format format2 = static_cast<ge::Format>(ge::GetFormatFromC0(ge::FORMAT_NC1HWC0, 8));
  prelu_node->GetOpDesc()->MutableInputDesc(1)->SetFormat(format1);
  quant_node->GetOpDesc()->MutableInputDesc(1)->SetFormat(format2);
  prelu_node->GetOpDesc()->MutableInputDesc(1)->SetOriginFormat(format1);
  quant_node->GetOpDesc()->MutableInputDesc(1)->SetOriginFormat(format2);
  prelu_node->GetOpDesc()->MutableInputDesc(1)->SetOriginShape(shape1);
  quant_node->GetOpDesc()->MutableInputDesc(1)->SetOriginShape(shape2);
  m_testpass.UpdatePostNodeShape(prelu_node, quant_node);
}

TEST_F(fixpipe_addinputstrategy_ut, DoAddInput25_004) {
  FixPipeAddInputStrategy25 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  ge::GeShape ori_shape1({36});
  ge::GeShape ori_shape2({1, 36, 407});
  ge::GeShape shape1({1, 3, 1, 1, 16});
  ge::GeShape shape2({1, 3, 1, 407, 16});
  ge::OpDescPtr setquantscale_opdesc = std::make_shared<ge::OpDesc>("setquantscale", "SetQuantScale");
  ge::GeTensorDesc tensor_desc((shape1), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
  ge::GeTensorDesc tensor_desc2((shape2), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);

  tensor_desc.SetOriginFormat(ge::FORMAT_NCHW);
  tensor_desc.SetOriginDataType(ge::DT_FLOAT);
  tensor_desc.SetOriginShape(ori_shape1);
  tensor_desc2.SetOriginFormat(ge::FORMAT_NCHW);
  tensor_desc2.SetOriginDataType(ge::DT_FLOAT);
  tensor_desc2.SetOriginShape(ori_shape2);
  setquantscale_opdesc->AddOutputDesc(tensor_desc);
  setquantscale_opdesc->AddInputDesc(tensor_desc);
  setquantscale_opdesc->AddInputDesc(tensor_desc2);
  auto setquantscale_node = graph->AddNode(setquantscale_opdesc);

  m_testpass.UpdateQuantScaleNodeShape(setquantscale_node);
  EXPECT_EQ(setquantscale_node->GetOpDesc()->GetInputDesc(0).GetShape(), shape1);
}

TEST_F(fixpipe_addinputstrategy_ut, DoAddInput31) {
  FixPipeAddInputStrategy31 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  auto quant_node = CreateQuantNode(graph, "quant");
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo prelu_node_info(prelu_node);
  FixPipeNodeInfo quant_node_info(quant_node);
  FixPipePassInfo match_pass;
  match_pass.pass_index = 2;
  match_pass.m_flag = 1;
  match_pass.unit_index = 2;
  match_pass.m_opnodes.push_back(quant_node_info);
  match_pass.m_opnodes.push_back(prelu_node_info);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  funtcparam->SetFirstIndex(0);
  funtcparam->SetSecondIndex(1);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, DoAddInput32) {
  FixPipeAddInputStrategy32 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  auto quant_node = CreateQuantNode(graph, "quant");
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo prelu_node_info(prelu_node);
  FixPipeNodeInfo quant_node_info(quant_node);
  FixPipePassInfo match_pass;
  match_pass.pass_index = 2;
  match_pass.m_flag = 1;
  match_pass.unit_index = 2;
  match_pass.m_opnodes.push_back(dequant_node_info);
  match_pass.m_opnodes.push_back(prelu_node_info);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  funtcparam->SetFirstIndex(0);
  funtcparam->SetSecondIndex(1);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, DoAddInput33) {
  FixPipeAddInputStrategy33 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  auto quant_node = CreateQuantNode(graph, "quant");
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo prelu_node_info(prelu_node);
  FixPipeNodeInfo quant_node_info(quant_node);
  FixPipePassInfo match_pass;
  match_pass.pass_index = 2;
  match_pass.m_flag = 1;
  match_pass.unit_index = 2;
  match_pass.m_opnodes.push_back(prelu_node_info);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  funtcparam->SetFirstIndex(0);
  funtcparam->SetSecondIndex(0);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, DoAddInputStrategy52) {
  FixPipeAddInputStrategy52 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto tanh_node = CreateTanhNode(graph, "tanh");
  auto quant_node = CreateQuantNode(graph, "quant");
  GraphUtils::AddEdge(dequant_node->GetOutDataAnchor(0), tanh_node->GetInDataAnchor(0));
  GraphUtils::AddEdge(tanh_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo tanh_node_info(tanh_node);
  FixPipeNodeInfo quant_node_info(quant_node);
  FixPipePassInfo match_pass;
  match_pass.pass_index = 2;
  match_pass.m_flag = 1;
  match_pass.unit_index = 2;
  match_pass.m_opnodes.push_back(dequant_node_info);
  match_pass.m_opnodes.push_back(tanh_node_info);
  match_pass.m_opnodes.push_back(quant_node_info);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  funtcparam->SetFirstIndex(2);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, DoAddInput61) {
  FixPipeAddInputStrategy61 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  auto quant_node = CreateQuantNode(graph, "quant");
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo prelu_node_info(prelu_node);
  FixPipeNodeInfo quant_node_info(quant_node);
  FixPipePassInfo match_pass;
  match_pass.pass_index = 2;
  match_pass.m_flag = 1;
  match_pass.unit_index = 2;
  match_pass.m_opnodes.push_back(prelu_node_info);
  match_pass.m_opnodes.push_back(quant_node_info);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  funtcparam->SetFirstIndex(0);
  funtcparam->SetSecondIndex(1);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, DoAddInput43) {
  FixPipeAddInputStrategy43 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant", true, (float)66.55, (float)128.0);
  auto prelu_node = CreatePReluNode(graph, "prelu");
  auto quant_node = CreateQuantNode(graph, "quant");
  auto relu6_node = CreateRelu6Node(graph, "relu6");
  
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo prelu_node_info(prelu_node);
  FixPipeNodeInfo quant_node_info(quant_node);
  FixPipeNodeInfo relu6_node_info(relu6_node);
  FixPipePassInfo match_pass;
  match_pass.pass_index = 2;
  match_pass.m_flag = 1;
  match_pass.unit_index = 2;
  match_pass.m_opnodes.push_back(dequant_node_info);
  match_pass.m_opnodes.push_back(relu6_node_info);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  funtcparam->SetFirstIndex(0);
  funtcparam->SetSecondIndex(1);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  dequant_node->GetOpDesc()->MutableOutputDesc(0)->SetDataType(ge::DT_FLOAT);
  ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  dequant_node->GetOpDesc()->MutableOutputDesc(0)->SetDataType(ge::DT_FLOAT16);
  ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  dequant_node->GetOpDesc()->MutableOutputDesc(0)->SetDataType(ge::DT_INT8);
  ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  dequant_node->GetOpDesc()->MutableOutputDesc(0)->SetDataType(ge::DT_INT4);
  ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  dequant_node->GetOpDesc()->MutableOutputDesc(0)->SetDataType(ge::DT_INT32);
  ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}


TEST_F(fixpipe_addinputstrategy_ut, DoAddInput42) {
  FixPipeAddInputStrategy42 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto quant_node = CreateQuantNode(graph, "quant");
  auto relu6_node = CreateRelu6Node(graph, "relu6");
  
  FixPipeNodeInfo quant_node_info(quant_node);
  FixPipeNodeInfo relu6_node_info(relu6_node);
  FixPipePassInfo match_pass;
  match_pass.pass_index = 2;
  match_pass.m_flag = 1;
  match_pass.unit_index = 2;
  match_pass.m_opnodes.push_back(quant_node_info);
  match_pass.m_opnodes.push_back(relu6_node_info);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 4;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  funtcparam->SetFirstIndex(0);
  funtcparam->SetSecondIndex(1);
  std::vector<ge::NodePtr> new_nodes;
  relu6_node->GetOpDesc()->MutableOutputDesc(0)->SetDataType(ge::DT_FLOAT);
  Status ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  relu6_node->GetOpDesc()->MutableOutputDesc(0)->SetDataType(ge::DT_FLOAT16);
  ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  relu6_node->GetOpDesc()->MutableOutputDesc(0)->SetDataType(ge::DT_INT8);
  ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  relu6_node->GetOpDesc()->MutableOutputDesc(0)->SetDataType(ge::DT_INT4);
  ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  relu6_node->GetOpDesc()->MutableOutputDesc(0)->SetDataType(ge::DT_INT32);
  ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}


TEST_F(fixpipe_addinputstrategy_ut, DoAddInput62) {
  FixPipeAddInputStrategy62 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  auto quant_node = CreateQuantNode(graph, "quant");
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo prelu_node_info(prelu_node);
  FixPipeNodeInfo quant_node_info(quant_node);
  FixPipePassInfo match_pass;
  match_pass.pass_index = 2;
  match_pass.m_flag = 1;
  match_pass.unit_index = 2;
  match_pass.m_opnodes.push_back(prelu_node_info);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  funtcparam->SetFirstIndex(0);
  funtcparam->SetSecondIndex(0);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, DoAddInput91) {
  FixPipeAddInputStrategy91 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto quant_node = CreateQuantNode(graph, "quant");
  FixPipeNodeInfo quant_node_info(quant_node);
  FixPipePassInfo match_pass;
  match_pass.pass_index = 2;
  match_pass.m_flag = 1;
  match_pass.unit_index = 2;
  match_pass.m_opnodes.push_back(quant_node_info);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_INT8);
  funtcparam->SetFirstIndex(0);
  funtcparam->SetSecondIndex(0);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, UpdateVectorMulsOutputTensorDesc01) {
  FixPipeAddInputBase m_testpass{}; 
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  auto dequant_weight_inputdesc = dequant_node->GetOpDesc()->MutableInputDesc(1);
  auto prelu_weight_inputdesc = prelu_node->GetOpDesc()->MutableInputDesc(1);
  dequant_weight_inputdesc->SetShape(ge::GeShape({3,4,5,6}));
  dequant_weight_inputdesc->SetOriginShape(ge::GeShape({3,4,5,6}));

  prelu_weight_inputdesc->SetShape(ge::GeShape({3,4,5,6}));
  prelu_weight_inputdesc->SetOriginShape(ge::GeShape({3,4,5,6})); 
  auto out_tensor_desc = dequant_weight_inputdesc->Clone();
  Status ret = m_testpass.UpdateVectorMulsOutputTensorDesc(dequant_weight_inputdesc, prelu_weight_inputdesc,
                                                           out_tensor_desc);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, UpdateVectorMulsOutputTensorDesc02) {
  FixPipeAddInputBase m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  auto dequant_weight_inputdesc = dequant_node->GetOpDesc()->MutableInputDesc(1);
  auto prelu_weight_inputdesc = prelu_node->GetOpDesc()->MutableInputDesc(1);
  dequant_weight_inputdesc->SetShape(ge::GeShape({1, 1, 16, 1, 16}));
  dequant_weight_inputdesc->SetOriginShape(ge::GeShape({256}));

  prelu_weight_inputdesc->SetShape(ge::GeShape({1, 16, 1, 1, 16}));
  prelu_weight_inputdesc->SetOriginShape(ge::GeShape({256}));
  auto out_tensor_desc = dequant_weight_inputdesc->Clone();
  Status ret = m_testpass.UpdateVectorMulsOutputTensorDesc(dequant_weight_inputdesc, prelu_weight_inputdesc,
                                                           out_tensor_desc);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, UpdateVectorMulsOutputTensorDesc03) {
  FixPipeAddInputBase m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  auto dequant_weight_inputdesc = dequant_node->GetOpDesc()->MutableInputDesc(1);
  auto prelu_weight_inputdesc = prelu_node->GetOpDesc()->MutableInputDesc(1);
  dequant_weight_inputdesc->SetShape(ge::GeShape({1}));
  dequant_weight_inputdesc->SetOriginShape(ge::GeShape({1}));

  prelu_weight_inputdesc->SetShape(ge::GeShape({1, 16, 1, 1, 16}));
  prelu_weight_inputdesc->SetOriginShape(ge::GeShape({256}));

  auto out_tensor_desc = dequant_weight_inputdesc->Clone();
  Status ret = m_testpass.UpdateVectorMulsOutputTensorDesc(dequant_weight_inputdesc, prelu_weight_inputdesc,
                                                           out_tensor_desc);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, UpdateVectorMulsOutputTensorDesc04) {
  FixPipeAddInputBase m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  auto dequant_weight_inputdesc = dequant_node->GetOpDesc()->MutableInputDesc(1);
  auto prelu_weight_inputdesc = prelu_node->GetOpDesc()->MutableInputDesc(1);
  dequant_weight_inputdesc->SetShape(ge::GeShape({1, 1, 16, 1, 16}));
  dequant_weight_inputdesc->SetOriginShape(ge::GeShape({256}));

  prelu_weight_inputdesc->SetShape(ge::GeShape({1}));
  prelu_weight_inputdesc->SetOriginShape(ge::GeShape({1}));
  auto out_tensor_desc = dequant_weight_inputdesc->Clone();
  Status ret = m_testpass.UpdateVectorMulsOutputTensorDesc(dequant_weight_inputdesc, prelu_weight_inputdesc,
                                                           out_tensor_desc);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, UpdateVectorMulsOutputTensorDesc05) {
  FixPipeAddInputBase m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  auto dequant_weight_inputdesc = dequant_node->GetOpDesc()->MutableInputDesc(1);
  auto prelu_weight_inputdesc = prelu_node->GetOpDesc()->MutableInputDesc(1);
  dequant_weight_inputdesc->SetShape(ge::GeShape({1, 16, 1, 1, 16}));
  dequant_weight_inputdesc->SetOriginShape(ge::GeShape({256}));
  
  prelu_weight_inputdesc->SetShape(ge::GeShape({1, 16, 56, 56, 16}));
  prelu_weight_inputdesc->SetOriginShape(ge::GeShape({56,56,256}));
  auto out_tensor_desc = dequant_weight_inputdesc->Clone();
  Status ret = m_testpass.UpdateVectorMulsOutputTensorDesc(dequant_weight_inputdesc, prelu_weight_inputdesc,
                                                           out_tensor_desc);
  EXPECT_EQ(ret, SUCCESS);
}

TEST_F(fixpipe_addinputstrategy_ut, UpdateVectorMulsOutputTensorDesc06) {
  FixPipeAddInputBase m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant");
  auto prelu_node = CreatePReluNode(graph, "prelu");
  auto dequant_weight_inputdesc = dequant_node->GetOpDesc()->MutableInputDesc(1);
  auto prelu_weight_inputdesc = prelu_node->GetOpDesc()->MutableInputDesc(1);
  dequant_weight_inputdesc->SetShape(ge::GeShape({1, 16, 1, 1, 16}));
  dequant_weight_inputdesc->SetOriginShape(ge::GeShape({256}));
  
   prelu_weight_inputdesc->SetShape(ge::GeShape({1, 16, 56, 56, 17}));
  prelu_weight_inputdesc->SetOriginShape(ge::GeShape({56,56,272}));
  auto out_tensor_desc = dequant_weight_inputdesc->Clone();
  Status ret = m_testpass.UpdateVectorMulsOutputTensorDesc(dequant_weight_inputdesc, prelu_weight_inputdesc,
                                                           out_tensor_desc);
  EXPECT_EQ(ret, FAILED);
}

TEST_F(fixpipe_addinputstrategy_ut, DoAddInput43_1) {
  FixPipeAddInputStrategy43 m_testpass{};
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>(GRAPH_NAME);
  auto dequant_node = CreateDequantNode(graph, "dequant", true, 8.0, 4.0);
  auto prelu_node = CreatePReluNode(graph, "prelu");
  auto quant_node = CreateQuantNode(graph, "quant");
  auto relu6_node = CreateRelu6Node(graph, "relu6");
  FixPipeNodeInfo dequant_node_info(dequant_node);
  FixPipeNodeInfo prelu_node_info(prelu_node);
  FixPipeNodeInfo quant_node_info(quant_node);
  FixPipeNodeInfo relu6_node_info(relu6_node);
  FixPipePassInfo match_pass;
  match_pass.pass_index = 2;
  match_pass.m_flag = 1;
  match_pass.unit_index = 2;
  match_pass.m_opnodes.push_back(dequant_node_info);
  match_pass.m_opnodes.push_back(relu6_node_info);
  ge::NodePtr fixpipenode = CreateFixpipeNode(graph, "fixpipenode");
  FixPipeNodeInfo fixpipeenhancenode(fixpipenode);
  FixPipeFunctionParamPtr funtcparam;
  uint32_t index = 3;
  funtcparam = std::make_shared<FixPipeFunctionParam>("Dummy", fixpipenode, index);
  funtcparam->SetDataType(ge::DT_FLOAT);
  funtcparam->SetFirstIndex(0);
  funtcparam->SetSecondIndex(1);
  std::vector<ge::NodePtr> new_nodes;
  Status ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  dequant_node->GetOpDesc()->MutableOutputDesc(0)->SetDataType(ge::DT_FLOAT);
  ret = m_testpass.DoAddInput(*graph, match_pass, funtcparam, new_nodes);
  EXPECT_EQ(ret, SUCCESS);
}

}  // namespace fe
