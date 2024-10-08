/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <stdio.h>
#include <iostream>
#include <map>
#include <memory>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include "proto/om.pb.h"
#define protected public
#define private public
#include "adapter/common/op_store_adapter_manager.h"
#include "adapter/tbe_adapter/tbe_op_store_adapter.h"
#include "common/aicore_util_types.h"
#include "common/platform_utils.h"
#include "common/configuration.h"
#include "common/graph_comm.h"
#include "ub_pass_manager.h"
#include "common/util/op_info_util.h"
#include "platform/platform_info.h"
#include "graph/compute_graph.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/ge_tensor.h"
#include "graph/op_desc.h"
#include "graph/op_kernel_bin.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph_optimizer/fusion_common/fusion_pass_name.h"
#include "graph_optimizer/op_setter/op_setter.h"
#include "graph_optimizer/ub_fusion/buffer_fusion.h"
#include "graph_optimizer/ub_fusion/buffer_fusion_pass_runner.h"
#include "graph_optimizer/ub_fusion/tbe_pass/tbe_fixpipe_fusion_pass.h"
#include "graph_optimizer/ub_fusion/tbe_pass/ub_pass_slice_info/ub_pass_slice_info_manager.h"
#include "ops_kernel_store/fe_ops_kernel_info_store.h"
#include "ops_store/ops_kernel_manager.h"
#include "../../../graph_constructor/graph_constructor.h"
#include "fusion_stub.hpp"
#undef protected
#undef private
using namespace std;
using namespace domi;
using namespace fe;
using namespace ge;
using OpSetterPtr = std::shared_ptr<OpSetter>;
class FIXPIPE_UB_ST : public testing::Test {
 public:
  using AttrDefMap = ::google::protobuf::Map<::std::string, AttrDef>;

 protected:
  static void SetUpTestCase() { std::cout << "UB fusion SetUp" << std::endl; }
  static void TearDownTestCase() { std::cout <<"UB fusion TearDown" << std::endl; }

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
      auto out_control_anchor = node->GetOutControlAnchor();
      if (out_control_anchor != nullptr) {
        for (const auto &peer_in_anchor : out_control_anchor->GetPeerInControlAnchors()) {
          if (peer_in_anchor != nullptr && peer_in_anchor->GetOwnerNode() != nullptr) {
            std::cout << "fixpipe_test : node name  = " << node->GetName() << " type = " << node->GetType()
                      << " outcontrolnode name = " << peer_in_anchor->GetOwnerNode()->GetName()
                      << " type = " << peer_in_anchor->GetOwnerNode()->GetType() << std::endl;
          }
        }
      }
    }
  }
  shared_ptr<fe::FEOpsKernelInfoStore> fe_ops_kernel_info_store_ptr_;
  void SetUp() {
    graph_comm_ptr_ = std::make_shared<GraphComm>("engineName");
    graph_comm_ptr_->Initialize();
    fusion_priority_mgr_ptr_ = std::make_shared<FusionPriorityManager>("engineName", nullptr);
    sub_graph_optimizer_ptr_ =
            std::make_shared<BufferFusion>(graph_comm_ptr_, fusion_priority_mgr_ptr_, nullptr);
  }

  virtual void TearDown() {}
  std::shared_ptr<GraphComm> graph_comm_ptr_;
  std::shared_ptr<FusionPriorityManager> fusion_priority_mgr_ptr_;
  std::shared_ptr<BufferFusion> sub_graph_optimizer_ptr_;
  void SetPattern(ge::OpDescPtr opdef, string optype) {
    auto key_pattern = "_pattern";
    ge::AttrUtils::SetStr(opdef, key_pattern, optype);
  }

  void SetTvmType(ge::OpDescPtr opdef) {
    ge::AttrUtils::SetInt(opdef, ge::ATTR_NAME_IMPLY_TYPE,static_cast<int64_t>(domi::ImplyType::TVM)); 
  }
 
  void BuildGraph(ComputeGraphPtr &graph) {
    OpDescPtr data = std::make_shared<OpDesc>("DATA0", fe::DATA);
    OpDescPtr data1 = std::make_shared<OpDesc>("DATA1", fe::DATA);
    OpDescPtr data2 = std::make_shared<OpDesc>("DATA2", fe::DATA);
    OpDescPtr data3 = std::make_shared<OpDesc>("DATA3", fe::DATA);
    OpDescPtr data4 = std::make_shared<OpDesc>("DATA4", fe::DATA);
    OpDescPtr data5 = std::make_shared<OpDesc>("DATA5", fe::DATA);
    OpDescPtr data6 = std::make_shared<OpDesc>("DATA6", fe::DATA);
    OpDescPtr data7 = std::make_shared<OpDesc>("DATA7", fe::DATA);
    OpDescPtr data8 = std::make_shared<OpDesc>("DATA8", fe::DATA);
    OpDescPtr data9 = std::make_shared<OpDesc>("DATA9", fe::DATA);

    OpDescPtr transdata1 = std::make_shared<OpDesc>("transdata1", "TransData");
    OpDescPtr transdata2 = std::make_shared<OpDesc>("transdata2", "TransData");
    OpDescPtr conv = std::make_shared<OpDesc>("conv", "Conv2D");
    OpDescPtr fixpipeops1 = std::make_shared<OpDesc>("fixpipe", "FixPipe");
    OpDescPtr out = std::make_shared<OpDesc>("out", "NetOutput");

    SetPattern(conv, "Convolution");
    SetPattern(fixpipeops1, "fixpipe");
    SetTvmType(transdata1);
    SetTvmType(transdata2);
    SetTvmType(conv);
    SetTvmType(fixpipeops1);
    ge::AttrUtils::SetInt(transdata1, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetInt(transdata2, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetInt(conv, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetInt(fixpipeops1, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));

    ge::GeTensorDesc trans1_inputdesc(GeShape({3, 4, 5, 6}), ge::FORMAT_NHWC, ge::DT_FLOAT);
    trans1_inputdesc.SetOriginShape(GeShape({3, 4, 5, 6}));
    trans1_inputdesc.SetOriginFormat(ge::FORMAT_NHWC);
    ge::GeTensorDesc trans2_outputdesc(GeShape({3, 4, 5, 6, }), ge::FORMAT_FRACTAL_Z, ge::DT_FLOAT);
    trans2_outputdesc.SetOriginShape(GeShape({3, 4, 5, 6}));
    trans2_outputdesc.SetOriginFormat(ge::FORMAT_NHWC);
    ge::GeTensorDesc conv_tensor_desc(GeShape({3, 1, 5, 6, 16}), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
    conv_tensor_desc.SetOriginShape(GeShape({3, 4, 5, 6}));
    conv_tensor_desc.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data1_weight(GeShape({30, 1, 16, 16}), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data1_weight.SetOriginShape(GeShape({3, 4, 5, 6}));
    data1_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data2_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_UINT64);
    data2_weight.SetOriginShape(GeShape());
    data2_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data3_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
    data3_weight.SetOriginShape(GeShape());
    data3_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data4_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data4_weight.SetOriginShape(GeShape());
    data4_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data5_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_UINT64);
    data5_weight.SetOriginShape(GeShape());
    data5_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data6_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
    data6_weight.SetOriginShape(GeShape());
    data6_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data7_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data7_weight.SetOriginShape(GeShape());
    data7_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data8_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data8_weight.SetOriginShape(GeShape());
    data8_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data9_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_INT8);
    data9_weight.SetOriginShape(GeShape());
    data9_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    data->AddOutputDesc(conv_tensor_desc);
    data1->AddOutputDesc(data1_weight);
    data2->AddOutputDesc(data2_weight);
    data3->AddOutputDesc(data3_weight);
    data4->AddOutputDesc(data4_weight);
    data5->AddOutputDesc(data5_weight);
    data6->AddOutputDesc(data6_weight);
    data7->AddOutputDesc(data7_weight);
    data8->AddOutputDesc(data8_weight);
    data9->AddOutputDesc(data9_weight);

    transdata1->AddInputDesc(trans1_inputdesc);
    transdata1->AddOutputDesc(conv_tensor_desc);
    transdata2->AddInputDesc(trans1_inputdesc);
    transdata2->AddOutputDesc(trans2_outputdesc);
    conv->AddInputDesc(conv_tensor_desc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddOutputDesc(conv_tensor_desc);
    
    fixpipeops1->AddInputDesc("x1", conv_tensor_desc);
    fixpipeops1->AddInputDesc("x2", data1_weight);
    fixpipeops1->AddInputDesc("quant_scale_0", data2_weight);
    fixpipeops1->AddInputDesc("relu_weight_0", data3_weight);
    fixpipeops1->AddInputDesc("clip_value_0", data4_weight);
    fixpipeops1->AddInputDesc("quant_scale_1", data5_weight);
    fixpipeops1->AddInputDesc("relu_weight_1", data6_weight);
    fixpipeops1->AddInputDesc("clip_value_1", data7_weight);
    fixpipeops1->AddInputDesc("anti_quant_scale", data8_weight);
    fixpipeops1->AddInputDesc("anti_quant_offset", data9_weight);
    fixpipeops1->AddOutputDesc("y", conv_tensor_desc);

    out->AddInputDesc(conv_tensor_desc);

    NodePtr data_node = graph->AddNode(data);
    NodePtr data_node1 = graph->AddNode(data1);
    NodePtr data_node2 = graph->AddNode(data2);
    NodePtr data_node3 = graph->AddNode(data3);
    NodePtr data_node4 = graph->AddNode(data4);
    NodePtr data_node5 = graph->AddNode(data5);
    NodePtr data_node6 = graph->AddNode(data6);
    NodePtr data_node7 = graph->AddNode(data7);
    NodePtr data_node8 = graph->AddNode(data8);
    NodePtr data_node9 = graph->AddNode(data9); 
    NodePtr transdata1_node = graph->AddNode(transdata1);
    NodePtr transdata2_node = graph->AddNode(transdata2);
    NodePtr conv_node = graph->AddNode(conv);
    NodePtr fixpipenode1 = graph->AddNode(fixpipeops1);
    NodePtr outnode = graph->AddNode(out);
    const char tbe_bin[] = "tbe_bin";
    vector<char> buffer(tbe_bin, tbe_bin+strlen(tbe_bin));
    ge::OpKernelBinPtr tbe_kernel_ptr = std::make_shared<ge::OpKernelBin>(
            transdata1_node->GetName(), std::move(buffer));
    transdata1_node->GetOpDesc()->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, tbe_kernel_ptr);
    conv_node->GetOpDesc()->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, tbe_kernel_ptr);
    GraphUtils::AddEdge(data_node->GetOutDataAnchor(0),  transdata1_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(data_node1->GetOutDataAnchor(0),  transdata2_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(transdata1_node->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(transdata2_node->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(conv_node->GetOutDataAnchor(0),  fixpipenode1->GetInDataAnchor(0));
    GraphUtils::AddEdge(data_node1->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(1));
    GraphUtils::AddEdge(data_node2->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(2));
    GraphUtils::AddEdge(data_node3->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(3));
    GraphUtils::AddEdge(data_node4->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(4));
    GraphUtils::AddEdge(data_node5->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(5));
    GraphUtils::AddEdge(data_node6->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(6));
    GraphUtils::AddEdge(data_node7->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(7));
    GraphUtils::AddEdge(data_node8->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(8));
    GraphUtils::AddEdge(data_node9->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(9));
    GraphUtils::AddEdge(fixpipenode1->GetOutDataAnchor(0), outnode->GetInDataAnchor(0));
  }

  void BuildGraph2(ComputeGraphPtr &graph) {
    OpDescPtr data = std::make_shared<OpDesc>("DATA0", fe::DATA);
    OpDescPtr data1 = std::make_shared<OpDesc>("DATA1", fe::DATA);
    OpDescPtr data2 = std::make_shared<OpDesc>("DATA2", fe::DATA);
    OpDescPtr data3 = std::make_shared<OpDesc>("DATA3", fe::DATA);
    OpDescPtr data4 = std::make_shared<OpDesc>("DATA4", fe::DATA);
    OpDescPtr data5 = std::make_shared<OpDesc>("DATA5", fe::DATA);
    OpDescPtr data6 = std::make_shared<OpDesc>("DATA6", fe::DATA);
    OpDescPtr data7 = std::make_shared<OpDesc>("DATA7", fe::DATA);
    OpDescPtr data8 = std::make_shared<OpDesc>("DATA8", fe::DATA);
    OpDescPtr data9 = std::make_shared<OpDesc>("DATA9", fe::DATA);

    OpDescPtr transdata1 = std::make_shared<OpDesc>("transdata1", "TransData");
    OpDescPtr transdata2 = std::make_shared<OpDesc>("transdata2", "TransData");
    OpDescPtr conv = std::make_shared<OpDesc>("conv", "Conv2D");
    OpDescPtr fixpipeops1 = std::make_shared<OpDesc>("fixpipe", "FixPipe");
    OpDescPtr mul = std::make_shared<OpDesc>("mul", "Mul");
    OpDescPtr out = std::make_shared<OpDesc>("out", "NetOutput");

    SetPattern(conv, "Convolution");
    SetPattern(fixpipeops1, "fixpipe");
    SetPattern(mul, "ElemWise");
    SetTvmType(transdata1);
    SetTvmType(transdata2);
    SetTvmType(conv);
    SetTvmType(fixpipeops1);
    SetTvmType(mul);
    ge::AttrUtils::SetInt(transdata1, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetInt(transdata2, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetInt(conv, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetStr(conv, kSgtCubeVectorCoreType, "AiCore");
    ge::AttrUtils::SetInt(fixpipeops1, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetInt(mul, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));

    ge::GeTensorDesc trans1_inputdesc(GeShape({3, 4, 5, 6}), ge::FORMAT_NHWC, ge::DT_FLOAT);
    trans1_inputdesc.SetOriginShape(GeShape({3, 4, 5, 6}));
    trans1_inputdesc.SetOriginFormat(ge::FORMAT_NHWC);
    ge::GeTensorDesc trans2_outputdesc(GeShape({3, 4, 5, 6, }), ge::FORMAT_FRACTAL_Z, ge::DT_FLOAT);
    trans2_outputdesc.SetOriginShape(GeShape({3, 4, 5, 6}));
    trans2_outputdesc.SetOriginFormat(ge::FORMAT_NHWC);
    ge::GeTensorDesc conv_tensor_desc(GeShape({3, 1, 5, 6, 16}), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
    conv_tensor_desc.SetOriginShape(GeShape({3, 4, 5, 6}));
    conv_tensor_desc.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data1_weight(GeShape({30, 1, 16, 16}), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data1_weight.SetOriginShape(GeShape({3, 4, 5, 6}));
    data1_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data2_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_UINT64);
    data2_weight.SetOriginShape(GeShape());
    data2_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data3_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
    data3_weight.SetOriginShape(GeShape());
    data3_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data4_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data4_weight.SetOriginShape(GeShape());
    data4_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data5_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_UINT64);
    data5_weight.SetOriginShape(GeShape());
    data5_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data6_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
    data6_weight.SetOriginShape(GeShape());
    data6_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data7_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data7_weight.SetOriginShape(GeShape());
    data7_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data8_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data8_weight.SetOriginShape(GeShape());
    data8_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data9_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_INT8);
    data9_weight.SetOriginShape(GeShape());
    data9_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    data->AddOutputDesc(conv_tensor_desc);
    data1->AddOutputDesc(data1_weight);
    data2->AddOutputDesc(data2_weight);
    data3->AddOutputDesc(data3_weight);
    data4->AddOutputDesc(data4_weight);
    data5->AddOutputDesc(data5_weight);
    data6->AddOutputDesc(data6_weight);
    data7->AddOutputDesc(data7_weight);
    data8->AddOutputDesc(data8_weight);
    data9->AddOutputDesc(data9_weight);

    transdata1->AddInputDesc(trans1_inputdesc);
    transdata1->AddOutputDesc(conv_tensor_desc);
    transdata2->AddInputDesc(trans1_inputdesc);
    transdata2->AddOutputDesc(trans2_outputdesc);
    conv->AddInputDesc(conv_tensor_desc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddOutputDesc(conv_tensor_desc);

    fixpipeops1->AddInputDesc("x1", conv_tensor_desc);
    fixpipeops1->AddInputDesc("x2", data1_weight);
    fixpipeops1->AddInputDesc("quant_scale_0", data2_weight);
    fixpipeops1->AddInputDesc("relu_weight_0", data3_weight);
    fixpipeops1->AddInputDesc("clip_value_0", data4_weight);
    fixpipeops1->AddInputDesc("quant_scale_1", data5_weight);
    fixpipeops1->AddInputDesc("relu_weight_1", data6_weight);
    fixpipeops1->AddInputDesc("clip_value_1", data7_weight);
    fixpipeops1->AddInputDesc("anti_quant_scale", data8_weight);
    fixpipeops1->AddInputDesc("anti_quant_offset", data9_weight);
    fixpipeops1->AddOutputDesc("y", conv_tensor_desc);
    mul->AddInputDesc(conv_tensor_desc);
    mul->AddOutputDesc(conv_tensor_desc);
    out->AddInputDesc(conv_tensor_desc);

    NodePtr data_node = graph->AddNode(data);
    NodePtr data_node1 = graph->AddNode(data1);
    NodePtr data_node2 = graph->AddNode(data2);
    NodePtr data_node3 = graph->AddNode(data3);
    NodePtr data_node4 = graph->AddNode(data4);
    NodePtr data_node5 = graph->AddNode(data5);
    NodePtr data_node6 = graph->AddNode(data6);
    NodePtr data_node7 = graph->AddNode(data7);
    NodePtr data_node8 = graph->AddNode(data8);
    NodePtr data_node9 = graph->AddNode(data9);
    NodePtr transdata1_node = graph->AddNode(transdata1);
    NodePtr transdata2_node = graph->AddNode(transdata2);
    NodePtr conv_node = graph->AddNode(conv);
    NodePtr fixpipenode1 = graph->AddNode(fixpipeops1);
    NodePtr mulnode = graph->AddNode(mul);
    NodePtr outnode = graph->AddNode(out);
    const char tbe_bin[] = "tbe_bin";
    vector<char> buffer(tbe_bin, tbe_bin+strlen(tbe_bin));
    ge::OpKernelBinPtr tbe_kernel_ptr = std::make_shared<ge::OpKernelBin>(
            transdata1_node->GetName(), std::move(buffer));
    conv_node->GetOpDesc()->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, tbe_kernel_ptr);
    GraphUtils::AddEdge(data_node->GetOutDataAnchor(0),  transdata1_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(data_node1->GetOutDataAnchor(0),  transdata2_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(transdata1_node->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(transdata2_node->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(conv_node->GetOutDataAnchor(0),  fixpipenode1->GetInDataAnchor(0));
    GraphUtils::AddEdge(data_node1->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(1));
    GraphUtils::AddEdge(data_node2->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(2));
    GraphUtils::AddEdge(data_node3->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(3));
    GraphUtils::AddEdge(data_node4->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(4));
    GraphUtils::AddEdge(data_node5->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(5));
    GraphUtils::AddEdge(data_node6->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(6));
    GraphUtils::AddEdge(data_node7->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(7));
    GraphUtils::AddEdge(data_node8->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(8));
    GraphUtils::AddEdge(data_node9->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(9));
    GraphUtils::AddEdge(fixpipenode1->GetOutDataAnchor(0), mulnode->GetInDataAnchor(0));
    GraphUtils::AddEdge(mulnode->GetOutDataAnchor(0), outnode->GetInDataAnchor(0));
  }

  void BuildGraph3(ge::ComputeGraphPtr &graph) {
    ge::GeShape original_shape = ge::GeShape({3, 12, 5, 6});
    GraphConstructor test(graph, "", ge::FORMAT_NHWC, ge::DT_FLOAT,
                          original_shape);
    test.AddOpDesc(EN_IMPL_HW_TBE, "Convolution", "conv", "Conv2D", 1, 1)
            .AddOpDesc(EN_IMPL_HW_TBE, "ElemWise", "mul", "Mul", 2, 1)
            .AddOpDesc(EN_IMPL_HW_TBE, "ElemWise", "add", "Add", 1, 1)
            .SetInputs("mul", {"conv", "Data_0"})
            .SetInput("add", "mul")
            .SetInput("Data_1", "add:0");
    ge::NodePtr node = graph->FindNode("conv");
    (void)ge::AttrUtils::SetStr(node->GetOpDesc(), kSgtCubeVectorCoreType, "AiCore");
  }
  void BuildGraph4(ComputeGraphPtr &graph) {
    OpDescPtr data = std::make_shared<OpDesc>("DATA0", fe::DATA);
    OpDescPtr data1 = std::make_shared<OpDesc>("DATA1", fe::DATA);
    OpDescPtr data2 = std::make_shared<OpDesc>("DATA2", fe::DATA);
    OpDescPtr data3 = std::make_shared<OpDesc>("DATA3", fe::DATA);
    OpDescPtr data4 = std::make_shared<OpDesc>("DATA4", fe::DATA);
    OpDescPtr data5 = std::make_shared<OpDesc>("DATA5", fe::DATA);
    OpDescPtr data6 = std::make_shared<OpDesc>("DATA6", fe::DATA);
    OpDescPtr data7 = std::make_shared<OpDesc>("DATA7", fe::DATA);
    OpDescPtr data8 = std::make_shared<OpDesc>("DATA8", fe::DATA);
    OpDescPtr data9 = std::make_shared<OpDesc>("DATA9", fe::DATA);

    OpDescPtr transdata1 = std::make_shared<OpDesc>("transdata1", "TransData");
    OpDescPtr transdata2 = std::make_shared<OpDesc>("transdata2", "TransData");
    OpDescPtr conv = std::make_shared<OpDesc>("conv", "Conv2DBackpropInput");
    OpDescPtr fixpipeops1 = std::make_shared<OpDesc>("fixpipe", "FixPipe");
    OpDescPtr out = std::make_shared<OpDesc>("out", "NetOutput");

    SetPattern(conv, "Convolution");
    SetPattern(fixpipeops1, "fixpipe");
    SetTvmType(transdata1);
    SetTvmType(transdata2);
    SetTvmType(conv);
    SetTvmType(fixpipeops1);
    ge::AttrUtils::SetInt(transdata1, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetInt(transdata2, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetInt(conv, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetInt(fixpipeops1, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));

    ge::GeTensorDesc trans1_inputdesc(GeShape({3, 4, 5, 6}), ge::FORMAT_NHWC, ge::DT_FLOAT);
    trans1_inputdesc.SetOriginShape(GeShape({3, 4, 5, 6}));
    trans1_inputdesc.SetOriginFormat(ge::FORMAT_NHWC);
    ge::GeTensorDesc trans2_outputdesc(GeShape({3, 4, 5, 6, }), ge::FORMAT_FRACTAL_Z, ge::DT_FLOAT);
    trans2_outputdesc.SetOriginShape(GeShape({3, 4, 5, 6}));
    trans2_outputdesc.SetOriginFormat(ge::FORMAT_NHWC);
    ge::GeTensorDesc conv_tensor_desc(GeShape({3, 1, 5, 6, 16}), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
    conv_tensor_desc.SetOriginShape(GeShape({3, 4, 5, 6}));
    conv_tensor_desc.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data1_weight(GeShape({30, 1, 16, 16}), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data1_weight.SetOriginShape(GeShape({3, 4, 5, 6}));
    data1_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data2_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_UINT64);
    data2_weight.SetOriginShape(GeShape());
    data2_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data3_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
    data3_weight.SetOriginShape(GeShape());
    data3_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data4_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data4_weight.SetOriginShape(GeShape());
    data4_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data5_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_UINT64);
    data5_weight.SetOriginShape(GeShape());
    data5_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data6_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
    data6_weight.SetOriginShape(GeShape());
    data6_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data7_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data7_weight.SetOriginShape(GeShape());
    data7_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data8_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data8_weight.SetOriginShape(GeShape());
    data8_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data9_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_INT8);
    data9_weight.SetOriginShape(GeShape());
    data9_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    data->AddOutputDesc(conv_tensor_desc);
    data1->AddOutputDesc(data1_weight);
    data2->AddOutputDesc(data2_weight);
    data3->AddOutputDesc(data3_weight);
    data4->AddOutputDesc(data4_weight);
    data5->AddOutputDesc(data5_weight);
    data6->AddOutputDesc(data6_weight);
    data7->AddOutputDesc(data7_weight);
    data8->AddOutputDesc(data8_weight);
    data9->AddOutputDesc(data9_weight);

    transdata1->AddInputDesc(trans1_inputdesc);
    transdata1->AddOutputDesc(conv_tensor_desc);
    transdata2->AddInputDesc(trans1_inputdesc);
    transdata2->AddOutputDesc(trans2_outputdesc);
    conv->AddInputDesc(conv_tensor_desc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddOutputDesc(conv_tensor_desc);

    fixpipeops1->AddInputDesc("x1", conv_tensor_desc);
    fixpipeops1->AddInputDesc("x2", data1_weight);
    fixpipeops1->AddInputDesc("quant_scale_0", data2_weight);
    fixpipeops1->AddInputDesc("relu_weight_0", data3_weight);
    fixpipeops1->AddInputDesc("clip_value_0", data4_weight);
    fixpipeops1->AddInputDesc("quant_scale_1", data5_weight);
    fixpipeops1->AddInputDesc("relu_weight_1", data6_weight);
    fixpipeops1->AddInputDesc("clip_value_1", data7_weight);
    fixpipeops1->AddInputDesc("anti_quant_scale", data8_weight);
    fixpipeops1->AddInputDesc("anti_quant_offset", data9_weight);
    fixpipeops1->AddOutputDesc("y", conv_tensor_desc);

    out->AddInputDesc(conv_tensor_desc);

    NodePtr data_node = graph->AddNode(data);
    NodePtr data_node1 = graph->AddNode(data1);
    NodePtr data_node2 = graph->AddNode(data2);
    NodePtr data_node3 = graph->AddNode(data3);
    NodePtr data_node4 = graph->AddNode(data4);
    NodePtr data_node5 = graph->AddNode(data5);
    NodePtr data_node6 = graph->AddNode(data6);
    NodePtr data_node7 = graph->AddNode(data7);
    NodePtr data_node8 = graph->AddNode(data8);
    NodePtr data_node9 = graph->AddNode(data9);
    NodePtr transdata1_node = graph->AddNode(transdata1);
    NodePtr transdata2_node = graph->AddNode(transdata2);
    NodePtr conv_node = graph->AddNode(conv);
    NodePtr fixpipenode1 = graph->AddNode(fixpipeops1);
    NodePtr outnode = graph->AddNode(out);
    const char tbe_bin[] = "tbe_bin";
    vector<char> buffer(tbe_bin, tbe_bin+strlen(tbe_bin));
    ge::OpKernelBinPtr tbe_kernel_ptr = std::make_shared<ge::OpKernelBin>(
        transdata1_node->GetName(), std::move(buffer));
    transdata1_node->GetOpDesc()->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, tbe_kernel_ptr);
    conv_node->GetOpDesc()->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, tbe_kernel_ptr);
    GraphUtils::AddEdge(data_node->GetOutDataAnchor(0),  transdata1_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(data_node1->GetOutDataAnchor(0),  transdata2_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(transdata1_node->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(transdata2_node->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(conv_node->GetOutDataAnchor(0),  fixpipenode1->GetInDataAnchor(0));
    GraphUtils::AddEdge(data_node1->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(1));
    GraphUtils::AddEdge(data_node2->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(2));
    GraphUtils::AddEdge(data_node3->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(3));
    GraphUtils::AddEdge(data_node4->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(4));
    GraphUtils::AddEdge(data_node5->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(5));
    GraphUtils::AddEdge(data_node6->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(6));
    GraphUtils::AddEdge(data_node7->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(7));
    GraphUtils::AddEdge(data_node8->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(8));
    GraphUtils::AddEdge(data_node9->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(9));
    GraphUtils::AddEdge(fixpipenode1->GetOutDataAnchor(0), outnode->GetInDataAnchor(0));
  }

  void BuildGraph5(ComputeGraphPtr &graph) {
    OpDescPtr data = std::make_shared<OpDesc>("DATA0", fe::DATA);
    OpDescPtr data1 = std::make_shared<OpDesc>("DATA1", fe::DATA);
    OpDescPtr data2 = std::make_shared<OpDesc>("DATA2", fe::DATA);
    OpDescPtr data3 = std::make_shared<OpDesc>("DATA3", fe::DATA);
    OpDescPtr data4 = std::make_shared<OpDesc>("DATA4", fe::DATA);
    OpDescPtr data5 = std::make_shared<OpDesc>("DATA5", fe::DATA);
    OpDescPtr data6 = std::make_shared<OpDesc>("DATA6", fe::DATA);
    OpDescPtr data7 = std::make_shared<OpDesc>("DATA7", fe::DATA);
    OpDescPtr data8 = std::make_shared<OpDesc>("DATA8", fe::DATA);
    OpDescPtr data9 = std::make_shared<OpDesc>("DATA9", fe::DATA);

    OpDescPtr transdata1 = std::make_shared<OpDesc>("transdata1", "TransData");
    OpDescPtr transdata2 = std::make_shared<OpDesc>("transdata2", "TransData");
    OpDescPtr conv = std::make_shared<OpDesc>("conv", "Conv2DBackpropInput");
    OpDescPtr fixpipeops1 = std::make_shared<OpDesc>("fixpipe", "FixPipe");
    OpDescPtr out = std::make_shared<OpDesc>("out", "NetOutput");

    SetPattern(conv, "Convolution");
    SetPattern(fixpipeops1, "fixpipe");
    SetTvmType(transdata1);
    SetTvmType(transdata2);
    SetTvmType(conv);
    SetTvmType(fixpipeops1);
    ge::AttrUtils::SetInt(transdata1, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetInt(transdata2, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetInt(conv, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetInt(fixpipeops1, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));

    ge::GeTensorDesc trans1_inputdesc(GeShape({3, 4, 5, 6}), ge::FORMAT_NHWC, ge::DT_FLOAT);
    trans1_inputdesc.SetOriginShape(GeShape({3, 4, 5, 6}));
    trans1_inputdesc.SetOriginFormat(ge::FORMAT_NHWC);
    ge::GeTensorDesc trans2_outputdesc(GeShape({3, 4, 5, 6, }), ge::FORMAT_FRACTAL_Z, ge::DT_FLOAT);
    trans2_outputdesc.SetOriginShape(GeShape({3, 4, 5, 6}));
    trans2_outputdesc.SetOriginFormat(ge::FORMAT_NHWC);
    ge::GeTensorDesc conv_tensor_desc(GeShape({3, 1, 5, 6, 16}), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
    conv_tensor_desc.SetOriginShape(GeShape({3, 4, 5, 6}));
    conv_tensor_desc.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data1_weight(GeShape({30, 1, 16, 16}), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data1_weight.SetOriginShape(GeShape({3, 4, 5, 6}));
    data1_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data2_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_UINT64);
    data2_weight.SetOriginShape(GeShape());
    data2_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data3_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
    data3_weight.SetOriginShape(GeShape());
    data3_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data4_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data4_weight.SetOriginShape(GeShape());
    data4_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data5_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_UINT64);
    data5_weight.SetOriginShape(GeShape());
    data5_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data6_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
    data6_weight.SetOriginShape(GeShape());
    data6_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data7_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data7_weight.SetOriginShape(GeShape());
    data7_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data8_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data8_weight.SetOriginShape(GeShape());
    data8_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data9_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_INT8);
    data9_weight.SetOriginShape(GeShape());
    data9_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    data->AddOutputDesc(conv_tensor_desc);
    data1->AddOutputDesc(data1_weight);
    data2->AddOutputDesc(data2_weight);
    data3->AddOutputDesc(data3_weight);
    data4->AddOutputDesc(data4_weight);
    data5->AddOutputDesc(data5_weight);
    data6->AddOutputDesc(data6_weight);
    data7->AddOutputDesc(data7_weight);
    data8->AddOutputDesc(data8_weight);
    data9->AddOutputDesc(data9_weight);

    transdata1->AddInputDesc(trans1_inputdesc);
    transdata1->AddOutputDesc(conv_tensor_desc);
    transdata2->AddInputDesc(trans1_inputdesc);
    transdata2->AddOutputDesc(trans2_outputdesc);
    conv->AddInputDesc(conv_tensor_desc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddOutputDesc(conv_tensor_desc);

    fixpipeops1->AddInputDesc("x1", conv_tensor_desc);
    fixpipeops1->AddInputDesc("x2", data1_weight);
    fixpipeops1->AddInputDesc("quant_scale_0", data2_weight);
    fixpipeops1->AddInputDesc("relu_weight_0", data3_weight);
    fixpipeops1->AddInputDesc("clip_value_0", data4_weight);
    fixpipeops1->AddInputDesc("quant_scale_1", data5_weight);
    fixpipeops1->AddInputDesc("relu_weight_1", data6_weight);
    fixpipeops1->AddInputDesc("clip_value_1", data7_weight);
    fixpipeops1->AddInputDesc("anti_quant_scale", data8_weight);
    fixpipeops1->AddInputDesc("anti_quant_offset", data9_weight);
    fixpipeops1->AddOutputDesc("y", conv_tensor_desc);

    out->AddInputDesc(conv_tensor_desc);

    NodePtr data_node = graph->AddNode(data);
    NodePtr data_node1 = graph->AddNode(data1);
    NodePtr data_node2 = graph->AddNode(data2);
    NodePtr data_node3 = graph->AddNode(data3);
    NodePtr data_node4 = graph->AddNode(data4);
    NodePtr data_node5 = graph->AddNode(data5);
    NodePtr data_node6 = graph->AddNode(data6);
    NodePtr data_node7 = graph->AddNode(data7);
    NodePtr data_node8 = graph->AddNode(data8);
    NodePtr data_node9 = graph->AddNode(data9);
    NodePtr transdata1_node = graph->AddNode(transdata1);
    NodePtr transdata2_node = graph->AddNode(transdata2);
    NodePtr conv_node = graph->AddNode(conv);
    NodePtr fixpipenode1 = graph->AddNode(fixpipeops1);
    NodePtr outnode = graph->AddNode(out);
    const char tbe_bin[] = "tbe_bin";
    vector<char> buffer(tbe_bin, tbe_bin+strlen(tbe_bin));
    ge::OpKernelBinPtr tbe_kernel_ptr = std::make_shared<ge::OpKernelBin>(
        transdata1_node->GetName(), std::move(buffer));
    transdata1_node->GetOpDesc()->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, tbe_kernel_ptr);
    conv_node->GetOpDesc()->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, tbe_kernel_ptr);
    GraphUtils::AddEdge(data_node->GetOutDataAnchor(0),  transdata1_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(data_node1->GetOutDataAnchor(0),  transdata2_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(transdata1_node->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(transdata2_node->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(conv_node->GetOutDataAnchor(0),  fixpipenode1->GetInDataAnchor(1));
    GraphUtils::AddEdge(data_node1->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(0));
    GraphUtils::AddEdge(data_node2->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(2));
    GraphUtils::AddEdge(data_node3->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(3));
    GraphUtils::AddEdge(data_node4->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(4));
    GraphUtils::AddEdge(data_node5->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(5));
    GraphUtils::AddEdge(data_node6->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(6));
    GraphUtils::AddEdge(data_node7->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(7));
    GraphUtils::AddEdge(data_node8->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(8));
    GraphUtils::AddEdge(data_node9->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(9));
    GraphUtils::AddEdge(fixpipenode1->GetOutDataAnchor(0), outnode->GetInDataAnchor(0));
  }


  void BuildGraph6(ComputeGraphPtr &graph) {
    OpDescPtr conv1 = std::make_shared<OpDesc>("conv1", "Conv2D");
    OpDescPtr fixpipeops1 = std::make_shared<OpDesc>("fixpipe1", "FixPipe");
    OpDescPtr conv2 = std::make_shared<OpDesc>("conv2", "Conv2D");
    OpDescPtr fixpipeops2 = std::make_shared<OpDesc>("fixpipe2", "FixPipe");
    ge::GeTensorDesc trans1_inputdesc(GeShape({3, 4, 5, 6}), ge::FORMAT_NHWC, ge::DT_FLOAT);
    trans1_inputdesc.SetOriginShape(GeShape({3, 4, 5, 6}));
    trans1_inputdesc.SetOriginFormat(ge::FORMAT_NHWC);
    (void)ge::AttrUtils::SetInt(conv1, "_fixpipe_scope", 222);
    (void)ge::AttrUtils::SetInt(fixpipeops1, "_fixpipe_scope", 222);
    conv1->AddOutputDesc("x1", trans1_inputdesc);
    fixpipeops1->AddInputDesc("x1", trans1_inputdesc);
    fixpipeops1->AddOutputDesc("y", trans1_inputdesc);
    conv2->AddInputDesc("x1", trans1_inputdesc);
    conv2->AddOutputDesc("y", trans1_inputdesc);
    fixpipeops2->AddInputDesc("x1", trans1_inputdesc);

    NodePtr conv_node1 = graph->AddNode(conv1);
    NodePtr fixpipenode1 = graph->AddNode(fixpipeops1);
    NodePtr conv_node2 = graph->AddNode(conv2);
    NodePtr fixpipenode2 = graph->AddNode(fixpipeops2);
    GraphUtils::AddEdge(conv_node1->GetOutDataAnchor(0),  fixpipenode1->GetInDataAnchor(0));
    GraphUtils::AddEdge(fixpipenode1->GetOutDataAnchor(0),  conv_node2->GetInDataAnchor(0));
    GraphUtils::AddEdge(conv_node2->GetOutDataAnchor(0),  fixpipenode2->GetInDataAnchor(0));
  }

  void BuildGraph7(ComputeGraphPtr &graph) {
    OpDescPtr data = std::make_shared<OpDesc>("DATA0", fe::DATA);
    OpDescPtr data1 = std::make_shared<OpDesc>("DATA1", fe::DATA);
    OpDescPtr data2 = std::make_shared<OpDesc>("DATA2", fe::DATA);
    OpDescPtr data3 = std::make_shared<OpDesc>("DATA3", fe::DATA);
    OpDescPtr data4 = std::make_shared<OpDesc>("DATA4", fe::DATA);
    OpDescPtr data5 = std::make_shared<OpDesc>("DATA5", fe::DATA);
    OpDescPtr data6 = std::make_shared<OpDesc>("DATA6", fe::DATA);
    OpDescPtr data7 = std::make_shared<OpDesc>("DATA7", fe::DATA);
    OpDescPtr data8 = std::make_shared<OpDesc>("DATA8", fe::DATA);
    OpDescPtr data9 = std::make_shared<OpDesc>("DATA9", fe::DATA);
    OpDescPtr data10 = std::make_shared<OpDesc>("DATA10", fe::DATA);
    OpDescPtr data11 = std::make_shared<OpDesc>("DATA11", fe::DATA);
    OpDescPtr data12 = std::make_shared<OpDesc>("DATA12", fe::DATA);
    OpDescPtr data13 = std::make_shared<OpDesc>("DATA13", fe::DATA);
    OpDescPtr data14 = std::make_shared<OpDesc>("DATA14", fe::DATA);
    OpDescPtr data15 = std::make_shared<OpDesc>("DATA15", fe::DATA);
    OpDescPtr data16 = std::make_shared<OpDesc>("DATA16", fe::DATA);
    OpDescPtr data17 = std::make_shared<OpDesc>("DATA17", fe::DATA);
    OpDescPtr data18 = std::make_shared<OpDesc>("DATA18", fe::DATA);
    OpDescPtr data19 = std::make_shared<OpDesc>("DATA19", fe::DATA);
    OpDescPtr data20 = std::make_shared<OpDesc>("DATA20", fe::DATA);
    OpDescPtr data21 = std::make_shared<OpDesc>("DATA21", fe::DATA);
    OpDescPtr data22 = std::make_shared<OpDesc>("DATA22", fe::DATA);

    OpDescPtr transdata1 = std::make_shared<OpDesc>("transdata1", "TransData");
    OpDescPtr transdata2 = std::make_shared<OpDesc>("transdata2", "TransData");
    OpDescPtr transdata3 = std::make_shared<OpDesc>("transdata3", "TransData");
    OpDescPtr transdata4 = std::make_shared<OpDesc>("transdata4", "TransData");

    OpDescPtr conv = std::make_shared<OpDesc>("conv", "Conv2DBackpropInput");
    OpDescPtr fixpipeops1 = std::make_shared<OpDesc>("fixpipe", "FixPipe");
    OpDescPtr out = std::make_shared<OpDesc>("out", "NetOutput");

    SetPattern(conv, "Convolution");
    SetPattern(fixpipeops1, "fixpipe");
    SetTvmType(transdata1);
    SetTvmType(transdata2);
    SetTvmType(transdata3);
    SetTvmType(transdata4);
    SetTvmType(conv);
    SetTvmType(fixpipeops1);
    ge::AttrUtils::SetInt(transdata1, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetInt(transdata2, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetInt(transdata3, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetInt(transdata4, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetInt(conv, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));
    ge::AttrUtils::SetInt(fixpipeops1, FE_IMPLY_TYPE, static_cast<int>(OpImplType::EN_IMPL_HW_TBE));

    ge::GeTensorDesc trans1_inputdesc(GeShape({3, 4, 5, 6}), ge::FORMAT_NHWC, ge::DT_FLOAT);
    trans1_inputdesc.SetOriginShape(GeShape({3, 4, 5, 6}));
    trans1_inputdesc.SetOriginFormat(ge::FORMAT_NHWC);
    ge::GeTensorDesc trans2_outputdesc(GeShape({3, 4, 5, 6, }), ge::FORMAT_FRACTAL_Z, ge::DT_FLOAT);
    trans2_outputdesc.SetOriginShape(GeShape({3, 4, 5, 6}));
    trans2_outputdesc.SetOriginFormat(ge::FORMAT_NHWC);
    ge::GeTensorDesc conv_tensor_desc(GeShape({3, 1, 5, 6, 16}), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
    conv_tensor_desc.SetOriginShape(GeShape({3, 4, 5, 6}));
    conv_tensor_desc.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data1_weight(GeShape({30, 1, 16, 16}), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data1_weight.SetOriginShape(GeShape({3, 4, 5, 6}));
    data1_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data2_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_UINT64);
    data2_weight.SetOriginShape(GeShape());
    data2_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data3_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
    data3_weight.SetOriginShape(GeShape());
    data3_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data4_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data4_weight.SetOriginShape(GeShape());
    data4_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data5_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_UINT64);
    data5_weight.SetOriginShape(GeShape());
    data5_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data6_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
    data6_weight.SetOriginShape(GeShape());
    data6_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data7_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data7_weight.SetOriginShape(GeShape());
    data7_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data8_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT16);
    data8_weight.SetOriginShape(GeShape());
    data8_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    ge::GeTensorDesc data9_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_INT8);
    data9_weight.SetOriginShape(GeShape());
    data9_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

    data->AddOutputDesc(conv_tensor_desc);
    data1->AddOutputDesc(data1_weight);
    data2->AddOutputDesc(data2_weight);
    data3->AddOutputDesc(data3_weight);
    data4->AddOutputDesc(data4_weight);
    data5->AddOutputDesc(data5_weight);
    data6->AddOutputDesc(data6_weight);
    data7->AddOutputDesc(data7_weight);
    data8->AddOutputDesc(data8_weight);
    data9->AddOutputDesc(data9_weight);
    data10->AddOutputDesc(data1_weight);
    data11->AddOutputDesc(data2_weight);
    data12->AddOutputDesc(data3_weight);
    data13->AddOutputDesc(data4_weight);
    data14->AddOutputDesc(data5_weight);
    data15->AddOutputDesc(data6_weight);
    data16->AddOutputDesc(data7_weight);
    data17->AddOutputDesc(data8_weight);
    data18->AddOutputDesc(data9_weight);
    data19->AddOutputDesc(data1_weight);
    data20->AddOutputDesc(data2_weight);
    data21->AddOutputDesc(data3_weight);
    data22->AddOutputDesc(data4_weight);

    transdata1->AddInputDesc(trans1_inputdesc);
    transdata1->AddOutputDesc(conv_tensor_desc);
    transdata2->AddInputDesc(trans1_inputdesc);
    transdata2->AddOutputDesc(trans2_outputdesc);
    transdata3->AddInputDesc(trans1_inputdesc);
    transdata3->AddOutputDesc(trans2_outputdesc);
    transdata4->AddInputDesc(trans1_inputdesc);
    transdata4->AddOutputDesc(trans2_outputdesc);
    conv->AddInputDesc(conv_tensor_desc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddInputDesc(conv_tensor_desc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddInputDesc(trans2_outputdesc);
    conv->AddOutputDesc(conv_tensor_desc);

    fixpipeops1->AddInputDesc("x1", conv_tensor_desc);
    fixpipeops1->AddInputDesc("x2", data1_weight);
    fixpipeops1->AddInputDesc("quant_scale_0", data2_weight);
    fixpipeops1->AddInputDesc("relu_weight_0", data3_weight);
    fixpipeops1->AddInputDesc("clip_value_0", data4_weight);
    fixpipeops1->AddInputDesc("quant_scale_1", data5_weight);
    fixpipeops1->AddInputDesc("relu_weight_1", data6_weight);
    fixpipeops1->AddInputDesc("clip_value_1", data7_weight);
    fixpipeops1->AddInputDesc("anti_quant_scale", data8_weight);
    fixpipeops1->AddInputDesc("anti_quant_offset", data9_weight);
    fixpipeops1->AddOutputDesc("y", conv_tensor_desc);

    out->AddInputDesc(conv_tensor_desc);

    NodePtr data_node = graph->AddNode(data);
    NodePtr data_node1 = graph->AddNode(data1);
    NodePtr data_node2 = graph->AddNode(data2);
    NodePtr data_node3 = graph->AddNode(data3);
    NodePtr data_node4 = graph->AddNode(data4);
    NodePtr data_node5 = graph->AddNode(data5);
    NodePtr data_node6 = graph->AddNode(data6);
    NodePtr data_node7 = graph->AddNode(data7);
    NodePtr data_node8 = graph->AddNode(data8);
    NodePtr data_node9 = graph->AddNode(data9);
    NodePtr data_node10= graph->AddNode(data10);
    NodePtr data_node11 = graph->AddNode(data11);
    NodePtr data_node12 = graph->AddNode(data12);
    NodePtr data_node13 = graph->AddNode(data13);
    NodePtr data_node14= graph->AddNode(data14);
    NodePtr data_node15 = graph->AddNode(data15);
    NodePtr data_node16 = graph->AddNode(data16);
    NodePtr data_node17 = graph->AddNode(data17);
    NodePtr data_node18 = graph->AddNode(data18);
    NodePtr data_node19 = graph->AddNode(data19);
    NodePtr data_node20 = graph->AddNode(data20);
    NodePtr data_node21 = graph->AddNode(data21);
    NodePtr data_node22 = graph->AddNode(data22);

    NodePtr transdata1_node = graph->AddNode(transdata1);
    NodePtr transdata2_node = graph->AddNode(transdata2);
    NodePtr transdata3_node = graph->AddNode(transdata3);
    NodePtr transdata4_node = graph->AddNode(transdata4);
    NodePtr conv_node = graph->AddNode(conv);
    NodePtr fixpipenode1 = graph->AddNode(fixpipeops1);
    NodePtr outnode = graph->AddNode(out);
    const char tbe_bin[] = "tbe_bin";
    vector<char> buffer(tbe_bin, tbe_bin+strlen(tbe_bin));
    ge::OpKernelBinPtr tbe_kernel_ptr = std::make_shared<ge::OpKernelBin>(
        transdata1_node->GetName(), std::move(buffer));
    transdata1_node->GetOpDesc()->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, tbe_kernel_ptr);
    conv_node->GetOpDesc()->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, tbe_kernel_ptr);
    GraphUtils::AddEdge(data_node->GetOutDataAnchor(0),  transdata1_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(data_node1->GetOutDataAnchor(0),  transdata2_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(data_node10->GetOutDataAnchor(0),  transdata3_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(data_node11->GetOutDataAnchor(0),  transdata4_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(transdata1_node->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(transdata2_node->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(1));
    GraphUtils::AddEdge(data_node11->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(2));
    GraphUtils::AddEdge(data_node12->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(3));
    GraphUtils::AddEdge(data_node13->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(4));
    GraphUtils::AddEdge(data_node14->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(5));
    GraphUtils::AddEdge(data_node15->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(6));
    GraphUtils::AddEdge(data_node16->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(7));
    GraphUtils::AddEdge(data_node17->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(8));
    GraphUtils::AddEdge(data_node18->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(9));
    GraphUtils::AddEdge(data_node19->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(10));
    GraphUtils::AddEdge(data_node20->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(11));
    GraphUtils::AddEdge(data_node21->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(12));
    GraphUtils::AddEdge(data_node22->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(13));
    GraphUtils::AddEdge(transdata3_node->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(14));
    GraphUtils::AddEdge(transdata4_node->GetOutDataAnchor(0),  conv_node->GetInDataAnchor(15));
    GraphUtils::AddEdge(conv_node->GetOutDataAnchor(0),  fixpipenode1->GetInDataAnchor(0));
    GraphUtils::AddEdge(data_node1->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(1));
    GraphUtils::AddEdge(data_node2->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(2));
    GraphUtils::AddEdge(data_node3->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(3));
    GraphUtils::AddEdge(data_node4->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(4));
    GraphUtils::AddEdge(data_node5->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(5));
    GraphUtils::AddEdge(data_node6->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(6));
    GraphUtils::AddEdge(data_node7->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(7));
    GraphUtils::AddEdge(data_node8->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(8));
    GraphUtils::AddEdge(data_node9->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(9));
    GraphUtils::AddEdge(fixpipenode1->GetOutDataAnchor(0), outnode->GetInDataAnchor(0));
  }

};

TEST_F(FIXPIPE_UB_ST, pass_case2) {
  Configuration::Instance(AI_CORE_NAME).content_map_.clear();
  PlatformUtils::Instance().soc_version_ = "Ascend310B1";
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V300);
  PlatformInfoManager::Instance().opti_compilation_info_.soc_version = "Ascend310B1";
  PlatformInfoManager::Instance().opti_compilation_infos_.SetSocVersion("Ascend310B1");

  ComputeGraphPtr graph_out = std::make_shared<ComputeGraph>("test");
  BuildGraph2(graph_out);
  graph_out->TopologicalSorting();
  graph_out->Dump();
  // BufferFusion(graph, graph_out);
  std::shared_ptr<GraphComm> graph_comm_ptr = std::make_shared<GraphComm>("engineName");
  graph_comm_ptr->Initialize();
  std::shared_ptr<FusionPriorityManager> fusion_priority_mgr_ptr =
          std::make_shared<FusionPriorityManager>("engineName", nullptr);
  std::shared_ptr<FusionCycleDetector> cycle_detector;
  FE_MAKE_SHARED(cycle_detector = std::make_shared<FusionCycleDetector>(),);
  BufferFusionOptimizerPtr buffer_fusion_optimizer = std::make_shared<BufferFusionOptimizer>();
  buffer_fusion_optimizer->Initialize(*graph_out);
  std::shared_ptr<BufferFusion> sub_graph_optimizer_ptr =
          std::make_shared<BufferFusion>(graph_comm_ptr, fusion_priority_mgr_ptr, nullptr);
  std::shared_ptr<UbPassManager> tbe_ub_fusion_pass = std::make_shared<UbPassManager>();

  std::cout << "FIXPIPE_UB_ST UB fusion before" << std::endl;
  DumpTestGraph(graph_out);

  sub_graph_optimizer_ptr->engine_name_ = fe::AI_CORE_NAME;
  // find sub-graphs that match UB fusion pattern
  BufferFusionPassRunner *fixpipeubfusion = new(std::nothrow) BufferFusionPassRunner(
          "TbeFixPipeFusionPass", []() -> BufferFusionPassBase * { return new(std::nothrow) TbeFixPipeFusionPass(); },
          cycle_detector, buffer_fusion_optimizer);
  tbe_ub_fusion_pass->AddPass("TbeFixPipeFusionPass", AI_CORE_NAME, fixpipeubfusion, UB_FUSION);
  tbe_ub_fusion_pass->Run(*graph_out);
  std::cout << "fixpipe_test : after fusion " << std::endl;
  DumpTestGraph(graph_out);
  sub_graph_optimizer_ptr->BuildFusionGraph(*graph_out);
  int find = 0;
  std::cout << "fixpipe_test : ub fusion result" << std::endl;
  DumpTestGraph(graph_out);
  for (auto &node : graph_out->GetDirectNode()) {
    if (node->GetType() == "Conv2D" && node->GetName() == "convfixpipe") {
      find = 1;
      break;
    }
  }
  EXPECT_EQ(find, 0);

  PlatformInfoManager::Instance().opti_compilation_info_.soc_version = "Ascend310";
  PlatformInfoManager::Instance().opti_compilation_infos_.SetSocVersion("Ascend310");
  PlatformUtils::Instance().soc_version_ = "Ascend310";
}

TEST_F(FIXPIPE_UB_ST, pass_case3) {
  PlatformUtils::Instance().soc_version_ = "Ascend310B1";
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V300);
  PlatformInfoManager::Instance().opti_compilation_info_.soc_version = "Ascend310B1";
  PlatformInfoManager::Instance().opti_compilation_infos_.SetSocVersion("Ascend310B1");

  ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>("test");
  BuildGraph3(graph);
  std::shared_ptr<GraphComm> graph_comm_ptr = std::make_shared<GraphComm>("engineName");
  graph_comm_ptr->Initialize();
  std::shared_ptr<FusionPriorityManager> fusion_priority_mgr_ptr =
      std::make_shared<FusionPriorityManager>("engineName", nullptr);
  std::vector<BufferFusionInfo> sorted_buffer_fusion_vec = SortedBufferFusionFun();
  fusion_priority_mgr_ptr->sorted_buffer_fusion_vec_ = sorted_buffer_fusion_vec;
  shared_ptr <BufferFusion> graph_builder(new BufferFusion(graph_comm_ptr, fusion_priority_mgr_ptr, nullptr));

  graph_builder->engine_name_ = fe::AI_CORE_NAME;
  graph_builder->MatchFusionPatternFromGraph(*graph);
  graph_builder->BuildFusionGraph(*graph);

  uint32_t id = 0;
  int find = 0;
  cerr << endl;
  cerr << "UB_FUSION_UT_COMMON_RULES0 UB fusion result" << endl;
  for (auto &node : graph->GetDirectNode()) {
    cerr << "id:" << id << endl;
    uint32_t scope_id = 0;
    cerr << "name: " << node->GetName() << ", type:" << node->GetOpDesc()->GetType() << endl;
    cerr << "name:" <<  node->GetName() << endl;
    if (node->GetOpDesc()->GetType() == "Mul" && node->GetName() == "muladd") {
      find = 1;
    }
    if (AttrUtils::GetInt(node->GetOpDesc(), SCOPE_ID_ATTR, scope_id)) {
      cerr << "scope id : " << scope_id << endl;
    }
    id++;
  }
  EXPECT_EQ(find, 1);

  PlatformInfoManager::Instance().opti_compilation_info_.soc_version = "Ascend310";
  PlatformInfoManager::Instance().opti_compilation_infos_.SetSocVersion("Ascend310");
  PlatformUtils::Instance().soc_version_ = "Ascend310";
}

TEST_F(FIXPIPE_UB_ST, weight_is_c04) {
  std::string soc_version = "Ascend310B1";
  PlatformInfoManager::Instance().opti_compilation_info_.soc_version = soc_version;
  PlatformInfoManager::Instance().opti_compilation_infos_.SetSocVersion(soc_version);
  PlatformUtils::Instance().soc_version_ = soc_version;
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::SupportFixpipe)] = 1;

  ComputeGraphPtr graph_out = std::make_shared<ComputeGraph>("test");
  BuildGraph(graph_out);
  for (auto node : graph_out->GetDirectNode()) {
    if (node->GetName() == "transdata2") {
      node->GetOpDesc()->MutableOutputDesc(0)->SetFormat(ge::FORMAT_FRACTAL_Z_C04);
    }
    if (node->GetName() == "conv") {
      node->GetOpDesc()->MutableInputDesc(1)->SetFormat(ge::FORMAT_FRACTAL_Z_C04);
    }
  }
  graph_out->TopologicalSorting();
  graph_out->Dump();
  // BufferFusion(graph, graph_out);
  std::shared_ptr<GraphComm> graph_comm_ptr = std::make_shared<GraphComm>("engineName");
  graph_comm_ptr->Initialize();
  std::shared_ptr<FusionPriorityManager> fusion_priority_mgr_ptr =
          std::make_shared<FusionPriorityManager>("engineName", nullptr);

  std::shared_ptr<BufferFusion> sub_graph_optimizer_ptr =
    std::make_shared<BufferFusion>(graph_comm_ptr, fusion_priority_mgr_ptr, nullptr);
  std::shared_ptr<UbPassManager> tbe_ub_fusion_pass =
    std::make_shared<UbPassManager>();

  std::cout << "FIXPIPE_UB_ST UB fusion before" << std::endl;
  DumpTestGraph(graph_out);

  sub_graph_optimizer_ptr->engine_name_ = fe::AI_CORE_NAME;
  // find sub-graphs that match UB fusion pattern
  std::shared_ptr<FusionCycleDetector> cycle_detector = std::make_shared<FusionCycleDetector>();
  BufferFusionOptimizerPtr buffer_fusion_optimizer = std::make_shared<BufferFusionOptimizer>();
  buffer_fusion_optimizer->Initialize(*graph_out);
  BufferFusionPassRunner *fixpipeubfusion = new(std::nothrow) BufferFusionPassRunner(
      "TbeFixPipeFusionPass", []() -> BufferFusionPassBase * { return new(std::nothrow) TbeFixPipeFusionPass(); },
      cycle_detector, buffer_fusion_optimizer);
  tbe_ub_fusion_pass->AddPass("TbeFixPipeFusionPass", AI_CORE_NAME, fixpipeubfusion, UB_FUSION);

  tbe_ub_fusion_pass->Run(*graph_out);
  std::cout << "fixpipe_test : after fusion " << std::endl;
  DumpTestGraph(graph_out);
  sub_graph_optimizer_ptr->BuildFusionGraph(*graph_out);
  int find = 0;
  std::cout << "fixpipe_test : ub fusion result" << std::endl;
  DumpTestGraph(graph_out);
  for (auto &node : graph_out->GetDirectNode()) {
    if (node->GetType() == "Conv2D" && node->GetName() == "convfixpipe") {
      find = 1;
      break;
    }
  }
  EXPECT_EQ(find, 1);
  PlatformUtils::Instance().soc_version_ = "Ascend310";
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::SupportFixpipe)] = 0;
}

TEST_F(FIXPIPE_UB_ST, pass_case6) {
  std::string soc_version = "Ascend310B1";
  PlatformInfoManager::Instance().opti_compilation_info_.soc_version = soc_version;
  PlatformInfoManager::Instance().opti_compilation_infos_.SetSocVersion(soc_version);
  PlatformUtils::Instance().soc_version_ = soc_version;

  ComputeGraphPtr graph_out = std::make_shared<ComputeGraph>("test");
  BuildGraph5(graph_out);
  graph_out->TopologicalSorting();
  graph_out->Dump();
  // BufferFusion(graph, graph_out);
  std::shared_ptr<GraphComm> graph_comm_ptr = std::make_shared<GraphComm>("engineName");
  graph_comm_ptr->Initialize();
  std::shared_ptr<FusionPriorityManager> fusion_priority_mgr_ptr =
      std::make_shared<FusionPriorityManager>("engineName", nullptr);
  std::shared_ptr<FusionCycleDetector> cycle_detector;
  FE_MAKE_SHARED(cycle_detector = std::make_shared<FusionCycleDetector>(),);
  BufferFusionOptimizerPtr buffer_fusion_optimizer = std::make_shared<BufferFusionOptimizer>();
  buffer_fusion_optimizer->Initialize(*graph_out);
  std::shared_ptr<BufferFusion> sub_graph_optimizer_ptr =
      std::make_shared<BufferFusion>(graph_comm_ptr, fusion_priority_mgr_ptr, nullptr);
  std::shared_ptr<UbPassManager> tbe_ub_fusion_pass = std::make_shared<UbPassManager>();

  std::cout << "FIXPIPE_UB_ST UB fusion before" << std::endl;
  DumpTestGraph(graph_out);

  sub_graph_optimizer_ptr->engine_name_ = fe::AI_CORE_NAME;
  // find sub-graphs that match UB fusion pattern
  BufferFusionPassRunner *fixpipeubfusion = new(std::nothrow) BufferFusionPassRunner(
      "TbeFixPipeFusionPass", []() -> BufferFusionPassBase * { return new(std::nothrow) TbeFixPipeFusionPass(); },
      cycle_detector, buffer_fusion_optimizer);
  tbe_ub_fusion_pass->AddPass("TbeFixPipeFusionPass", AI_CORE_NAME, fixpipeubfusion, UB_FUSION);

  EXPECT_EQ(tbe_ub_fusion_pass->Run(*graph_out), fe::SUCCESS);
  std::cout << "fixpipe_test : after fusion " << std::endl;
  DumpTestGraph(graph_out);
}

TEST_F(FIXPIPE_UB_ST, pass_case7) {
  PlatformUtils::Instance().soc_version_ = "Ascend310B1";
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::SupportFixpipe)] = 1;
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::IsaArchVersion)] = static_cast<int64_t>(ISAArchVersion::EN_ISA_ARCH_V300);

  ComputeGraphPtr graph_out = std::make_shared<ComputeGraph>("test");
  BuildGraph7(graph_out);
  for (auto node : graph_out->GetDirectNode()) {
    if (node->GetName() == "transdata2") {
      node->GetOpDesc()->MutableOutputDesc(0)->SetFormat(ge::FORMAT_FRACTAL_Z_C04);
    }
    if (node->GetName() == "conv") {
      node->GetOpDesc()->MutableInputDesc(1)->SetFormat(ge::FORMAT_FRACTAL_Z_C04);
    }
  }
  graph_out->TopologicalSorting();
  graph_out->Dump();
  // BufferFusion(graph, graph_out);
  std::shared_ptr<GraphComm> graph_comm_ptr = std::make_shared<GraphComm>("engineName");
  graph_comm_ptr->Initialize();
  std::shared_ptr<FusionPriorityManager> fusion_priority_mgr_ptr =
      std::make_shared<FusionPriorityManager>("engineName", nullptr);
  std::shared_ptr<FusionCycleDetector> cycle_detector;
  FE_MAKE_SHARED(cycle_detector = std::make_shared<FusionCycleDetector>(),);
  BufferFusionOptimizerPtr buffer_fusion_optimizer = std::make_shared<BufferFusionOptimizer>();
  buffer_fusion_optimizer->Initialize(*graph_out);
  std::shared_ptr<BufferFusion> sub_graph_optimizer_ptr =
      std::make_shared<BufferFusion>(graph_comm_ptr, fusion_priority_mgr_ptr, nullptr);
  std::shared_ptr<UbPassManager> tbe_ub_fusion_pass = std::make_shared<UbPassManager>();

  std::cout << "FIXPIPE_UB_ST UB fusion before" << std::endl;
  DumpTestGraph(graph_out);

  sub_graph_optimizer_ptr->engine_name_ = fe::AI_CORE_NAME;
  // find sub-graphs that match UB fusion pattern
  BufferFusionPassRunner *fixpipeubfusion = new(std::nothrow) BufferFusionPassRunner(
      "TbeFixPipeFusionPass", []() -> BufferFusionPassBase * { return new(std::nothrow) TbeFixPipeFusionPass(); },
      cycle_detector, buffer_fusion_optimizer);
  tbe_ub_fusion_pass->AddPass("TbeFixPipeFusionPass", AI_CORE_NAME, fixpipeubfusion, UB_FUSION);

  tbe_ub_fusion_pass->Run(*graph_out);
  std::cout << "fixpipe_test : after fusion " << std::endl;
  DumpTestGraph(graph_out);
  sub_graph_optimizer_ptr->BuildFusionGraph(*graph_out);
  std::cout << "fixpipe_test : ub fusion result" << std::endl;
  DumpTestGraph(graph_out);
  int find = 0;
  for (auto &node : graph_out->GetDirectNode()) {
    if (node->GetType() == "Conv2DBackpropInput" && node->GetName() == "convfixpipe") {
      find = 1;
      break;
    }
  }
  EXPECT_EQ(find, 1);
  PlatformUtils::Instance().pm_item_vec_[static_cast<size_t>(PlatformUtils::PlatformInfoItem::SupportFixpipe)] = 0;
}

TEST_F(FIXPIPE_UB_ST, pass_case8) {
  ComputeGraphPtr graph_out = std::make_shared<ComputeGraph>("test");
  OpDescPtr conv1 = std::make_shared<OpDesc>("conv1", "Conv2D");
  OpDescPtr fixpipeops1 = std::make_shared<OpDesc>("fixpipe1", "FixPipe");
  OpDescPtr fixpipeops2 = std::make_shared<OpDesc>("fixpipe2", "FixPipe");
  OpDescPtr data1 = std::make_shared<OpDesc>("DATA1", fe::DATA);
  OpDescPtr data2 = std::make_shared<OpDesc>("DATA2", fe::DATA);
  OpDescPtr data3 = std::make_shared<OpDesc>("DATA0", fe::DATA);
  OpDescPtr data4 = std::make_shared<OpDesc>("DATA4", fe::DATA);

  ge::GeTensorDesc tensor1(GeShape({3, 1, 5, 6, 16}), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
  ge::GeTensorDesc tensor2(GeShape({3, 4, 5, 6}), ge::FORMAT_NHWC, ge::DT_FLOAT);

  ge::GeTensorDesc data1_weight(GeShape({30, 1, 16, 16}), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
  data1_weight.SetOriginShape(GeShape({3, 4, 5, 6}));
  data1_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);
  ge::GeTensorDesc data2_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
  data2_weight.SetOriginShape(GeShape({3, 4, 5, 6}));
  data2_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);
  ge::GeTensorDesc data3_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
  data3_weight.SetOriginShape(GeShape({3, 4, 5, 6}));
  data3_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);
  ge::GeTensorDesc data4_weight(GeShape(), ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
  data4_weight.SetOriginShape(GeShape({3, 4, 5, 6}));
  data4_weight.SetOriginFormat(ge::FORMAT_NC1HWC0);

  data1->AddOutputDesc(data1_weight);
  data2->AddOutputDesc(data2_weight);
  data3->AddOutputDesc(data3_weight);
  data4->AddOutputDesc(data4_weight);

  tensor1.SetOriginShape(GeShape({3, 4, 5, 6}));
  tensor1.SetOriginFormat(ge::FORMAT_NHWC);
  tensor2.SetOriginShape(GeShape({3, 4, 5, 6}));
  tensor2.SetOriginFormat(ge::FORMAT_NHWC);
  conv1->AddInputDesc("x1", tensor1);
  conv1->AddInputDesc("x2", tensor1);
  conv1->AddOutputDesc("y", tensor1);
  fixpipeops1->AddInputDesc("x1", tensor1);
  fixpipeops1->AddInputDesc("x2", tensor1);
  fixpipeops1->AddOutputDesc("y", tensor1);
  fixpipeops2->AddInputDesc("x1", tensor1);
  fixpipeops2->AddInputDesc("x2", tensor1);
  fixpipeops2->AddOutputDesc("y", tensor2);
  SetPattern(conv1, "Convolution");
  SetPattern(fixpipeops1, "fixpipe");
  SetPattern(fixpipeops2, "fixpipe");  
  NodePtr conv_node1 = graph_out->AddNode(conv1);
  NodePtr fixpipenode1 = graph_out->AddNode(fixpipeops1);
  NodePtr fixpipenode2 = graph_out->AddNode(fixpipeops2);
  NodePtr data_node1 = graph_out->AddNode(data1);
  NodePtr data_node2 = graph_out->AddNode(data2);
  NodePtr data_node3 = graph_out->AddNode(data3);
  NodePtr data_node4 = graph_out->AddNode(data4);
  string conv_op_slice_info = "{\"_op_slice_info\": {\"splitMaps\": [{\"inputList\": [{\"idx\": 0, \"axis\": [0], \"headOverLap\": [-1], \"tailOverLap\": [-1]}], \"outputList\": [{\"idx\": 0, \"axis\": [0]}]}, {\"inputList\": [{\"idx\": 0, \"axis\": [2], \"headOverLap\": [-1], \"tailOverLap\": [-1]}], \"outputList\": [{\"idx\": 0, \"axis\": [2]}]}, {\"inputList\": [{\"idx\": 0, \"axis\": [3], \"headOverLap\": [-1], \"tailOverLap\": [-1]}], \"outputList\": [{\"idx\": 0, \"axis\": [3]}]}]}}";
  string fixpipe1_op_slice_info = "{\"_op_slice_info\": {\"splitMaps\": [{\"inputList\": [{\"idx\": 0, \"axis\": [0], \"headOverLap\": [-1], \"tailOverLap\": [-1]}], \"outputList\": [{\"idx\": 0, \"axis\": [0]}]}, {\"inputList\": [{\"idx\": 0, \"axis\": [2], \"headOverLap\": [-1], \"tailOverLap\": [-1]}], \"outputList\": [{\"idx\": 0, \"axis\": [2]}]}, {\"inputList\": [{\"idx\": 0, \"axis\": [3], \"headOverLap\": [-1], \"tailOverLap\": [-1]}], \"outputList\": [{\"idx\": 0, \"axis\": [3]}]}]}}";
  string fixpipe2_op_slice_info = "{\"_op_slice_info\": {\"splitMaps\": [{\"inputList\": [{\"idx\": 0, \"axis\": [0], \"headOverLap\": [-1], \"tailOverLap\": [-1]}], \"outputList\": [{\"idx\": 0, \"axis\": [0]}]}, {\"inputList\": [{\"idx\": 0, \"axis\": [2], \"headOverLap\": [-1], \"tailOverLap\": [-1]}], \"outputList\": [{\"idx\": 0, \"axis\": [1]}]}, {\"inputList\": [{\"idx\": 0, \"axis\": [3], \"headOverLap\": [-1], \"tailOverLap\": [-1]}], \"outputList\": [{\"idx\": 0, \"axis\": [2]}]}]}}";
  AttrUtils::SetStr(conv1, OP_SLICE_INFO, conv_op_slice_info);
  AttrUtils::SetStr(fixpipeops1, OP_SLICE_INFO, fixpipe1_op_slice_info);
  AttrUtils::SetStr(fixpipeops2, OP_SLICE_INFO, fixpipe2_op_slice_info);

  GraphUtils::AddEdge(data_node1->GetOutDataAnchor(0), conv_node1->GetInDataAnchor(0));
  GraphUtils::AddEdge(data_node2->GetOutDataAnchor(0), conv_node1->GetInDataAnchor(1));
  GraphUtils::AddEdge(data_node3->GetOutDataAnchor(0), fixpipenode1->GetInDataAnchor(1));
  GraphUtils::AddEdge(conv_node1->GetOutDataAnchor(0),  fixpipenode1->GetInDataAnchor(0));
  GraphUtils::AddEdge(data_node4->GetOutDataAnchor(0),  fixpipenode2->GetInDataAnchor(1));
  GraphUtils::AddEdge(conv_node1->GetOutDataAnchor(0),  fixpipenode2->GetInDataAnchor(0));

  graph_out->TopologicalSorting();
  std::shared_ptr<GraphComm> graph_comm_ptr = std::make_shared<GraphComm>("engineName");
  graph_comm_ptr->Initialize();
  std::vector<ge::NodePtr> fusion_nodes = {conv_node1, fixpipenode1, fixpipenode2};
  OpCalcInfo op_calc_info;
  EXPECT_NE(UbPassSliceInfoManager::CalcSliceInfoForFusionOp(fusion_nodes, op_calc_info), fe::SUCCESS);
  string op_slice_info_str;
  GetOpSliceInfoFromJson(op_calc_info, op_slice_info_str);
  std::cout << "fusion op slice info is : " << std::endl << op_slice_info_str << std::endl;
}
