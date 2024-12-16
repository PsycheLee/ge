/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#define protected public
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/concat_quant_fusion_pass.h"
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include "common/platform_utils.h"
#include "common/configuration.h"
#include "platform/platform_info.h"
#include "common/fe_utils.h"
#include "common/fe_context_utils.h"
#include "fe_llt_utils.h"
#include "pass_manager.h"
#include "common/util/op_info_util.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_utils.h"

#undef protected

using namespace std;
using namespace ge;
using namespace fe;

namespace fe {

class fusion_concat_quant_fusion_cast_ut : public testing::Test {
public:
  const string GRAPH_NAME = "test";
  const string CONCATD = "ConcatD";
  const string DEQUANT = "AscendDequant";
  const string QUANT = "AscendQuant";
  const string CONV2D = "Conv2D";

protected:
  void SetUp() {}

  void TearDown() {}

  void InitGraph(ComputeGraphPtr &graph, ge::DataType quant_data_type) {
    OpDescPtr conv1 = std::make_shared<OpDesc>("conv1", CONV2D);
    OpDescPtr maxpool = std::make_shared<OpDesc>("maxpool", "MaxPool");
    OpDescPtr dequant1 = std::make_shared<OpDesc>("dequant1", DEQUANT);
    OpDescPtr quant1 = std::make_shared<OpDesc>("quant1", QUANT);
    OpDescPtr quant2 = std::make_shared<OpDesc>("quant2", QUANT);
    OpDescPtr concat = std::make_shared<OpDesc>("concat", CONCATD);
    OpDescPtr end = std::make_shared<OpDesc>("end", "End");

    // add descriptor
    ge::GeShape shape0({1, 64, 7, 7});
    GeTensorDesc out_desc0(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    concat->AddInputDesc(out_desc0);
    maxpool->AddInputDesc(out_desc0);
    maxpool->AddOutputDesc(out_desc0);
    quant1->AddInputDesc(out_desc0);
    GeTensorDesc quant1_outdesc(shape0, ge::FORMAT_NCHW, quant_data_type);
    quant1->AddOutputDesc(quant1_outdesc);
    conv1->AddInputDesc(quant1_outdesc);
    GeTensorDesc conv1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT32);
    conv1->AddOutputDesc(conv1_outdesc);
    dequant1->AddInputDesc(conv1_outdesc);

    GeTensorDesc out_desc3(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    dequant1->AddOutputDesc(conv1_outdesc);
    concat->AddInputDesc(conv1_outdesc);

    ge::GeShape shape1({1, 128, 7, 7});
    GeTensorDesc out2_desc0(shape1, ge::FORMAT_NCHW, ge::DT_FLOAT);
    concat->AddOutputDesc(out2_desc0);
    quant2->AddInputDesc(out2_desc0);
    GeTensorDesc quant2_desc0(shape1, ge::FORMAT_NCHW, quant_data_type);
    quant2->AddOutputDesc(quant2_desc0);
    end->AddInputDesc(quant2_desc0);
    NodePtr conv1_node = graph->AddNode(conv1);
    NodePtr maxpool_node = graph->AddNode(maxpool);
    NodePtr dequant1_node = graph->AddNode(dequant1);
    NodePtr quant1_node = graph->AddNode(quant1);
    NodePtr quant2_node = graph->AddNode(quant2);
    NodePtr concat_node = graph->AddNode(concat);
    NodePtr end_node = graph->AddNode(end);
    ge::GraphUtils::AddEdge(maxpool_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant1_node->GetOutDataAnchor(0), conv1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(conv1_node->GetOutDataAnchor(0), dequant1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(concat_node->GetOutDataAnchor(0), quant2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant2_node->GetOutDataAnchor(0), end_node->GetInDataAnchor(0));
  }

  void InitGraph1(ComputeGraphPtr &graph, ge::DataType quant_data_type) {
    OpDescPtr dequant1 = std::make_shared<OpDesc>("dequant1", DEQUANT);
    OpDescPtr quant1 = std::make_shared<OpDesc>("quant1", QUANT);
    OpDescPtr quant2 = std::make_shared<OpDesc>("quant2", QUANT);
    OpDescPtr concat = std::make_shared<OpDesc>("concat", CONCATD);
    OpDescPtr end = std::make_shared<OpDesc>("end", "End");

    vector<int64_t> dim_c = {1, 4, 64, 64};
    GeShape shape_c(dim_c);
    GeTensorDesc tensor_desc_c(shape_c);
    tensor_desc_c.SetFormat(FORMAT_NCHW);
    tensor_desc_c.SetOriginFormat(FORMAT_NCHW);
    tensor_desc_c.SetOriginShape(shape_c);
    tensor_desc_c.SetDataType(DT_FLOAT);
    tensor_desc_c.SetOriginDataType(DT_FLOAT);
    // add descriptor
    ge::GeShape shape0({1, 64, 7, 7});
    GeTensorDesc conv1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT32);
    dequant1->AddInputDesc(conv1_outdesc);

    GeTensorDesc out_desc3(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    dequant1->AddOutputDesc(tensor_desc_c);
    concat->AddInputDesc(tensor_desc_c);

    ge::GeShape shape1({1, 128, 7, 7});
    GeTensorDesc out2_desc0(shape1, ge::FORMAT_NCHW, ge::DT_FLOAT);
    concat->AddOutputDesc(out2_desc0);
    quant1->AddInputDesc(out2_desc0);
    quant2->AddInputDesc(out2_desc0);
    GeTensorDesc quant2_desc0(shape1, ge::FORMAT_NCHW, quant_data_type);
    quant2->AddOutputDesc(quant2_desc0);
    quant1->AddOutputDesc(quant2_desc0);
    end->AddInputDesc(quant2_desc0);

    NodePtr dequant1_node = graph->AddNode(dequant1);
    NodePtr quant1_node = graph->AddNode(quant1);
    NodePtr quant2_node = graph->AddNode(quant2);
    NodePtr concat_node = graph->AddNode(concat);
    NodePtr end_node = graph->AddNode(end);

    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), quant1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(concat_node->GetOutDataAnchor(0), quant2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant2_node->GetOutDataAnchor(0), end_node->GetInDataAnchor(0));
  }
  void InitGraph2(ComputeGraphPtr &graph, ge::DataType quant_data_type) {
    OpDescPtr dequant1 = std::make_shared<OpDesc>("dequant1", DEQUANT);
    OpDescPtr quant1 = std::make_shared<OpDesc>("quant1", QUANT);
    OpDescPtr quant2 = std::make_shared<OpDesc>("quant2", QUANT);
    OpDescPtr concat = std::make_shared<OpDesc>("concat", CONCATD);
    OpDescPtr cast =std::make_shared<OpDesc>("cast","Cast");
    OpDescPtr end = std::make_shared<OpDesc>("end", "End");

    vector<int64_t> dim_c = {1, 4, 64, 64};
    GeShape shape_c(dim_c);
    GeTensorDesc tensor_desc_c(shape_c);
    tensor_desc_c.SetFormat(FORMAT_NCHW);
    tensor_desc_c.SetOriginFormat(FORMAT_NCHW);
    tensor_desc_c.SetOriginShape(shape_c);
    tensor_desc_c.SetDataType(DT_FLOAT);
    tensor_desc_c.SetOriginDataType(DT_FLOAT);
    // add descriptor
    ge::GeShape shape0({1, 64, 7, 7});
    GeTensorDesc conv1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT32);
    dequant1->AddInputDesc(conv1_outdesc);

    GeTensorDesc out_desc3(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    dequant1->AddOutputDesc(tensor_desc_c);
    concat->AddInputDesc(tensor_desc_c);

    ge::GeShape shape1({1, 128, 7, 7});
    GeTensorDesc out2_desc0(shape1, ge::FORMAT_NCHW, ge::DT_FLOAT);
    concat->AddOutputDesc(out2_desc0);
    quant1->AddInputDesc(out2_desc0);
    quant2->AddInputDesc(out2_desc0);
    concat->AddOutputDesc(out2_desc0);
    cast->AddInputDesc(out2_desc0);
    GeTensorDesc quant2_desc0(shape1, ge::FORMAT_NCHW, quant_data_type);
    quant2->AddOutputDesc(quant2_desc0);
    quant1->AddOutputDesc(quant2_desc0);
    end->AddInputDesc(quant2_desc0);

    NodePtr dequant1_node = graph->AddNode(dequant1);
    NodePtr quant1_node = graph->AddNode(quant1);
    NodePtr quant2_node = graph->AddNode(quant2);
    NodePtr concat_node = graph->AddNode(concat);
    NodePtr end_node = graph->AddNode(end);
    NodePtr cast_node = graph->AddNode(cast);

    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), quant1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(concat_node->GetOutDataAnchor(0), quant2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(concat_node->GetOutDataAnchor(1), cast_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant2_node->GetOutDataAnchor(0), end_node->GetInDataAnchor(0));
  }
  void InitGraph3(ComputeGraphPtr &graph, ge::DataType quant_data_type) {
    OpDescPtr dequant1 = std::make_shared<OpDesc>("dequant1", DEQUANT);
    OpDescPtr quant1 = std::make_shared<OpDesc>("quant1", QUANT);
    OpDescPtr quant2 = std::make_shared<OpDesc>("quant2", QUANT);
    OpDescPtr concat = std::make_shared<OpDesc>("concat", CONCATD);
    OpDescPtr cast =std::make_shared<OpDesc>("cast","Cast");
    OpDescPtr end = std::make_shared<OpDesc>("end", "End");

    vector<int64_t> dim_c = {1, 4, 64, 64};
    GeShape shape_c(dim_c);
    GeTensorDesc tensor_desc_c(shape_c);
    tensor_desc_c.SetFormat(FORMAT_NCHW);
    tensor_desc_c.SetOriginFormat(FORMAT_NCHW);
    tensor_desc_c.SetOriginShape(shape_c);
    tensor_desc_c.SetDataType(DT_FLOAT);
    tensor_desc_c.SetOriginDataType(DT_FLOAT);
    // add descriptor
    ge::GeShape shape0({1, 64, 7, 7});
    GeTensorDesc conv1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT32);
    dequant1->AddInputDesc(conv1_outdesc);

    GeTensorDesc out_desc3(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    dequant1->AddOutputDesc(tensor_desc_c);
    concat->AddInputDesc(tensor_desc_c);

    ge::GeShape shape1({1, 128, 7, 7});
    GeTensorDesc out2_desc0(shape1, ge::FORMAT_NCHW, ge::DT_FLOAT);
    concat->AddOutputDesc(out2_desc0);
    quant1->AddInputDesc(out2_desc0);
    quant2->AddInputDesc(out2_desc0);
    cast->AddInputDesc(out2_desc0);
    GeTensorDesc quant2_desc0(shape1, ge::FORMAT_NCHW, quant_data_type);
    quant2->AddOutputDesc(quant2_desc0);
    quant1->AddOutputDesc(quant2_desc0);
    end->AddInputDesc(quant2_desc0);

    NodePtr dequant1_node = graph->AddNode(dequant1);
    NodePtr quant1_node = graph->AddNode(quant1);
    NodePtr quant2_node = graph->AddNode(quant2);
    NodePtr concat_node = graph->AddNode(concat);
    NodePtr end_node = graph->AddNode(end);
    NodePtr cast_node = graph->AddNode(cast);

    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), quant1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant1_node->GetOutDataAnchor(0), cast_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(concat_node->GetOutDataAnchor(0), quant2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant2_node->GetOutDataAnchor(0), end_node->GetInDataAnchor(0));
  }

  void InitSameInputGraph(ComputeGraphPtr &graph, ge::DataType quant_data_type) {
    OpDescPtr concat0 = std::make_shared<OpDesc>("concat0", CONCATD);
    OpDescPtr conv1 = std::make_shared<OpDesc>("conv1", CONV2D);
    OpDescPtr maxpool = std::make_shared<OpDesc>("maxpool", "MaxPool");
    OpDescPtr dequant1 = std::make_shared<OpDesc>("dequant1", DEQUANT);
    OpDescPtr quant1 = std::make_shared<OpDesc>("quant1", QUANT);
    OpDescPtr quant2 = std::make_shared<OpDesc>("quant2", QUANT);
    OpDescPtr concat = std::make_shared<OpDesc>("concat", CONCATD);
    OpDescPtr end = std::make_shared<OpDesc>("end", "End");

    ge::AttrUtils::SetFloat(quant1, "scale", 0.1);
    ge::AttrUtils::SetFloat(quant1, "offset", -128);
    ge::AttrUtils::SetFloat(quant2, "scale", 0.1);
    ge::AttrUtils::SetFloat(quant2, "offset", -128);
    // add descriptor
    ge::GeShape shape0({1, 64, 7, 7});
    GeTensorDesc out_desc0(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    concat0->AddOutputDesc(out_desc0);
    concat->AddInputDesc(out_desc0);
    concat->AddInputDesc(out_desc0);
    maxpool->AddInputDesc(out_desc0);
    maxpool->AddOutputDesc(out_desc0);
    quant1->AddInputDesc(out_desc0);
    GeTensorDesc quant1_outdesc(shape0, ge::FORMAT_NCHW, quant_data_type);
    quant1->AddOutputDesc(quant1_outdesc);
    conv1->AddInputDesc(quant1_outdesc);
    GeTensorDesc conv1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT32);
    conv1->AddOutputDesc(conv1_outdesc);
    dequant1->AddInputDesc(conv1_outdesc);

    GeTensorDesc out_desc3(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    dequant1->AddOutputDesc(conv1_outdesc);
    concat->AddInputDesc(conv1_outdesc);

    ge::GeShape shape1({1, 128, 7, 7});
    GeTensorDesc out2_desc0(shape1, ge::FORMAT_NCHW, ge::DT_FLOAT);
    concat->AddOutputDesc(out2_desc0);
    quant2->AddInputDesc(out2_desc0);
    GeTensorDesc quant2_desc0(shape1, ge::FORMAT_NCHW, quant_data_type);
    quant2->AddOutputDesc(quant2_desc0);
    end->AddInputDesc(quant2_desc0);
    NodePtr concat0_node = graph->AddNode(concat0);
    NodePtr conv1_node = graph->AddNode(conv1);
    NodePtr maxpool_node = graph->AddNode(maxpool);
    NodePtr dequant1_node = graph->AddNode(dequant1);
    NodePtr quant1_node = graph->AddNode(quant1);
    NodePtr quant2_node = graph->AddNode(quant2);
    NodePtr concat_node = graph->AddNode(concat);
    NodePtr end_node = graph->AddNode(end);
    ge::GraphUtils::AddEdge(concat0_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(concat0_node->GetOutDataAnchor(0), maxpool_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(concat0_node->GetOutDataAnchor(0), quant1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant1_node->GetOutDataAnchor(0), conv1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(conv1_node->GetOutDataAnchor(0), dequant1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(concat_node->GetOutDataAnchor(0), quant2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant2_node->GetOutDataAnchor(0), end_node->GetInDataAnchor(0));
  }
  void InitSameInputDiffQuantGraph(ComputeGraphPtr &graph, ge::DataType quant_data_type) {
    OpDescPtr concat0 = std::make_shared<OpDesc>("concat0", CONCATD);
    OpDescPtr conv1 = std::make_shared<OpDesc>("conv1", CONV2D);
    OpDescPtr maxpool = std::make_shared<OpDesc>("maxpool", "MaxPool");
    OpDescPtr dequant1 = std::make_shared<OpDesc>("dequant1", DEQUANT);
    OpDescPtr quant1 = std::make_shared<OpDesc>("quant1", QUANT);
    OpDescPtr quant2 = std::make_shared<OpDesc>("quant2", QUANT);
    OpDescPtr concat = std::make_shared<OpDesc>("concat", CONCATD);
    OpDescPtr end = std::make_shared<OpDesc>("end", "End");

    ge::AttrUtils::SetFloat(quant1, "scale", 0.2);
    ge::AttrUtils::SetFloat(quant1, "offset", -128);
    ge::AttrUtils::SetFloat(quant2, "scale", 0.1);
    ge::AttrUtils::SetFloat(quant2, "offset", -128);
    // add descriptor
    ge::GeShape shape0({1, 64, 7, 7});
    GeTensorDesc out_desc0(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    concat0->AddOutputDesc(out_desc0);
    concat->AddInputDesc(out_desc0);
    concat->AddInputDesc(out_desc0);
    maxpool->AddInputDesc(out_desc0);
    maxpool->AddOutputDesc(out_desc0);
    quant1->AddInputDesc(out_desc0);
    GeTensorDesc quant1_outdesc(shape0, ge::FORMAT_NCHW, quant_data_type);
    quant1->AddOutputDesc(quant1_outdesc);
    conv1->AddInputDesc(quant1_outdesc);
    GeTensorDesc conv1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT32);
    conv1->AddOutputDesc(conv1_outdesc);
    dequant1->AddInputDesc(conv1_outdesc);

    GeTensorDesc out_desc3(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    dequant1->AddOutputDesc(conv1_outdesc);
    concat->AddInputDesc(conv1_outdesc);

    ge::GeShape shape1({1, 128, 7, 7});
    GeTensorDesc out2_desc0(shape1, ge::FORMAT_NCHW, ge::DT_FLOAT);
    concat->AddOutputDesc(out2_desc0);
    quant2->AddInputDesc(out2_desc0);
    GeTensorDesc quant2_desc0(shape1, ge::FORMAT_NCHW, quant_data_type);
    quant2->AddOutputDesc(quant2_desc0);
    end->AddInputDesc(quant2_desc0);
    NodePtr concat0_node = graph->AddNode(concat0);
    NodePtr conv1_node = graph->AddNode(conv1);
    NodePtr maxpool_node = graph->AddNode(maxpool);
    NodePtr dequant1_node = graph->AddNode(dequant1);
    NodePtr quant1_node = graph->AddNode(quant1);
    NodePtr quant2_node = graph->AddNode(quant2);
    NodePtr concat_node = graph->AddNode(concat);
    NodePtr end_node = graph->AddNode(end);
    ge::GraphUtils::AddEdge(concat0_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(concat0_node->GetOutDataAnchor(0), maxpool_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(concat0_node->GetOutDataAnchor(0), quant1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant1_node->GetOutDataAnchor(0), conv1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(conv1_node->GetOutDataAnchor(0), dequant1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(2));
    ge::GraphUtils::AddEdge(concat_node->GetOutDataAnchor(0), quant2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant2_node->GetOutDataAnchor(0), end_node->GetInDataAnchor(0));
  }

  void InitDequantConcatQuantGraph(ComputeGraphPtr &graph, ge::DataType quant_data_type) {
    OpDescPtr conv1 = std::make_shared<OpDesc>("conv1", CONV2D);
    OpDescPtr maxpool1 = std::make_shared<OpDesc>("maxpool1", "MaxPool");
    OpDescPtr dequant1 = std::make_shared<OpDesc>("dequant1", DEQUANT);
    dequant1->SetType(DEQUANT);
    OpDescPtr conv2 = std::make_shared<OpDesc>("conv2", CONV2D);
    OpDescPtr maxpool2 = std::make_shared<OpDesc>("maxpool2", "MaxPool");
    OpDescPtr dequant2 = std::make_shared<OpDesc>("dequant2", DEQUANT);
    dequant2->SetType(DEQUANT);
    OpDescPtr relu = std::make_shared<OpDesc>("relu", "Relu");
    relu->SetType("Relu");
    OpDescPtr quant = std::make_shared<OpDesc>("quant", QUANT);
    OpDescPtr concat = std::make_shared<OpDesc>("concat", CONCATD);
    OpDescPtr end = std::make_shared<OpDesc>("end", "End");

    ge::AttrUtils::SetFloat(quant, "scale", 0.1);
    ge::AttrUtils::SetFloat(quant, "offset", -128);
    ge::AttrUtils::SetInt(concat, "concat_dim", 1);
    // add descriptor
    ge::GeShape shape0({1, 64, 7, 7});
    ge::GeShape shape1({1, 128, 7, 7});
    GeTensorDesc out_desc0(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT8);
    GeTensorDesc conv1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT32);
    GeTensorDesc out_desc3(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc out2_desc0(shape1, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant2_desc0(shape1, ge::FORMAT_NCHW, quant_data_type);
    out_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out_desc0.SetOriginDataType(ge::DT_FLOAT);
    out_desc0.SetOriginShape(shape0);
    out2_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out2_desc0.SetOriginDataType(ge::DT_FLOAT);
    out2_desc0.SetOriginShape(shape1);

    concat->AddInputDesc(out_desc0);
    concat->AddInputDesc(out_desc0);
    maxpool1->AddInputDesc(conv1_outdesc);
    maxpool1->AddOutputDesc(conv1_outdesc);
    conv1->AddInputDesc(quant1_outdesc);
    conv1->AddOutputDesc(conv1_outdesc);
    dequant1->AddInputDesc(conv1_outdesc);
    dequant1->AddOutputDesc(out_desc0);
    maxpool2->AddInputDesc(conv1_outdesc);
    maxpool2->AddOutputDesc(conv1_outdesc);
    conv2->AddInputDesc(quant1_outdesc);
    conv2->AddOutputDesc(conv1_outdesc);
    dequant2->AddInputDesc(conv1_outdesc);
    dequant2->AddOutputDesc(out_desc0);
    relu->AddInputDesc(out_desc0);
    relu->AddOutputDesc(out_desc0);
    concat->AddOutputDesc(out2_desc0);
    quant->AddInputDesc(out2_desc0);
    quant->AddOutputDesc(quant2_desc0);
    end->AddInputDesc(quant2_desc0);

    NodePtr conv1_node = graph->AddNode(conv1);
    NodePtr maxpool1_node = graph->AddNode(maxpool1);
    NodePtr dequant1_node = graph->AddNode(dequant1);
    NodePtr conv2_node = graph->AddNode(conv2);
    NodePtr maxpool2_node = graph->AddNode(maxpool2);
    NodePtr dequant2_node = graph->AddNode(dequant2);
    NodePtr relu_node = graph->AddNode(relu);
    NodePtr quant_node = graph->AddNode(quant);
    NodePtr concat_node = graph->AddNode(concat);
    NodePtr end_node = graph->AddNode(end);

    ge::GraphUtils::AddEdge(conv1_node->GetOutDataAnchor(0), maxpool1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool1_node->GetOutDataAnchor(0), dequant1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(conv2_node->GetOutDataAnchor(0), maxpool2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool2_node->GetOutDataAnchor(0), dequant2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant2_node->GetOutDataAnchor(0), relu_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(relu_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(concat_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant_node->GetOutDataAnchor(0), end_node->GetInDataAnchor(0));
  }

  void InitDequantReluConcatQuantGraph(ComputeGraphPtr &graph, ge::DataType quant_data_type) {
    OpDescPtr conv1 = std::make_shared<OpDesc>("conv1", CONV2D);
    OpDescPtr maxpool1 = std::make_shared<OpDesc>("maxpool1", "MaxPool");
    OpDescPtr dequant1 = std::make_shared<OpDesc>("dequant1", DEQUANT);
    dequant1->SetType(DEQUANT);
    OpDescPtr conv2 = std::make_shared<OpDesc>("conv2", CONV2D);
    OpDescPtr maxpool2 = std::make_shared<OpDesc>("maxpool2", "MaxPool");
    OpDescPtr dequant2 = std::make_shared<OpDesc>("dequant2", DEQUANT);
    dequant2->SetType(DEQUANT);
    OpDescPtr relu = std::make_shared<OpDesc>("relu", "Relu");
    relu->SetType("Relu");
    OpDescPtr quant = std::make_shared<OpDesc>("quant", QUANT);
    OpDescPtr concat = std::make_shared<OpDesc>("concat", CONCATD);
    OpDescPtr end = std::make_shared<OpDesc>("end", "End");

    ge::AttrUtils::SetFloat(quant, "scale", 0.1);
    ge::AttrUtils::SetFloat(quant, "offset", -128);
    ge::AttrUtils::SetInt(concat, "concat_dim", 1);
    // add descriptor
    ge::GeShape shape0({1, 64, 7, 7});
    ge::GeShape shape1({1, 128, 7, 7});
    GeTensorDesc out_desc0(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT8);
    GeTensorDesc conv1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT32);
    GeTensorDesc out_desc3(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc out2_desc0(shape1, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant2_desc0(shape1, ge::FORMAT_NCHW, quant_data_type);
    out_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out_desc0.SetOriginDataType(ge::DT_FLOAT);
    out_desc0.SetOriginShape(shape0);
    out2_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out2_desc0.SetOriginDataType(ge::DT_FLOAT);
    out2_desc0.SetOriginShape(shape1);

    concat->AddInputDesc(out_desc0);
    concat->AddInputDesc(out_desc0);
    maxpool1->AddInputDesc(conv1_outdesc);
    maxpool1->AddOutputDesc(conv1_outdesc);
    conv1->AddInputDesc(quant1_outdesc);
    conv1->AddOutputDesc(conv1_outdesc);
    dequant1->AddInputDesc(conv1_outdesc);
    dequant1->AddOutputDesc(out_desc0);
    maxpool2->AddInputDesc(conv1_outdesc);
    maxpool2->AddOutputDesc(conv1_outdesc);
    conv2->AddInputDesc(quant1_outdesc);
    conv2->AddOutputDesc(conv1_outdesc);
    dequant2->AddInputDesc(conv1_outdesc);
    dequant2->AddOutputDesc(out_desc0);
    relu->AddInputDesc(out_desc0);
    relu->AddOutputDesc(out_desc0);
    concat->AddOutputDesc(out2_desc0);
    quant->AddInputDesc(out2_desc0);
    quant->AddOutputDesc(quant2_desc0);
    end->AddInputDesc(quant2_desc0);

    NodePtr conv1_node = graph->AddNode(conv1);
    NodePtr maxpool1_node = graph->AddNode(maxpool1);
    NodePtr dequant1_node = graph->AddNode(dequant1);
    NodePtr conv2_node = graph->AddNode(conv2);
    NodePtr maxpool2_node = graph->AddNode(maxpool2);
    NodePtr dequant2_node = graph->AddNode(dequant2);
    NodePtr relu_node = graph->AddNode(relu);
    NodePtr quant_node = graph->AddNode(quant);
    NodePtr concat_node = graph->AddNode(concat);
    NodePtr end_node = graph->AddNode(end);

    ge::GraphUtils::AddEdge(conv1_node->GetOutDataAnchor(0), maxpool1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool1_node->GetOutDataAnchor(0), dequant1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(conv2_node->GetOutDataAnchor(0), maxpool2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool2_node->GetOutDataAnchor(0), dequant2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant2_node->GetOutDataAnchor(0), relu_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(relu_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(concat_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant_node->GetOutDataAnchor(0), end_node->GetInDataAnchor(0));
  }

  void InitDequantReluConcatQuantGraph2(ComputeGraphPtr &graph, ge::DataType quant_data_type) {
    OpDescPtr conv1 = std::make_shared<OpDesc>("conv1", CONV2D);
    OpDescPtr maxpool1 = std::make_shared<OpDesc>("maxpool1", "MaxPool");
    OpDescPtr dequant1 = std::make_shared<OpDesc>("dequant1", DEQUANT);
    dequant1->SetType(DEQUANT);
    OpDescPtr conv2 = std::make_shared<OpDesc>("conv2", CONV2D);
    OpDescPtr maxpool2 = std::make_shared<OpDesc>("maxpool2", "MaxPool");
    OpDescPtr dequant2 = std::make_shared<OpDesc>("dequant2", DEQUANT);
    dequant2->SetType(DEQUANT);
    OpDescPtr relu = std::make_shared<OpDesc>("relu", "Relu");
    relu->SetType("Relu");
    OpDescPtr quant = std::make_shared<OpDesc>("quant", QUANT);
    OpDescPtr concat = std::make_shared<OpDesc>("concat", CONCATD);
    OpDescPtr end = std::make_shared<OpDesc>("end", "End");

    ge::AttrUtils::SetFloat(quant, "scale", 0.1);
    ge::AttrUtils::SetFloat(quant, "offset", -128);
    ge::AttrUtils::SetInt(concat, "concat_dim", 1);
    // add descriptor
    ge::GeShape shape0({1, 64, 7, 7});
    ge::GeShape shape1({1, 128, 7, 7});
    GeTensorDesc out_desc0(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT8);
    GeTensorDesc conv1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT32);
    GeTensorDesc out_desc3(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc out2_desc0(shape1, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant2_desc0(shape1, ge::FORMAT_NCHW, quant_data_type);
    out_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out_desc0.SetOriginDataType(ge::DT_FLOAT);
    out_desc0.SetOriginShape(shape0);
    out2_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out2_desc0.SetOriginDataType(ge::DT_FLOAT);
    out2_desc0.SetOriginShape(shape1);

    concat->AddInputDesc(out_desc0);
    concat->AddInputDesc(out_desc0);
    maxpool1->AddInputDesc(conv1_outdesc);
    maxpool1->AddOutputDesc(conv1_outdesc);
    conv1->AddInputDesc(quant1_outdesc);
    conv1->AddOutputDesc(conv1_outdesc);
    dequant1->AddInputDesc(conv1_outdesc);
    dequant1->AddOutputDesc(out_desc0);
    maxpool2->AddInputDesc(conv1_outdesc);
    maxpool2->AddOutputDesc(conv1_outdesc);
    conv2->AddInputDesc(quant1_outdesc);
    conv2->AddOutputDesc(conv1_outdesc);
    dequant2->AddInputDesc(conv1_outdesc);
    dequant2->AddOutputDesc(out_desc0);
    relu->AddInputDesc(out_desc0);
    relu->AddOutputDesc(out_desc0);
    concat->AddOutputDesc(out2_desc0);
    quant->AddInputDesc(out2_desc0);
    quant->AddOutputDesc(quant2_desc0);
    end->AddInputDesc(quant2_desc0);

    NodePtr conv1_node = graph->AddNode(conv1);
    NodePtr maxpool1_node = graph->AddNode(maxpool1);
    NodePtr dequant1_node = graph->AddNode(dequant1);
    NodePtr conv2_node = graph->AddNode(conv2);
    NodePtr maxpool2_node = graph->AddNode(maxpool2);
    NodePtr dequant2_node = graph->AddNode(dequant2);
    NodePtr relu_node = graph->AddNode(relu);
    NodePtr quant_node = graph->AddNode(quant);
    NodePtr concat_node = graph->AddNode(concat);
    NodePtr end_node = graph->AddNode(end);

    ge::GraphUtils::AddEdge(conv1_node->GetOutDataAnchor(0), maxpool1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool1_node->GetOutDataAnchor(0), dequant1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(conv2_node->GetOutDataAnchor(0), maxpool2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool2_node->GetOutDataAnchor(0), dequant2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(relu_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(concat_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant_node->GetOutDataAnchor(0), end_node->GetInDataAnchor(0));
  }

  void InitDequantPreluConcatQuantGraph(ComputeGraphPtr &graph, ge::DataType quant_data_type) {
    OpDescPtr conv1 = std::make_shared<OpDesc>("conv1", CONV2D);
    OpDescPtr maxpool1 = std::make_shared<OpDesc>("maxpool1", "MaxPool");
    OpDescPtr dequant1 = std::make_shared<OpDesc>("dequant1", DEQUANT);
    dequant1->SetType(DEQUANT);
    OpDescPtr conv2 = std::make_shared<OpDesc>("conv2", CONV2D);
    OpDescPtr maxpool2 = std::make_shared<OpDesc>("maxpool2", "MaxPool");
    OpDescPtr dequant2 = std::make_shared<OpDesc>("dequant2", DEQUANT);
    dequant2->SetType(DEQUANT);
    OpDescPtr prelu = std::make_shared<OpDesc>("prelu", "PRelu");
    prelu->SetType("PRelu");
    OpDescPtr quant = std::make_shared<OpDesc>("quant", QUANT);
    OpDescPtr concat = std::make_shared<OpDesc>("concat", CONCATD);
    OpDescPtr end = std::make_shared<OpDesc>("end", "End");

    ge::AttrUtils::SetFloat(quant, "scale", 0.1);
    ge::AttrUtils::SetFloat(quant, "offset", -128);
    ge::AttrUtils::SetInt(concat, "concat_dim", 1);
    // add descriptor
    ge::GeShape shape0({1, 64, 7, 7});
    ge::GeShape shape1({1, 128, 7, 7});
    GeTensorDesc out_desc0(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT8);
    GeTensorDesc conv1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT32);
    GeTensorDesc out_desc3(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc out2_desc0(shape1, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant2_desc0(shape1, ge::FORMAT_NCHW, quant_data_type);
    out_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out_desc0.SetOriginDataType(ge::DT_FLOAT);
    out_desc0.SetOriginShape(shape0);
    out2_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out2_desc0.SetOriginDataType(ge::DT_FLOAT);
    out2_desc0.SetOriginShape(shape1);

    concat->AddInputDesc(out_desc0);
    concat->AddInputDesc(out_desc0);
    maxpool1->AddInputDesc(conv1_outdesc);
    maxpool1->AddOutputDesc(conv1_outdesc);
    conv1->AddInputDesc(quant1_outdesc);
    conv1->AddOutputDesc(conv1_outdesc);
    dequant1->AddInputDesc(conv1_outdesc);
    dequant1->AddOutputDesc(out_desc0);
    maxpool2->AddInputDesc(conv1_outdesc);
    maxpool2->AddOutputDesc(conv1_outdesc);
    conv2->AddInputDesc(quant1_outdesc);
    conv2->AddOutputDesc(conv1_outdesc);
    dequant2->AddInputDesc(conv1_outdesc);
    dequant2->AddOutputDesc(out_desc0);
    prelu->AddInputDesc(out_desc0);
    prelu->AddOutputDesc(out_desc0);
    concat->AddOutputDesc(out2_desc0);
    quant->AddInputDesc(out2_desc0);
    quant->AddOutputDesc(quant2_desc0);
    end->AddInputDesc(quant2_desc0);

    NodePtr conv1_node = graph->AddNode(conv1);
    NodePtr maxpool1_node = graph->AddNode(maxpool1);
    NodePtr dequant1_node = graph->AddNode(dequant1);
    NodePtr conv2_node = graph->AddNode(conv2);
    NodePtr maxpool2_node = graph->AddNode(maxpool2);
    NodePtr dequant2_node = graph->AddNode(dequant2);
    NodePtr prelu_node = graph->AddNode(prelu);
    NodePtr quant_node = graph->AddNode(quant);
    NodePtr concat_node = graph->AddNode(concat);
    NodePtr end_node = graph->AddNode(end);

    ge::GraphUtils::AddEdge(conv1_node->GetOutDataAnchor(0), maxpool1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool1_node->GetOutDataAnchor(0), dequant1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(conv2_node->GetOutDataAnchor(0), maxpool2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool2_node->GetOutDataAnchor(0), dequant2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant2_node->GetOutDataAnchor(0), prelu_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(prelu_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(concat_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant_node->GetOutDataAnchor(0), end_node->GetInDataAnchor(0));
  }

  void InitDequantSigmoidConcatQuantGraph(ComputeGraphPtr &graph, ge::DataType quant_data_type) {
    OpDescPtr conv1 = std::make_shared<OpDesc>("conv1", CONV2D);
    OpDescPtr maxpool1 = std::make_shared<OpDesc>("maxpool1", "MaxPool");
    OpDescPtr dequant1 = std::make_shared<OpDesc>("dequant1", DEQUANT);
    dequant1->SetType(DEQUANT);
    OpDescPtr conv2 = std::make_shared<OpDesc>("conv2", CONV2D);
    OpDescPtr maxpool2 = std::make_shared<OpDesc>("maxpool2", "MaxPool");
    OpDescPtr dequant2 = std::make_shared<OpDesc>("dequant2", DEQUANT);
    dequant2->SetType(DEQUANT);
    OpDescPtr sigmoid = std::make_shared<OpDesc>("sigmoid", "Sigmoid");
    sigmoid->SetType("Sigmoid");
    OpDescPtr quant = std::make_shared<OpDesc>("quant", QUANT);
    OpDescPtr concat = std::make_shared<OpDesc>("concat", CONCATD);
    OpDescPtr end = std::make_shared<OpDesc>("end", "End");

    ge::AttrUtils::SetFloat(quant, "scale", 0.1);
    ge::AttrUtils::SetFloat(quant, "offset", -128);
    ge::AttrUtils::SetInt(concat, "concat_dim", 1);
    // add descriptor
    ge::GeShape shape0({1, 64, 7, 7});
    ge::GeShape shape1({1, 128, 7, 7});
    GeTensorDesc out_desc0(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT8);
    GeTensorDesc conv1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT32);
    GeTensorDesc out_desc3(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc out2_desc0(shape1, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant2_desc0(shape1, ge::FORMAT_NCHW, quant_data_type);
    out_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out_desc0.SetOriginDataType(ge::DT_FLOAT);
    out_desc0.SetOriginShape(shape0);
    out2_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out2_desc0.SetOriginDataType(ge::DT_FLOAT);
    out2_desc0.SetOriginShape(shape1);

    concat->AddInputDesc(out_desc0);
    concat->AddInputDesc(out_desc0);
    maxpool1->AddInputDesc(conv1_outdesc);
    maxpool1->AddOutputDesc(conv1_outdesc);
    conv1->AddInputDesc(quant1_outdesc);
    conv1->AddOutputDesc(conv1_outdesc);
    dequant1->AddInputDesc(conv1_outdesc);
    dequant1->AddOutputDesc(out_desc0);
    maxpool2->AddInputDesc(conv1_outdesc);
    maxpool2->AddOutputDesc(conv1_outdesc);
    conv2->AddInputDesc(quant1_outdesc);
    conv2->AddOutputDesc(conv1_outdesc);
    dequant2->AddInputDesc(conv1_outdesc);
    dequant2->AddOutputDesc(out_desc0);
    sigmoid->AddInputDesc(out_desc0);
    sigmoid->AddOutputDesc(out_desc0);
    concat->AddOutputDesc(out2_desc0);
    quant->AddInputDesc(out2_desc0);
    quant->AddOutputDesc(quant2_desc0);
    end->AddInputDesc(quant2_desc0);

    NodePtr conv1_node = graph->AddNode(conv1);
    NodePtr maxpool1_node = graph->AddNode(maxpool1);
    NodePtr dequant1_node = graph->AddNode(dequant1);
    NodePtr conv2_node = graph->AddNode(conv2);
    NodePtr maxpool2_node = graph->AddNode(maxpool2);
    NodePtr dequant2_node = graph->AddNode(dequant2);
    NodePtr sigmoid_node = graph->AddNode(sigmoid);
    NodePtr quant_node = graph->AddNode(quant);
    NodePtr concat_node = graph->AddNode(concat);
    NodePtr end_node = graph->AddNode(end);

    ge::GraphUtils::AddEdge(conv1_node->GetOutDataAnchor(0), maxpool1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool1_node->GetOutDataAnchor(0), dequant1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(conv2_node->GetOutDataAnchor(0), maxpool2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool2_node->GetOutDataAnchor(0), dequant2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant2_node->GetOutDataAnchor(0), sigmoid_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(sigmoid_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(concat_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant_node->GetOutDataAnchor(0), end_node->GetInDataAnchor(0));
  }

  void InitDequantrelu6ConcatQuantGraph(ComputeGraphPtr &graph, ge::DataType quant_data_type) {
    OpDescPtr conv1 = std::make_shared<OpDesc>("conv1", CONV2D);
    OpDescPtr maxpool1 = std::make_shared<OpDesc>("maxpool1", "MaxPool");
    OpDescPtr dequant1 = std::make_shared<OpDesc>("dequant1", DEQUANT);
    dequant1->SetType(DEQUANT);
    OpDescPtr conv2 = std::make_shared<OpDesc>("conv2", CONV2D);
    OpDescPtr maxpool2 = std::make_shared<OpDesc>("maxpool2", "MaxPool");
    OpDescPtr dequant2 = std::make_shared<OpDesc>("dequant2", DEQUANT);
    dequant2->SetType(DEQUANT);
    OpDescPtr relu6 = std::make_shared<OpDesc>("relu6", "Relu6");
    relu6->SetType("Relu6");
    OpDescPtr quant = std::make_shared<OpDesc>("quant", QUANT);
    OpDescPtr concat = std::make_shared<OpDesc>("concat", CONCATD);
    OpDescPtr end = std::make_shared<OpDesc>("end", "End");

    ge::AttrUtils::SetFloat(quant, "scale", 0.1);
    ge::AttrUtils::SetFloat(quant, "offset", -128);
    ge::AttrUtils::SetInt(concat, "concat_dim", 1);
    // add descriptor
    ge::GeShape shape0({1, 64, 7, 7});
    ge::GeShape shape1({1, 128, 7, 7});
    GeTensorDesc out_desc0(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT8);
    GeTensorDesc conv1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT32);
    GeTensorDesc out_desc3(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc out2_desc0(shape1, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant2_desc0(shape1, ge::FORMAT_NCHW, quant_data_type);
    out_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out_desc0.SetOriginDataType(ge::DT_FLOAT);
    out_desc0.SetOriginShape(shape0);
    out2_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out2_desc0.SetOriginDataType(ge::DT_FLOAT);
    out2_desc0.SetOriginShape(shape1);

    concat->AddInputDesc(out_desc0);
    concat->AddInputDesc(out_desc0);
    maxpool1->AddInputDesc(conv1_outdesc);
    maxpool1->AddOutputDesc(conv1_outdesc);
    conv1->AddInputDesc(quant1_outdesc);
    conv1->AddOutputDesc(conv1_outdesc);
    dequant1->AddInputDesc(conv1_outdesc);
    dequant1->AddOutputDesc(out_desc0);
    maxpool2->AddInputDesc(conv1_outdesc);
    maxpool2->AddOutputDesc(conv1_outdesc);
    conv2->AddInputDesc(quant1_outdesc);
    conv2->AddOutputDesc(conv1_outdesc);
    dequant2->AddInputDesc(conv1_outdesc);
    dequant2->AddOutputDesc(out_desc0);
    relu6->AddInputDesc(out_desc0);
    relu6->AddOutputDesc(out_desc0);
    concat->AddOutputDesc(out2_desc0);
    quant->AddInputDesc(out2_desc0);
    quant->AddOutputDesc(quant2_desc0);
    end->AddInputDesc(quant2_desc0);

    NodePtr conv1_node = graph->AddNode(conv1);
    NodePtr maxpool1_node = graph->AddNode(maxpool1);
    NodePtr dequant1_node = graph->AddNode(dequant1);
    NodePtr conv2_node = graph->AddNode(conv2);
    NodePtr maxpool2_node = graph->AddNode(maxpool2);
    NodePtr dequant2_node = graph->AddNode(dequant2);
    NodePtr relu6_node = graph->AddNode(relu6);
    NodePtr quant_node = graph->AddNode(quant);
    NodePtr concat_node = graph->AddNode(concat);
    NodePtr end_node = graph->AddNode(end);

    ge::GraphUtils::AddEdge(conv1_node->GetOutDataAnchor(0), maxpool1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool1_node->GetOutDataAnchor(0), dequant1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(conv2_node->GetOutDataAnchor(0), maxpool2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool2_node->GetOutDataAnchor(0), dequant2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant2_node->GetOutDataAnchor(0), relu6_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(relu6_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(concat_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant_node->GetOutDataAnchor(0), end_node->GetInDataAnchor(0));
  }

  void InitDequantConcatQuantGraph2(ComputeGraphPtr &graph, ge::DataType quant_data_type) {
    OpDescPtr conv1 = std::make_shared<OpDesc>("conv1", CONV2D);
    OpDescPtr maxpool1 = std::make_shared<OpDesc>("maxpool1", "MaxPool");
    OpDescPtr dequant1 = std::make_shared<OpDesc>("dequant1", DEQUANT);
    dequant1->SetType(DEQUANT);
    OpDescPtr conv2 = std::make_shared<OpDesc>("conv2", CONV2D);
    OpDescPtr maxpool2 = std::make_shared<OpDesc>("maxpool2", "MaxPool");
    OpDescPtr dequant2 = std::make_shared<OpDesc>("dequant2", DEQUANT);
    dequant2->SetType(DEQUANT);
    OpDescPtr quant = std::make_shared<OpDesc>("quant", QUANT);
    OpDescPtr concat = std::make_shared<OpDesc>("concat", CONCATD);
    OpDescPtr end = std::make_shared<OpDesc>("end", "End");

    ge::AttrUtils::SetFloat(quant, "scale", 0.1);
    ge::AttrUtils::SetFloat(quant, "offset", -128);
    ge::AttrUtils::SetInt(concat, "concat_dim", 1);
    // add descriptor
    ge::GeShape shape0({1, 64, 7, 7});
    ge::GeShape shape1({1, 128, 7, 7});
    GeTensorDesc out_desc0(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT8);
    GeTensorDesc conv1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT32);
    GeTensorDesc out_desc3(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc out2_desc0(shape1, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant2_desc0(shape1, ge::FORMAT_NCHW, quant_data_type);
    out_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out_desc0.SetOriginDataType(ge::DT_FLOAT);
    out_desc0.SetOriginShape(shape0);
    out2_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out2_desc0.SetOriginDataType(ge::DT_FLOAT);
    out2_desc0.SetOriginShape(shape1);

    concat->AddInputDesc(out_desc0);
    concat->AddInputDesc(out_desc0);
    maxpool1->AddInputDesc(conv1_outdesc);
    maxpool1->AddOutputDesc(conv1_outdesc);
    conv1->AddInputDesc(quant1_outdesc);
    conv1->AddOutputDesc(conv1_outdesc);
    dequant1->AddInputDesc(conv1_outdesc);
    dequant1->AddOutputDesc(out_desc0);
    maxpool2->AddInputDesc(conv1_outdesc);
    maxpool2->AddOutputDesc(conv1_outdesc);
    conv2->AddInputDesc(quant1_outdesc);
    conv2->AddOutputDesc(conv1_outdesc);
    dequant2->AddInputDesc(conv1_outdesc);
    dequant2->AddOutputDesc(out_desc0);
    concat->AddOutputDesc(out2_desc0);
    quant->AddInputDesc(out2_desc0);
    quant->AddOutputDesc(quant2_desc0);
    end->AddInputDesc(quant2_desc0);

    NodePtr conv1_node = graph->AddNode(conv1);
    NodePtr maxpool1_node = graph->AddNode(maxpool1);
    NodePtr dequant1_node = graph->AddNode(dequant1);
    NodePtr conv2_node = graph->AddNode(conv2);
    NodePtr maxpool2_node = graph->AddNode(maxpool2);
    NodePtr dequant2_node = graph->AddNode(dequant2);
    NodePtr quant_node = graph->AddNode(quant);
    NodePtr concat_node = graph->AddNode(concat);
    NodePtr end_node = graph->AddNode(end);

    ge::GraphUtils::AddEdge(conv1_node->GetOutDataAnchor(0), maxpool1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool1_node->GetOutDataAnchor(0), dequant1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(conv2_node->GetOutDataAnchor(0), maxpool2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool2_node->GetOutDataAnchor(0), dequant2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant2_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(concat_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant_node->GetOutDataAnchor(0), end_node->GetInDataAnchor(0));
  }

  void InitDequantPoolConcatQuantGraph(ComputeGraphPtr &graph, ge::DataType quant_data_type) {
    OpDescPtr conv1 = std::make_shared<OpDesc>("conv1", CONV2D);
    OpDescPtr maxpool1 = std::make_shared<OpDesc>("maxpool1", "MaxPool");
    OpDescPtr dequant1 = std::make_shared<OpDesc>("dequant1", DEQUANT);
    dequant1->SetType(DEQUANT);
    OpDescPtr conv2 = std::make_shared<OpDesc>("conv2", CONV2D);
    OpDescPtr maxpool2 = std::make_shared<OpDesc>("maxpool2", "MaxPool");
    OpDescPtr quant = std::make_shared<OpDesc>("quant", QUANT);
    OpDescPtr concat = std::make_shared<OpDesc>("concat", CONCATD);
    OpDescPtr end = std::make_shared<OpDesc>("end", "End");

    ge::AttrUtils::SetFloat(quant, "scale", 0.1);
    ge::AttrUtils::SetFloat(quant, "offset", -128);
    ge::AttrUtils::SetInt(concat, "concat_dim", 1);
    // add descriptor
    ge::GeShape shape0({1, 64, 7, 7});
    ge::GeShape shape1({1, 128, 7, 7});
    GeTensorDesc out_desc0(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT8);
    GeTensorDesc conv1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT32);
    GeTensorDesc out_desc3(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc out2_desc0(shape1, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant2_desc0(shape1, ge::FORMAT_NCHW, quant_data_type);
    out_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out_desc0.SetOriginDataType(ge::DT_FLOAT);
    out_desc0.SetOriginShape(shape0);
    out2_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out2_desc0.SetOriginDataType(ge::DT_FLOAT);
    out2_desc0.SetOriginShape(shape1);

    concat->AddInputDesc(out_desc0);
    concat->AddInputDesc(out_desc0);
    maxpool1->AddInputDesc(conv1_outdesc);
    maxpool1->AddOutputDesc(conv1_outdesc);
    conv1->AddInputDesc(quant1_outdesc);
    conv1->AddOutputDesc(conv1_outdesc);
    dequant1->AddInputDesc(conv1_outdesc);
    dequant1->AddOutputDesc(out_desc0);
    maxpool2->AddInputDesc(conv1_outdesc);
    maxpool2->AddOutputDesc(conv1_outdesc);
    conv2->AddInputDesc(quant1_outdesc);
    conv2->AddOutputDesc(conv1_outdesc);
    concat->AddOutputDesc(out2_desc0);
    quant->AddInputDesc(out2_desc0);
    quant->AddOutputDesc(quant2_desc0);
    end->AddInputDesc(quant2_desc0);

    NodePtr conv1_node = graph->AddNode(conv1);
    NodePtr maxpool1_node = graph->AddNode(maxpool1);
    NodePtr dequant1_node = graph->AddNode(dequant1);
    NodePtr conv2_node = graph->AddNode(conv2);
    NodePtr maxpool2_node = graph->AddNode(maxpool2);
    NodePtr quant_node = graph->AddNode(quant);
    NodePtr concat_node = graph->AddNode(concat);
    NodePtr end_node = graph->AddNode(end);

    ge::GraphUtils::AddEdge(conv1_node->GetOutDataAnchor(0), maxpool1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool1_node->GetOutDataAnchor(0), dequant1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(conv2_node->GetOutDataAnchor(0), maxpool2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool2_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(concat_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant_node->GetOutDataAnchor(0), end_node->GetInDataAnchor(0));
  }

  void InitPoolDequantConcatQuantGraph(ComputeGraphPtr &graph, ge::DataType quant_data_type) {
    OpDescPtr conv1 = std::make_shared<OpDesc>("conv1", CONV2D);
    OpDescPtr maxpool1 = std::make_shared<OpDesc>("maxpool1", "MaxPool");
    OpDescPtr dequant1 = std::make_shared<OpDesc>("dequant1", DEQUANT);
    dequant1->SetType(DEQUANT);
    OpDescPtr conv2 = std::make_shared<OpDesc>("conv2", CONV2D);
    OpDescPtr maxpool2 = std::make_shared<OpDesc>("maxpool2", "MaxPool");
    OpDescPtr quant = std::make_shared<OpDesc>("quant", QUANT);
    OpDescPtr concat = std::make_shared<OpDesc>("concat", CONCATD);
    OpDescPtr end = std::make_shared<OpDesc>("end", "End");

    ge::AttrUtils::SetFloat(quant, "scale", 0.1);
    ge::AttrUtils::SetFloat(quant, "offset", -128);
    ge::AttrUtils::SetInt(concat, "concat_dim", 1);
    // add descriptor
    ge::GeShape shape0({1, 64, 7, 7});
    ge::GeShape shape1({1, 128, 7, 7});
    GeTensorDesc out_desc0(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT8);
    GeTensorDesc conv1_outdesc(shape0, ge::FORMAT_NCHW, ge::DT_INT32);
    GeTensorDesc out_desc3(shape0, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc out2_desc0(shape1, ge::FORMAT_NCHW, ge::DT_FLOAT);
    GeTensorDesc quant2_desc0(shape1, ge::FORMAT_NCHW, quant_data_type);
    out_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out_desc0.SetOriginDataType(ge::DT_FLOAT);
    out_desc0.SetOriginShape(shape0);
    out2_desc0.SetOriginFormat(ge::FORMAT_NCHW);
    out2_desc0.SetOriginDataType(ge::DT_FLOAT);
    out2_desc0.SetOriginShape(shape1);

    concat->AddInputDesc(out_desc0);
    concat->AddInputDesc(out_desc0);
    maxpool1->AddInputDesc(conv1_outdesc);
    maxpool1->AddOutputDesc(conv1_outdesc);
    conv1->AddInputDesc(quant1_outdesc);
    conv1->AddOutputDesc(conv1_outdesc);
    dequant1->AddInputDesc(conv1_outdesc);
    dequant1->AddOutputDesc(out_desc0);
    maxpool2->AddInputDesc(conv1_outdesc);
    maxpool2->AddOutputDesc(conv1_outdesc);
    conv2->AddInputDesc(quant1_outdesc);
    conv2->AddOutputDesc(conv1_outdesc);
    concat->AddOutputDesc(out2_desc0);
    quant->AddInputDesc(out2_desc0);
    quant->AddOutputDesc(quant2_desc0);
    end->AddInputDesc(quant2_desc0);

    NodePtr conv1_node = graph->AddNode(conv1);
    NodePtr maxpool1_node = graph->AddNode(maxpool1);
    NodePtr dequant1_node = graph->AddNode(dequant1);
    NodePtr conv2_node = graph->AddNode(conv2);
    NodePtr maxpool2_node = graph->AddNode(maxpool2);
    NodePtr quant_node = graph->AddNode(quant);
    NodePtr concat_node = graph->AddNode(concat);
    NodePtr end_node = graph->AddNode(end);

    ge::GraphUtils::AddEdge(conv1_node->GetOutDataAnchor(0), maxpool1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool1_node->GetOutDataAnchor(0), dequant1_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(conv2_node->GetOutDataAnchor(0), maxpool2_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(maxpool2_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(dequant1_node->GetOutDataAnchor(0), concat_node->GetInDataAnchor(1));
    ge::GraphUtils::AddEdge(concat_node->GetOutDataAnchor(0), quant_node->GetInDataAnchor(0));
    ge::GraphUtils::AddEdge(quant_node->GetOutDataAnchor(0), end_node->GetInDataAnchor(0));
  }

  static void DumpGraph(const ge::ComputeGraphPtr graph, string graph_name) {
    printf("start to dump graph %s...\n", graph_name.c_str());
    for (ge::NodePtr node : graph->GetAllNodes()) {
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
};
TEST_F(fusion_concat_quant_fusion_cast_ut, concat_quant01) {
  vector<ge::DataType> quant_data_types = {ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitGraph1(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    EXPECT_EQ(fe::SUCCESS, status);
  }
}

TEST_F(fusion_concat_quant_fusion_cast_ut, concat_quant02) {
  vector<ge::DataType> quant_data_types = {ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitGraph2(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    EXPECT_EQ(fe::NOT_CHANGED, status);
  }
}
TEST_F(fusion_concat_quant_fusion_cast_ut, concat_quant03) {
  vector<ge::DataType> quant_data_types = {ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitGraph3(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    EXPECT_EQ(fe::SUCCESS, status);
  }
}

TEST_F(fusion_concat_quant_fusion_cast_ut, no_same_input) {
  vector<ge::DataType> quant_data_types = {ge::DT_INT4, ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitGraph(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    size_t node_num = graph->GetDirectNodesSize();
    EXPECT_EQ(node_num, 7);
  }
}

TEST_F(fusion_concat_quant_fusion_cast_ut, same_input) {
  vector<ge::DataType> quant_data_types = {ge::DT_INT4, ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitSameInputGraph(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    size_t node_num = graph->GetDirectNodesSize();
    EXPECT_EQ(node_num, 8);
  }
}

TEST_F(fusion_concat_quant_fusion_cast_ut, same_input_diff_quant) {
  vector<ge::DataType> quant_data_types = {ge::DT_INT4, ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitSameInputDiffQuantGraph(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    size_t node_num = graph->GetDirectNodesSize();
    EXPECT_EQ(node_num, 8);
  }
}

TEST_F(fusion_concat_quant_fusion_cast_ut, relu_concat_quant) {
  vector<ge::DataType> quant_data_types = {ge::DT_INT4, ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitDequantConcatQuantGraph(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    size_t node_num = graph->GetDirectNodesSize();
    EXPECT_NE(node_num, 0);
    printf("node_num:%d\n", node_num);
  }
}

TEST_F(fusion_concat_quant_fusion_cast_ut, prelu_concat_quant_success_Ascend310B1) {
  vector<ge::DataType> quant_data_types = {ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitDequantPreluConcatQuantGraph(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    size_t node_num = graph->GetDirectNodesSize();
    // EXPECT_EQ(node_num, 11);
    printf("node_num:%d\n", node_num);
  }
}

TEST_F(fusion_concat_quant_fusion_cast_ut, concat_quant_success_Ascend310B1) {
  vector<ge::DataType> quant_data_types = {ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitDequantConcatQuantGraph2(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    size_t node_num = graph->GetDirectNodesSize();
    EXPECT_EQ(node_num, 10);
    printf("node_num:%d\n", node_num);
  }
}

TEST_F(fusion_concat_quant_fusion_cast_ut, sigmoid_concat_quant_failed_Ascend310B1) {
  vector<ge::DataType> quant_data_types = {ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitDequantSigmoidConcatQuantGraph(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    size_t node_num = graph->GetDirectNodesSize();
    EXPECT_EQ(node_num, 10);
    printf("node_num:%d\n", node_num);
  }
}

TEST_F(fusion_concat_quant_fusion_cast_ut, relu6_concat_quant_failed_Ascend035) {
  std::string soc_version_before = PlatformUtils::Instance().GetSocVersion();
  printf("before ReadConfig socversion = %s", soc_version_before.c_str());
  InitWithSocVersion("Ascend035", "");

  std::string soc_version_new = PlatformUtils::Instance().GetSocVersion();
  printf("after ReadConfig socversion = %s", soc_version_new.c_str());
  vector<ge::DataType> quant_data_types = {ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitDequantrelu6ConcatQuantGraph(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    size_t node_num = graph->GetDirectNodesSize();
    EXPECT_EQ(node_num, 10);
    printf("node_num:%d\n", node_num);
  }
  InitWithSocVersion(soc_version_before, "");
}

TEST_F(fusion_concat_quant_fusion_cast_ut, relu6_concat_quant_success_Ascend310B1) {
  std::string soc_version_before = PlatformUtils::Instance().GetSocVersion();
  printf("before ReadConfig socversion = %s", soc_version_before.c_str());
  InitWithSocVersion("Ascend310B1", "");

  std::string soc_version_new = PlatformUtils::Instance().GetSocVersion();
  printf("after ReadConfig socversion = %s", soc_version_new.c_str());
  vector<ge::DataType> quant_data_types = {ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitDequantrelu6ConcatQuantGraph(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    size_t node_num = graph->GetDirectNodesSize();
    EXPECT_EQ(node_num, 11);
    printf("node_num:%d\n", node_num);
  }
  InitWithSocVersion(soc_version_before, "");
}

TEST_F(fusion_concat_quant_fusion_cast_ut, concat_quant_success_bs9sx1ac) {
  std::string soc_version_before = PlatformUtils::Instance().GetSocVersion();
  printf("before ReadConfig socversion = %s", soc_version_before.c_str());
  InitWithSocVersion("Ascend310P3", "");

  std::string soc_version_new = PlatformUtils::Instance().GetSocVersion();
  printf("after ReadConfig socversion = %s", soc_version_new.c_str());

  vector<ge::DataType> quant_data_types = {ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitDequantConcatQuantGraph2(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    size_t node_num = graph->GetDirectNodesSize();
    EXPECT_EQ(node_num, 10);
    printf("node_num:%d\n", node_num);
  }
  InitWithSocVersion(soc_version_before, "");
}

TEST_F(fusion_concat_quant_fusion_cast_ut, prelu_concat_quant_failed_Ascend310B1) {
  vector<ge::DataType> quant_data_types = {ge::DT_INT4};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitDequantPreluConcatQuantGraph(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    size_t node_num = graph->GetDirectNodesSize();
    EXPECT_EQ(node_num, 10);
    printf("node_num:%d\n", node_num);
  }
}

TEST_F(fusion_concat_quant_fusion_cast_ut, prelu_concat_quant_success_bs9sx1ac) {
  std::string soc_version_before = PlatformUtils::Instance().GetSocVersion();
  printf("before ReadConfig socversion = %s", soc_version_before.c_str());
  InitWithSocVersion("Ascend310P3", "");

  std::string soc_version_new = PlatformUtils::Instance().GetSocVersion();
  printf("after ReadConfig socversion = %s", soc_version_new.c_str());

  vector<ge::DataType> quant_data_types = {ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitDequantPreluConcatQuantGraph(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    size_t node_num = graph->GetDirectNodesSize();
    EXPECT_EQ(node_num, 10);
    printf("node_num:%d\n", node_num);
  }
  InitWithSocVersion(soc_version_before, "");
}

TEST_F(fusion_concat_quant_fusion_cast_ut, relu_concat_quant_success) {
  std::string soc_version_before = PlatformUtils::Instance().GetSocVersion();
  printf("before ReadConfig socversion = %s", soc_version_before.c_str());
  InitWithSocVersion("Ascend310", "");

  std::string soc_version_new = PlatformUtils::Instance().GetSocVersion();
  printf("after ReadConfig socversion = %s", soc_version_new.c_str());
  vector<ge::DataType> quant_data_types = {ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitDequantReluConcatQuantGraph(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    size_t node_num = graph->GetDirectNodesSize();
    EXPECT_EQ(node_num, 11);
    printf("node_num:%d\n", node_num);
  }
  InitWithSocVersion(soc_version_before, "");
}

TEST_F(fusion_concat_quant_fusion_cast_ut, relu_concat_quant_failed_Ascend310B1) {
  std::string soc_version_before = PlatformUtils::Instance().GetSocVersion();
  printf("before ReadConfig socversion = %s", soc_version_before.c_str());
  InitWithSocVersion("Ascend310", "");

  std::string soc_version_new = PlatformUtils::Instance().GetSocVersion();
  printf("after ReadConfig socversion = %s", soc_version_new.c_str());
  vector<ge::DataType> quant_data_types = {ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitDequantReluConcatQuantGraph2(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    size_t node_num = graph->GetDirectNodesSize();
    EXPECT_EQ(node_num, 10);
    printf("node_num:%d\n", node_num);
  }
  InitWithSocVersion(soc_version_before, "");
}

TEST_F(fusion_concat_quant_fusion_cast_ut, relu_concat_quant_failed) {
  std::string soc_version_new = PlatformUtils::Instance().GetSocVersion();
  vector<ge::DataType> quant_data_types = {ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitDequantReluConcatQuantGraph2(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    size_t node_num = graph->GetDirectNodesSize();
    EXPECT_EQ(node_num, 10);
    printf("node_num:%d\n", node_num);
  }
}

TEST_F(fusion_concat_quant_fusion_cast_ut, relu_concat_failed_01) {
  vector<ge::DataType> quant_data_types = {ge::DT_INT4, ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitDequantPoolConcatQuantGraph(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    size_t node_num = graph->GetDirectNodesSize();
    EXPECT_EQ(node_num, 8);
    printf("node_num:%d\n", node_num);
  }
}

TEST_F(fusion_concat_quant_fusion_cast_ut, relu_concat_failed_02) {
  vector<ge::DataType> quant_data_types = {ge::DT_INT4, ge::DT_INT8};
  for (auto quant_data_type : quant_data_types) {
    ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
    InitPoolDequantConcatQuantGraph(graph, quant_data_type);
    ConcatQuantFusionPass pass;
    vector<GraphPass *> passes = {&pass};
    Status status = PassManager::Run(*graph, passes);
    DumpGraph(graph, "test");
    size_t node_num = graph->GetDirectNodesSize();
    EXPECT_EQ(node_num, 8);
    printf("node_num:%d\n", node_num);
  }
}
}
