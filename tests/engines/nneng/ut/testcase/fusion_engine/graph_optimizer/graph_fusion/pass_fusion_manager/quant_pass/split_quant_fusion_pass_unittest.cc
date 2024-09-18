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
#include "graph_optimizer/graph_fusion/fusion_pass_manager/builtin_pass/quant_pass/requant_fusion_pass/split_quant_fusion_pass.h"
#include "common/platform_utils.h"
#include "common/configuration.h"
#include "common/fe_utils.h"
#include "pass_manager.h"
#include "common/graph/fe_graph_utils.h"
#include "ops_store/ops_kernel_manager.h"
#include "../../../../../../../graph_constructor/graph_constructor.h"
#include "graph/ge_local_context.h"
#include "graph/operator_reg.h"
#include "graph/operator.h"
#include "register/register.h"
#undef protected
#undef private

using namespace std;
using namespace ge;
using namespace fe;

namespace fe {

class UTEST_split_quant_fusion_pass : public testing::Test {
 public:
  const string GRAPH_NAME = "test";
  const string CONCATD = "ConcatD";
  const string DEQUANT = "AscendDequant";
  const string REQUANT = "AscendRequant";
  const string QUANT = "AscendQuant";
  const string CONV2D = "Conv2D";
  const string SPLIT = "Split";
  const string MAXPOOL = "MaxPool";
  const string POOLING = "Pooling";
  const string RELU = "Relu";
  const string LEAKYRELU = "LeakyRelu";

protected:
  static void SetUpTestCase() {
    PlatformUtils::Instance().soc_version_ = "Ascend910A";
  }
  void SetUp() {
    FEOpsStoreInfo feOpsStoreInfo;
    OpKernelInfoPtr opKernelInfoPtr1 = std::make_shared<OpKernelInfo>(STRIDEDWRITE);
    OpKernelInfoPtr opKernelInfoPtr2 = std::make_shared<OpKernelInfo>(STRIDEDREAD);
    SubOpInfoStorePtr subOpInfoStorePtr = std::make_shared<SubOpInfoStore>(feOpsStoreInfo);
    subOpInfoStorePtr->op_kernel_info_map_.emplace(std::make_pair(STRIDEDWRITE, opKernelInfoPtr1));
    subOpInfoStorePtr->op_kernel_info_map_.emplace(std::make_pair(STRIDEDREAD, opKernelInfoPtr2));
    OpsKernelManager::Instance(AI_CORE_NAME).sub_ops_store_map_[EN_IMPL_HW_TBE] = subOpInfoStorePtr;
  }
  void TearDown() {}

  void BuildGraph_01(ge::ComputeGraphPtr &graph, ge::DataType dtype = ge::DT_INT8) {
    ge::GeShape original_shape = ge::GeShape({1, 2, 3, 4});
    GraphConstructor test(graph, "", ge::FORMAT_NCHW, dtype, original_shape);
    test.AddOpDesc(EN_IMPL_HW_TBE, "Split", "split0", "Split", 2, 2)
        .AddOpDesc(EN_IMPL_HW_TBE, "AscendDequant", "dequant0", DEQUANT, 1, 1)
        .AddOpDesc(EN_IMPL_HW_TBE, "AscendQuant", "quant0", QUANT, 1, 1)
        .Attr("quant0", "scale", float(1))
        .Attr("quant0", "offset", float(1))
        .AddOpDesc(EN_IMPL_HW_TBE, "AscendQuant", "quant1", QUANT, 1, 1)
        .Attr("quant1", "scale", float(1))
        .Attr("quant1", "offset", float(1))
        .AddOpDesc(EN_IMPL_HW_TBE, "Convolution", "conv2d0", CONV2D, 1, 1)
        .AddOpDesc(EN_IMPL_HW_TBE, "Convolution", "conv2d1", CONV2D, 1, 1)
        .AddOpDesc(EN_IMPL_HW_TBE, "Convolution", "conv2d2", CONV2D, 1, 1)
        .AddOpDesc("const0", "Const", 1, 1)
        
        .SetInput("quant0", "split0:0", ge::FORMAT_NCHW, ge::FORMAT_NCHW, {1,1,3,4})
        .SetInput("quant1", "split0:1", ge::FORMAT_NCHW, ge::FORMAT_NCHW, {1,1,3,4})
        .SetInput("split0:0", "const0")
        .SetInput("split0:1", "dequant0")
        .SetInput("dequant0", "conv2d0")
        .SetInput("conv2d1", "quant0")
        .SetInput("conv2d2", "quant1");
    
    ge::NodePtr dequant0;
    ge::NodePtr split0;
    test.GetNodeByName("split0", split0);
    split0->GetOpDesc()->MutableInputDesc(1)->SetDataType(ge::DT_FLOAT);
    split0->GetOpDesc()->MutableInputDesc(1)->SetOriginDataType(ge::DT_FLOAT);
    test.GetNodeByName("dequant0", dequant0);
    uint64_t data[] = {1};
    ge::GeTensorDesc tensor_desc(ge::GeShape({1}), ge::FORMAT_NCHW, ge::DT_UINT64);
    ge::GeTensorPtr tensor = std::make_shared<ge::GeTensor>(tensor_desc, (uint8_t *) data, sizeof(data));
    vector<ge::GeTensorPtr> weights = {tensor};
    ge::OpDescUtils::SetWeights(dequant0, weights);

    test.DumpGraph(graph);
  }

  void BuildGraph_02(ge::ComputeGraphPtr &graph, ge::DataType dtype = ge::DT_INT8) {
    ge::GeShape original_shape = ge::GeShape({NCHW_DIM_N, 32, NCHW_DIM_H, NCHW_DIM_W});
    GraphConstructor test(graph, "", ge::FORMAT_NCHW, dtype,
                          original_shape);
    test.AddOpDesc(EN_IMPL_HW_TBE, "Split", "split0", "Split", 2, 2)
        .AddOpDesc(EN_IMPL_HW_TBE, "AscendDequant", "dequant0", DEQUANT, 1, 1)
        .AddOpDesc(EN_IMPL_HW_TBE, "AscendQuant", "quant0", QUANT, 1, 1)
        .Attr("quant0", "scale", float(1))
        .Attr("quant0", "offset", float(1))
        .AddOpDesc(EN_IMPL_HW_TBE, "ElemWise", "relu0", RELU, 1, 1)
        .AddOpDesc(EN_IMPL_HW_TBE, "Convolution", "conv2d0", CONV2D, 1, 1)
        .AddOpDesc(EN_IMPL_HW_TBE, "Convolution", "conv2d1", CONV2D, 1, 1)
        .AddOpDesc(EN_IMPL_HW_TBE, "Convolution", "conv2d2", CONV2D, 1, 1)
        .AddOpDesc("const0", "Const", 1, 1)
        
        .SetInput("quant0", "split0:0")
        .SetInput("relu0", "split0:1")
        .SetInputs("split0", {"const0", "dequant0"})
        .SetInput("dequant0", "conv2d0")
        .SetInput("conv2d1", "quant0")
        .SetInput("conv2d2", "quant1");

    test.DumpGraph(graph);
  }

  void BuildGraph_03(ge::ComputeGraphPtr &graph, ge::DataType dtype = ge::DT_INT8) {
    ge::GeShape original_shape = ge::GeShape({1, 2, 3, 4});
    GraphConstructor test(graph, "", ge::FORMAT_NCHW, dtype, original_shape);
    test.AddOpDesc(EN_IMPL_HW_TBE, "Relu", "relu0", RELU, 1, 1)
        .AddOpDesc(EN_IMPL_HW_TBE, "Split", "split0", SPLIT, 2, 2)
        .AddOpDesc(EN_IMPL_HW_TBE, "AscendDequant", "dequant0", DEQUANT, 1, 1)
        .AddOpDesc(EN_IMPL_HW_TBE, "AscendQuant", "quant0", QUANT, 1, 1)
        .Attr("quant0", "scale", float(1))
        .Attr("quant0", "offset", float(1))
        .AddOpDesc(EN_IMPL_HW_TBE, "AscendQuant", "quant1", QUANT, 1, 1)
        .Attr("quant1", "scale", float(1))
        .Attr("quant1", "offset", float(1))
        .AddOpDesc(EN_IMPL_HW_TBE, "Convolution", "conv2d0", CONV2D, 1, 1)
        .AddOpDesc(EN_IMPL_HW_TBE, "Convolution", "conv2d1", CONV2D, 1, 1)
        .AddOpDesc(EN_IMPL_HW_TBE, "Convolution", "conv2d2", CONV2D, 1, 1)
        .AddOpDesc("const0", "Const", 1, 1)
        
        .SetInput("quant0", "split0:0", ge::FORMAT_NCHW, ge::FORMAT_NCHW, {1,1,3,4})
        .SetInput("quant1", "split0:1", ge::FORMAT_NCHW, ge::FORMAT_NCHW, {1,1,3,4})
        .SetInput("split0:0", "const0")
        .SetInput("split0:1", "relu0")
        .SetInput("relu0", "dequant0")
        .SetInput("dequant0", "conv2d0")
        .SetInput("conv2d1", "quant0")
        .SetInput("conv2d2", "quant1");
    
    ge::NodePtr dequant0;
    ge::NodePtr split0;
    test.GetNodeByName("split0", split0);
    split0->GetOpDesc()->MutableInputDesc(1)->SetDataType(ge::DT_FLOAT);
    split0->GetOpDesc()->MutableInputDesc(1)->SetOriginDataType(ge::DT_FLOAT);
    test.GetNodeByName("dequant0", dequant0);
    uint64_t data[] = {1};
    ge::GeTensorDesc tensor_desc(ge::GeShape({1}), ge::FORMAT_NCHW, ge::DT_UINT64);
    ge::GeTensorPtr tensor = std::make_shared<ge::GeTensor>(tensor_desc, (uint8_t *) data, sizeof(data));
    vector<ge::GeTensorPtr> weights = {tensor};
    ge::OpDescUtils::SetWeights(dequant0, weights);

    test.DumpGraph(graph);
  }
};

TEST_F(UTEST_split_quant_fusion_pass, split_quant_fusion_success) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
  BuildGraph_01(graph);
  auto options = ge::GetThreadLocalContext().GetAllGraphOptions();
  options[ge::PRECISION_MODE] = "must_keep_origin_dtype";
  ge::GetThreadLocalContext().SetGraphOption(options);
  SplitQuantFusionPass pass1;
  vector<GraphPass*> passes = {&pass1};
  Status status = PassManager::Run(*graph, passes);
  for (auto &node : graph->GetDirectNode()) {
    if (node->GetType() == QUANT) {
      EXPECT_EQ(node->GetName(), "new_quant_before_split0");
    }
  }
}

TEST_F(UTEST_split_quant_fusion_pass, split_quant_fusion_failed_01) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
  BuildGraph_02(graph);

  auto options = ge::GetThreadLocalContext().GetAllGraphOptions();
  options[ge::PRECISION_MODE] = "must_keep_origin_dtype";
  ge::GetThreadLocalContext().SetGraphOption(options);
  SplitQuantFusionPass pass1;
  vector<GraphPass*> passes = {&pass1};
  Status status = PassManager::Run(*graph, passes);
  EXPECT_EQ(status, NOT_CHANGED);
}

TEST_F(UTEST_split_quant_fusion_pass, relu_split_quant_fusion_success) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>(GRAPH_NAME);
  BuildGraph_03(graph);
  auto options = ge::GetThreadLocalContext().GetAllGraphOptions();
  options[ge::PRECISION_MODE] = "must_keep_origin_dtype";
  ge::GetThreadLocalContext().SetGraphOption(options);
  SplitQuantFusionPass pass1;
  vector<GraphPass*> passes = {&pass1};
  Status status = PassManager::Run(*graph, passes);
  for (auto &node : graph->GetDirectNode()) {
    if (node->GetType() == QUANT) {
      EXPECT_EQ(node->GetName(), "new_quant_before_split0");
    }
  }
}

REG_OP(AscendQuant)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(y, TensorType({DT_INT8}))
    .OP_END_FACTORY_REG(AscendQuant)

}  // namespace fe
