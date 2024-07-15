/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include "macro_utils/dt_public_scope.h"
#include "graph/normal_graph/op_desc_impl.h"
#include "graph/op_desc.h"
#include "engine/ffts_plus/converter/sgt_plugin_manager.h"
#include "macro_utils/dt_public_unscope.h"
#include "engine/ffts_plus/converter/ffts_plus_common.h"
#include "engine/aicore/converter/aicore_ffts_node_converter.h"
#include "engine/ffts_plus/converter/ffts_subgraph_converter.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "engine/gelocal/inputs_converter.h"
#include "engine/node_converter_utils.h"
#include "engine/aicore/fe_rt2_common.h"
#include "engine/ffts_plus/converter/ffts_plus_proto_transfer.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/op_desc_utils_ex.h"
#include "graph_builder/exe_graph_comparer.h"
#include "common/share_graph.h"
#include "faker/global_data_faker.h"
#include "common/bg_test.h"
#include "common/topo_checker.h"
#include "common/sgt_slice_type.h"
#include "register/op_impl_registry.h"
#include "lowering/graph_converter.h"
#include "graph_builder/bg_kernel_launch.h"
#include "op_tiling/op_tiling_constants.h"
#include "ut/ge/test_tools_task_info.h"
#include "ut/ge/test_tools_hook_func.h"
#include "graph_builder/bg_tiling.h"
#include "graph_tuner/rt2_src/graph_tunner_rt2_stub.h"
#include "runtime/subscriber/global_dumper.h"
#include "graph/utils/graph_dump_utils.h"

using namespace ge;
using namespace gert::bg;
extern std::string g_qos_manager_stub_mock;
extern std::string g_qos_manager_ret;

namespace gert {

const std::string kFFTSAiCoreLowerFuncTest = "ffts_ai_core_lower_func_test";
LowerResult LoweringFFTSAiCoreNodeTest(const ge::NodePtr &node, const LowerInput &lower_input) {
  return {HyperStatus::ErrorStatus(static_cast<const char *>("TEST failed.")), {}, {}, {}};
}
REGISTER_NODE_CONVERTER_PLACEMENT(kFFTSAiCoreLowerFuncTest.c_str(), kOnDeviceHbm, LoweringFFTSAiCoreNodeTest);

class FFTSGraphLoweringUT : public testing::Test {
 public:
  void SetUp() override {
    SgtPluginManager::GetInstance().Initialize();
    SgtPluginManager::GetInstance().GetSgtFunctions();
    SgtPluginManager::GetInstance().ffts_pre_thread_func_ = tune::FFTSGraphPreThreadV2New;
    SgtPluginManager::GetInstance().ffts_thread_func_ = tune::FFTSNodeThreadV2;
    SgtPluginManager::GetInstance().init_flag_ = true;
  }
  void TearDown() override {
    while (bg::ValueHolder::PopGraphFrame() != nullptr) {
    }
  }
  void TestFFTSSingleLowering(ComputeGraphPtr &graph, LoweringGlobalData &global_data, bool expect) {
    ASSERT_NE(graph, nullptr);
    graph->TopologicalSorting();
    (void)bg::ValueHolder::PopGraphFrame();
    ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
    model_desc_holder.SetSpaceRegistry(SpaceRegistryFaker().Build());
    auto exe_graph = GraphConverter()
        .SetModelDescHolder(&model_desc_holder)
        .ConvertComputeGraphToExecuteGraph(graph, global_data);
    if (expect) {
      ASSERT_NE(exe_graph, nullptr);
    } else {
      ASSERT_EQ(exe_graph, nullptr);
      return;
    }
    ge::DumpGraph(exe_graph.get(), "LoweringSingleFFTSGraph");
  }
  void TestFFTSLowering(ComputeGraphPtr &graph, LoweringGlobalData &global_data) {
    ASSERT_NE(graph, nullptr);
    graph->TopologicalSorting();
    (void)bg::ValueHolder::PopGraphFrame();
    ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
    model_desc_holder.SetSpaceRegistry(SpaceRegistryFaker().Build());
    auto exe_graph = GraphConverter()
        .SetModelDescHolder(&model_desc_holder)
        .ConvertComputeGraphToExecuteGraph(graph, global_data);
    ASSERT_NE(exe_graph, nullptr);
    ge::DumpGraph(exe_graph.get(), "LoweringFFTSGraph");
  }
  void TestFFTSSingleLoweringFail(ComputeGraphPtr &graph, LoweringGlobalData &global_data) {
    ASSERT_NE(graph, nullptr);
    (void)bg::ValueHolder::PopGraphFrame();
    ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
    model_desc_holder.SetSpaceRegistry(SpaceRegistryFaker().Build());
    auto exe_graph = GraphConverter()
        .SetModelDescHolder(&model_desc_holder)
        .ConvertComputeGraphToExecuteGraph(graph, global_data);
    ASSERT_EQ(exe_graph, nullptr);
  }
};

/***********************************************************************************************************************
 *
 * Data    Data  Data  const
 *   \      |     /    /
 *    \     |    /    /
 *     \    |   /    /                              Data   Data    Data   Data
 *      \   |  /    /                                 \     /       \    /
 *   PartitionedCall                                   \   /        \  /
 *          |                                          ReShape     Conv2D
 *          |                                              \        /
 *          |                                               \     /
 *          |                                                Add
 *          |                                                 |
 *          |                                             ReduceMean
 *          |                                                 |
 *          |                                                Relu
 *      NetOutput                                             |
 *                                                         Idendity
 *                                                            |
 *                                                        NetOutput
 *
 *
 **********************************************************************************************************************/
static void BuildFftsPlusGraph(ComputeGraphPtr &root_graph, ComputeGraphPtr &ffts_plus_graph,
                               TBEKernelStore *kernel_store = nullptr) {
  uint32_t mem_offset = 0U;
  DEF_GRAPH(g1) {
    CHAIN(NODE("_arg_0", DATA)->NODE("PartitionedCall_0", PARTITIONEDCALL)->NODE("Node_Output", NETOUTPUT));
    CHAIN(NODE("_arg_1", DATA)->NODE("PartitionedCall_0"));
    CHAIN(NODE("_arg_2", DATA)->NODE("PartitionedCall_0"));
    CHAIN(NODE("shape", CONSTANT)->NODE("PartitionedCall_0"));
  };
  root_graph = ToComputeGraph(g1);
  root_graph->SetGraphUnknownFlag(true);
  SetUnknownOpKernel(root_graph, mem_offset, true);

  AttrUtils::SetStr(root_graph->FindNode("PartitionedCall_0")->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");
  auto data_0_desc = root_graph->FindNode("_arg_0")->GetOpDesc();
  AttrUtils::SetInt(data_0_desc, "index", 0);
  AttrUtils::SetInt(root_graph->FindNode("_arg_1")->GetOpDesc(), "index", 1);
  AttrUtils::SetInt(root_graph->FindNode("_arg_2")->GetOpDesc(), "index", 2);
  AttrUtils::SetInt(root_graph->FindNode("shape")->GetOpDesc(), "index", 3);

  auto shape_const = root_graph->FindNode("shape");
  shape_const->GetOpDesc()->MutableOutputDesc(0)->SetDataType(ge::DT_INT64);
  shape_const->GetOpDesc()->MutableOutputDesc(0)->SetShape(GeShape({4}));
  shape_const->GetOpDesc()->MutableOutputDesc(0)->SetOriginShape(GeShape({4}));
  shape_const->GetOpDesc()->MutableOutputDesc(0)->SetFormat(ge::FORMAT_ND);
  shape_const->GetOpDesc()->MutableOutputDesc(0)->SetOriginFormat(FORMAT_ND);
  TensorUtils::SetSize(*shape_const->GetOpDesc()->MutableOutputDesc(0), 32);
  GeTensor x_reshape_const_tensor(shape_const->GetOpDesc()->GetOutputDesc(0));
  std::vector<int64_t> x_reshape_const_data({4, 4, 4, 4});
  x_reshape_const_tensor.SetData(reinterpret_cast<uint8_t *>(x_reshape_const_data.data()),
                                 x_reshape_const_data.size() * sizeof(int64_t));
  AttrUtils::SetTensor(shape_const->GetOpDesc(), "value", x_reshape_const_tensor);

  DEF_GRAPH(g2) {
    auto data_0 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 0);
    auto data_1 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 1);
    auto data_2 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 2);
    auto data_3 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 3);
    auto conv_0 = OP_CFG("CONV2D_T")
        .Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM))
        .Attr(ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIV)
        .Attr(TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF");
    auto add_0 = OP_CFG("ADD_T").Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM))
        .Attr(ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIV);
    auto reduce_0 = OP_CFG("REDUCE_T").Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM))
        .Attr(ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeMixAIV);
    auto relu_0 = OP_CFG("RELU_T").Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM))
        .Attr(ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIV);
    auto reshape_0 = OP_CFG("Reshape").Attr("_ge_attr_op_kernel_lib_name", "DNN_VM_GE_LOCAL_OP_STORE");
    auto identity_0 = OP_CFG("Identity").Attr("_ge_attr_op_kernel_lib_name", "DNN_VM_RTS_FFTS_PLUS_OP_STORE");

    CHAIN(NODE("sgt_graph/_arg_0", data_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Conv2D", conv_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Add", add_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/ReduceMean", reduce_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Relu", relu_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/identity", identity_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Node_Output", NETOUTPUT));
    CHAIN(NODE("sgt_graph/_arg_1", data_1)->EDGE(0, 1)->NODE("sgt_graph/Conv2D", conv_0));
    CHAIN(NODE("sgt_graph/_arg_2", data_2)->EDGE(0, 0)->NODE("sgt_graph/Reshape", reshape_0));
    CHAIN(NODE("sgt_graph/_arg_3", data_3)->EDGE(0, 1)->NODE("sgt_graph/Reshape", reshape_0));
    CHAIN(NODE("sgt_graph/Reshape", reshape_0)->EDGE(0, 1)->NODE("sgt_graph/Add", add_0));
  };
  ffts_plus_graph = ToComputeGraph(g2);
  auto conv2d_desc = ffts_plus_graph->FindNode("sgt_graph/Conv2D")->GetOpDesc();
  auto add_desc = ffts_plus_graph->FindNode("sgt_graph/Add")->GetOpDesc();
  auto reduce_desc = ffts_plus_graph->FindNode("sgt_graph/ReduceMean")->GetOpDesc();
  auto relu_desc = ffts_plus_graph->FindNode("sgt_graph/Relu")->GetOpDesc();
  auto reshape_desc = ffts_plus_graph->FindNode("sgt_graph/Reshape")->GetOpDesc();
  auto identity_desc = ffts_plus_graph->FindNode("sgt_graph/identity")->GetOpDesc();
  conv2d_desc->SetOpKernelLibName(ge::kEngineNameAiCore);
  add_desc->SetOpKernelLibName(ge::kEngineNameAiCore);
  reduce_desc->SetOpKernelLibName(ge::kEngineNameAiCore);
  relu_desc->SetOpKernelLibName(ge::kEngineNameAiCore);
  (void)ge::AttrUtils::SetBool(conv2d_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetBool(add_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetBool(reduce_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetBool(relu_desc, kUnknownShapeFromFe, true);
  AttrUtils::SetInt(ffts_plus_graph->FindNode("sgt_graph/_arg_0")->GetOpDesc(), "index", 0);
  AttrUtils::SetInt(ffts_plus_graph->FindNode("sgt_graph/_arg_1")->GetOpDesc(), "index", 1);
  AttrUtils::SetInt(ffts_plus_graph->FindNode("sgt_graph/_arg_2")->GetOpDesc(), "index", 2);
  AttrUtils::SetInt(ffts_plus_graph->FindNode("sgt_graph/_arg_3")->GetOpDesc(), "index", 3);

  std::vector<int32_t> unknown_axis = {0};
  ge::AttrUtils::SetListInt(conv2d_desc, "unknown_axis_index", unknown_axis);
  int64_t param_k = 0;
  int64_t param_b = 0;
  (void)ge::AttrUtils::SetInt(conv2d_desc, "param_k", param_k);
  (void)ge::AttrUtils::SetInt(conv2d_desc, "param_b", param_b);
  std::vector<uint32_t> input_tensor_indexes;
  std::vector<uint32_t> output_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(conv2d_desc, ge::kInputTensorIndexs, input_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(conv2d_desc, ge::kOutputTensorIndexs, output_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(add_desc, ge::kInputTensorIndexs, input_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(add_desc, ge::kOutputTensorIndexs, output_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(reduce_desc, ge::kInputTensorIndexs, input_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(reduce_desc, ge::kOutputTensorIndexs, output_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(relu_desc, ge::kInputTensorIndexs, input_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(relu_desc, ge::kOutputTensorIndexs, output_tensor_indexes);
  (void)ge::AttrUtils::SetInt(conv2d_desc, bg::kMaxTilingSize, 50);
  (void)ge::AttrUtils::SetInt(add_desc, bg::kMaxTilingSize, 50);
  (void)ge::AttrUtils::SetInt(reduce_desc, bg::kMaxTilingSize, 50);
  (void)ge::AttrUtils::SetInt(relu_desc, bg::kMaxTilingSize, 50);

  string compile_info_key = "compile_info_key";
  string compile_info_json = "{\"_workspace_size_list\":[]}";
  std::vector<char> test_bin(64, '\0');
  ge::TBEKernelPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  (void)ge::AttrUtils::SetStr(conv2d_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(conv2d_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  conv2d_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(conv2d_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
  AttrUtils::SetBool(conv2d_desc, "_kernel_list_first_name", true);
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  add_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(add_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AIVEC");

  std::vector<std::string> names_prefix;
  names_prefix.emplace_back("_mix_aic");
  names_prefix.emplace_back("_mix_aiv");
  (void)ge::AttrUtils::SetListStr(reduce_desc, ge::ATTR_NAME_KERNEL_NAMES_PREFIX, names_prefix);
  (void)ge::AttrUtils::SetStr(reduce_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(reduce_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  reduce_desc->SetExtAttr(std::string("_mix_aic") + OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  reduce_desc->SetExtAttr(std::string("_mix_aiv") + OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(reduce_desc, ge::TVM_ATTR_NAME_MAGIC, "FFTS_BINARY_MAGIC_ELF_MIX_AIC");

  // force relu sink static bin
  // AttrUtils::SetBool(add_desc, "_kernel_list_first_name", true);
  (void)ge::AttrUtils::SetStr(relu_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(relu_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  relu_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(relu_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AIVEC");
  AttrUtils::SetBool(relu_desc, "_kernel_list_first_name", true);

  ffts_plus_graph->SetGraphUnknownFlag(true);
  SetUnknownOpKernel(ffts_plus_graph, mem_offset);

  std::vector<int32_t> depend_idx={1};
  ge::AttrUtils::SetListInt(reshape_desc, kThreadDependInputVal, depend_idx);
  reshape_desc->SetOpEngineName("DNN_VM_GE_LOCAL");
  reshape_desc->SetOpKernelLibName("DNN_VM_GE_LOCAL_OP_STORE");
  reshape_desc->AppendIrInput("x", kIrInputRequired);
  reshape_desc->AppendIrInput("shape", kIrInputRequired);
  reshape_desc->MutableOutputDesc(0)->SetDataType(ge::DT_INT64);
  reshape_desc->MutableOutputDesc(0)->SetOriginDataType(ge::DT_INT64);
  reshape_desc->MutableOutputDesc(0)->SetOriginShape(GeShape({-1, -1, 4, 4}));
  reshape_desc->MutableOutputDesc(0)->SetShape(GeShape({-1, -1, 4, 4}));
  auto &name_index = reshape_desc->MutableAllInputName();
  name_index.clear();
  name_index["x"] = 0;
  name_index["shape"] = 1;


  identity_desc->SetOpEngineName("DNN_VM_RTS_FFTS_PLUS");
  identity_desc->SetOpKernelLibName("DNN_VM_RTS_FFTS_PLUS_OP_STORE");
  identity_desc->AppendIrInput("x", kIrInputRequired);
  identity_desc->MutableOutputDesc(0)->SetDataType(ge::DT_INT64);
  identity_desc->MutableOutputDesc(0)->SetOriginDataType(ge::DT_INT64);
  identity_desc->MutableOutputDesc(0)->SetOriginShape(GeShape({4, 4, 4, 4}));
  identity_desc->MutableOutputDesc(0)->SetShape(GeShape({4, 4, 4, 4}));

  AddPartitionedCall(root_graph, "PartitionedCall_0", ffts_plus_graph);
}

/***********************************************************************************************************************
 *
 *   Data       Data
 *      \       |
 *       \      |
 *        \     |                                  Data   Data
 *         \    |                                   \    /
 *   PartitionedCall                                 \  /
 *          |                                       Conv2D
 *          |                                         |
 *          |                                        Relu
 *      NetOutput                                     |
 *                                                    |
 *                                                 NetOutput
 *
 *
 **********************************************************************************************************************/
static void BuildFftsPlusStaticGraph(ComputeGraphPtr &root_graph, ComputeGraphPtr &ffts_plus_graph, bool is_auto) {
  uint32_t mem_offset = 0U;
  DEF_GRAPH(g1) {
    CHAIN(NODE("_arg_0", DATA)->NODE("PartitionedCall_0", PARTITIONEDCALL)->NODE("Node_Output", NETOUTPUT));
    CHAIN(NODE("_arg_1", DATA)->NODE("PartitionedCall_0"));
  };
  root_graph = ToComputeGraph(g1);
  root_graph->SetGraphUnknownFlag(true);
  SetUnknownOpKernel(root_graph, mem_offset, true);

  AttrUtils::SetStr(root_graph->FindNode("PartitionedCall_0")->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");
  auto data_0_desc = root_graph->FindNode("_arg_0")->GetOpDesc();
  AttrUtils::SetInt(data_0_desc, "index", 0);
  AttrUtils::SetInt(root_graph->FindNode("_arg_1")->GetOpDesc(), "index", 1);

  DEF_GRAPH(g2) {
    auto data_0 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 0);
    auto data_1 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 1);
    auto conv_0 = OP_CFG("CONV2D_T")
        .Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM))
        .Attr(ATTR_NAME_CUBE_VECTOR_CORE_TYPE, "AIC")
        .Attr(TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF");
    auto relu_0 = OP_CFG("RELU_T").Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM));
    CHAIN(NODE("sgt_graph/_arg_0", data_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Conv2D", conv_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Relu", relu_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Node_Output", NETOUTPUT));
    CHAIN(NODE("sgt_graph/_arg_1", data_1)->EDGE(0, 1)->NODE("sgt_graph/Conv2D", conv_0));
  };
  ffts_plus_graph = ToComputeGraph(g2);
  auto conv2d_desc = ffts_plus_graph->FindNode("sgt_graph/Conv2D")->GetOpDesc();
  auto relu_desc = ffts_plus_graph->FindNode("sgt_graph/Relu")->GetOpDesc();
  auto data0_desc = ffts_plus_graph->FindNode("sgt_graph/_arg_0")->GetOpDesc();
  auto data1_desc = ffts_plus_graph->FindNode("sgt_graph/_arg_1")->GetOpDesc();
  AttrUtils::SetInt(data0_desc, "index", 0);
  AttrUtils::SetInt(data1_desc, "index", 1);
  conv2d_desc->SetOpKernelLibName("AIcoreEngine");
  relu_desc->SetOpKernelLibName("AIcoreEngine");

  std::vector<char> test_bin(64, '\0');
  ge::OpKernelBinPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  if (is_auto) {
    uint32_t thread_dim = 2;
    uint32_t window_size = 2;
    (void)ge::AttrUtils::SetInt(conv2d_desc, kFFTSThreadDim, thread_dim);
    (void)ge::AttrUtils::SetInt(conv2d_desc, kFFTSWindowSize, window_size);
    (void)ge::AttrUtils::SetInt(relu_desc, kFFTSThreadDim, thread_dim);
    (void)ge::AttrUtils::SetInt(relu_desc, kFFTSWindowSize, window_size);
    std::vector<std::string> c_magic_vec = {"RT_DEV_BINARY_MAGIC_ELF_AICUBE", "RT_DEV_BINARY_MAGIC_ELF_AICUBE"};
    (void)ge::AttrUtils::SetListStr(conv2d_desc, ge::TVM_ATTR_NAME_THREAD_MAGIC, c_magic_vec);
    (void)ge::AttrUtils::SetListStr(relu_desc, ge::TVM_ATTR_NAME_THREAD_MAGIC, c_magic_vec);
    std::vector<ge::OpKernelBinPtr> kernel_bin_ptr_vec = {test_kernel, test_kernel};
    conv2d_desc->SetExtAttr(ge::OP_EXTATTR_NAME_THREAD_TBE_KERNEL, kernel_bin_ptr_vec);
    relu_desc->SetExtAttr(ge::OP_EXTATTR_NAME_THREAD_TBE_KERNEL, kernel_bin_ptr_vec);
    std::vector<std::string> tbe_kernel_name_vec = {"kernel", "kernel"};
    std::vector<std::string> meta_data_vec = {"magic", "magic"};
    (void)ge::AttrUtils::SetListStr(conv2d_desc, ge::ATTR_NAME_THREAD_TBE_KERNEL_NAME, tbe_kernel_name_vec);
    (void)ge::AttrUtils::SetListStr(conv2d_desc, ge::TVM_ATTR_NAME_THREAD_METADATA, meta_data_vec);
    (void)ge::AttrUtils::SetListStr(relu_desc, ge::ATTR_NAME_THREAD_TBE_KERNEL_NAME, tbe_kernel_name_vec);
    (void)ge::AttrUtils::SetListStr(relu_desc, ge::TVM_ATTR_NAME_THREAD_METADATA, meta_data_vec);
    std::vector<int64_t> conv_offset = {5, 10, 20};
    (void)ge::AttrUtils::SetListInt(conv2d_desc, kThreadAddrOffset, conv_offset);
    std::vector<int64_t> relu_offset = {10, 20};
    (void)ge::AttrUtils::SetListInt(relu_desc, kThreadAddrOffset, relu_offset);
    std::vector<uint32_t> ctx_id_c = {0, 1};
    (void)ge::AttrUtils::SetListInt(conv2d_desc, kContextIdList, ctx_id_c);
    std::vector<uint32_t> ctx_id_v = {2, 3};
    (void)ge::AttrUtils::SetListInt(relu_desc, kContextIdList, ctx_id_v);
  } else {
    string compile_info_key = "compile_info_key";
    string compile_info_json = "{\"_workspace_size_list\":[]}";
    (void)ge::AttrUtils::SetStr(conv2d_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
    (void)ge::AttrUtils::SetStr(conv2d_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
    conv2d_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
    (void)ge::AttrUtils::SetStr(conv2d_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
    uint32_t context_id_c = 0;
    (void)ge::AttrUtils::SetInt(conv2d_desc, kContextId, context_id_c);
    uint32_t context_id_v = 1;
    (void)ge::AttrUtils::SetInt(relu_desc, kContextId, context_id_v);
    (void)ge::AttrUtils::SetStr(relu_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
    (void)ge::AttrUtils::SetStr(relu_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
    relu_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
    (void)ge::AttrUtils::SetStr(relu_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AIVEC");
  }

  SetUnknownOpKernel(ffts_plus_graph, mem_offset);
  ffts_plus_graph->SetGraphUnknownFlag(false);
  auto out_desc = data0_desc->MutableOutputDesc(0);
  ASSERT_NE(out_desc, nullptr);
  out_desc->SetShape(GeShape({6, 4, 4, 4}));
  out_desc = data1_desc->MutableOutputDesc(0);
  ASSERT_NE(out_desc, nullptr);
  out_desc->SetShape(GeShape({3, 2, 4, 4}));
  out_desc = conv2d_desc->MutableOutputDesc(0);
  ASSERT_NE(out_desc, nullptr);
  out_desc->SetShape(GeShape({3, 4, 4, 4}));
  out_desc = relu_desc->MutableOutputDesc(0);
  ASSERT_NE(out_desc, nullptr);
  out_desc->SetShape(GeShape({3, 4, 4, 4}));
  AddPartitionedCall(root_graph, "PartitionedCall_0", ffts_plus_graph);
}


/***********************************************************************************************************************
 *
 *     Data
 *         |
 *         |
 *         |                                            Data
 *         |                                              \
 *   PartitionedCall                                        \
 *          |                                                Abs
 *          |                                                 |
 *          |                                                Relu
 *          |                                                 |
 *          |                                                Abs
 *          |                                                 |
 *          |                                                Relu
 *      NetOutput                                             |
 *                                                           Abs
 *                                                            |
 *                                                        NetOutput
 *
 *
 **********************************************************************************************************************/
static void BuildFftsPlusGraph5(ComputeGraphPtr &root_graph, ComputeGraphPtr &ffts_plus_graph,
                                TBEKernelStore *kernel_store = nullptr) {
  uint32_t mem_offset = 0U;
  DEF_GRAPH(g1) {
    CHAIN(NODE("_arg_0", DATA)->NODE("PartitionedCall_0", PARTITIONEDCALL)->NODE("Node_Output", NETOUTPUT));
  };
  root_graph = ToComputeGraph(g1);
  root_graph->SetGraphUnknownFlag(true);
  SetUnknownOpKernel(root_graph, mem_offset, true);

  AttrUtils::SetStr(root_graph->FindNode("PartitionedCall_0")->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH,
                    "ffts_plus");
  auto data_0_desc = root_graph->FindNode("_arg_0")->GetOpDesc();
  AttrUtils::SetInt(data_0_desc, "index", 0);

  DEF_GRAPH(g2) {
    auto data_0 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 0);
    auto abs_0 = OP_CFG(RELU).Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM));
    auto relu_0 = OP_CFG(RELU).Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM));
    auto abs_1 = OP_CFG(RELU).Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM));
    auto relu_1 = OP_CFG(RELU).Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM));
    auto abs_2 = OP_CFG(RELU).Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM));
    CHAIN(NODE("sgt_graph/_arg_0", data_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Abs0", abs_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Relu0", relu_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Abs1", abs_1)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Relu1", relu_1)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Abs2", abs_2)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Node_Output", NETOUTPUT));
    CHAIN(NODE("sgt_graph/Abs2", abs_2)->EDGE(1, 1)->NODE("sgt_graph/Node_Output", NETOUTPUT));
  };
  ffts_plus_graph = ToComputeGraph(g2);
  auto abs0_desc = ffts_plus_graph->FindNode("sgt_graph/Abs0")->GetOpDesc();
  auto relu0_desc = ffts_plus_graph->FindNode("sgt_graph/Relu0")->GetOpDesc();
  auto abs1_desc = ffts_plus_graph->FindNode("sgt_graph/Abs1")->GetOpDesc();
  auto relu1_desc = ffts_plus_graph->FindNode("sgt_graph/Relu1")->GetOpDesc();
  auto abs2_desc = ffts_plus_graph->FindNode("sgt_graph/Abs2")->GetOpDesc();
  AttrUtils::SetInt(ffts_plus_graph->FindNode("sgt_graph/_arg_0")->GetOpDesc(), "index", 0);
  abs0_desc->SetOpKernelLibName(ge::kEngineNameAiCore);
  relu0_desc->SetOpKernelLibName(ge::kEngineNameAiCore);
  abs1_desc->SetOpKernelLibName(ge::kEngineNameAiCore);
  relu1_desc->SetOpKernelLibName(ge::kEngineNameAiCore);
  abs2_desc->SetOpKernelLibName(ge::kEngineNameAiCore);
  std::vector<int32_t> unknown_axis = {0};
  ge::AttrUtils::SetListInt(abs0_desc, "unknown_axis_index", unknown_axis);

  ffts::ThreadSliceMapPtr slice_info_ptr = make_shared<ffts::ThreadSliceMap>();
  std::vector<uint32_t> input_tensor_indexes;
  std::vector<uint32_t> output_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(abs0_desc, ge::kInputTensorIndexs, input_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(abs0_desc, ge::kOutputTensorIndexs, output_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(relu0_desc, ge::kInputTensorIndexs, input_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(relu0_desc, ge::kOutputTensorIndexs, output_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(abs1_desc, ge::kInputTensorIndexs, input_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(abs1_desc, ge::kOutputTensorIndexs, output_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(relu1_desc, ge::kInputTensorIndexs, input_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(relu1_desc, ge::kOutputTensorIndexs, output_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(abs2_desc, ge::kInputTensorIndexs, input_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(abs2_desc, ge::kOutputTensorIndexs, output_tensor_indexes);

  (void)ge::AttrUtils::SetInt(abs0_desc, bg::kMaxTilingSize, 50);
  (void)ge::AttrUtils::SetInt(relu0_desc, bg::kMaxTilingSize, 50);
  (void)ge::AttrUtils::SetInt(abs1_desc, bg::kMaxTilingSize, 50);
  (void)ge::AttrUtils::SetInt(relu1_desc, bg::kMaxTilingSize, 50);
  (void)ge::AttrUtils::SetInt(abs2_desc, bg::kMaxTilingSize, 50);

  AttrUtils::SetBool(relu0_desc, "reference", true);
  auto relu0_desc_input_desc = relu0_desc->GetInputDesc(0);
  relu0_desc_input_desc.SetRefPortByIndex({0});
  relu0_desc_input_desc.SetName("input_ref_name");
  relu0_desc->UpdateInputDesc(0, relu0_desc_input_desc);
  auto relu0_desc_output_desc = relu0_desc->GetOutputDesc(static_cast<uint32_t>(0));
  relu0_desc_output_desc.SetRefPortByIndex({0});
  relu0_desc_output_desc.SetName("input_ref_name");
  relu0_desc->UpdateOutputDesc(static_cast<uint32_t>(0), relu0_desc_output_desc);
  relu0_desc->impl_->input_name_idx_["input_ref_name"] = 0;
  relu0_desc->impl_->output_name_idx_["input_ref_name"] = 0;

  string compile_info_key = "compile_info_key";
  string compile_info_json = "{\"_workspace_size_list\":[]}";
  std::vector<char> test_bin(64, '\0');
  ge::TBEKernelPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  (void)ge::AttrUtils::SetStr(abs0_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(abs0_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  abs0_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(abs0_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AIVEC");
  AttrUtils::SetBool(abs0_desc, "_kernel_list_first_name", true);
  (void)ge::AttrUtils::SetStr(relu0_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(relu0_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  relu0_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(relu0_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AIVEC");
  AttrUtils::SetBool(relu0_desc, "_kernel_list_first_name", true);
  (void)ge::AttrUtils::SetStr(abs1_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(abs1_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  abs1_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(abs1_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AIVEC");
  AttrUtils::SetBool(abs1_desc, "_kernel_list_first_name", true);
  (void)ge::AttrUtils::SetStr(relu1_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(relu1_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  relu1_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(relu1_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AIVEC");
  AttrUtils::SetBool(relu1_desc, "_kernel_list_first_name", true);
  (void)ge::AttrUtils::SetStr(abs2_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(abs2_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  abs2_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(abs2_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AIVEC");
  AttrUtils::SetBool(abs2_desc, "_kernel_list_first_name", true);

  ffts_plus_graph->SetGraphUnknownFlag(true);
  SetUnknownOpKernel(ffts_plus_graph, mem_offset);
  AddPartitionedCall(root_graph, "PartitionedCall_0", ffts_plus_graph);
}

/***********************************************************************************************************************
 *
 * Data           Data
 *   \             /
 *    \           /
 *     \         /                                       Data      Data
 *      \       /                                          \        /
 *   PartitionedCall                                        \      /
 *          |                                                 Add
 *          |                                                   |
 *          |                                                   |
 *      NetOutput                                               |
 *                                                        NetOutput
 *
 *
 **********************************************************************************************************************/
static void BuildFftsPlusSingleOpGraph(ComputeGraphPtr &root_graph, ComputeGraphPtr &ffts_plus_graph,
                                       TBEKernelStore *kernel_store = nullptr) {
  uint32_t mem_offset = 0U;
  DEF_GRAPH(g1) {
    CHAIN(NODE("_arg_0", DATA)->NODE("PartitionedCall_0", PARTITIONEDCALL)->NODE("Node_Output", NETOUTPUT));
    CHAIN(NODE("_arg_1", DATA)->NODE("PartitionedCall_0"));
  };
  root_graph = ToComputeGraph(g1);
  root_graph->SetGraphUnknownFlag(true);
  SetUnknownOpKernel(root_graph, mem_offset, true);

  AttrUtils::SetStr(root_graph->FindNode("PartitionedCall_0")->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH,
                    "ffts_plus");
  AttrUtils::SetInt(root_graph->FindNode("_arg_0")->GetOpDesc(), "index", 0);
  AttrUtils::SetInt(root_graph->FindNode("_arg_1")->GetOpDesc(), "index", 1);

  DEF_GRAPH(g2) {
    auto data_0 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 0);
    auto data_1 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 1);
    auto conv_0 = OP_CFG(CONV2D)
                      .Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM))
                      .Attr(ATTR_NAME_CUBE_VECTOR_CORE_TYPE, "AIC")
                      .Attr(TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF");
    CHAIN(NODE("sgt_graph/_arg_0", data_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Conv2D", conv_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Node_Output", NETOUTPUT));
    CHAIN(NODE("sgt_graph/_arg_1", data_1)->EDGE(0, 1)->NODE("sgt_graph/Conv2D", conv_0));
  };
  ffts_plus_graph = ToComputeGraph(g2);
  auto conv2d_desc = ffts_plus_graph->FindNode("sgt_graph/Conv2D")->GetOpDesc();
  AttrUtils::SetInt(ffts_plus_graph->FindNode("sgt_graph/_arg_0")->GetOpDesc(), "index", 0);
  AttrUtils::SetInt(ffts_plus_graph->FindNode("sgt_graph/_arg_1")->GetOpDesc(), "index", 1);
  conv2d_desc->SetOpKernelLibName(ge::kEngineNameAiCore);
  (void)ge::AttrUtils::SetBool(conv2d_desc, kUnknownShapeFromFe, true);
  std::vector<int32_t> unknown_axis = {0};
  ge::AttrUtils::SetListInt(conv2d_desc, "unknown_axis_index", unknown_axis);
  int64_t param_k = 0;
  int64_t param_b = 0;
  (void)ge::AttrUtils::SetInt(conv2d_desc, "param_k", param_k);
  (void)ge::AttrUtils::SetInt(conv2d_desc, "param_b", param_b);

  std::vector<uint32_t> input_tensor_indexes;
  std::vector<uint32_t> output_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(conv2d_desc, ge::kInputTensorIndexs, input_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(conv2d_desc, ge::kOutputTensorIndexs, output_tensor_indexes);
  (void)ge::AttrUtils::SetInt(conv2d_desc, bg::kMaxTilingSize, 50);

  string compile_info_key = "compile_info_key";
  string compile_info_json = "{\"_workspace_size_list\":[]}";
  std::vector<char> test_bin(64, '\0');
  ge::TBEKernelPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  (void)ge::AttrUtils::SetStr(conv2d_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(conv2d_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  conv2d_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(conv2d_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
  conv2d_desc->SetExtAttr(EXT_ATTR_ATOMIC_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(conv2d_desc, ge::ATOMIC_ATTR_TVM_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AIVEC");
  AttrUtils::SetBool(conv2d_desc, "_kernel_list_first_name", true);

  ffts_plus_graph->SetGraphUnknownFlag(true);
  SetUnknownOpKernel(ffts_plus_graph, mem_offset);
  AddPartitionedCall(root_graph, "PartitionedCall_0", ffts_plus_graph);
}

TEST_F(FFTSGraphLoweringUT, ffts_plus_lowering_success) {
  ASSERT_EQ(SgtPluginManager::GetInstance().Initialize(), ge::SUCCESS);
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_plus_graph;
  TBEKernelStore tbe_kernel_store;
  BuildFftsPlusGraph(root_graph, ffts_plus_graph, &tbe_kernel_store);
  // Build FftsTaskDef.
  std::shared_ptr<domi::ModelTaskDef> model_task_def = MakeShared<domi::ModelTaskDef>();
  auto &task_def = *model_task_def->add_task();
  InitFftsplusTaskDef(ffts_plus_graph, task_def);
  auto &ffts_plus_task_def = *task_def.mutable_ffts_plus_task();
  auto &aic_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  std::vector<uint32_t> ctx_id_vec;
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic_ctx_def, "sgt_graph/Conv2D");
  auto node = ffts_plus_graph->FindNode("sgt_graph/Conv2D");
  ctx_id_vec.push_back(ffts_plus_task_def.ffts_plus_ctx_size() - 1);
  (void)ge::AttrUtils::SetListInt(node->GetOpDesc(), kContextIdList, ctx_id_vec);
  ctx_id_vec.clear();
  auto &aic1_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic1_ctx_def, "sgt_graph/Add");
  node = ffts_plus_graph->FindNode("sgt_graph/Add");
  ctx_id_vec.push_back(ffts_plus_task_def.ffts_plus_ctx_size() - 1);
  (void)ge::AttrUtils::SetListInt(node->GetOpDesc(), kContextIdList, ctx_id_vec);
  ctx_id_vec.clear();
  std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 100}, {0, 100}, {4, 4}};
  for (auto &output_tensor : node->GetOpDesc()->GetAllOutputsDescPtr()) {
    output_tensor->SetShapeRange(shape_range);
  }

  auto &aic2_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic2_ctx_def, "sgt_graph/ReduceMean");
  aic2_ctx_def.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_MIX_AIC));
  node = ffts_plus_graph->FindNode("sgt_graph/ReduceMean");
  uint32_t need_mode = 1U;
  (void)ge::AttrUtils::SetInt(node->GetOpDesc(), kNeedModeAddr, need_mode);
  ctx_id_vec.push_back(ffts_plus_task_def.ffts_plus_ctx_size() - 1);
  (void)ge::AttrUtils::SetListInt(node->GetOpDesc(), kContextIdList, ctx_id_vec);
  ctx_id_vec.clear();
  auto &aic3_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic3_ctx_def, "sgt_graph/Relu");
  node = ffts_plus_graph->FindNode("sgt_graph/Relu");
  ctx_id_vec.push_back(ffts_plus_task_def.ffts_plus_ctx_size() - 1);
  (void)ge::AttrUtils::SetListInt(node->GetOpDesc(), kContextIdList, ctx_id_vec);
  ctx_id_vec.clear();

  node = ffts_plus_graph->FindNode("sgt_graph/identity");
  EXPECT_NE(node, nullptr);
  for (size_t i = 0Ul; i < 4; ++i) {
  auto &sdma_ctx = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitSdmaDef(ffts_plus_graph, sdma_ctx, "sgt_graph/identity");
  ctx_id_vec.push_back(sdma_ctx.context_id());
  }
  (void)ge::AttrUtils::SetListInt(node->GetOpDesc(), kContextIdList, ctx_id_vec);

  const auto node2 = ffts_plus_graph->FindNode("sgt_graph/Conv2D");
  EXPECT_NE(node2, nullptr);
  (void)ge::AttrUtils::SetListInt(node2->GetOpDesc(), "_context_id_list", ctx_id_vec);

  auto &label_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  label_def.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_LABEL));
  std::vector<int32_t> all_ctx_id_vec = {7};
  (void)ge::AttrUtils::SetListInt(ffts_plus_graph, "_all_ctx_id_list", all_ctx_id_vec);
  domi::FftsPlusSqeDef* ffts_plus_sqe = ffts_plus_task_def.mutable_ffts_plus_sqe();
  ffts_plus_sqe->set_ready_context_num(8);
  ffts_plus_sqe->set_total_context_num(8);
  auto part_node = root_graph->FindNode("PartitionedCall_0");
  (void)ge::AttrUtils::SetStr(part_node->GetOpDesc(), ge::kAttrLowingFunc, ge::kFFTSGraphLowerFunc);

  ASSERT_NE(root_graph, nullptr);
  root_graph->TopologicalSorting();
  auto root_model = GeModelBuilder(root_graph).BuildGeRootModel();
  LoweringGlobalData global_data = GlobalDataFaker(root_model).Build();
  global_data.SetSpaceRegistry(SpaceRegistryFaker().Build());
  global_data.AddCompiledResult(part_node, {{task_def}});

  (void)bg::ValueHolder::PopGraphFrame();
  ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
  model_desc_holder.SetSpaceRegistry(SpaceRegistryFaker().Build());
  auto exe_graph = GraphConverter()
      .SetModelDescHolder(&model_desc_holder)
      .ConvertComputeGraphToExecuteGraph(root_graph, global_data);
  ASSERT_NE(exe_graph, nullptr);
}

TEST_F(FFTSGraphLoweringUT, ffts_plus_static_lowering_success) {
  ASSERT_EQ(SgtPluginManager::GetInstance().Initialize(), ge::SUCCESS);
  gert::GlobalDumper::GetInstance()->SetEnableFlags(
      gert::BuiltInSubscriberUtil::BuildEnableFlags<gert::DumpType>({gert::DumpType::kExceptionDump}));
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_plus_graph;
  BuildFftsPlusStaticGraph(root_graph, ffts_plus_graph, false);
  // Build FftsTaskDef.
  std::shared_ptr<domi::ModelTaskDef> model_task_def = MakeShared<domi::ModelTaskDef>();
  auto &task_def = *model_task_def->add_task();
  InitFftsplusTaskDef(ffts_plus_graph, task_def);
  auto &ffts_plus_task_def = *task_def.mutable_ffts_plus_task();
  auto &aic_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic_ctx_def, "sgt_graph/Conv2D");
  auto &aic2_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic2_ctx_def, "sgt_graph/Relu");
  auto part_node = root_graph->FindNode("PartitionedCall_0");
  (void)ge::AttrUtils::SetStr(part_node->GetOpDesc(), ge::kAttrLowingFunc, ge::kFFTSStaticGraphLowerFunc);

  ASSERT_NE(root_graph, nullptr);
  root_graph->TopologicalSorting();
  auto root_model = GeModelBuilder(root_graph).BuildGeRootModel();
  LoweringGlobalData global_data = GlobalDataFaker(root_model).Build();

  (void)bg::ValueHolder::PopGraphFrame();
  global_data.AddCompiledResult(part_node, {{task_def}});
  global_data.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
  ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
  model_desc_holder.SetSpaceRegistry(SpaceRegistryFaker().Build());
  auto exe_graph = GraphConverter()
      .SetModelDescHolder(&model_desc_holder)
      .ConvertComputeGraphToExecuteGraph(root_graph, global_data);
  ASSERT_NE(exe_graph, nullptr);
  gert::GlobalDumper::GetInstance()->SetEnableFlags(0UL);
}

TEST_F(FFTSGraphLoweringUT, ffts_plus_auto_static_lowering_success) {
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_plus_graph;
  gert::GlobalDumper::GetInstance()->SetEnableFlags(
      gert::BuiltInSubscriberUtil::BuildEnableFlags<gert::DumpType>({gert::DumpType::kExceptionDump}));
  BuildFftsPlusStaticGraph(root_graph, ffts_plus_graph, true);
  // Build FftsTaskDef.
  std::shared_ptr<domi::ModelTaskDef> model_task_def = MakeShared<domi::ModelTaskDef>();
  auto &task_def = *model_task_def->add_task();
  InitFftsplusTaskDef(ffts_plus_graph, task_def);
  auto &ffts_plus_task_def = *task_def.mutable_ffts_plus_task();
  domi::FftsPlusSqeDef* ffts_plus_sqe = ffts_plus_task_def.mutable_ffts_plus_sqe();
  ffts_plus_sqe->set_ready_context_num(1);
  ffts_plus_sqe->set_total_context_num(4);
  auto &aic_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic_ctx_def, "sgt_graph/Conv2D");
  auto &aic_ctx_def1 = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic_ctx_def1, "sgt_graph/Conv2D");
  auto &aiv_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aiv_ctx_def, "sgt_graph/Relu");
  auto &aiv_ctx_def1 = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aiv_ctx_def1, "sgt_graph/Relu");
  auto part_node = root_graph->FindNode("PartitionedCall_0");
  (void)ge::AttrUtils::SetStr(part_node->GetOpDesc(), ge::kAttrLowingFunc, ge::kFFTSStaticGraphLowerFunc);

  ASSERT_NE(root_graph, nullptr);
  root_graph->TopologicalSorting();
  auto root_model = GeModelBuilder(root_graph).BuildGeRootModel();
  LoweringGlobalData global_data = GlobalDataFaker(root_model).Build();

  (void)bg::ValueHolder::PopGraphFrame();
  global_data.AddCompiledResult(part_node, {{task_def}});
  global_data.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
  ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
  model_desc_holder.SetSpaceRegistry(SpaceRegistryFaker().Build());
  auto exe_graph = GraphConverter()
      .SetModelDescHolder(&model_desc_holder)
      .ConvertComputeGraphToExecuteGraph(root_graph, global_data);
  ASSERT_NE(exe_graph, nullptr);
  gert::GlobalDumper::GetInstance()->SetEnableFlags(0UL);
}

extern ge::graphStatus InitStaticFFTSInputs(const ge::ComputeGraphPtr &sub_graph, FFTSLowerInput &inputs,
                                            const LowerInput &lower_input, const bg::ValueHolderPtr task_info);
TEST_F(FFTSGraphLoweringUT, init_static_input_test) {
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_plus_graph;
  FFTSLowerInput inputs;
  LowerInput lower_input;
  bg::ValueHolderPtr task_info = nullptr;
  BuildFftsPlusStaticGraph(root_graph, ffts_plus_graph, true);
  for (const auto &sub_node : ffts_plus_graph->GetDirectNode()) {
    uint32_t window_size = 0;
    (void)ge::AttrUtils::SetInt(sub_node->GetOpDesc(), kFFTSWindowSize, window_size);
    break;
  }
  auto ret = InitStaticFFTSInputs(ffts_plus_graph, inputs, lower_input, task_info);
  ASSERT_EQ(ret, ge::GRAPH_FAILED);
}

TEST_F(FFTSGraphLoweringUT, memory_reuse_rt2_base) {
  ASSERT_EQ(SgtPluginManager::GetInstance().Initialize(), ge::SUCCESS);
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_plus_graph;
  TBEKernelStore tbe_kernel_store;
  BuildFftsPlusGraph5(root_graph, ffts_plus_graph, &tbe_kernel_store);
  // Build FftsTaskDef.
  std::shared_ptr<domi::ModelTaskDef> model_task_def = MakeShared<domi::ModelTaskDef>();
  auto &task_def = *model_task_def->add_task();
  InitFftsplusTaskDef(ffts_plus_graph, task_def);
  auto &ffts_plus_task_def = *task_def.mutable_ffts_plus_task();
  auto &aic_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic_ctx_def, "sgt_graph/Abs0");
  auto &aic1_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic1_ctx_def, "sgt_graph/Relu0");
  auto &aic2_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic2_ctx_def, "sgt_graph/Abs1");
  auto &aic3_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic3_ctx_def, "sgt_graph/Relu1");
  auto &aic4_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic4_ctx_def, "sgt_graph/Abs2");
  auto &label_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  label_def.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_LABEL));
  std::vector<int32_t> ctx_id_vec = {5};
  (void)ge::AttrUtils::SetListInt(ffts_plus_graph, "_all_ctx_id_list", ctx_id_vec);
  auto part_node = root_graph->FindNode("PartitionedCall_0");
  (void)ge::AttrUtils::SetStr(part_node->GetOpDesc(), ge::kAttrLowingFunc, ge::kFFTSGraphLowerFunc);

  ASSERT_NE(root_graph, nullptr);
  root_graph->TopologicalSorting();
  auto root_model = GeModelBuilder(root_graph).BuildGeRootModel();
  LoweringGlobalData global_data = GlobalDataFaker(root_model).Build();

  global_data.SetSpaceRegistry(SpaceRegistryFaker().Build());
  global_data.AddCompiledResult(part_node, {{task_def}});
  TestFFTSLowering(root_graph, global_data);

}

TEST_F(FFTSGraphLoweringUT, ffts_plus_lowering_single_success) {
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_plus_graph;
  TBEKernelStore tbe_kernel_store;
  BuildFftsPlusSingleOpGraph(root_graph, ffts_plus_graph, &tbe_kernel_store);
  // Build FftsTaskDef.
  std::shared_ptr<domi::ModelTaskDef> model_task_def = MakeShared<domi::ModelTaskDef>();
  auto &task_def = *model_task_def->add_task();
  InitFftsplusTaskDef(ffts_plus_graph, task_def);
  auto &ffts_plus_task_def = *task_def.mutable_ffts_plus_task();
  auto &label_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  label_def.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_LABEL));
  std::vector<int32_t> ctx_id_vec = {0};
  (void)ge::AttrUtils::SetListInt(ffts_plus_graph, "_all_ctx_id_list", ctx_id_vec);

  auto &aic_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic_ctx_def, "sgt_graph/Conv2D");
  auto conv_node = ffts_plus_graph->FindNode("sgt_graph/Conv2D");

  auto &ctx_def_5 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_5.set_context_id(5);
  ctx_def_5.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AICPU));
  ctx_def_5.set_op_index(conv_node->GetOpDesc()->GetId());
  auto aicpu_ctx_def = ctx_def_5.mutable_aicpu_ctx();
  aicpu_ctx_def->set_atm(1);
  aicpu_ctx_def->add_successor_list(1);
  aicpu_ctx_def->set_thread_dim(0);

  auto part_node = root_graph->FindNode("PartitionedCall_0");
  (void)ge::AttrUtils::SetStr(part_node->GetOpDesc(), ge::kAttrLowingFunc, ge::kFFTSGraphLowerFunc);


  std::vector<std::vector<int64_t>> pre_id_vv = {{6,8}, {7, 9}};
  std::vector<std::vector<int64_t>> wri_id_vv = {{10,12}, {11, 13}};
  (void)ge::AttrUtils::SetListListInt(conv_node->GetOpDesc(), "_data_prefetch_ctx_id_list", pre_id_vv);
  (void)ge::AttrUtils::SetListListInt(conv_node->GetOpDesc(), "_write_back_ctx_id_list", wri_id_vv);

  std::vector<int64_t> clean_output_indexes = {0};
  (void)ge::AttrUtils::SetListInt(conv_node->GetOpDesc(), ge::ATOMIC_ATTR_OUTPUT_INDEX, clean_output_indexes);
  std::vector<uint32_t> atomic_ctx_id_vec = {14, 15};
  (void)ge::AttrUtils::SetListInt(conv_node->GetOpDesc(), kAtomicCtxIdList, atomic_ctx_id_vec);
  int64_t atom_max_size = 32;
  (void)ge::AttrUtils::SetInt(conv_node->GetOpDesc(), bg::kMaxAtomicCleanTilingSize, atom_max_size);
  std::string op_compile_info_json = "{\"_workspace_size_list\":[]}";
  ge::AttrUtils::SetStr(conv_node->GetOpDesc(), optiling::ATOMIC_COMPILE_INFO_JSON, op_compile_info_json);
  ASSERT_NE(root_graph, nullptr);
  root_graph->TopologicalSorting();
  auto root_model = GeModelBuilder(root_graph).BuildGeRootModel();
  LoweringGlobalData global_data = GlobalDataFaker(root_model).Build();
  global_data.SetSpaceRegistry(SpaceRegistryFaker().Build());
  global_data.AddCompiledResult(part_node, {{task_def}});
  setenv("HOST_CACHE_CAPACITY", "19", 1);
  TestFFTSSingleLowering(root_graph, global_data, true);
  unsetenv("HOST_CACHE_CAPACITY");
}

extern ge::graphStatus LoadSgtKernelBinToOpDesc(const ge::NodePtr &node, const ge::ComputeGraphPtr &graph,
                                                 const ge::GeModelPtr &ge_model, const rtModelTaskType_t task_type);
TEST_F(FFTSGraphLoweringUT, load_ffts_bin_success) {
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_plus_graph;
  TBEKernelStore tbe_kernel_store;
  BuildFftsPlusSingleOpGraph(root_graph, ffts_plus_graph, &tbe_kernel_store);
  ge::GeModelPtr ge_model = std::make_shared<ge::GeModel>();
  auto part_node = root_graph->FindNode("PartitionedCall_0");
  auto ret = LoadSgtKernelBinToOpDesc(part_node, root_graph, ge_model, RT_MODEL_TASK_FFTS_PLUS_TASK);
  ASSERT_EQ(ret, ge::GRAPH_SUCCESS);
}

TEST_F(FFTSGraphLoweringUT, ffts_plus_lowering_single_fail) {
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_plus_graph;
  TBEKernelStore tbe_kernel_store;
  BuildFftsPlusSingleOpGraph(root_graph, ffts_plus_graph, &tbe_kernel_store);
  // Build FftsTaskDef.
  std::shared_ptr<domi::ModelTaskDef> model_task_def = MakeShared<domi::ModelTaskDef>();
  auto &task_def = *model_task_def->add_task();
  InitFftsplusTaskDef(ffts_plus_graph, task_def);
  auto &ffts_plus_task_def = *task_def.mutable_ffts_plus_task();
  auto &aic_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic_ctx_def, "sgt_graph/Conv2D");
  auto part_node = root_graph->FindNode("PartitionedCall_0");
  (void)ge::AttrUtils::SetStr(part_node->GetOpDesc(), ge::kAttrLowingFunc, ge::kFFTSGraphLowerFunc);

  auto conv_node = ffts_plus_graph->FindNode("sgt_graph/Conv2D");
  conv_node->GetOpDesc()->SetOpKernelLibName(ge::kEngineNameDvpp);
  ASSERT_NE(root_graph, nullptr);
  root_graph->TopologicalSorting();
  auto root_model = GeModelBuilder(root_graph).BuildGeRootModel();
  LoweringGlobalData global_data = GlobalDataFaker(root_model).Build();
  global_data.AddCompiledResult(part_node, {{task_def}});
  global_data.SetSpaceRegistry(SpaceRegistryFaker().Build());
  TestFFTSSingleLowering(root_graph, global_data, false);
}

TEST_F(FFTSGraphLoweringUT, ffts_plus_lowering_single_failed) {
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_plus_graph;
  TBEKernelStore tbe_kernel_store;
  BuildFftsPlusSingleOpGraph(root_graph, ffts_plus_graph, &tbe_kernel_store);
  // Build FftsTaskDef.
  std::shared_ptr<domi::ModelTaskDef> model_task_def = MakeShared<domi::ModelTaskDef>();
  auto &task_def = *model_task_def->add_task();
  InitFftsplusTaskDef(ffts_plus_graph, task_def);
  auto &ffts_plus_task_def = *task_def.mutable_ffts_plus_task();
  auto &aic_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic_ctx_def, "sgt_graph/Conv2D");
  auto part_node = root_graph->FindNode("PartitionedCall_0");
  (void)ge::AttrUtils::SetStr(part_node->GetOpDesc(), ge::kAttrLowingFunc, ge::kFFTSGraphLowerFunc);
  ASSERT_NE(root_graph, nullptr);
  root_graph->TopologicalSorting();
  auto root_model = GeModelBuilder(root_graph).BuildGeRootModel();
  LoweringGlobalData global_data = GlobalDataFaker(root_model).Build();
  global_data.AddCompiledResult(part_node, {{task_def}});
  global_data.SetSpaceRegistry(SpaceRegistryFaker().Build());

  auto conv2d_desc = ffts_plus_graph->FindNode("sgt_graph/Conv2D")->GetOpDesc();
  conv2d_desc->SetOpKernelLibName(ge::kEngineNameDvpp);
  TestFFTSSingleLoweringFail(root_graph, global_data);

  (void)ge::AttrUtils::SetStr(conv2d_desc, ge::kAttrLowingFunc, kFFTSAiCoreLowerFuncTest);
  TestFFTSSingleLoweringFail(root_graph, global_data);
}

TEST_F(FFTSGraphLoweringUT, ffts_plus_proto_trans_test) {
  ComputeGraphPtr ffts_plus_graph = nullptr;
  ComputeGraphPtr root_graph = nullptr;
  TBEKernelStore tbe_kernel_store;
  BuildFftsPlusSingleOpGraph(root_graph, ffts_plus_graph, &tbe_kernel_store);
  // Build FftsTaskDef.
  std::shared_ptr<domi::ModelTaskDef> model_task_def= MakeShared<domi::ModelTaskDef>();
  auto &task_def = *model_task_def->add_task();
  auto &ffts_plus_task_def = *task_def.mutable_ffts_plus_task();

  auto part_node = root_graph->FindNode("PartitionedCall_0");
  auto part_desc = part_node->GetOpDesc();

  auto &ctx_def_0 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_0.set_context_id(0);
  ctx_def_0.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AICORE));
  auto aic_ctx_def = ctx_def_0.mutable_aic_aiv_ctx();
  aic_ctx_def->set_atm(0);
  aic_ctx_def->set_thread_dim(0);
  aic_ctx_def->add_successor_list(1);

  auto &ctx_def_1 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_1.set_context_id(1);
  ctx_def_1.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_PERSISTENT_CACHE));
  auto cache_ctx_def = ctx_def_1.mutable_cache_persist_ctx();
  cache_ctx_def->add_successor_list(2);

  auto &ctx_def_2 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_2.set_context_id(2);
  ctx_def_2.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_NOTIFY_WAIT));
  auto notify_ctx_def = ctx_def_2.mutable_notify_ctx();
  notify_ctx_def->set_atm(1);
  notify_ctx_def->add_successor_list(2);

  auto &ctx_def_3 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_3.set_context_id(3);
  ctx_def_3.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_SDMA));
  auto sdma_ctx_def = ctx_def_3.mutable_sdma_ctx();
  sdma_ctx_def->set_atm(1);
  sdma_ctx_def->add_successor_list(2);

  auto &ctx_def_4 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_4.set_context_id(4);
  ctx_def_4.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_WRITE_VALUE));
  auto write_ctx_def = ctx_def_4.mutable_write_value_ctx();
  write_ctx_def->set_atm(1);
  write_ctx_def->add_successor_list(2);

  auto &ctx_def_5 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_5.set_context_id(5);
  ctx_def_5.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AICPU));
  auto aicpu_ctx_def = ctx_def_5.mutable_aicpu_ctx();
  aicpu_ctx_def->set_atm(1);
  aicpu_ctx_def->set_thread_dim(0);
  aicpu_ctx_def->add_successor_list(2);

  auto &ctx_def_6 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_6.set_context_id(6);
  ctx_def_6.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_FLUSH_DATA));
  auto data_ctx_def = ctx_def_6.mutable_data_ctx();
  data_ctx_def->set_atm(1);
  data_ctx_def->add_successor_list(2);

  auto &ctx_def_7 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_7.set_context_id(7);
  ctx_def_7.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AT_START));
  (void)ctx_def_7.mutable_at_start_ctx();

  auto &ctx_def_8 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_8.set_context_id(8);
  ctx_def_8.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AT_END));
  (void)ctx_def_8.mutable_at_end_ctx();

  auto &ctx_def_9 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_9.set_context_id(9);
  ctx_def_9.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_LABEL));
  (void)ctx_def_9.mutable_label_ctx();

  auto &ctx_def_10 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_10.set_context_id(10);
  ctx_def_10.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_CASE_SWITCH));
  (void)ctx_def_10.mutable_case_switch_ctx();

  auto &ctx_def_11 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_11.set_context_id(11);
  ctx_def_11.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_MIX_AIC));
  auto mix_ctx_def = ctx_def_11.mutable_mix_aic_aiv_ctx();
  mix_ctx_def->set_atm(1);
  mix_ctx_def->set_thread_dim(0);
  mix_ctx_def->add_successor_list(2);

  auto &ctx_def_12 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_12.set_context_id(12);
  ctx_def_12.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_COND_SWITCH));

  auto conv_node = ffts_plus_graph->FindNode("sgt_graph/Conv2D");
  auto conv_desc = conv_node->GetOpDesc();
  const auto find_node_handle = [&conv_desc](const uint32_t op_index) -> ge::OpDescPtr {
    return conv_desc;
  };
  std::vector<uintptr_t> io_addrs;
  std::vector<size_t> mode_addr_idx;
  const ge::RuntimeParam runtime_param;
  std::vector<void *> ext_args;
  FftsPlusProtoTransfer ffts_proto_transfer(0U, io_addrs, runtime_param, ext_args, mode_addr_idx);
  ffts_proto_transfer.SetFindNodeHandle(find_node_handle);
  size_t total_size = 0;
  g_qos_manager_stub_mock = "rtGetQosEnableStatus";
  auto trans_task_info = ffts_proto_transfer.Transfer(part_desc, ffts_plus_task_def, total_size);
  ASSERT_NE(trans_task_info, nullptr);
  aic_ctx_def->set_atm(0);
  aic_ctx_def->set_thread_dim(2);
  aic_ctx_def->add_kernel_name("kernel1");
  notify_ctx_def->set_atm(0);
  sdma_ctx_def->set_atm(0);
  write_ctx_def->set_atm(0);
  aicpu_ctx_def->set_atm(0);
  data_ctx_def->set_atm(0);
  mix_ctx_def->set_atm(0);
  mix_ctx_def->set_thread_dim(2);
  auto trans_task_info1 = ffts_proto_transfer.Transfer(part_desc, ffts_plus_task_def, total_size);
  ASSERT_NE(trans_task_info1, nullptr);

  aic_ctx_def->set_atm(1);
  aic_ctx_def->add_kernel_name("kernel2");
  mix_ctx_def->set_atm(1);
  mix_ctx_def->add_kernel_name("kernel1");
  mix_ctx_def->add_kernel_name("kernel2");
  mix_ctx_def->add_kernel_name("kernel3");
  mix_ctx_def->add_kernel_name("kernel4");
  auto trans_task_info2 = ffts_proto_transfer.Transfer(part_desc, ffts_plus_task_def, total_size);
  g_qos_manager_stub_mock = "";
  ASSERT_NE(trans_task_info2, nullptr);
}

TEST_F(FFTSGraphLoweringUT, ffts_plus_proto_trans_set_qos_test) {
  ComputeGraphPtr ffts_plus_graph = nullptr;
  ComputeGraphPtr root_graph = nullptr;
  TBEKernelStore tbe_kernel_store;
  BuildFftsPlusSingleOpGraph(root_graph, ffts_plus_graph, &tbe_kernel_store);

  auto conv_node = ffts_plus_graph->FindNode("sgt_graph/Conv2D");
  auto conv_desc = conv_node->GetOpDesc();
  const auto find_node_handle = [&conv_desc](const uint32_t op_index) -> ge::OpDescPtr {
    return conv_desc;
  };
  std::vector<uintptr_t> io_addrs;
  std::vector<size_t> mode_addr_idx;
  const ge::RuntimeParam runtime_param;
  std::vector<void *> ext_args;
  FftsPlusProtoTransfer ffts_proto_transfer(0U, io_addrs, runtime_param, ext_args, mode_addr_idx);
  ffts_proto_transfer.SetFindNodeHandle(find_node_handle);

  // Build FftsTaskDef. aic aiv
  std::shared_ptr<domi::ModelTaskDef> model_task_def= MakeShared<domi::ModelTaskDef>();
  auto &task_def = *model_task_def->add_task();
  auto &ffts_plus_task_def = *task_def.mutable_ffts_plus_task();
  auto &ctx_def_0 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_0.set_context_id(0);
  ctx_def_0.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AICORE));
  auto aic_ctx_def = ctx_def_0.mutable_aic_aiv_ctx();
  aic_ctx_def->set_atm(0);
  aic_ctx_def->set_thread_dim(0);
  aic_ctx_def->add_successor_list(1);
  size_t total_size = 0;
  g_qos_manager_stub_mock = "rtGetQosEnableStatus";
  ge::AttrUtils::SetInt(conv_desc, ge::ATTR_NAME_PARALLEL_GROUP_ID, 0xFFFF01FF);
  auto part_node = root_graph->FindNode("PartitionedCall_0");
  auto part_opdesc = part_node->GetOpDesc();
  auto trans_task_info = ffts_proto_transfer.Transfer(part_opdesc, ffts_plus_task_def, total_size);
  ASSERT_EQ(trans_task_info, nullptr);

  // Build FftsTaskDef. mix aic aiv
  std::shared_ptr<domi::ModelTaskDef> model_task_def1 = MakeShared<domi::ModelTaskDef>();
  auto &task_def1 = *model_task_def1->add_task();
  auto &ffts_plus_task_def1 = *task_def1.mutable_ffts_plus_task();
  auto &ctx_def_1 = *ffts_plus_task_def1.add_ffts_plus_ctx();
  ctx_def_1.set_context_id(0);
  ctx_def_1.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_MIX_AIC));
  auto mix_ctx_def = ctx_def_1.mutable_mix_aic_aiv_ctx();
  mix_ctx_def->set_atm(0);
  mix_ctx_def->set_thread_dim(0);
  size_t total_size1 = 0;
  auto trans_task_info1 = ffts_proto_transfer.Transfer(part_opdesc, ffts_plus_task_def1, total_size1);
  ASSERT_EQ(trans_task_info1, nullptr);

  // Build FftsTaskDef. SDMA
  std::shared_ptr<domi::ModelTaskDef> model_task_def2 = MakeShared<domi::ModelTaskDef>();
  auto &task_def2 = *model_task_def2->add_task();
  auto &ffts_plus_task_def2 = *task_def2.mutable_ffts_plus_task();
  auto &ctx_def_2 = *ffts_plus_task_def2.add_ffts_plus_ctx();
  ctx_def_2.set_context_id(0);
  ctx_def_2.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_SDMA));
  auto sdma_ctx_def = ctx_def_2.mutable_sdma_ctx();
  sdma_ctx_def->set_atm(0);
  sdma_ctx_def->set_thread_dim(0);
  size_t total_size2 = 0;
  auto trans_task_info2 = ffts_proto_transfer.Transfer(part_opdesc, ffts_plus_task_def2, total_size2);
  ASSERT_EQ(trans_task_info2, nullptr);

  // Build FftsTaskDef. data
  std::shared_ptr<domi::ModelTaskDef> model_task_def3 = MakeShared<domi::ModelTaskDef>();
  auto &task_def3 = *model_task_def3->add_task();
  auto &ffts_plus_task_def3 = *task_def3.mutable_ffts_plus_task();
  auto &ctx_def_3 = *ffts_plus_task_def3.add_ffts_plus_ctx();
  ctx_def_3.set_context_id(0);
  ctx_def_3.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_FLUSH_DATA));
  auto data_ctx_def = ctx_def_3.mutable_data_ctx();
  data_ctx_def->set_atm(0);
  data_ctx_def->set_thread_dim(0);
  size_t total_size3 = 0;
  ge::AttrUtils::SetInt(part_opdesc, ge::ATTR_NAME_PARALLEL_GROUP_ID, 1);
  auto trans_task_info3 = ffts_proto_transfer.Transfer(part_opdesc, ffts_plus_task_def3, total_size3);
  g_qos_manager_stub_mock = "";
  ASSERT_NE(trans_task_info3, nullptr);
}

TEST_F(FFTSGraphLoweringUT, ffts_plus_proto_trans_get_qos_failed_test) {
  ComputeGraphPtr ffts_plus_graph = nullptr;
  ComputeGraphPtr root_graph = nullptr;
  TBEKernelStore tbe_kernel_store;
  BuildFftsPlusSingleOpGraph(root_graph, ffts_plus_graph, &tbe_kernel_store);

  auto conv_node = ffts_plus_graph->FindNode("sgt_graph/Conv2D");
  auto conv_desc = conv_node->GetOpDesc();
  const auto find_node_handle = [&conv_desc](const uint32_t op_index) -> ge::OpDescPtr {
    return conv_desc;
  };
  std::vector<uintptr_t> io_addrs;
  std::vector<size_t> mode_addr_idx;
  const ge::RuntimeParam runtime_param;
  std::vector<void *> ext_args;
  FftsPlusProtoTransfer ffts_proto_transfer(0U, io_addrs, runtime_param, ext_args, mode_addr_idx);
  ffts_proto_transfer.SetFindNodeHandle(find_node_handle);

  // Build FftsTaskDef. aic aiv
  std::shared_ptr<domi::ModelTaskDef> model_task_def= MakeShared<domi::ModelTaskDef>();
  auto &task_def = *model_task_def->add_task();
  auto &ffts_plus_task_def = *task_def.mutable_ffts_plus_task();
  auto &ctx_def_0 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_0.set_context_id(0);
  ctx_def_0.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AICORE));
  auto aic_ctx_def = ctx_def_0.mutable_aic_aiv_ctx();
  aic_ctx_def->set_atm(0);
  aic_ctx_def->set_thread_dim(0);
  aic_ctx_def->add_successor_list(1);
  size_t total_size = 0;
  g_qos_manager_stub_mock = "rtGetQosEnableStatus";
  g_qos_manager_ret = "ERROR";
  auto part_node = root_graph->FindNode("PartitionedCall_0");
  auto part_opdesc = part_node->GetOpDesc();
  auto trans_task_info = ffts_proto_transfer.Transfer(part_opdesc, ffts_plus_task_def, total_size);
  ASSERT_EQ(trans_task_info, nullptr);

  // Build FftsTaskDef. mix aic aiv
  std::shared_ptr<domi::ModelTaskDef> model_task_def1 = MakeShared<domi::ModelTaskDef>();
  auto &task_def1 = *model_task_def1->add_task();
  auto &ffts_plus_task_def1 = *task_def1.mutable_ffts_plus_task();
  auto &ctx_def_1 = *ffts_plus_task_def1.add_ffts_plus_ctx();
  ctx_def_1.set_context_id(0);
  ctx_def_1.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_MIX_AIC));
  auto mix_ctx_def = ctx_def_1.mutable_mix_aic_aiv_ctx();
  mix_ctx_def->set_atm(0);
  mix_ctx_def->set_thread_dim(0);
  size_t total_size1 = 0;
  auto trans_task_info1 = ffts_proto_transfer.Transfer(part_opdesc, ffts_plus_task_def1, total_size1);
  ASSERT_EQ(trans_task_info1, nullptr);

  // Build FftsTaskDef. SDMA
  std::shared_ptr<domi::ModelTaskDef> model_task_def2 = MakeShared<domi::ModelTaskDef>();
  auto &task_def2 = *model_task_def2->add_task();
  auto &ffts_plus_task_def2 = *task_def2.mutable_ffts_plus_task();
  auto &ctx_def_2 = *ffts_plus_task_def2.add_ffts_plus_ctx();
  ctx_def_2.set_context_id(0);
  ctx_def_2.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_SDMA));
  auto sdma_ctx_def = ctx_def_2.mutable_sdma_ctx();
  sdma_ctx_def->set_atm(0);
  sdma_ctx_def->set_thread_dim(0);
  size_t total_size2 = 0;
  auto trans_task_info2 = ffts_proto_transfer.Transfer(part_opdesc, ffts_plus_task_def2, total_size2);
  ASSERT_EQ(trans_task_info2, nullptr);

  // Build FftsTaskDef. data
  std::shared_ptr<domi::ModelTaskDef> model_task_def3 = MakeShared<domi::ModelTaskDef>();
  auto &task_def3 = *model_task_def3->add_task();
  auto &ffts_plus_task_def3 = *task_def3.mutable_ffts_plus_task();
  auto &ctx_def_3 = *ffts_plus_task_def3.add_ffts_plus_ctx();
  ctx_def_3.set_context_id(0);
  ctx_def_3.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_FLUSH_DATA));
  auto data_ctx_def = ctx_def_3.mutable_data_ctx();
  data_ctx_def->set_atm(0);
  data_ctx_def->set_thread_dim(0);
  size_t total_size3 = 0;
  ge::AttrUtils::SetInt(part_opdesc, ge::ATTR_NAME_PARALLEL_GROUP_ID, 1);
  auto trans_task_info3 = ffts_proto_transfer.Transfer(part_opdesc, ffts_plus_task_def3, total_size3);
  g_qos_manager_stub_mock = "";
  g_qos_manager_ret = "";
  ASSERT_EQ(trans_task_info3, nullptr);
}

TEST_F(FFTSGraphLoweringUT, ffts_plus_proto_trans_aicpu_test) {
  ComputeGraphPtr ffts_plus_graph = nullptr;
  ComputeGraphPtr root_graph = nullptr;
  TBEKernelStore tbe_kernel_store;
  BuildFftsPlusSingleOpGraph(root_graph, ffts_plus_graph, &tbe_kernel_store);
  auto conv_node = ffts_plus_graph->FindNode("sgt_graph/Conv2D");
  auto conv_desc = conv_node->GetOpDesc();
// Build FftsTaskDef.
  std::shared_ptr<domi::ModelTaskDef> model_task_def= MakeShared<domi::ModelTaskDef>();
  auto &task_def = *model_task_def->add_task();
  auto &ffts_plus_task_def = *task_def.mutable_ffts_plus_task();

  auto &case_defalut_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusCaseDefaultDef(ffts_plus_graph, case_defalut_ctx_def, "sgt_graph/Conv2D");

  string args(64, '1');
  auto &ctx_def_3= *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_3.set_context_id(2);
  ctx_def_3.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AICPU));
  auto aicpu_ctx_def3 = ctx_def_3.mutable_aicpu_ctx();
  aicpu_ctx_def3->set_atm(1);
  aicpu_ctx_def3->set_kernel_type(0);
  domi::aicpuKernelDef *kernel_def3 = aicpu_ctx_def3->mutable_kernel();
  kernel_def3->set_so_name("kernel_so_name");
  kernel_def3->set_kernel_name("funcName");
  kernel_def3->set_args(args.data(), 64);
  kernel_def3->set_args_size(64);

  const auto find_node_handle = [&conv_desc](const uint32_t op_index) -> ge::OpDescPtr {
    return conv_desc;
  };
  std::vector<uintptr_t> io_addrs;
  std::vector<size_t> mode_addr_idx;
  const ge::RuntimeParam runtime_param;
  std::vector<void *> ext_args;
  FftsPlusProtoTransfer ffts_proto_transfer(0U, io_addrs, runtime_param, ext_args, mode_addr_idx);
  ffts_proto_transfer.SetFindNodeHandle(find_node_handle);
  size_t total_size = 0;
  auto trans_task_info = ffts_proto_transfer.Transfer(conv_desc, ffts_plus_task_def, total_size);
  ASSERT_NE(trans_task_info, nullptr);
}

extern ge::Status LowingNodePostProc(const ge::NodePtr &sub_node, std::vector<bg::ValueHolderPtr> &free_vec,
                                     std::vector<bg::ValueHolderPtr> &alloc_vec,
                                     HistoryMemInfoPtr *&history_mem_info_ptr_ptr,
                                     const LowerResult **graph_result);
TEST_F(FFTSGraphLoweringUT, LowingNodePostProc_test) {
  ComputeGraphPtr ffts_plus_graph = nullptr;
  ComputeGraphPtr root_graph = nullptr;
  TBEKernelStore tbe_kernel_store;
  BuildFftsPlusSingleOpGraph(root_graph, ffts_plus_graph, &tbe_kernel_store);
  auto conv_node = ffts_plus_graph->FindNode("sgt_graph/Conv2D");
  auto conv_desc = conv_node->GetOpDesc();
  ge::OpDescUtilsEx::SetType(conv_desc, ge::NETOUTPUT);
  std::vector<bg::ValueHolderPtr> free_vec;
  std::vector<bg::ValueHolderPtr> alloc_vec;
  HistoryMemInfoPtr *history_mem_info_ptr_ptr;
  const LowerResult *graph_result = nullptr;
  std::vector<bg::ValueHolderPtr> holder_vec;
  holder_vec.resize(4);
  bg::ValueHolder::PushGraphFrame();
  size_t num = 4;
  bg::ValueHolderPtr test = bg::ValueHolder::CreateConst(&num, sizeof(num));
  for (size_t i = 0; i < 4; ++i) {
    holder_vec[i] = test;
  }
  (void)conv_desc->SetExtAttr(kFftsFreeVecHolder, holder_vec);
  (void)conv_desc->SetExtAttr(kFftsAllocVecHolder, holder_vec);
  auto ret = LowingNodePostProc(conv_node, free_vec, alloc_vec, history_mem_info_ptr_ptr, &graph_result);
  ASSERT_EQ(ret, ge::FAILED);
  ASSERT_EQ(free_vec.size(), 4);
  ASSERT_EQ(alloc_vec.size(), 4);
  bg::ValueHolder::PopGraphFrame();
}
}  // namespace gert
