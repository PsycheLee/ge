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

#include "engine/aicore/converter/aicore_ffts_node_converter.h"
#include "register/ffts_node_converter_registry.h"
#include "register/ffts_node_calculater_registry.h"
#include "engine/aicore/converter/aicore_compile_results.h"
#include "engine/ffts_plus/converter/ffts_plus_common.h"
#include "exe_graph/lowering/lowering_definitions.h"
#include "graph_builder/bg_memory.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "engine/gelocal/inputs_converter.h"
#include "engine/node_converter_utils.h"
#include "engine/aicore/fe_rt2_common.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph_builder/exe_graph_comparer.h"
#include "common/share_graph.h"
#include "faker/global_data_faker.h"
#include "common/bg_test.h"
#include "common/topo_checker.h"
#include "common/sgt_slice_type.h"
#include "op_tiling/op_tiling_constants.h"
#include "graph_builder/bg_tiling.h"
#include "register/op_impl_registry.h"
#include "aicore/converter/bg_kernel_launch.h"
#include "common/const_data_helper.h"
#include "graph_tuner/rt2_src/graph_tunner_rt2_stub.h"
#include "runtime/subscriber/global_dumper.h"
#include "graph/utils/execute_graph_utils.h"
#include "graph/utils/graph_dump_utils.h"

using namespace ge;
using namespace gert::bg;

namespace gert {
namespace {
ge::graphStatus InferShapeStub(InferShapeContext *context) { return SUCCESS;}
IMPL_OP(Conv2d).InferShape(InferShapeStub);
IMPL_OP(Relu).InferShape(InferShapeStub);

/*
                            g1

┌────────┐  (0,0)   ┌──────────────┐  (0,0)   ┌───────────┐
│ data_a │ ───────> │ conv2d_fused │ ───────> │ netoutput │
└────────┘          └──────────────┘          └───────────┘
                          |
                          |_origin_fuse_graph属性
                          |
                          |
-----------------------------------------------------------------------------
|                            fuse_origin_graph                              |
|                                                                           |
|┌───────┐  (0,0)   ┌────────┐  (0,0)   ┌──────┐  (0,0)   ┌───────────────┐ |
|│ data1 │ ───────> │ conv2d │ ───────> │ relu │ ───────> │ netoutput_sub │ |
|└───────┘          └────────┘          └──────┘          └───────────────┘ |
-----------------------------------------------------------------------------
*/
ge::ComputeGraphPtr BuildGraphWithUBfusion() {
   std::vector<int64_t> shape = {2,2,3,2};  // NCHW
   std::vector<int64_t> unknown_shape = {2,2,-1,2};  // NCHW

  auto data1 = OP_CFG("Data")
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, unknown_shape)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PARENT_NODE_INDEX, 0)
        .Attr("OwnerGraphIsUnknown", true)
        .Build("data1");

  vector<int64_t> test_int64_list_attr = {1,2,3};
  auto conv2d = OP_CFG("Conv2d")
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, unknown_shape)
        .InCnt(1)
        .OutCnt(1)
        .Attr("string_attr", "test")
        .Attr("int32_attr", (int32_t)1)
        .Attr("uint32_attr", (uint32_t)1)
        .Attr("data_format", "NHWC")  // attr on operator
        .Attr("dilations", test_int64_list_attr)
        .Attr("groups", (int32_t)1)
        .Attr("offset_x", (int32_t)1)
        .Build("conv2d");
  conv2d->SetOpEngineName("AIcoreEngine");
  conv2d->SetOpKernelLibName("AIcoreEngine");

  auto relu = OP_CFG("Relu")
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, unknown_shape)
        .InCnt(1)
        .OutCnt(1)
        .Build("relu");
  relu->SetOpEngineName("AIcoreEngine");
  relu->SetOpKernelLibName("AIcoreEngine");

  auto netoutput_sub = OP_CFG("_RetVal")
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, unknown_shape)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_PARENT_NODE_INDEX, 0)
        .Build("netoutput_sub");

  DEF_GRAPH(fuse_origin_graph) {
    CHAIN(NODE(data1)->NODE(conv2d)->NODE(relu)->NODE(netoutput_sub));
  };

  auto data_a = OP_CFG("Data")
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, shape)
        .InCnt(1)
        .OutCnt(1)
        .Attr(ATTR_NAME_INDEX, 0)
        .Build("data_a");

  auto conv2d_fused = OP_CFG("Conv2d")
        .TensorDesc(FORMAT_NCHW, DT_FLOAT, shape)
        .InCnt(1)
        .OutCnt(1)
        .Attr("data_format", "NHWC")  // attr on operator
        .Attr("dilations", test_int64_list_attr)
        .Attr("groups", (int32_t)1)
        .Attr("offset_x", (int32_t)1)
        .Attr("_original_fusion_graph", fuse_origin_graph)
        .Build("conv2d_fused");
  conv2d_fused->SetOpEngineName("AIcoreEngine");
  conv2d_fused->SetOpKernelLibName("AIcoreEngine");  // fake op can not do that?


  DEF_GRAPH(g1) {
    CHAIN(NODE(data_a)->NODE(conv2d_fused)->NODE("netoutput", "NetOutput"));
  };

  auto graph = ToGeGraph(g1);
  auto compute_graph = ge::GraphUtilsEx::GetComputeGraph(graph);
  auto conv2d_fused_node = compute_graph->FindNode("conv2d_fused");
  auto fused_graph = ToGeGraph(fuse_origin_graph);
  auto fused_compute_graph = ge::GraphUtilsEx::GetComputeGraph(fused_graph);
  fused_compute_graph->SetGraphUnknownFlag(true);
  auto netoutput_sub_node = fused_compute_graph->FindNode("netoutput_sub");
  AttrUtils::SetGraph(conv2d_fused_node->GetOpDesc(), "_original_fusion_graph", fused_compute_graph);
  AddCompileResult(conv2d_fused_node, false);
  SetGraphOutShapeRange(compute_graph);
  return compute_graph;
}
} // namespace

class FFTSAicoreNodeConverterUT : public BgTestAutoCreate3StageFrame {
 public:
  bg::ValueHolderPtr node_para_;
  std::unique_ptr<uint8_t[]> host_holder_;

  void CreateNodeParam(ge::NodePtr &node, LoweringGlobalData &global_data) {
    auto add_desc = node->GetOpDesc();
    (void)ge::AttrUtils::SetStr(add_desc, ge::kAttrCalcArgsSizeFunc, ge::kEngineNameAiCore);
    size_t size = 0;
    size_t pre_size = 0;
    // todo get node calculate size interface
    std::unique_ptr<uint8_t[]> pre_args_data = nullptr;
    auto cal_func = GetNodeCalculater(node);
    ASSERT_NE(cal_func, nullptr);
    cal_func(node, &global_data, size, pre_size, pre_args_data);
    ASSERT_NE(pre_args_data, nullptr);
    NodeMemPara node_para;
    node_para.size = size;
    host_holder_ = ge::MakeUnique<uint8_t[]>(size);
    ASSERT_NE(host_holder_, nullptr);
    memcpy(host_holder_.get(), pre_args_data.get(), pre_size);
    node_para.dev_addr = host_holder_.get();
    node_para.host_addr = host_holder_.get();
    node_para_ = bg::ValueHolder::CreateConst(&node_para, sizeof(node_para));
  }
};

TEST_F(FFTSAicoreNodeConverterUT, ConvertGeneralAicoreNode) {
  // WHY ??????????????
  SgtPluginManager::GetInstance().Initialize();
  SgtPluginManager::GetInstance().GetSgtFunctions();
  SgtPluginManager::GetInstance().ffts_pre_thread_func_ = tune::FFTSGraphPreThreadV2New;
  SgtPluginManager::GetInstance().ffts_thread_func_ = tune::FFTSNodeThreadV2;
  SgtPluginManager::GetInstance().init_flag_ = true;

  auto graph = ShareGraph::AicoreGraph();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).FakeWithHandleAiCore("Add", false).Build();
  bg::LowerConstDataNode(global_data);
  LowerInput data_input = {{}, {}, &global_data};

  auto data1_ret = LoweringDataNode(graph->FindNode("data1"), data_input);
  auto data2_ret = LoweringDataNode(graph->FindNode("data2"), data_input);
  ASSERT_TRUE(data1_ret.result.IsSuccess());
  ASSERT_TRUE(data2_ret.result.IsSuccess());
  rtFftsPlusTaskInfo_t task_info;
  bg::ValueHolderPtr ffts_task = bg::ValueHolder::CreateConst(&task_info, sizeof(rtFftsPlusTaskInfo_t));
  uint32_t val = 44;
  bg::ValueHolderPtr thread_dim = bg::ValueHolder::CreateConst(&val, sizeof(val));
  bg::ValueHolderPtr window_size = bg::ValueHolder::CreateConst(&val, sizeof(val));

  auto add_node = graph->FindNode("add1");
  auto add_desc = add_node->GetOpDesc();
  (void)ge::AttrUtils::SetInt(add_node->GetOpDesc(), bg::kMaxTilingSize, 50);
  CreateNodeParam(add_node, global_data);
  ASSERT_NE(node_para_, nullptr);
  auto ffts_mem_alloctor = bg::CreateFftsMemAllocator(window_size, global_data);

  SkipCtxRecord skip_ctx;
  auto skip_holder = bg::ValueHolder::CreateConst(&skip_ctx, sizeof(skip_ctx));
  FFTSLowerInput add_input = {{data1_ret.out_shapes[0], data2_ret.out_shapes[0]},
                              {data1_ret.out_addrs[0], data2_ret.out_addrs[0]},
                              {0, 0},
                              &global_data,
                              ffts_task,
                              thread_dim,
                              window_size,
                              node_para_,
                              ffts_mem_alloctor,
                              tune::FFTSNodeThreadV2,
                              skip_holder};

  std::vector<uint32_t> input_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kInputTensorIndexs, input_tensor_indexes);
  std::vector<uint32_t> output_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kOutputTensorIndexs, output_tensor_indexes);
  string compile_info_key = "compile_info_key";
  string compile_info_json = "{\"_workspace_size_list\":[]}";
  std::vector<char> test_bin(64, '\0');
  ge::TBEKernelPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  add_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(add_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
  AttrUtils::SetBool(add_desc, "_kernel_list_first_name", true);

  HistoryMemInfoPtr history_mem_info_ptr = nullptr;
  GE_MAKE_SHARED(history_mem_info_ptr = std::make_shared<HistoryMemInfo>(), ASSERT_TRUE(false));
  HistoryMemInfoPtr *history_mem_info_ptr_ptr = &history_mem_info_ptr;
  add_desc->SetExtAttr(kFftsMemAllocVecHolder, *history_mem_info_ptr_ptr);
  (void)ge::AttrUtils::SetBool(add_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetStr(add_desc, ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIC);
  std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 100}, {1, 100}, {1, 100}, {1, 100}};
  for (auto &output_tensor : add_node->GetOpDesc()->GetAllOutputsDescPtr()) {
    output_tensor->SetShapeRange(shape_range);
  }
  gert::GlobalDumper::GetInstance()->SetEnableFlags(
      gert::BuiltInSubscriberUtil::BuildEnableFlags<gert::DumpType>({gert::DumpType::kExceptionDump}));
  auto add_ret = LoweringFFTSAiCoreNode(graph->FindNode("add1"), add_input);
  ASSERT_TRUE(add_ret.result.IsSuccess());
  ASSERT_EQ(add_ret.out_addrs.size(), 1);
  ASSERT_EQ(add_ret.out_shapes.size(), 1);
  ASSERT_EQ(add_ret.order_holders.size(), 1);

  auto exe_graph = add_ret.out_addrs[0]->GetFastNode()->GetExtendInfo()->GetOwnerGraphBarePtr();
  ASSERT_NE(exe_graph, nullptr);
  // graph compare

  auto node = ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph, "FFTSUpdateAICoreArgs");
  ASSERT_NE(node, nullptr);

  auto execute_graph = bg::ValueHolder::PopGraphFrame(ConvertDevMemValueHoldersToValueHolders(add_ret.out_addrs), add_ret.order_holders)->GetExecuteGraph();
  ASSERT_NE(execute_graph, nullptr);
  DumpGraph(execute_graph.get(), "GeneralAiCoreExe");
  gert::GlobalDumper::GetInstance()->SetEnableFlags(0UL);
}

TEST_F(FFTSAicoreNodeConverterUT, memory_rt2_alloc_output) {
  auto graph = ShareGraph::AicoreStaticGraph();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).FakeWithHandleAiCore("Add", false).Build();
  bg::LowerConstDataNode(global_data);
  LowerInput data_input = {{}, {}, &global_data};

  auto data1_ret = LoweringDataNode(graph->FindNode("data1"), data_input);
  auto data2_ret = LoweringDataNode(graph->FindNode("data2"), data_input);
  ASSERT_TRUE(data1_ret.result.IsSuccess());
  ASSERT_TRUE(data2_ret.result.IsSuccess());
  rtFftsPlusTaskInfo_t task_info;
  bg::ValueHolderPtr ffts_task = bg::ValueHolder::CreateConst(&task_info, sizeof(rtFftsPlusTaskInfo_t));
  uint32_t val = 44;
  bg::ValueHolderPtr thread_dim = bg::ValueHolder::CreateConst(&val, sizeof(val));
  bg::ValueHolderPtr window_size = bg::ValueHolder::CreateConst(&val, sizeof(val));

  auto add_node = graph->FindNode("add1");
  auto add_desc = add_node->GetOpDesc();
  (void)ge::AttrUtils::SetInt(add_node->GetOpDesc(), bg::kMaxTilingSize, 50);
  CreateNodeParam(add_node, global_data);
  ASSERT_NE(node_para_, nullptr);
  auto ffts_mem_alloctor = bg::CreateFftsMemAllocator(window_size, global_data);
  SkipCtxRecord skip_ctx;
  auto skip_holder = bg::ValueHolder::CreateConst(&skip_ctx, sizeof(skip_ctx));
  FFTSLowerInput add_input = {{data1_ret.out_shapes[0], data2_ret.out_shapes[0]},
                            {data1_ret.out_addrs[0], data2_ret.out_addrs[0]}, {0, 0},
                            &global_data, ffts_task, thread_dim, window_size, node_para_, ffts_mem_alloctor,
                            tune::FFTSNodeThreadV2, skip_holder};

  std::vector<uint32_t> input_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kInputTensorIndexs, input_tensor_indexes);
  std::vector<uint32_t> output_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kOutputTensorIndexs, output_tensor_indexes);
  string compile_info_key = "compile_info_key";
  string compile_info_json = "{\"_workspace_size_list\":[]}";
  std::vector<char> test_bin(64, '\0');
  ge::TBEKernelPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  add_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(add_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
  AttrUtils::SetBool(add_desc, "_kernel_list_first_name", true);
  HistoryMemInfoPtr history_mem_info_ptr = nullptr;
  GE_MAKE_SHARED(history_mem_info_ptr = std::make_shared<HistoryMemInfo>(), ASSERT_TRUE(false));
  HistoryMemInfoPtr *history_mem_info_ptr_ptr = &history_mem_info_ptr;
  add_desc->SetExtAttr(kFftsMemAllocVecHolder, *history_mem_info_ptr_ptr);
  (void)ge::AttrUtils::SetBool(add_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetStr(add_desc, ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIC);
  std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 100}, {1, 100}, {1, 100}, {1, 100}};
  for (auto &output_tensor : add_node->GetOpDesc()->GetAllOutputsDescPtr()) {
    output_tensor->SetShapeRange(shape_range);
  }
  auto add_ret = LoweringFFTSAiCoreNode(graph->FindNode("add1"), add_input);
  ASSERT_TRUE(add_ret.result.IsSuccess());
  ASSERT_EQ(add_ret.out_addrs.size(), 1);
  ASSERT_EQ(add_ret.out_shapes.size(), 1);
  ASSERT_EQ(add_ret.order_holders.size(), 1);

  auto exe_graph = add_ret.out_addrs[0]->GetFastNode()->GetExtendInfo()->GetOwnerGraphBarePtr();
  ASSERT_NE(exe_graph, nullptr);
  // graph compare

  auto node = ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph, "FFTSUpdateAICoreArgs");
  ASSERT_NE(node, nullptr);

  auto execute_graph = bg::ValueHolder::PopGraphFrame(ConvertDevMemValueHoldersToValueHolders(add_ret.out_addrs), add_ret.order_holders)->GetExecuteGraph();
  ASSERT_NE(execute_graph, nullptr);
  DumpGraph(execute_graph.get(), "GeneralAiCoreExe");
}

TEST_F(FFTSAicoreNodeConverterUT, memory_ffts_rt2_alloc_output_size_1) {
  auto graph = ShareGraph::BuildMinimumGradAndAddGraph();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).FakeWithHandleAiCore("MinimumGrad", false).Build();
  bg::LowerConstDataNode(global_data);
  LowerInput data_input = {{}, {}, &global_data};

  auto data0_ret = LoweringDataNode(graph->FindNode("data0"), data_input);
  auto data1_ret = LoweringDataNode(graph->FindNode("data1"), data_input);
  auto data2_ret = LoweringDataNode(graph->FindNode("data2"), data_input);

  ASSERT_TRUE(data0_ret.result.IsSuccess());
  ASSERT_TRUE(data1_ret.result.IsSuccess());
  ASSERT_TRUE(data2_ret.result.IsSuccess());
  rtFftsPlusTaskInfo_t task_info;
  bg::ValueHolderPtr ffts_task = bg::ValueHolder::CreateConst(&task_info, sizeof(rtFftsPlusTaskInfo_t));
  uint32_t val = 4;
  bg::ValueHolderPtr thread_dim = bg::ValueHolder::CreateConst(&val, sizeof(val));
  bg::ValueHolderPtr window_size = bg::ValueHolder::CreateConst(&val, sizeof(val));

  auto add_node = graph->FindNode("mg");
  auto add_desc = add_node->GetOpDesc();
  (void)ge::AttrUtils::SetInt(add_node->GetOpDesc(), bg::kMaxTilingSize, 50);
  CreateNodeParam(add_node, global_data);
  ASSERT_NE(node_para_, nullptr);
  auto ffts_mem_alloctor = bg::CreateFftsMemAllocator(window_size, global_data);
  SkipCtxRecord skip_ctx;
  auto skip_holder = bg::ValueHolder::CreateConst(&skip_ctx, sizeof(skip_ctx));
  FFTSLowerInput add_input = {{data0_ret.out_shapes[0], data1_ret.out_shapes[0], data2_ret.out_shapes[0]},
                            {data0_ret.out_addrs[0], data1_ret.out_addrs[0], data2_ret.out_addrs[0]}, {0, 0, 0},
                            &global_data, ffts_task, thread_dim, window_size, node_para_, ffts_mem_alloctor,
                            tune::FFTSNodeThreadV2, skip_holder};

  std::vector<uint32_t> input_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kInputTensorIndexs, input_tensor_indexes);
  std::vector<uint32_t> output_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kOutputTensorIndexs, output_tensor_indexes);
  string compile_info_key = "compile_info_key";
  string compile_info_json = "{\"_workspace_size_list\":[]}";
  std::vector<char> test_bin(64, '\0');
  ge::TBEKernelPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  add_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(add_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
  add_desc->SetExtAttr(kFtfsSubGraphOutputsIndex, std::set<int32_t>{0});
  AttrUtils::SetBool(add_desc, "_kernel_list_first_name", true);
  HistoryMemInfoPtr history_mem_info_ptr = nullptr;
  GE_MAKE_SHARED(history_mem_info_ptr = std::make_shared<HistoryMemInfo>(), ASSERT_TRUE(false));
  HistoryMemInfoPtr *history_mem_info_ptr_ptr = &history_mem_info_ptr;
  add_desc->SetExtAttr(kFftsMemAllocVecHolder, *history_mem_info_ptr_ptr);
  (void)ge::AttrUtils::SetBool(add_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetStr(add_desc, ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIC);
  auto add_ret = LoweringFFTSAiCoreNode(add_node, add_input);
  ASSERT_TRUE(add_ret.result.IsSuccess());
  ASSERT_EQ(add_ret.out_addrs.size(), 2);
  ASSERT_EQ(add_ret.out_shapes.size(), 2);

  auto add_node1 = graph->FindNode("add0");
  auto add_desc1 = add_node1->GetOpDesc();

  bg::ValueHolderPtr ffts_task1 = bg::ValueHolder::CreateConst(&task_info, sizeof(rtFftsPlusTaskInfo_t));
  FFTSLowerInput add_input1 = {{add_ret.out_shapes[1], data2_ret.out_shapes[0]},
                                {add_ret.out_addrs[1], data2_ret.out_addrs[0]}, {1, 0},
                                &global_data, ffts_task1, thread_dim, window_size, node_para_, ffts_mem_alloctor,
                                tune::FFTSNodeThreadV2, skip_holder};
  (void)ge::AttrUtils::SetListInt(add_node1->GetOpDesc(), ge::kInputTensorIndexs, input_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(add_node1->GetOpDesc(), ge::kOutputTensorIndexs, output_tensor_indexes);
  (void)ge::AttrUtils::SetStr(add_desc1, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(add_desc1, optiling::COMPILE_INFO_JSON, compile_info_json);
  add_desc1->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(add_desc1, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
  add_desc1->SetExtAttr(kFtfsSubGraphOutputsIndex, std::set<int32_t>{0});
  AttrUtils::SetBool(add_desc1, "_kernel_list_first_name", true);
  HistoryMemInfoPtr history_mem_info_ptr1 = nullptr;
  GE_MAKE_SHARED(history_mem_info_ptr1 = std::make_shared<HistoryMemInfo>(), ASSERT_TRUE(false));
  HistoryMemInfoPtr *history_mem_info_ptr_ptr1 = &history_mem_info_ptr1;
  add_desc1->SetExtAttr(kFftsMemAllocVecHolder, *history_mem_info_ptr_ptr1);
  (void)ge::AttrUtils::SetBool(add_desc1, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetStr(add_desc1, ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIC);
  std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 100}, {1, 100}, {1, 100}, {1, 100}};
  for (auto &output_tensor : add_node->GetOpDesc()->GetAllOutputsDescPtr()) {
    output_tensor->SetShapeRange(shape_range);
  }
  auto add_ret1 = LoweringFFTSAiCoreNode(graph->FindNode("add0"), add_input1);
  ASSERT_TRUE(add_ret1.result.IsSuccess());
  ASSERT_EQ(add_ret1.out_addrs.size(), 1);
  ASSERT_EQ(add_ret1.out_shapes.size(), 1);
}

TEST_F(FFTSAicoreNodeConverterUT, memory_ffts_rt2_alloc_output_size_2) {
  auto graph = ShareGraph::AicoreStaticGraph();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).FakeWithHandleAiCore("Add", false).Build();
  bg::LowerConstDataNode(global_data);
  LowerInput data_input = {{}, {}, &global_data};

  auto data1_ret = LoweringDataNode(graph->FindNode("data1"), data_input);
  auto data2_ret = LoweringDataNode(graph->FindNode("data2"), data_input);
  ASSERT_TRUE(data1_ret.result.IsSuccess());
  ASSERT_TRUE(data2_ret.result.IsSuccess());
  rtFftsPlusTaskInfo_t task_info;
  bg::ValueHolderPtr ffts_task = bg::ValueHolder::CreateConst(&task_info, sizeof(rtFftsPlusTaskInfo_t));
  uint32_t val = 44;
  bg::ValueHolderPtr thread_dim = bg::ValueHolder::CreateConst(&val, sizeof(val));
  bg::ValueHolderPtr window_size = bg::ValueHolder::CreateConst(&val, sizeof(val));

  auto add_node = graph->FindNode("add1");
  auto add_desc = add_node->GetOpDesc();
  (void)ge::AttrUtils::SetInt(add_node->GetOpDesc(), bg::kMaxTilingSize, 50);
  CreateNodeParam(add_node, global_data);
  ASSERT_NE(node_para_, nullptr);
  auto ffts_mem_alloctor = bg::CreateFftsMemAllocator(window_size, global_data);
  SkipCtxRecord skip_ctx;
  auto skip_holder = bg::ValueHolder::CreateConst(&skip_ctx, sizeof(skip_ctx));
  FFTSLowerInput add_input = {{data1_ret.out_shapes[0], data2_ret.out_shapes[0]},
                            {data1_ret.out_addrs[0], data2_ret.out_addrs[0]}, {0, 0},
                            &global_data, ffts_task, thread_dim, window_size, node_para_, ffts_mem_alloctor,
                            tune::FFTSNodeThreadV2, skip_holder};

  std::vector<uint32_t> input_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kInputTensorIndexs, input_tensor_indexes);
  std::vector<uint32_t> output_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kOutputTensorIndexs, output_tensor_indexes);
  string compile_info_key = "compile_info_key";
  string compile_info_json = "{\"_workspace_size_list\":[]}";
  std::vector<char> test_bin(64, '\0');
  ge::TBEKernelPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  add_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(add_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
  AttrUtils::SetBool(add_desc, "_kernel_list_first_name", true);
  AttrUtils::SetBool(add_desc, "reference", true);

  auto input_desc = add_desc->GetInputDesc(0);
  input_desc.SetRefPortByIndex({0});
  input_desc.SetName("input_ref_name");
  add_desc->UpdateInputDesc(0, input_desc);
  auto output_desc = add_desc->GetOutputDesc(static_cast<uint32_t>(0));
  output_desc.SetRefPortByIndex({0});
  output_desc.SetName("input_ref_name");
  add_desc->UpdateOutputDesc(static_cast<uint32_t>(0), output_desc);
  add_desc->impl_->input_name_idx_["input_ref_name"] = 0;
  add_desc->impl_->output_name_idx_["input_ref_name"] = 0;
  HistoryMemInfoPtr history_mem_info_ptr = nullptr;
  GE_MAKE_SHARED(history_mem_info_ptr = std::make_shared<HistoryMemInfo>(), ASSERT_TRUE(false));
  HistoryMemInfoPtr *history_mem_info_ptr_ptr = &history_mem_info_ptr;
  add_desc->SetExtAttr(kFftsMemAllocVecHolder, *history_mem_info_ptr_ptr);
  (void)ge::AttrUtils::SetBool(add_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetStr(add_desc, ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIC);
  auto add_ret = LoweringFFTSAiCoreNode(graph->FindNode("add1"), add_input);
  ASSERT_TRUE(add_ret.result.IsSuccess());
  ASSERT_EQ(add_ret.out_addrs.size(), 1);
  ASSERT_EQ(add_ret.out_shapes.size(), 1);
  ASSERT_EQ(add_ret.order_holders.size(), 1);

  auto exe_graph = add_ret.out_addrs[0]->GetFastNode()->GetExtendInfo()->GetOwnerGraphBarePtr();
  ASSERT_NE(exe_graph, nullptr);
  // graph compare

  auto node = ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph, "FFTSUpdateAICoreArgs");
  ASSERT_NE(node, nullptr);

  auto execute_graph = bg::ValueHolder::PopGraphFrame(ConvertDevMemValueHoldersToValueHolders(add_ret.out_addrs), add_ret.order_holders)->GetExecuteGraph();
  ASSERT_NE(execute_graph, nullptr);
  DumpGraph(execute_graph.get(), "GeneralAiCoreExe");
}

TEST_F(FFTSAicoreNodeConverterUT, memory_ffts_rt2_alloc_workspace_size_1) {
  auto graph = ShareGraph::BuildMinimumGradAndAddGraph();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).FakeWithHandleAiCore("MinimumGrad", false).Build();
  bg::LowerConstDataNode(global_data);
  LowerInput data_input = {{}, {}, &global_data};

  auto data0_ret = LoweringDataNode(graph->FindNode("data0"), data_input);
  auto data1_ret = LoweringDataNode(graph->FindNode("data1"), data_input);
  auto data2_ret = LoweringDataNode(graph->FindNode("data2"), data_input);

  ASSERT_TRUE(data0_ret.result.IsSuccess());
  ASSERT_TRUE(data1_ret.result.IsSuccess());
  ASSERT_TRUE(data2_ret.result.IsSuccess());
  rtFftsPlusTaskInfo_t task_info;
  bg::ValueHolderPtr ffts_task = bg::ValueHolder::CreateConst(&task_info, sizeof(rtFftsPlusTaskInfo_t));
  uint32_t val = 4;
  bg::ValueHolderPtr thread_dim = bg::ValueHolder::CreateConst(&val, sizeof(val));
  bg::ValueHolderPtr window_size = bg::ValueHolder::CreateConst(&val, sizeof(val));

  auto add_node = graph->FindNode("mg");
  auto add_desc = add_node->GetOpDesc();
  (void)ge::AttrUtils::SetInt(add_node->GetOpDesc(), bg::kMaxTilingSize, 50);
  CreateNodeParam(add_node, global_data);
  ASSERT_NE(node_para_, nullptr);
  auto ffts_mem_alloctor = bg::CreateFftsMemAllocator(window_size, global_data);
  SkipCtxRecord skip_ctx;
  auto skip_holder = bg::ValueHolder::CreateConst(&skip_ctx, sizeof(skip_ctx));
  FFTSLowerInput add_input = {{data0_ret.out_shapes[0], data1_ret.out_shapes[0], data2_ret.out_shapes[0]},
                            {data0_ret.out_addrs[0], data1_ret.out_addrs[0], data2_ret.out_addrs[0]}, {0, 0, 0},
                            &global_data, ffts_task, thread_dim, window_size, node_para_, ffts_mem_alloctor,
                            tune::FFTSNodeThreadV2, skip_holder};

  std::vector<uint32_t> input_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kInputTensorIndexs, input_tensor_indexes);
  std::vector<uint32_t> output_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kOutputTensorIndexs, output_tensor_indexes);
  string compile_info_key = "compile_info_key";
  string compile_info_json = "{\"_workspace_size_list\":[]}";
  std::vector<char> test_bin(64, '\0');
  ge::TBEKernelPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  add_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(add_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
  add_desc->SetExtAttr(kFtfsSubGraphOutputsIndex, std::set<int32_t>{0});
  AttrUtils::SetBool(add_desc, "_kernel_list_first_name", true);
  AttrUtils::SetBool(add_desc, "reference", true);

  auto input_desc = add_desc->GetInputDesc(0);
  input_desc.SetRefPortByIndex({0});
  input_desc.SetName("input_ref_name");
  add_desc->UpdateInputDesc(0, input_desc);
  auto output_desc = add_desc->GetOutputDesc(static_cast<uint32_t>(0));
  output_desc.SetName("input_ref_name");
  add_desc->UpdateOutputDesc(static_cast<uint32_t>(0), output_desc);
  add_desc->impl_->input_name_idx_["input_ref_name"] = 0;
  add_desc->impl_->output_name_idx_["input_ref_name"] = 0;
  HistoryMemInfoPtr history_mem_info_ptr = nullptr;
  GE_MAKE_SHARED(history_mem_info_ptr = std::make_shared<HistoryMemInfo>(), ASSERT_TRUE(false));
  HistoryMemInfoPtr *history_mem_info_ptr_ptr = &history_mem_info_ptr;
  add_desc->SetExtAttr(kFftsMemAllocVecHolder, *history_mem_info_ptr_ptr);
  (void)ge::AttrUtils::SetBool(add_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetStr(add_desc, ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIC);
  auto add_ret = LoweringFFTSAiCoreNode(add_node, add_input);
  ASSERT_TRUE(add_ret.result.IsSuccess());
  ASSERT_EQ(add_ret.out_addrs.size(), 2);
  ASSERT_EQ(add_ret.out_shapes.size(), 2);

  auto add_node1 = graph->FindNode("add0");
  auto add_desc1 = add_node1->GetOpDesc();

  AttrUtils::SetBool(add_desc1, "reference", true);

  input_desc = add_desc1->GetInputDesc(0);
  input_desc.SetRefPortByIndex({0});
  input_desc.SetName("input_ref_name");
  add_desc1->UpdateInputDesc(0, input_desc);
  output_desc = add_desc1->GetOutputDesc(static_cast<uint32_t>(0));
  output_desc.SetRefPortByIndex({0});
  output_desc.SetName("input_ref_name");
  add_desc1->UpdateOutputDesc(static_cast<uint32_t>(0), output_desc);
  add_desc1->impl_->input_name_idx_["input_ref_name"] = 0;
  add_desc1->impl_->output_name_idx_["input_ref_name"] = 0;

  bg::ValueHolderPtr ffts_task1 = bg::ValueHolder::CreateConst(&task_info, sizeof(rtFftsPlusTaskInfo_t));
  FFTSLowerInput add_input1 = {{add_ret.out_shapes[1], data2_ret.out_shapes[0]},
                                {add_ret.out_addrs[1], data2_ret.out_addrs[0]}, {1, 0},
                                &global_data, ffts_task1, thread_dim, window_size, node_para_, ffts_mem_alloctor,
                                tune::FFTSNodeThreadV2, skip_holder};
  (void)ge::AttrUtils::SetListInt(add_node1->GetOpDesc(), ge::kInputTensorIndexs, input_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(add_node1->GetOpDesc(), ge::kOutputTensorIndexs, output_tensor_indexes);
  (void)ge::AttrUtils::SetStr(add_desc1, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(add_desc1, optiling::COMPILE_INFO_JSON, compile_info_json);
  add_desc1->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(add_desc1, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
  add_desc1->SetExtAttr(kFtfsSubGraphOutputsIndex, std::set<int32_t>{0});
  AttrUtils::SetBool(add_desc1, "_kernel_list_first_name", true);
  HistoryMemInfoPtr history_mem_info_ptr1 = nullptr;
  GE_MAKE_SHARED(history_mem_info_ptr1 = std::make_shared<HistoryMemInfo>(), ASSERT_TRUE(false));
  HistoryMemInfoPtr *history_mem_info_ptr_ptr1 = &history_mem_info_ptr1;
  add_desc1->SetExtAttr(kFftsMemAllocVecHolder, *history_mem_info_ptr_ptr1);
  (void)ge::AttrUtils::SetBool(add_desc1, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetStr(add_desc1, ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIC);
  auto add_ret1 = LoweringFFTSAiCoreNode(graph->FindNode("add0"), add_input1);
  ASSERT_TRUE(add_ret1.result.IsSuccess());
  ASSERT_EQ(add_ret1.out_addrs.size(), 1);
  ASSERT_EQ(add_ret1.out_shapes.size(), 1);
}

TEST_F(FFTSAicoreNodeConverterUT, memory_ffts_cmo_reuse) {
  auto graph = ShareGraph::BuildMinimumGradAndAddGraph();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).FakeWithHandleAiCore("MinimumGrad", false).Build();
  bg::LowerConstDataNode(global_data);
  LowerInput data_input = {{}, {}, &global_data};

  auto data0_ret = LoweringDataNode(graph->FindNode("data0"), data_input);
  auto data1_ret = LoweringDataNode(graph->FindNode("data1"), data_input);
  auto data2_ret = LoweringDataNode(graph->FindNode("data2"), data_input);

  ASSERT_TRUE(data0_ret.result.IsSuccess());
  ASSERT_TRUE(data1_ret.result.IsSuccess());
  ASSERT_TRUE(data2_ret.result.IsSuccess());
  rtFftsPlusTaskInfo_t task_info;
  bg::ValueHolderPtr ffts_task = bg::ValueHolder::CreateConst(&task_info, sizeof(rtFftsPlusTaskInfo_t));
  uint32_t val = 4;
  bg::ValueHolderPtr thread_dim = bg::ValueHolder::CreateConst(&val, sizeof(val));
  bg::ValueHolderPtr window_size = bg::ValueHolder::CreateConst(&val, sizeof(val));

  auto add_node = graph->FindNode("mg");
  auto add_desc = add_node->GetOpDesc();
  (void)ge::AttrUtils::SetInt(add_node->GetOpDesc(), bg::kMaxTilingSize, 50);
  CreateNodeParam(add_node, global_data);
  ASSERT_NE(node_para_, nullptr);
  auto ffts_mem_alloctor = bg::CreateFftsMemAllocator(window_size, global_data);
  SkipCtxRecord skip_ctx;
  auto skip_holder = bg::ValueHolder::CreateConst(&skip_ctx, sizeof(skip_ctx));
  FFTSLowerInput add_input = {{data0_ret.out_shapes[0], data1_ret.out_shapes[0], data2_ret.out_shapes[0]},
                            {data0_ret.out_addrs[0], data1_ret.out_addrs[0], data2_ret.out_addrs[0]}, {0, 0, 0},
                            &global_data, ffts_task, thread_dim, window_size, node_para_, ffts_mem_alloctor,
                            tune::FFTSNodeThreadV2, skip_holder};

  std::vector<uint32_t> input_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kInputTensorIndexs, input_tensor_indexes);
  std::vector<uint32_t> output_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kOutputTensorIndexs, output_tensor_indexes);
  string compile_info_key = "compile_info_key";
  string compile_info_json = "{\"_workspace_size_list\":[]}";
  std::vector<char> test_bin(64, '\0');
  ge::TBEKernelPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  add_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(add_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
  add_desc->SetExtAttr(kFtfsSubGraphOutputsIndex, std::set<int32_t>{0});
  AttrUtils::SetBool(add_desc, "_kernel_list_first_name", true);
  AttrUtils::SetBool(add_desc, "reference", true);

  auto input_desc = add_desc->GetInputDesc(0);
  input_desc.SetRefPortByIndex({0});
  input_desc.SetName("input_ref_name");
  add_desc->UpdateInputDesc(0, input_desc);
  auto output_desc = add_desc->GetOutputDesc(static_cast<uint32_t>(0));
  output_desc.SetName("input_ref_name");
  add_desc->UpdateOutputDesc(static_cast<uint32_t>(0), output_desc);
  add_desc->impl_->input_name_idx_["input_ref_name"] = 0;
  add_desc->impl_->output_name_idx_["input_ref_name"] = 0;
  HistoryMemInfoPtr history_mem_info_ptr = nullptr;
  GE_MAKE_SHARED(history_mem_info_ptr = std::make_shared<HistoryMemInfo>(), ASSERT_TRUE(false));
  HistoryMemInfoPtr *history_mem_info_ptr_ptr = &history_mem_info_ptr;
  add_desc->SetExtAttr(kFftsMemAllocVecHolder, *history_mem_info_ptr_ptr);

  std::vector<uint32_t> ctx_id_vec {1};
  ge::AttrUtils::SetListInt(add_desc, "invalidate_idx", ctx_id_vec);
  std::vector<std::vector<int64_t>> ctx_id_vv{{1}, {2}, {3}, {4}};
  ge::AttrUtils::SetListListInt(add_desc, "_invalid_ctx_id_list", ctx_id_vv);
  std::vector<uint32_t> mem_pool_types {0, 1};
  add_desc->SetExtAttr(kFtfsMemoryPoolType, mem_pool_types);
  (void)ge::AttrUtils::SetBool(add_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetStr(add_desc, ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIC);
  auto add_ret = LoweringFFTSAiCoreNode(add_node, add_input);
  ASSERT_TRUE(add_ret.result.IsSuccess());
  ASSERT_EQ(add_ret.out_addrs.size(), 2);
  ASSERT_EQ(add_ret.out_shapes.size(), 2);
}

TEST_F(FFTSAicoreNodeConverterUT, memory_ffts_cmo_reuse_no_attr) {
  auto graph = ShareGraph::BuildMinimumGradAndAddGraph();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).FakeWithHandleAiCore("MinimumGrad", false).Build();
  bg::LowerConstDataNode(global_data);
  LowerInput data_input = {{}, {}, &global_data};

  auto data0_ret = LoweringDataNode(graph->FindNode("data0"), data_input);
  auto data1_ret = LoweringDataNode(graph->FindNode("data1"), data_input);
  auto data2_ret = LoweringDataNode(graph->FindNode("data2"), data_input);

  ASSERT_TRUE(data0_ret.result.IsSuccess());
  ASSERT_TRUE(data1_ret.result.IsSuccess());
  ASSERT_TRUE(data2_ret.result.IsSuccess());
  rtFftsPlusTaskInfo_t task_info;
  bg::ValueHolderPtr ffts_task = bg::ValueHolder::CreateConst(&task_info, sizeof(rtFftsPlusTaskInfo_t));
  uint32_t val = 4;
  bg::ValueHolderPtr thread_dim = bg::ValueHolder::CreateConst(&val, sizeof(val));
  bg::ValueHolderPtr window_size = bg::ValueHolder::CreateConst(&val, sizeof(val));

  auto add_node = graph->FindNode("mg");
  auto add_desc = add_node->GetOpDesc();
  (void)ge::AttrUtils::SetInt(add_node->GetOpDesc(), bg::kMaxTilingSize, 50);
  CreateNodeParam(add_node, global_data);
  ASSERT_NE(node_para_, nullptr);
  auto ffts_mem_alloctor = bg::CreateFftsMemAllocator(window_size, global_data);
  SkipCtxRecord skip_ctx;
  auto skip_holder = bg::ValueHolder::CreateConst(&skip_ctx, sizeof(skip_ctx));
  FFTSLowerInput add_input = {{data0_ret.out_shapes[0], data1_ret.out_shapes[0], data2_ret.out_shapes[0]},
                            {data0_ret.out_addrs[0], data1_ret.out_addrs[0], data2_ret.out_addrs[0]}, {0, 0, 0},
                            &global_data, ffts_task, thread_dim, window_size, node_para_, ffts_mem_alloctor,
                            tune::FFTSNodeThreadV2, skip_holder};

  std::vector<uint32_t> input_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kInputTensorIndexs, input_tensor_indexes);
  std::vector<uint32_t> output_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kOutputTensorIndexs, output_tensor_indexes);
  string compile_info_key = "compile_info_key";
  string compile_info_json = "{\"_workspace_size_list\":[]}";
  std::vector<char> test_bin(64, '\0');
  ge::TBEKernelPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  add_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(add_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
  add_desc->SetExtAttr(kFtfsSubGraphOutputsIndex, std::set<int32_t>{0});
  AttrUtils::SetBool(add_desc, "_kernel_list_first_name", true);
  AttrUtils::SetBool(add_desc, "reference", true);

  auto input_desc = add_desc->GetInputDesc(0);
  input_desc.SetRefPortByIndex({0});
  input_desc.SetName("input_ref_name");
  add_desc->UpdateInputDesc(0, input_desc);
  auto output_desc = add_desc->GetOutputDesc(static_cast<uint32_t>(0));
  output_desc.SetName("input_ref_name");
  add_desc->UpdateOutputDesc(static_cast<uint32_t>(0), output_desc);
  add_desc->impl_->input_name_idx_["input_ref_name"] = 0;
  add_desc->impl_->output_name_idx_["input_ref_name"] = 0;
  HistoryMemInfoPtr history_mem_info_ptr = nullptr;
  HistoryMemInfoPtr *history_mem_info_ptr_ptr = &history_mem_info_ptr;
  add_desc->SetExtAttr(kFftsMemAllocVecHolder, *history_mem_info_ptr_ptr);

  std::vector<uint32_t> ctx_id_vec {1};
  ge::AttrUtils::SetListInt(add_desc, "invalidate_idx", ctx_id_vec);
  std::vector<std::vector<int64_t>> ctx_id_vv{{1}, {2}, {3}, {4}};
  ge::AttrUtils::SetListListInt(add_desc, "_invalid_ctx_id_list", ctx_id_vv);
  std::vector<uint32_t> mem_pool_types {0, 1};
  add_desc->SetExtAttr(kFtfsMemoryPoolType, mem_pool_types);
  (void)ge::AttrUtils::SetBool(add_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetStr(add_desc, ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIC);
  auto add_ret = LoweringFFTSAiCoreNode(add_node, add_input);
  ASSERT_TRUE(add_ret.result.IsSuccess());
  ASSERT_EQ(add_ret.out_addrs.size(), 2);
  ASSERT_EQ(add_ret.out_shapes.size(), 2);
}

TEST_F(FFTSAicoreNodeConverterUT, memory_ffts_cmo_reuse_no_ctx_id) {
  auto graph = ShareGraph::BuildMinimumGradAndAddGraph();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).FakeWithHandleAiCore("MinimumGrad", false).Build();
  bg::LowerConstDataNode(global_data);
  LowerInput data_input = {{}, {}, &global_data};

  auto data0_ret = LoweringDataNode(graph->FindNode("data0"), data_input);
  auto data1_ret = LoweringDataNode(graph->FindNode("data1"), data_input);
  auto data2_ret = LoweringDataNode(graph->FindNode("data2"), data_input);

  ASSERT_TRUE(data0_ret.result.IsSuccess());
  ASSERT_TRUE(data1_ret.result.IsSuccess());
  ASSERT_TRUE(data2_ret.result.IsSuccess());
  rtFftsPlusTaskInfo_t task_info;
  bg::ValueHolderPtr ffts_task = bg::ValueHolder::CreateConst(&task_info, sizeof(rtFftsPlusTaskInfo_t));
  uint32_t val = 4;
  bg::ValueHolderPtr thread_dim = bg::ValueHolder::CreateConst(&val, sizeof(val));
  bg::ValueHolderPtr window_size = bg::ValueHolder::CreateConst(&val, sizeof(val));

  auto add_node = graph->FindNode("mg");
  auto add_desc = add_node->GetOpDesc();
  (void)ge::AttrUtils::SetInt(add_node->GetOpDesc(), bg::kMaxTilingSize, 50);
  CreateNodeParam(add_node, global_data);
  ASSERT_NE(node_para_, nullptr);
  auto ffts_mem_alloctor = bg::CreateFftsMemAllocator(window_size, global_data);
  SkipCtxRecord skip_ctx;
  auto skip_holder = bg::ValueHolder::CreateConst(&skip_ctx, sizeof(skip_ctx));
  FFTSLowerInput add_input = {{data0_ret.out_shapes[0], data1_ret.out_shapes[0], data2_ret.out_shapes[0]},
                            {data0_ret.out_addrs[0], data1_ret.out_addrs[0], data2_ret.out_addrs[0]}, {0, 0, 0},
                            &global_data, ffts_task, thread_dim, window_size, node_para_, ffts_mem_alloctor,
                            tune::FFTSNodeThreadV2, skip_holder};

  std::vector<uint32_t> input_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kInputTensorIndexs, input_tensor_indexes);
  std::vector<uint32_t> output_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kOutputTensorIndexs, output_tensor_indexes);
  string compile_info_key = "compile_info_key";
  string compile_info_json = "{\"_workspace_size_list\":[]}";
  std::vector<char> test_bin(64, '\0');
  ge::TBEKernelPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  add_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(add_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
  add_desc->SetExtAttr(kFtfsSubGraphOutputsIndex, std::set<int32_t>{0});
  AttrUtils::SetBool(add_desc, "_kernel_list_first_name", true);
  AttrUtils::SetBool(add_desc, "reference", true);

  auto input_desc = add_desc->GetInputDesc(0);
  input_desc.SetRefPortByIndex({0});
  input_desc.SetName("input_ref_name");
  add_desc->UpdateInputDesc(0, input_desc);
  auto output_desc = add_desc->GetOutputDesc(static_cast<uint32_t>(0));
  output_desc.SetName("input_ref_name");
  add_desc->UpdateOutputDesc(static_cast<uint32_t>(0), output_desc);
  add_desc->impl_->input_name_idx_["input_ref_name"] = 0;
  add_desc->impl_->output_name_idx_["input_ref_name"] = 0;
  HistoryMemInfoPtr history_mem_info_ptr = nullptr;
  GE_MAKE_SHARED(history_mem_info_ptr = std::make_shared<HistoryMemInfo>(), ASSERT_TRUE(false));
  HistoryMemInfoPtr *history_mem_info_ptr_ptr = &history_mem_info_ptr;
  add_desc->SetExtAttr(kFftsMemAllocVecHolder, *history_mem_info_ptr_ptr);

  std::vector<uint32_t> ctx_id_vec {1};
  ge::AttrUtils::SetListInt(add_desc, "invalidate_idx", ctx_id_vec);
  std::vector<uint32_t> mem_pool_types {0, 1};
  add_desc->SetExtAttr(kFtfsMemoryPoolType, mem_pool_types);
  (void)ge::AttrUtils::SetBool(add_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetStr(add_desc, ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIC);
  auto add_ret = LoweringFFTSAiCoreNode(add_node, add_input);
  ASSERT_TRUE(add_ret.result.IsSuccess());
  ASSERT_EQ(add_ret.out_addrs.size(), 2);
  ASSERT_EQ(add_ret.out_shapes.size(), 2);
}


TEST_F(FFTSAicoreNodeConverterUT, memory_ffts_cmo_reuse_no_ffts_mem) {
  auto graph = ShareGraph::BuildMinimumGradAndAddGraph();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).FakeWithHandleAiCore("MinimumGrad", false).Build();
  bg::LowerConstDataNode(global_data);
  LowerInput data_input = {{}, {}, &global_data};

  auto data0_ret = LoweringDataNode(graph->FindNode("data0"), data_input);
  auto data1_ret = LoweringDataNode(graph->FindNode("data1"), data_input);
  auto data2_ret = LoweringDataNode(graph->FindNode("data2"), data_input);

  ASSERT_TRUE(data0_ret.result.IsSuccess());
  ASSERT_TRUE(data1_ret.result.IsSuccess());
  ASSERT_TRUE(data2_ret.result.IsSuccess());
  rtFftsPlusTaskInfo_t task_info;
  bg::ValueHolderPtr ffts_task = bg::ValueHolder::CreateConst(&task_info, sizeof(rtFftsPlusTaskInfo_t));
  uint32_t val = 4;
  bg::ValueHolderPtr thread_dim = bg::ValueHolder::CreateConst(&val, sizeof(val));
  bg::ValueHolderPtr window_size = bg::ValueHolder::CreateConst(&val, sizeof(val));

  auto add_node = graph->FindNode("mg");
  auto add_desc = add_node->GetOpDesc();
  (void)ge::AttrUtils::SetInt(add_node->GetOpDesc(), bg::kMaxTilingSize, 50);
  CreateNodeParam(add_node, global_data);
  ASSERT_NE(node_para_, nullptr);
  auto ffts_mem_alloctor = bg::CreateFftsMemAllocator(window_size, global_data);
  SkipCtxRecord skip_ctx;
  auto skip_holder = bg::ValueHolder::CreateConst(&skip_ctx, sizeof(skip_ctx));
  FFTSLowerInput add_input = {{data0_ret.out_shapes[0], data1_ret.out_shapes[0], data2_ret.out_shapes[0]},
                            {data0_ret.out_addrs[0], data1_ret.out_addrs[0], data2_ret.out_addrs[0]}, {0, 0, 0},
                            &global_data, ffts_task, thread_dim, window_size, node_para_, ffts_mem_alloctor,
                            tune::FFTSNodeThreadV2, skip_holder};

  std::vector<uint32_t> input_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kInputTensorIndexs, input_tensor_indexes);
  std::vector<uint32_t> output_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kOutputTensorIndexs, output_tensor_indexes);
  string compile_info_key = "compile_info_key";
  string compile_info_json = "{\"_workspace_size_list\":[]}";
  std::vector<char> test_bin(64, '\0');
  ge::TBEKernelPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  add_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(add_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
  add_desc->SetExtAttr(kFtfsSubGraphOutputsIndex, std::set<int32_t>{0});
  AttrUtils::SetBool(add_desc, "_kernel_list_first_name", true);
  AttrUtils::SetBool(add_desc, "reference", true);

  auto input_desc = add_desc->GetInputDesc(0);
  input_desc.SetRefPortByIndex({0});
  input_desc.SetName("input_ref_name");
  add_desc->UpdateInputDesc(0, input_desc);
  auto output_desc = add_desc->GetOutputDesc(static_cast<uint32_t>(0));
  output_desc.SetName("input_ref_name");
  add_desc->UpdateOutputDesc(static_cast<uint32_t>(0), output_desc);
  add_desc->impl_->input_name_idx_["input_ref_name"] = 0;
  add_desc->impl_->output_name_idx_["input_ref_name"] = 0;
  HistoryMemInfoPtr history_mem_info_ptr = nullptr;
  GE_MAKE_SHARED(history_mem_info_ptr = std::make_shared<HistoryMemInfo>(), ASSERT_TRUE(false));
  HistoryMemInfoPtr *history_mem_info_ptr_ptr = &history_mem_info_ptr;
  add_desc->SetExtAttr(kFftsMemAllocVecHolder, *history_mem_info_ptr_ptr);

  std::vector<uint32_t> ctx_id_vec {0};
  ge::AttrUtils::SetListInt(add_desc, "invalidate_idx", ctx_id_vec);
  std::vector<std::vector<int64_t>> ctx_id_vv{{1}, {2}, {3}, {4}};
  ge::AttrUtils::SetListListInt(add_desc, "_invalid_ctx_id_list", ctx_id_vv);
  std::vector<uint32_t> mem_pool_types {0, 1};
  add_desc->SetExtAttr(kFtfsMemoryPoolType, mem_pool_types);
  (void)ge::AttrUtils::SetBool(add_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetStr(add_desc, ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIC);
  std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 100}, {1, 100}, {1, 100}, {1, 100}};
  for (auto &output_tensor : add_node->GetOpDesc()->GetAllOutputsDescPtr()) {
    output_tensor->SetShapeRange(shape_range);
  }
  auto add_ret = LoweringFFTSAiCoreNode(add_node, add_input);
  ASSERT_TRUE(add_ret.result.IsSuccess());
  ASSERT_EQ(add_ret.out_addrs.size(), 2);
  ASSERT_EQ(add_ret.out_shapes.size(), 2);
}

TEST_F(FFTSAicoreNodeConverterUT, memory_ffts_rt2_alloc_workspace_size_2) {
  auto graph = ShareGraph::AicoreGraph();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).FakeWithHandleAiCore("Add", false).Build();
  bg::LowerConstDataNode(global_data);
  LowerInput data_input = {{}, {}, &global_data};

  auto data1_ret = LoweringDataNode(graph->FindNode("data1"), data_input);
  auto data2_ret = LoweringDataNode(graph->FindNode("data2"), data_input);
  ASSERT_TRUE(data1_ret.result.IsSuccess());
  ASSERT_TRUE(data2_ret.result.IsSuccess());
  rtFftsPlusTaskInfo_t task_info;
  bg::ValueHolderPtr ffts_task = bg::ValueHolder::CreateConst(&task_info, sizeof(rtFftsPlusTaskInfo_t));
  uint32_t val = 44;
  bg::ValueHolderPtr thread_dim = bg::ValueHolder::CreateConst(&val, sizeof(val));
  bg::ValueHolderPtr window_size = bg::ValueHolder::CreateConst(&val, sizeof(val));

  auto add_node = graph->FindNode("add1");
  auto add_desc = add_node->GetOpDesc();
  (void)ge::AttrUtils::SetInt(add_node->GetOpDesc(), bg::kMaxTilingSize, 50);
  CreateNodeParam(add_node, global_data);
  ASSERT_NE(node_para_, nullptr);
  auto ffts_mem_alloctor = bg::CreateFftsMemAllocator(window_size, global_data);
  SkipCtxRecord skip_ctx;
  auto skip_holder = bg::ValueHolder::CreateConst(&skip_ctx, sizeof(skip_ctx));
  FFTSLowerInput add_input = {{data1_ret.out_shapes[0], data2_ret.out_shapes[0]},
                            {data1_ret.out_addrs[0], data2_ret.out_addrs[0]}, {0, 0},
                            &global_data, ffts_task, thread_dim, window_size, node_para_, ffts_mem_alloctor,
                            tune::FFTSNodeThreadV2, skip_holder};

  std::vector<uint32_t> input_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kInputTensorIndexs, input_tensor_indexes);
  std::vector<uint32_t> output_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_node->GetOpDesc(), ge::kOutputTensorIndexs, output_tensor_indexes);
  string compile_info_key = "compile_info_key";
  string compile_info_json = "{\"_workspace_size_list\":[]}";
  std::vector<char> test_bin(64, '\0');
  ge::TBEKernelPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  add_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(add_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
  AttrUtils::SetBool(add_desc, "_kernel_list_first_name", true);
  HistoryMemInfoPtr history_mem_info_ptr = nullptr;
  GE_MAKE_SHARED(history_mem_info_ptr = std::make_shared<HistoryMemInfo>(), ASSERT_TRUE(false));
  HistoryMemInfoPtr *history_mem_info_ptr_ptr = &history_mem_info_ptr;
  add_desc->SetExtAttr(kFftsMemAllocVecHolder, *history_mem_info_ptr_ptr);
  (void)ge::AttrUtils::SetBool(add_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetStr(add_desc, ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIC);
  auto add_ret = LoweringFFTSAiCoreNode(graph->FindNode("add1"), add_input);
  ASSERT_TRUE(add_ret.result.IsSuccess());
  ASSERT_EQ(add_ret.out_addrs.size(), 1);
  ASSERT_EQ(add_ret.out_shapes.size(), 1);
  ASSERT_EQ(add_ret.order_holders.size(), 1);

  auto exe_graph = add_ret.out_addrs[0]->GetFastNode()->GetExtendInfo()->GetOwnerGraphBarePtr();
  ASSERT_NE(exe_graph, nullptr);
  // graph compare

  auto node = ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph, "FFTSUpdateAICoreArgs");
  ASSERT_NE(node, nullptr);

  auto execute_graph = bg::ValueHolder::PopGraphFrame(ConvertDevMemValueHoldersToValueHolders(add_ret.out_addrs), add_ret.order_holders)->GetExecuteGraph();
  ASSERT_NE(execute_graph, nullptr);
  DumpGraph(execute_graph.get(), "GeneralAiCoreExe");
}

TEST_F(FFTSAicoreNodeConverterUT, ConstructUbFusionNodeInferShapeOk) {
  auto graph = BuildGraphWithUBfusion();
  auto ub_fusion_node = graph->FindNode("conv2d_fused");

  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).FakeWithHandleAiCore("Conv2d", false).Build();
  bg::LowerConstDataNode(global_data);
  LowerInput data_input = {{}, {}, &global_data};
  auto data_a_ret = LoweringDataNode(graph->FindNode("data_a"), data_input);
  ASSERT_TRUE(data_a_ret.result.IsSuccess());
  ASSERT_EQ(data_a_ret.out_shapes.size(), 1);

  rtFftsPlusTaskInfo_t task_info;
  bg::ValueHolderPtr ffts_task = bg::ValueHolder::CreateConst(&task_info, sizeof(rtFftsPlusTaskInfo_t));
  uint32_t val = 44;
  bg::ValueHolderPtr thread_dim = bg::ValueHolder::CreateConst(&val, sizeof(val));
  bg::ValueHolderPtr window_size = bg::ValueHolder::CreateConst(&val, sizeof(val));

  (void)ge::AttrUtils::SetInt(ub_fusion_node->GetOpDesc(), bg::kMaxTilingSize, 50);
  CreateNodeParam(ub_fusion_node, global_data);
  ASSERT_NE(node_para_, nullptr);
  auto ffts_mem_alloctor = bg::CreateFftsMemAllocator(window_size, global_data);
  SkipCtxRecord skip_ctx;
  auto skip_holder = bg::ValueHolder::CreateConst(&skip_ctx, sizeof(skip_ctx));
  FFTSLowerInput conv2d_input = {{data_a_ret.out_shapes[0]},
                                 {data_a_ret.out_addrs[0]},
                                 {0, 0},
                                 &global_data,
                                 ffts_task,
                                 thread_dim,
                                 window_size,
                                 node_para_,
                                 ffts_mem_alloctor,
                                 tune::FFTSNodeThreadV2, skip_holder};

  auto node_desc = ub_fusion_node->GetOpDesc();
  std::vector<uint32_t> input_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(node_desc, ge::kInputTensorIndexs, input_tensor_indexes);
  std::vector<uint32_t> output_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(node_desc, ge::kOutputTensorIndexs, output_tensor_indexes);
  (void)ge::AttrUtils::SetInt(node_desc, bg::kMaxTilingSize, 50);
  string compile_info_key = "compile_info_key";
  string compile_info_json = "{\"_workspace_size_list\":[]}";
  std::vector<char> test_bin(64, '\0');
  ge::TBEKernelPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  (void)ge::AttrUtils::SetStr(node_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(node_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  node_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(node_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
  AttrUtils::SetBool(node_desc, "_kernel_list_first_name", true);
  HistoryMemInfoPtr history_mem_info_ptr = nullptr;
  GE_MAKE_SHARED(history_mem_info_ptr = std::make_shared<HistoryMemInfo>(), ASSERT_TRUE(false));
  HistoryMemInfoPtr *history_mem_info_ptr_ptr = &history_mem_info_ptr;
  node_desc->SetExtAttr(kFftsMemAllocVecHolder, *history_mem_info_ptr_ptr);
  (void)ge::AttrUtils::SetBool(node_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetStr(node_desc, ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIC);
  auto conv_ret = LoweringFFTSAiCoreNode(ub_fusion_node, conv2d_input);
  ASSERT_TRUE(conv_ret.result.IsSuccess());
  ASSERT_EQ(conv_ret.out_addrs.size(), 1);
  ASSERT_EQ(conv_ret.out_shapes.size(), 1);
  ASSERT_EQ(conv_ret.order_holders.size(), 1);

  auto exe_graph = conv_ret.out_addrs[0]->GetFastNode()->GetExtendInfo()->GetOwnerGraphBarePtr();
  ASSERT_NE(exe_graph, nullptr);
  auto conv_tiling = ge::ExecuteGraphUtils::FindFirstNodeMatchType(exe_graph, "TilingLegacy");
  ASSERT_NE(conv_tiling, nullptr);
  auto relu_infershape = conv_tiling->GetInDataNodes().at(1);
  // check relu infershape as input of conv_tiling.
  // which mean conv2d is unfold as conv2d->relu
  ASSERT_EQ(relu_infershape->GetType(), "UpdateFFTSTilingShape");
}

TEST_F(FFTSAicoreNodeConverterUT, ConvertAbnormalAicoreNode) {
  auto graph = ShareGraph::AicoreNoCompileResultGraph();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).FakeWithHandleAiCore("Add", false).Build();
  bg::LowerConstDataNode(global_data);
  LowerInput data_input = {{}, {}, &global_data};

  auto data1_ret = LoweringDataNode(graph->FindNode("data1"), data_input);
  auto data2_ret = LoweringDataNode(graph->FindNode("data2"), data_input);
  ASSERT_TRUE(data1_ret.result.IsSuccess());
  ASSERT_TRUE(data2_ret.result.IsSuccess());

  rtFftsPlusTaskInfo_t task_info;
  bg::ValueHolderPtr ffts_task = bg::ValueHolder::CreateConst(&task_info, sizeof(rtFftsPlusTaskInfo_t));
  uint32_t val = 44;
  bg::ValueHolderPtr thread_dim = bg::ValueHolder::CreateConst(&val, sizeof(val));
  bg::ValueHolderPtr window_size = bg::ValueHolder::CreateConst(&val, sizeof(val));

  auto add_node = graph->FindNode("add1");
  auto add_desc = add_node->GetOpDesc();
  (void)ge::AttrUtils::SetInt(add_node->GetOpDesc(), bg::kMaxTilingSize, 50);
  CreateNodeParam(add_node, global_data);
  ASSERT_NE(node_para_, nullptr);
  auto ffts_mem_alloctor = bg::CreateFftsMemAllocator(window_size, global_data);
  SkipCtxRecord skip_ctx;
  auto skip_holder = bg::ValueHolder::CreateConst(&skip_ctx, sizeof(skip_ctx));
  FFTSLowerInput add_input = {{data1_ret.out_shapes[0], data2_ret.out_shapes[0]},
                              {data1_ret.out_addrs[0], data2_ret.out_addrs[0]},
                              {0, 0},
                              &global_data,
                              ffts_task,
                              thread_dim,
                              window_size,
                              node_para_,
                              ffts_mem_alloctor,
                              tune::FFTSNodeThreadV2, skip_holder};

  string compile_info_key = "compile_info_key";
  string compile_info_json = "{\"_workspace_size_list\":[]}";
  std::vector<char> test_bin(64, '\0');
  ge::TBEKernelPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  add_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  HistoryMemInfoPtr history_mem_info_ptr = nullptr;
  GE_MAKE_SHARED(history_mem_info_ptr = std::make_shared<HistoryMemInfo>(), ASSERT_TRUE(false));
  HistoryMemInfoPtr *history_mem_info_ptr_ptr = &history_mem_info_ptr;
  add_desc->SetExtAttr(kFftsMemAllocVecHolder, *history_mem_info_ptr_ptr);
  add_input.task_info = nullptr;
  (void)ge::AttrUtils::SetBool(add_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetStr(add_desc, ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIC);
  auto add_ret = LoweringFFTSAiCoreNode(add_node, add_input);
  ASSERT_FALSE(add_ret.result.IsSuccess());

  add_input.task_info = ffts_task;
  add_ret = LoweringFFTSAiCoreNode(add_node, add_input);
  ASSERT_FALSE(add_ret.result.IsSuccess());

  std::vector<uint32_t> input_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_desc, ge::kInputTensorIndexs, input_tensor_indexes);
  std::vector<uint32_t> output_tensor_indexes;
  (void)ge::AttrUtils::SetListInt(add_desc, ge::kOutputTensorIndexs, output_tensor_indexes);
  add_ret = LoweringFFTSAiCoreNode(add_node, add_input);
  ASSERT_FALSE(add_ret.result.IsSuccess());

  (void)ge::AttrUtils::SetInt(add_desc, bg::kMaxTilingSize, 50);
  add_ret = LoweringFFTSAiCoreNode(add_node, add_input);
  ASSERT_FALSE(add_ret.result.IsSuccess());

  (void)ge::AttrUtils::SetStr(add_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
  AttrUtils::SetBool(add_desc, "_kernel_list_first_name", true);
  add_ret = LoweringFFTSAiCoreNode(add_node, add_input);
  ASSERT_TRUE(add_ret.result.IsSuccess());
}

// test sink ffts static bin
TEST_F(FFTSAicoreNodeConverterUT, SinkBinForFFTSAicoreTest) {
  auto graph = ShareGraph::AicoreNoCompileResultGraph();
  auto add_node = graph->FindNode("add1");
  auto add_desc = add_node->GetOpDesc();
  string compile_info_key = "compile_info_key";
  string compile_info_json = "{\"_workspace_size_list\":[]}";
  std::vector<char> test_bin(64, '\0');
  ge::TBEKernelPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  add_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(add_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AICUBE");
  std::vector<bg::ValueHolderPtr> tiling_ret;
  auto ret = SinkBinForFFTSAicore(add_node, tiling_ret);
  ASSERT_NE(ret, nullptr);
}
// test sink ffts auto static bin
TEST_F(FFTSAicoreNodeConverterUT, SinkBinForFFTSAutoAicoreTest) {
  auto graph = ShareGraph::AicoreNoCompileResultGraph();
  auto add_node = graph->FindNode("add1");
  auto add_desc = add_node->GetOpDesc();
  std::vector<std::string> c_magic_vec = {"RT_DEV_BINARY_MAGIC_ELF_AICUBE", "RT_DEV_BINARY_MAGIC_ELF_AIVEC"};
  (void)ge::AttrUtils::SetListStr(add_desc, ge::TVM_ATTR_NAME_THREAD_MAGIC, c_magic_vec);
  std::vector<char> test_bin(64, '\0');
  ge::OpKernelBinPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  std::vector<ge::OpKernelBinPtr> kernel_bin_ptr_vec = {test_kernel, test_kernel};
  add_desc->SetExtAttr(ge::OP_EXTATTR_NAME_THREAD_TBE_KERNEL, kernel_bin_ptr_vec);
  std::vector<std::string> tbe_kernel_name_vec = {"kernel", "kernel"};
  std::vector<std::string> meta_data_vec = {"magic", "magic"};
  (void)ge::AttrUtils::SetListStr(add_desc, ge::ATTR_NAME_THREAD_TBE_KERNEL_NAME, tbe_kernel_name_vec);
  (void)ge::AttrUtils::SetListStr(add_desc, ge::TVM_ATTR_NAME_THREAD_METADATA, meta_data_vec);
  auto ret = SinkFFTSStaAutoNodeBin(add_node);
  ASSERT_NE(ret, nullptr);

  std::vector<std::string> tmp_magic_vec = {"RT_DEV_BINARY_MAGIC_ELF_AICUBE"};
  (void)ge::AttrUtils::SetListStr(add_desc, ge::TVM_ATTR_NAME_THREAD_MAGIC, tmp_magic_vec);
  ASSERT_EQ(SinkFFTSStaAutoNodeBin(add_node), nullptr);
  (void)ge::AttrUtils::SetListStr(add_desc, ge::TVM_ATTR_NAME_THREAD_MAGIC, c_magic_vec);

   tmp_magic_vec = {"RT_DEV_BINARY_MAGIC_ELF_AICUBE", "NON_MAGIC"};
  (void)ge::AttrUtils::SetListStr(add_desc, ge::TVM_ATTR_NAME_THREAD_MAGIC, tmp_magic_vec);
  ASSERT_EQ(SinkFFTSStaAutoNodeBin(add_node), nullptr);
  (void)ge::AttrUtils::SetListStr(add_desc, ge::TVM_ATTR_NAME_THREAD_MAGIC, c_magic_vec);

  std::vector<ge::OpKernelBinPtr> tmp_kernel_vec = {nullptr, test_kernel};
  add_desc->SetExtAttr(ge::OP_EXTATTR_NAME_THREAD_TBE_KERNEL, tmp_kernel_vec);
  ASSERT_EQ(SinkFFTSStaAutoNodeBin(add_node), nullptr);
  add_desc->SetExtAttr(ge::OP_EXTATTR_NAME_THREAD_TBE_KERNEL, kernel_bin_ptr_vec);

  std::vector<std::string> tmp_kernel_name_vec = {"kernel"};
  (void)ge::AttrUtils::SetListStr(add_desc, ge::ATTR_NAME_THREAD_TBE_KERNEL_NAME, tmp_kernel_name_vec);
  ASSERT_EQ(SinkFFTSStaAutoNodeBin(add_node), nullptr);
  (void)ge::AttrUtils::SetListStr(add_desc, ge::ATTR_NAME_THREAD_TBE_KERNEL_NAME, tbe_kernel_name_vec);
}

// test sink ffts atomic bin
TEST_F(FFTSAicoreNodeConverterUT, SinkBinForFFTSAtomicTest) {
  auto graph = ShareGraph::AicoreNoCompileResultGraph();
  auto add_node = graph->FindNode("add1");
  auto add_desc = add_node->GetOpDesc();
  string compile_info_key = "compile_info_key";
  string compile_info_json = "{\"_workspace_size_list\":[]}";
  std::vector<char> test_bin(64, '\0');
  ge::TBEKernelPtr test_kernel = MakeShared<ge::OpKernelBin>("sgt/test", std::move(test_bin));
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(add_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  add_desc->SetExtAttr(EXT_ATTR_ATOMIC_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(add_desc, ge::ATOMIC_ATTR_TVM_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AIVEC");
  std::vector<bg::ValueHolderPtr> tiling_ret;
  auto ret = SinkFFTSAtomicBin(add_node);
  ASSERT_NE(ret, nullptr);
}

TEST_F(FFTSAicoreNodeConverterUT, LoweringGraphPostProcTest) {
  const LowerResult *graph_result = nullptr;
  std::vector<bg::ValueHolderPtr> task_ret;
  task_ret.resize(static_cast<size_t>(TaskProcKey::kNUM) - 1);
  const std::vector<bg::ValueHolderPtr> free_vec;
  const std::vector<bg::ValueHolderPtr> alloc_vec;
  ge::Status result = LoweringGraphPostProc(graph_result, task_ret, free_vec, alloc_vec);
  EXPECT_EQ(ge::FAILED, result);
}
}  // namespace gert
