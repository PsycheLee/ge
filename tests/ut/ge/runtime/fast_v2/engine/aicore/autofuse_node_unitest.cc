/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "engine/aicore/converter/autofuse_node_converter.h"
#include "engine/aicore/launch_kernel/rt_kernel_launch_args_ex.h"
#include "engine/node_converter_utils.h"
#include <gtest/gtest.h>
#include "ge_graph_dsl/graph_dsl.h"
#include "engine/gelocal/inputs_converter.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph_builder/value_holder_generator.h"
#include "common/share_graph.h"
#include "faker/global_data_faker.h"
#include "common/bg_test.h"
#include "common/const_data_helper.h"
#include "graph/utils/graph_dump_utils.h"
#include <iostream>
#include "engine/aicore/kernel/autofuse_op_kernel.h"
#include "exe_graph/lowering/kernel_run_context_builder.h"
#include "op_stub/autofuse_impl/autofuse_stub.h"
#include "faker/kernel_run_context_facker.h"
#include "platform/platform_infos_def.h"
#include "kernel/common_kernel_impl/tiling.h"
#include "stub/gert_runtime_stub.h"


extern std::string g_qos_manager_stub_mock;

using namespace ge;
using namespace gert::bg;

namespace gert {
namespace kernel {
std::vector<std::string> InferShapeKernelTrace(const KernelContext *context);
}
namespace {
std::string GetAutofuseSoPath() {
  std::string cmake_binary_path = CMAKE_BINARY_DIR;
  return cmake_binary_path + "/tests/depends/op_stub/libautofuse_stub.so";
}

ge::ComputeGraphPtr BuildAutofuseGraph() {
  auto graph = ShareGraph::AutoFuseNodeGraph();
  (void)ge::AttrUtils::SetInt(graph, "_all_symbol_num", 16);
  auto fused_graph_node = graph->FindNode("fused_graph");
  auto fused_graph_node1 = graph->FindNode("fused_graph1");

  auto autofuse_stub_so = GetAutofuseSoPath();
  std::cout << "bin path: " << autofuse_stub_so << std::endl;
  (void)ge::AttrUtils::SetStr(fused_graph_node->GetOpDesc(), "bin_file_path", autofuse_stub_so);
  (void)ge::AttrUtils::SetStr(fused_graph_node1->GetOpDesc(), "bin_file_path", autofuse_stub_so);

  (void)ge::AttrUtils::SetStr(fused_graph_node->GetOpDesc(), "_symbol_infer_shape_cache_key", "xxxxx");
  (void)ge::AttrUtils::SetStr(fused_graph_node1->GetOpDesc(), "_symbol_infer_shape_cache_key", "xxxxx");

  return graph;
}

using ComputeNodeDesc = RtKernelLaunchArgsEx::ComputeNodeDesc;

void CreateDefaultArgsInfo(ArgsInfosDesc::ArgsInfo *args_info, size_t input_num, size_t output_num) {
  auto node_io_num = input_num + output_num;
  for (size_t idx = 0U; idx < node_io_num; ++idx) {
    int32_t start_index = (idx < input_num) ? idx : (idx - input_num);
    auto arg_type = (idx < input_num) ? ArgsInfosDesc::ArgsInfo::ArgsInfoType::INPUT
                                      : ArgsInfosDesc::ArgsInfo::ArgsInfoType::OUTPUT;
    if (idx == 1) {
      args_info[idx].Init(arg_type, ArgsInfosDesc::ArgsInfo::ArgsInfoFormat::DIRECT_ADDR, -1, 0U);
    } else {
      args_info[idx].Init(arg_type, ArgsInfosDesc::ArgsInfo::ArgsInfoFormat::DIRECT_ADDR, start_index, 1U);
    }
  }
}
std::unique_ptr<uint8_t[]> CreateDefaultArgsInfoDesc(size_t input_num, size_t output_num) {
  const size_t args_info_num = input_num + output_num;
  ArgsInfosDesc::ArgsInfo args_info[args_info_num];
  CreateDefaultArgsInfo(args_info, input_num, output_num);
  size_t total_size = 0U;
  const size_t args_info_size = args_info_num * sizeof(ArgsInfosDesc::ArgsInfo);
  auto args_info_desc_holder = ArgsInfosDesc::Create(args_info_size, total_size);
  auto args_info_desc = reinterpret_cast<ArgsInfosDesc *>(args_info_desc_holder.get());
  if (args_info_size > 0) {
    GELOGD("Copy args info to compute node extended desc mem, size:%lld", args_info_size);
    GE_ASSERT_EOK(memcpy_s(args_info_desc->MutableArgsInfoBase(), args_info_desc->GetArgsInfoSize(), args_info,
                           args_info_size) != EOK);
  }
  args_info_desc->Init(input_num, output_num, input_num, output_num);
  return args_info_desc_holder;
}
}

class AutofuseNodeUT : public bg::BgTestAutoCreate3StageFrame {
 public:

 protected:
  void SetUp() override {
    //BgTest::SetUp();
    BgTestAutoCreate3StageFrame::SetUp();
    g_qos_manager_stub_mock = "";
  }
  void TearDown() override {
    BgTestAutoCreate3StageFrame::TearDown();
    g_qos_manager_stub_mock = "";
  }
};

TEST_F(AutofuseNodeUT, autofuse_convert_test) {
  setenv("ENABLE_TILING_CACHE", "0", 1);
  auto graph = BuildAutofuseGraph();
  auto root_model = GeModelBuilder(graph).BuildGeRootModel();
  auto global_data = GlobalDataFaker(root_model).FakeWithHandleAiCore("AscBackend", false).Build();
  bg::LowerConstDataNode(global_data);
  LowerInput data_input = {{}, {}, &global_data};
  auto fused_graph_node = graph->FindNode("fused_graph");
  auto compile_result = global_data.FindCompiledResult(fused_graph_node);
  ASSERT_NE(compile_result, nullptr);

  auto data0_ret = LoweringDataNode(graph->FindNode("data0"), data_input);
  auto data1_ret = LoweringDataNode(graph->FindNode("data1"), data_input);
  auto data2_ret = LoweringDataNode(graph->FindNode("data2"), data_input);
  auto data3_ret = LoweringDataNode(graph->FindNode("data3"), data_input);
  ASSERT_TRUE(data0_ret.result.IsSuccess());
  ASSERT_TRUE(data1_ret.result.IsSuccess());
  ASSERT_TRUE(data2_ret.result.IsSuccess());
  ASSERT_TRUE(data3_ret.result.IsSuccess());

  LowerInput add_input = {{data0_ret.out_shapes[0], data1_ret.out_shapes[0],
                              data2_ret.out_shapes[0], data3_ret.out_shapes[0]},
                          {data0_ret.out_addrs[0], data1_ret.out_addrs[0],
                              data2_ret.out_addrs[0], data3_ret.out_addrs[0]},
                          &global_data};

  gert::GlobalDumper::GetInstance()->SetEnableFlags(
      gert::BuiltInSubscriberUtil::BuildEnableFlags<gert::DumpType>({gert::DumpType::kExceptionDump}));
  auto autofuse_ret = LoweringAutofuseNode(fused_graph_node, add_input);
  ASSERT_TRUE(autofuse_ret.result.IsSuccess());
  ASSERT_EQ(autofuse_ret.out_addrs.size(), 1);
  ASSERT_EQ(autofuse_ret.out_shapes.size(), 1);
  ASSERT_EQ(autofuse_ret.order_holders.size(), 1);

  // cacheable tiling cache
  setenv("ENABLE_TILING_CACHE", "1", 1);
  auto fused_graph_node1 = graph->FindNode("fused_graph1");
  autofuse_ret = LoweringAutofuseNode(fused_graph_node1, add_input);
  ASSERT_TRUE(autofuse_ret.result.IsSuccess());
  ASSERT_EQ(autofuse_ret.out_addrs.size(), 1);
  ASSERT_EQ(autofuse_ret.out_shapes.size(), 1);
  ASSERT_EQ(autofuse_ret.order_holders.size(), 1);
  unsetenv("ENABLE_TILING_CACHE");

  auto exe_graph = autofuse_ret.out_addrs[0]->GetFastNode()->GetExtendInfo()->GetOwnerGraphBarePtr();
  ASSERT_NE(exe_graph, nullptr);
  // graph compare

  auto execute_graph = bg::ValueHolder::PopGraphFrame(ConvertDevMemValueHoldersToValueHolders(autofuse_ret.out_addrs), autofuse_ret.order_holders)->GetExecuteGraph();
  ASSERT_NE(execute_graph, nullptr);

  size_t sym_tiling_node = 0;
  size_t cacheable_sym_tiling_node = 0;
  size_t pre_tiling_cache_node = 0;
  size_t infer_shape_node = 0;
  for (auto node : execute_graph->GetAllNodes()) {
    auto node_type = node->GetType();
    if (node_type == "SymbolTiling") {
      sym_tiling_node++;
    } else if (node_type == "CacheableSymbolTiling") {
      cacheable_sym_tiling_node++;
    } else if (node_type == "PrepareSymbolTilingCache") {
      pre_tiling_cache_node++;
    } else if (node_type == "InferShape") {
      infer_shape_node++;
    }
  }
  // 两个asc节点一个开起来缓存，一个未开，两个节点infershapekey相同可以merge，所以lowring后以下节点个数都是1个
  ASSERT_EQ(sym_tiling_node, 1);
  ASSERT_EQ(cacheable_sym_tiling_node, 1);
  ASSERT_EQ(pre_tiling_cache_node, 1);
  ASSERT_EQ(infer_shape_node, 1);
  DumpGraph(execute_graph.get(), "GeneralAutofuseExe");
  gert::GlobalDumper::GetInstance()->SetEnableFlags(0UL);
}


TEST_F(AutofuseNodeUT, autofuse_opkernel_test) {
  GertRuntimeStub stub;
  stub.GetSlogStub().SetLevelInfo();

  // dlopenso
  auto graph = BuildAutofuseGraph();
  auto op_desc = graph->FindNode("fused_graph")->GetOpDesc();
  auto autofuse_so_path = GetAutofuseSoPath();
  auto dlopen_kernel_context_holder = gert::KernelRunContextBuilder()
      .Inputs({autofuse_so_path.data()})
      .Outputs({nullptr})
      .Build(op_desc);
  auto dlopen_kernel_context = dlopen_kernel_context_holder.GetKernelContext();
  ASSERT_EQ(kernel::DlopenSoHandles(dlopen_kernel_context), GRAPH_SUCCESS);
  auto autofuse_handle = dlopen_kernel_context->GetOutput(0)->GetValue<void *>();


  // dlopen infershape
  std::string func_name = "InferShape";
  auto func_infershape_context_holder = gert::KernelRunContextBuilder()
      .Inputs({func_name.data(), autofuse_handle})
      .Outputs({nullptr})
      .Build(op_desc);
  auto func_infershape_context = func_infershape_context_holder.GetKernelContext();
  ASSERT_EQ(kernel::DlsymFunctionFromHandles(func_infershape_context), GRAPH_SUCCESS);

  // dlopen TilingFunc
  func_name = "TilingFunc";
  auto func_tilingfunc_context_holder = gert::KernelRunContextBuilder()
      .Inputs({func_name.data(), autofuse_handle})
      .Outputs({nullptr})
      .Build(op_desc);
  auto func_tilingfunc_context = func_tilingfunc_context_holder.GetKernelContext();
  ASSERT_EQ(kernel::DlsymFunctionFromHandles(func_tilingfunc_context), GRAPH_SUCCESS);
  auto func_tilingfunc =  func_tilingfunc_context->GetOutput(0)->GetValue<void *>();

  // dlopeng GetSymbolTilingCacheFunc
  func_name = "GetSymbolTilingCacheKey";
  auto func_getsymtilingcache_context_holder = gert::KernelRunContextBuilder()
      .Inputs({func_name.data(), autofuse_handle})
      .Outputs({nullptr})
      .Build(op_desc);
  auto func_getsymtilingcache_context = func_getsymtilingcache_context_holder.GetKernelContext();
  ASSERT_EQ(kernel::DlsymFunctionFromHandles(func_getsymtilingcache_context), GRAPH_SUCCESS);
  auto func_getsymtilingcache = func_getsymtilingcache_context->GetOutput(0)->GetValue<void *>();

  // autofuse tiling
  gert::Shape shape0({1, 2});
  gert::Shape shape1({1, 2});

  size_t compiled_args_size = 64;
  auto node_desc_holder = malloc(compiled_args_size + sizeof(ComputeNodeDesc));
  auto node_desc = reinterpret_cast<ComputeNodeDesc *>(node_desc_holder);
  *node_desc = {.input_num = 1,
      .output_num = 1,
      .workspace_cap = 8,
      .max_tiling_data = 128,
      .need_shape_buffer = false,
      .need_overflow = false,
      .compiled_args_size = compiled_args_size};
  auto args_info_desc_holder = CreateDefaultArgsInfoDesc(node_desc->input_num, node_desc->output_num);
  auto args_info_desc = reinterpret_cast<ArgsInfosDesc *>(args_info_desc_holder.get());
  auto holder = RtKernelLaunchArgsEx::Create(*node_desc, *args_info_desc);
  ASSERT_NE(holder, nullptr);
  auto args = reinterpret_cast<RtKernelLaunchArgsEx *>(holder.get());
  args->UpdateBaseByTilingSize(100);
  args->GetTilingData().SetDataSize(100);
  args->UpdateBaseArgsSize();

  fe::PlatFormInfos platform_infos;
  std::vector<void *> autofuse_tiling_inputs;
  autofuse_tiling_inputs.push_back(&shape0);
  autofuse_tiling_inputs.push_back(&shape1);
  autofuse_tiling_inputs.push_back(func_tilingfunc);
  autofuse_tiling_inputs.push_back(args);
  autofuse_tiling_inputs.push_back(&platform_infos);
  const auto workspace_size_t = gert::ContinuousVector::Create<size_t>(16);
  auto autofuse_tiling_context_holder = gert::KernelRunContextBuilder()
      .Inputs(autofuse_tiling_inputs)
      .Outputs({nullptr, nullptr, nullptr, nullptr,
                static_cast<void *>(workspace_size_t.get()), nullptr, nullptr, nullptr, nullptr, nullptr})
      .Build(op_desc);

  auto autofuse_tiling_context = autofuse_tiling_context_holder.GetKernelContext();
  ASSERT_EQ(kernel::SymbolTilingKernel(autofuse_tiling_context), GRAPH_SUCCESS);
  auto tiling_context = reinterpret_cast<TilingContext *>(autofuse_tiling_context);

  auto workspace_size = *(tiling_context->GetWorkspaceSizes(1));
  ASSERT_EQ(workspace_size, 32);
  auto block_dim =
      *(autofuse_tiling_context->GetOutputPointer<uint32_t>(static_cast<size_t>(TilingContext::kOutputBlockDim)));
  ASSERT_EQ(block_dim, 8);
  auto tiling_data =
      autofuse_tiling_context->GetOutput(static_cast<size_t>(TilingContext::kOutputTilingData))->GetValue<void *>();
  ASSERT_NE(tiling_data, nullptr);

  // BuildPrepareSymbolTilingCacheOutput
  size_t all_symbol_num = 16;
  auto prepare_symtilingcache_output_holder = gert::KernelRunContextBuilder()
     .Inputs({&shape0, &shape1, func_tilingfunc, args, func_getsymtilingcache, (void *)all_symbol_num})
     .Outputs({nullptr, nullptr})
     .Build(op_desc);
  auto prepare_symtilingcache_output_context = prepare_symtilingcache_output_holder.GetKernelContext();
  ASSERT_EQ(kernel::BuildPrepareSymbolTilingCacheOutput(nullptr, prepare_symtilingcache_output_context), GRAPH_SUCCESS);
  auto all_sym_num_vector = prepare_symtilingcache_output_context->GetOutputPointer<TypedContinuousVector<int64_t>>(0);
  ASSERT_NE(all_sym_num_vector, nullptr);
  ASSERT_EQ(all_sym_num_vector->GetCapacity(), 16U);
  auto tiling_fwk_data = prepare_symtilingcache_output_context->GetOutputPointer<kernel::CacheableTilingFwkData>(1);
  ASSERT_NE(tiling_fwk_data, nullptr);

  // PrepareSymbolTilingCache
  auto prepare_symtilingcache_ctx_holder = gert::KernelRunContextBuilder()
      .Inputs({&shape0, &shape1, func_tilingfunc, args, func_getsymtilingcache, (void *)all_symbol_num})
      .Outputs({all_sym_num_vector, tiling_fwk_data})
      .Build(op_desc);
  auto prepare_symtilingcache_ctx = prepare_symtilingcache_ctx_holder.GetKernelContext();
  ASSERT_EQ(kernel::PrepareSymbolTilingCache(prepare_symtilingcache_ctx), GRAPH_SUCCESS);
  ASSERT_EQ(all_sym_num_vector->GetSize(), 3);
  // CacheableSymbolTilingKernel
  const auto cacheable_workspace_size_t = gert::ContinuousVector::Create<size_t>(16);
  auto cacheable_tiling_context_holder = gert::KernelRunContextBuilder()
      .Inputs({&shape0, &shape1, all_sym_num_vector, tiling_fwk_data, &platform_infos})
      .Outputs({nullptr, nullptr, nullptr, nullptr,
                static_cast<void *>(cacheable_workspace_size_t.get()), nullptr, nullptr, nullptr, nullptr, nullptr})
      .Build(op_desc);
  auto cacheable_tiling_cxt = cacheable_tiling_context_holder.GetKernelContext();
  // add cache
  ASSERT_EQ(kernel::CacheableSymbolTilingKernel(cacheable_tiling_cxt), GRAPH_SUCCESS);
  ASSERT_NE(stub.GetSlogStub().FindLog(DLOG_INFO, "Not find cache, execute tiling and add cache."), -1);
  // apply cache
  ASSERT_EQ(kernel::CacheableSymbolTilingKernel(cacheable_tiling_cxt), GRAPH_SUCCESS);
  ASSERT_NE(stub.GetSlogStub().FindLog(DLOG_INFO, "Find cache, start to apply cache."), -1);

  // dlclose autofuse_so
  auto dlclose_kernel_context_holder = gert::KernelRunContextBuilder()
      .Inputs({autofuse_handle})
      .Build(op_desc);
  auto dlclose_kernel_context = dlclose_kernel_context_holder.GetKernelContext();
  ASSERT_EQ(kernel::DlcloseSoHandles(dlclose_kernel_context), GRAPH_SUCCESS);
  free(node_desc_holder);
  stub.GetSlogStub().SetLevel(DLOG_ERROR);
  stub.GetSlogStub().Clear();
}

TEST_F(AutofuseNodeUT, infer_trace_test) {
  auto context_holder = KernelRunContextFaker().NodeType("test1").Build();
  auto context = context_holder.GetContext<KernelContext>();

  std::vector<std::string> trace_info = gert::kernel::InferShapeKernelTrace(context);
  ASSERT_EQ(trace_info[1], "input original shapes : , input storage shapes : ");
}

TEST_F(AutofuseNodeUT, symbol_infer_trace_test1) {
  auto context_holder = KernelRunContextFaker().NodeType("AscBackend").Build();
  auto context = context_holder.GetContext<KernelContext>();

  std::vector<std::string> trace_info = gert::kernel::InferShapeKernelTrace(context);
  ASSERT_EQ(trace_info[1], "Symbolic infer: symbol is from graph input");
}

TEST_F(AutofuseNodeUT, symbol_infer_trace_test2) {
  auto context_holder = KernelRunContextFaker().NodeType("FusedAscBackend").Build();
  auto context = context_holder.GetContext<KernelContext>();

  std::vector<std::string> trace_info = gert::kernel::InferShapeKernelTrace(context);
  ASSERT_EQ(trace_info[1], "Symbolic infer: symbol is from graph input");
}

TEST_F(AutofuseNodeUT, input_platform_index_test) {
  auto platform_idx = static_cast<size_t>(SymbolTilingInputIndex::kPlatform);
  auto end_idx = static_cast<size_t>(SymbolTilingInputIndex::kEnd);
  ASSERT_EQ(end_idx - 1, platform_idx);

  platform_idx = static_cast<size_t>(CacheableSymbolTilingInput::kPlatform);
  end_idx = static_cast<size_t>(CacheableSymbolTilingInput::kEnd);
  ASSERT_EQ(end_idx - 1, platform_idx);
}
}