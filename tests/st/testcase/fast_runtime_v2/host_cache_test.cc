/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <iostream>

#include "macro_utils/dt_public_scope.h"
#include "engine/ffts_plus/converter/sgt_plugin_manager.h"
#include "macro_utils/dt_public_unscope.h"

#include "common/bg_test.h"
#include "faker/fake_value.h"
#include "faker/global_data_faker.h"
#include "framework/ge_runtime_stub/include/faker/model_data_faker.h"
#include "framework/runtime/gert_api.h"
#include "runtime/dev.h"
#include "kernel/memory/caching_mem_allocator.h"
#include "stub/gert_runtime_stub.h"
#include "faker/ge_model_builder.h"
#include "common/share_graph.h"
#include "common/executor_tracer_on.h"
#include "check/executor_statistician.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "faker/space_registry_faker.h"
#include "faker/aicpu_taskdef_faker.h"
#include "lowering/model_converter.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "ge/test_tools_task_info.h"
#include "graph_builder/bg_tiling.h"
#include "graph/utils/graph_dump_utils.h"
#include "op_tiling/op_tiling_constants.h"
#include "lowering/graph_converter.h"
#include "depends/graph_tuner/rt2_src/graph_tunner_rt2_stub.h"
#include "framework/runtime/executor_option/rt_cache_executor_option.h"
#include "engine/aicore/fe_rt2_common.h"
#include "ge_running_env/ge_running_env_faker.h"
#include "graph/operator_reg.h"

using namespace ge;
namespace ge {
REG_OP(Cast)
    .INPUT(x, TensorType({DT_BOOL, DT_FLOAT16, DT_FLOAT, DT_INT8, DT_INT32, DT_UINT32, DT_UINT8,
                          DT_INT64, DT_UINT64, DT_INT16, DT_UINT16, DT_DOUBLE, DT_COMPLEX64,
                          DT_COMPLEX128, DT_QINT8, DT_QUINT8, DT_QINT16, DT_QUINT16, DT_QINT32}))
    .OUTPUT(y, TensorType({DT_BOOL, DT_FLOAT16, DT_FLOAT, DT_INT8, DT_INT32, DT_UINT32, DT_UINT8,
                           DT_INT64, DT_UINT64, DT_INT16, DT_UINT16, DT_DOUBLE, DT_COMPLEX64,
                           DT_COMPLEX128, DT_QINT8, DT_QUINT8, DT_QINT16, DT_QUINT16, DT_QINT32}))
    .REQUIRED_ATTR(dst_type, Int)
    .OP_END_FACTORY_REG(Cast)
REG_OP(ConcatV2)
    .DYNAMIC_INPUT(x, TensorType::BasicType())
    .INPUT(concat_dim, TensorType::IndexNumberType())
    .OUTPUT(y, TensorType::BasicType())
    .ATTR(N, Int, 1)
    .OP_END_FACTORY_REG(ConcatV2)
}
namespace gert {
namespace {
const char* const Cast = "Cast";
const char* const Add = "Add";
ge::graphStatus TilingTestSuccess(TilingContext *tiling_context) {
  tiling_context->SetTilingKey(0);
  tiling_context->SetBlockDim(32);
  TilingData *tiling_data = tiling_context->GetRawTilingData();
  GELOGD("TilingTestSuccess tiling_data:%p.", tiling_data);
  if (tiling_data == nullptr) {
    GELOGE(ge::GRAPH_FAILED, "Tiling data is nullptr");
    return ge::GRAPH_FAILED;
  }
  auto workspaces = tiling_context->GetWorkspaceSizes(2);
  workspaces[0] = 4096;
  workspaces[1] = 6904;
  int64_t data = 100;
  tiling_data->Append<int64_t>(data);
  tiling_data->SetDataSize(sizeof(int64_t));

  return ge::GRAPH_SUCCESS;
}
ge::graphStatus TilingParseTEST(gert::KernelContext *kernel_context) {
  (void)kernel_context;
  GELOGD("TilingParseTEST");
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShapeTest1(InferShapeContext *context) {
  auto input_shape_0 = *context->GetInputShape(0);
  auto input_shape_1 = *context->GetInputShape(1);
  auto output_shape = context->GetOutputShape(0);
  if (input_shape_0.GetDimNum() != input_shape_1.GetDimNum()) {
    GELOGE(ge::PARAM_INVALID, "Add param invalid, input_shape_0.GetDimNum() is %zu,  input_shape_1.GetDimNum() is %zu",
           input_shape_0.GetDimNum(), input_shape_1.GetDimNum());
  }
  output_shape->SetDimNum(input_shape_0.GetDimNum());
  GELOGD("InferShapeTest1 %zu", input_shape_0.GetDimNum());
  for (size_t i = 0; i < input_shape_0.GetDimNum(); ++i) {
    output_shape->SetDim(i, std::max(input_shape_0.GetDim(i), input_shape_1.GetDim(i)));
    GELOGD("InferShapeTest1 index:%zu, val:%u.", i, output_shape->GetDim(i));
  }
  return ge::GRAPH_SUCCESS;
}
ge::graphStatus InferShapeTest2(InferShapeContext *context) {
  auto input_shape_0 = *context->GetInputShape(0);
  auto output_shape = context->GetOutputShape(0);
  output_shape->SetDimNum(input_shape_0.GetDimNum());
  GELOGD("InferShapeTest2 %zu", input_shape_0.GetDimNum());
  for (size_t i = 0; i < input_shape_0.GetDimNum(); ++i) {
    output_shape->SetDim(i, input_shape_0.GetDim(i));
    GELOGD("InferShapeTest2 index:%zu, val:%u.", i, output_shape->GetDim(i));
  }
  return ge::GRAPH_SUCCESS;
}
ge::graphStatus InferShapeForCast(InferShapeContext *context) {
  auto input_shape_0 = *context->GetInputShape(0);
  auto output_shape = context->GetOutputShape(0);
  output_shape->SetDimNum(input_shape_0.GetDimNum());
  for (size_t i = 0; i < input_shape_0.GetDimNum(); ++i) {
    output_shape->SetDim(i, input_shape_0.GetDim(i));
  }
  return ge::GRAPH_SUCCESS;
}
ge::graphStatus InferShapeForConcatv2(InferShapeContext *context) {
  auto depend_tensor = context->GetInputTensor(2);
  GE_ASSERT_NOTNULL(depend_tensor);
  return ge::GRAPH_SUCCESS;
}
struct CastCompileInfo {
  int64_t a;
};
ge::graphStatus TilingForCast(TilingContext *context) {
  return ge::GRAPH_SUCCESS;
}
ge::graphStatus TilingParseForCast(TilingParseContext *context) {
  auto compile_info = context->GetCompiledInfo<CastCompileInfo>();
  compile_info->a = 10;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingForConcatV2(TilingContext *context) {
  auto depend_tensor = context->GetInputTensor(2);
  GE_ASSERT_NOTNULL(depend_tensor);
  auto data = depend_tensor->GetData<int64_t>();
  GE_ASSERT_NOTNULL(data);
  std::cout<<"tiling for concat, value is "<<data[0]<<std::endl;
  return ge::GRAPH_SUCCESS;
}
IMPL_OP(Cast).InferShape(InferShapeForCast).Tiling(TilingForCast).TilingParse<CastCompileInfo>(TilingParseForCast);
IMPL_OP(ConcatV2).InferShape(InferShapeForConcatv2).Tiling(TilingForConcatV2).TilingParse<CastCompileInfo>(TilingParseForCast);

ge::graphStatus InferShape4StridedSlice(gert::InferShapeContext* context) {
  (void)context;
  return GRAPH_SUCCESS;
}

struct StridedSliceCompileInfo {
  int64_t a;
};
ge::graphStatus TilingForStridedSlice(gert::TilingContext *context) {
  (void)context;
  return ge::GRAPH_SUCCESS;
}
ge::graphStatus TilingParseForStridedSlice(gert::TilingParseContext *context) {
  (void)context;
  return ge::GRAPH_SUCCESS;
}

IMPL_OP(StridedSlice)
    .InferShape(InferShape4StridedSlice)
    .Tiling(TilingForStridedSlice)
    .TilingParse<StridedSliceCompileInfo>(TilingParseForStridedSlice)
    .InputsDataDependency({1, 2, 3});

/***********************************************************************************************************************
 *
 * Data    Data    Data
 *   \      |       /
 *    \     |      /
 *     \    |     /                                       Data      Data
 *      \   |    /                                          \        /
 *   PartitionedCall                                        \      /
 *          |                                          Data  Conv2D
 *          |                                              \   |
 *          |                                               \  |
 *          |                                                Add
 *          |                                                  |
 *          |                                                Relu
 *      NetOutput                                             |
 *                                                            |
 *                                                        NetOutput
 *
 *
 **********************************************************************************************************************/
void BuildFftsPlusGraph(ComputeGraphPtr &root_graph, ComputeGraphPtr &ffts_plus_graph,
                        TBEKernelStore *kernel_store = nullptr) {
  uint32_t mem_offset = 0U;
  DEF_GRAPH(g1) {
    CHAIN(NODE("_arg_0", DATA)->NODE("PartitionedCall_0", PARTITIONEDCALL)->NODE("Node_Output", NETOUTPUT));
    CHAIN(NODE("_arg_1", DATA)->NODE("PartitionedCall_0"));
    CHAIN(NODE("_arg_2", DATA)->NODE("PartitionedCall_0"));
  };
  root_graph = ToComputeGraph(g1);
  root_graph->SetGraphUnknownFlag(true);
  SetUnknownOpKernel(root_graph, mem_offset, true);

  AttrUtils::SetStr(root_graph->FindNode("PartitionedCall_0")->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");
  auto data_0_desc = root_graph->FindNode("_arg_0")->GetOpDesc();
  AttrUtils::SetInt(data_0_desc, "index", 0);
  AttrUtils::SetInt(root_graph->FindNode("_arg_1")->GetOpDesc(), "index", 1);
  AttrUtils::SetInt(root_graph->FindNode("_arg_2")->GetOpDesc(), "index", 2);

  DEF_GRAPH(g2) {
    auto data_0 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 0);
    auto data_1 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 1);
    auto data_2 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 2);
    auto conv_0 = OP_CFG("CONV2D_T")
        .Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM))
        .Attr(ATTR_NAME_CUBE_VECTOR_CORE_TYPE, "AIC")
        .Attr(TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF");
    auto relu_0 = OP_CFG("RELU_T").Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM));
    auto add_0 = OP_CFG("ADD_T").Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM));
    CHAIN(NODE("sgt_graph/_arg_0", data_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Conv2D", conv_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Add", add_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Relu", relu_0)
              ->EDGE(0, 0)
              ->NODE("sgt_graph/Node_Output", NETOUTPUT));
    CHAIN(NODE("sgt_graph/_arg_1", data_1)->EDGE(0, 1)->NODE("sgt_graph/Conv2D", conv_0));
    CHAIN(NODE("sgt_graph/_arg_2", data_2)->EDGE(0, 1)->NODE("sgt_graph/Add", add_0));
  };
  ffts_plus_graph = ToComputeGraph(g2);
  auto conv2d_desc = ffts_plus_graph->FindNode("sgt_graph/Conv2D")->GetOpDesc();
  auto add_desc = ffts_plus_graph->FindNode("sgt_graph/Add")->GetOpDesc();
  auto relu_desc = ffts_plus_graph->FindNode("sgt_graph/Relu")->GetOpDesc();
  conv2d_desc->SetOpKernelLibName(ge::kEngineNameAiCore);
  add_desc->SetOpKernelLibName(ge::kEngineNameAiCore);
  relu_desc->SetOpKernelLibName(ge::kEngineNameAiCore);
  (void)ge::AttrUtils::SetBool(conv2d_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetBool(add_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetBool(relu_desc, kUnknownShapeFromFe, true);
  (void)ge::AttrUtils::SetStr(conv2d_desc, ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIC);
  (void)ge::AttrUtils::SetStr(add_desc, ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIC);
  (void)ge::AttrUtils::SetStr(relu_desc, ge::ATTR_NAME_CUBE_VECTOR_CORE_TYPE, kCoreTypeAIC);
  AttrUtils::SetInt(ffts_plus_graph->FindNode("sgt_graph/_arg_0")->GetOpDesc(), "index", 0);
  AttrUtils::SetInt(ffts_plus_graph->FindNode("sgt_graph/_arg_1")->GetOpDesc(), "index", 1);
  AttrUtils::SetInt(ffts_plus_graph->FindNode("sgt_graph/_arg_2")->GetOpDesc(), "index", 2);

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
  (void)ge::AttrUtils::SetListInt(relu_desc, ge::kInputTensorIndexs, input_tensor_indexes);
  (void)ge::AttrUtils::SetListInt(relu_desc, ge::kOutputTensorIndexs, output_tensor_indexes);
  (void)ge::AttrUtils::SetInt(conv2d_desc, bg::kMaxTilingSize, 50);
  (void)ge::AttrUtils::SetInt(add_desc, bg::kMaxTilingSize, 50);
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
  // force relu sink static bin
  // AttrUtils::SetBool(add_desc, "_kernel_list_first_name", true);
  (void)ge::AttrUtils::SetStr(relu_desc, optiling::COMPILE_INFO_KEY, compile_info_key);
  (void)ge::AttrUtils::SetStr(relu_desc, optiling::COMPILE_INFO_JSON, compile_info_json);
  relu_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, test_kernel);
  (void)ge::AttrUtils::SetStr(relu_desc, ge::TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF_AIVEC");
  AttrUtils::SetBool(relu_desc, "_kernel_list_first_name", true);

  ffts_plus_graph->SetGraphUnknownFlag(true);
  SetUnknownOpKernel(ffts_plus_graph, mem_offset);
  AddPartitionedCall(root_graph, "PartitionedCall_0", ffts_plus_graph);
  SetGraphOutShapeRange(ffts_plus_graph);
}
} // namespace

class HostCacheTest : public bg::BgTest {
 protected:
  void SetUp() override {
    setenv("HOST_CACHE_CAPACITY", "19", 1);
    bg::BgTest::SetUp();
    rtSetDevice(0);
    gert::CreateVersionInfo();
  }

  void TearDown() {
    unsetenv("HOST_CACHE_CAPACITY");
    gert::DestroyVersionInfo();
  }
};

/**
 * 用例描述：单输入、shape出现场景
 * 预置条件：
 * 1. 单输入
 * 2. aicore算子执行桩
 * 3. 输入shape构造
 *
 * 预期结果
 * 1. 无命中，kernel执行
 */
TEST_F(HostCacheTest, single_input_once_no_cache) {
  auto graph = ShareGraph::SingleInputAicoreGraph();
  graph->FindNode("cast")->GetOpDesc()->SetOpKernelLibName(ge::kEngineNameAiCore.c_str());
  graph->TopologicalSorting();
  GeModelBuilder builder(graph);
  AiCoreTaskDefFaker aicore_task_def_faker;
  auto ge_root_model =
      builder.AddTaskDef(Cast, AiCoreTaskDefFaker(Cast).WithHandle()).FakeTbeBin({Cast}).BuildGeRootModel();
  auto model_data_holder = ModelDataFaker().GeRootModel(ge_root_model).BuildUnknownShape();

  auto executor_option = RtCacheExecutorOption(RtCacheMode::kHostCache);  // 开启host cache功能
  ge::graphStatus error_code = ge::GRAPH_FAILED;
  auto model_executor =
      LoadExecutorFromModelData(model_data_holder.Get(), executor_option, nullptr, nullptr, nullptr, error_code);
  ASSERT_NE(model_executor, nullptr);

  ExecutorTracerOn executor_tracer_on; // 开启trace
  auto ess = StartExecutorStatistician(model_executor);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  void *device_block = (void *)0x01;
  auto output_holder = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT16)
      .Format(ge::FORMAT_ND)
      .Shape({2048, 2, 3, 4})
      .Build();
  std::vector<Tensor *> outputs{output_holder.GetTensor()};

  auto i0 = FakeValue<Tensor>(Tensor{{{2, 3, 4, 6}, {2, 3, 4, 6}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnDeviceHbm,
                                     ge::DT_FLOAT16,
                                     device_block});
  auto i1 = FakeValue<Tensor>(Tensor{{{2, 3, 4, 5}, {2, 3, 4, 5}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnDeviceHbm,
                                     ge::DT_FLOAT16,
                                     device_block});
  auto inputs0 = std::vector<Tensor *>({i0.holder.get()});
  auto inputs1 = std::vector<Tensor *>({i1.holder.get()});

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  ess->Clear();

  // 场景1： 单输入，shape只出现1次，无缓存命中
  {
    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "CacheableTiling"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs1.data(), inputs1.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "CacheableTiling"), 1);
    ess->Clear();
  }

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}

/**
 * 用例描述：单输入、shape出现2次场景
 * 预置条件：
 * 1. 单输入
 * 2. aicore算子执行桩
 * 3. 输入shape构造
 *
 * 预期结果
 * 1. 无命中，kernel执行
 */
TEST_F(HostCacheTest, single_input_twice_no_cache) {
  auto graph = ShareGraph::SingleInputAicoreGraph();
  graph->FindNode("cast")->GetOpDesc()->SetOpKernelLibName(ge::kEngineNameAiCore.c_str());
  graph->TopologicalSorting();
  GeModelBuilder builder(graph);
  AiCoreTaskDefFaker aicore_task_def_faker;
  auto ge_root_model =
      builder.AddTaskDef(Cast, AiCoreTaskDefFaker(Cast).WithHandle()).FakeTbeBin({Cast}).BuildGeRootModel();
  auto model_data_holder = ModelDataFaker().GeRootModel(ge_root_model).BuildUnknownShape();

  auto executor_option = RtCacheExecutorOption(RtCacheMode::kHostCache);  // 开启host cache功能
  ge::graphStatus error_code = ge::GRAPH_FAILED;
  auto model_executor = LoadExecutorFromModelData(model_data_holder.Get(), executor_option, error_code);
  ASSERT_NE(model_executor, nullptr);

  ExecutorTracerOn executor_tracer_on; // 开启trace
  auto ess = StartExecutorStatistician(model_executor);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  void *device_block = (void *)0x01;
  auto output_holder = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT16)
      .Format(ge::FORMAT_ND)
      .Shape({2048, 2, 3, 4})
      .Build();
  std::vector<Tensor *> outputs{output_holder.GetTensor()};

  auto i0 = FakeValue<Tensor>(Tensor{{{2, 3, 4, 6}, {2, 3, 4, 6}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnDeviceHbm,
                                     ge::DT_FLOAT16,
                                     device_block});
  auto i1 = FakeValue<Tensor>(Tensor{{{2, 3, 4, 5}, {2, 3, 4, 5}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnDeviceHbm,
                                     ge::DT_FLOAT16,
                                     device_block});
  auto inputs0 = std::vector<Tensor *>({i0.holder.get()});
  auto inputs1 = std::vector<Tensor *>({i1.holder.get()});

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  ess->Clear();

  // 场景2： 单输入，shape只出现2次，无缓存命中
  {
    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "CacheableTiling"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "CacheableTiling"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs1.data(), inputs1.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "CacheableTiling"), 1);
    ess->Clear();
  }

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}

/**
 * 用例描述：单输入、shape出现3次场景
 * 预置条件：
 * 1. 单输入
 * 2. aicore算子执行桩
 * 3. 输入shape构造
 *
 * 预期结果
 * 1. 命中，无kernel执行
 */
TEST_F(HostCacheTest, single_input_third_cache_hit) {
  auto graph = ShareGraph::SingleInputAicoreGraph();
  graph->FindNode("cast")->GetOpDesc()->SetOpKernelLibName(ge::kEngineNameAiCore.c_str());
  graph->TopologicalSorting();
  GeModelBuilder builder(graph);
  AiCoreTaskDefFaker aicore_task_def_faker;
  auto ge_root_model =
      builder.AddTaskDef(Cast, AiCoreTaskDefFaker(Cast).WithHandle()).FakeTbeBin({Cast}).BuildGeRootModel();
  auto model_data_holder = ModelDataFaker().GeRootModel(ge_root_model).BuildUnknownShape();

  auto executor_option = RtCacheExecutorOption(RtCacheMode::kHostCache);  // 开启host cache功能
  ge::graphStatus error_code = ge::GRAPH_FAILED;
  auto model_executor = LoadExecutorFromModelData(model_data_holder.Get(), executor_option, error_code);
  ASSERT_NE(model_executor, nullptr);

  ExecutorTracerOn executor_tracer_on; // 开启trace
  auto ess = StartExecutorStatistician(model_executor);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  void *device_block = (void *)0x01;
  auto output_holder = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT16)
      .Format(ge::FORMAT_ND)
      .Shape({2048, 2, 3, 4})
      .Build();
  std::vector<Tensor *> outputs{output_holder.GetTensor()};

  auto i0 = FakeValue<Tensor>(Tensor{{{2, 3, 4, 6}, {2, 3, 4, 6}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnDeviceHbm,
                                     ge::DT_FLOAT16,
                                     device_block});
  auto i1 = FakeValue<Tensor>(Tensor{{{2, 3, 4, 5}, {2, 3, 4, 5}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnDeviceHbm,
                                     ge::DT_FLOAT16,
                                     device_block});
  auto inputs0 = std::vector<Tensor *>({i0.holder.get()});
  auto inputs1 = std::vector<Tensor *>({i1.holder.get()});

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  ess->Clear();

  // 场景3： 单输入，shape出现3次，缓存命中
  {
    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "CacheableTiling"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "CacheableTiling"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "InferShape"), 0);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "CacheableTiling"), 0);
    ess->Clear();
  }

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}

/**
 * 用例描述：控制算子、shape出现3次场景
 * 预置条件：
 * 1. if控制算子
 * 2. aicore算子执行桩
 * 3. 输入value构造
 *
 * 预期结果
 * 1. 命中，无kernel执行
 */
TEST_F(HostCacheTest, cond_op_by_value_third_cache_hit) {
  auto graph = ShareGraph::IfCondByShapeGraph();
  graph->TopologicalSorting();
  auto ge_root_model = GeModelBuilder(graph).AddTaskDef("Add", AiCoreTaskDefFaker("AddStubBin").WithHandle())
      .AddTaskDef(Cast, AiCoreTaskDefFaker(Cast).WithHandle()).FakeTbeBin({Cast}).BuildGeRootModel();

  GertRuntimeStub stub;

  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);
  ge::DumpGraph(exe_graph.get(), "host_cache_05");
  auto model_executor = ModelV2Executor::Create(exe_graph, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto ess = StartExecutorStatistician(model_executor);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  auto output_holder = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT)
      .Format(ge::FORMAT_ND)
      .Shape({2, 3, 4, 6})
      .Build();
  std::vector<Tensor *> outputs{output_holder.GetTensor()};

  auto i0 = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_INT32).Value<int32_t>({1}).Build();
  auto i1 = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT).Shape({2, 3, 4, 6}).Build();
  auto inputs0 = std::vector<Tensor *>({i0.GetTensor(), i1.GetTensor()});

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  ess->Clear();

  // shape出现3次，根图和子图均缓存命中
  {
    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Add, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Add, "CacheableTiling"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "CacheableTiling"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Add, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Add, "CacheableTiling"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "CacheableTiling"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Add, "InferShape"), 0);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Add, "CacheableTiling"), 0);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "CacheableTiling"), 1);
    ess->Clear();
  }

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}

/**
 * 用例描述：控制算子、shape出现3次场景
 * 预置条件：
 * 1. if控制算子
 * 2. aicore算子执行桩
 * 3. 输入shape构造
 *
 * 预期结果
 * 1. 命中，无kernel执行
 */
TEST_F(HostCacheTest, cond_op_by_shape_third_cache_hit) {
  auto graph = ShareGraph::IfCondByShapeGraph(true);
  graph->TopologicalSorting();
  auto ge_root_model = GeModelBuilder(graph).AddTaskDef("Add", AiCoreTaskDefFaker("AddStubBin").WithHandle())
      .AddTaskDef(Cast, AiCoreTaskDefFaker(Cast).WithHandle()).FakeTbeBin({Cast}).BuildGeRootModel();

  GertRuntimeStub stub;
  stub.StubByNodeTypes({"Rank"});

  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);
  ge::DumpGraph(exe_graph.get(), "host_cache_05");
  auto model_executor = ModelV2Executor::Create(exe_graph, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto ess = StartExecutorStatistician(model_executor);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  auto output_holder = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT)
      .Format(ge::FORMAT_ND)
      .Shape({2, 3, 4, 6})
      .Build();
  std::vector<Tensor *> outputs{output_holder.GetTensor()};

  auto i0 = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_INT32).Value<int32_t>({1}).Build();
  auto i1 = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT).Shape({2, 3, 4, 6}).Build();
  auto inputs0 = std::vector<Tensor *>({i0.GetTensor(), i1.GetTensor()});

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  ess->Clear();

  // shape出现3次，根图和子图均缓存命中
  {
    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Add, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Add, "CacheableTiling"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "CacheableTiling"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Add, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Add, "CacheableTiling"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "CacheableTiling"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Add, "InferShape"), 0);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Add, "CacheableTiling"), 0);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "CacheableTiling"), 1);
    ess->Clear();
  }

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}


/**
 * 用例描述：UB融合算子、非值依赖算子、shape出现3次场景
 * 预置条件：
 * 1. add和mul的ub融合算子
 * 2. aicore算子执行桩
 * 3. 输入shape构造
 *
 * 预期结果
 * 1. 命中，无infershape kernel执行
 */
TEST_F(HostCacheTest, UB_fusion_op_third_cache_hit) {
  auto graph = ShareGraph::BuildGraphWithUBFusionNode();
  graph->TopologicalSorting();

  GeModelBuilder builder(graph);
  auto ge_root_model = builder.AddTaskDef("Add", AiCoreTaskDefFaker("AddStubBin").WithHandle())
                           .AddTaskDef("Mul", AiCoreTaskDefFaker("MulStubBin"))
                           .BuildGeRootModel();
  GertRuntimeStub runtime_stub;
  runtime_stub.GetKernelStub().StubTiling();

  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);
  ge::DumpGraph(exe_graph.get(), "host_cache_09");

  auto model_executor = ModelV2Executor::Create(exe_graph, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto ess = StartExecutorStatistician(model_executor);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  auto i0 = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT).Shape({2, 3, 4, 6}).Build();
  auto i1 = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT).Shape({2, 3, 4, 6}).Build();
  auto i2 = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT).Shape({2, 3, 4, 6}).Build();
  auto inputs0 = std::vector<Tensor *>({i0.GetTensor(), i1.GetTensor(), i2.GetTensor()});

  auto output_holder = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT16)
      .Format(ge::FORMAT_ND)
      .Shape({2, 3, 4, 6})
      .Build();
  std::vector<Tensor *> outputs{output_holder.GetTensor()};

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  ess->Clear();
  // shape出现3次，缓存命中
  {
    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Mul", "InferShape"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Mul", "InferShape"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Mul", "InferShape"), 0);
    ess->Clear();
  }
  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}

/**
 * 用例描述：多输入算子、shape出现3次场景、校验精度
 * 预置条件：
 * 1. add算子
 * 2. aicore算子执行桩
 * 3. 输入shape构造
 *
 * 预期结果
 * 1. 命中，无host kernel执行、无infershape kernel执行
 * 2. add计算结果正确
 */
TEST_F(HostCacheTest, multi_input_cache_hit_check_precision) {
  auto graph = ShareGraph::BuildSingleNodeGraph();
  graph->TopologicalSorting();
  GeModelBuilder builder(graph);
  AiCoreTaskDefFaker aicore_task_def_faker;
  auto ge_root_model =
      builder.AddTaskDef("Add", AiCoreTaskDefFaker("AddStubBin").WithHandle()).FakeTbeBin({"Add"}).BuildGeRootModel();
  auto model_data_holder = ModelDataFaker().GeRootModel(ge_root_model).BuildUnknownShape();

  auto executor_option = RtCacheExecutorOption(RtCacheMode::kHostCache);  // 开启host cache功能
  ge::graphStatus error_code = ge::GRAPH_FAILED;
  auto model_executor = LoadExecutorFromModelData(model_data_holder.Get(), executor_option, error_code);
  ASSERT_NE(model_executor, nullptr);

  ExecutorTracerOn executor_tracer_on; // 开启trace
  auto ess = StartExecutorStatistician(model_executor);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  void *device_block = (void *)0x01;
  auto output_holder = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT16)
      .Format(ge::FORMAT_ND)
      .Shape({2048, 2, 3, 4})
      .Build();
  std::vector<Tensor *> outputs{output_holder.GetTensor()};

  auto i0 = FakeValue<Tensor>(Tensor{{{2, 3, 4, 6}, {2, 3, 4, 6}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnDeviceHbm,
                                     ge::DT_FLOAT16,
                                     device_block});
  auto i1 = FakeValue<Tensor>(Tensor{{{2, 3, 4, 5}, {2, 3, 4, 5}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnDeviceHbm,
                                     ge::DT_FLOAT16,
                                     device_block});
  auto inputs0 = std::vector<Tensor *>({i0.holder.get(), i1.holder.get()});
  auto inputs1 = std::vector<Tensor *>({i0.holder.get(), i1.holder.get()});
  auto inputs2 = std::vector<Tensor *>({i0.holder.get(), i1.holder.get()});
  auto inputs3 = std::vector<Tensor *>({i1.holder.get(), i0.holder.get()});
  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

  ess->Clear();
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "InferShape"), 1);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "CacheableTiling"), 1);

  ess->Clear();
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs1.data(), inputs1.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "InferShape"), 1);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "CacheableTiling"), 1);

  ess->Clear();
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs2.data(), inputs2.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "InferShape"), 0);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "CacheableTiling"), 0);
  EXPECT_EQ(outputs[0]->GetStorageShape(), gert::Shape({2, 3, 4, 6})); // 精度验证

  ess->Clear();
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs2.data(), inputs2.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "InferShape"), 0);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "CacheableTiling"), 0);
  EXPECT_EQ(outputs[0]->GetStorageShape(), gert::Shape({2, 3, 4, 6})); // 精度验证

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}

// 测试值依赖输入是host cpu
/**
 * 用例描述：值依赖算子、值依赖输入是host算子、shape出现3次场景
 * 预置条件：
 * 1. 值依赖算子为gathershapes
 * 2. aicore算子执行桩
 * 3. 输入shape构造
 *
 * 预期结果
 * 1. 命中，无host kernel执行、无infershape kernel执行
 */
TEST_F(HostCacheTest, value_depend_host_cpu_cache_hit) {
  auto graph = ShareGraph::ConcatV2ValueDependencyGraph();
  graph->TopologicalSorting();

  GeModelBuilder builder(graph);
  auto ge_root_model = builder.AddTaskDef("Cast", AiCoreTaskDefFaker("CastStubBin"))
                           .AddTaskDef("ConcatV2", AiCoreTaskDefFaker("MulStubBin"))
                           .BuildGeRootModel();
  GertRuntimeStub runtime_stub;
  runtime_stub.GetKernelStub().StubTiling();

  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);
  ge::DumpGraph(exe_graph.get(), "host_cache_value_depend");

  auto model_executor = ModelV2Executor::Create(exe_graph, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto ess = StartExecutorStatistician(model_executor);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  auto i0 = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT).Shape({2, 3, 4, 6}).Build();
  auto i1 = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT).Shape({2, 3, 4, 6}).Build();
  auto i2 = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT).Shape({2, 3, 4, 6}).Build();
  auto inputs0 = std::vector<Tensor *>({i0.GetTensor(), i1.GetTensor(), i2.GetTensor()});

  auto output_holder = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT16)
      .Format(ge::FORMAT_ND)
      .Shape({2, 3, 4, 6})
      .Build();
  std::vector<Tensor *> outputs{output_holder.GetTensor()};

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  ess->Clear();
  // shape出现3次，缓存命中
  {
    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("ConcatV2", "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("ConcatV2", "CacheableTiling"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("ConcatV2", "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("ConcatV2", "CacheableTiling"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("GatherShapes", "InferShape"), 0);          
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("ConcatV2", "InferShape"), 0);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("ConcatV2", "CacheableTiling"), 0);
    ess->Clear();
  }
  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}

/**
 * 用例描述：值依赖算子、值依赖输入是data输入、shape出现3次场景
 * 预置条件：
 * 1. 值依赖算子为data
 * 2. aicore算子执行桩
 * 3. 输入shape构造
 *
 * 预期结果
 * 1. 命中，无infershape kernel执行
 */
TEST_F(HostCacheTest, value_depend_input_third_cache_hit) {
  auto graph = ShareGraph::BuildStrideSliceGraph();
  graph->TopologicalSorting();
  GeModelBuilder builder(graph);
  AiCoreTaskDefFaker aicore_task_def_faker;
  auto ge_root_model =
      builder.AddTaskDef("stride_slice", AiCoreTaskDefFaker("AddStubBin").WithHandle()).FakeTbeBin({"stride_slice"}).BuildGeRootModel();
  auto model_data_holder = ModelDataFaker().GeRootModel(ge_root_model).BuildUnknownShape();

  auto executor_option = RtCacheExecutorOption(RtCacheMode::kHostCache);  // 开启host cache功能
  ge::graphStatus error_code = ge::GRAPH_FAILED;
  auto model_executor = LoadExecutorFromModelData(model_data_holder.Get(), executor_option, error_code);
  ASSERT_NE(model_executor, nullptr);

  ExecutorTracerOn executor_tracer_on; // 开启trace
  auto ess = StartExecutorStatistician(model_executor);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  auto output_holder = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT16)
      .Format(ge::FORMAT_ND)
      .Shape({2048, 2, 3, 4})
      .Build();
  std::vector<Tensor *> outputs{output_holder.GetTensor()};

  auto x = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_INT32).Shape({8, 3, 16, 16}).Build();
  auto begin = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_INT32).Shape({8, 3, 16, 16}).Value<int32_t>({1, 1, 1, 1}).Build();
  auto end = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_INT32).Shape({8, 3, 16, 16}).Value<int32_t>({3, 3, 3, 3}).Build();
  auto stride = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_INT32).Shape({8, 3, 16, 16}).Value<int32_t>({1}).Build();

  auto inputs0 = std::vector<Tensor *>({x.GetTensor(), begin.GetTensor(), end.GetTensor(), stride.GetTensor()});
  auto inputs1 = std::vector<Tensor *>({x.GetTensor(), begin.GetTensor(), end.GetTensor(), stride.GetTensor()});
  auto inputs2 = std::vector<Tensor *>({x.GetTensor(), begin.GetTensor(), end.GetTensor(), stride.GetTensor()});

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

  ess->Clear();
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("StridedSlice", "InferShape"), 1);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("StridedSlice", "CacheableTiling"), 1);

  ess->Clear();
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs1.data(), inputs1.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("StridedSlice", "InferShape"), 1);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("StridedSlice", "CacheableTiling"), 1);

  ess->Clear();
  ASSERT_EQ(model_executor->Execute({i3.value}, inputs2.data(), inputs2.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("StridedSlice", "InferShape"), 1);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("StridedSlice", "CacheableTiling"), 1);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}

/**
 * 用例描述：值依赖算子、值依赖输入是data输入、shape出现3次场景，不带subscriber
 * 预置条件：
 * 1. 值依赖算子为data
 * 2. aicore算子执行桩
 * 3. 输入shape构造
 *
 * 预期结果
 * 1. 命中，无infershape kernel执行
 */
TEST_F(HostCacheTest, value_depend_input_third_cache_hit_without_callback) {
  auto graph = ShareGraph::BuildStrideSliceGraph();
  graph->TopologicalSorting();
  GeModelBuilder builder(graph);
  AiCoreTaskDefFaker aicore_task_def_faker;
  auto ge_root_model =
      builder.AddTaskDef("stride_slice", AiCoreTaskDefFaker("AddStubBin").WithHandle()).FakeTbeBin({"stride_slice"}).BuildGeRootModel();
  auto model_data_holder = ModelDataFaker().GeRootModel(ge_root_model).BuildUnknownShape();

  auto executor_option = RtCacheExecutorOption(RtCacheMode::kHostCache);  // 开启host cache功能
  ge::graphStatus error_code = ge::GRAPH_FAILED;
  auto model_executor = LoadExecutorFromModelData(model_data_holder.Get(), executor_option, error_code);
  ASSERT_NE(model_executor, nullptr);

  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  auto output_holder = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT16)
      .Format(ge::FORMAT_ND)
      .Shape({2048, 2, 3, 4})
      .Build();
  std::vector<Tensor *> outputs{output_holder.GetTensor()};

  auto x = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_INT32).Shape({8, 3, 16, 16}).Build();
  auto begin = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_INT32).Shape({8, 3, 16, 16}).Value<int32_t>({1, 1, 1, 1}).Build();
  auto end = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_INT32).Shape({8, 3, 16, 16}).Value<int32_t>({3, 3, 3, 3}).Build();
  auto stride = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_INT32).Shape({8, 3, 16, 16}).Value<int32_t>({1}).Build();

  auto inputs0 = std::vector<Tensor *>({x.GetTensor(), begin.GetTensor(), end.GetTensor(), stride.GetTensor()});
  auto inputs1 = std::vector<Tensor *>({x.GetTensor(), begin.GetTensor(), end.GetTensor(), stride.GetTensor()});
  auto inputs2 = std::vector<Tensor *>({x.GetTensor(), begin.GetTensor(), end.GetTensor(), stride.GetTensor()});

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

  ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);

  ASSERT_EQ(model_executor->Execute({i3.value}, inputs1.data(), inputs1.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);

  ASSERT_EQ(model_executor->Execute({i3.value}, inputs2.data(), inputs2.size(), outputs.data(), outputs.size()),
            ge::GRAPH_SUCCESS);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}

/**
 * 用例描述：ffts+算子、shape出现3次场景
 * 预置条件：
 * 1. 构造ffts算子
 * 2. aicore算子执行桩
 * 3. 输入shape构造
 *
 * 预期结果
 * 1. 命中，ffts+子图内无infershape kernel执行
 */
TEST_F(HostCacheTest, ffts_subgraph_cache_hit) {
  SgtPluginManager::GetInstance().Initialize();
  SgtPluginManager::GetInstance().GetSgtFunctions();
  SgtPluginManager::GetInstance().ffts_pre_thread_func_ = tune::FFTSGraphPreThreadV2New;
  SgtPluginManager::GetInstance().ffts_thread_func_ = tune::FFTSNodeThreadV2;
  SgtPluginManager::GetInstance().init_flag_ = true;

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
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic_ctx_def, "sgt_graph/Conv2D");
  auto &aic1_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic1_ctx_def, "sgt_graph/Add");
  auto &aic2_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic2_ctx_def, "sgt_graph/Relu");
  auto &label_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  label_def.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_LABEL));
  std::vector<int32_t> all_ctx_id_vec = {4};
  (void)ge::AttrUtils::SetListInt(ffts_plus_graph, "_all_ctx_id_list", all_ctx_id_vec);
  domi::FftsPlusSqeDef* ffts_plus_sqe = ffts_plus_task_def.mutable_ffts_plus_sqe();
  ffts_plus_sqe->set_ready_context_num(5);
  ffts_plus_sqe->set_total_context_num(5);
  auto part_node = root_graph->FindNode("PartitionedCall_0");
  (void)ge::AttrUtils::SetStr(part_node->GetOpDesc(), ge::kAttrLowingFunc, ge::kFFTSGraphLowerFunc);
  auto ge_root_model = GeModelBuilder(root_graph).BuildGeRootModel();
  LoweringGlobalData global_data = GlobalDataFaker(ge_root_model).Build();
  global_data.AddCompiledResult(part_node, {{task_def}});
  global_data.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
  OpImplRegistryHolderPtr registry_holder = make_shared<OpImplRegistryHolder>();
  registry_holder->GetTypesToImpl()["CONV2D_T"].infer_shape = InferShapeTest1;
  registry_holder->GetTypesToImpl()["CONV2D_T"].tiling = TilingTestSuccess;
  registry_holder->GetTypesToImpl()["CONV2D_T"].tiling_parse = TilingParseTEST;
  registry_holder->GetTypesToImpl()["ADD_T"].infer_shape = InferShapeTest1;
  registry_holder->GetTypesToImpl()["ADD_T"].tiling = TilingTestSuccess;
  registry_holder->GetTypesToImpl()["ADD_T"].tiling_parse = TilingParseTEST;
  registry_holder->GetTypesToImpl()["RELU_T"].infer_shape = InferShapeTest2;
  registry_holder->GetTypesToImpl()["RELU_T"].tiling = TilingTestSuccess;
  registry_holder->GetTypesToImpl()["RELU_T"].tiling_parse = TilingParseTEST;
  gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry()->AddRegistry(registry_holder);

  ASSERT_NE(root_graph, nullptr);
  root_graph->TopologicalSorting();
  ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
  model_desc_holder.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
  auto graph_convert = GraphConverter().SetModelDescHolder(&model_desc_holder);
  auto exe_graph = graph_convert.ConvertComputeGraphToExecuteGraph(root_graph, global_data);
  ASSERT_NE(exe_graph, nullptr);
  ge::DumpGraph(exe_graph.get(), "LoweringFFTSGraph");

  auto model_executor = ModelV2Executor::Create(exe_graph, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto ess = StartExecutorStatistician(model_executor);

  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);
  FakeTensors inputs = FakeTensors({4, 4, 4, 4}, 3);
  auto output = TensorFaker().Shape({4,4,4,4}).DataType(ge::DT_INT64).Build();
  std::vector<Tensor *> outputs{output.GetTensor()};

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto stream_value = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

  ess->Clear();
  ASSERT_EQ(model_executor->Execute({stream_value.value}, inputs.GetTensorList(), inputs.size(), outputs.data(),
                                    outputs.size()),
            ge::GRAPH_SUCCESS);
  ess->PrintExecutionSummary();
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("CONV2D_T", "FFTSNodeThread"), 1);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("ADD_T", "InferShape"), 1);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("ADD_T", "TilingLegacy"), 1);

  ess->Clear();
  ASSERT_EQ(model_executor->Execute({stream_value.value}, inputs.GetTensorList(), inputs.size(), outputs.data(),
                                    outputs.size()),
            ge::GRAPH_SUCCESS);
  ess->PrintExecutionSummary();
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("CONV2D_T", "FFTSNodeThread"), 1);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("ADD_T", "InferShape"), 1);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("ADD_T", "TilingLegacy"), 1);

  ess->Clear();
  ASSERT_EQ(model_executor->Execute({stream_value.value}, inputs.GetTensorList(), inputs.size(), outputs.data(),
                                    outputs.size()),
            ge::GRAPH_SUCCESS);
  ess->PrintExecutionSummary();
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("ADD_T", "InferShape"), 0);
  EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("ADD_T", "TilingLegacy"), 1);

  Shape expect_out_shape = {4, 4, 4, 4};
  EXPECT_EQ(outputs.data()[0]->GetShape().GetStorageShape(), expect_out_shape);

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}

/**
 * 用例描述：单算子、缓存淘汰测试
 * 预置条件：
 * 1. 构造单算子图
 * 2. aicore算子执行桩
 * 3. 输入shape构造充满缓存队列，构造淘汰场景
 *
 * 预期结果
 * 1. 最后一次被淘汰的shape执行时，整图未命中缓存，走非冻结，infershape kernel执行
 */
 TEST_F(HostCacheTest, cache_aging) {
   auto graph = ShareGraph::BuildSingleNodeGraph();
   graph->TopologicalSorting();
   GeModelBuilder builder(graph);
   AiCoreTaskDefFaker aicore_task_def_faker;
   auto ge_root_model =
       builder.AddTaskDef("Add", AiCoreTaskDefFaker("AddStubBin").WithHandle()).FakeTbeBin({"Add"}).BuildGeRootModel();
   auto model_data_holder = ModelDataFaker().GeRootModel(ge_root_model).BuildUnknownShape();

   auto executor_option = RtCacheExecutorOption(RtCacheMode::kHostCache);  // 开启host cache功能
   ge::graphStatus error_code = ge::GRAPH_FAILED;
   auto model_executor = LoadExecutorFromModelData(model_data_holder.Get(), executor_option, error_code);
   ASSERT_NE(model_executor, nullptr);

   ExecutorTracerOn executor_tracer_on; // 开启trace
   auto ess = StartExecutorStatistician(model_executor);
   EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

   rtStream_t stream;
   ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
   auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

   void *device_block = (void *)0x01;
   auto output_holder = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT16)
       .Format(ge::FORMAT_ND)
       .Shape({2048, 2, 3, 4})
       .Build();
   std::vector<Tensor *> outputs{output_holder.GetTensor()};

   std::vector<ValueHolder<Tensor>> fake_tensors(20);
   for (int64_t i = 0; i < static_cast<int64_t>(fake_tensors.size()); ++i) {
     fake_tensors[i] = FakeValue<Tensor>(Tensor{{{i, 3, 4, 6}, {i, 3, 4, 6}},
                                                {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                                kOnDeviceHbm,
                                                ge::DT_FLOAT16,
                                                device_block});
   }
   for (size_t i = 0U; i < 20U; ++i) {
     auto inputs = std::vector<Tensor *>({fake_tensors[i].holder.get(), fake_tensors[i].holder.get()});
     ess->Clear();
     ASSERT_EQ(model_executor->Execute({i3.value}, inputs.data(), inputs.size(), outputs.data(), outputs.size()),
               ge::GRAPH_SUCCESS);
     EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "InferShape"), 1);
     EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "CacheableTiling"), 1);

     ess->Clear();
     ASSERT_EQ(model_executor->Execute({i3.value}, inputs.data(), inputs.size(), outputs.data(), outputs.size()),
               ge::GRAPH_SUCCESS);
     EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "InferShape"), 1);
     EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "CacheableTiling"), 1);

     ess->Clear();
     ASSERT_EQ(model_executor->Execute({i3.value}, inputs.data(), inputs.size(), outputs.data(), outputs.size()),
               ge::GRAPH_SUCCESS);
     EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "InferShape"), 0);
     EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "CacheableTiling"), 0);
   }

   auto inputs = std::vector<Tensor *>({fake_tensors[0].holder.get(), fake_tensors[0].holder.get()});
   ess->Clear();
   ASSERT_EQ(model_executor->Execute({i3.value}, inputs.data(), inputs.size(), outputs.data(), outputs.size()),
             ge::GRAPH_SUCCESS);
   EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "InferShape"), 1);
   EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "CacheableTiling"), 1);

   inputs = std::vector<Tensor *>({fake_tensors[2].holder.get(), fake_tensors[2].holder.get()});
   ess->Clear();
   ASSERT_EQ(model_executor->Execute({i3.value}, inputs.data(), inputs.size(), outputs.data(), outputs.size()),
             ge::GRAPH_SUCCESS);
  
   EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "InferShape"), 0);
   EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "CacheableTiling"), 0);

   ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
   rtStreamDestroy(stream);
 }

// 测试aicpu单算子，产生updateshapeext kernel的情况
/**
 * 用例描述：aicpu算子、shape出现3次场景
 * 预置条件：
 * 1. aicpu单算子构图
 * 2. aicpu算子执行桩
 * 3. 输入shape构造
 *
 * 预期结果
 * 1. 命中，无host kernel执行、无infershape kernel执行
 */
TEST_F(HostCacheTest, aicpu_single_op_cache_hit) {
  auto graph = ShareGraph::ThirdAicpuOpGraph();
  graph->FindNode("add1")->GetOpDesc()->SetOpKernelLibName(ge::kEngineNameAiCpuTf.c_str());
  graph->FindNode("nonzero")->GetOpDesc()->SetOpKernelLibName(ge::kEngineNameAiCpuTf.c_str());
  graph->TopologicalSorting();
  auto add_op_desc = graph->FindNode("add1")->GetOpDesc();
  const ge::OpKernelBinPtr bin_ptr = add_op_desc->TryGetExtAttr<ge::OpKernelBinPtr>(ge::OP_EXTATTR_CUSTAICPU_KERNEL, nullptr);
  // ASSERT_NE(bin_ptr, nullptr);

  GeModelBuilder builder(graph);
  AiCpuTfTaskDefFaker aicpu_task_def_faker;
  auto ge_root_model = builder.AddTaskDef("Add", aicpu_task_def_faker.SetNeedMemcpy(false))
                              .AddTaskDef("NonZero", aicpu_task_def_faker.SetNeedMemcpy(false))
                              .BuildGeRootModel();
  GertRuntimeStub runtime_stub;
  runtime_stub.GetKernelStub().StubTiling();

  builder.AddCustAicpuKernelStore("add1");
  bg::ValueHolder::PopGraphFrame();  // 不需要BgTest自带的Frame
  auto exe_graph = ModelConverter().ConvertGeModelToExecuteGraph(ge_root_model);
  ASSERT_NE(exe_graph, nullptr);

  ge::DumpGraph(exe_graph.get(), "aicpu_single_op_cache_hit");

  auto model_executor = ModelV2Executor::Create(exe_graph, ge_root_model);
  ASSERT_NE(model_executor, nullptr);

  auto ess = StartExecutorStatistician(model_executor);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  auto i0 = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT).Shape({2, 3, 4, 6}).Build();
  auto i1 = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT).Shape({2, 3, 4, 6}).Build();
  auto inputs0 = std::vector<Tensor *>({i0.GetTensor(), i1.GetTensor()});

  auto output_holder = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT16)
      .Format(ge::FORMAT_ND)
      .Shape({2, 3, 4, 6})
      .Build();
  std::vector<Tensor *> outputs{output_holder.GetTensor()};

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  ess->Clear();
  // shape出现5次，缓存命中
  {
    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("NonZero", "UpdateExtShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("NonZero", "UpdateAicpuIoAddr"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("NonZero", "UpdateExtShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("NonZero", "UpdateAicpuIoAddr"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "InferShape"), 0);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "UpdateExtShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("NonZero", "UpdateExtShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("NonZero", "UpdateAicpuIoAddr"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "InferShape"), 0);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "UpdateExtShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("NonZero", "UpdateExtShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("NonZero", "UpdateAicpuIoAddr"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "InferShape"), 0);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("Add", "UpdateExtShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("NonZero", "UpdateExtShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("NonZero", "UpdateAicpuIoAddr"), 1);
    ess->Clear();
  }
  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}

/**
 * 用例描述：测试不设置host cache capacity或者host cache capacity设置不正确的场景
 * 预置条件：
 * 1. 单输入
 * 2. aicore算子执行桩
 * 3. 输入shape构造
 *
 * 预期结果
 * 1. 构造model executor成功，但没有使能host cache
 */
TEST_F(HostCacheTest, host_cache_capacity_no_ok) {
  setenv("HOST_CACHE_CAPACITY", "aa", 1);
  auto graph = ShareGraph::SingleInputAicoreGraph();
  graph->FindNode("cast")->GetOpDesc()->SetOpKernelLibName(ge::kEngineNameAiCore.c_str());
  graph->TopologicalSorting();
  GeModelBuilder builder(graph);
  AiCoreTaskDefFaker aicore_task_def_faker;
  auto ge_root_model =
      builder.AddTaskDef(Cast, AiCoreTaskDefFaker(Cast).WithHandle()).FakeTbeBin({Cast}).BuildGeRootModel();
  auto model_data_holder = ModelDataFaker().GeRootModel(ge_root_model).BuildUnknownShape();

  ge::graphStatus error_code = ge::GRAPH_SUCCESS;
  auto model_executor = LoadExecutorFromModelData(model_data_holder.Get(), error_code);
  ASSERT_EQ(error_code, ge::GRAPH_SUCCESS);

  setenv("HOST_CACHE_CAPACITY", "0", 1);
  model_executor = LoadExecutorFromModelData(model_data_holder.Get(), error_code);
  ASSERT_EQ(error_code, ge::GRAPH_SUCCESS);

  ExecutorTracerOn executor_tracer_on; // 开启trace
  auto ess = StartExecutorStatistician(model_executor);
  EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);

  void *device_block = (void *)0x01;
  auto output_holder = TensorFaker().Placement(kOnDeviceHbm).DataType(ge::DT_FLOAT16)
      .Format(ge::FORMAT_ND)
      .Shape({2048, 2, 3, 4})
      .Build();
  std::vector<Tensor *> outputs{output_holder.GetTensor()};

  auto i0 = FakeValue<Tensor>(Tensor{{{2, 3, 4, 6}, {2, 3, 4, 6}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnDeviceHbm,
                                     ge::DT_FLOAT16,
                                     device_block});
  auto i1 = FakeValue<Tensor>(Tensor{{{2, 3, 4, 5}, {2, 3, 4, 5}},
                                     {ge::FORMAT_ND, ge::FORMAT_ND, {}},
                                     kOnDeviceHbm,
                                     ge::DT_FLOAT16,
                                     device_block});
  auto inputs0 = std::vector<Tensor *>({i0.holder.get()});
  auto inputs1 = std::vector<Tensor *>({i1.holder.get()});

  rtStream_t stream;
  ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
  auto i3 = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
  ess->Clear();

  // 场景3： 单输入，shape出现3次，缓存命中
  {
    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "CacheableTiling"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "CacheableTiling"), 1);
    ess->Clear();

    ASSERT_EQ(model_executor->Execute({i3.value}, inputs0.data(), inputs0.size(), outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "InferShape"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType(Cast, "CacheableTiling"), 1);
    ess->Clear();
  }

  ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
  rtStreamDestroy(stream);
}
} // namespace gert