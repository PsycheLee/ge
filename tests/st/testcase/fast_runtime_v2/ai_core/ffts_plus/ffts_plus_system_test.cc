/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "runtime/model_v2_executor.h"
#include "framework/common/ge_types.h"
#include "exe_graph/runtime/kernel_context.h"
#include "engine/aicore/fe_rt2_common.h"
#include <gtest/gtest.h>
#include "lowering/model_converter.h"
#include "exe_graph/runtime/tiling_context.h"
#include "lowering/graph_converter.h"
#include "register/op_impl_registry.h"
#include "register/op_tiling_registry.h"
#include "framework/runtime/executor_option/multi_thread_executor_option.h"
#include "core/executor/multi_thread_topological/executor/schedule/producer/task_producer_factory.h"
#include "core/executor/multi_thread_topological/executor/schedule/config/task_scheduler_config.h"
// stub and faker
#include "faker/global_data_faker.h"
#include "common/share_graph.h"
#include "common/sgt_slice_type.h"
#include "faker/ge_model_builder.h"
#include "faker/fake_value.h"
#include "faker/magic_ops.h"
#include "stub/gert_runtime_stub.h"
#include "check/executor_statistician.h"
#include "op_tiling/op_tiling_constants.h"
#include "graph_builder/bg_tiling.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/graph_dump_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "framework/common/types.h"
#include "ut/ge/ffts_plus_proto_tools.h"
#include "ut/ge/test_tools_task_info.h"
#include "framework/executor/ge_executor.h"
#include "depends/runtime/src/runtime_stub.h"
#include "graph/load/model_manager/task_info/task_info.h"
#include "engine/ffts_plus/converter/ffts_plus_common.h"
#include "engine/ffts_plus/converter/ffts_plus_proto_transfer.h"
#include "kernel/memory/caching_mem_allocator.h"
#include "kernel/memory/ffts_mem_allocator.h"
#include "graph_tuner/rt2_src/graph_tunner_rt2_stub.h"
#include "faker/space_registry_faker.h"
#include "register/opp_so_manager.h"
#include "common/global_variables/diagnose_switch.h"
#include "graph/load/model_manager/davinci_model.h"
#include "runtime/subscriber/global_dumper.h"

#include "macro_utils/dt_public_scope.h"
#include "engine/ffts_plus/converter/sgt_plugin_manager.h"
#include "common/dump/exception_dumper.h"
#include "subscriber/dumper/executor_dumper.h"
#include "register/kernel_registry.h"
#include "macro_utils/dt_public_unscope.h"

#include "../aicore_exe_graph_check.h"
using namespace std;
using namespace testing;
using namespace ge;

namespace gert {
namespace {

}  // namespace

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

ge::graphStatus InferShapeTest1(InferShapeContext *context) {
  auto input_shape_0 = *context->GetInputShape(0);
  auto input_shape_1 = *context->GetInputShape(1);
  auto output_shape = context->GetOutputShape(0);
  if (input_shape_0.GetDimNum() != input_shape_1.GetDimNum()) {
    GELOGE(ge::PARAM_INVALID, "Add param invalid, node:[%s], input_shape_0.GetDimNum() is %zu,  input_shape_1.GetDimNum() is %zu",
           context->GetNodeName(), input_shape_0.GetDimNum(), input_shape_1.GetDimNum());
    return ge::GRAPH_FAILED;
  }
  output_shape->SetDimNum(input_shape_0.GetDimNum());
  GELOGD("InferShapeTest1 %zu", input_shape_0.GetDimNum());
  for (size_t i = 0; i < input_shape_0.GetDimNum(); ++i) {
    output_shape->SetDim(i, std::max(input_shape_0.GetDim(i), input_shape_1.GetDim(i)));
    GELOGD("InferShapeTest1 index:%zu, val:%u.", i, output_shape->GetDim(i));
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferEmptyShape(InferShapeContext *context) {
  auto input_shape_0 = *context->GetInputShape(0);
  auto input_shape_1 = *context->GetInputShape(1);
  auto output_shape = context->GetOutputShape(0);
  if (input_shape_0.GetDimNum() != input_shape_1.GetDimNum()) {
    GELOGE(ge::PARAM_INVALID, "Add param invalid, node:[%s], input_shape_0.GetDimNum() is %zu,  input_shape_1.GetDimNum() is %zu",
           context->GetNodeName(), input_shape_0.GetDimNum(), input_shape_1.GetDimNum());
    return ge::GRAPH_FAILED;
  }
  output_shape->SetDimNum(input_shape_0.GetDimNum());
  GELOGD("InferEmptyShape %zu", input_shape_0.GetDimNum());
  for (size_t i = 0; i < input_shape_0.GetDimNum(); ++i) {
    output_shape->SetDim(i, 0);
    GELOGD("InferEmptyShape index:%zu, val:%u.", i, output_shape->GetDim(i));
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShapeFake(InferShapeContext *context) {
  auto input_shape_0 = *context->GetInputShape(0);
  auto output_shape = context->GetOutputShape(0);
  output_shape->SetDimNum(input_shape_0.GetDimNum());
  GELOGD("InferShapeFake %zu", input_shape_0.GetDimNum());
  for (size_t i = 0; i < input_shape_0.GetDimNum(); ++i) {
    output_shape->SetDim(i, input_shape_0.GetDim(i));
    GELOGD("InferShapeFake index:%zu, val:%u.", i, output_shape->GetDim(i));
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingParseTEST(gert::KernelContext *kernel_context) {
  (void)kernel_context;
  GELOGD("TilingParseTEST");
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

// 本用例需要特殊适配，不是仅仅load default space registry就可以的
class FFTSLoweringST : public testing::Test {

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
 public:
  void TestFFTSSingleLowering(GeRootModelPtr &root_model, LoweringGlobalData &global_data, bool expect,
                              std::vector<JudgeInfo> &judge_v) {
    auto graph = root_model->GetRootGraph();
    ASSERT_NE(graph, nullptr);
    graph->TopologicalSorting();
    ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
    model_desc_holder.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
    auto graph_convert = GraphConverter().SetModelDescHolder(&model_desc_holder);
    bg::ValueHolder::PopGraphFrame();
    auto exe_graph = graph_convert.ConvertComputeGraphToExecuteGraph(graph, global_data);
    if (expect) {
      ASSERT_NE(exe_graph, nullptr);
    } else {
      ASSERT_EQ(exe_graph, nullptr);
      return;
    }
    for (auto &judge_info : judge_v) {
      ASSERT_EQ(Judge2KernelPriority(exe_graph, judge_info), true);
    }
    ge::DumpGraph(exe_graph.get(), "LoweringSingleFFTSGraph");

    auto model_executor = ModelV2Executor::Create(exe_graph, root_model);
    ASSERT_NE(model_executor, nullptr);

    auto ess = StartExecutorStatistician(model_executor);

    EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);
    FakeTensors inputs = FakeTensors({4, 4, 4, 4}, 2);
    auto output = TensorFaker().Shape({4,4,4,4}).DataType(ge::DT_INT64).Build();
    std::vector<Tensor *> outputs{output.GetTensor()};

    rtStream_t stream;
    ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
    auto stream_value = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

    ess->Clear();
    ASSERT_EQ(model_executor->Execute({stream_value.value}, inputs.GetTensorList(), inputs.size(),
                                      outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    ess->PrintExecutionSummary();

    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("CONV2D_T", "FFTSNodeThread"), 1);

    Shape expect_out_shape = {4, 4, 4, 4};
    EXPECT_EQ(outputs.data
              ()[0]->GetShape().GetStorageShape(), expect_out_shape);

    ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
    rtStreamDestroy(stream);
  }
  void TestFFTSLowering(GeRootModelPtr &root_model, LoweringGlobalData &global_data, const bool dump_flag, bool is_empty) {
    auto graph = root_model->GetRootGraph();
    if (dump_flag) {
      setenv("NPU_COLLECT_PATH_EXE", "dump", true);
      ge::diagnoseSwitch::EnableExceptionDump();
    }
    ASSERT_NE(graph, nullptr);
    ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
    model_desc_holder.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
    auto graph_convert = GraphConverter().SetModelDescHolder(&model_desc_holder);
    bg::ValueHolder::PopGraphFrame();
    auto exe_graph = graph_convert.ConvertComputeGraphToExecuteGraph(graph, global_data);
    ASSERT_NE(exe_graph, nullptr);
    ge::DumpGraph(exe_graph.get(), "LoweringFFTSGraph");

    auto model_executor = ModelV2Executor::Create(exe_graph, root_model);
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
    ASSERT_EQ(model_executor->Execute({stream_value.value}, inputs.GetTensorList(), inputs.size(),
                                      outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    ess->PrintExecutionSummary();

    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("CONV2D_T", "FFTSNodeThread"), 1);
    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("REDUCE_T", "AICoreUpdateContext"), 1);
    if (is_empty) {
      EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("ADD_T", "SetNodeSkipCtx"), 1);
      Shape expect_out_shape = {0, 0, 0, 0};
      EXPECT_EQ(outputs.data()[0]->GetShape().GetStorageShape(), expect_out_shape);
    } else {
      EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("ADD_T", "SetNodeSkipCtx"), 0);
      Shape expect_out_shape = {4, 4, 4, 4};
      EXPECT_EQ(outputs.data()[0]->GetShape().GetStorageShape(), expect_out_shape);
    }

    if (dump_flag) {
      rtExceptionInfo info;
      info.taskid = 0;
      info.streamid = 0;
      info.expandInfo.type = RT_EXCEPTION_FFTS_PLUS;
      info.expandInfo.u.fftsPlusInfo.contextId = 0;
      info.expandInfo.u.fftsPlusInfo.threadId = 2;
      auto ins = GlobalDumper::GetInstance();
      ins->AddExceptionInfo(info);
      ins->MutableExceptionDumper()->Clear();
      ge::diagnoseSwitch::DisableDumper();
      unsetenv("NPU_COLLECT_PATH_EXE");
      remove("dump");
    }
    ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
    rtStreamDestroy(stream);
  }
  void TestFFTSStaticLowering(GeRootModelPtr &root_model, LoweringGlobalData &global_data) {
    auto graph = root_model->GetRootGraph();
    ASSERT_NE(graph, nullptr);
    graph->TopologicalSorting();
    ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
    model_desc_holder.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
    auto graph_convert = GraphConverter().SetModelDescHolder(&model_desc_holder);
    bg::ValueHolder::PopGraphFrame();
    auto exe_graph = graph_convert.ConvertComputeGraphToExecuteGraph(graph, global_data);
    ASSERT_NE(exe_graph, nullptr);
    ge::DumpGraph(exe_graph.get(), "LoweringFFTSManualStaticGraph");

    auto model_executor = ModelV2Executor::Create(exe_graph, root_model);
    ASSERT_NE(model_executor, nullptr);

    auto ess = StartExecutorStatistician(model_executor);

    EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);
    FakeTensors inputs = FakeTensors({6, 4, 4, 4}, 2);
    auto output = TensorFaker().Shape({3,4,4,4}).DataType(ge::DT_INT64).Build();
    std::vector<Tensor *> outputs{output.GetTensor()};

    rtStream_t stream;
    ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
    auto stream_value = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

    ess->Clear();
    ASSERT_EQ(model_executor->Execute({stream_value.value}, inputs.GetTensorList(), inputs.size(),
                                      outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    ess->PrintExecutionSummary();

    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("CONV2D_T", "StaManualUpdateContext"), 1);

    Shape expect_out_shape = {3, 4, 4, 4};
    EXPECT_EQ(outputs.data()[0]->GetShape().GetStorageShape(), expect_out_shape);

    ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
    rtStreamDestroy(stream);
  }
  void TestFFTSAutoStaticLowering(GeRootModelPtr &root_model, LoweringGlobalData &global_data) {
    auto graph = root_model->GetRootGraph();
    ASSERT_NE(graph, nullptr);
    graph->TopologicalSorting();
    ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
    model_desc_holder.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
    auto graph_convert = GraphConverter().SetModelDescHolder(&model_desc_holder);
    bg::ValueHolder::PopGraphFrame();
    auto exe_graph = graph_convert.ConvertComputeGraphToExecuteGraph(graph, global_data);
    ASSERT_NE(exe_graph, nullptr);
    ge::DumpGraph(exe_graph.get(), "LoweringFFTSAutoStaticGraph");

    auto model_executor = ModelV2Executor::Create(exe_graph, root_model);
    ASSERT_NE(model_executor, nullptr);

    auto ess = StartExecutorStatistician(model_executor);

    EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);
    FakeTensors inputs = FakeTensors({6, 4, 4, 4}, 2);
    auto output = TensorFaker().Shape({3,4,4,4}).DataType(ge::DT_INT64).Build();
    std::vector<Tensor *> outputs{output.GetTensor()};

    rtStream_t stream;
    ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
    auto stream_value = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));

    ess->Clear();
    ASSERT_EQ(model_executor->Execute({stream_value.value}, inputs.GetTensorList(), inputs.size(),
                                      outputs.data(), outputs.size()),
              ge::GRAPH_SUCCESS);
    ess->PrintExecutionSummary();

    EXPECT_EQ(ess->GetExecuteCountByNodeTypeAndKernelType("CONV2D_T", "StaAutoUpdateContext"), 1);

    Shape expect_out_shape = {3, 4, 4, 4};
    EXPECT_EQ(outputs.data()[0]->GetShape().GetStorageShape(), expect_out_shape);

    ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
    rtStreamDestroy(stream);
  }
  void TestFFTSByMultiThreadExecutor(GeRootModelPtr &root_model, LoweringGlobalData &global_data,
                                     TaskProducerType type) {
    auto graph = root_model->GetRootGraph();
    ASSERT_NE(graph, nullptr);
    graph->TopologicalSorting();
    ModelDescHolder model_desc_holder = ModelDescHolderFaker().Build();
    model_desc_holder.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
    auto graph_convert = GraphConverter().SetModelDescHolder(&model_desc_holder);
    auto exe_graph = graph_convert.ConvertComputeGraphToExecuteGraph(graph, global_data);
    ASSERT_NE(exe_graph, nullptr);
    ge::DumpGraph(exe_graph.get(), "LoweringFFTSGraph");

    TaskProducerFactory::GetInstance().SetProducerType(type);
    ASSERT_EQ(TaskProducerFactory::GetInstance().GetProducerType(), type);
    auto option = MultiThreadExecutorOption(kLeastThreadNumber);
    auto model_executor = ModelV2Executor::Create(exe_graph, option, root_model);
    ASSERT_NE(model_executor, nullptr);

    EXPECT_EQ(model_executor->Load(), ge::GRAPH_SUCCESS);
    FakeTensors inputs = FakeTensors({4, 4, 4, 4}, 3);
    auto output = TensorFaker().Shape({4, 4, 4, 4}).DataType(ge::DT_INT64).Build();
    std::vector<Tensor *> outputs{output.GetTensor()};

    rtStream_t stream;
    ASSERT_EQ(rtStreamCreate(&stream, static_cast<int32_t>(RT_STREAM_PRIORITY_DEFAULT)), RT_ERROR_NONE);
    auto stream_value = FakeValue<uint64_t>(reinterpret_cast<uint64_t>(stream));
    ASSERT_EQ(model_executor->Execute({stream_value.value}, inputs.GetTensorList(), inputs.size(), outputs.data(),
                                      outputs.size()),
              ge::GRAPH_SUCCESS);

    Shape expect_out_shape = {4, 4, 4, 4};
    EXPECT_EQ(outputs.data()[0]->GetShape().GetStorageShape(), expect_out_shape);

    ASSERT_EQ(model_executor->UnLoad(), ge::GRAPH_SUCCESS);
    rtStreamDestroy(stream);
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
  ge::TensorUtils::SetSize(*shape_const->GetOpDesc()->MutableOutputDesc(0), 32);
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

  AttrUtils::SetStr(root_graph->FindNode("PartitionedCall_0")->GetOpDesc(), ge::ATTR_NAME_FFTS_PLUS_SUB_GRAPH, "ffts_plus");
  AttrUtils::SetInt(root_graph->FindNode("_arg_0")->GetOpDesc(), "index", 0);
  AttrUtils::SetInt(root_graph->FindNode("_arg_1")->GetOpDesc(), "index", 1);

  DEF_GRAPH(g2) {
    auto data_0 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 0);
    auto data_1 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 1);
    auto conv_0 = OP_CFG("CONV2D_T")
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
  SetGraphOutShapeRange(ffts_plus_graph);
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

void BuildFftsPlusGraphAndTaskDef(GeRootModelPtr &root_model, LoweringGlobalData &global_data, bool is_empty_tensor) {
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_plus_graph;
  TBEKernelStore tbe_kernel_store;
  BuildFftsPlusGraph(root_graph, ffts_plus_graph, &tbe_kernel_store);
  root_graph->TopologicalSorting();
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
  SetGraphOutShapeRange(ffts_plus_graph);
  // test add empty tensor
  if (is_empty_tensor) {
    std::vector<std::pair<int64_t, int64_t>> shape_range = {{1, 100}, {0, 100}, {4, 4}};
    for (auto &output_tensor : node->GetOpDesc()->GetAllOutputsDescPtr()) {
      output_tensor->SetShapeRange(shape_range);
    }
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
  (void)ge::AttrUtils::SetListInt(node2->GetOpDesc(), kContextIdList, ctx_id_vec);

  auto &label_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  label_def.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_LABEL));
  std::vector<int32_t> all_ctx_id_vec = {7};
  (void)ge::AttrUtils::SetListInt(ffts_plus_graph, "_all_ctx_id_list", all_ctx_id_vec);
  domi::FftsPlusSqeDef* ffts_plus_sqe = ffts_plus_task_def.mutable_ffts_plus_sqe();
  ffts_plus_sqe->set_ready_context_num(8);
  ffts_plus_sqe->set_total_context_num(8);

  auto part_node = root_graph->FindNode("PartitionedCall_0");
  (void)ge::AttrUtils::SetStr(part_node->GetOpDesc(), ge::kAttrLowingFunc, ge::kFFTSGraphLowerFunc);

  root_model = GeModelBuilder(root_graph).BuildGeRootModel();
  global_data = GlobalDataFaker(root_model).Build();

  global_data.AddCompiledResult(part_node, {{task_def}});
  auto &space_registry = gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry();
  global_data.SetSpaceRegistry(space_registry);
  OpImplRegistryHolderPtr registry_holder = make_shared<OpImplRegistryHolder>();
  registry_holder->GetTypesToImpl()["CONV2D_T"].infer_shape = InferShapeTest1;
  registry_holder->GetTypesToImpl()["CONV2D_T"].tiling = TilingTestSuccess;
  registry_holder->GetTypesToImpl()["CONV2D_T"].tiling_parse = TilingParseTEST;
  if (is_empty_tensor) {
    auto add_impl = const_cast<OpImplKernelRegistry::OpImplFunctionsV2*>(space_registry->GetOpImpl("ADD_T"));
    if (add_impl != nullptr) {
      add_impl->infer_shape = InferEmptyShape;
    } else {
      registry_holder->GetTypesToImpl()["ADD_T"].infer_shape = InferEmptyShape;
    }
  } else {
    registry_holder->GetTypesToImpl()["ADD_T"].infer_shape = InferShapeTest1;
  }
  registry_holder->GetTypesToImpl()["ADD_T"].tiling = TilingTestSuccess;
  registry_holder->GetTypesToImpl()["ADD_T"].tiling_parse = TilingParseTEST;
  registry_holder->GetTypesToImpl()["REDUCE_T"].infer_shape = InferShapeTest2;
  registry_holder->GetTypesToImpl()["REDUCE_T"].tiling = TilingTestSuccess;
  registry_holder->GetTypesToImpl()["REDUCE_T"].tiling_parse = TilingParseTEST;
  registry_holder->GetTypesToImpl()["RELU_T"].infer_shape = InferShapeTest2;
  registry_holder->GetTypesToImpl()["RELU_T"].tiling = TilingTestSuccess;
  registry_holder->GetTypesToImpl()["RELU_T"].tiling_parse = TilingParseTEST;
  registry_holder->GetTypesToImpl()["Reshape"].infer_shape = InferShapeTest1;
  space_registry->AddRegistry(registry_holder);
}

TEST_F(FFTSLoweringST, ffts_plus_lowering_success) {
  GeRootModelPtr root_model;
  LoweringGlobalData global_data;
  BuildFftsPlusGraphAndTaskDef(root_model, global_data, false);
  TestFFTSLowering(root_model, global_data, false, false);
}

TEST_F(FFTSLoweringST, ffts_plus_lowering_with_empty_tensor_success) {
  GeRootModelPtr root_model;
  LoweringGlobalData global_data;
  BuildFftsPlusGraphAndTaskDef(root_model, global_data, true);
  TestFFTSLowering(root_model, global_data, false, true);
  auto &space_registry = gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry();
  auto add_impl = const_cast<OpImplKernelRegistry::OpImplFunctionsV2*>(space_registry->GetOpImpl("ADD_T"));
  if (add_impl != nullptr) {
    add_impl->infer_shape = InferShapeTest1;
  }
}

TEST_F(FFTSLoweringST, ffts_plus_static_lowering_success) {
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
  auto root_model = GeModelBuilder(root_graph).BuildGeRootModel();
  LoweringGlobalData global_data = GlobalDataFaker(root_model).Build();
  global_data.AddCompiledResult(part_node, {{task_def}});
  global_data.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
  TestFFTSStaticLowering(root_model, global_data);
}

TEST_F(FFTSLoweringST, ffts_plus_auto_static_lowering_success) {
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_plus_graph;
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
  auto root_model = GeModelBuilder(root_graph).BuildGeRootModel();
  LoweringGlobalData global_data = GlobalDataFaker(root_model).Build();
  global_data.AddCompiledResult(part_node, {{task_def}});
  global_data.SetSpaceRegistry(gert::DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());

  TestFFTSAutoStaticLowering(root_model, global_data);
}

TEST_F(FFTSLoweringST, ffts_plus_lowering_single_success) {
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_plus_graph;
  TBEKernelStore tbe_kernel_store;
  BuildFftsPlusSingleOpGraph(root_graph, ffts_plus_graph, &tbe_kernel_store);
  // Build FftsTaskDef.
  std::shared_ptr<domi::ModelTaskDef> model_task_def= MakeShared<domi::ModelTaskDef>();
  auto &task_def = *model_task_def->add_task();
  InitFftsplusTaskDef(ffts_plus_graph, task_def);
  auto &ffts_plus_task_def = *task_def.mutable_ffts_plus_task();

  auto &ctx_def_0 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_0.set_context_id(0);
  ctx_def_0.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_LABEL));
  (void)ctx_def_0.mutable_label_ctx();

  auto &ctx_def_1 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_1.set_context_id(1);
  ctx_def_1.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AT_START));
  (void)ctx_def_1.mutable_at_start_ctx();

  auto &ctx_def_2 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_2.set_context_id(2);
  ctx_def_2.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AICORE));
  auto aic_ctx_def2 = ctx_def_2.mutable_aic_aiv_ctx();
  aic_ctx_def2->set_atm(0);
  aic_ctx_def2->set_thread_dim(0);

  auto &ctx_def_3 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_3.set_context_id(3);
  ctx_def_3.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AICORE));
  auto aic_ctx_def3 = ctx_def_3.mutable_aic_aiv_ctx();
  aic_ctx_def3->set_atm(0);
  aic_ctx_def3->set_thread_dim(0);

  auto &ctx_def_4 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_4.set_context_id(4);
  ctx_def_4.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AT_END));

  auto &ctx_def_5 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_5.set_context_id(5);
  ctx_def_5.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_LABEL));

  auto &ctx_def_6 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_6.set_context_id(6);
  ctx_def_6.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_FLUSH_DATA));
  auto data_ctx_def6 = ctx_def_6.mutable_data_ctx();
  data_ctx_def6->set_atm(1);

  auto &ctx_def_7 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_7.set_context_id(7);
  ctx_def_7.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_FLUSH_DATA));
  auto data_ctx_def7 = ctx_def_7.mutable_data_ctx();
  data_ctx_def7->set_atm(1);

  auto &ctx_def_8 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_8.set_context_id(8);
  ctx_def_8.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_FLUSH_DATA));
  auto data_ctx_def8 = ctx_def_8.mutable_data_ctx();
  data_ctx_def8->set_atm(1);

  auto &ctx_def_9 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_9.set_context_id(9);
  ctx_def_9.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_FLUSH_DATA));
  auto data_ctx_def9 = ctx_def_9.mutable_data_ctx();
  data_ctx_def9->set_atm(1);

  auto &ctx_def_10 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_10.set_context_id(10);
  ctx_def_10.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_WRITEBACK_DATA));
  auto data_ctx_def10 = ctx_def_10.mutable_data_ctx();
  data_ctx_def10->set_atm(1);

  auto &ctx_def_11 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_11.set_context_id(11);
  ctx_def_11.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_WRITEBACK_DATA));
  auto data_ctx_def11 = ctx_def_11.mutable_data_ctx();
  data_ctx_def11->set_atm(1);

  auto &ctx_def_12 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_12.set_context_id(12);
  ctx_def_12.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_WRITEBACK_DATA));
  auto data_ctx_def12 = ctx_def_12.mutable_data_ctx();
  data_ctx_def12->set_atm(1);

  auto &ctx_def_13 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_13.set_context_id(13);
  ctx_def_13.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_WRITEBACK_DATA));
  auto data_ctx_def13 = ctx_def_13.mutable_data_ctx();
  data_ctx_def13->set_atm(1);

  auto &ctx_def_14 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_14.set_context_id(14);
  ctx_def_14.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AIV));
  auto atomic_ctx_def = ctx_def_14.mutable_aic_aiv_ctx();
  atomic_ctx_def->set_atm(1);

  auto &ctx_def_15 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_15.set_context_id(15);
  ctx_def_15.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AIV));
  auto atomic_ctx_def1 = ctx_def_15.mutable_aic_aiv_ctx();
  atomic_ctx_def1->set_atm(1);

  domi::FftsPlusSqeDef* ffts_plus_sqe = ffts_plus_task_def.mutable_ffts_plus_sqe();
  ffts_plus_sqe->set_ready_context_num(16);
  ffts_plus_sqe->set_total_context_num(16);

  auto conv_node = ffts_plus_graph->FindNode("sgt_graph/Conv2D");
  std::vector<uint32_t> ctx_id_vec = {2, 3};
  (void)ge::AttrUtils::SetListInt(conv_node->GetOpDesc(), kContextIdList, ctx_id_vec);

  std::vector<int64_t> clean_output_indexes = {0};
  (void)ge::AttrUtils::SetListInt(conv_node->GetOpDesc(), ge::ATOMIC_ATTR_OUTPUT_INDEX, clean_output_indexes);
  std::vector<uint32_t> atomic_ctx_id_vec = {14, 15};
  (void)ge::AttrUtils::SetListInt(conv_node->GetOpDesc(), kAtomicCtxIdList, atomic_ctx_id_vec);
  int64_t atom_max_size = 32;
  (void)ge::AttrUtils::SetInt(conv_node->GetOpDesc(), bg::kMaxAtomicCleanTilingSize, atom_max_size);
  std::string op_compile_info_json = R"({"_workspace_size_list":[32], "vars":{"ub_size": 12, "core_num": 2}})";
  ge::AttrUtils::SetStr(conv_node->GetOpDesc(), optiling::ATOMIC_COMPILE_INFO_JSON, op_compile_info_json);

  std::vector<uint32_t> idx_vec = {0};
  (void)ge::AttrUtils::SetListInt(conv_node->GetOpDesc(), "prefetch_idx", idx_vec);
  (void)ge::AttrUtils::SetListInt(conv_node->GetOpDesc(), "write back_idx", idx_vec);

  std::vector<std::vector<int64_t>> pre_id_vv = {{6,8}, {7, 9}};
  std::vector<std::vector<int64_t>> wri_id_vv = {{10,12}, {11, 13}};
  (void)ge::AttrUtils::SetListListInt(conv_node->GetOpDesc(), "_data_prefetch_ctx_id_list", pre_id_vv);
  (void)ge::AttrUtils::SetListListInt(conv_node->GetOpDesc(), "_write_back_ctx_id_list", wri_id_vv);

  std::vector<uint32_t> all_id_vec = {0, 1, 4, 5};
  (void)ge::AttrUtils::SetListInt(ffts_plus_graph, "_all_ctx_id_list", all_id_vec);

  auto part_node = root_graph->FindNode("PartitionedCall_0");
  (void)ge::AttrUtils::SetStr(part_node->GetOpDesc(), ge::kAttrLowingFunc, ge::kFFTSGraphLowerFunc);

  auto root_model = GeModelBuilder(root_graph).BuildGeRootModel();
  LoweringGlobalData global_data = GlobalDataFaker(root_model).Build();
  global_data.AddCompiledResult(part_node, {{task_def}});
  global_data.SetSpaceRegistry(DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());

  OpImplRegistryHolderPtr registry_holder = make_shared<OpImplRegistryHolder>();
  registry_holder->GetTypesToImpl()["CONV2D_T"].infer_shape = InferShapeTest1;
  registry_holder->GetTypesToImpl()["CONV2D_T"].tiling = TilingTestSuccess;
  registry_holder->GetTypesToImpl()["CONV2D_T"].tiling_parse = TilingParseTEST;
  DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry()->AddRegistry(registry_holder);

  std::vector<JudgeInfo> judge_v;
  JudgeInfo info = {"sgt_graph/Conv2D", "InferShape", "sgt_graph/Conv2D", "FFTSNodeThread"};
  judge_v.emplace_back(info);
  info = {"sgt_graph/Conv2D", "FFTSNodeThread", "sgt_graph/Conv2D", "AICoreUpdateContext"};
  judge_v.emplace_back(info);
  info = {"sgt_graph/Node_Output", "LaunchFFTSPlusTaskNoCopy", "sgt_graph/Conv2D", "FreeMemory"};
  judge_v.emplace_back(info);
  info = {"sgt_graph/Node_Output", "LaunchFFTSPlusTaskNoCopy", "sgt_graph/Node_Output", "RecycleFftsMems"};
  judge_v.emplace_back(info);
  TestFFTSSingleLowering(root_model, global_data, true, judge_v);
  global_data = GlobalDataFaker(root_model).Build();
  global_data.AddCompiledResult(part_node, {{task_def}});
  global_data.SetSpaceRegistry(DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
  conv_node->GetOpDesc()->SetOpKernelLibName(ge::kEngineNameDvpp);
  auto model_desc_holder = ModelDescHolderFaker().Build();
  auto exe_graph = GraphConverter().SetModelDescHolder(&model_desc_holder).ConvertComputeGraphToExecuteGraph(root_graph, global_data);
  ASSERT_EQ(exe_graph, nullptr);
}

TEST_F(FFTSLoweringST, ffts_plus_lowering_single_fail) {
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_plus_graph;
  TBEKernelStore tbe_kernel_store;
  BuildFftsPlusSingleOpGraph(root_graph, ffts_plus_graph, &tbe_kernel_store);
  // Build FftsTaskDef.
  std::shared_ptr<domi::ModelTaskDef> model_task_def= MakeShared<domi::ModelTaskDef>();
  auto &task_def = *model_task_def->add_task();
  InitFftsplusTaskDef(ffts_plus_graph, task_def);
  auto &ffts_plus_task_def = *task_def.mutable_ffts_plus_task();

  auto &ctx_def_0 = *ffts_plus_task_def.add_ffts_plus_ctx();
  ctx_def_0.set_context_id(0);
  ctx_def_0.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_LABEL));
  (void)ctx_def_0.mutable_label_ctx();

  domi::FftsPlusSqeDef* ffts_plus_sqe = ffts_plus_task_def.mutable_ffts_plus_sqe();
  ffts_plus_sqe->set_ready_context_num(1);
  ffts_plus_sqe->set_total_context_num(1);

  auto conv_node = ffts_plus_graph->FindNode("sgt_graph/Conv2D");
  auto part_node = root_graph->FindNode("PartitionedCall_0");
  (void)ge::AttrUtils::SetStr(part_node->GetOpDesc(), ge::kAttrLowingFunc, ge::kFFTSGraphLowerFunc);
  auto root_model = GeModelBuilder(root_graph).BuildGeRootModel();
  LoweringGlobalData global_data = GlobalDataFaker(root_model).Build();
  global_data.AddCompiledResult(part_node, {{task_def}});
  global_data.SetSpaceRegistry(DefaultOpImplSpaceRegistry::GetInstance().GetDefaultSpaceRegistry());
  conv_node->GetOpDesc()->SetOpKernelLibName(ge::kEngineNameDvpp);
  std::vector<JudgeInfo> judge_v;
  TestFFTSSingleLowering(root_model, global_data, false, judge_v);
}

TEST_F(FFTSLoweringST, ffts_plus_memory_alloc) {
  auto level_1_allocator = memory::CachingMemAllocator::GetAllocator();
  ASSERT_TRUE(level_1_allocator != nullptr);
  auto level_2_allocator = memory::FftsMemAllocator::GetAllocator(*level_1_allocator, 4U);
  ASSERT_TRUE(level_2_allocator != nullptr);
  auto span1 = level_2_allocator->Malloc(1024U);
  ASSERT_TRUE(span1 != nullptr);
  span1->Free();
  level_2_allocator->Recycle();
  ASSERT_EQ(0, level_2_allocator->GetOccupiedSpanCount());
}

TEST_F(FFTSLoweringST, ffts_plus_multi_thread_executor_split_by_kernel_success) {
  GeRootModelPtr root_model;
  LoweringGlobalData global_data;
  BuildFftsPlusGraphAndTaskDef(root_model, global_data, false);
  TestFFTSByMultiThreadExecutor(root_model, global_data, TaskProducerType::KERNEL);
}

TEST_F(FFTSLoweringST, ffts_plus_multi_thread_executor_split_by_chain_success) {
  GeRootModelPtr root_model;
  LoweringGlobalData global_data;
  BuildFftsPlusGraphAndTaskDef(root_model, global_data, false);
  TestFFTSByMultiThreadExecutor(root_model, global_data, TaskProducerType::CHAIN);
}

TEST_F(FFTSLoweringST, ffts_plus_multi_thread_executor_split_by_op_success) {
  GeRootModelPtr root_model;
  LoweringGlobalData global_data;
  BuildFftsPlusGraphAndTaskDef(root_model, global_data, false);
  TestFFTSByMultiThreadExecutor(root_model, global_data, TaskProducerType::KERNEL);
}
}  // namespace gert
