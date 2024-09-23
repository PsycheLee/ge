/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "gtest/gtest.h"
#include "init_ge.h"
#include "utils/bench_env.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "external/hcom/hcom_topo_info.h"
#include "macro_utils/dt_public_scope.h"
#include "ut/ge/test_tools_task_info.h"
#include "hybrid/hybrid_davinci_model.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "external/ge/ge_api.h"
#include "framework/executor/ge_executor.h"
#include "framework/common/types.h"
#include "graph/execute/model_executor.h"
#include "runtime/subscriber/global_dumper.h"
#include "graph/utils/attr_utils.h"
#include "graph/ge_context.h"
#include "graph/graph.h"
#include "graph/manager/graph_var_manager.h"
#include "graph/manager/mem_manager.h"
#include "common/profiling/profiling_manager.h"
#include "graph/load/model_manager/model_utils.h"
#include "common/dump/dump_manager.h"
#include "common/dump/dump_utils.h"
#include "graph/load/model_manager/model_manager.h"
#include "opskernel_executor/ops_kernel_executor_manager.h"
#include "exec_runtime/execution_runtime.h"
#include "faker/space_registry_faker.h"
#include "register/op_impl_registry.h"
#include "graph/load/model_manager/task_info/rts/stream_switchn_task_info.h"
#include "graph/load/model_manager/task_info/rts/memcpy_async_task_info.h"
#include "faker/aicpu_ext_info_faker.h"
#include "inc/external/register/op_tiling_info.h"
#include "utils/mock_runtime.h"
#include "depends/profiler/src/dump_stub.h"
#include "macro_utils/dt_public_unscope.h"
#include "common/error_tracking/error_tracking.h"
#include "runtime/rt_error_codes.h"
#include "framework/ge_runtime_stub/include/common/dump_checker.h"
#include "engine/aicore/fe_rt2_common.h"
#include "ut/ge/ffts_plus_proto_tools.h"
#include "common/sgt_slice_type.h"

using namespace std;
using namespace testing;
extern std::string g_qos_manager_stub_mock;

namespace ge {
class StaticShapeDumpST : public testing::Test {
 protected:
  void SetUp() override {
    char runtime2_env[MMPA_MAX_PATH] = {'0'};
    mmSetEnv("ENABLE_RUNTIME_V2", &(runtime2_env[0U]), static_cast<uint32_t>(MMPA_MAX_PATH));
    ReInitGe();
    BenchEnv::Init();
    actual_info_type.clear();
    g_qos_manager_stub_mock = "";
  }
  void TearDown() override {
    MockRuntime::Reset();
    actual_info_type.clear();
    char runtime2_env[MMPA_MAX_PATH] = {'1'};
    mmSetEnv("ENABLE_RUNTIME_V2", &(runtime2_env[0U]), static_cast<uint32_t>(MMPA_MAX_PATH));
    g_qos_manager_stub_mock = "";
//    VarManagerPool::Instance().Destory();
  }
};

extern void BuildSampleGraph(ComputeGraphPtr &graph, uint32_t &mem_offset);
extern void BuildHcclSampleGraph(ComputeGraphPtr &graph, uint32_t &mem_offset);
extern void BuildGraphModel(ComputeGraphPtr &graph, GeModelPtr &ge_model, uint32_t mem_offset);
extern void BuildHcclSampleGraphWithQos(ComputeGraphPtr &graph, uint32_t &mem_offset);
namespace {
Status BuildGraphNode(GraphId graph_id, GraphNodePtr &graph_node, FlowModelPtr &flow_root_model, GeModelPtr &ge_model) {
  uint32_t mem_offset = 0;
  ComputeGraphPtr graph;
  BuildSampleGraph(graph, mem_offset);
  EXPECT_NE(graph, nullptr);

  BuildGraphModel(graph, ge_model, mem_offset);
  EXPECT_NE(ge_model, nullptr);

  auto ge_root_model = MakeShared<GeRootModel>();
  ge_root_model->Initialize(graph);
  flow_root_model = MakeShared<FlowModel>(graph);
  flow_root_model->AddSubModel(ge_root_model);
  ge_root_model->SetSubgraphInstanceNameToModel(graph->GetName(), ge_model);

  graph_node = MakeShared<GraphNode>(graph_id);
  graph_node->SetFlowModel(flow_root_model);
  graph_node->SetLoadFlag(true);
  graph_node->SetAsync(true);
  return SUCCESS;
}
}  // namespace

static void SetAicAivOpKernel(const ComputeGraphPtr &graph, const std::string name,
                              TBEKernelStore *kernel_store = nullptr) {
  const auto &node = graph->FindNode(name);
  EXPECT_NE(node, nullptr);
  const auto &op_desc = node->GetOpDesc();
  (void)AttrUtils::SetInt(op_desc, ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM));
  std::vector<char> aic_kernel_bin(64, '\0');
  std::vector<char> aiv_kernel_bin(64, '\0');
  std::vector<std::string> thread_kernel_names = {"aictest", "aivtest"};
  (void)AttrUtils::SetListStr(op_desc, "_thread_kernelname", thread_kernel_names);

  std::vector<TBEKernelPtr> tbe_kernel_vec{
      std::make_shared<ge::OpKernelBin>(thread_kernel_names[0], std::move(aic_kernel_bin)),
      std::make_shared<ge::OpKernelBin>(thread_kernel_names[1], std::move(aiv_kernel_bin))
  };
  if (kernel_store == nullptr) {
    op_desc->SetExtAttr(OP_EXTATTR_NAME_THREAD_TBE_KERNEL, tbe_kernel_vec);
  } else {
    kernel_store->AddTBEKernel(tbe_kernel_vec[0]);
    kernel_store->AddTBEKernel(tbe_kernel_vec[1]);
  }

  std::vector<string> bin_file_keys{ op_desc->GetName() + "_aic", op_desc->GetName() + "_aiv" };
  (void)AttrUtils::SetListStr(op_desc, "_register_stub_func", bin_file_keys);
  (void)AttrUtils::SetStr(op_desc, op_desc->GetName() + "_kernelname", op_desc->GetName());
  (void)AttrUtils::SetInt(op_desc, ATTR_NAME_THREAD_MODE, 1);
  (void)AttrUtils::SetInt(op_desc, ATTR_NAME_THREAD_SCOPE_ID, 1);
  (void)ge::AttrUtils::SetStr(op_desc, ATTR_NAME_KERNEL_BIN_ID, op_desc->GetName() + "_aic");
  // Init Binary Magic
  std::vector<std::string> json_list{ "RT_DEV_BINARY_MAGIC_ELF_AIVEC", "RT_DEV_BINARY_MAGIC_ELF_AICUBE" };
  (void)AttrUtils::SetListStr(op_desc, "_thread_tvm_magic", json_list);
  // Init meta data
  std::vector<std::string> meta_data_list{ "AIVEC_META_DATA", "AICUBE_META_DATA" };
  (void)AttrUtils::SetListStr(op_desc, "_thread_tvm_metadata", meta_data_list);
}

static void SetManualAicAivOpKernel(const ComputeGraphPtr &graph, const std::string name,
                              TBEKernelStore *kernel_store = nullptr) {
  const auto &node = graph->FindNode(name);
  EXPECT_NE(node, nullptr);
  const auto &op_desc = node->GetOpDesc();
  (void)AttrUtils::SetInt(op_desc, ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM));
  std::vector<char> conv_bin(64, '\0');
  TBEKernelPtr conv_kernel = MakeShared<ge::OpKernelBin>("sgt/conv", std::move(conv_bin));
  if (kernel_store == nullptr) {
    op_desc->SetExtAttr(OP_EXTATTR_NAME_TBE_KERNEL, conv_kernel);
  } else {
    kernel_store->AddTBEKernel(conv_kernel);
  }
  (void)AttrUtils::SetStr(op_desc, "_kernelname", conv_kernel->GetName());
  // Init Binary Magic
  std::vector<std::string> json_list{ "RT_DEV_BINARY_MAGIC_ELF_AIVEC", "RT_DEV_BINARY_MAGIC_ELF_AICUBE" };
  (void)AttrUtils::SetListStr(op_desc, "_thread_tvm_magic", json_list);
  // Init meta data
  std::vector<std::string> meta_data_list{ "AIVEC_META_DATA", "AICUBE_META_DATA" };
  (void)AttrUtils::SetListStr(op_desc, "_thread_tvm_metadata", meta_data_list);
}

static void SetMixL2AicAivOpKernel(const ComputeGraphPtr &graph, const std::string name,
                                   TBEKernelStore *kernel_store = nullptr) {
  const auto &node = graph->FindNode(name);
  EXPECT_NE(node, nullptr);
  const auto &op_desc = node->GetOpDesc();
  (void)AttrUtils::SetInt(op_desc, ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM));
  std::vector<char> aic_kernel_bin(64, '\0');
  std::vector<char> aiv_kernel_bin(64, '\0');
  std::vector<std::string> thread_kernel_names = {"mixaic_a", "mixaiv_a"};
  (void)AttrUtils::SetListStr(op_desc, "_thread_kernelname", thread_kernel_names);

  std::vector<TBEKernelPtr> tbe_kernel_vec{
      std::make_shared<ge::OpKernelBin>(thread_kernel_names[0], std::move(aic_kernel_bin)),
      std::make_shared<ge::OpKernelBin>(thread_kernel_names[1], std::move(aiv_kernel_bin))
  };
  if (kernel_store == nullptr) {
    op_desc->SetExtAttr(OP_EXTATTR_NAME_THREAD_TBE_KERNEL, tbe_kernel_vec);
  } else {
    kernel_store->AddTBEKernel(tbe_kernel_vec[0]);
    kernel_store->AddTBEKernel(tbe_kernel_vec[1]);
  }

  std::vector<std::string> name_prefix = {"_mix_aic", "_mix_aiv"};
  (void)AttrUtils::SetListStr(op_desc, ATTR_NAME_KERNEL_NAMES_PREFIX, name_prefix);

  std::vector<string> bin_file_keys{ op_desc->GetName() + "_aic", op_desc->GetName() + "_aiv" };
  (void)AttrUtils::SetListStr(op_desc, "_register_stub_func", bin_file_keys);
  (void)AttrUtils::SetStr(op_desc, op_desc->GetName() + "_kernelname", op_desc->GetName());
  (void)AttrUtils::SetInt(op_desc, ATTR_NAME_THREAD_MODE, 1);
  (void)AttrUtils::SetInt(op_desc, ATTR_NAME_THREAD_SCOPE_ID, 1);
  // Init Binary Magic
  std::vector<std::string> json_list{ "RT_DEV_BINARY_MAGIC_ELF_AIVEC", "RT_DEV_BINARY_MAGIC_ELF_AICUBE" };
  (void)AttrUtils::SetListStr(op_desc, "_thread_tvm_magic", json_list);
  // Init meta data
  std::vector<std::string> meta_data_list{ "AIVEC_META_DATA", "AICUBE_META_DATA" };
  (void)AttrUtils::SetListStr(op_desc, "_thread_tvm_metadata", meta_data_list);
}

/***********************************************************************************************************************
 *
 * Data    Data    Data
 *   \      |       /
 *    \     |      /
 *     \    |     /                                       Data  Data  Const
 *      \   |    /                                          \    /   /
 *   PartitionedCall                                        \   /   /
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
static void BuildFftsPlusGraph(ComputeGraphPtr &root_graph, ComputeGraphPtr &ffts_plus_graph,
                               TBEKernelStore *kernel_store = nullptr, bool is_mixl2 = false, bool is_auto = true) {
  uint32_t mem_offset = 0U;
  DEF_GRAPH(g1) {
                  CHAIN(NODE("_arg_0", DATA)->NODE("PartitionedCall_0", PARTITIONEDCALL)->NODE("Node_Output", NETOUTPUT));
                  CHAIN(NODE("_arg_1", DATA)->NODE("PartitionedCall_0"));
                  CHAIN(NODE("_arg_2", DATA)->NODE("PartitionedCall_0"));
                };
  root_graph = ToComputeGraph(g1);
  SetUnknownOpKernel(root_graph, mem_offset, true);

  DEF_GRAPH(g2) {
                  auto data_0 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 0);
                  auto data_1 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 1);
                  auto data_2 = OP_CFG(DATA).Attr(ATTR_NAME_PARENT_NODE_INDEX, 2);
                  auto conv_0 = OP_CFG(CONV2D)
                      .Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::TVM))
                      .Attr(ATTR_NAME_CUBE_VECTOR_CORE_TYPE, "AIC")
                      .Attr(TVM_ATTR_NAME_MAGIC, "RT_DEV_BINARY_MAGIC_ELF");
                  auto relu_0 = OP_CFG(RELU).Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::AI_CPU));
                  auto add_0 = OP_CFG(ADD).Attr(ATTR_NAME_IMPLY_TYPE, static_cast<int64_t>(domi::ImplyType::AI_CPU)).Attr("_is_blocking_op", true);
                  CHAIN(NODE("sgt_graph/_arg_0", data_0)
                            ->EDGE(0, 0)
                            ->NODE("sgt_graph/Conv2D", conv_0)
                            ->EDGE(0, 0)
                            ->NODE("sgt_graph/Add", add_0)
                            ->EDGE(0, 0)
                            ->NODE("sgt_graph/Relu", relu_0)
                            ->EDGE(0, 0)
                            ->NODE("sgt_graph/Node_Output", NETOUTPUT));
                  auto const_0 = OP_CFG(CONSTANT);
                  CHAIN(NODE("sgt_graph/_arg_1", data_1)->EDGE(0, 1)->NODE("sgt_graph/Conv2D", conv_0));
                  CHAIN(NODE("sgt_graph/_const_0", const_0)->EDGE(0, 2)->NODE("sgt_graph/Conv2D", conv_0));
                  CHAIN(NODE("sgt_graph/_arg_2", data_2)->EDGE(0, 1)->NODE("sgt_graph/Add", add_0));
                };
  ffts_plus_graph = ToComputeGraph(g2);
  SetUnknownOpKernel(ffts_plus_graph, mem_offset);
  AddPartitionedCall(root_graph, "PartitionedCall_0", ffts_plus_graph);
  (void)AttrUtils::SetListInt(ffts_plus_graph->FindNode("sgt_graph/Conv2D")->GetOpDesc(), gert::kContextIdList, {0, 1, 2, 3});

  if (is_mixl2) {
    SetMixL2AicAivOpKernel(ffts_plus_graph, "sgt_graph/Conv2D", kernel_store);
  } else {
    if (is_auto) {
      SetAicAivOpKernel(ffts_plus_graph, "sgt_graph/Conv2D", kernel_store);
    } else {
      SetManualAicAivOpKernel(ffts_plus_graph, "sgt_graph/Conv2D", kernel_store);
    }
  }
}

TEST_F(StaticShapeDumpST, Static_DataDump_Hccl_Graph) {
  uint32_t mem_offset = 0U;
  ComputeGraphPtr graph;
  auto &model_mgr = ModelManager::GetInstance();
  model_mgr.model_map_.clear();
  BuildHcclSampleGraph(graph, mem_offset);
  EXPECT_NE(graph, nullptr);

  GeModelPtr ge_model;
  BuildGraphModel(graph, ge_model, mem_offset);
  EXPECT_NE(ge_model, nullptr);

  int64_t value_0 = 127;
  int64_t value_1 = 100;
  int64_t value_2 = 258;
  int64_t value_3 = 512;
  // Tensor for input.
  std::vector<int64_t> dims = {1};
  TensorDesc tensor_desc(Shape(dims), FORMAT_ND, DT_INT64);
  Tensor tensor_0(tensor_desc, (uint8_t *)&value_0, sizeof(value_0));
  Tensor tensor_1(tensor_desc, (uint8_t *)&value_1, sizeof(value_1));
  Tensor tensor_2(tensor_desc, (uint8_t *)&value_2, sizeof(value_2));
  Tensor tensor_3(tensor_desc, (uint8_t *)&value_3, sizeof(value_3));
  const std::vector<Tensor> input_tensors{ tensor_0, tensor_1, tensor_2, tensor_3 };

  // Tensor for input.
  GeTensorDesc sync_tensor_desc(GeShape(dims), FORMAT_ND, DT_INT64);
  GeTensor sync_tensor_0(sync_tensor_desc, (uint8_t *)&value_0, sizeof(value_0));
  GeTensor sync_tensor_1(sync_tensor_desc, (uint8_t *)&value_1, sizeof(value_1));
  GeTensor sync_tensor_2(sync_tensor_desc, (uint8_t *)&value_2, sizeof(value_2));
  GeTensor sync_tensor_3(sync_tensor_desc, (uint8_t *)&value_3, sizeof(value_3));
  const std::vector<GeTensor> sync_inputs{ sync_tensor_0, sync_tensor_1, sync_tensor_2, sync_tensor_3 };

  std::vector<uint32_t> model_ids;

  const uint64_t session_id = graph->GetSessionID();
  DumpProperties dump_properties;
  dump_properties.SetDumpStatus("on"); // open data dump
  dump_properties.AddPropertyValue(DUMP_LAYER_OP_MODEL, {"HcomAllreduce", "cond/pow"});
  DumpManager::GetInstance().RemoveDumpProperties(session_id);
  DumpManager::GetInstance().AddDumpProperties(session_id, dump_properties);
  ASSERT_EQ(DumpManager::GetInstance().GetDumpProperties(session_id).IsDumpOpen(), true);
  auto dump_checker_stub = std::make_shared<DumpCheckRuntimeStub>();
  RuntimeStub::SetInstance(dump_checker_stub);

  setenv(kEnvGeuseStaticMemory, "1", 1);
  {
    // Test LoadModelOnline: RunAsyncListener
    const auto ge_root_model = MakeShared<GeRootModel>();
    ge_root_model->Initialize(graph);
    auto flow_root_model = MakeShared<FlowModel>(graph);
    const auto graph_node = MakeShared<GraphNode>(graph->GetGraphID());
    ge_root_model->SetSubgraphInstanceNameToModel(graph->GetName(), ge_model);
    flow_root_model->AddSubModel(ge_root_model);
    graph_node->SetFlowModel(flow_root_model);
    graph_node->IncreaseLoadCount();

    // Callback for execute.
    std::mutex run_mutex;
    std::condition_variable model_run_cv;
    Status run_status = FAILED;
    std::vector<Tensor> run_outputs;
    const auto callback = [&](Status status, std::vector<Tensor> &outputs) {
      std::unique_lock<std::mutex> lock(run_mutex);
      run_status = status;
      run_outputs.swap(outputs);
      model_run_cv.notify_one();
    };

    // RunArgs of Graph.
    GEThreadLocalContext context;
    context.SetGraphOption(
        {{OPTION_EXEC_DYNAMIC_EXECUTE_MODE, "lazy_recompile"}, {OPTION_EXEC_ENABLE_COPY_OUTPUT_ADDR, "1"}});
    error_message::Context error_context;
    graph_node->Lock();
    std::shared_ptr<RunArgs> arg;
    arg = std::make_shared<RunArgs>();
    ASSERT_TRUE(arg != nullptr);
    arg->graph_node = graph_node;
    arg->graph_id = graph->GetGraphID();
    arg->session_id = graph->GetSessionID();
    arg->error_context = error_context;
    arg->input_tensor = input_tensors;
    arg->context = context;
    arg->callback = callback;
    // Load and execute.
    ModelExecutor model_executor;
    EXPECT_EQ(model_executor.Initialize({}, graph->GetSessionID()), SUCCESS);
    EXPECT_EQ(model_mgr.model_map_.size(), 0);
    model_executor.StartRunThread();
    EXPECT_EQ(model_executor.PushRunArgs(arg), SUCCESS);

    // Wait for execute.
    std::unique_lock<std::mutex> lock(run_mutex);
    EXPECT_EQ(model_run_cv.wait_for(lock, std::chrono::seconds(10)), std::cv_status::no_timeout);
    EXPECT_EQ(run_status, SUCCESS);
    model_ids.emplace_back(ge_root_model->GetModelId());
    EXPECT_EQ(model_mgr.model_map_.size(), 1);

    // check dump task
    EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 3U);

    // Unload model of graph
    EXPECT_EQ(model_executor.UnloadGraph(flow_root_model, graph->GetGraphID()), SUCCESS);
    EXPECT_EQ(model_mgr.model_map_.size(), 0);
    EXPECT_EQ(model_executor.Finalize(), SUCCESS);
  }
  RuntimeStub::Reset();
  unsetenv(kEnvGeuseStaticMemory);
}

TEST_F(StaticShapeDumpST, Static_DataDump_Graph) {
  auto &model_mgr = ModelManager::GetInstance();
  ModelExecutor model_executor;
  EXPECT_EQ(model_executor.Initialize({}, 10086), SUCCESS); // fixed sessionid
  model_executor.StartRunThread();
  GetContext().SetSessionId(10086);

  GraphId graph_id = 1;
  GraphNodePtr graph_node;
  FlowModelPtr flow_root_model;
  GeModelPtr ge_model;
  (void)BuildGraphNode(graph_id, graph_node, flow_root_model, ge_model);


  DumpProperties dump_properties;
  dump_properties.SetDumpStatus("on"); // open data dump
  dump_properties.AddPropertyValue(DUMP_LAYER_OP_MODEL, {"add_n", "mul"});
  DumpManager::GetInstance().RemoveDumpProperties(10086);
  DumpManager::GetInstance().AddDumpProperties(10086, dump_properties);
  ASSERT_EQ(DumpManager::GetInstance().GetDumpProperties(10086).IsDumpOpen(), true);
  auto dump_checker_stub = std::make_shared<DumpCheckRuntimeStub>();
  RuntimeStub::SetInstance(dump_checker_stub);

  EXPECT_TRUE(AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, 32));
  EXPECT_EQ(model_executor.LoadGraph(flow_root_model, graph_node), SUCCESS);
  EXPECT_EQ(model_mgr.model_map_.size(), 1);
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 1UL);
  EXPECT_EQ(model_mgr.UnloadTaskForDavinciModel(dump_properties), SUCCESS);
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetUnLoadOpMappingInfoSize(), 1UL);
  dump_checker_stub->GetDumpChecker().ClearAllOpMappingInfos();

  EXPECT_EQ(model_mgr.LoadTaskForDavinciModel(dump_properties), SUCCESS);
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 1UL);
  EXPECT_EQ(model_executor.UnloadGraph(flow_root_model, graph_id), SUCCESS);
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetUnLoadOpMappingInfoSize(), 1UL);

  EXPECT_EQ(model_executor.Finalize(), SUCCESS);
  GetThreadLocalContext().SetGraphOption({});
  RuntimeStub::Reset();
}

TEST_F(StaticShapeDumpST, Static_DataDump_Ffts_Plus_Graph) {
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_plus_graph;
  TBEKernelStore tbe_kernel_store;
  BuildFftsPlusGraph(root_graph, ffts_plus_graph, &tbe_kernel_store);

  // Build FftsTaskDef.
  std::shared_ptr<domi::ModelTaskDef> model_task_def= MakeShared<domi::ModelTaskDef>();
  auto &task_def = *model_task_def->add_task();
  InitFftsplusTaskDef(ffts_plus_graph, task_def);
  auto &ffts_plus_task_def = *task_def.mutable_ffts_plus_task();
  ffts_plus_task_def.set_addr_size(1000);
  auto &aic_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic_ctx_def, "sgt_graph/Conv2D");
  const auto aic_node = ffts_plus_graph->FindNode("sgt_graph/Conv2D");

  domi::FftsPlusCtxDef *fftsplusstartctx = ffts_plus_task_def.add_ffts_plus_ctx();
  fftsplusstartctx->set_op_index(0);
  fftsplusstartctx->set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AT_START));
  domi::FftsPlusAtStartCtxDef *startctxdef = fftsplusstartctx->mutable_at_start_ctx();
  InitAtStartCtx(startctxdef);

  domi::FftsPlusCtxDef *fftsplusendctx = ffts_plus_task_def.add_ffts_plus_ctx();
  fftsplusendctx->set_op_index(0);
  fftsplusendctx->set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AT_END));
  domi::FftsPlusAtEndCtxDef *endctxdef = fftsplusendctx->mutable_at_end_ctx();
  InitAtEndCtx(endctxdef);

  auto &label_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  label_def.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_LABEL));
  label_def.mutable_label_ctx()->add_successor_list(1);

  domi::FftsPlusCtxDef *switch_ctx = ffts_plus_task_def.add_ffts_plus_ctx();
  switch_ctx->set_context_type(RT_CTX_TYPE_CASE_SWITCH);
  switch_ctx->mutable_case_switch_ctx()->add_successor_list(1);
  switch_ctx->mutable_case_switch_ctx()->set_successor_num(1);

  EXPECT_NE(aic_node, nullptr);
  std::vector<uint32_t> ctx_ids = {20, 21};
  (void)ge::AttrUtils::SetListInt(aic_node->GetOpDescBarePtr()->MutableOutputDesc(0), gert::kTensorCtxId, ctx_ids);
  (void)ge::AttrUtils::SetListInt(aic_node->GetOpDescBarePtr()->MutableOutputDesc(0), ge::ATTR_NAME_FFTS_SUB_TASK_TENSOR_OFFSETS, {20, 40, 2, 100, 200});
  std::string json_str =
      "{\"dependencies\":[],\"thread_scopeId\":200,\"is_first_node_in_topo_order\":false,\"node_num_in_thread_scope\":"
      "0,"
      "\"is_input_node_of_thread_scope\":false,\"is_output_node_of_thread_scope\":false,\"threadMode\":false,\"slice_"
      "instance_num\":0,\"parallel_window_size\":0,\"thread_id\":\"thread_x\",\"oriInputTensorShape\":[],"
      "\"oriOutputTensorShape\":["
      "],\"original_node\":\"\",\"core_num\":[],\"cutType\":[{\"splitCutIndex\":1,\"reduceCutIndex\":2,\"cutId\":3}],"
      "\"atomic_types\":[],\"thread_id\":0,\"same_atomic_clean_"
      "nodes\":[],\"input_axis\":[],\"output_axis\":[],\"input_tensor_indexes\":[],\"output_tensor_indexes\":[],"
      "\"input_tensor_slice\":[[[{\"lower\":1, \"higher\":2}, {\"lower\":3, \"higher\":4}, {\"lower\":3, \"higher\":4}]],"
      "[[{\"lower\":9, \"higher\":10}, {\"lower\":11, \"higher\":12}, {\"lower\":11, \"higher\":12}]],"
      "[[{\"lower\":9, \"higher\":10}, {\"lower\":11, \"higher\":12}, {\"lower\":11, \"higher\":12}]]],"
      "\"output_tensor_slice\":[[[{\"lower\":1, \"higher\":2}, {\"lower\":3, \"higher\":4}, {\"lower\":3, \"higher\":4}]],"
      "[[{\"lower\":9, \"higher\":10}, {\"lower\":11, \"higher\":12}, {\"lower\":11, \"higher\":12}]],"
      "[[{\"lower\":9, \"higher\":10}, {\"lower\":11, \"higher\":12}, {\"lower\":11, \"higher\":12}]]],"
      "\"ori_input_tensor_slice\":[],\"ori_output_tensor_slice\":["
      "],\"inputCutList\":[], \"outputCutList\":[]}";
  (void)ge::AttrUtils::SetStr(aic_node->GetOpDesc(), ffts::kAttrSgtJsonInfo, json_str);
  auto &aicpu_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicpuCtxDef(ffts_plus_graph, aicpu_ctx_def, "sgt_graph/Add");
  auto &aicpu_ctx_def_relu = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicpuFwkCtxDef(ffts_plus_graph, aicpu_ctx_def_relu, "sgt_graph/Relu");

  domi::FftsPlusCtxDef *data_ctx1 = ffts_plus_task_def.add_ffts_plus_ctx();
  data_ctx1->set_op_index(0);
  data_ctx1->set_context_id(20);
  data_ctx1->set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_INVALIDATE_DATA));
  auto data1 = data_ctx1->mutable_data_ctx();
  data1->set_addr_base(0x10);
  data1->set_addr_offset(20);

  domi::FftsPlusCtxDef *data_ctx2 = ffts_plus_task_def.add_ffts_plus_ctx();
  data_ctx2->set_op_index(0);
  data_ctx2->set_context_id(21);
  data_ctx2->set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_INVALIDATE_DATA));
  auto data2 = data_ctx2->mutable_data_ctx();
  data2->set_addr_base(0x10);
  data2->set_addr_offset(120);

  {
    // Build GeModel.
    GeModelPtr ge_model = std::make_shared<GeModel>();
    ge_model->SetName(root_graph->GetName());
    ge_model->SetModelTaskDef(model_task_def);
    ge_model->SetGraph(root_graph);
    ge_model->SetTBEKernelStore(tbe_kernel_store);
    AttrUtils::SetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, 10240);
    AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, 1);
    AttrUtils::SetInt(ge_model, ATTR_MODEL_VAR_SIZE, 5120);
    RTS_STUB_RETURN_VALUE(rtQueryFunctionRegistered, rtError_t, 0x78000001);
    RTS_STUB_RETURN_VALUE(rtQueryFunctionRegistered, rtError_t, 0x78000001);
    RTS_STUB_RETURN_VALUE(rtQueryFunctionRegistered, rtError_t, 0x78000001);

    GeRootModelPtr ge_root_model = MakeShared<GeRootModel>();
    ge_root_model->Initialize(root_graph);;
    auto flow_root_model = MakeShared<FlowModel>(root_graph);
    flow_root_model->AddSubModel(ge_root_model, "pne_npu");
    ge_root_model->SetSubgraphInstanceNameToModel(root_graph->GetName(), ge_model);

    GraphId graph_id = 1001;
    GraphNodePtr graph_node = MakeShared<GraphNode>(graph_id);
    graph_node->SetFlowModel(flow_root_model);
    graph_node->SetLoadFlag(true);
    graph_node->SetAsync(true);

    const uint64_t session_id = GetContext().SessionId();
    DumpProperties dump_properties;
    dump_properties.SetDumpStatus("on"); // open data dump
    dump_properties.AddPropertyValue(DUMP_LAYER_OP_MODEL, {"sgt_graph/Add", "sgt_graph/Relu"});
    DumpManager::GetInstance().RemoveDumpProperties(session_id);
    DumpManager::GetInstance().AddDumpProperties(session_id, dump_properties);
    ASSERT_EQ(DumpManager::GetInstance().GetDumpProperties(session_id).IsDumpOpen(), true);
    auto dump_checker_stub = std::make_shared<DumpCheckRuntimeStub>();
    RuntimeStub::SetInstance(dump_checker_stub);

    // Test for Load.
    g_qos_manager_stub_mock = "rtGetQosEnableStatus";
    ModelExecutor model_executor;
    ASSERT_EQ(model_executor.Initialize({}, 0), SUCCESS);
    model_executor.StartRunThread();
    dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
    EXPECT_EQ(model_executor.LoadGraph(flow_root_model, graph_node), SUCCESS);
    EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 1UL);
    EXPECT_EQ(model_executor.UnloadGraph(flow_root_model, graph_id), SUCCESS);
    ASSERT_EQ(model_executor.Finalize(), SUCCESS);
    RuntimeStub::Reset();
  }
}

TEST_F(StaticShapeDumpST, Static_OverflowDump_Hccl_Graph) {
  uint32_t mem_offset = 0U;
  ComputeGraphPtr graph;
  auto &model_mgr = ModelManager::GetInstance();
  model_mgr.model_map_.clear();
  BuildHcclSampleGraph(graph, mem_offset);
  EXPECT_NE(graph, nullptr);

  GeModelPtr ge_model;
  BuildGraphModel(graph, ge_model, mem_offset);
  EXPECT_NE(ge_model, nullptr);

  int64_t value_0 = 127;
  int64_t value_1 = 100;
  int64_t value_2 = 258;
  int64_t value_3 = 512;
  // Tensor for input.
  std::vector<int64_t> dims = {1};
  TensorDesc tensor_desc(Shape(dims), FORMAT_ND, DT_INT64);
  Tensor tensor_0(tensor_desc, (uint8_t *)&value_0, sizeof(value_0));
  Tensor tensor_1(tensor_desc, (uint8_t *)&value_1, sizeof(value_1));
  Tensor tensor_2(tensor_desc, (uint8_t *)&value_2, sizeof(value_2));
  Tensor tensor_3(tensor_desc, (uint8_t *)&value_3, sizeof(value_3));
  const std::vector<Tensor> input_tensors{ tensor_0, tensor_1, tensor_2, tensor_3 };

  // Tensor for input.
  GeTensorDesc sync_tensor_desc(GeShape(dims), FORMAT_ND, DT_INT64);
  GeTensor sync_tensor_0(sync_tensor_desc, (uint8_t *)&value_0, sizeof(value_0));
  GeTensor sync_tensor_1(sync_tensor_desc, (uint8_t *)&value_1, sizeof(value_1));
  GeTensor sync_tensor_2(sync_tensor_desc, (uint8_t *)&value_2, sizeof(value_2));
  GeTensor sync_tensor_3(sync_tensor_desc, (uint8_t *)&value_3, sizeof(value_3));
  const std::vector<GeTensor> sync_inputs{ sync_tensor_0, sync_tensor_1, sync_tensor_2, sync_tensor_3 };

  std::vector<uint32_t> model_ids;

  const uint64_t session_id = graph->GetSessionID();
  DumpProperties dump_properties;
  dump_properties.InitInferOpDebug(); // open debug dump
  DumpManager::GetInstance().RemoveDumpProperties(session_id);
  DumpManager::GetInstance().AddDumpProperties(session_id, dump_properties);
  ASSERT_EQ(DumpManager::GetInstance().GetDumpProperties(session_id).IsOpDebugOpen(), true);
  auto dump_checker_stub = std::make_shared<DumpCheckRuntimeStub>();
  RuntimeStub::SetInstance(dump_checker_stub);

  setenv(kEnvGeuseStaticMemory, "1", 1);
  {
    // Test LoadModelOnline: RunAsyncListener
    const auto ge_root_model = MakeShared<GeRootModel>();
    ge_root_model->Initialize(graph);
    auto flow_root_model = MakeShared<FlowModel>(graph);
    const auto graph_node = MakeShared<GraphNode>(graph->GetGraphID());
    ge_root_model->SetSubgraphInstanceNameToModel(graph->GetName(), ge_model);
    flow_root_model->AddSubModel(ge_root_model);
    graph_node->SetFlowModel(flow_root_model);
    graph_node->IncreaseLoadCount();

    // Callback for execute.
    std::mutex run_mutex;
    std::condition_variable model_run_cv;
    Status run_status = FAILED;
    std::vector<Tensor> run_outputs;
    const auto callback = [&](Status status, std::vector<Tensor> &outputs) {
      std::unique_lock<std::mutex> lock(run_mutex);
      run_status = status;
      run_outputs.swap(outputs);
      model_run_cv.notify_one();
    };

    // RunArgs of Graph.
    GEThreadLocalContext context;
    context.SetGraphOption(
        {{OPTION_EXEC_DYNAMIC_EXECUTE_MODE, "lazy_recompile"}, {OPTION_EXEC_ENABLE_COPY_OUTPUT_ADDR, "1"}});
    error_message::Context error_context;
    graph_node->Lock();
    std::shared_ptr<RunArgs> arg;
    arg = std::make_shared<RunArgs>();
    ASSERT_TRUE(arg != nullptr);
    arg->graph_node = graph_node;
    arg->graph_id = graph->GetGraphID();
    arg->session_id = graph->GetSessionID();
    arg->error_context = error_context;
    arg->input_tensor = input_tensors;
    arg->context = context;
    arg->callback = callback;
    // Load and execute.
    ModelExecutor model_executor;
    EXPECT_EQ(model_executor.Initialize({}, graph->GetSessionID()), SUCCESS);
    EXPECT_EQ(model_mgr.model_map_.size(), 0);
    model_executor.StartRunThread();
    EXPECT_EQ(model_executor.PushRunArgs(arg), SUCCESS);

    // Wait for execute.
    std::unique_lock<std::mutex> lock(run_mutex);
    EXPECT_EQ(model_run_cv.wait_for(lock, std::chrono::seconds(10)), std::cv_status::no_timeout);
    EXPECT_EQ(run_status, SUCCESS);
    model_ids.emplace_back(ge_root_model->GetModelId());
    EXPECT_EQ(model_mgr.model_map_.size(), 1);

    // check dump task
    EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 1U);

    // Unload model of graph
    EXPECT_EQ(model_executor.UnloadGraph(flow_root_model, graph->GetGraphID()), SUCCESS);
    EXPECT_EQ(model_mgr.model_map_.size(), 0);
    EXPECT_EQ(model_executor.Finalize(), SUCCESS);
  }
  RuntimeStub::Reset();
  unsetenv(kEnvGeuseStaticMemory);
}

TEST_F(StaticShapeDumpST, Static_OverflowDump_Graph) {
  auto &model_mgr = ModelManager::GetInstance();
  ModelExecutor model_executor;
  EXPECT_EQ(model_executor.Initialize({}, 10086), SUCCESS); // fixed sessionid
  model_executor.StartRunThread();
  GetContext().SetSessionId(10086);

  GraphId graph_id = 1;
  GraphNodePtr graph_node;
  FlowModelPtr flow_root_model;
  GeModelPtr ge_model;
  (void)BuildGraphNode(graph_id, graph_node, flow_root_model, ge_model);

  DumpProperties dump_properties;
  dump_properties.InitInferOpDebug(); // open debug dump
  DumpManager::GetInstance().RemoveDumpProperties(10086);
  DumpManager::GetInstance().AddDumpProperties(10086, dump_properties);
  ASSERT_EQ(DumpManager::GetInstance().GetDumpProperties(10086).IsOpDebugOpen(), true);
  auto dump_checker_stub = std::make_shared<DumpCheckRuntimeStub>();
  RuntimeStub::SetInstance(dump_checker_stub);

  EXPECT_TRUE(AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, 32));
  EXPECT_EQ(model_executor.LoadGraph(flow_root_model, graph_node), SUCCESS);
  EXPECT_EQ(model_mgr.model_map_.size(), 1);
  EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 1UL);

  EXPECT_EQ(model_executor.UnloadGraph(flow_root_model, graph_id), SUCCESS);
  EXPECT_EQ(model_executor.Finalize(), SUCCESS);
  GetThreadLocalContext().SetGraphOption({});
  RuntimeStub::Reset();
}

TEST_F(StaticShapeDumpST, Static_OverflowDump_Ffts_Plus_Graph) {
  ComputeGraphPtr root_graph;
  ComputeGraphPtr ffts_plus_graph;
  TBEKernelStore tbe_kernel_store;
  BuildFftsPlusGraph(root_graph, ffts_plus_graph, &tbe_kernel_store);

  // Build FftsTaskDef.
  std::shared_ptr<domi::ModelTaskDef> model_task_def= MakeShared<domi::ModelTaskDef>();
  auto &task_def = *model_task_def->add_task();
  InitFftsplusTaskDef(ffts_plus_graph, task_def);
  auto &ffts_plus_task_def = *task_def.mutable_ffts_plus_task();
  ffts_plus_task_def.set_addr_size(1000);
  auto &aic_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicCtxDef(ffts_plus_graph, aic_ctx_def, "sgt_graph/Conv2D");
  const auto aic_node = ffts_plus_graph->FindNode("sgt_graph/Conv2D");

  domi::FftsPlusCtxDef *fftsplusstartctx = ffts_plus_task_def.add_ffts_plus_ctx();
  fftsplusstartctx->set_op_index(0);
  fftsplusstartctx->set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AT_START));
  domi::FftsPlusAtStartCtxDef *startctxdef = fftsplusstartctx->mutable_at_start_ctx();
  InitAtStartCtx(startctxdef);

  domi::FftsPlusCtxDef *fftsplusendctx = ffts_plus_task_def.add_ffts_plus_ctx();
  fftsplusendctx->set_op_index(0);
  fftsplusendctx->set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_AT_END));
  domi::FftsPlusAtEndCtxDef *endctxdef = fftsplusendctx->mutable_at_end_ctx();
  InitAtEndCtx(endctxdef);

  auto &label_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  label_def.set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_LABEL));
  label_def.mutable_label_ctx()->add_successor_list(1);

  domi::FftsPlusCtxDef *switch_ctx = ffts_plus_task_def.add_ffts_plus_ctx();
  switch_ctx->set_context_type(RT_CTX_TYPE_CASE_SWITCH);
  switch_ctx->mutable_case_switch_ctx()->add_successor_list(1);
  switch_ctx->mutable_case_switch_ctx()->set_successor_num(1);

  EXPECT_NE(aic_node, nullptr);
  std::vector<uint32_t> ctx_ids = {20, 21};
  (void)ge::AttrUtils::SetListInt(aic_node->GetOpDescBarePtr()->MutableOutputDesc(0), gert::kTensorCtxId, ctx_ids);
  (void)ge::AttrUtils::SetListInt(aic_node->GetOpDescBarePtr()->MutableOutputDesc(0), ge::ATTR_NAME_FFTS_SUB_TASK_TENSOR_OFFSETS, {20, 40, 2, 100, 200});
  std::string json_str =
      "{\"dependencies\":[],\"thread_scopeId\":200,\"is_first_node_in_topo_order\":false,\"node_num_in_thread_scope\":"
      "0,"
      "\"is_input_node_of_thread_scope\":false,\"is_output_node_of_thread_scope\":false,\"threadMode\":false,\"slice_"
      "instance_num\":0,\"parallel_window_size\":0,\"thread_id\":\"thread_x\",\"oriInputTensorShape\":[],"
      "\"oriOutputTensorShape\":["
      "],\"original_node\":\"\",\"core_num\":[],\"cutType\":[{\"splitCutIndex\":1,\"reduceCutIndex\":2,\"cutId\":3}],"
      "\"atomic_types\":[],\"thread_id\":0,\"same_atomic_clean_"
      "nodes\":[],\"input_axis\":[],\"output_axis\":[],\"input_tensor_indexes\":[],\"output_tensor_indexes\":[],"
      "\"input_tensor_slice\":[[[{\"lower\":1, \"higher\":2}, {\"lower\":3, \"higher\":4}, {\"lower\":3, \"higher\":4}]],"
      "[[{\"lower\":9, \"higher\":10}, {\"lower\":11, \"higher\":12}, {\"lower\":11, \"higher\":12}]],"
      "[[{\"lower\":9, \"higher\":10}, {\"lower\":11, \"higher\":12}, {\"lower\":11, \"higher\":12}]]],"
      "\"output_tensor_slice\":[[[{\"lower\":1, \"higher\":2}, {\"lower\":3, \"higher\":4}, {\"lower\":3, \"higher\":4}]],"
      "[[{\"lower\":9, \"higher\":10}, {\"lower\":11, \"higher\":12}, {\"lower\":11, \"higher\":12}]],"
      "[[{\"lower\":9, \"higher\":10}, {\"lower\":11, \"higher\":12}, {\"lower\":11, \"higher\":12}]]],"
      "\"ori_input_tensor_slice\":[],\"ori_output_tensor_slice\":["
      "],\"inputCutList\":[], \"outputCutList\":[]}";
  (void)ge::AttrUtils::SetStr(aic_node->GetOpDesc(), ffts::kAttrSgtJsonInfo, json_str);
  auto &aicpu_ctx_def = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicpuCtxDef(ffts_plus_graph, aicpu_ctx_def, "sgt_graph/Add");
  auto &aicpu_ctx_def_relu = *ffts_plus_task_def.add_ffts_plus_ctx();
  InitFftsPlusAicpuFwkCtxDef(ffts_plus_graph, aicpu_ctx_def_relu, "sgt_graph/Relu");

  domi::FftsPlusCtxDef *data_ctx1 = ffts_plus_task_def.add_ffts_plus_ctx();
  data_ctx1->set_op_index(0);
  data_ctx1->set_context_id(20);
  data_ctx1->set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_INVALIDATE_DATA));
  auto data1 = data_ctx1->mutable_data_ctx();
  data1->set_addr_base(0x10);
  data1->set_addr_offset(20);

  domi::FftsPlusCtxDef *data_ctx2 = ffts_plus_task_def.add_ffts_plus_ctx();
  data_ctx2->set_op_index(0);
  data_ctx2->set_context_id(21);
  data_ctx2->set_context_type(static_cast<uint32_t>(RT_CTX_TYPE_INVALIDATE_DATA));
  auto data2 = data_ctx2->mutable_data_ctx();
  data2->set_addr_base(0x10);
  data2->set_addr_offset(120);

  {
    // Build GeModel.
    GeModelPtr ge_model = std::make_shared<GeModel>();
    ge_model->SetName(root_graph->GetName());
    ge_model->SetModelTaskDef(model_task_def);
    ge_model->SetGraph(root_graph);
    ge_model->SetTBEKernelStore(tbe_kernel_store);
    AttrUtils::SetInt(ge_model, ATTR_MODEL_MEMORY_SIZE, 10240);
    AttrUtils::SetInt(ge_model, ATTR_MODEL_STREAM_NUM, 1);
    AttrUtils::SetInt(ge_model, ATTR_MODEL_VAR_SIZE, 5120);
    RTS_STUB_RETURN_VALUE(rtQueryFunctionRegistered, rtError_t, 0x78000001);
    RTS_STUB_RETURN_VALUE(rtQueryFunctionRegistered, rtError_t, 0x78000001);
    RTS_STUB_RETURN_VALUE(rtQueryFunctionRegistered, rtError_t, 0x78000001);

    GeRootModelPtr ge_root_model = MakeShared<GeRootModel>();
    ge_root_model->Initialize(root_graph);;
    auto flow_root_model = MakeShared<FlowModel>(root_graph);
    flow_root_model->AddSubModel(ge_root_model, "pne_npu");
    ge_root_model->SetSubgraphInstanceNameToModel(root_graph->GetName(), ge_model);

    GraphId graph_id = 1001;
    GraphNodePtr graph_node = MakeShared<GraphNode>(graph_id);
    graph_node->SetFlowModel(flow_root_model);
    graph_node->SetLoadFlag(true);
    graph_node->SetAsync(true);

    const uint64_t session_id = GetContext().SessionId();
    DumpManager::GetInstance().RemoveDumpProperties(session_id);
    DumpProperties dump_properties;
    dump_properties.InitInferOpDebug(); // open debug dump
    DumpManager::GetInstance().AddDumpProperties(session_id, dump_properties);
    ASSERT_EQ(DumpManager::GetInstance().GetDumpProperties(session_id).IsOpDebugOpen(), true);
    auto dump_checker_stub = std::make_shared<DumpCheckRuntimeStub>();
    RuntimeStub::SetInstance(dump_checker_stub);

    // Test for Load.
    g_qos_manager_stub_mock = "rtGetQosEnableStatus";
    ModelExecutor model_executor;
    ASSERT_EQ(model_executor.Initialize({}, 0), SUCCESS);
    model_executor.StartRunThread();
    dlog_setlevel(GE_MODULE_NAME, DLOG_DEBUG, 1);
    EXPECT_EQ(model_executor.LoadGraph(flow_root_model, graph_node), SUCCESS);
    EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 1UL);
    EXPECT_EQ(model_executor.UnloadGraph(flow_root_model, graph_id), SUCCESS);
    ASSERT_EQ(model_executor.Finalize(), SUCCESS);
    RuntimeStub::Reset();
  }
}

TEST_F(StaticShapeDumpST, Static_DataDump_Hccl_Graph_In_Watcher_Mode) {
  uint32_t mem_offset = 0U;
  ComputeGraphPtr graph;
  auto &model_mgr = ModelManager::GetInstance();
  model_mgr.model_map_.clear();
  BuildHcclSampleGraph(graph, mem_offset);
  EXPECT_NE(graph, nullptr);

  GeModelPtr ge_model;
  BuildGraphModel(graph, ge_model, mem_offset);
  EXPECT_NE(ge_model, nullptr);

  int64_t value_0 = 127;
  int64_t value_1 = 100;
  int64_t value_2 = 258;
  int64_t value_3 = 512;
  // Tensor for input.
  std::vector<int64_t> dims = {1};
  TensorDesc tensor_desc(Shape(dims), FORMAT_ND, DT_INT64);
  Tensor tensor_0(tensor_desc, (uint8_t *)&value_0, sizeof(value_0));
  Tensor tensor_1(tensor_desc, (uint8_t *)&value_1, sizeof(value_1));
  Tensor tensor_2(tensor_desc, (uint8_t *)&value_2, sizeof(value_2));
  Tensor tensor_3(tensor_desc, (uint8_t *)&value_3, sizeof(value_3));
  const std::vector<Tensor> input_tensors{ tensor_0, tensor_1, tensor_2, tensor_3 };

  // Tensor for input.
  GeTensorDesc sync_tensor_desc(GeShape(dims), FORMAT_ND, DT_INT64);
  GeTensor sync_tensor_0(sync_tensor_desc, (uint8_t *)&value_0, sizeof(value_0));
  GeTensor sync_tensor_1(sync_tensor_desc, (uint8_t *)&value_1, sizeof(value_1));
  GeTensor sync_tensor_2(sync_tensor_desc, (uint8_t *)&value_2, sizeof(value_2));
  GeTensor sync_tensor_3(sync_tensor_desc, (uint8_t *)&value_3, sizeof(value_3));
  const std::vector<GeTensor> sync_inputs{ sync_tensor_0, sync_tensor_1, sync_tensor_2, sync_tensor_3 };

  std::vector<uint32_t> model_ids;

  const uint64_t session_id = graph->GetSessionID();
  DumpProperties dump_properties;
  dump_properties.SetDumpMode("output");
  dump_properties.AddPropertyValue(DUMP_LAYER_OP_MODEL, {"add_n"});
  dump_properties.AddPropertyValue(DUMP_WATCHER_MODEL, {"HcomAllreduce"});
  DumpManager::GetInstance().RemoveDumpProperties(session_id);
  DumpManager::GetInstance().AddDumpProperties(session_id, dump_properties);
  auto dump_checker_stub = std::make_shared<DumpCheckRuntimeStub>();
  RuntimeStub::SetInstance(dump_checker_stub);

  setenv(kEnvGeuseStaticMemory, "1", 1);
  {
    // Test LoadModelOnline: RunAsyncListener
    const auto ge_root_model = MakeShared<GeRootModel>();
    ge_root_model->Initialize(graph);
    auto flow_root_model = MakeShared<FlowModel>(graph);
    const auto graph_node = MakeShared<GraphNode>(graph->GetGraphID());
    ge_root_model->SetSubgraphInstanceNameToModel(graph->GetName(), ge_model);
    flow_root_model->AddSubModel(ge_root_model);
    graph_node->SetFlowModel(flow_root_model);
    graph_node->IncreaseLoadCount();

    // Callback for execute.
    std::mutex run_mutex;
    std::condition_variable model_run_cv;
    Status run_status = FAILED;
    std::vector<Tensor> run_outputs;
    const auto callback = [&](Status status, std::vector<Tensor> &outputs) {
      std::unique_lock<std::mutex> lock(run_mutex);
      run_status = status;
      run_outputs.swap(outputs);
      model_run_cv.notify_one();
    };

    // RunArgs of Graph.
    GEThreadLocalContext context;
    context.SetGraphOption(
        {{OPTION_EXEC_DYNAMIC_EXECUTE_MODE, "lazy_recompile"}, {OPTION_EXEC_ENABLE_COPY_OUTPUT_ADDR, "1"}});
    error_message::Context error_context;
    graph_node->Lock();
    std::shared_ptr<RunArgs> arg;
    arg = std::make_shared<RunArgs>();
    ASSERT_TRUE(arg != nullptr);
    arg->graph_node = graph_node;
    arg->graph_id = graph->GetGraphID();
    arg->session_id = graph->GetSessionID();
    arg->error_context = error_context;
    arg->input_tensor = input_tensors;
    arg->context = context;
    arg->callback = callback;
    // Load and execute.
    ModelExecutor model_executor;
    EXPECT_EQ(model_executor.Initialize({}, graph->GetSessionID()), SUCCESS);
    EXPECT_EQ(model_mgr.model_map_.size(), 0);
    model_executor.StartRunThread();
    EXPECT_EQ(model_executor.PushRunArgs(arg), SUCCESS);

    // Wait for execute.
    std::unique_lock<std::mutex> lock(run_mutex);
    EXPECT_EQ(model_run_cv.wait_for(lock, std::chrono::seconds(10)), std::cv_status::no_timeout);
    EXPECT_EQ(run_status, SUCCESS);
    model_ids.emplace_back(ge_root_model->GetModelId());
    EXPECT_EQ(model_mgr.model_map_.size(), 1);

    // check dump task
    EXPECT_EQ(dump_checker_stub->GetDumpChecker().GetLoadOpMappingInfoSize(), 1U);

    // Unload model of graph
    EXPECT_EQ(model_executor.UnloadGraph(flow_root_model, graph->GetGraphID()), SUCCESS);
    EXPECT_EQ(model_mgr.model_map_.size(), 0);
    EXPECT_EQ(model_executor.Finalize(), SUCCESS);
  }
  RuntimeStub::Reset();
  unsetenv(kEnvGeuseStaticMemory);
}
} // namespace ge
