/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <memory>
#include <vector>
#include <gtest/gtest.h>

#include "nlohmann/json.hpp"
#include "runtime/llm_datadist/common/llm_utils.h"
#include "framework/common/helper/model_helper.h"
#include "dflow/inc/data_flow/model/flow_model.h"
#include "slog/toolchain/slog.h"
#include "common/llm_utils.h"
#include "prompt/prompt_manager.h"
#include "decoder/decoder_manager.h"
#include "inc/external/llm_datadist/llm_engine.h"
#include "common/llm_inner_types.h"

#include "graph/execute/model_executor.h"
#include "common/share_graph.h"
#include "compiler/inc/kernel_factory.h"
#include "external/graph/operator_factory.h"
#include "exec_runtime/deploy/deploy_planner.h"
#include "framework/ge_runtime_stub/include/faker/aicore_taskdef_faker.h"
#include "framework/ge_runtime_stub/include/faker/ge_model_builder.h"

#include "external/ge/ge_ir_build.h"
#include "framework/generator/ge_generator.h"
#include "ge_running_env/ge_running_env_faker.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "ge_running_env/fake_op.h"
#include "ge_running_env/tensor_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/operator_factory_impl.h"
#include "graph/utils/graph_utils_ex.h"
#include "graph/utils/op_desc_utils.h"
#include "graph/utils/tensor_adapter.h"
#include "external/flow_graph/flow_graph.h"
#include "inc/graph/utils/tensor_utils.h"
#include "dflow/inc/data_flow/model/flow_model.h"
#include "dflow/base/model/flow_model_om_loader.h"

#include "dflow/base/model/flow_model_om_saver.h"
#include "slog/toolchain/slog.h"
#include "tests/depends/faker/space_registry_faker.h"

#include "macro_utils/dt_public_scope.h"
#include "compiler/init/gelib.h"
#include "compiler/graph/manager/graph_manager.h"
#include "dflow/compiler/cpu/cpu_process_node_engine.h"
#include "dflow/base/manager/process_node_engine_manager.h"
#include "graph/ge_local_context.h"
#include "macro_utils/dt_public_unscope.h"

using namespace std;
using namespace ::testing;

namespace ge {
class LLMUtilsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    backup_operator_creators_v2_ = OperatorFactoryImpl::operator_creators_v2_;
    RegisterOpCreatorV2("FlowSend", {"x"}, {"y"}, {"tag_names"});
    RegisterOpCreatorV2("FlowRecv", {"x"}, {"y"}, {"tag_names"});

    GeRunningEnvFaker ge_env;
    ge_env.InstallDefault();
  }

  // 在测试类中进行清理工作，如果需要的话
  void TearDown() override {
    OperatorFactoryImpl::operator_creators_v2_ = std::move(backup_operator_creators_v2_);
    GeRunningEnvFaker ge_env;
    ge_env.InstallDefault();
    ge_env.Reset();
  }

  static eg::Graph BuildLLMFlowGraph(const std::string &graph_name, const std::vector<int64_t> &dim,
                                     const ge::DataType &dtype) {
    DEF_GRAPH(eg_graph) {
      auto data0 =
          OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_NCHW, dtype, dim).Attr(ATTR_NAME_INDEX, 0).Build("data0");
      auto data1 =
          OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_NCHW, dtype, dim).Attr(ATTR_NAME_INDEX, 1).Build("data1");
      auto data2 =
          OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_NCHW, dtype, dim).Attr(ATTR_NAME_INDEX, 2).Build("data2");
      auto data3 =
          OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_NCHW, dtype, dim).Attr(ATTR_NAME_INDEX, 3).Build("data3");

      auto matmul00 = OP_CFG(MATMUL)
                          .InCnt(2)
                          .OutCnt(1)
                          .Attr(ATTR_NAME_OUTPUT_PIPELINE, "pipeline-0")
                          .TensorDesc(FORMAT_NCHW, dtype, dim)
                          .Build("matmul00");

      auto matmul01 = OP_CFG(MATMUL)
                          .InCnt(2)
                          .OutCnt(1)
                          .Attr(ATTR_NAME_OUTPUT_PIPELINE, "pipeline-0")
                          .TensorDesc(FORMAT_NCHW, dtype, dim)
                          .Build("matmul01");

      auto matmul10 = OP_CFG(MATMUL)
                          .InCnt(2)
                          .OutCnt(1)
                          .Attr(ATTR_NAME_PROCESS_NODE_ENGINE_ID, PNE_ID_UDF)
                          .Attr(ATTR_NAME_OUTPUT_PIPELINE, "pipeline-1")
                          .TensorDesc(FORMAT_NCHW, dtype, dim)
                          .Build("matmul10");

      auto refdata0 = OP_CFG(REFDATA)
                          .InCnt(1)
                          .OutCnt(1)
                          .Attr(ATTR_NAME_OUTPUT_PIPELINE, "pipeline-2")
                          .TensorDesc(FORMAT_NCHW, dtype, dim)
                          .Attr(ATTR_NAME_INDEX, 4)
                          .Build("refdata0");

      auto refdata1 = OP_CFG(REFDATA)
                          .InCnt(1)
                          .OutCnt(1)
                          .Attr(ATTR_NAME_OUTPUT_PIPELINE, "pipeline-2")
                          .TensorDesc(FORMAT_NCHW, dtype, dim)
                          .Attr(ATTR_NAME_INDEX, 5)
                          .Build("refdata1");

      CHAIN(NODE(data0)->EDGE(0, 0)->NODE(matmul00));
      CHAIN(NODE(data1)->EDGE(0, 1)->NODE(matmul00));
      CHAIN(NODE(data2)->EDGE(0, 0)->NODE(matmul01));
      CHAIN(NODE(data3)->EDGE(0, 1)->NODE(matmul01));
      CHAIN(NODE(matmul00)->EDGE(0, 0)->NODE(matmul10));
      CHAIN(NODE(matmul01)->EDGE(0, 1)->NODE(matmul10));

      CHAIN(NODE(matmul00)->EDGE(0, 1)->NODE(refdata0));
      CHAIN(NODE(matmul01)->EDGE(0, 1)->NODE(refdata1));

      auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).Build("net_output");
      CHAIN(NODE(matmul10)->NODE(net_output));
    };
    return eg_graph;
  }

  ge::Status InitAndBuildFlowModel(const std::string &graph_name, const ge::Graph &ge_graph,
                                   const ge::ComputeGraphPtr &compute_graph, FlowModelPtr &flow_model,
                                   std::shared_ptr<NPUProcessNodeEngine> npu_engine,
                                   std::shared_ptr<CPUProcessNodeEngine> host_cpu_engine) {
    GraphManager graph_manager;
    GraphId graph_id = 0;

    // 创建并配置 Graph Node
    GraphNodePtr graph_node = MakeShared<GraphNode>(graph_id);
    graph_node->SetComputeGraph(compute_graph);
    graph_node->SetFlowModel(flow_model);
    graph_node->SetLoadFlag(true);
    graph_node->SetAsync(false);

    // Add Graph and Graph Node to Graph Manager
    std::map<std::string, std::string> options;
    ModelExecutor executor;
    graph_manager.executor_ = &executor;

    OmgContext context;
    graph_manager.AddGraph(graph_id, ge_graph, options, context);
    graph_manager.AddGraphNode(graph_id, graph_node);
    npu_engine->SetImpl(std::make_shared<NpuProcessNodeEngineImpl>(&graph_manager));

    // init engine
    // fake engine register
    ProcessNodeEngineManager::GetInstance().init_flag_ = false;
    auto fn_npu = []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::NPUProcessNodeEngine(); };
    auto fn_cpu = []() -> ::ge::ProcessNodeEngine * { return new (std::nothrow) ge::CPUProcessNodeEngine(); };
    EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine(PNE_ID_NPU, npu_engine, fn_npu), SUCCESS);
    EXPECT_EQ(ProcessNodeEngineManager::GetInstance().RegisterEngine(PNE_ID_CPU, host_cpu_engine, fn_cpu), SUCCESS);

    graph_manager.flow_model_builder_.process_node_engines_[PNE_ID_CPU] = host_cpu_engine;
    graph_manager.flow_model_builder_.process_node_engines_[PNE_ID_NPU] = npu_engine;

    const std::vector<GeTensor> inputs;
    uint64_t session_id = 0;
    bool async = false;
    return graph_manager.BuildGraph(graph_id, inputs, flow_model, session_id, async);
  }

  ge::Status GetLLMModelBuffData(const std::string &graph_name, const std::vector<int64_t> &dim,
                                 const ge::DataType &dtype, ModelBufferData &model_buffer_data) {
    // Create Graph
    eg::Graph eg_graph = BuildLLMFlowGraph(graph_name, dim, dtype);
    ge::Graph ge_graph = ToGeGraph(eg_graph);
    ge::ComputeGraphPtr compute_graph = ToComputeGraph(eg_graph);

    // Ge Initialize
    map<AscendString, AscendString> options;
    EXPECT_EQ(GEInitialize(options), SUCCESS);
    Session session(options);
    session.AddGraph(0, ToGeGraph(eg_graph), options);
    std::vector<InputTensorInfo> inputs;

    // engine init
    FlowModelPtr flow_model = nullptr;
    auto npu_engine = std::make_shared<NPUProcessNodeEngine>();
    auto host_cpu_engine = std::make_shared<CPUProcessNodeEngine>();
    EXPECT_NE(npu_engine, nullptr);
    EXPECT_NE(host_cpu_engine, nullptr);
    EXPECT_EQ(InitAndBuildFlowModel(graph_name, ge_graph, compute_graph, flow_model, npu_engine, host_cpu_engine),
              ge::SUCCESS);
    GE_DUMP(flow_model->GetRootGraph(), "beforeFlatten_build_graph");
    GE_CHECK_NOTNULL(flow_model->GetSubmodels().begin()->second->GetModelRelation().get());
    for (auto &name_to_submodel : flow_model->GetSubmodels()) {
      GELOGI("before flatten submodel:%s", name_to_submodel.first.c_str());
      GE_CHECK_NOTNULL(flow_model->GetSubmodels().begin()->second->GetModelRelation().get());
    }
    ModelRelationFlattener::Flatten(flow_model);
    for (auto &name_to_submodel : flow_model->GetSubmodels()) {
      GELOGI("after flatten submodel:%s", name_to_submodel.first.c_str());
    }
    // GE_CHECK_NOTNULL(flow_model->GetSubmodels().begin()->second->GetModelRelation().get());

    // Dump Root Graph
    GE_DUMP(flow_model->GetRootGraph(), "after_Flattenbuild_graph");
    FlowModelOmSaver flow_saver(flow_model);
    return flow_saver.SaveToModelData(model_buffer_data);
  }

  ge::Status GetModelBufferData(ModelBufferData &model_buff, const std::string &graph_name,
                                const std::vector<int64_t> &dim, const ge::DataType &dtype) {
    // 获取 flow_model
    return GetLLMModelBuffData(graph_name, dim, dtype, model_buff);
    ;
  }

  static void RegisterOpCreatorV2(const std::string &op_type, const std::vector<std::string> &input_names,
                                  const std::vector<std::string> &output_names,
                                  const std::vector<std::string> &tag_names) {
    OpCreatorV2 op_creator_v2 = [op_type, input_names, output_names,
                                 tag_names](const ge::AscendString &name) -> Operator {
      auto op_desc = std::make_shared<OpDesc>(name.GetString(), op_type);
      for (const auto &tensor_name : input_names) {
        op_desc->AppendIrInput(tensor_name, {});
      }
      for (const auto &tensor_name : output_names) {
        op_desc->AppendIrOutput(tensor_name, {});
      }
      for (const auto &tag_name : tag_names) {
        op_desc->AppendIrAttrName(tag_name);
      }
      op_desc->SetOpEngineName(PNE_ID_NPU);
      return OpDescUtils::CreateOperatorFromOpDesc(op_desc);
    };
    OperatorFactoryImpl::RegisterOperatorCreator(op_type, op_creator_v2);
  }
  static std::shared_ptr<std::map<std::string, OpCreatorV2>> backup_operator_creators_v2_;

  static std::map<ge::AscendString, ge::AscendString> GetOptions(const std::string &server_type) {
    // 构建选项参数
    const uint32_t kv_size = 2;
    std::string ref_shapes;
    std::string ref_dtype;
    for (uint32_t i = 0U; i < kv_size; i++) {
      if (i < kv_size - 1U) {
        ref_shapes.append("8192,8192;");
        ref_dtype.append("1;");
      } else {
        ref_shapes.append("8192,8192");
        ref_dtype.append("1");
      }
    }
    char_t deploy_cluster_path[4096]{};
    (void)realpath("../tests/ut/ge/runtime/llm_datadist/json_file/deploy_cluster_info.json", deploy_cluster_path);
    std::map<ge::AscendString, ge::AscendString> options = {
        {"ge.exec.deviceId", "0"},
        {"ge.socVersion", "Ascend910B1"},
        {"ge.graphRunMode", "0"},
        {llm::LLM_OPTION_ROLE, server_type.c_str()},
        {llm::LLM_OPTION_OM_CACHE_PATH, "./"},
        {llm::LLM_OPTION_CLUSTER_INFO, deploy_cluster_path},
        {llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "2,8192,8192;2,8192,8192;2,8192,8192;2,8192,8192"},
        {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "0;0;0;0"},
        {llm::LLM_OPTION_MODEL_KV_CACHE_SHAPES, ref_shapes.c_str()},
        {llm::LLM_OPTION_MODEL_KV_CACHE_DTYPES, ref_dtype.c_str()},
        {llm::LLM_OPTION_OUTPUT_NUM, "1"},
    };
    return options;
  }
};
std::shared_ptr<std::map<std::string, OpCreatorV2>> LLMUtilsTest::backup_operator_creators_v2_;

TEST_F(LLMUtilsTest, TestCheckDecodeInputShapeAndDtypeSuccess) {
  std::map<ge::AscendString, ge::AscendString> options = {{llm::LLM_OPTION_MODEL_INPUTS_SHAPES, "1;2;3;4"},
                                                          {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "1;1;1;1"}};
  std::vector<std::vector<int64_t>> input_shapes_;
  std::vector<ge::DataType> input_dtypes_;
  auto ret = llm::LLMUtils::ParserInputsShapeAndDtype(
      options, llm::LLM_OPTION_MODEL_INPUTS_SHAPES, llm::LLM_OPTION_MODEL_INPUTS_DTYPES, input_shapes_, input_dtypes_);
  EXPECT_EQ(ret, ge::SUCCESS);
  std::vector<std::vector<int64_t>> res{{1}, {2}, {3}, {4}};
  EXPECT_EQ(input_shapes_, res);
}

TEST_F(LLMUtilsTest, TestCheckDecodeMultiInputShapeAndDtypeSuccess) {
  std::map<ge::AscendString, ge::AscendString> options = {{llm::LLM_OPTION_MODEL_INPUTS_SHAPES,"1;2;3;4|1;2;3;4,5"}, {llm::LLM_OPTION_MODEL_INPUTS_DTYPES, "1;1;1;1|1;1;1;1"}};
  std::vector<std::vector<std::vector<int64_t>>> input_shapes;
  std::vector<std::vector<ge::DataType>> input_dtypes;
  auto ret = llm::LLMUtils::InitMultiInputShapeAndDtype(options, llm::LLM_OPTION_MODEL_INPUTS_SHAPES, llm::LLM_OPTION_MODEL_INPUTS_DTYPES, input_shapes, input_dtypes);
  EXPECT_EQ(ret, ge::SUCCESS);
  std::vector<std::vector<int64_t>> res1{{1},{2},{3},{4}};
  std::vector<std::vector<int64_t>> res2{{1},{2},{3},{4, 5}};
  EXPECT_EQ(input_shapes[0UL], res1);
  EXPECT_EQ(input_shapes[1UL], res2);
}

TEST_F(LLMUtilsTest, TestIsTensorDimsValid) {
  vector<int64_t> tensor_dims{1, 0, 2};
  vector<int64_t> array1{1, 0};
  vector<int64_t> input_shape{1, 0, 2};
  vector<int64_t> dynamic_input_shape{-1, 0, 2};
  // ValidInput
  EXPECT_EQ(llm::LLMUtils::IsTensorDimsValid(tensor_dims, array1), false);
  EXPECT_EQ(llm::LLMUtils::IsTensorDimsValid(tensor_dims, input_shape), true);
  EXPECT_EQ(llm::LLMUtils::IsTensorDimsValid(tensor_dims, dynamic_input_shape), true);
}
}  // namespace ge
