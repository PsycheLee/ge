/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <thread>
#include <gtest/gtest.h>
#include "depends/mmpa/src/mmpa_stub.h"

#include "macro_utils/dt_public_scope.h"
#include "executor/dynamic_model_executor.h"
#include "executor/ps_model_executor.h"
#include "executor/cpu_sched_event_dispatcher.h"
#include "common/dump/dump_manager.h"
#include "graph/load/model_manager/model_manager.h"
#include "hybrid/model/hybrid_model_builder.h"
#include "executor/cpu_id_resource_manager.h"
#include "macro_utils/dt_public_unscope.h"

#include "graph/build/graph_builder.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "generator/ge_generator.h"
#include "ge/ge_api.h"

using namespace std;

namespace ge {
class MockPsModelExecutor : public PsModelExecutor {
 public:
  MockPsModelExecutor(int32_t ps_id) : PsModelExecutor(ps_id) {}
  ~MockPsModelExecutor() {};
  Status DoLoadModel(const shared_ptr<GeRootModel> &root_model) override {
    model_id_ = 0;
    aicpu_model_id_ = 1023;
    auto hybrid_model = std::make_shared<hybrid::HybridDavinciModel>();
    ModelManager::GetInstance().InsertModel(model_id_, hybrid_model);
    return SUCCESS;
  }

  Status DoExecuteModel(const RunModelData &inputs, RunModelData &outputs) override {
    if (num_inputs_ == 0) {
      return SUCCESS;
    }
    DataBuffer &data_buffer = outputs.blobs[0];
    if (data_buffer.data == nullptr) {
      data_buffer.data = output_buffer_;
    }
    data_buffer.length = 8;
    auto output_values = reinterpret_cast<int32_t *>(data_buffer.data);
    output_values[0] = 222;
    output_values[1] = 666;
    GeTensorDesc tensor_desc;
    tensor_desc.SetShape(GeShape({2}));
    output_tensor_descs_ = {tensor_desc};
    return SUCCESS;
  }

 private:
  uint8_t output_buffer_[8];
};

namespace {
int32_t AicpuLoadModel(void *ptr) {
  (void) ptr;
  return 0;
}

int32_t AICPUModelDestroyStub(uint32_t modelId) {
  (void) modelId;
  return 0;
}

int32_t StopCPUSchedulerStub(const uint32_t deviceId, const pid_t hostPid) {
  (void) deviceId;
  (void) hostPid;
  return 0;
}

int32_t InitCpuSchedulerStub(const CpuSchedInitParam *const initParam) {
  (void) initParam;
  return 0;
}

class MockMmpa : public MmpaStubApiGe {
 public:
  void *DlOpen(const char *file_name, int32_t mode) override {
    if (std::string(file_name) == "libaicpu_scheduler.so") {
      return (void *) 0x12345678;
    }
    return dlopen(file_name, mode);
  }

  void *DlSym(void *handle, const char *func_name) override {
    if (std::string(func_name) == "AICPUModelDestroy") {
      return (void *) &AICPUModelDestroyStub;
    } else if (std::string(func_name) == "InitCpuScheduler") {
      return (void *) &InitCpuSchedulerStub;
    } else if (std::string(func_name) == "AicpuLoadModel") {
      return (void *) &AicpuLoadModel;
    } else if (std::string(func_name) == "StopCPUScheduler") {
      return (void *) &StopCPUSchedulerStub;
    }
    return dlsym(handle, func_name);
  }

  int32_t DlClose(void *handle) override {
    return 0;
  }

  int32_t RealPath(const CHAR *path, CHAR *realPath, INT32 realPathLen) override {
    strncpy(realPath, path, realPathLen);
    return EN_OK;
  }
};
}

class PsModelExecutorTest : public testing::Test {
 protected:
  void SetUp() override {
  }
  void TearDown() override {
  }

  GeRootModelPtr BuildRootModel(const std::vector<int64_t> &shape) {
    vector<std::string> engine_list = {"AIcoreEngine"};
    auto data1 = OP_CFG(DATA).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, shape).Attr(ATTR_NAME_INDEX, 0);
    auto neg = OP_CFG(NEG).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, shape);
    auto netoutput = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_NCHW, DT_INT32, shape);
    DEF_GRAPH(g1) {
      CHAIN(NODE("data_1", data1)->EDGE(0, 0)->NODE("neg", neg)->NODE("Node_Output", netoutput));
    };

    auto root_model = std::make_shared<GeRootModel>();
    auto root_graph = ToComputeGraph(g1);
    root_model->SetRootGraph(root_graph);
    return root_model;
  }
};

TEST_F(PsModelExecutorTest, LoadModel_EmbeddingPsModel_Success) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  auto &dispatcher = CpuSchedEventDispatcher::GetInstance();
  EXPECT_EQ(dispatcher.Initialize(0, false), SUCCESS);
  {
    auto root_model = BuildRootModel({-1});
    const auto &root_graph = root_model->GetRootGraph();
    (void) AttrUtils::SetInt(root_graph, ATTR_NAME_EMBEDDING_GRAPH_FLAG, 1);
    (void) AttrUtils::SetInt(root_graph, ge::ATTR_NAME_EMBEDDING_DIM, 10);
    (void) AttrUtils::SetInt(root_graph, ge::ATTR_NAME_MAX_KEY_NUM, 2);
    (void) AttrUtils::SetInt(root_graph, ge::ATTR_NAME_TAG_ID, 0);
    (void) AttrUtils::SetInt(root_graph, "_use_counter_filter", 1);
    const std::string ATTR_NAME_SERVING_WORKER_LIST = "_serving_worker_list";
    std::vector<int32_t> serving_worker_list = {0, 1};
    (void) AttrUtils::SetListInt(root_graph, ATTR_NAME_SERVING_WORKER_LIST, serving_worker_list);

    std::map<std::string, std::string> graph_options = GetThreadLocalContext().GetAllGraphOptions();
    graph_options[OPTION_EXEC_RANK_TABLE_ADDR] = "10";
    graph_options[OPTION_EXEC_RANK_TABLE_LEN] = "10";
    graph_options[OPTION_EXEC_RANK_ID] = "10";
    graph_options[OPTION_EXEC_ROLE_TABLE_ADDR] = "10";
    graph_options[OPTION_EXEC_ROLE_TABLE_LEN] = "10";
    GetThreadLocalContext().SetGraphOption(graph_options);

    MockPsModelExecutor executor(0);
    executor.aicpu_handle_ = (void *) 0x12345678;
    ModelQueueParam model_queue_param{};
    model_queue_param.input_queues = {1};
    model_queue_param.output_queues = {2};
    QueueAttrs in_queue_0 = {.queue_id = 1, .device_type = NPU, .device_id = 0};
    QueueAttrs out_queue_0 = {.queue_id = 2, .device_type = NPU, .device_id = 0};
    model_queue_param.input_queues_attrs = {in_queue_0};
    model_queue_param.output_queues_attrs = {out_queue_0};
    EXPECT_EQ(executor.LoadModel(root_model, model_queue_param), SUCCESS);
    rtStreamDestroy(executor.stream_);
    executor.UnloadModel();

    graph_options.clear();
    GetThreadLocalContext().SetGraphOption(graph_options);
  }
  dispatcher.Finalize();
}

TEST_F(PsModelExecutorTest, LoadModel_EmbeddingPsUpdateModel_Success) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  auto &dispatcher = CpuSchedEventDispatcher::GetInstance();
  EXPECT_EQ(dispatcher.Initialize(0, false), SUCCESS);
  {
    auto root_model = BuildRootModel({-1});
    const auto &root_graph = root_model->GetRootGraph();
    (void) AttrUtils::SetInt(root_graph, ATTR_NAME_EMBEDDING_GRAPH_FLAG, 2);
    (void) AttrUtils::SetInt(root_graph, ge::ATTR_NAME_EMBEDDING_DIM, 10);
    (void) AttrUtils::SetInt(root_graph, ge::ATTR_NAME_MAX_KEY_NUM, 2);
    (void) AttrUtils::SetInt(root_graph, ge::ATTR_NAME_TAG_ID, 0);
    (void) AttrUtils::SetInt(root_graph, "_use_counter_filter", 1);

    std::map<std::string, std::string> graph_options = GetThreadLocalContext().GetAllGraphOptions();
    graph_options[OPTION_EXEC_RANK_TABLE_ADDR] = "10";
    graph_options[OPTION_EXEC_RANK_TABLE_LEN] = "10";
    graph_options[OPTION_EXEC_RANK_ID] = "10";
    graph_options[OPTION_EXEC_ROLE_TABLE_ADDR] = "10";
    graph_options[OPTION_EXEC_ROLE_TABLE_LEN] = "10";
    graph_options[OPTION_EXEC_WORKER_NUM] = "1";
    GetThreadLocalContext().SetGraphOption(graph_options);

    MockPsModelExecutor executor(0);
    executor.embedding_graph_flag_ = EmbeddingGraphFlag::kCollUpdateGraphFlag;
    executor.aicpu_handle_ = (void *) 0x12345678;
    ModelQueueParam model_queue_param{};
    model_queue_param.input_queues = {1};
    model_queue_param.output_queues = {2};
    QueueAttrs in_queue_0 = {.queue_id = 1, .device_type = NPU, .device_id = 0};
    QueueAttrs out_queue_0 = {.queue_id = 2, .device_type = NPU, .device_id = 0};
    model_queue_param.input_queues_attrs = {in_queue_0};
    model_queue_param.output_queues_attrs = {out_queue_0};
    EXPECT_EQ(executor.LoadModel(root_model, model_queue_param), SUCCESS);
    rtStreamDestroy(executor.stream_);
    executor.UnloadModel();

    graph_options.clear();
    GetThreadLocalContext().SetGraphOption(graph_options);
  }
  dispatcher.Finalize();
}

TEST_F(PsModelExecutorTest, GenModelCfgForUpdate_EmbeddingPsUpdateModel_Success) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  auto root_model = BuildRootModel({-1});
  const auto &root_graph = root_model->GetRootGraph();
  (void) AttrUtils::SetInt(root_graph, ATTR_NAME_EMBEDDING_GRAPH_FLAG, 2);
  (void) AttrUtils::SetInt(root_graph, ge::ATTR_NAME_EMBEDDING_DIM, 10);
  (void) AttrUtils::SetInt(root_graph, ge::ATTR_NAME_MAX_KEY_NUM, 2);
  (void) AttrUtils::SetInt(root_graph, ge::ATTR_NAME_TAG_ID, 0);

  std::map<std::string, std::string> graph_options = GetThreadLocalContext().GetAllGraphOptions();
  graph_options[OPTION_EXEC_RANK_TABLE_ADDR] = "10";
  graph_options[OPTION_EXEC_RANK_TABLE_LEN] = "10";
  graph_options[OPTION_EXEC_RANK_ID] = "10";
  graph_options[OPTION_EXEC_ROLE_TABLE_ADDR] = "10";
  graph_options[OPTION_EXEC_ROLE_TABLE_LEN] = "10";
  graph_options[OPTION_EXEC_WORKER_NUM] = "1";
  GetThreadLocalContext().SetGraphOption(graph_options);

  CpuSchedModel model;
  EmbeddingGraphFlag graph_flag = EmbeddingGraphFlag::kCollUpdateGraphFlag;
  int32_t ps_id = 1;
  PsModelBuilder ps_model_builder(model, graph_flag, ps_id);
  ps_model_builder.graph_input_nums_ = 3;
  EXPECT_EQ(ps_model_builder.GenModelCfgForLookupOrUpdateGraph(root_model), SUCCESS);

  graph_options.clear();
  GetThreadLocalContext().SetGraphOption(graph_options);
}

TEST_F(PsModelExecutorTest, LoadModel_EmbeddingEvictModel_Success) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  auto &dispatcher = CpuSchedEventDispatcher::GetInstance();
  EXPECT_EQ(dispatcher.Initialize(0, false), SUCCESS);
  {
    auto root_model = BuildRootModel({-1});
    const auto &root_graph = root_model->GetRootGraph();
    (void) AttrUtils::SetInt(root_graph, ATTR_NAME_EMBEDDING_GRAPH_FLAG, 4);
    std::map<std::string, std::string> graph_options = GetThreadLocalContext().GetAllGraphOptions();
    graph_options[OPTION_EXEC_RANK_TABLE_ADDR] = "10";
    graph_options[OPTION_EXEC_RANK_TABLE_LEN] = "10";
    graph_options[OPTION_EXEC_RANK_ID] = "10";
    graph_options[OPTION_EXEC_ROLE_TABLE_ADDR] = "10";
    graph_options[OPTION_EXEC_ROLE_TABLE_LEN] = "10";
    graph_options[OPTION_EXEC_HCOM_GROUPLIST] = "[{\"group_name\":\"test1\", \"group_rank_list\":[1, 2]},"\
        "{\"group_name\":\"test2\", \"group_rank_list\":[1, 2]}]";
    GetThreadLocalContext().SetGraphOption(graph_options);

    MockPsModelExecutor executor(0);
    executor.aicpu_handle_ = (void *) 0x12345678;
    ModelQueueParam model_queue_param{};
    EXPECT_EQ(executor.LoadModel(root_model, model_queue_param), SUCCESS);
    rtStreamDestroy(executor.stream_);
    executor.UnloadModel();

    graph_options.clear();
    GetThreadLocalContext().SetGraphOption(graph_options);
  }
  dispatcher.Finalize();
}

TEST_F(PsModelExecutorTest, LoadModel_EmbeddingSaveModel_Success) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  auto &dispatcher = CpuSchedEventDispatcher::GetInstance();
  EXPECT_EQ(dispatcher.Initialize(0, false), SUCCESS);
  {
    auto root_model = BuildRootModel({-1});
    const auto &root_graph = root_model->GetRootGraph();
    (void) AttrUtils::SetInt(root_graph, ATTR_NAME_EMBEDDING_GRAPH_FLAG, 3);
    std::map<std::string, std::string> graph_options = GetThreadLocalContext().GetAllGraphOptions();
    graph_options[OPTION_EXEC_RANK_TABLE_ADDR] = "10";
    graph_options[OPTION_EXEC_RANK_TABLE_LEN] = "10";
    graph_options[OPTION_EXEC_RANK_ID] = "10";
    graph_options[OPTION_EXEC_ROLE_TABLE_ADDR] = "10";
    graph_options[OPTION_EXEC_ROLE_TABLE_LEN] = "10";
    graph_options[OPTION_EXEC_HCOM_GROUPLIST] = "[{\"group_name\":\"test1\", \"group_rank_list\":[1, 2]},"\
        "{\"group_name\":\"test2\", \"group_rank_list\":[1, 2]}]";
    GetThreadLocalContext().SetGraphOption(graph_options);

    MockPsModelExecutor executor(0);
    executor.aicpu_handle_ = (void *) 0x12345678;
    ModelQueueParam model_queue_param{};
    EXPECT_EQ(executor.LoadModel(root_model, model_queue_param), SUCCESS);
    rtStreamDestroy(executor.stream_);
    executor.UnloadModel();

    graph_options.clear();
    GetThreadLocalContext().SetGraphOption(graph_options);
  }
  dispatcher.Finalize();
}

TEST_F(PsModelExecutorTest, CalculateBuffSize_Success_LookupGraph) {
  CpuSchedModel model;
  PsModelBuilder ps_model_builder(model, EmbeddingGraphFlag::kCollLookupGraphFlag, 0);
  std::map<std::string, std::string> graph_options = GetThreadLocalContext().GetAllGraphOptions();
  graph_options[OPTION_EXEC_WORKER_NUM] = "1";
  GetThreadLocalContext().SetGraphOption(graph_options);
  size_t max_num = 10;
  size_t embedding_dim = 10;
  bool use_counter_filter = true;
  ::ModelCfgInfo model_cfg;
  EXPECT_EQ(ps_model_builder.CalculateBuffSize(model_cfg, max_num, embedding_dim, use_counter_filter), SUCCESS);
  use_counter_filter = false;
  EXPECT_EQ(ps_model_builder.CalculateBuffSize(model_cfg, max_num, embedding_dim, use_counter_filter), SUCCESS);
  ps_model_builder.prepare_input_infos_ = {};
  ps_model_builder.prepare_output_infos_ = {};
  EXPECT_EQ(ps_model_builder.AddCpuZeroCpyForInput(1), SUCCESS);
  EXPECT_EQ(ps_model_builder.AddCpuZeroCpyForOutput(1), SUCCESS);
}

TEST_F(PsModelExecutorTest, CalculateBuffSize_Success_UpdateGraph) {
  CpuSchedModel model;
  PsModelBuilder ps_model_builder(model, EmbeddingGraphFlag::kCollUpdateGraphFlag, 0);
  std::map<std::string, std::string> graph_options = GetThreadLocalContext().GetAllGraphOptions();
  graph_options[OPTION_EXEC_WORKER_NUM] = "2";
  GetThreadLocalContext().SetGraphOption(graph_options);
  size_t max_num = 10;
  size_t embedding_dim = 10;
  bool use_counter_filter = true;
  ::ModelCfgInfo model_cfg;
  EXPECT_EQ(ps_model_builder.CalculateBuffSize(model_cfg, max_num, embedding_dim, use_counter_filter), SUCCESS);
  ps_model_builder.prepare_input_infos_ = {};
  ps_model_builder.prepare_output_infos_ = {};
  EXPECT_EQ(ps_model_builder.AddCpuZeroCpyForInput(1), SUCCESS);
  EXPECT_EQ(ps_model_builder.AddCpuZeroCpyForOutput(1), SUCCESS);
}

TEST_F(PsModelExecutorTest, ReplacePsIdConstValue_Success) {
  GeTensor zero_tensor(GeTensorDesc(GeShape(std::vector<int64_t>{}), FORMAT_ND, DT_INT32));
  zero_tensor.SetData(std::vector<uint8_t>{0});
  DEF_GRAPH(g1) {
    auto const_0 = OP_CFG(CONSTANT).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto const_1 = OP_CFG(CONSTANT).InCnt(0).OutCnt(1).Attr(ATTR_NAME_WEIGHTS, zero_tensor)
                       .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto embedding_op = OP_CFG("EmbeddingTableImport").InCnt(3).OutCnt(1)
                            .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS")
                            .TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("file_path", const_0)->NODE("EmbeddingTableImport", embedding_op)->NODE("Node_Output", net_output));
    CHAIN(NODE("ps_id", const_1)->NODE("EmbeddingTableImport", embedding_op)->NODE("Node_Output", net_output));
  };
  auto root_graph = ToComputeGraph(g1);
  auto root_model = std::make_shared<GeRootModel>();
  root_model->SetRootGraph(root_graph);
  MockPsModelExecutor executor(0);
  ModelQueueParam model_queue_param{};
  model_queue_param.input_queues.clear();
  model_queue_param.output_queues.clear();

  GeModelPtr ge_model = std::make_shared<GeModel>();
  ge_model->SetName(root_graph->GetName());
  ge_model->SetGraph(root_graph);
  std::vector<uint64_t> weights_value(10, 1024);
  size_t weight_size = weights_value.size() * sizeof(uint64_t);
  ge_model->SetWeight(Buffer::CopyFrom((uint8_t *)weights_value.data(), weight_size));
  root_model->SetSubgraphInstanceNameToModel(root_graph->GetName(), ge_model);
  EXPECT_EQ(executor.ReplacePsIdConstValue(root_model), SUCCESS);

  auto node = root_graph->FindFirstNodeMatchType("EmbeddingTableImport");
  auto in_anchor = node->GetInDataAnchor(1);
  auto peer_out_anchor = in_anchor->GetPeerOutAnchor();
  auto ps_id_node = peer_out_anchor->GetOwnerNode();
  auto ps_id_op_desc = ps_id_node->GetOpDesc();
  ConstGeTensorPtr const_tensor = nullptr;
  (void)AttrUtils::GetTensor(ps_id_op_desc, ATTR_NAME_WEIGHTS, const_tensor);
  EXPECT_EQ(*(const_tensor->GetData().data()), *(zero_tensor.GetData().data()));

  auto wrong_root_model = BuildRootModel({-1});
  EXPECT_EQ(executor.SelectNodeWithPsId(wrong_root_model), nullptr);
  executor.ClearOutputs();
  executor.Finalize();
}

TEST_F(PsModelExecutorTest, ExecuteDirectly_Unsupported) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  DEF_GRAPH(g1) {
    auto const_0 = OP_CFG(CONSTANT).InCnt(0).OutCnt(1).TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto embedding_op = OP_CFG("EmbeddingTableImport").InCnt(1).OutCnt(1)
                            .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS").TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT).InCnt(1).OutCnt(0).TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", const_0)->NODE("EmbeddingTableImport", embedding_op)->NODE("Node_Output", net_output));
  };
  auto root_graph = ToComputeGraph(g1);
  auto root_model = std::make_shared<GeRootModel>();
  root_model->SetRootGraph(root_graph);
  MockPsModelExecutor executor(0);
  ModelQueueParam model_queue_param{};
  EXPECT_EQ(executor.GetInputAndOutputNum(root_model, model_queue_param), SUCCESS);
  EXPECT_EQ(executor.num_outputs_, 1);
  EXPECT_EQ(executor.num_inputs_, 0);
  EXPECT_EQ(executor.ExecuteDirectly(root_model), SUCCESS);
  executor.Finalize();
}

TEST_F(PsModelExecutorTest, ExecuteDirectly_FAILED) {
  MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  DEF_GRAPH(g1) {
    auto const_0 = OP_CFG(CONSTANT).InCnt(0).OutCnt(1).Attr(ATTR_NAME_INDEX, 0).TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto embedding_op = OP_CFG("EmbeddingTableImport").InCnt(1).OutCnt(0)
                            .Attr(ge::ATTR_NAME_PROCESS_NODE_ENGINE_ID, "PS").TensorDesc(FORMAT_ND, DT_INT32, {16});

    auto net_output = OP_CFG(NETOUTPUT).InCnt(0).OutCnt(0).TensorDesc(FORMAT_ND, DT_INT32, {-1});

    CHAIN(NODE("_arg_0", const_0)->NODE("EmbeddingTableImport", embedding_op)->Ctrl()->NODE("Node_Output", net_output));

  };
  auto root_graph = ToComputeGraph(g1);
  auto root_model = std::make_shared<GeRootModel>();
  root_model->SetRootGraph(root_graph);
  MockPsModelExecutor executor(0);
  ModelQueueParam model_queue_param{};
  EXPECT_EQ(executor.GetInputAndOutputNum(root_model, model_queue_param), SUCCESS);
  EXPECT_EQ(executor.num_outputs_, 0);
  EXPECT_EQ(executor.num_inputs_, 0);
  EXPECT_EQ(executor.ExecuteDirectly(root_model), SUCCESS);
  executor.Finalize();
}

TEST_F(PsModelExecutorTest, TestCreateStreamId) {
  uint32_t stream_id = 0;
  EXPECT_EQ(CpuIdResourceManager::GetInstance().GenerateAicpuStreamId(stream_id), SUCCESS);
  CpuIdResourceManager::GetInstance().streams_ = std::vector<bool>(kMaxStreamId, true);
  EXPECT_EQ(CpuIdResourceManager::GetInstance().GenerateAicpuStreamId(stream_id), FAILED);
  CpuIdResourceManager::GetInstance().streams_ = std::vector<bool>(kMaxStreamId, false);
}
}  // namespace ge
